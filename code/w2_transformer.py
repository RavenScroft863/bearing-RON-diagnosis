#!/usr/bin/env python3
"""
W2 : RON front-end + small Transformer head, LORO on the 13 real CWRU recordings.

Input to the network is a 2-channel order-domain image built per 0.25 s window:
  ch0 : log envelope order spectrum, 0..15 order, 1/32-order bins  (480 bins)
  ch1 : the same spectrum normalised by its running median (SNR-like)
plus 3 physics features [phi, rlp, log s_max] appended after pooling.

The point of the experiment: same front-end as w1_fusion_v2, but a learned head,
so we can separate "front-end is weak" from "classifier is weak".
"""
import json, time
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as sig
import torch
import torch.nn as nn

torch.set_num_threads(2)  # 2-core box; avoid thread thrash

DATA = Path.home() / "datasets" / "cwru"
OUT = Path(__file__).resolve().parent / "out_w1"
OUT.mkdir(exist_ok=True)
FS = 12000.0
Z, d, D = 9, 7.94, 39.04
K = dict(BPFO=Z / 2 * (1 - d / D), BPFI=Z / 2 * (1 + d / D))
SET = {"97": ("healthy", 1796), "107": ("healthy", 1796),
       "130": ("healthy", 1796), "131": ("healthy", 1773),
       "132": ("healthy", 1750), "133": ("healthy", 1725),
       "100": ("healthy", 1725),
       "118": ("outer", 1796), "185": ("outer", 1796), "222": ("outer", 1796),
       "135": ("outer", 1796),
       "105": ("inner", 1797), "169": ("inner", 1796)}
CLASSES = ["healthy", "outer", "inner"]
NBIN, OMAX, NH = 480, 15.0, 8
CACHE = OUT / 'w2_cache.npz'
torch.manual_seed(0)
np.random.seed(0)


def load(f):
    m = sio.loadmat(DATA / f"{f}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def band_env(x, band):
    sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def kurt(x):
    x = x - x.mean()
    return float(np.mean(x ** 4) / np.mean(x ** 2) ** 2)


def pick_band(x, bw=1500, fmin=500, fmax=5900, step=250):
    best = (-1.0, (2000.0, 4000.0)); lo = fmin
    while lo + bw <= fmax:
        k = kurt(band_env(x, (lo, lo + bw)))
        if k > best[0]:
            best = (k, (float(lo), float(lo + bw)))
        lo += step
    return best[1]


def env_order(e, fr, omax=OMAX, ppr=1024):
    ang = 2 * np.pi * fr * np.arange(len(e)) / FS
    au = np.linspace(0.0, ang[-1], int(ang[-1] / (2 * np.pi) * ppr))
    ea = np.interp(au, ang, e); ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= omax
    return o[m], a[m]


GRID = np.linspace(0.0, OMAX, NBIN + 1)


def rebin(o, a):
    idx = np.clip(np.digitize(o, GRID) - 1, 0, NBIN - 1)
    v = np.zeros(NBIN)
    np.maximum.at(v, idx, a)
    return v


def phys(im0, fr):
    """phi / rlp proxy / s_max from the image (order domain)."""
    def ck(t0):
        vals = []
        for k in range(1, NH + 1):
            lo, hi = int(0.55 * t0 * max(k - 1, 1) / OMAX * NBIN), int(0.95 * t0 * k / OMAX * NBIN)
            lo, hi = max(lo, 0), min(hi, NBIN)
            if hi - lo < 3:
                continue
            base = np.median(im0[lo:hi]) + 1e-12
            c = int(round(k * t0 / OMAX * NBIN))
            seg = im0[max(c - 2, 0):min(c + 3, NBIN)]
            if seg.size == 0:
                continue
            vals.append(seg.max() / base)
        if not vals:
            return np.nan, np.nan
        return float(np.mean(vals)), float(np.max(vals))
    sO, pO = ck(K["BPFO"]); sI, pI = ck(K["BPFI"])
    return np.log((sI + 1e-9) / (sO + 1e-9)), max(pO, pI)


def build():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return z['X'], z['F'], z['y'], z['fid']
    w = int(0.25 * FS)
    X, F, y, fid_ = [], [], [], []
    for fid, (lab, rpm) in SET.items():
        x = load(fid); band = pick_band(x); fr = rpm / 60.0
        for s in range(0, len(x) - w + 1, w // 2):
            e = band_env(x[s:s + w], band)
            o, a = env_order(e, fr)
            v = rebin(o, a)
            lv = np.log(v + 1e-9)
            lv = (lv - lv.mean()) / (lv.std() + 1e-9)
            # running-median normalised version (window 21 bins)
            pad = np.pad(v, 10, mode="edge")
            med = np.array([np.median(pad[i:i + 21]) for i in range(NBIN)]) + 1e-12
            rn = v / med
            rn = (rn - rn.mean()) / (rn.std() + 1e-9)
            phi, smax = phys(v, fr)
            lrms = np.log(e.std() + 1e-30)
            X.append(np.stack([lv, rn])); F.append([phi, smax, lrms])
            y.append(lab); fid_.append(fid)
    X, F, y, fid_ = np.array(X, np.float32), np.array(F, np.float32), np.array(y), np.array(fid_)
    np.savez_compressed(CACHE, X=X, F=F, y=y, fid=fid_)
    return X, F, y, fid_


class Head(nn.Module):
    """Two conv blocks (local spectral texture) + Transformer encoder over order patches."""

    def __init__(self, dmodel=48, nhead=4, layers=2, nfeat=3, ncls=3):
        super().__init__()
        self.p1 = nn.AvgPool1d(8)            # 480 -> 60
        self.emb = nn.Linear(1, dmodel)
        enc = nn.TransformerEncoderLayer(dmodel, nhead, dim_feedforward=96,
                                         dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(dmodel)
        self.feat = nn.Sequential(nn.Linear(nfeat, 16), nn.ReLU(), nn.Dropout(0.3))
        self.out = nn.Linear(dmodel * 2 + 16, ncls)
        self.bn = nn.BatchNorm1d(16)
        self.emb = nn.Linear(1, dmodel)
        for m in (self.out,):
            nn.init.zeros_(m.bias)

    def forward(self, x, f):
        B = x.shape[0]
        z = self.p1(x)                        # B,2,120
        z = torch.cat([z[:, 0], z[:, 1]], 1)  # B,120  (two channels concatenated)
        t = self.tr(self.emb(z.unsqueeze(-1)))   # B,120,d
        t = self.norm(t)
        t = torch.cat([t.mean(1), t.max(1).values], -1)
        return self.out(torch.cat([t, self.feat(f)], -1))


def run_fold(Xtr, Ftr, ytr, Xte, Fte, epochs=25, dmodel=48, layers=2, head="full", lr=2e-3):
    ncls = len(CLASSES)
    ti = torch.tensor([CLASSES.index(v) for v in ytr])
    net = Head(dmodel=dmodel, layers=layers, ncls=ncls)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(1, (len(ti) + 31) // 32))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    Xt, Ft = torch.tensor(np.asarray(Xtr, np.float32)), torch.tensor(np.asarray(Ftr, np.float32))
    n = len(ti)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            out = net(Xt[b], Ft[b])
            loss = lossf(out, ti[b])
            loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(np.asarray(Xte, np.float32)), torch.tensor(np.asarray(Fte, np.float32))).argmax(1).numpy()
    return [CLASSES[i] for i in out]


def run_fold_hybrid(Xtr, Ftr, ytr, Xte, Fte, phys_w=1.0, epochs=20):
    "Transformer posterior x physics-prior likelihood (phi) = the paper's fusion."
    ti = torch.tensor([CLASSES.index(v) for v in ytr])
    net = Head()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * max(1, (len(ti) + 31) // 32)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    Xt, Ft = torch.tensor(np.asarray(Xtr, np.float32)), torch.tensor(np.asarray(Ftr, np.float32))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(ti))
        for i in range(0, len(ti), 32):
            b = perm[i:i + 32]; opt.zero_grad()
            loss = lossf(net(Xt[b], Ft[b]), ti[b]); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(np.asarray(Xte, np.float32)), torch.tensor(np.asarray(Fte, np.float32)))
        post = torch.softmax(logits, -1).numpy()
    # physics prior: phi = F[:,0] (feat 0 = z-scored log sI/sO): p(inner)/p(outer) = exp(phi)
    phi = np.asarray(Fte)[:, 0]
    prior = np.zeros_like(post)
    prior[:, CLASSES.index("inner")] = 1.0 / (1.0 + np.exp(-phi))
    prior[:, CLASSES.index("outer")] = 1.0 - prior[:, CLASSES.index("inner")]
    prior[:, CLASSES.index("healthy")] = 0.55      # healthy prior floor (class not covered by comb)
    prior[:, CLASSES.index("inner")] *= 0.5
    prior[:, CLASSES.index("outer")] *= 0.5
    fused = np.log(post + 1e-9) + phys_w * np.log(prior + 1e-9)
    return [CLASSES[i] for i in fused.argmax(1)], post


def main():
    t0 = time.time()
    X, F, y, fid_ = build()
    print(f"dataset {X.shape} feats {F.shape} ({time.time()-t0:.0f}s)")
    # RLP: residual of lrms vs healthy baseline in fr
    sp = np.array([SET[f][1] for f in fid_], float)
    hm = y == "healthy"
    p = np.polyfit(sp[hm] / 60.0, F[hm, 2], 1)
    F[:, 1] = F[:, 1]  # smax
    F = np.stack([F[:, 0], F[:, 2] - np.polyval(p, sp / 60.0), np.log(F[:, 1] + 1)], 1).astype(np.float32)
    sd = F[:, 1].std() + 1e-9
    F[:, 1] /= sd
    F[:, 0] /= (F[:, 0].std() + 1e-9)
    F[:, 2] /= (F[:, 2].std() + 1e-9)

    print(f"\n=== LORO, {len(set(fid_))} folds ===")
    yt, yp, per, accs = [], [], {}, []
    for f in sorted(set(fid_)):
        t1 = time.time()
        te = fid_ == f
        pred = run_fold(X[~te], F[~te], y[~te], X[te], F[te])
        a = float(np.mean(np.array(pred) == y[te])); accs.append(a)
        per[f] = dict(label=SET[f][0], n=int(te.sum()), acc=a,
                      pred={c: pred.count(c) for c in CLASSES})
        yt += list(y[te]); yp += pred
        print(f"  {f:4s} {SET[f][0]:8s} n={te.sum():3d} acc={a*100:5.1f}%  "
              f"{ {c: pred.count(c) for c in CLASSES} }  [{time.time()-t1:.0f}s]", flush=True)
    cm = np.zeros((3, 3), int)
    for t_, q_ in zip(yt, yp):
        cm[CLASSES.index(t_), CLASSES.index(q_)] += 1
    acc = np.trace(cm) / cm.sum()
    print(f"\n  pooled acc = {acc*100:.1f}%  (fold mean {np.mean(accs)*100:.1f}%)")
    for i, c in enumerate(CLASSES):
        print(f"    true {c:7s} -> " + "  ".join(f"{CLASSES[j]}:{cm[i,j]:3d}" for j in range(3)))
    out = dict(per_record=per, pooled_acc=float(acc), mean_fold_acc=float(np.mean(accs)),
               confusion=cm.tolist(), classes=CLASSES, n=X.shape[0],
               rlp_base=dict(slope=float(p[0]), icpt=float(p[1])),
               secs=round(time.time() - t0, 1))
    (OUT / "w2_transformer_loro.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", OUT / "w2_transformer_loro.json")


if __name__ == "__main__":
    main()
