#!/usr/bin/env python3
"""
W1-d  --  IDLF (kurtosis-band) + RON order-domain theoretical-comb features
           + rotation-load physics consistency (RLP) decision fusion.

Real CWRU data, 13 recordings, 3 speed groups (1725/1750/1773/1796/1797 rpm).

Per sample (0.5 s window):
  band        : per-recording IDLF band (max spectral kurtosis, 1.5 kHz wide)
  s_O, s_I    : mean over 1..8 harmonics of  local-median-normalised envelope
                amplitude at k*BPFO / k*BPFI on the SHAFT-ANGLE axis (RON)
  phi         : log(s_I / s_O)        -> inner- vs outer-fault evidence
  E           : log envelope RMS      -> fault energy (healthy is ~0 here)
  RLP         : residual of E against the speed-load reference E_ref(rpm)
                (healthy baseline fit, linear in fr), used only to veto
                "energy rise without a comb" -> coal-flow load transients
Classifier: nearest class mean over [phi, RLP, s_max] trained per fold.

Protocol: leave-one-recording-out (LORO), 3 classes.
"""
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as sig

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
NH = 8


def load(fid):
    m = sio.loadmat(DATA / f"{fid}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def band_env(x, band):
    sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def kurt(x):
    x = x - x.mean()
    return float(np.mean(x ** 4) / np.mean(x ** 2) ** 2)


def pick_band(x, bw=1500, fmin=500, fmax=5900, step=250):
    best = (-1.0, (2000.0, 4000.0))
    lo = fmin
    while lo + bw <= fmax:
        k = kurt(band_env(x, (lo, lo + bw)))
        if k > best[0]:
            best = (k, (float(lo), float(lo + bw)))
        lo += step
    return best[1], best[0]


def env_order(env, fr, omax=15.0, ppr=400):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0.0, ang[-1], int(ang[-1] / (2 * np.pi) * ppr))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= omax
    return o[m], a[m]


def comb_k(o, a, order0, kmax=NH, tol=0.10):
    """local-median-normalised amplitude at k*order0, k = 1..kmax (drop empty k)."""
    v = []
    for k in range(1, kmax + 1):
        lo = order0 * 0.55 * max(k - 1, 1)
        hi = order0 * 0.95 * k
        m0 = (o > lo) & (o < hi)
        if not m0.any():
            continue
        base = np.median(a[m0]) + 1e-30
        m = np.abs(o - k * order0) <= tol * k
        if m.any():
            v.append(a[m].max() / base)
    if not v:
        return np.nan, np.nan
    return float(np.mean(v)), float(np.max(v))


def sample(x, rpm, band):
    fr = rpm / 60.0
    e = band_env(x, band)
    o, a = env_order(e, fr)
    sO, pkO = comb_k(o, a, K["BPFO"])
    sI, pkI = comb_k(o, a, K["BPFI"])
    phi = float(np.log((sI + 1e-9) / (sO + 1e-9)))
    E = float(np.log(e.std() + 1e-30))
    smax = float(np.nanmax([sO, sI]))
    return phi, E, smax, sO, sI


def main():
    w = int(0.5 * FS)
    rec = {}
    for fid, (lab, rpm) in SET.items():
        x = load(fid)
        band, kb = pick_band(x)
        rows = []
        for s in range(0, len(x) - w + 1, w):
            rows.append(sample(x[s:s + w], rpm, band))
        R = np.array(rows)
        rec[fid] = dict(label=lab, rpm=rpm, band=[int(v) for v in band], kurt=round(kb, 2),
                        phi=R[:, 0], E=R[:, 1], smax=R[:, 2], sO=R[:, 3], sI=R[:, 4])
        print(f"  {fid:4s} {lab:8s} {rpm} band={band} k={kb:5.2f} "
              f"phi={np.median(R[:,0]):6.2f} E={np.median(R[:,1]):6.3f} smax={np.nanmedian(R[:,2]):7.1f}")

    # ---------------- RLP reference: healthy E vs shaft frequency -------------
    h = [(SET[f][1] / 60.0, float(np.median(rec[f]["E"]))) for f in rec if SET[f][0] == "healthy"]
    fr_h = np.array([a for a, _ in h]); E_h = np.array([b for _, b in h])
    p = np.polyfit(fr_h, E_h, 1)
    sd = float(np.std(E_h - np.polyval(p, fr_h)) + 1e-9)
    print(f"\nRLP healthy baseline: E = {p[0]:.3f}*fr + {p[1]:.3f}   sd(resid)={sd:.3f}")

    phi, E, SM, y, fid_ = [], [], [], [], []
    for f, r in rec.items():
        phi.append(r["phi"]); E.append(r["E"]); SM.append(r["smax"])
        y += [r["label"]] * len(r["phi"]); fid_ += [f] * len(r["phi"])
    phi, E, SM = np.concatenate(phi), np.concatenate(E), np.concatenate(SM)
    y, fid_ = np.array(y), np.array(fid_)
    sp = np.array([SET[f][1] for f in fid_])
    rlp = E - np.polyval(p, sp / 60.0)
    X = np.stack([phi, rlp, np.log(np.nan_to_num(SM, nan=1.0) + 1.0)], 1)
    X = np.nan_to_num(X)
    print(f"samples {X.shape}  classes "
          f"{ {c: int((y==c).sum()) for c in CLASSES} }")
    for c in CLASSES:
        m = y == c
        print(f"  phi({c:7s}) median {np.median(X[m,0]):6.2f} | "
              f"rlp median {np.median(X[m,1]):6.2f} | smax {np.expm1(np.median(X[m,2])):7.1f}")

    print(f"\n=== LORO over {len(set(fid_))} recordings ===")
    yt, yp, per, accs = [], [], {}, []
    for f in sorted(set(fid_)):
        te = fid_ == f
        Xtr, ytr = X[~te], y[~te]
        mu, sd_ = Xtr.mean(0), Xtr.std(0) + 1e-8
        A, B = (Xtr - mu) / sd_, (X[te] - mu) / sd_
        names = [c for c in CLASSES if (ytr == c).any()]
        C = np.stack([A[ytr == c].mean(0) for c in names])
        pred = [names[i] for i in ((B[:, None] - C[None]) ** 2).sum(2).argmin(1)]
        a = float(np.mean(np.array(pred) == y[te]))
        accs.append(a)
        per[f] = dict(label=SET[f][0], n=int(te.sum()), acc=a,
                      pred={c: pred.count(c) for c in CLASSES})
        yt += list(y[te]); yp += pred
        print(f"  {f:4s} {SET[f][0]:8s} n={te.sum():3d} acc={a*100:5.1f}%  "
              f"{ {c: pred.count(c) for c in CLASSES} }")
    cm = np.zeros((3, 3), int)
    for t_, q_ in zip(yt, yp):
        cm[CLASSES.index(t_), CLASSES.index(q_)] += 1
    acc = np.trace(cm) / cm.sum()
    print(f"\n  pooled acc = {acc*100:.1f}%  (per-recording mean {np.mean(accs)*100:.1f}%)")
    for i, c in enumerate(CLASSES):
        print(f"    true {c:7s} -> " + "  ".join(f"{CLASSES[j]}:{cm[i,j]:3d}" for j in range(3))
              + f"   recall {cm[i,i]/cm[i].sum()*100:5.1f}%")

    out = dict(config=dict(fs=FS, window_s=0.5, kmax=NH, band_pick="kurtosis 1.5kHz",
                           rlp_baseline=dict(slope=float(p[0]), icpt=float(p[1]), sd=sd)),
               features=["phi", "rlp", "log_smax"],
               records={f: dict(label=r["label"], rpm=r["rpm"], band=r["band"], kurt=r["kurt"])
                        for f, r in rec.items()},
               loro=dict(per_record=per, pooled_acc=float(acc),
                         mean_rec_acc=float(np.mean(accs)), confusion=cm.tolist(),
                         classes=CLASSES))
    (OUT / "w1_fusion_v2.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", OUT / "w1_fusion_v2.json")


if __name__ == "__main__":
    main()
