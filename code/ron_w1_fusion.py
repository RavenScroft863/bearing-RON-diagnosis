#!/usr/bin/env python3
"""
W1-d -- diagnostic fusion RON + theoretical-order prior (earlier script's P0).

Signal features (all from the 2-4 kHz envelope):
  phi    : envelope-order spectral correlation with a theoretical comb
           {k*BPFO} or {k*BPFI}, log-likelihood-ratio between the two classes
           -> this is the "physics prior / integer-order constraint" term
  e_norm : log envelope RMS  (energy normalisation, kills amplitude bias)
Classifier: nearest class mean over [phi_OR, phi_IR, e_norm] with class weights
            estimated on the training part only.
Protocol: leave-one-file-out over all 12 recordings (all speeds), 3 classes.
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
BAND = (2000.0, 4000.0)
SET = {"97": ("healthy", 1796), "107": ("healthy", 1796),
       "130": ("healthy", 1796), "131": ("healthy", 1773),
       "132": ("healthy", 1750), "133": ("healthy", 1725), "100": ("healthy", 1725),
       "118": ("outer", 1796), "185": ("outer", 1796), "222": ("outer", 1796),
       "135": ("outer", 1796), "105": ("inner", 1797), "169": ("inner", 1796)}
CLASSES = ["healthy", "outer", "inner"]


def load(fid):
    m = sio.loadmat(DATA / f"{fid}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def band_env(x, band=BAND):
    sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def kurt(x):
    x = x - x.mean()
    return float(np.mean(x ** 4) / np.mean(x ** 2) ** 2)


def pick_band(x, bw=1500):
    """IDLF-style band selection by largest spectral kurtosis (per recording)."""
    best = (-1.0, BAND)
    lo = 500
    while lo + bw <= 5900:
        k = kurt(band_env(x, (lo, lo + bw)))
        if k > best[0]:
            best = (k, (float(lo), float(lo + bw)))
        lo += 250
    return best[1], best[0]


def env_order(env, fr, omax=7.0):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0.0, ang[-1], int(ang[-1] / (2 * np.pi) * 200))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= omax
    return o[m], a[m]


def comb_score(o, a, order0, kmax=4, tol=0.06):
    """mean of (peak amplitude) / (local median) at k*order0, averaged over k."""
    base = np.median(a[(o > 1.0) & (o < 6.5)]) + 1e-30
    s = 0.0
    for k in range(1, kmax + 1):
        t = k * order0
        m = np.abs(o - t) <= tol * k
        s += a[m].max() / base if m.any() else 0.0
    return s / kmax


def sample_feats(x, rpm, band):
    fr = rpm / 60.0
    e = band_env(x, band)
    o, a = env_order(e, fr)
    so = comb_score(o, a, K["BPFO"])
    si = comb_score(o, a, K["BPFI"])
    phi = np.log((si + 1e-6) / (so + 1e-6))          # + => inner, - => outer
    en = np.log(e.std() + 1e-30)
    snr = max(so, si)
    return np.array([phi, en, snr]), so, si


def main():
    w = int(0.5 * FS)
    X, y, fid_, rp_ = [], [], [], []
    for fid, (lab, rpm) in SET.items():
        x = load(fid)
        band, kb = pick_band(x)
        print(f"  band {fid}: {band} kurt={kb:.1f}")
        for s in range(0, len(x) - w + 1, w):
            f, so, si = sample_feats(x[s:s + w], rpm, band)
            X.append(f); y.append(lab); fid_.append(fid); rp_.append(rpm)
    X, y, fid_, rp_ = np.array(X), np.array(y), np.array(fid_), np.array(rp_)
    print(f"samples: {X.shape}  classes: { {c: int((y==c).sum()) for c in CLASSES} }")

    # ---- global sanity of the prior term: phi distribution per class
    for c in CLASSES:
        m = y == c
        print(f"  phi({c:7s}): median {np.median(X[m,0]):6.2f}  "
              f"IQR {np.percentile(X[m,0],25):6.2f}..{np.percentile(X[m,0],75):6.2f}")

    # ---- leave-one-file-out
    print(f"\n=== LOFO over {len(set(fid_))} recordings, 3 classes ===")
    yp_all, yt_all = [], []
    per = {}
    for f in sorted(set(fid_)):
        te = fid_ == f
        if not te.any():
            continue
        Xtr, ytr = X[~te], y[~te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        A, B = (Xtr - mu) / sd, (X[te] - mu) / sd
        names = [c for c in CLASSES if (ytr == c).any()]
        C = np.stack([A[ytr == c].mean(0) for c in names])
        d2 = ((B[:, None, :] - C[None]) ** 2).sum(2)
        pred = [names[i] for i in d2.argmin(1)]
        acc = float(np.mean(np.array(pred) == y[te]))
        per[f] = dict(label=SET[f][0], n=int(te.sum()), acc=acc,
                      pred_counts={c: pred.count(c) for c in CLASSES})
        yp_all += pred; yt_all += list(y[te])
        print(f"  file {f:4s} ({SET[f][0]:7s}) n={te.sum():3d} acc={acc*100:5.1f}% "
              f"pred={ {c:pred.count(c) for c in CLASSES} }")
    cm = np.zeros((3, 3), int)
    for t, p in zip(yt_all, yp_all):
        cm[CLASSES.index(t), CLASSES.index(p)] += 1
    acc = np.trace(cm) / cm.sum()
    print(f"\n  pooled accuracy = {acc*100:.1f}%   (n={cm.sum()})")
    for i, c in enumerate(CLASSES):
        print(f"    true {c:7s} -> " + "  ".join(f"{CLASSES[j]}:{cm[i,j]:3d}" for j in range(3)))
    rec = {c: (cm[i, i] / cm[i].sum() if cm[i].sum() else float("nan")) for i, c in enumerate(CLASSES)}
    print("  recall:", {k: round(v * 100, 1) for k, v in rec.items()})

    out = dict(features=["phi_OR_IR_LLR", "log_env_rms", "max_comb_snr"],
               n_samples=int(len(y)), protocol="leave-one-file-out (12 recs, 3 speeds)",
               per_file=per, pooled_acc=float(acc), confusion=cm.tolist(),
               classes=CLASSES, recall={k: float(v) for k, v in rec.items()})
    (OUT / "ron_w1_fusion.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", OUT / "ron_w1_fusion.json")


if __name__ == "__main__":
    main()
