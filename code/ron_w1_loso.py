#!/usr/bin/env python3
"""
W1-c -- cross-speed transfer, leave-one-speed-out (LOSO), on REAL CWRU data.

Protocol: features are computed in the ORDER domain only (envelope-order
spectrum of the 2-4 kHz resonance band, rebinned to fixed order bins, then
per-sample max-normalised). Classifier = nearest class mean in the normalised
order-feature space (stand-in for the DL head; no training cost).

Three protocols:
  P1 raw-frequency baseline : same features but on the Hz axis, fixed Hz grid
  P2 order-domain features  : RON features, LOSO by shaft speed
  P3 leave-one-FILE-out     : hardest setting, same speed sometimes absent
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

SET = {  # fid: (label, rpm)
    "97": ("healthy", 1796), "130": ("healthy", 1796), "131": ("healthy", 1773),
    "132": ("healthy", 1750), "133": ("healthy", 1725), "100": ("healthy", 1725),
    "118": ("outer", 1796), "185": ("outer", 1796), "222": ("outer", 1796),
    "135": ("outer", 1796),
    "105": ("inner", 1797), "169": ("inner", 1796),
}
CLASSES = ["healthy", "outer", "inner"]


def load(fid):
    m = sio.loadmat(DATA / f"{fid}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def band_env(x, fs=FS, band=BAND):
    sos = sig.butter(4, list(band), btype="band", fs=fs, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def env_order(env, fr, fs=FS, omax=15.0):
    t = np.arange(len(env)) / fs
    ang = 2 * np.pi * fr * t
    au = np.linspace(0.0, ang[-1], int(ang[-1] / (2 * np.pi) * 256))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= omax
    return o[m], a[m]


def env_hz(env, fs=FS, fmax=460.0):
    e = env - env.mean()
    f, p = sig.welch(e, fs=fs, nperseg=min(len(e), 8192))
    m = f <= fmax
    return f[m], np.sqrt(p[m])


GRID_O = np.linspace(0.5, 15.0, 117)     # 1/8 order bins
GRID_F = np.linspace(20.0, 460.0, 111)   # 4 Hz bins


def rebin(ax, amp, grid):
    idx = np.digitize(ax, grid) - 1
    v = np.zeros(len(grid) - 1)
    for i in np.unique(idx):
        if 0 <= i < len(v):
            sel = idx == i
            v[i] = amp[sel].max()
    return v / (v.max() + 1e-30)


def features(x, rpm, domain):
    fr = rpm / 60.0
    e = band_env(x)
    if domain == "order":
        o, a = env_order(e, fr)
        return rebin(o, a, GRID_O)
    f, a = env_hz(e)
    return rebin(f, a, GRID_F)


def build(domain):
    X, y, sp, fid_ = [], [], [], []
    w = int(0.5 * FS)
    for fid, (lab, rpm) in SET.items():
        x = load(fid)
        for s in range(0, len(x) - w + 1, w):
            X.append(features(x[s:s + w], rpm, domain))
            y.append(lab); sp.append(rpm); fid_.append(fid)
    return np.array(X), np.array(y), np.array(sp), np.array(fid_)


def ncm(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    names = [c for c in CLASSES if (ytr == c).any()]
    C = np.stack([A[ytr == c].mean(0) for c in names])
    d = ((B[:, None, :] - C[None]) ** 2).sum(2)
    return [names[i] for i in d.argmin(1)]


def report(tag, yt, yp):
    cm = np.zeros((3, 3), int)
    for t, p in zip(yt, yp):
        cm[CLASSES.index(t), CLASSES.index(p)] += 1
    acc = np.trace(cm) / cm.sum() if cm.sum() else 0
    print(f"  [{tag}] n={cm.sum():4d} acc={acc*100:5.1f}%  "
          + "  ".join(f"true-{c}:{'/'.join(str(v) for v in cm[i])}" for i, c in enumerate(CLASSES)))
    return acc, cm


def main():
    res = {}
    for domain in ("freq", "order"):
        X, y, sp, fid = build(domain)
        print(f"\n########## domain = {domain}  (features {X.shape})")
        # P2: leave-one-speed-out
        accs = []
        for s in sorted(set(sp)):
            te = sp == s
            yp = ncm(X[~te], y[~te], X[te])
            a, cm = report(f"LOSO speed {s}rpm", y[te], yp)
            accs.append(a)
        res[f"{domain}_loso_speed"] = dict(mean_acc=float(np.mean(accs)),
                                           per_speed=dict(zip(map(str, sorted(set(sp))),
                                                              map(float, accs))))
        print(f"  -> mean LOSO-speed acc = {np.mean(accs)*100:.1f}%")
        # P3: leave-one-file-out
        accs2 = []
        for f in sorted(set(fid)):
            te = fid == f
            if not te.any():
                continue
            yp = ncm(X[~te], y[~te], X[te])
            a, _ = report(f"LOFO file {f}", y[te], yp)
            accs2.append(a)
        res[f"{domain}_lofo"] = dict(mean_acc=float(np.mean(accs2)))
        print(f"  -> mean LOFO acc = {np.mean(accs2)*100:.1f}%")
        # P4: train 1796 -> test others (paper's main protocol)
        te = sp != 1796
        if te.any():
            yp = ncm(X[~te], y[~te], X[te])
            a, cm = report("train 1796 -> test 1725/1750/1773", y[te], yp)
            res[f"{domain}_fixed_train"] = dict(acc=float(a), confusion=cm.tolist())
    (OUT / "ron_w1_loso.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", OUT / "ron_w1_loso.json")


if __name__ == "__main__":
    main()
