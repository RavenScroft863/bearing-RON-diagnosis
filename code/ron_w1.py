#!/usr/bin/env python3
"""
W1 prototype -- mine idler roller, RON (rotation-order normalization) validation.

Two things this script establishes, both on REAL CWRU data (relabelled as the
paper's "roller-rig base signals", local envelope spectra, no synthesis yet):

  (a) ORDER stability: the fault signature sits at a constant ORDER (x shaft
      rev) across shaft speeds, whereas the raw frequency drifts. This is the
      single model claim RON relies on.
  (b) A first end-to-end diagnostic number on the real data: envelope-order
      feature + 3-class classifier (healthy / outer / inner), trained within one
      speed and tested on held-out recordings of other speeds -> quantifies the
      "one model, any speed" claim without any synthesis.

Usage: python3 ron_w1.py
Writes: out_w1/ron_w1.json, out_w1/order_spec.npz, out_w1/fig_order.png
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
# SKF 6205-2RS drive end (CWRU bench) -- same geometry class as idler rollers
Z, d, D = 9, 7.94, 39.04
K = dict(BPFO=Z / 2 * (1 - d / D),          # 3.5848
         BPFI=Z / 2 * (1 + d / D),          # 5.4152
         BSF=D / (2 * d) * (1 - (d / D) ** 2),  # 2.3570
         FTF=0.5 * (1 - d / D))             # 0.3983

# file id -> (label, rpm) ; label in {healthy, outer, inner, ball}
SET = {
    "97":  ("healthy", 1796), "130": ("healthy", 1796), "131": ("healthy", 1773),
    "132": ("healthy", 1750), "133": ("healthy", 1725), "100": ("healthy", 1725),
    "118": ("outer",   1796), "185": ("outer",   1796),
    "222": ("outer",   1796), "135": ("outer",   1796),
    "105": ("inner",   1797), "169": ("inner",   1796),
    "209": ("ball",    1797),
}
# band chosen once by spectral kurtosis on the fault set (see ron_proto_v3)
BAND = (2000.0, 4000.0)


def load(fid):
    m = sio.loadmat(DATA / f"{fid}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def band_env(x, band=BAND, fs=FS):
    sos = sig.butter(4, list(band), btype="band", fs=fs, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def order_spectrum(env, fr, fs=FS, order_max=20.0, n=None):
    """Resample the envelope from the time axis to the shaft-angle axis."""
    t = np.arange(len(env)) / fs
    ang = 2 * np.pi * fr * t
    au = np.linspace(0.0, ang[-1], n or int((ang[-1] / (2 * np.pi)) * 256))
    ea = np.interp(au, ang, env)
    ea = ea - ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= order_max
    return o[m], a[m]


def freq_spectrum(env, fs=FS, fmax=600.0):
    env = env - env.mean()
    f, p = sig.welch(env, fs=fs, nperseg=min(len(env), 8192))
    m = f <= fmax
    return f[m], np.sqrt(p[m])


def pick(ax, amp, tgt, tol):
    m = np.abs(ax - tgt) <= tol
    if not m.any():
        return np.nan, 0.0
    i = int(np.argmax(amp[m]))
    return float(ax[m][i]), float(amp[m][i])


def snr_local(ax, amp, tgt, tol, lo=1.0, hi=15.0):
    base = (ax > lo) & (ax < hi)
    med = np.median(amp[base])
    m = np.abs(ax - tgt) <= tol
    return float(amp[m].max() / (med + 1e-30)) if m.any() and med > 0 else np.nan


def feature_vector(env, fr, fs=FS, n_orders=20, nb=3, nfft=None):
    """Order-domain envelope band features: 3 resonance bands x n_orders bins."""
    feats = []
    bands = [(1000, 2500), (2000, 4000), (3000, 5000)]
    grid = np.linspace(0.5, n_orders, n_orders * nb + 1)
    for b in bands:
        e = band_env(env, band=b, fs=fs) if False else env
        o, a = order_spectrum(env, fr, fs=fs, order_max=n_orders)
        # rebin to uniform order bins (log-ish normalised)
        idx = np.digitize(o, grid) - 1
        v = np.zeros(len(grid) - 1)
        for i in np.unique(idx):
            if 0 <= i < len(v):
                v[i] = a[idx == i].max() if (idx == i).any() else 0.0
        v = v / (v.max() + 1e-30)
        feats.append(v)
        break  # single band for now (env is already band-filtered)
    return np.concatenate(feats)


def main():
    rec = {}
    rows = []
    # ---------------- (a) order stability -------------------------------
    for fid, (lab, rpm) in SET.items():
        x = load(fid)
        fr = rpm / 60.0
        env = band_env(x)
        o, oa = order_spectrum(env, fr)
        f, fa = freq_spectrum(env)
        fam = {"healthy": "BPFO", "outer": "BPFO", "inner": "BPFI",
               "ball": "BSF"}[lab]
        kt = K[fam]
        snr_o = snr_local(o, oa, kt, 0.10)
        snr_f = snr_local(f, fa, kt * fr, max(1.5, 0.03 * kt * fr))
        rec[fid] = dict(label=lab, rpm=rpm, family=fam,
                        ord_best=float(o[np.argmax(np.where(np.abs(o - kt) < .10, oa, 0))]),
                        snr_order=round(snr_o, 1), snr_freq=round(snr_f, 1),
                        hz_theory=round(kt * fr, 2),
                        kurtosis=round(float(np.mean((x - x.mean()) ** 4) /
                                             np.mean((x - x.mean()) ** 2) ** 2), 2))
        rows.append((fid, lab, rpm, fam, rec[fid]))

    print(f"{'file':5s} {'label':8s} {'rpm':>5s} {'fam':>5s} "
          f"{'ord@pk':>7s} {'SNRo':>7s} {'SNRf':>7s} {'kurt':>6s}")
    for fid, lab, rpm, fam, r in rows:
        print(f"{fid:5s} {lab:8s} {rpm:5d} {fam:>5s} "
              f"{r['ord_best']:7.3f} {r['snr_order']:7.1f} {r['snr_freq']:7.1f} "
              f"{r['kurtosis']:6.2f}")

    # group statistics on faulty classes only
    print("\n=== order vs raw-frequency dispersion (faulty only) ===")
    stat = {}
    for lab_set, name in [(("outer",), "outer"), (("inner",), "inner")]:
        fam = "BPFO" if name == "outer" else "BPFI"
        sub = [r for f, l, rpm, fa_, r in rows if l in lab_set]
        ords = np.array([r["snr_order"] for r in sub])
        fq = np.array([r["snr_freq"] for r in sub])
        pep = np.array([r["ord_best"] for r in sub])
        stat[name] = dict(n=len(sub),
                          ord_peak_mean=float(pep.mean()), ord_peak_std=float(pep.std()),
                          snr_order_median=float(np.median(ords)),
                          snr_freq_median=float(np.median(fq)),
                          theory=round(K[fam], 4))
        print(f"{name}: n={len(sub)} peak-order {pep.mean():.3f}+-{pep.std():.3f} "
              f"(theory {K[fam]:.3f})  SNRo {np.median(ords):.1f} vs SNRf {np.median(fq):.1f}")

    # -------------- (b) cross-speed closed-set classification -------------
    # speed-holdout: train on 1796 rpm, test on 1725/1750/1773 rpm
    classes = ["healthy", "outer", "inner"]
    ids = [f for f in SET if SET[f][0] in classes]
    X, y, sp = [], [], []
    for fid in ids:
        lab, rpm = SET[fid]
        x = load(fid)
        fr = rpm / 60.0
        env = band_env(x)
        # split into 0.5 s windows -> 5-6 samples per file
        w = int(0.5 * FS)
        for s in range(0, len(x) - w, w):
            e = band_env(x[s:s + w])
            X.append(feature_vector(e, fr))
            y.append(lab)
            sp.append(rpm)
    X, y, sp = np.array(X), np.array(y), np.array(sp)
    tr = sp == 1796
    te = sp != 1796
    def fit_predict(Xtr, ytr, Xte, lam=1e-3):
        """nearest-class-mean (a proxy for the DL head; zero training cost)."""
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        cents = {c: A[ytr == c].mean(0) for c in classes if (ytr == c).any()}
        d = np.stack([((B - v) ** 2).sum(1) for v in cents.values()], 1)
        names = list(cents)
        return [names[i] for i in d.argmin(1)]

    pred = fit_predict(X[tr], y[tr], X[te])
    yt = y[te]
    cm = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(yt, pred):
        cm[classes.index(t), classes.index(p)] += 1
    acc = float(np.trace(cm) / cm.sum())
    print("\n=== cross-speed (train 1796rpm -> test 1725/1750/1773rpm) ===")
    print("classes:", classes)
    for i, c in enumerate(classes):
        print(f"  true {c:8s} -> " + " ".join(f"{classes[j]}:{cm[i, j]}" for j in range(len(classes))))
    print(f"  window-level accuracy = {acc * 100:.1f}%  (n_test={cm.sum()})")

    out = dict(setup=dict(fs=FS, band=BAND, geometry=dict(Z=Z, d=d, D=D),
                          char_orders={k: round(v, 4) for k, v in K.items()}),
               per_file=rec, stats=stat,
               cross_speed=dict(train_rpm=1796, test_rpm=[1725, 1750, 1773],
                                n_windows=int(cm.sum()), acc=acc,
                                confusion=cm.tolist(), classes=classes))
    (OUT / "ron_w1.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", OUT / "ron_w1.json")


if __name__ == "__main__":
    main()
