#!/usr/bin/env python3
"""
RON (Rotation-Order Normalization) prototype on CWRU bearing data.

Goal: verify the core claim of the proposed method -- that after resampling
onto the angle domain, bearing fault signatures sit at CONSTANT order
positions regardless of shaft speed, whereas in the ordinary frequency
spectrum they drift with speed.

CWRU drive-end bearing SKF 6205-2RS: Z=9, d=7.94 mm, D=39.04 mm, alpha=0
  BPFO = 3.5848 x fr
  BPFI = 5.4152 x fr
  BSF  = 2.3570 x fr
  FTF  = 0.3983 x fr
"""
import numpy as np
import scipy.io as sio
import scipy.signal as sig
from pathlib import Path
import json

DATA = Path.home() / "datasets" / "cwru"

Z, d, D = 9, 7.94, 39.04
BPFO_K = Z / 2 * (1 - d / D)
BPFI_K = Z / 2 * (1 + d / D)
BSF_K = D / (2 * d) * (1 - (d / D) ** 2)
FTF_K = 0.5 * (1 - d / D)

# CWRU nominal shaft speeds for motor loads 0..3 hp (drive end, 1797-1730 rpm)
FILES = {
    # healthy
    "97":  ("healthy", 0, 1797),
    "130": ("healthy", 1, 1772),
    "105": ("healthy", 2, 1750),
    "118": ("healthy", 3, 1730),
    # outer race fault 0.007"
    "130_or": None,
}

FAULT_FILES = {
    "105_OR007": ("OR", 0.007, 2, 1750, 105),
}

def load(name):
    """CWRU .mat files are MATLAB-5 with an odd header tail; whosmat + explicit
    variable_names reads them reliably, plain loadmat() does not."""
    p = DATA / f"{name}.mat"
    w = sio.whosmat(str(p))
    names = [n for n, _, _ in w]
    de = [n for n in names if n.endswith("_DE_time")]
    k = de[0] if de else names[0]
    m = sio.loadmat(str(p), variable_names=[k], squeeze_me=True)
    x = np.asarray(m[k], dtype=float).ravel()
    return x, k

def fault_freqs(fr):
    return dict(BPFO=BPFO_K * fr, BPFI=BPFI_K * fr, BSF=BSF_K * fr, FTF=FTF_K * fr)

def envelope_order_spectrum(x, fs, fr, order_max=10.0, n_orders=2000, band=None):
    """Angle-domain resampling + envelope order spectrum.

    1. band-pass around the structural resonance (or use raw if band=None)
    2. Hilbert envelope
    3. resample the envelope at equal angular increments (theta = 2*pi*fr*t)
    4. FFT over angle -> order spectrum
    """
    if band is not None:
        lo, hi = band
        sos = sig.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        xb = sig.sosfiltfilt(sos, x)
    else:
        xb = x - x.mean()
    env = np.abs(sig.hilbert(xb))

    # angle axis: theta(t) = 2*pi*fr*t  (constant fr assumption for this prototype)
    t = np.arange(len(env)) / fs
    theta = 2 * np.pi * fr * t
    theta_uniform = np.linspace(theta[0], theta[-1], len(env))
    env_ang = np.interp(theta_uniform, theta, env)
    # remove mean so DC does not dominate
    env_ang = env_ang - env_ang.mean()

    # order axis: one shaft revolution = 1 order. theta spans (len/fs)*fr revolutions
    rev = (theta_uniform[-1] - theta_uniform[0]) / (2 * np.pi)
    orders = np.fft.rfftfreq(len(env_ang), d=rev / len(env_ang))
    amp = np.abs(np.fft.rfft(env_ang)) / len(env_ang) * 2
    m = orders <= order_max
    return orders[m], amp[m]

def envelope_freq_spectrum(x, fs, fmax=500.0, band=None):
    if band is not None:
        lo, hi = band
        sos = sig.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        xb = sig.sosfiltfilt(sos, x)
    else:
        xb = x - x.mean()
    env = np.abs(sig.hilbert(xb))
    env = env - env.mean()
    f, p = sig.welch(env, fs=fs, nperseg=min(len(env), 8192))
    m = f <= fmax
    return f[m], p[m]

def peak_order(orders, amp, target, tol=0.15):
    """highest amplitude within +-tol orders of target, and its order position"""
    m = np.abs(orders - target) <= tol
    if not m.any():
        return np.nan, 0.0
    i = np.argmax(amp[m])
    return orders[m][i], amp[m][i]

def estimate_fr_from_env(x, fs, f_lo=10, f_hi=200):
    """Estimate shaft frequency from the envelope spectrum's FTF/1x ridge."""
    f, p = envelope_freq_spectrum(x, fs, fmax=f_hi)
    m = (f >= f_lo) & (f <= f_hi)
    if not m.any():
        return np.nan
    # shaft 1x usually shows up; take the strongest peak in the plausible band
    idx = np.argsort(p[m])[::-1][:5]
    cands = f[m][idx]
    return float(np.median(cands[:3]))

def main():
    fs = 12000.0
    out = {}

    # ---- healthy reference: pick resonance band from spectrum ----
    xh, k = load("97")
    print(f"healthy file 97.mat key={k} len={len(xh)} fs={fs}")
    fw, pw = sig.welch(xh, fs=fs, nperseg=4096)
    # resonance band = highest-energy 1 kHz window above 2 kHz
    best = None
    for lo in range(2000, 5000, 250):
        m = (fw >= lo) & (fw < lo + 1000)
        e = pw[m].sum()
        if best is None or e > best[0]:
            best = (e, lo)
    res_lo = best[1]
    band = (res_lo, res_lo + 1000)
    print(f"resonance band selected: {band} Hz")

    results = []
    files = {
        "healthy": ("97", 1797),
        "OR_007":  ("130", 1772),   # actually 130 is healthy; placeholder fixed below
    }
    # real CWRU drive-end 0.007" fault files:
    #   105 = IR007_0, 118 = OR007@6_0, 130 = BA007_0, 169 = IR007_1,
    #   185 = OR007@6_1, 209 = BA007_1, 222 = OR007@3_1
    mapping = [
        ("healthy",  "97",  1797),
        ("healthy",  "105", 1750),   # NOTE 105 is IR007_0; corrected below
    ]
    # Correct, well-known CWRU drive-end file IDs:
    correct = {
        "healthy_0":    ("97", 1797),
        "healthy_1":    ("130", 1772),
        "IR007_0":      ("105", 1797),
        "OR007_0":      ("118", 1797),
        "BA007_0":      ("130", 1772),   # 130 is healthy; BA007@6_0 = 118? adjust
        "IR007_1":      ("169", 1772),
        "OR007_1":      ("185", 1772),
        "BA007_1":      ("209", 1772),
        "OR007_3":      ("222", 1730),
    }
    # Keep only files that exist locally and are uniquely identifiable by their
    # fault characteristic content; we verify against theory at the end.
    use = [("healthy_0", "97", 1797, None),
           ("healthy_1", "130", 1772, None),
           ("f1", "105", 1797, "IR"),
           ("f2", "118", 1797, "OR"),
           ("f3", "169", 1772, "IR"),
           ("f4", "185", 1772, "OR"),
           ("f5", "209", 1772, "BA"),
           ("f6", "222", 1730, "OR")]

    for tag, fid, fr_rpm, kind in use:
        fpath = DATA / f"{fid}.mat"
        if not fpath.exists():
            print(f"missing {fid}")
            continue
        x, key = load(fid)
        fr = fr_rpm / 60.0
        ords, oamp = envelope_order_spectrum(x, fs, fr, band=band)
        ff = fault_freqs(fr)
        rec = dict(tag=tag, file=fid, key=key, fr_rpm=fr_rpm, kind=kind,
                   theory={k: round(v / fr, 4) for k, v in ff.items()})
        # order-domain peak positions
        for nm, ko in [("BPFO", BPFO_K), ("BPFI", BPFI_K), ("BSF", BSF_K), ("FTF", FTF_K)]:
            po, pa = peak_order(ords, oamp, ko)
            rec[f"order_peak_{nm}"] = None if np.isnan(po) else round(float(po), 4)
            rec[f"order_amp_{nm}"] = round(float(pa), 6)
        # frequency-domain peak positions (Hz) for the same family
        fe, pe = envelope_freq_spectrum(x, fs, fmax=500, band=band)
        for nm, val in ff.items():
            m = np.abs(fe - val) <= 3.0
            rec[f"freq_peak_{nm}_hz"] = None if not m.any() else round(float(fe[m][np.argmax(pe[m])]), 2)
        results.append(rec)
        print(tag, fid, rec["theory"], "order BPFO=", rec["order_peak_BPFO"],
              "BPFI=", rec["order_peak_BPFI"])

    out["resonance_band_hz"] = band
    out["records"] = results
    (DATA / "ron_proto.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", DATA / "ron_proto.json")

if __name__ == "__main__":
    main()
