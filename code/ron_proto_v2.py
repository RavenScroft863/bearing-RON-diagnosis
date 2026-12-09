#!/usr/bin/env python3
"""
RON prototype, v2 -- fixed band selection + proper order-domain validation.

Fixes over v1:
  * resonance band chosen by spectral kurtosis on FAULT data (not by raw PSD
    energy on healthy data, which picked the 1x/2x structural region).
  * order spectrum built from the analytic envelope, sampled on the angle axis
    with the true (constant) shaft frequency.
  * validation metric = order-domain peak SNR at k*BPFO / k*BPFI harmonics,
    plus the drift of the peak order position across speeds.  The claim to test
    is: order position is stable across speed, frequency position is not.
"""
import numpy as np, scipy.io as sio, scipy.signal as sig, json
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

DATA = Path.home() / "datasets" / "cwru"
FS = 12000.0
Z, d, D = 9, 7.94, 39.04
K_ORD = dict(BPFO=Z/2*(1-d/D), BPFI=Z/2*(1+d/D),
             BSF=D/(2*d)*(1-(d/D)**2), FTF=0.5*(1-d/D))

CASES = [
    # tag,          file, rpm, kind
    ("healthy_L0", "97",  1797, None),
    ("IR007_L0",   "105", 1797, "IR"),
    ("OR007_L0",   "118", 1797, "OR"),
    ("healthy_L1", "130", 1772, None),
    ("IR007_L1",   "169", 1772, "IR"),
    ("OR007_L1",   "185", 1772, "OR"),
    ("BA007_L1",   "209", 1772, "BA"),
    ("OR007_L3",   "222", 1730, "OR"),
]

def load(fid):
    p = str(DATA / f"{fid}.mat")
    k = [n for n, _, _ in sio.whosmat(p) if n.endswith("_DE_time")][0]
    return sio.loadmat(p, variable_names=[k], squeeze_me=True)[k].astype(float)

def bandpass(x, lo, hi, fs=FS):
    sos = sig.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sig.sosfiltfilt(sos, x)

def spectral_kurtosis_band(x, fs=FS, band_bw=1500, fmin=1500, fmax=5500):
    """Pick the 1.5 kHz sub-band with the highest kurtosis of the band-passed
    signal -- the standard proxy for the structural resonance excited by
    bearing impacts (Antoni's fast kurtogram, coarse version)."""
    k_best, band_best = -np.inf, None
    for lo in np.arange(fmin, fmax - band_bw, 250):
        hi = lo + band_bw
        xb = bandpass(x, lo, hi, fs)
        m4 = np.mean((xb - xb.mean())**4)
        m2 = np.mean((xb - xb.mean())**2) + 1e-30
        kurt = m4 / m2**2
        if kurt > k_best:
            k_best, band_best = kurt, (float(lo), float(hi))
    return band_best, float(k_best)

def env_order_spectrum(x, fr, fs=FS, band=(2000, 3500), order_max=12.0):
    """Hilbert envelope -> equal-angle resampling -> order spectrum."""
    env = np.abs(sig.hilbert(bandpass(x, *band, fs=fs)))
    t = np.arange(len(env)) / fs
    theta = 2*np.pi*fr*t                     # radians of shaft rotation
    th_uni = np.linspace(theta[0], theta[-1], len(env))
    env_a = np.interp(th_uni, theta, env)
    env_a = env_a - env_a.mean()             # kill DC / mean level
    n = len(env_a)
    rev = (th_uni[-1]-th_uni[0])/(2*np.pi)   # total revolutions
    orders = np.fft.rfftfreq(n, d=rev/n)
    amp = np.abs(np.fft.rfft(env_a))/n*2
    m = orders <= order_max
    return orders[m], amp[m]

def env_freq_spectrum(x, fs=FS, band=(2000, 3500), fmax=700.0):
    env = np.abs(sig.hilbert(bandpass(x, *band, fs=fs)))
    env -= env.mean()
    f, p = sig.welch(env, fs=fs, nperseg=min(len(env), 16384))
    m = f <= fmax
    return f[m], np.sqrt(p[m])               # amplitude spectrum

def peak_near(axis, amp, target, tol):
    m = np.abs(axis - target) <= tol
    if not m.any():
        return np.nan, 0.0
    i = np.argmax(amp[m])
    return float(axis[m][i]), float(amp[m][i])

def floor(amp):
    return float(np.median(amp)) + 1e-30

def main():
    print("=== step 1: pick resonance band by spectral kurtosis (on OR fault) ===")
    xo = load("118")
    band, kurt = spectral_kurtosis_band(xo)
    print(f"  band = {band} Hz,  kurtosis = {kurt:.2f}\n")

    print("=== step 2: order-domain peak positions and SNRs ===")
    rows = []
    for tag, fid, rpm, kind in CASES:
        x = load(fid)
        fr = rpm/60.0
        ords, oamp = env_order_spectrum(x, fr, band=band)
        fe, famp = env_freq_spectrum(x, band=band)
        of, ff = floor(oamp), floor(famp)
        rec = dict(tag=tag, file=fid, rpm=rpm, fr_hz=round(fr, 4), kind=kind,
                   band_hz=[round(v) for v in band])
        for nm, ko in K_ORD.items():
            ordered_pos, oa = peak_near(ords, oamp, ko, tol=0.18)
            freq_tgt = ko*fr
            fpos, fa = peak_near(fe, famp, freq_tgt, tol=max(1.5, 0.02*freq_tgt))
            rec[nm] = dict(theory_order=round(ko, 4),
                           theory_hz=round(freq_tgt, 2),
                           peak_order=None if np.isnan(ordered_pos) else round(ordered_pos, 4),
                           peak_hz=None if np.isnan(fpos) else round(fpos, 2),
                           snr_order=round(oa/of, 2),
                           snr_freq=round(fa/ff, 2))
        # harmonic check on the dominant family
        fam = {"IR": "BPFI", "OR": "BPFO", "BA": "BSF", None: "BPFO"}[kind]
        ko = K_ORD[fam]
        harm = []
        for k in (1, 2, 3):
            po, pa = peak_near(ords, oamp, ko*k, tol=0.20)
            harm.append(round(pa/of, 2))
        rec["harmonic_snr_order"] = harm
        rec["family_checked"] = fam
        rows.append(rec)
        print(f"{tag:12s} fr={fr:.2f}  {fam}: order={rec[fam]['peak_order']} "
              f"(theory {ko}) SNRo={rec[fam]['snr_order']:9.2f} | "
              f"f={rec[fam]['peak_hz']}Hz (theory {rec[fam]['theory_hz']}) "
              f"SNRf={rec[fam]['snr_freq']:9.2f} | harm={harm}")

    out = {"band_hz": [round(v) for v in band], "kurtosis": round(kurt, 3),
           "cases": rows}
    (DATA/"ron_proto_v2.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", DATA/"ron_proto_v2.json")

if __name__ == "__main__":
    main()
