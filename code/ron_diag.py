#!/usr/bin/env python3
"""Diagnose whether the envelope order spectrum actually separates healthy
from faulty CWRU recordings, and whether the fault harmonics (k*BPFO) show up.
"""
import numpy as np, scipy.io as sio, scipy.signal as sig, json
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

DATA = Path.home() / "datasets" / "cwru"
Z, d, D = 9, 7.94, 39.04
BPFO_K = Z/2*(1-d/D); BPFI_K = Z/2*(1+d/D); BSF_K = D/(2*d)*(1-(d/D)**2)

# CWRU drive-end, 0.007" faults, load 0 (1797 rpm) and load 1 (1772 rpm)
CASES = [
    ("healthy_L0", "97",  1797, None),
    ("IR007_L0",   "105", 1797, "IR"),
    ("OR007_L0",   "118", 1797, "OR"),
    ("healthy_L1", "130", 1772, None),
    ("IR007_L1",   "169", 1772, "IR"),
    ("OR007_L1",   "185", 1772, "OR"),
    ("BA007_L1",   "209", 1772, "BA"),
    ("OR007_L3",   "222", 1730, "OR"),
]
FS = 12000.0

def load(fid):
    p = str(DATA / f"{fid}.mat")
    k = [n for n, _, _ in sio.whosmat(p) if n.endswith("_DE_time")][0]
    return sio.loadmat(p, variable_names=[k], squeeze_me=True)[k].astype(float), k

def bp(x, lo, hi, fs=FS):
    sos = sig.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sig.sosfiltfilt(sos, x)

def env_spectrum(x, fs=FS, fmax=1200, band=(2000, 3000)):
    e = np.abs(sig.hilbert(bp(x, *band, fs=fs)))
    e -= e.mean()
    f, p = sig.welch(e, fs=fs, nperseg=min(len(e), 16384))
    m = f <= fmax
    return f[m], p[m]

def main():
    # 1) find the resonance band from HEALTHY-only data, and check band energy
    xh, _ = load("97")
    fw, pw = sig.welch(xh, fs=FS, nperseg=8192)
    print("Healthy spectrum band energies (kHz window, sum of PSD):")
    for lo in range(1000, 5000, 500):
        m = (fw >= lo) & (fw < lo+500)
        print(f"  {lo/1000:.1f}-{(lo+500)/1000:.1f} kHz : {pw[m].sum():.3e}")
    # settle on the 2-3 kHz band used in the prototype
    print()

    rows = []
    for tag, fid, rpm, kind in CASES:
        x, key = load(fid)
        fr = rpm/60.0
        f, p = env_spectrum(x)
        base = np.median(p[(f > 5) & (f < 1200)]) + 1e-20
        rec = dict(tag=tag, file=fid, fr_hz=round(fr, 3), kind=kind,
                   theory_hz=dict(BPFO=round(BPFO_K*fr, 2),
                                  BPFI=round(BPFI_K*fr, 2),
                                  BSF=round(BSF_K*fr, 2)))
        # search SNR at k*BPFO and k*BPFI
        for fam, K in (("BPFO", BPFO_K), ("BPFI", BPFI_K)):
            vals = []
            for k in (1, 2, 3):
                tgt = K*fr*k
                m = np.abs(f-tgt) <= max(2.0, 0.02*tgt)
                vals.append(None if not m.any() else float(p[m].max()/base))
            rec[f"snr_{fam}_k1"] = None if vals[0] is None else round(vals[0], 1)
            rec[f"snr_{fam}_harm"] = None if any(v is None for v in vals) else \
                [round(v, 1) for v in vals]
        # broadband envelope energy ratio (fault indicator independent of order)
        e = p[(f > 50) & (f < 1000)].sum()
        rec["env_band_energy"] = round(float(e), 6)
        rows.append(rec)
        print(f"{tag:12s} fr={fr:.2f}Hz  SNRo<BPFO>={rec['snr_BPFO_k1']}  "
              f"SNR<BPFI>={rec['snr_BPFI_k1']}  envE={rec['env_band_energy']:.3e}")

    out = {"cases": rows}
    (DATA/"ron_diag.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", DATA/"ron_diag.json")

if __name__ == "__main__":
    main()
