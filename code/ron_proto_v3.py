#!/usr/bin/env python3
"""
RON prototype v3 -- final validation on CWRU with CORRECT health / fault split.

CWRU drive-end file IDs actually verified by reading the files:
  healthy (baseline, no fault):  97, 100, 131, 132, 133
  0.007" faults:  105 = IR, 118 = OR@6, 169 = IR(L1), 185 = OR@6(L1),
                  209 = BA(L1), 222 = OR@3(L3), 135 = ? (generic 007 set)

The question this script answers:
  Does the fault signature land at a CONSTANT ORDER across different shaft
  speeds?  Compare the peak order position with the theoretical one, and show
  that the equivalent FREQUENCY moves with speed while the ORDER does not.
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
    ("healthy_97",  "97",  1797, None),
    ("healthy_100", "100", 1797, None),
    ("healthy_131", "131", 1772, None),
    ("healthy_132", "132", 1750, None),
    ("healthy_133", "133", 1730, None),
    ("IR007_L0",    "105", 1797, "IR"),
    ("OR007_L0",    "118", 1797, "OR"),
    ("IR007_L1",    "169", 1772, "IR"),
    ("OR007_L1",    "185", 1772, "OR"),
    ("BA007_L1",    "209", 1772, "BA"),
    ("OR007_L3",    "222", 1730, "OR"),
    ("F007_L3",     "135", 1730, "UNK"),
]

def load(fid):
    p = str(DATA / f"{fid}.mat")
    k = [n for n, _, _ in sio.whosmat(p) if n.endswith("_DE_time")][0]
    return sio.loadmat(p, variable_names=[k], squeeze_me=True)[k].astype(float)

def bp(x, lo, hi, fs=FS):
    return sig.sosfiltfilt(sig.butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x)

def kurt(x):
    x = x - x.mean()
    return float(np.mean(x**4) / (np.mean(x**2)**2 + 1e-30))

def pick_band(x, fs=FS, bw=1500, fmin=1500, fmax=5500):
    best = (-np.inf, None)
    for lo in np.arange(fmin, fmax-bw, 250):
        k = kurt(bp(x, lo, lo+bw, fs))
        if k > best[0]:
            best = (k, (float(lo), float(lo+bw)))
    return best[1], best[0]

def env_order(x, fr, band, fs=FS, order_max=12.0):
    env = np.abs(sig.hilbert(bp(x, *band, fs=fs)))
    t = np.arange(len(env))/fs
    th = 2*np.pi*fr*t
    th_u = np.linspace(th[0], th[-1], len(env))
    ea = np.interp(th_u, th, env); ea -= ea.mean()
    n = len(ea); rev = (th_u[-1]-th_u[0])/(2*np.pi)
    o = np.fft.rfftfreq(n, d=rev/n)
    a = np.abs(np.fft.rfft(ea))/n*2
    m = o <= order_max
    return o[m], a[m]

def env_freq(x, band, fs=FS, fmax=700.0):
    env = np.abs(sig.hilbert(bp(x, *band, fs=fs))); env -= env.mean()
    f, p = sig.welch(env, fs=fs, nperseg=min(len(env), 16384))
    m = f <= fmax
    return f[m], np.sqrt(p[m])

def peak(ax, amp, tgt, tol):
    m = np.abs(ax-tgt) <= tol
    if not m.any(): return np.nan, 0.0
    i = np.argmax(amp[m]); return float(ax[m][i]), float(amp[m][i])

def main():
    # band from a strongly faulty recording
    xo = load("169")
    band, kb = pick_band(xo)
    print(f"resonance band = {band} Hz (kurtosis {kb:.2f})\n")
    print(f"{'case':13s} {'rpm':>5s} {'fam':>5s} "
          f"{'ord_peak':>9s} {'ord_th':>7s} {'dOrd':>7s} "
          f"{'hz_peak':>8s} {'hz_th':>7s} {'SNRo':>9s} {'SNRf':>8s}")
    rows = []
    for tag, fid, rpm, kind in CASES:
        x = load(fid); fr = rpm/60.0
        o, oa = env_order(x, fr, band)
        f, fa = env_freq(x, band)
        of, ff = np.median(oa)+1e-30, np.median(fa)+1e-30
        fam = {"IR": "BPFI", "OR": "BPFO", "BA": "BSF"}.get(kind, "BPFO")
        ko = K_ORD[fam]
        op, ov = peak(o, oa, ko, tol=0.20)
        fp, fv = peak(f, fa, ko*fr, tol=max(1.5, 0.02*ko*fr))
        rec = dict(tag=tag, file=fid, rpm=rpm, kind=kind, family=fam,
                   band=[round(v) for v in band],
                   ord_peak=None if np.isnan(op) else round(op, 4),
                   ord_theory=round(ko, 4),
                   ord_dev=None if np.isnan(op) else round(op-ko, 4),
                   hz_peak=None if np.isnan(fp) else round(fp, 2),
                   hz_theory=round(ko*fr, 2),
                   snr_ord=round(ov/of, 1), snr_hz=round(fv/ff, 1))
        rows.append(rec)
        print(f"{tag:13s} {rpm:5d} {fam:>5s} "
              f"{str(rec['ord_peak']):>9s} {ko:7.3f} {str(rec['ord_dev']):>7s} "
              f"{str(rec['hz_peak']):>8s} {ko*fr:7.1f} "
              f"{rec['snr_ord']:9.1f} {rec['snr_hz']:8.1f}")

    # ---- the core claim: order stability vs frequency drift ----
    print("\n=== order vs frequency stability across speeds ===")
    for fam in ("BPFO", "BPFI"):
        sub = [r for r in rows if r["family"] == fam and r["ord_peak"] is not None]
        if len(sub) < 2: continue
        ords = np.array([r["ord_peak"] for r in sub])
        hzs = np.array([r["hz_peak"] for r in sub])
        frs = np.array([r["rpm"]/60.0 for r in sub])
        print(f"{fam}: n={len(sub)}  order mean={ords.mean():.4f} "
              f"std={ords.std():.4f} CV={ords.std()/ords.mean()*100:.2f}%  |  "
              f"freq mean={hzs.mean():.1f} Hz std={hzs.std():.1f} "
              f"CV={hzs.std()/hzs.mean()*100:.2f}%")
        print(f"       shaft freq range {frs.min():.2f}-{frs.max():.2f} Hz")

    # healthy control
    hz = [r for r in rows if r["kind"] is None]
    print(f"\nhealthy controls: SNRo range "
          f"{min(r['snr_ord'] for r in hz):.1f} - {max(r['snr_ord'] for r in hz):.1f}")
    print(f"faulty cases:     SNRo range "
          f"{min(r['snr_ord'] for r in rows if r['kind']):.1f} - "
          f"{max(r['snr_ord'] for r in rows if r['kind']):.1f}")

    out = {"band_hz": [round(v) for v in band], "kurtosis": round(kb, 3), "cases": rows}
    (DATA/"ron_proto_v3.json").write_text(json.dumps(out, indent=2))
    print("\nwrote", DATA/"ron_proto_v3.json")

if __name__ == "__main__":
    main()
