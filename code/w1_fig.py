#!/usr/bin/env python3
"""
W1-e : figure 1 candidates for the paper.

(a) order-vs-frequency stability: envelope-order spectrum and envelope Hz
    spectrum of outer-race recordings at 3 shaft speeds.
(b) RON + theoretical comb: order spectrum with k*BPFO / k*BPFI grid.
(c) energy/RLP features: healthy vs outer vs inner (log env RMS).

Writes PNG into out_w1/.
"""
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.signal as sig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path.home() / "datasets" / "cwru"
OUT = Path(__file__).resolve().parent / "out_w1"
OUT.mkdir(exist_ok=True)
FS = 12000.0
Z, d, D = 9, 7.94, 39.04
K = dict(BPFO=Z / 2 * (1 - d / D), BPFI=Z / 2 * (1 + d / D))


def load(f):
    m = sio.loadmat(DATA / f"{f}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def be(x, band):
    sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def env_order(e, fr, omax=6.0, ppr=400):
    ang = 2 * np.pi * fr * np.arange(len(e)) / FS
    au = np.linspace(0.0, ang[-1], int(ang[-1] / (2 * np.pi) * ppr))
    ea = np.interp(au, ang, e); ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= omax
    return o[m], a[m]


def env_hz(e, fmax=200.0):
    ee = e - e.mean()
    f, p = sig.welch(ee, fs=FS, nperseg=min(len(ee), 16384) if False else min(len(ee), 8192))
    m = f <= fmax
    return f[m], np.sqrt(p[m])


fig, ax = plt.subplots(2, 3, figsize=(11.5, 5.4), constrained_layout=True)
cases = [("131", 1773, (2000, 4000)), ("132", 1750, (2000, 4000)), ("133", 1725, (2000, 4000))]
for j, (f, rpm, band) in enumerate(cases):
    x = load(f); fr = rpm / 60.0
    e = be(x, band)
    o, a = env_order(e, fr)
    f2, a2 = env_hz(e)
    ax[0, j].plot(o, a, lw=.8, color="C0")
    ax[0, j].axvline(K["BPFO"], color="r", ls="--", lw=.8)
    ax[0, j].set_title(f"order domain, {rpm} rpm\nBPFO order = {K['BPFO']:.3f}", fontsize=9)
    ax[0, j].set_xlabel("order (x shaft rev)", fontsize=8); ax[0, j].set_xlim(0, 6)
    ax[1, j].plot(f2, a2, lw=.8, color="C1")
    ax[1, j].axvline(K["BPFO"] * fr, color="r", ls="--", lw=.8)
    ax[1, j].set_title(f"frequency domain\nBPFO = {K['BPFO']*fr:.1f} Hz", fontsize=9)
    ax[1, j].set_xlabel("frequency (Hz)", fontsize=8); ax[1, j].set_xlim(0, 200)
for a_ in ax.flat:
    a_.grid(alpha=.25); a_.tick_params(labelsize=7)
ax[0, 0].set_ylabel("|env| order spectrum", fontsize=8)
ax[1, 0].set_ylabel("envelope RMS", fontsize=8)
fig.suptitle("Order axis keeps the outer-race signature fixed; Hz axis slides with speed", fontsize=10)
fig.savefig(OUT / "fig1_order_vs_hz.png", dpi=170)

# ---- (b) comb overlay for inner-race fault
fig2, axs = plt.subplots(1, 3, figsize=(11.5, 2.9), constrained_layout=True)
for j, (f, rpm, band, name) in enumerate([("105", 1797, (4000, 5500), "inner 105"),
                                          ("118", 1796, (1500, 3000), "outer 118"),
                                          ("97", 1796, (4250, 5750), "healthy 97")]):
    x = load(f); fr = rpm / 60.0
    e = be(x, band)
    o, a = env_order(e, fr, omax=12)
    axs[j].plot(o, a, lw=.8, color="C0")
    for k in range(1, 9):
        axs[j].axvline(k * K["BPFI"], color="r", ls=":", lw=.7)
        axs[j].axvline(k * K["BPFO"], color="g", ls=":", lw=.5)
    axs[j].set_title(name, fontsize=9); axs[j].set_xlabel("order", fontsize=8)
    axs[j].set_xlim(0, 12); axs[j].grid(alpha=.25); axs[j].tick_params(labelsize=7)
axs[0].set_ylabel("|env| order spectrum", fontsize=8)
fig2.suptitle("Theoretical comb overlay: red = k x BPFI, green = k x BPFO", fontsize=9)
fig2.savefig(OUT / "fig2_comb_overlay.png", dpi=170)
print("figures written to", OUT)
