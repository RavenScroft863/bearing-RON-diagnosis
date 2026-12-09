#!/usr/bin/env python3
"""W4 -- Paderborn: parallel feature extraction + learned head.

Stage 1 (parallel, 2 workers): for every .mat build a 0.25 s-window order image
        2 x 480 (log order spectrum + running-median normalised) and 3 physics
        features [phi, rlp, log s_max].  Cached to /data/cache/pb_feats.npz.
Stage 2: LORO (leave-one-bearing-out) and cross-condition protocols with a small
        1-D CNN head, with and without the physics-prior fusion term.
"""
import json, os, sys, time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import scipy.signal as sig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pb_load

CACHE = Path("/data/cache")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parent / "out_w1"
OUT.mkdir(exist_ok=True)

FS = 64000.0
Z, d, D = 8, 6.75, 28.5
K = dict(BPFO=Z / 2 * (1 - d / D), BPFI=Z / 2 * (1 + d / D))
NBIN, OMAX, NH = 480, 20.0, 8
WIN = int(0.25 * FS)
HOP = WIN // 2
GRID = np.linspace(0.0, OMAX, NBIN + 1)
BANDS = [(1000, 2500), (2000, 4000), (3000, 5000), (5000, 7000),
         (7000, 9000), (9000, 12000), (12000, 16000), (16000, 24000)]


def band_env(x, band):
    sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def kurt(x):
    x = x - x.mean()
    v = np.mean(x ** 2)
    return float(np.mean(x ** 4) / (v * v + 1e-30))


def pick_band(x):
    best = (-1.0, (2000.0, 4000.0))
    for b in BANDS:
        k = kurt(band_env(x, b))
        if k > best[0]:
            best = (k, b)
    return best[1], best[0]


def env_order(env, fr, ppr=1024):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0.0, ang[-1], int(max(ang[-1], 2 * np.pi) / (2 * np.pi) * ppr))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= OMAX
    return o[m], a[m]


def rebin(o, a):
    idx = np.clip(np.digitize(o, GRID) - 1, 0, NBIN - 1)
    v = np.zeros(NBIN)
    np.maximum.at(v, idx, a)
    return v


def phys_from(v):
    def ck(t0):
        vals = []
        for k in range(1, NH + 1):
            lo = int(0.55 * t0 * max(k - 1, 1) / OMAX * NBIN)
            hi = int(0.95 * t0 * k / OMAX * NBIN)
            lo, hi = max(lo, 0), min(hi, NBIN)
            if hi - lo < 3:
                continue
            base = np.median(v[lo:hi]) + 1e-12
            c = int(round(k * t0 / OMAX * NBIN))
            seg = v[max(c - 2, 0):min(c + 3, NBIN)]
            if seg.size:
                vals.append(seg.max() / base)
        return (float(np.mean(vals)), float(np.max(vals))) if vals else (np.nan, np.nan)
    sO, pO = ck(K["BPFO"])
    sI, pI = ck(K["BPFI"])
    return float(np.log((sI + 1e-9) / (sO + 1e-9))), float(np.nanmax([sO, sI])), sO, sI


def one(f):
    try:
        r = pb_load.load(f)
    except Exception:
        return None
    vib = r["vib"]
    fr = pb_load.rpm(r) / 60.0
    if not np.isfinite(fr) or fr <= 0:
        fr = {"09": 900.0, "15": 1500.0}[r["code"][1:3]] / 60.0
    band, kb = pick_band(vib)
    ims, phys = [], []
    for s in range(0, len(vib) - WIN + 1, HOP):
        e = band_env(vib[s:s + WIN], band)
        o, a = env_order(e, fr)
        v = rebin(o, a)
        lv = np.log(v + 1e-9)
        lv = (lv - lv.mean()) / (lv.std() + 1e-9)
        pad = np.pad(v, 10, mode="edge")
        med = np.array([np.median(pad[i:i + 21]) for i in range(NBIN)]) + 1e-12
        rn = v / med
        rn = (rn - rn.mean()) / (rn.std() + 1e-9)
        phi, smax, sO, sI = phys_from(v)
        ims.append(np.stack([lv, rn]).astype(np.float32))
        phys.append([phi, smax, float(np.log(e.std() + 1e-30)), sO, sI])
    if not ims:
        return None
    return dict(code=r["code"], brg=r["brg"], cond=f"{r['speed_code']}_{r['load_code']}_{r['force_code']}",
                rpm=round(fr * 60, 1), band=band, kurt=round(kb, 2),
                im=np.stack(ims), ph=np.array(phys, np.float32))


def build():
    import glob
    files = sorted(glob.glob(pb_load.PB + "/*/*.mat"))
    t0 = time.time()
    print(f"{len(files)} files, {os.cpu_count()} cpus", flush=True)
    with Pool(2) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(one, files, chunksize=4)):
            if r is not None:
                res.append(r)
            if i % 60 == 0:
                print(f"  {i}/{len(files)}  {time.time()-t0:.0f}s", flush=True)
    X = np.concatenate([r["im"] for r in res])
    F = np.concatenate([r["ph"] for r in res])
    meta = []
    for r in res:
        meta += [dict(code=r["code"], brg=r["brg"], cond=r["cond"], rpm=r["rpm"])] * len(r["im"])
    np.savez_compressed(CACHE / "pb_feats.npz", X=X, F=F,
                        meta=np.array(meta, dtype=object))
    print(f"saved {X.shape} -> {CACHE/'pb_feats.npz'}  ({time.time()-t0:.0f}s)")


def load_cache():
    z = np.load(CACHE / "pb_feats.npz", allow_pickle=True)
    return z["X"], z["F"], list(z["meta"])


LABEL = {"K001": "healthy", "K002": "healthy", "K003": "healthy", "K004": "healthy",
         "K005": "healthy", "K006": "healthy",
         "KA01": "outer", "KA03": "outer", "KA04": "outer", "KA05": "outer",
         "KA06": "outer", "KA07": "outer", "KA08": "outer", "KA09": "outer",
         "KA15": "outer", "KA16": "outer", "KA22": "outer", "KA30": "outer",
         "KB23": "ball", "KB24": "ball", "KB27": "ball",
         "KI01": "inner", "KI03": "inner", "KI04": "inner", "KI05": "inner",
         "KI07": "inner", "KI08": "inner", "KI14": "inner", "KI16": "inner",
         "KI17": "inner", "KI18": "inner", "KI21": "inner"}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cache":
        build()
