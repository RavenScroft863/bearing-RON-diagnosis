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

CACHE = Path(os.environ.get("CACHE_DIR", "/data/cache"))
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parent / "out_w1"
OUT.mkdir(exist_ok=True)

FS = 64000.0
Z, d, D = 8, 6.75, 28.5
K = dict(BPFO=Z / 2 * (1 - d / D), BPFI=Z / 2 * (1 + d / D),
         BSF=D / (2 * d) * (1 - (d / D) ** 2), FTF=0.5 * (1 - d / D))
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


EXPORT = Path(os.environ.get("EXPORT_DIR", str(CACHE / "export_w7mb")))
EXPORT.mkdir(parents=True, exist_ok=True)
KEEP = {"K001","K003","K004","K006","KA04","KA15","KA16","KA22",
        "KI01","KI03","KI04","KI05","KI07","KI08","KI14","KI16","KI17","KI18","KI21","KB23"}


def _comb_unit(v, t0):
    """梳状谱信噪比（无量纲比值），输入为 env_order() 的原始角度域 (order, amp)。

    PU 的转速通道已锁在 M07（0.7 Nm）恒定，30 s 内漂移 <0.2%，所以角度域重采样
    后的阶次谱分辨率是 0.16 order（125 条谱线覆到 19.8 阶）。这带来两条硬约束：
    1) 第 1 阶（3.05）只落在 19 号谱线上，第 2 阶（6.11）落在 38 号——峰位置化误差
       本身就是 ±0.08 order，等价于 ±2.5%，因此容差必须放到 ±3%，不能用 bin 计数。
    2) 梳齿与齿之间只有 0.16 order 间隔，基准带只能取本齿负侧 [0.55k, 0.95k]·order；
       任何跨过第 k-1 阶的取法都会把中位数抬到齿峰量级。
    """
    order, amp = v
    if len(order) < 16:
        return 0.0
    vals = []
    for k in range(1, NH + 1):
        c = k * t0
        if c >= order[-1] - 0.1:
            break
        m = (order >= 0.55 * t0 * max(k - 1, 1) + 0.02) & (order <= 0.95 * t0 * k)
        if m.sum() < 3:
            continue
        base = float(np.median(amp[m]))
        if base <= 0:
            continue
        pk = np.abs(order - c) <= 0.035 * t0
        if pk.sum() == 0:
            continue
        vals.append(float(amp[pk].max()) / base)
    return float(np.median(vals)) if vals else 0.0


def shaft_mask(o, a, mult=0.12):
    """扣掉转频谐波。PU 数据里 BPFO 低次（3.05）与 3x 转频（3.0）只差 0.05 阶，
    不扣掉的话梳状谱信噪比会被静默吃掉。返回剔除转频带后的 (o, a)。"""
    keep = np.ones(len(o), bool)
    for k in range(1, 13):
        keep &= np.abs(o - k) > mult
    return o[keep], a[keep]


def comb_units(v):
    # 球面缺陷每转同时撞内圈和外圈各一次 -> 主梳状谱在 2*BSF
    v = shaft_mask(*v)
    return (_comb_unit(v, K["BPFO"]), _comb_unit(v, K["BPFI"]),
            _comb_unit(v, 2 * K["BSF"]), _comb_unit(v, K["BSF"]),
            _comb_unit(v, K["FTF"]))


MBANDS = [(1000, 2500), (2000, 4000), (3000, 6000), (5000, 8000),
          (8000, 11000), (11000, 14000), (14000, 18000), (18000, 24000)]


def multiband(o_list):
    """对同一个窗的多个频带梳状谱取前 3 名的均值。o_list 是 [(sO,sI,s2B,sB,sF), ...]"""
    out = []
    for j in range(5):
        v = [x[j] for x in o_list if x is not None]
        if not v:
            out.append(0.0)
            continue
        a = np.sort(np.array(v))
        out.append(float(a[-min(3, len(a)):].mean()))
    return out


def one(f):
    try:
        r = pb_load.load(f)
    except Exception:
        return None
    if r["brg"] not in KEEP:
        return None
    vib = r["vib"]
    fr = pb_load.rpm(r) / 60.0
    if not np.isfinite(fr) or fr <= 0:
        fr = {"09": 900.0, "15": 1500.0}[r["code"][1:3]] / 60.0
    band, kb = pick_band(vib)
    sos_mb = [(b, sig.butter(4, list(b), btype="band", fs=FS, output="sos")) for b in MBANDS]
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
        # uS/uI 为逐个特征自校准的梳状谱信噪比（k 阶基准取相邻阶的局部中位数），
        # 与旧版 phys_from 的 sO/sI 量纲不同，数值落在 1-30 区间，可直接跨轴承比较
        uS, uI, uB, uBs, uF = comb_units((o, a))
        # 多带投票版本：8 个频带各算一遍梳状谱，取前 3 名的均值（免选带）
        mlist = []
        for bb, ss in sos_mb:
            em = np.abs(sig.hilbert(sig.sosfiltfilt(ss, vib[s:s + WIN])))
            om, am = env_order(em, fr)
            mlist.append(comb_units((om, am)))
        mS, mI, mB, mBs, mF = multiband(mlist)
        phys.append([phi, smax, float(np.log(e.std() + 1e-30)), uS, uI,
                     uB, uBs, uF, mS, mI, mB, mBs, mF])
    if not ims:
        return None
    out = dict(code=r["code"], brg=r["brg"], cond=f"{r['speed_code']}_{r['load_code']}_{r['force_code']}",
               rpm=round(fr * 60, 1), band=band, kurt=round(kb, 2),
               im=np.stack(ims), ph=np.array(phys, np.float32))
    # 落盘每文件一份，避免一次性攒 1 GB+ 在内存里
    np.savez(EXPORT / (r["code"] + ".npz"), im=out.pop("im"), ph=out.pop("ph"),
             info=np.array(out, dtype=object))
    return {"code": r["code"], "brg": r["brg"],
            "cond": f"{r['speed_code']}_{r['load_code']}_{r['force_code']}",
            "rpm": round(fr * 60, 1), "n": len(ims)}


def build():
    import glob
    files = sorted(glob.glob(pb_load.PB + "/*/*.mat"))
    # 断点续跑：已落盘的跳过
    files = [f for f in files if not (EXPORT / (os.path.basename(f).rsplit(".",1)[0] + ".npz")).exists()]
    t0 = time.time()
    nw = int(os.environ.get("NW", "2"))
    print(f"{len(files)} files, {os.cpu_count()} cpus, workers={nw}", flush=True)
    with Pool(nw) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(one, files, chunksize=1)):
            if r is not None:
                res.append(r)
            if i % 60 == 0:
                print(f"  {i}/{len(files)}  {time.time()-t0:.0f}s", flush=True)
    old = []
    if (CACHE / "w5_index.json").exists():
        old = json.load(open(CACHE / "w5_index.json")).get("files", [])
    json.dump({"files": old + res}, open(CACHE / "w5_index.json", "w"),
              ensure_ascii=False, indent=1)
    print(f"done {len(res)} files -> {EXPORT}  ({time.time()-t0:.0f}s)")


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
