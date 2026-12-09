#!/usr/bin/env python3
"""W16 -- CWRU 重做：不依赖自动选带，且判据改成"组合规则"。

W15 的教训：
  ① 130-133（官方 normal baseline）在 2.5-3.5 kHz 上有极强的 3.585 阶族（Hann 窗泄漏下也算 12 倍），
     它们其实是真实早期外圈损伤 —— 不能当健康；
  ② 118/185/222（0.007-0.021 in 人工外圈）在 2-4 kHz 上几乎没有 BPFO 线，CWRU 12 kHz 采样下
     这些"明显"故障其实不落在包络共振带上；
  ③ 107 的内圈族被 f_r + 2×BPFO（5.279）污染。
所以改成：
  判据 sO' = sO(3.585) / sO(3.0)，sI' = sI(5.415) / sO(3.0)，即用转频族做自身参考。
  这样不再依赖"健康轴承的绝对水平"，直接看"故障族比转频族强多少"。
"""
import json
import numpy as np
import scipy.signal as sig
from w13_cwru import load, env_order, drop_shaft, K, FS, META, NH

WIN = int(0.5 * FS)
FR_ORDERS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
BANDS = [(1000, 1800), (1500, 2500), (2000, 3000), (2500, 3500), (3000, 4000)]
LOW = [(200, 500), (500, 1000)]


def comb(o, a, t0, nh=NH, base_inner=False):
    vals = []
    for k in range(1, nh + 1):
        c = k * t0
        if c >= o[-1] - 0.2:
            break
        m = (o >= 0.55 * t0 * max(k - 1, 1) + 0.05) & (o <= 0.95 * t0 * k)
        if m.sum() < 3:
            continue
        base = float(np.median(a[m]))
        pk = np.abs(o - c) <= 0.035 * t0
        if base <= 0 or pk.sum() == 0:
            continue
        vals.append(float(a[pk].max()) / base)
    return float(np.median(vals)) if vals else 0.0


def fr_level(o, a):
    """转频族（1-8 阶整数）的绝对谱高，用全谱中位数归一。"""
    med = float(np.median(a)) + 1e-30
    vals = []
    for k in FR_ORDERS:
        pk = np.abs(o - k) <= 0.03 * k
        if pk.sum():
            vals.append(float(a[pk].max()))
    return float(np.median(vals)) / med if vals else 0.0


def one(fid):
    x = load(fid)
    fr = META[fid][1] / 60
    rec = dict(fid=fid, label=META[fid][0], rpm=META[fid][1])
    sO, sI, frl = [], [], []
    for s in range(0, len(x) - WIN + 1, WIN):
        seg = x[s:s + WIN]
        vo, vi, vf = [], [], []
        for band in BANDS:
            sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
            e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
            o, a = env_order(e, fr)
            o2, a2 = drop_shaft(o, a, 0.05)     # 只剔除极窄的转频线
            vo.append(comb(o2, a2, K["BPFO"]))
            vi.append(comb(o2, a2, K["BPFI"]))
            vf.append(fr_level(o, a))
        sO.append(float(np.sort(vo)[-2:].mean()))
        sI.append(float(np.sort(vi)[-2:].mean()))
        frl.append(float(np.median(vf)))
    # 低频带单独看（转频族本体，作为"绕频/不平衡"的旁证）
    low = []
    for band in LOW:
        sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
        e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, x[:WIN])))
        o, a = env_order(e, fr)
        low.append(fr_level(o, a))
    rec.update(sO=float(np.median(sO)), sI=float(np.median(sI)),
               fr=float(np.median(frl)), fr_low=float(np.median(low)))
    rec["sO_n"] = rec["sO"] / max(rec["fr"], 1e-9)
    rec["sI_n"] = rec["sI"] / max(rec["fr"], 1e-9)
    return rec


if __name__ == "__main__":
    rows = []
    for fid in sorted(META):
        r = one(fid)
        rows.append(r)
        print(f"{fid:4s} {r['label']:8s} {r['rpm']:5d}  sO={r['sO']:6.2f} sI={r['sI']:6.2f} "
              f"fr={r['fr']:6.2f}  sO/fr={r['sO_n']:6.2f} sI/fr={r['sI_n']:6.2f}", flush=True)
    json.dump(rows, open("out_w1/w16_cwru2.json", "w"), ensure_ascii=False, indent=1)
