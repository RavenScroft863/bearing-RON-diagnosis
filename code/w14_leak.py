#!/usr/bin/env python3
"""W14 -- 查清 CWRU 130/131/132/133 的 sO 为何高达 12（多带投票下）。

假设：这四条"normal baseline"录制本身带 BPFO 族谐波（真实早期外圈损伤），
      或者多带投票的某个低频带（500-1000 Hz）落在了转频/皮带频率族上。
做法：逐带拆开看 sO，并打印每个带里贡献最大的前 3 阶的峰值位置。
"""
import numpy as np
import scipy.signal as sig
from w13_cwru import (load, env_order, drop_shaft, comb, K, FS, WIN, BANDS, META)

for fid in ("130", "107", "97", "118"):
    x = load(fid)
    fr = META[fid][1] / 60
    seg = x[:WIN]
    print(f"\n=== {fid} ({META[fid][0]}) fr={fr:.3f}")
    outs = []
    for band in BANDS:
        sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
        e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
        o, a = env_order(e, fr)
        o2, a2 = drop_shaft(o, a)
        outs.append((band, comb(o2, a2, K["BPFO"]), comb(o2, a2, K["BPFI"])))
    for band, sO, sI in outs:
        print(f"  band {band[0]:5.0f}-{band[1]:5.0f}  sO={sO:6.2f}  sI={sI:6.2f}")
    # 全带合并的阶次谱峰位置
    acc = np.zeros(2000)
    for band in BANDS:
        sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
        e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
        o, a = env_order(e, fr)
        m = o <= 20
        nn = min(len(a[m]), 2000)
        acc[:nn] += a[m][:nn]
    oo = o[o <= 20][:2000]
    top = np.argsort(acc)[::-1][:12]
    print("  merged top orders:", sorted(round(float(oo[i]), 2) for i in top))
