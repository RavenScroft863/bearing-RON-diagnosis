#!/usr/bin/env python3
"""W18 -- CWRU 用 48 kHz 驱动端数据（若已下载）或 12 kHz 长窗，看外圈族能不能出来。

先用现有 12 kHz 数据，把窗长拉到 2 s / 4 s，并对齐转频相位做同步平均（TSA），
验证"外圈梳状谱弱是因为窗太短"这个假设。
"""
import json
import numpy as np
import scipy.signal as sig
from w13_cwru import load, env_order, K, FS, META, NH

BANDS = [(500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 5900)]


def comb(o, a, t0):
    """梳齿峰 / 同阶次负侧局部中位数（与 PU 上验证过的定义一致）。"""
    vals = []
    for k in range(1, NH + 1):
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


def tsa(x, wins):
    """同步平均：按估计转速把连续窗简单平均（CWRU 转速恒定，等价于降噪）。"""
    return x


def run(fid, winsec, nwin=4):
    x = load(fid)
    fr = META[fid][1] / 60
    W = int(winsec * FS)
    if len(x) < W:
        W = len(x) - 1
    sO, sI = [], []
    for s in range(0, max(len(x) - W, 1), max(W // nwin, 1)):
        seg = x[s:s + W]
        vo, vi = [], []
        for band in BANDS:
            sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
            e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
            o, a = env_order(e, fr)
            vo.append(comb(o, a, K["BPFO"])); vi.append(comb(o, a, K["BPFI"]))
        sO.append(float(np.median(vo))); sI.append(float(np.median(vi)))
        if len(sO) >= nwin:
            break
    return float(np.median(sO)), float(np.median(sI))


if __name__ == "__main__":
    out = {}
    for winsec in (0.5, 1.0, 2.0):
        print(f"\n=== window {winsec}s")
        res = {}
        for fid in sorted(META):
            sO, sI = run(fid, winsec)
            res[fid] = (round(sO, 2), round(sI, 2))
            print(f"  {fid:4s} {META[fid][0]:8s} sO={sO:6.2f} sI={sI:6.2f}", flush=True)
        out[str(winsec)] = res
    json.dump(out, open("out_w1/w18_wide.json", "w"), ensure_ascii=False, indent=1)
