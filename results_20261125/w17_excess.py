#!/usr/bin/env python3
"""W17 -- CWRU 判据改成"故障族相对于转频族的超出量"（不依赖健康基线、不依赖自动选带）。

定义（每个分析带，包络阶次谱）：
  R_fr  = 转频整数阶（1..8 阶，跳过 3 阶以避开 BPFO 重叠）的峰高中位数 / 全谱中位数
  R_O   = BPFO 族 1..8 阶梳齿中位数 / 同带全谱中位数
  R_I   = BPFI 族 1..8 阶梳齿中位数 / 同带全谱中位数
判据（对每个带）：
  E_O = R_O / R_fr,  E_I = R_I / R_fr
再对 5 个带取中位数，得到 E_O*, E_I*。
物理含义：真故障在共振带里会**同时抬高自己那一族并压低转频族**，E 会显著 >1；
不平衡/偏心/谐波泄漏只抬高转频族，E <1。
"""
import json
import numpy as np
import scipy.signal as sig
from w13_cwru import load, env_order, K, FS, META, NH

WIN = int(0.5 * FS)
BANDS = [(500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 5900)]
FRK = [1, 2, 4, 5, 6, 7, 8]      # 跳过 3 阶（与 BPFO 第一阶 3.585 的基准带重叠）


def fam(o, a, t0, nh=NH):
    """族梳齿相对全谱中位数的中位数（不是峰/邻域比，避免基准带被污染）。"""
    med = float(np.median(a)) + 1e-30
    vals = []
    for k in range(1, nh + 1):
        c = k * t0
        if c >= o[-1] - 0.2:
            break
        pk = np.abs(o - c) <= 0.03 * t0
        if pk.sum():
            vals.append(float(a[pk].max()) / med)
    return float(np.median(vals)) if vals else 0.0


def frfam(o, a):
    med = float(np.median(a)) + 1e-30
    vals = []
    for k in FRK:
        pk = np.abs(o - k) <= 0.03 * k
        if pk.sum():
            vals.append(float(a[pk].max()) / med)
    return float(np.median(vals)) if vals else 0.0


def one(fid):
    x = load(fid)
    fr = META[fid][1] / 60
    EO, EI, RO, RI, RF = [], [], [], [], []
    for s in range(0, len(x) - WIN + 1, WIN):
        seg = x[s:s + WIN]
        eo, ei = [], []
        for band in BANDS:
            sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
            e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
            o, a = env_order(e, fr)
            rO, rI, rF = fam(o, a, K["BPFO"]), fam(o, a, K["BPFI"]), frfam(o, a)
            eo.append(rO / max(rF, 1e-9)); ei.append(rI / max(rF, 1e-9))
        EO.append(float(np.median(eo))); EI.append(float(np.median(ei)))
        RO.append(eo); RI.append(ei)
    return dict(fid=fid, label=META[fid][0], rpm=META[fid][1],
                EO=float(np.median(EO)), EI=float(np.median(EI)))


if __name__ == "__main__":
    rows = []
    for fid in sorted(META):
        r = one(fid)
        rows.append(r)
        print(f"{fid:4s} {r['label']:8s} {r['rpm']:5d}  EO={r['EO']:7.3f}  EI={r['EI']:7.3f}", flush=True)
    H = [r for r in rows if r["label"] == "healthy"]
    print("\n健康  EO max=%.3f  EI max=%.3f" % (max(r["EO"] for r in H), max(r["EI"] for r in H)))
    for lab, key in (("outer", "EO"), ("inner", "EI"), ("ball", "EI")):
        S = [r for r in rows if r["label"] == lab]
        print(f"{lab:6s} {key}: ", {r["fid"]: round(r[key], 3) for r in S})
    json.dump(rows, open("out_w1/w17_excess.json", "w"), ensure_ascii=False, indent=1)
