#!/usr/bin/env python3
"""W15 -- CWRU 免训练判别（多带投票 + 转频谐波剔除），四种组合做敏感性。"""
import numpy as np
import scipy.signal as sig
from w13_cwru import (load, env_order, drop_shaft, comb, rebin, K, FS, WIN, BANDS,
                      META, OMAX, NBIN, NH)

BANDS8 = BANDS
BANDS4 = [(1000, 1800), (2000, 3000), (2500, 3500), (3000, 4000)]
BANDS3 = [(2000, 3000), (2500, 3500), (3000, 4000)]


def comb2(o, a, t0, shape="median", agg="median"):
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
    if not vals:
        return 0.0
    return float(np.median(vals)) if shape == "median" else float(np.mean(vals))


def one(fid, bands, topk=3, shape="median", drop=True):
    x = load(fid)
    fr = META[fid][1] / 60
    so, si = [], []
    for s in range(0, len(x) - WIN + 1, WIN):
        seg = x[s:s + WIN]
        vo, vi = [], []
        for band in bands:
            sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
            e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
            o, a = env_order(e, fr)
            if drop:
                o, a = drop_shaft(o, a)
            vo.append(comb2(o, a, K["BPFO"], shape))
            vi.append(comb2(o, a, K["BPFI"], shape))
        k = min(topk, len(vo))
        so.append(float(np.mean(np.sort(vo)[-k:])))
        si.append(float(np.mean(np.sort(vi)[-k:])))
    return float(np.median(so)), float(np.median(si))


def run(name, **kw):
    rows = {}
    for fid in sorted(META):
        rows[fid] = one(fid, **kw)
    H = [f for f in rows if META[f][0] == "healthy"]
    O = [f for f in rows if META[f][0] == "outer"]
    I = [f for f in rows if META[f][0] == "inner"]
    B = [f for f in rows if META[f][0] == "ball"]
    # 早期健康组（130-133，官方 normal baseline）
    He = ["130", "131", "132", "133"]
    sO_H = np.array([rows[f][0] for f in H]); sO_O = np.array([rows[f][0] for f in O])
    sI_H = np.array([rows[f][1] for f in H]); sI_I = np.array([rows[f][1] for f in I])
    print(f"\n### {name}")
    print("  健康 sO:", {f: round(rows[f][0], 2) for f in H})
    print("  外圈 sO:", {f: round(rows[f][0], 2) for f in O})
    print("  健康 sI:", {f: round(rows[f][1], 2) for f in H})
    print("  内圈 sI:", {f: round(rows[f][1], 2) for f in I})
    print(f"  外圈>健康max: {(sO_O > sO_H.max()).sum()}/{len(O)}   健康max={sO_H.max():.2f}")
    print(f"  内圈>健康max: {(sI_I > sI_H.max()).sum()}/{len(I)}   健康max={sI_H.max():.2f}")
    # 用 [健康 max] 当门限时，健康组自身误报 1/n
    return rows


if __name__ == "__main__":
    import json
    out = {}
    for tag, kw in (("8band_top3", dict(bands=BANDS8, topk=3)),
                    ("8band_top2", dict(bands=BANDS8, topk=2)),
                    ("8band_top1", dict(bands=BANDS8, topk=1)),
                    ("4band_top3", dict(bands=BANDS4, topk=3)),
                    ("3band_top3", dict(bands=BANDS3, topk=3)),
                    ("8band_mean", dict(bands=BANDS8, topk=3, shape="mean")),
                    ("8band_nodrop", dict(bands=BANDS8, topk=3, drop=False))):
        out[tag] = run(tag, **kw)
    json.dump({k: {f: v for f, v in d.items()} for k, d in out.items()},
              open("out_w1/w15_judge.json", "w"), ensure_ascii=False, indent=1)
