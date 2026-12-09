#!/usr/bin/env python3
"""W8 -- 同轴承前后对比的早期故障检测（现场真实任务）。

约定：每个轴承的第 1 个录制当健康基线，第 2 个起当监测期；基线只用第 1 个录制，
      所以 15_7_10 工况下的 3 个故障录制里，1 个进基线、2 个待检。
输出：每轴承每工况的检测率、误报率（健康轴承的"监测期"也当待测，产生 FAR）。
"""
import json
import numpy as np

F = np.load("/data/cache/F_w5.npy")
meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
code = np.array([m["code"] for m in meta])
brg = np.array([m["brg"] for m in meta])
cond = np.array([m["cond"] for m in meta])
rep = np.array([int(c.rsplit("_", 1)[1]) for c in code])
HEALTHY = {"K001", "K003", "K004", "K006"}
FAULT = {"KA04", "KA15", "KA16", "KA22", "KI01", "KI16", "KI18"}
NAMES = ["phi", "logSmax", "logE", "loguS", "loguI"]
Z = np.column_stack([F[:, 0], np.log(F[:, 1] + 1.0), F[:, 2],
                     np.log(F[:, 3] + 1.0), np.log(F[:, 4] + 1.0)])
Z = np.where(np.isfinite(Z), Z, 0.0)
keep = np.isin(brg, list(HEALTHY | FAULT))
Z, brg, cond, rep = Z[keep], brg[keep], cond[keep], rep[keep]

rows = []
for b in sorted(set(brg)):
    for c in sorted(set(cond)):
        mb = (brg == b) & (cond == c) & (rep == 1)
        mt = (brg == b) & (cond == c) & (rep > 1)
        if mb.sum() == 0 or mt.sum() == 0:
            continue
        mu = Z[mb].mean(0)
        sd = Z[mb].std(0) + 1e-9
        z = (Z[mt] - mu) / sd
        # s = 各维 z 的 95 分位（上侧），等价"只要有一个物理量异常就报警"
        s = np.quantile(z, 0.95, axis=1)
        rows.append(dict(brg=b, cond=c, label="fault" if b in FAULT else "healthy",
                         n=int(mt.sum()), s_med=float(np.median(s)),
                         frac=float((s > 4.0).mean())))
        print(f"{b:6s} {c:9s} {'FAULT ' if b in FAULT else 'healthy':7s} n={mt.sum():4d} "
              f"s_med={np.median(s):6.2f} frac(s>4)={rows[-1]['frac']:.3f}")

import collections
agg = collections.defaultdict(list)
for r in rows:
    agg[r["label"]].append(r)
print("\n--- 汇总（阈值 s>4，即单维偏离 4σ）")
for k, v in agg.items():
    fr = np.mean([r["frac"] for r in v])
    print(f"{k:8s} bears_conds={len(v):3d} mean_frac={fr:.3f} "
          f"records_detected={sum(r['frac']>0.5 for r in v)}/{len(v)}")
json.dump(rows, open("out_w1/w8_same.json", "w"), ensure_ascii=False, indent=1)
