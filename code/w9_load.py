#!/usr/bin/env python3
"""W9 -- 转速-负载物理一致性旁路（RLP）在 PU 上的可行性：用公开量测的 force/torque 看工况漂移。"""
import glob, json, os
import numpy as np
import scipy.stats as st
import pb_load

rows = []
bad = []
for f in sorted(glob.glob(pb_load.PB + "/*/*.mat")):
    if os.path.basename(f).split("_")[3] not in {"K001","K003","K004","K006","KA04","KA15","KA16","KA22","KI01","KI16","KI18"}:
        continue
    try:
        r = pb_load.load(f)
    except Exception as e:
        bad.append(os.path.basename(f)); continue
    b = r["brg"]
    if b not in {"K001","K003","K004","K006","KA04","KA15","KA16","KA22","KI01","KI16","KI18"}:
        continue
    rows.append(dict(brg=b, cond=f"{r['speed_code']}_{r['load_code']}_{r['force_code']}",
                     rep=r["rep"], F=float(np.mean(r["force"])), T=float(np.mean(r["torque"])),
                     n=float(np.mean(r["speed"])),
                     Tstd=float(np.std(r["torque"])), Fstd=float(np.std(r["force"]))))
print(f"{len(rows)} records, unreadable={len(bad)}", bad[:5])
for c in sorted(set(r["cond"] for r in rows)):
    s = [r for r in rows if r["cond"] == c]
    print(f"{c:9s} n={len(s):4d} force={np.mean([r['F'] for r in s]):7.1f}±{np.std([r['F'] for r in s]):5.1f} "
          f"torque={np.mean([r['T'] for r in s]):5.2f}±{np.std([r['T'] for r in s]):4.2f} "
          f"rpm={np.mean([r['n'] for r in s]):6.1f}")
# 同工况内 force/torque 的分布宽度 vs 设定值：判断 RLP 旁路的容差能否用
for k in ("F", "T", "n"):
    v = np.array([r[k] for r in rows])
    print(k, "cv=%.4f" % (v.std() / v.mean()))
json.dump(rows, open("out_w1/w9_load.json", "w"), ensure_ascii=False, indent=1)
