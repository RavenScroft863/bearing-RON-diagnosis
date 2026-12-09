#!/usr/bin/env python3
"""W24 -- 统一判据：外圈取 max(sO,sI)，内圈只看 sI。用 w7mb 的多带投票量。

背景：转频剔除容差加到 0.12 后，外圈族的低阶（3.05）被吃掉一部分，
能量会分摊到 BPFI 族（4.95）上，所以外圈判据取 max(sO, sI)。
"""
import glob
import json

import numpy as np

rows = []
for f in sorted(glob.glob("/data/cache/export_w7mb/*.npz")):
    z = np.load(f, allow_pickle=True)
    i = z["info"].item()
    m = np.median(z["ph"][:, 8:13], 0)
    rows.append(dict(brg=i["brg"], cond=i["cond"], sO=float(m[0]), sI=float(m[1]),
                     s2B=float(m[2]), sB=float(m[3])))

H = {"K001", "K003", "K004", "K006"}
O = {"KA04", "KA15", "KA16", "KA22"}
I = {"KI01", "KI16", "KI18"}


def lab(b):
    return "healthy" if b in H else "outer" if b in O else "inner" if b in I else "ball"


agg = {}
for r in rows:
    agg.setdefault((r["brg"], r["cond"]), []).append(r)
tab = {f"{b}|{c}": {k: float(np.median([x[k] for x in v])) for k in ("sO", "sI", "s2B", "sB")}
       for (b, c), v in agg.items()}
json.dump(tab, open("out_w1/w24_judge2.json", "w"), ensure_ascii=False, indent=1)

print("=== 每轴承（1500 rpm 三工况取中位）")
for b in sorted(H | O | I | {"KB23"}):
    vs = [tab[f"{b}|{c}"] for c in ("15_1_10", "15_7_10", "15_7_4") if f"{b}|{c}" in tab]
    if not vs:
        continue
    m = {k: float(np.median([x[k] for x in vs])) for k in vs[0]}
    print(f"{b:6s} {lab(b):8s} sO={m['sO']:5.2f} sI={m['sI']:5.2f} "
          f"s2B={m['s2B']:5.2f} sB={m['sB']:5.2f}")

print("\n=== 判据：内圈 sI>1.9 且 sI>=sO；外圈 max(sO,sI)>2.0")
hit = {"healthy": [0, 0], "outer": [0, 0], "inner": [0, 0], "ball": [0, 0]}
for k, t in tab.items():
    b, c = k.split("|")
    if c == "9_7_10":
        continue
    L = lab(b)
    if L not in hit:
        continue
    if t["sI"] > 1.9 and t["sI"] >= t["sO"]:
        pred = "inner"
    elif max(t["sO"], t["sI"]) > 2.0:
        pred = "outer"
    else:
        pred = "healthy"
    hit[L][1] += 1
    hit[L][0] += int(pred == L)
for k, v in hit.items():
    print(f"  {k:8s} {v[0]}/{v[1]}")
