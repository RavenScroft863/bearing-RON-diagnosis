#!/usr/bin/env python3
"""W23 -- PU 最终重算：用 w6（±0.12 转频剔除 + 5 族梳状谱）重新打包并跑三维/两维判据。

与 w12 的区别：
  · 转频剔除容差 0.12（w12 是 0.05，导致 2 倍转频残留）
  · 物理量 8 维（含 2×BSF、BSF、FTF）
  · 判据同时看 BPFO/BPFI/2×BSF 三族
"""
import glob, json
import numpy as np

files = sorted(glob.glob("/data/cache/export_w6/*.npz"))
print(f"{len(files)} cached files")
rows = []
for f in files:
    z = np.load(f, allow_pickle=True)
    info = z["info"].item()
    ph = z["ph"]
    m = np.median(ph, 0)
    rows.append(dict(code=info["code"], brg=info["brg"], cond=info["cond"],
                     phi=float(m[0]), smax=float(m[1]), logE=float(m[2]),
                     sO=float(m[3]), sI=float(m[4]), sB2=float(m[5]),
                     sB=float(m[6]), sF=float(m[7])))
z0 = rows[0]
print("keys:", list(z0))
H = {"K001", "K003", "K004", "K006"}
O = {"KA04", "KA15", "KA16", "KA22"}
I = {"KI01", "KI16", "KI18"}
B = {"KB23"}


def lab(b):
    return ("healthy" if b in H else "outer" if b in O else "inner" if b in I else "ball" if b in B else "weak")


# 按 (轴承, 工况) 汇总
agg = {}
for r in rows:
    agg.setdefault((r["brg"], r["cond"]), []).append(r)
tab = {}
for (b, c), v in agg.items():
    tab[f"{b}|{c}"] = {k: float(np.median([x[k] for x in v])) for k in ("sO", "sI", "sB2", "sB", "sF")}
json.dump(tab, open("out_w1/w23_pu_final.json", "w"), ensure_ascii=False, indent=1)

print("\n=== 1500 rpm 三工况，sO / sI / s2B 中位数")
for b in sorted(H | O | I | B):
    line = []
    for c in ("15_1_10", "15_7_10", "15_7_4", "9_7_10"):
        k = f"{b}|{c}"
        if k in tab:
            t = tab[k]
            line.append(f"{c}:{t['sO']:.2f}/{t['sI']:.2f}/{t['sB2']:.2f}")
    print(f"{b:6s} {lab(b):8s} " + "  ".join(line))

# 判据评估（1500 rpm 三工况，用 sO>2 判外圈、sI>1.9 判内圈，与 w12 同一门限）
print("\n=== 免训练判据（w12 门限 sO>2 / sI>1.9）")
hit = {"healthy": [0, 0], "outer": [0, 0], "inner": [0, 0], "ball": [0, 0]}
for k, t in tab.items():
    b, c = k.split("|")
    if c == "9_7_10":
        continue
    L = lab(b)
    if L not in hit:
        continue
    pred = "outer" if t["sO"] > 2 else ("inner" if t["sI"] > 1.9 else "healthy")
    hit[L][1] += 1
    hit[L][0] += int(pred == L)
for k, v in hit.items():
    print(f"  {k:8s} {v[0]}/{v[1]}")
