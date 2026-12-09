#!/usr/bin/env python3
"""W7d -- 二分类检测，判别方向交给训练折（W7c 里手选方向导致 AUC<0.5）。"""
import json
import numpy as np

F = np.load("/data/cache/F_w5.npy")
meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
brg = np.array([m["brg"] for m in meta])
cond = np.array([m["cond"] for m in meta])
HEALTHY = {"K001", "K003", "K004", "K006"}
FAULT = {"KA04", "KA15", "KA16", "KA22", "KI01", "KI16", "KI18"}
Z = np.column_stack([F[:, 0], np.log(F[:, 1] + 1.0), F[:, 2],
                     np.log(F[:, 3] + 1.0), np.log(F[:, 4] + 1.0)])
Z = np.where(np.isfinite(Z), Z, 0.0)
base = {c: np.median(Z[np.isin(brg, list(HEALTHY)) & (cond == c)], 0) for c in sorted(set(cond))}
keep = np.isin(brg, list(HEALTHY | FAULT))
Zr = Z[keep] - np.vstack([base[c] for c in cond[keep]])
y = np.isin(brg[keep], list(FAULT)).astype(int)
b = brg[keep]
res, allp, allt, alls = {}, [], [], []
for bb in sorted(set(b)):
    te = np.where(b == bb)[0]
    tr = np.where(b != bb)[0]
    mu, sd = Zr[tr].mean(0), Zr[tr].std(0) + 1e-9
    A, B = (Zr[tr] - mu) / sd, (Zr[te] - mu) / sd
    w = A[y[tr] == 1].mean(0) - A[y[tr] == 0].mean(0)      # 方向由训练折决定
    w = w / (np.linalg.norm(w) + 1e-9)
    sA, sB = A @ w, B @ w
    print(f"  [dbg] {bb} w={np.round(w,3)} sA med={np.median(sA):.4f} pos={y[tr].sum()}")
    thr = np.median(sA) if y[tr].sum() == 0 else (sA[y[tr] == 1].mean() + sA[y[tr] == 0].mean()) / 2
    allp.append((sB > thr).astype(int)); allt.append(y[te]); alls.append(sB)
p, t, s = np.concatenate(allp), np.concatenate(allt), np.concatenate(alls)
tp = ((p == 1) & (t == 1)).sum(); fn = ((p == 0) & (t == 1)).sum()
fp = ((p == 1) & (t == 0)).sum(); tn = ((p == 0) & (t == 0)).sum()
print(f"LORO 检测 acc={(tp+tn)/len(t):.3f} recall={tp/(tp+fn):.3f} spec={tn/(tn+fp):.3f} f1={2*tp/(2*tp+fp+fn):.3f}")
# AUC
o = np.argsort(s)
r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
n1, n0 = t.sum(), (1 - t).sum()
auc = (r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
print(f"AUC={auc:.4f}  n1={n1} n0={n0}")
res["loro"] = dict(acc=round((tp + tn) / len(t), 4), recall=round(tp / (tp + fn), 4),
                   spec=round(tn / (tn + fp), 4), f1=round(2 * tp / (2 * tp + fp + fn), 4),
                   auc=round(float(auc), 4))
# 分轴承看
for bb in sorted(set(b)):
    mm = b == bb
    pred = np.concatenate(allp)[mm]; tt = np.concatenate(allt)[mm]
    print(f"  {bb} {'fault' if tt[0] else 'healthy':8s} n={mm.sum():5d} detect_rate={pred.mean():.3f}")
json.dump(res, open("out_w1/w7d_det2.json", "w"), indent=1)
