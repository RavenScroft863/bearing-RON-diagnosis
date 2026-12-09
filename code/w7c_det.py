#!/usr/bin/env python3
"""W7c -- 早期故障检测（异常检测口径，不要求故障类型标签）。

现场最有用的任务其实是：托辊有没有问题（二分类），而不是内圈还是外圈。
协议：用同工况健康基线做归一化后，healthy vs 任一故障（outer ∪ inner），
      留一轴承 LORO；判别器用一维分数 s = max_i(z_i) 的 z 分数（i 为 5 维特征）。
"""
import json
import numpy as np

F = np.load("/data/cache/F_w5.npy")
meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
brg = np.array([m["brg"] for m in meta])
cond = np.array([m["cond"] for m in meta])
HEALTHY = {"K001", "K003", "K004", "K006"}
FAULT = {"KA04", "KA15", "KA16", "KA22", "KI01", "KI16", "KI18"}
NAMES = ["phi", "logSmax", "logE", "log uS", "log uI"]
Z = np.column_stack([F[:, 0], np.log(F[:, 1] + 1.0), F[:, 2],
                     np.log(F[:, 3] + 1.0), np.log(F[:, 4] + 1.0)])
Z = np.where(np.isfinite(Z), Z, 0.0)
base = {c: np.median(Z[np.isin(brg, list(HEALTHY)) & (cond == c)], 0) for c in sorted(set(cond))}
keep = np.isin(brg, list(HEALTHY | FAULT))
Zr = Z[keep] - np.vstack([base[c] for c in cond[keep]])
y = np.isin(brg[keep], list(FAULT)).astype(int)
b = brg[keep]
res = {}
for name, cols in (("all5", [0, 1, 2, 3, 4]), ("logE", [2]), ("uS_only", [3]),
                   ("phi+uS", [0, 3]), ("best3", [0, 2, 3])):
    preds, truth = [], []
    for bb in sorted(set(b)):
        te = np.where(b == bb)[0]
        tr = np.where(b != bb)[0]
        mu, sd = Zr[tr][:, cols].mean(0), Zr[tr][:, cols].std(0) + 1e-9
        A = (Zr[tr][:, cols] - mu) / sd
        B = (Zr[te][:, cols] - mu) / sd
        w = A[y[tr] == 1].mean(0) - A[y[tr] == 0].mean(0)
        sA, sB = A @ w, B @ w
        thr = (sA[y[tr] == 1].mean() + sA[y[tr] == 0].mean()) / 2
        preds.append((sB > thr).astype(int)); truth.append(y[te])
    p, t = np.concatenate(preds), np.concatenate(truth)
    tp = ((p == 1) & (t == 1)).sum(); fn = ((p == 0) & (t == 1)).sum()
    fp = ((p == 1) & (t == 0)).sum(); tn = ((p == 0) & (t == 0)).sum()
    acc = (tp + tn) / len(t)
    rec = tp / max(tp + fn, 1); spc = tn / max(tn + fp, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    res[name] = dict(acc=round(float(acc), 4), rec=round(float(rec), 4),
                     spec=round(float(spc), 4), f1=round(float(f1), 4))
    print(f"{name:10s} acc={acc:.3f} recall={rec:.3f} spec={spc:.3f} f1={f1:.3f}")
json.dump(res, open("out_w1/w7c_det.json", "w"), indent=1)
