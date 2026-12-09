#!/usr/bin/env python3
"""W7e -- LORO 分数分布 ROC/AUC，去掉手选阈值，看这两组特征到底有多少可分性。"""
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


def auc(s, t):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1, n0 = t.sum(), (1 - t).sum()
    return (r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


out = {}
for name, mode in (("LDA_LORO", "w"), ("raw_logE", 2), ("raw_phi", 0), ("raw_loguI", 4)):
    ss, tt = [], []
    for bb in sorted(set(b)):
        te, tr = np.where(b == bb)[0], np.where(b != bb)[0]
        mu, sd = Zr[tr].mean(0), Zr[tr].std(0) + 1e-9
        A, B = (Zr[tr] - mu) / sd, (Zr[te] - mu) / sd
        if mode == "w":
            w = A[y[tr] == 1].mean(0) - A[y[tr] == 0].mean(0)
            w = w / (np.linalg.norm(w) + 1e-9)
            ss.append(B @ w)
        else:
            ss.append(Zr[te][:, mode])
        tt.append(y[te])
    s, t = np.concatenate(ss), np.concatenate(tt)
    a = auc(s, t)
    out[name] = round(float(a), 4)
    # 最佳阈值下的召回/特异度（上界，仅作参考）
    thr = np.quantile(s, 1 - 0.05) if a > 0.5 else np.quantile(s, 0.05)
    p = (s > thr) if a > 0.5 else (s < thr)
    print(f"{name:10s} AUC={a:.4f} @5%FPR recall={(p & (t==1)).sum()/(t==1).sum():.3f} spec={(~p & (t==0)).sum()/(t==0).sum():.3f}")
json.dump(out, open("out_w1/w7e_curve.json", "w"), indent=1)
