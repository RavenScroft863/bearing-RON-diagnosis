#!/usr/bin/env python3
"""W7 -- 同轴承健康基线归一化（field-realistic 协议）。

现场部署的做法：新托辊先跑一段健康基线 -> 每条振动的特征除以基线 -> 再看剩余量。
这里用 PU 的同轴承同工况其它录制做基线（leave-one-record-out），评估两类任务：
  T1 二分类：健康 vs 该轴承自身出现故障（同一轴承前后对比）
  T2 三分类：healthy / outer / inner（不含 ball，PU 球故障只有 1 个轴承）

只跑健康轴承 + 外圈 + 强内圈（KI01/KI16/KI18），特征 = F_w5 的 [phi, log smax, log E, uS, uI]。
"""
import json
import numpy as np

F = np.load("/data/cache/F_w5.npy")
meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
brg = np.array([m["brg"] for m in meta])
cond = np.array([m["cond"] for m in meta])
code = np.array([m["code"] for m in meta])

HEALTHY = {"K001", "K003", "K004", "K006"}
OUTER = {"KA04", "KA15", "KA16", "KA22"}
INNER = {"KI01", "KI16", "KI18"}
LAB = {}
for s, n in ((HEALTHY, 0), (OUTER, 1), (INNER, 2)):
    for b in s:
        LAB[b] = n

Z = np.column_stack([F[:, 0], np.log(F[:, 1] + 1.0), F[:, 2],
                     np.log(F[:, 3] + 1.0), np.log(F[:, 4] + 1.0)])
Z = np.where(np.isfinite(Z), Z, 0.0)

# 健康基线：同工况下所有健康录制的中位数（不看被测轴承，避免泄漏）
base = {}
for c in sorted(set(cond)):
    m = np.isin(brg, list(HEALTHY)) & (cond == c)
    base[c] = np.median(Z[m], 0)

m = np.isin(brg, list(LAB))
Zm = Z[m] - np.vstack([base[c] for c in cond[m]])     # 基线归一化后的剩余量
ym = np.array([LAB[b] for b in brg[m]])
bm = brg[m]
print(f"n={len(ym)} class={np.bincount(ym,minlength=3).tolist()}")


def ncm(tr, te):
    """最近类均值（等价于 1-NN 到类中心），白化后计算。"""
    mu, sd = Zm[tr].mean(0), Zm[tr].std(0) + 1e-9
    A = (Zm[tr] - mu) / sd
    B = (Zm[te] - mu) / sd
    cent = np.vstack([A[ym[tr] == k].mean(0) for k in range(3)])
    d = ((B[:, None, :] - cent[None]) ** 2).sum(-1)
    return d.argmin(1)


def report(name, res, te):
    acc = (res == ym[te]).mean()
    cm = np.zeros((3, 3), int)
    for t, p in zip(ym[te], res):
        cm[t, p] += 1
    print(f"{name:28s} acc={acc:.3f} n={len(te):4d} cm={cm.tolist()}")
    return acc, cm.tolist()


out = {}
# 协议 1：留一轴承（跨轴承，无基线共享泄漏，但同类别的其它轴承进训练）
te_all, res_all = [], []
for b in sorted(set(bm)):
    te = np.where(bm == b)[0]
    tr = np.where(bm != b)[0]
    te_all.append(te)
    res_all.append(ncm(tr, te))
te = np.concatenate(te_all)
res = np.concatenate(res_all)
out["loro"] = dict(zip(("acc", "cm"), report("LORO + 基线归一化", res, te)))

# 协议 2：留一工况（跨转速）
te_all, res_all = [], []
for c in sorted(set(cond[m])):
    te = np.where(cond[m] == c)[0]
    tr = np.where(cond[m] != c)[0]
    te_all.append(te)
    res_all.append(ncm(tr, te))
te = np.concatenate(te_all)
res = np.concatenate(res_all)
out["loco"] = dict(zip(("acc", "cm"), report("留一工况 + 基线归一化", res, te)))

# 对照：不做基线归一化
Zraw = Z[m]
Zm_save = Zm.copy()
Zm[:] = Zraw
te_all, res_all = [], []
for b in sorted(set(bm)):
    te = np.where(bm == b)[0]
    tr = np.where(bm != b)[0]
    te_all.append(te)
    res_all.append(ncm(tr, te))
out["loro_raw"] = dict(zip(("acc", "cm"),
                           report("LORO 无基线归一化", np.concatenate(res_all),
                                  np.concatenate(te_all))))
Zm[:] = Zm_save

json.dump(out, open("out_w1/w7_baseline.json", "w"), ensure_ascii=False, indent=1)
