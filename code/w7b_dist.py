#!/usr/bin/env python3
"""W7b -- 特征可分性的上界诊断（不训模型）。

对基线归一化后的 5 维特征，算每对类别的 Fisher 比（类间/类内方差），
以及单个特征的 AUC，判断"到底是特征不够还是分类器不够"。
"""
import itertools, json
import numpy as np

F = np.load("/data/cache/F_w5.npy")
meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
brg = np.array([m["brg"] for m in meta])
cond = np.array([m["cond"] for m in meta])

HEALTHY = {"K001", "K003", "K004", "K006"}
OUTER = {"KA04", "KA15", "KA16", "KA22"}
INNER = {"KI01", "KI16", "KI18"}
LAB = {}
for s, n in ((HEALTHY, 0), (OUTER, 1), (INNER, 2)):
    for b in s:
        LAB[b] = n
NAMES = ["phi", "logSmax", "logE", "log uS", "log uI"]

Z = np.column_stack([F[:, 0], np.log(F[:, 1] + 1.0), F[:, 2],
                     np.log(F[:, 3] + 1.0), np.log(F[:, 4] + 1.0)])
Z = np.where(np.isfinite(Z), Z, 0.0)
base = {}
for c in sorted(set(cond)):
    mm = np.isin(brg, list(HEALTHY)) & (cond == c)
    base[c] = np.median(Z[mm], 0)
m = np.isin(brg, list(LAB))
Zn = Z[m] - np.vstack([base[c] for c in cond[m]])
y = np.array([LAB[b] for b in brg[m]])

CL = ["healthy", "outer", "inner"]
out = {}
print("=== Fisher 比（每维，越大越好分）")
for a, b in itertools.combinations(range(3), 2):
    A, B = Zn[y == a], Zn[y == b]
    num = (A.mean(0) - B.mean(0)) ** 2
    den = A.var(0) + B.var(0) + 1e-12
    r = num / den
    out[f"{CL[a]}_vs_{CL[b]}"] = {n: round(float(v), 3) for n, v in zip(NAMES, r)}
    print(f"{CL[a]:8s} vs {CL[b]:8s}", {n: round(float(v), 2) for n, v in zip(NAMES, r)})

print("\n=== 每类特征的均值（基线归一化后）")
for k in range(3):
    print(f"{CL[k]:8s}", {n: round(float(v), 2) for n, v in zip(NAMES, Zn[y == k].mean(0))})

# 最简单的判别器：只看 log uI（内圈）和 log uS（外圈）
# 这已经是"人看着梳状谱打分"的上界
print("\n=== 手工阈值规则（不看轴承身份，用训练折选阈值）")


def rule(tr, te):
    mu = Zn[tr].mean(0); sd = Zn[tr].std(0) + 1e-9
    A, B = (Zn[tr] - mu) / sd, (Zn[te] - mu) / sd
    # 线性判别：inner 用 log uI，outer 用 -log uS + phi，健康默认
    yt = y[tr]
    w1 = A[yt == 2].mean(0) - A[yt == 0].mean(0)
    w2 = A[yt == 1].mean(0) - A[yt == 0].mean(0)
    s1, s2 = B @ w1, B @ w2
    s1t, s2t = A @ w1, A @ w2
    t1 = (s1t[yt == 2].mean() + s1t[yt == 0].mean()) / 2
    t2 = (s2t[yt == 1].mean() + s2t[yt == 0].mean()) / 2
    pred = np.zeros(len(te), int)
    pred[s2 > t2] = 1
    pred[s1 > t1] = 2
    return pred


te_all, pr_all = [], []
bm = brg[m]
for b in sorted(set(bm)):
    te = np.where(bm == b)[0]
    tr = np.where(bm != b)[0]
    te_all.append(te); pr_all.append(rule(tr, te))
p = np.concatenate(pr_all); t = np.concatenate(te_all)
print(f"2 线性判别器 LORO acc={(p == y[t]).mean():.3f}")
cm = np.zeros((3, 3), int)
for aa, bb in zip(y[t], p):
    cm[aa, bb] += 1
print("cm", cm.tolist())
out["lda2_loro_acc"] = round(float((p == y[t]).mean()), 4)
json.dump(out, open("out_w1/w7b_dist.json", "w"), ensure_ascii=False, indent=1)
