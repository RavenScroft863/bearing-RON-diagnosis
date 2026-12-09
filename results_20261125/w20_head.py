#!/usr/bin/env python3
"""W20 -- CWRU 学习型头（复用 w13 缓存的阶次图 + 物理量），三协议。

标签：130-133 重标为外圈（早期），见 w19。
  A  录制内 70/30（可判别性上界）
  B  留录制 LORO
  C  留转速（130/131/132/133/97 各自转速不同，按 rpm 分折）
"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

z = np.load("/data/cache/cwru_w13.npz", allow_pickle=True)
X, Fv, y, rec = z["X"], z["F"].copy(), z["y"].copy(), z["rec"]
RPM = {"97": 1796, "130": 1796, "131": 1773, "132": 1750, "133": 1725, "100": 1725,
       "107": 1796, "118": 1796, "185": 1796, "222": 1796, "135": 1796,
       "105": 1797, "169": 1796, "209": 1797}
REL = {"130": 0, "131": 0, "132": 0, "133": 0}     # 0 是 healthy 索引？不，下面重映射
# 重映射：healthy=0, outer=1, inner=2, ball=3
fix = {"130": 1, "131": 1, "132": 1, "133": 1}
for i, r in enumerate(rec):
    if r in fix:
        y[i] = 1
CLS = ["healthy", "outer", "inner", "ball"]
Fv = np.where(np.isfinite(Fv), Fv, 0.0)


class DS(Dataset):
    def __init__(s, X, Fv, y):
        s.X, s.F, s.y = X, Fv, y
    def __len__(s):
        return len(s.y)
    def __getitem__(s, i):
        return torch.from_numpy(s.X[i]), torch.from_numpy(s.F[i]), torch.tensor(int(s.y[i]))


class Block(nn.Module):
    def __init__(s, ci, co, k=5, st=2):
        super().__init__()
        p = k // 2
        s.c1 = nn.Conv1d(ci, co, k, stride=st, padding=p, bias=False)
        s.b1 = nn.BatchNorm1d(co)
        s.c2 = nn.Conv1d(co, co, k, padding=p, bias=False)
        s.b2 = nn.BatchNorm1d(co)
        s.sc = nn.Sequential(nn.Conv1d(ci, co, 1, stride=st, bias=False), nn.BatchNorm1d(co))
    def forward(s, x):
        h = F.relu(s.b1(s.c1(x)))
        return F.relu(s.b2(s.c2(h)) + s.sc(x))


class Net(nn.Module):
    def __init__(s, nf=7, w=24, nc=4):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(2, w, 15, stride=2, padding=7, bias=False),
                               nn.BatchNorm1d(w), nn.ReLU())
        s.body = nn.Sequential(Block(w, w), Block(w, w * 2), Block(w * 2, w * 4))
        s.pool = nn.AdaptiveAvgPool1d(1)
        s.mlp = nn.Sequential(nn.Linear(nf, 32), nn.ReLU())
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(w * 4 + 32, 64), nn.ReLU(),
                               nn.Linear(64, nc))
    def forward(s, x, f):
        h = s.pool(s.body(s.stem(x))).squeeze(-1)
        return s.head(torch.cat([h, s.mlp(f)], 1))


def fit(tr, va, epochs=40, bs=64, lr=2e-3, w=24, seed=0, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
    mu, sd = Fv[tr].mean(0), Fv[tr].std(0) + 1e-9
    dl = DataLoader(DS(X[tr], (Fv[tr] - mu) / sd, y[tr]), batch_size=bs, shuffle=True)
    dv = DataLoader(DS(X[va], (Fv[va] - mu) / sd, y[va]), batch_size=128)
    net = Net(Fv.shape[1], w=w)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                              total_steps=max(1, len(dl)) * epochs)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train()
        for x, f, yy in dl:
            if len(yy) < 2:
                continue
            loss = lf(net(x, f), yy)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    net.eval()
    cm = np.zeros((4, 4), int)
    with torch.no_grad():
        for x, f, yy in dv:
            for t, p in zip(yy.numpy(), net(x, f).argmax(1).numpy()):
                cm[t, p] += 1
    return cm


def rep(name, cms):
    cm = sum(cms)
    n = cm.sum()
    per = [f"{CLS[i]}:{cm[i, i]}/{cm[i].sum()}" for i in range(4) if cm[i].sum()]
    print(f"{name:22s} pooled={np.trace(cm)/n:.3f}  " + " ".join(per))
    return dict(pooled=float(np.trace(cm) / n), cm=cm.tolist())


if __name__ == "__main__":
    print("class counts", np.bincount(y, minlength=4).tolist())
    out = {}
    # A 录制内 70/30
    cms = []
    for r in sorted(set(rec)):
        i = np.where(rec == r)[0]
        k = int(0.7 * len(i))
        cms.append(fit(i[:k], i[k:], epochs=30))
    out["A_within"] = rep("A 录制内 70/30", cms)
    # B 留录制
    cms = []
    for r in sorted(set(rec)):
        va = np.where(rec == r)[0]
        tr = np.where(rec != r)[0]
        cms.append(fit(tr, va, epochs=40))
    out["B_loro"] = rep("B 留录制 LORO", cms)
    # C 留转速
    cms = []
    rp = np.array([RPM[r] for r in rec])
    for v in sorted(set(rp)):
        va = np.where(rp == v)[0]
        tr = np.where(rp != v)[0]
        cms.append(fit(tr, va, epochs=40))
        print(f"   rpm={v} n_va={len(va)}", flush=True)
    out["C_lospeed"] = rep("C 留转速", cms)
    json.dump(out, open("out_w1/w20_cwru_head.json", "w"), ensure_ascii=False, indent=1)
