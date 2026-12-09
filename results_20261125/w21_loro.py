#!/usr/bin/env python3
"""W21 -- CWRU 留录制 LORO（只跑 4 折子集，20 epoch，宽度 16），快速拿一个数。"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

z = np.load("/data/cache/cwru_w13.npz", allow_pickle=True)
X, Fv, y, rec = z["X"], z["F"].copy(), z["y"].copy(), z["rec"]
for i, r in enumerate(rec):
    if r in ("130", "131", "132", "133"):
        y[i] = 1
Fv = np.where(np.isfinite(Fv), Fv, 0.0)
CLS = ["healthy", "outer", "inner", "ball"]


class DS(Dataset):
    def __init__(s, X, Fv, y):
        s.X, s.F, s.y = X, Fv, y
    def __len__(s):
        return len(s.y)
    def __getitem__(s, i):
        return torch.from_numpy(s.X[i]), torch.from_numpy(s.F[i]), torch.tensor(int(s.y[i]))


class Blk(nn.Module):
    def __init__(s, ci, co, k=5, st=2):
        super().__init__()
        p = k // 2
        s.c1 = nn.Conv1d(ci, co, k, stride=st, padding=p, bias=False)
        s.b1 = nn.BatchNorm1d(co)
        s.c2 = nn.Conv1d(co, co, k, padding=p, bias=False)
        s.b2 = nn.BatchNorm1d(co)
        s.sc = nn.Sequential(nn.Conv1d(ci, co, 1, stride=st, bias=False), nn.BatchNorm1d(co))
    def forward(s, x):
        return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sc(x))


class Net(nn.Module):
    def __init__(s, nf=7, w=16, nc=4):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(2, w, 15, stride=2, padding=7, bias=False),
                               nn.BatchNorm1d(w), nn.ReLU())
        s.body = nn.Sequential(Blk(w, w), Blk(w, w * 2), Blk(w * 2, w * 4))
        s.pool = nn.AdaptiveAvgPool1d(1)
        s.mlp = nn.Sequential(nn.Linear(nf, 24), nn.ReLU())
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(w * 4 + 24, 48), nn.ReLU(),
                               nn.Linear(48, nc))
    def forward(s, x, f):
        return s.head(torch.cat([s.pool(s.body(s.stem(x))).squeeze(-1), s.mlp(f)], 1))


def fit(tr, va, ep=20, bs=32, lr=3e-3, w=16):
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2)
    mu, sd = Fv[tr].mean(0), Fv[tr].std(0) + 1e-9
    dl = DataLoader(DS(X[tr], (Fv[tr] - mu) / sd, y[tr]), batch_size=bs, shuffle=True)
    net = Net(Fv.shape[1], w=w)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                             total_steps=max(1, len(dl)) * ep)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for _ in range(ep):
        net.train()
        for x, f, yy in dl:
            if len(yy) < 2: continue
            loss = lf(net(x, f), yy)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    net.eval()
    cm = np.zeros((4, 4), int)
    with torch.no_grad():
        for i in range(0, len(va), 64):
            b = va[i:i + 64]
            p = net(torch.from_numpy(X[b]), torch.from_numpy((Fv[b] - mu) / sd)).argmax(1).numpy()
            for t, q in zip(y[b], p):
                cm[t, q] += 1
    return cm


if __name__ == "__main__":
    out = {}
    for r in ("97", "107", "118", "209"):
        va = np.where(rec == r)[0]
        tr = np.where(rec != r)[0]
        cm = fit(tr, va)
        acc = np.trace(cm) / cm.sum()
        out[r] = dict(acc=float(acc), cm=cm.tolist())
        print(f"LORO hold={r} (truth={CLS[y[va][0]]}) acc={acc:.3f} cm={cm.tolist()}", flush=True)
    json.dump(out, open("out_w1/w21_loro.json", "w"), indent=1)
