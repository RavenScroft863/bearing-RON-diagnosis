#!/usr/bin/env python3
"""W5 评测 -- 2 核 CPU 版的 1D-CNN 头，5 类（healthy/outer/inner/ball）。

数据：/data/cache/{X_w5.npy,F_w5.npy,meta_w5.npy}（w5_pack.py 打包的 20 轴承）
协议：
  C  留一轴承（LORO，10 折：KI 只跑一折代表，其余 9 个各跑一折）
  B  跨工况（按 cond 留出，各跑一折）
输出：_proto/out_w1/eval_cpu_*.json

用法： python eval_cpu.py --proto C --folds 10 --epochs 20
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

CLASSES = ["healthy", "outer", "inner", "ball"]
CLS = {c: i for i, c in enumerate(CLASSES)}
HEALTHY = {"K001", "K003", "K004", "K006"}
OUTER = {"KA04", "KA15", "KA16", "KA22"}
INNER = {f"KI{i:02d}" for i in (1, 3, 4, 5, 7, 8, 14, 16, 17, 18, 21)}
BALL = {"KB23"}
OUT = Path(__file__).resolve().parent / "out_w1"


# KI03/KI04/KI05/KI07/KI08/KI14/KI17/KI21 的 uI 中位数在 1.5-4.1e9 区间，
# 与健康/外圈同一量级（真正的内圈 KI01/KI16/KI18 是 6.4-24e9），
# 即这批 "KI" 录制里 BPFI 梳状谱基本没出来，不能当内圈用。
STRONG_INNER = {"KI01", "KI16", "KI18"}
WEAK_INNER = INNER - STRONG_INNER


def label_of(b):
    for name, s in (("healthy", HEALTHY), ("outer", OUTER), ("inner", INNER), ("ball", BALL)):
        if b in s:
            return CLS[name]
    raise KeyError(b)


class DS(Dataset):
    def __init__(self, X, Fv, y):
        self.X, self.F, self.y = X, Fv, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.F[i]), torch.tensor(int(self.y[i]))


def norm_feat(Fv):
    # comb SNR 是 ~1e9 量级比值，先 log 再 z-score
    return np.log1p(np.abs(Fv)).astype(np.float32)


class Block(nn.Module):
    def __init__(self, cin, cout, k=5, s=2):
        super().__init__()
        p = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride=s, padding=p, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=p, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=s, bias=False),
                                nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.sc(x))


class Net(nn.Module):
    """轻量 1D-ResNet（宽度 16/32/64，约 12 万参数，2 核 CPU 可训）"""

    def __init__(self, nf, w=16, nc=4, dp=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, w, 15, stride=2, padding=7, bias=False),
                                  nn.BatchNorm1d(w), nn.ReLU())
        self.body = nn.Sequential(Block(w, w), Block(w, w * 2), Block(w * 2, w * 4),
                                  Block(w * 4, w * 4))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(nn.Linear(nf, 32), nn.ReLU(), nn.Dropout(dp))
        self.head = nn.Sequential(nn.Dropout(dp), nn.Linear(w * 4 + 32, 64), nn.ReLU(),
                                  nn.Dropout(dp), nn.Linear(64, nc))

    def forward(self, x, f):
        h = self.pool(self.body(self.stem(x))).squeeze(-1)
        return self.head(torch.cat([h, self.mlp(f)], 1))


def fit(Xtr, Ftr, ytr, Xva, Fva, yva, epochs, bs, lr, w, seed, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    mu, sd = Ftr.mean(0, keepdims=True), Ftr.std(0, keepdims=True) + 1e-8
    # 注意：本机 torch 2.15 的 BatchSampler(drop_last=True) 在 len(ds)==bs 时返回 0 个批，
    # 因此不用 drop_last，改用 batch_size=min(bs, len) 并容忍单样本批（BN 在 eval 模式处理）。
    bsr = min(bs, max(8, len(ytr) // 2))
    tr = DataLoader(DS(Xtr, (Ftr - mu) / sd, ytr), batch_size=bsr, shuffle=True,
                    drop_last=False, num_workers=0)
    va = DataLoader(DS(Xva, (Fva - mu) / sd, yva), batch_size=bs * 2, shuffle=False,
                    num_workers=0)
    net = Net(Ftr.shape[1], w=w, nc=len(CLASSES))
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                              total_steps=max(1, len(tr)) * epochs,
                                              pct_start=0.2)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train()
        tot = n = 0
        for x, f, yy in tr:
            if len(yy) < 2:      # BN 不能跑单样本批，直接跳过
                continue
            out = net(x, f)
            loss = lossf(out, yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            tot += loss.item() * len(yy)
            n += len(yy)
        if ep % 5 == 4 or ep == epochs - 1:
            cm = np.zeros((len(CLASSES),) * 2, int)
            net.eval()
            with torch.no_grad():
                for x, f, yy in va:
                    for t, p in zip(yy.numpy(), net(x, f).argmax(1).numpy()):
                        cm[t, p] += 1
            log(f"    ep{ep+1:3d} loss={tot/max(n,1):.4f} acc={np.trace(cm)/max(cm.sum(),1):.4f}")
    cm = np.zeros((len(CLASSES),) * 2, int)
    net.eval()
    with torch.no_grad():
        for x, f, yy in va:
            for t, p in zip(yy.numpy(), net(x, f).argmax(1).numpy()):
                cm[t, p] += 1
    return cm


KEEP_BRG_BASE = sorted(HEALTHY | OUTER | BALL | STRONG_INNER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto", default="C")
    ap.add_argument("--folds", type=int, default=10)   # C 协议用：KI 只跑 1 折 + 10 个非 KI
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-brg", type=int, default=150, help="每轴承最多采样多少窗")
    ap.add_argument("--tag", default="")
    ap.add_argument("--drop-weak-inner", type=int, default=0,
                    help="1=只保留 KI01/KI16/KI18 作内圈（默认只从留出折里剔除弱内圈）")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    logf = open(OUT / f"eval_cpu_{a.proto}{a.tag}.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    KEEP_BRG = sorted(HEALTHY | OUTER | BALL | (STRONG_INNER if a.drop_weak_inner else INNER))
    X = np.load("/data/cache/X_w5.npy", mmap_mode="r")
    Fv = norm_feat(np.load("/data/cache/F_w5.npy"))
    meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
    brg = np.array([m["brg"] for m in meta])
    cond = np.array([m["cond"] for m in meta])
    y = np.array([label_of(b) for b in brg], dtype=np.int64)
    rng = np.random.default_rng(a.seed)

    # 每个轴承等量采样，避免 KI 类 11 个轴承压倒性占多数
    idx_all = []
    for b in KEEP_BRG:
        i = np.where(brg == b)[0]
        if len(i) > a.per_brg:
            i = rng.choice(i, a.per_brg, replace=False)
        idx_all.append(i)
    idx_all = np.sort(np.concatenate(idx_all))
    Xa = np.ascontiguousarray(X[idx_all])
    Fa, ya, ba, ca = Fv[idx_all], y[idx_all], brg[idx_all], cond[idx_all]
    log(f"# proto={a.proto} n={len(ya)} X={Xa.shape} class={np.bincount(ya, minlength=4).tolist()}"
        f" epochs={a.epochs} w={a.width} bs={a.bs}")

    res = {"proto": a.proto, "args": vars(a), "folds": {}}
    t0 = time.time()

    if a.proto == "C":
        folds = [b for b in KEEP_BRG if not b.startswith("KI")] + ["KI*"]
        for b in folds[: a.folds]:
            if b == "KI*":
                va = np.where(np.isin(ba, list(STRONG_INNER)))[0]
                tr = np.where(~np.char.startswith(ba.astype(str), "KI"))[0]
            else:
                va = np.where(ba == b)[0]
                tr = np.where(ba != b)[0]
            # 类别均衡：按最小类过采样
            cnt = np.bincount(ya[tr], minlength=4)
            cap = int(cnt[cnt > 0].min())
            picks = [rng.choice(tr[ya[tr] == c], min(cap, (ya[tr] == c).sum()), replace=False)
                     for c in range(4) if (ya[tr] == c).sum()]
            tr = np.sort(np.concatenate(picks))
            log(f"fold {b} label={CLASSES[int(np.bincount(ya[va], minlength=4).argmax())]}"
                f" n_tr={len(tr)} n_va={len(va)}")
            cm = fit(Xa[tr], Fa[tr], ya[tr], Xa[va], Fa[va], ya[va],
                     a.epochs, a.bs, a.lr, a.width, a.seed, log)
            res["folds"][b] = {"cm": cm.tolist(), "n": int(len(va))}
            log(f"  -> acc={np.trace(cm)/len(va):.4f} cm={cm.tolist()}")

    elif a.proto == "B":
        for c in sorted(set(ca)):
            va = np.where(ca == c)[0]
            tr = np.where(ca != c)[0]
            cnt = np.bincount(ya[tr], minlength=4)
            cap = int(cnt[cnt > 0].min())
            picks = [rng.choice(tr[ya[tr] == k], min(cap, (ya[tr] == k).sum()), replace=False)
                     for k in range(4) if (ya[tr] == k).sum()]
            tr = np.sort(np.concatenate(picks))
            log(f"fold cond={c} n_tr={len(tr)} n_va={len(va)}")
            cm = fit(Xa[tr], Fa[tr], ya[tr], Xa[va], Fa[va], ya[va],
                     a.epochs, a.bs, a.lr, a.width, a.seed, log)
            res["folds"][c] = {"cm": cm.tolist(), "n": int(len(va))}
            log(f"  -> acc={np.trace(cm)/len(va):.4f} cm={cm.tolist()}")

    tot = sum(v["n"] for v in res["folds"].values())
    corr = sum(np.trace(np.array(v["cm"])) for v in res["folds"].values())
    res["pooled"] = float(corr / max(tot, 1))
    res["macro"] = float(np.mean([np.trace(v["cm"]) / v["n"] for v in res["folds"].values()]))
    res["secs"] = round(time.time() - t0, 1)
    log(f"=== pooled={res['pooled']:.4f} macro={res['macro']:.4f} time={res['secs']}s")
    json.dump(res, open(OUT / f"eval_cpu_{a.proto}{a.tag}_s{a.seed}.json", "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
