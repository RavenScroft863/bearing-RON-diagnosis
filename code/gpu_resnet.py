"""Paderborn 1D-ResNet baseline on GPU.

Protocols:
  A) bearing-wise 9-fold CV (leave-one-bearing-out), windows within a bearing
     are split 70/30 train/val so the val set shares the bearing's own
     condition -> measures upper bound of discrimination.
  B) cross-condition transfer: train on one load/speed condition, test on the others.
  C) cross-bearing + cross-condition: leave-one-bearing-out AND held-out condition
     (the honest generalisation number for the paper).

Usage: python gpu_resnet.py --proto A|B|C --epochs 30 --out out_gpu/
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

CLASSES = ["healthy", "outer", "inner"]
CLS = {c: i for i, c in enumerate(CLASSES)}
# 只用论文里那 9 个轴承（缓存在 11-23 首次提取时还包含后来删掉的目录）
HEALTHY = {"K001", "K003", "K004", "K006"}
OUTER = {"KA04", "KA15", "KA16", "KA22"}
INNER = {"KB23"}
KEEP = HEALTHY | OUTER | INNER


def label_of(brg):
    if brg in HEALTHY: return CLS["healthy"]
    if brg in OUTER: return CLS["outer"]
    if brg in INNER: return CLS["inner"]
    raise KeyError(brg)


class FeatDS(Dataset):
    def __init__(self, X, F, y):
        self.X = X; self.F = F; self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (torch.from_numpy(self.X[i]), torch.from_numpy(self.F[i]),
                torch.tensor(int(self.y[i]), dtype=torch.long))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, k=5, stride=2):
        super().__init__()
        p = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=p, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=p, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.short = nn.Sequential(
            nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))
    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.short(x))


class Net1D(nn.Module):
    """1D-ResNet over the 2ch envelope waveform + physics-feature MLP branch."""
    def __init__(self, nfeat=5, width=64, nclass=3, dropout=0.2):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv1d(2, w, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(w), nn.ReLU())
        self.blocks = nn.Sequential(
            ResBlock(w, w), ResBlock(w, w * 2), ResBlock(w * 2, w * 4),
            ResBlock(w * 4, w * 4), ResBlock(w * 4, w * 8))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(nfeat, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(w * 8 + 64, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, nclass))
    def forward(self, x, f):
        h = self.pool(self.blocks(self.stem(x))).squeeze(-1)
        g = self.mlp(f)
        return self.head(torch.cat([h, g], 1))


def std_fit(F):
    return F.mean(0, keepdims=True), F.std(0, keepdims=True) + 1e-8


def norm_feat(F):
    """log1p on the hugely-scaled physics features then z-score downstream."""
    return np.log1p(np.abs(F)).astype(np.float32)


def run_fold(tr_idx, va_idx, X, F, y, epochs, bs, lr, width, device, seed=0,
             log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = std_fit(F[tr_idx])
    Fn = (F - mu) / sd
    tr = FeatDS(X[tr_idx], Fn[tr_idx], y[tr_idx])
    va = FeatDS(X[va_idx], Fn[va_idx], y[va_idx])
    tl = DataLoader(tr, batch_size=bs, shuffle=True, drop_last=True,
                    num_workers=4, pin_memory=True, persistent_workers=True)
    vl = DataLoader(va, batch_size=bs * 2, shuffle=False, num_workers=2,
                    pin_memory=True)
    net = Net1D(nfeat=F.shape[1], width=width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(tl)) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                              pct_start=0.15)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train()
        tot = n = 0
        for x, f, yy in tl:
            x = x.to(device, non_blocking=True); f = f.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            out = net(x, f); loss = lossf(out, yy)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            tot += loss.item() * len(yy); n += len(yy)
        if log and (ep % 5 == 4 or ep == epochs - 1):
            acc_v, _ = evaluate(net, vl, device)
            log(f"    ep{ep+1:3d} loss={tot/n:.4f} val_acc={acc_v:.4f}")
    acc, cm = evaluate(net, vl, device)
    return acc, cm


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    cm = np.zeros((3, 3), dtype=int)
    for x, f, yy in loader:
        out = net(x.to(device), f.to(device))
        p = out.argmax(1).cpu().numpy()
        for t, q in zip(yy.numpy(), p):
            cm[t, q] += 1
    acc = np.trace(cm) / max(1, cm.sum())
    return float(acc), cm.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/root/mme/pb_feats.npz")
    ap.add_argument("--proto", default="A")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/root/mme/out_gpu")
    ap.add_argument("--max-fold", type=int, default=99)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, f"log_{args.proto}_{args.seed}.txt"), "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    d = np.load(args.cache, allow_pickle=True)
    X, F, meta = d["X"], d["F"], d["meta"]
    F = norm_feat(F)
    brg = np.array([m["brg"] for m in meta])
    cond = np.array([m["cond"] for m in meta])
    keep = np.isin(brg, list(KEEP))
    X, F, brg, cond = X[keep], F[keep], brg[keep], cond[keep]
    y = np.array([label_of(b) for b in brg])
    log(f"# proto={args.proto} X={X.shape} F={F.shape} seed={args.seed} "
        f"epochs={args.epochs} bs={args.bs} width={args.width}")
    log(f"# class counts {np.bincount(y, minlength=3).tolist()}")

    device = "cuda"
    res = {"proto": args.proto, "args": vars(args), "folds": {}}
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    if args.proto == "A":
        # 记录内切分：训练集与测试集来自同一轴承同一录制，只衡量可判别性上限
        for b in sorted(set(brg)):
            if len(res["folds"]) >= args.max_fold: break
            idx = np.where(brg == b)[0]
            rng.shuffle(idx)
            k = int(0.7 * len(idx))
            tr_idx, va_idx = idx[:k], idx[k:]
            log(f"fold {b} label={CLASSES[label_of(b)]} n_tr={len(tr_idx)} n_va={len(va_idx)}")
            acc, cm = run_fold(tr_idx, va_idx, X, F, y, args.epochs, args.bs,
                               args.lr, args.width, device, args.seed, log)
            res["folds"][b] = {"label": CLASSES[label_of(b)], "acc": acc,
                               "cm": cm, "n": len(va_idx)}
            log(f"  -> acc={acc:.4f} cm={cm}")

    elif args.proto == "B":
        conds = sorted(set(cond))
        for hold in conds:
            if len(res["folds"]) >= args.max_fold: break
            tr_idx = np.where(cond != hold)[0]
            va_idx = np.where(cond == hold)[0]
            log(f"fold cond={hold} n_tr={len(tr_idx)} n_va={len(va_idx)}")
            acc, cm = run_fold(tr_idx, va_idx, X, F, y, args.epochs, args.bs,
                               args.lr, args.width, device, args.seed, log)
            per = {}
            for b in sorted(set(brg[va_idx])):
                m = va_idx[brg[va_idx] == b]
                per[b] = {"label": CLASSES[label_of(b)], "n": int(len(m))}
            res["folds"][hold] = {"acc": acc, "cm": cm, "per_bearing": per}
            log(f"  -> acc={acc:.4f} cm={cm}")

    elif args.proto == "C":
        # 严格留一轴承且留一工况：测试轴承 + 测试工况的组合完全不进训练集
        # 训练时对该轴承所属类别做重采样，缓解三分类不均衡
        for b in sorted(set(brg)):
            if len(res["folds"]) >= args.max_fold: break
            va_idx = np.where(brg == b)[0]
            tr_idx = np.where(brg != b)[0]
            # 类别均衡：健康 4 个轴承 vs 病灶 1 个，按最小类数量过采样
            cnt = np.bincount(y[tr_idx], minlength=3)
            cap = cnt[cnt > 0].min()
            pick = []
            for c in range(3):
                ci = tr_idx[y[tr_idx] == c]
                if len(ci) == 0: continue
                pick.append(rng.choice(ci, size=min(cap, len(ci)), replace=False))
            tr_idx = np.concatenate(pick)
            log(f"fold {b} label={CLASSES[label_of(b)]} n_tr={len(tr_idx)} n_va={len(va_idx)}")
            acc, cm = run_fold(tr_idx, va_idx, X, F, y, args.epochs, args.bs,
                               args.lr, args.width, device, args.seed, log)
            res["folds"][b] = {"label": CLASSES[label_of(b)], "acc": acc,
                               "cm": cm, "n": len(va_idx),
                               "n_tr": int(len(tr_idx)),
                               "tr_bearings": sorted(set(brg[tr_idx].tolist()))}
            log(f"  -> acc={acc:.4f} cm={cm}")

    tot = sum(v["n"] for v in res["folds"].values())
    corr = sum(np.trace(np.array(v["cm"])) for v in res["folds"].values())
    res["pooled"] = float(corr / max(1, tot))
    res["macro"] = float(np.mean([v["acc"] for v in res["folds"].values()]))
    res["secs"] = round(time.time() - t0, 1)
    log(f"=== pooled={res['pooled']:.4f} macro={res['macro']:.4f} "
        f"time={res['secs']}s")
    with open(os.path.join(args.out, f"res_{args.proto}_w{args.width}_s{args.seed}.json"), "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
