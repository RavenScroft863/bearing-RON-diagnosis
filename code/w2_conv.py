#!/usr/bin/env python3
"""
W2-fast : leave-one-recording-out with a CPU-cheap learned head.

Front-end identical to w2_transformer.py (cache is reused). Head: 1-D CNN over
the 2-channel order image + a small MLP on the 3 physics features. ~0.5 s/fold.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w2_transformer as W  # reuse build()/cache

torch.set_num_threads(2)
OUT = W.OUT
CLASSES = W.CLASSES


class ConvHead(nn.Module):
    def __init__(self, nfeat=3, ncls=3, ch=16):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv1d(2, ch, 9, padding=4), nn.BatchNorm1d(ch), nn.SiLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(ch, ch * 2, 7, padding=3), nn.BatchNorm1d(ch * 2), nn.SiLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(ch * 2, ch * 2, 5, padding=2), nn.BatchNorm1d(ch * 2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.f = nn.Sequential(nn.Linear(nfeat, 16), nn.SiLU())
        self.o = nn.Linear(ch * 2 * 8 + 16, ncls)

    def forward(self, x, f):
        z = self.c(x).flatten(1)
        return self.o(torch.cat([z, self.f(f)], -1))


def fit_predict(Xtr, Ftr, ytr, Xte, Fte, epochs=40, lr=3e-3, seed=0, fusion=0.0):
    torch.manual_seed(seed)
    ti = torch.tensor([CLASSES.index(v) for v in ytr])
    net = ConvHead()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    Xt = torch.tensor(np.asarray(Xtr, np.float32)); Ft = torch.tensor(np.asarray(Ftr, np.float32))
    n = len(ti); bs = 32
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((n + bs - 1) // bs))
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; opt.zero_grad()
            lf(net(Xt[b], Ft[b]), ti[b]).backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        logit = net(torch.tensor(np.asarray(Xte, np.float32)), torch.tensor(np.asarray(Fte, np.float32))).numpy()
    if fusion > 0:
        phi = np.asarray(Fte)[:, 0]
        p_in = 1.0 / (1.0 + np.exp(-phi))
        prior = np.stack([0.55 * np.ones_like(p_in), 0.5 * (1 - p_in), 0.5 * p_in], 1)
        logit = logit + fusion * np.log(prior + 1e-9)
    return logit.argmax(1)


def main():
    X, F, y, fid = W.build()
    sp = np.array([W.SET[f][1] for f in fid], float)
    hm = y == "healthy"
    p = np.polyfit(sp[hm] / 60.0, F[hm, 2], 1)
    Fz = np.stack([F[:, 0], F[:, 2] - np.polyval(p, sp / 60.0), np.log(F[:, 1] + 1)], 1).astype(np.float32)
    Fz = Fz / (Fz.std(0) + 1e-9)
    res = {}
    for fusion in (0.0, 0.5, 1.0, 2.0):
        t0 = time.time(); yt, yp, per = [], [], {}
        for f in sorted(set(fid)):
            te = fid == f
            pr = fit_predict(X[~te], Fz[~te], y[~te], X[te], Fz[te], fusion=fusion)
            pred = [CLASSES[i] for i in pr]
            per[f] = dict(label=W.SET[f][0], n=int(te.sum()),
                          acc=float(np.mean(np.array(pred) == y[te])),
                          pred={c: pred.count(c) for c in CLASSES})
            yt += list(y[te]); yp += pred
        cm = np.zeros((3, 3), int)
        for a_, b_ in zip(yt, yp):
            cm[CLASSES.index(a_), CLASSES.index(b_)] += 1
        acc = float(np.trace(cm) / cm.sum())
        print(f"\nfusion={fusion}  pooled={acc*100:.1f}%  "
              f"fold-mean={np.mean([v['acc'] for v in per.values()])*100:.1f}%  "
              f"({time.time()-t0:.0f}s)")
        for i, c in enumerate(CLASSES):
            print(f"  true {c:7s} -> " + "  ".join(f"{CLASSES[j]}:{cm[i,j]:3d}" for j in range(3)))
        for f, v in per.items():
            print(f"  {f:4s} {v['label']:8s} acc={v['acc']*100:5.1f}% {v['pred']}")
        res[str(fusion)] = dict(pooled=acc, confusion=cm.tolist(), per_record=per)
    (OUT / "w2_conv_loro.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", OUT / "w2_conv_loro.json")


if __name__ == "__main__":
    main()
