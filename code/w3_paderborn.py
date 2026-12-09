#!/usr/bin/env python3
"""W3 -- Paderborn: order-domain RON validation + 3-class cross-condition test.

Bearing 6203 (Z=8, d=6.75 mm, D=28.5 mm). Theoretical orders recomputed for this
geometry (do not reuse the CWRU 6205 constants).

Protocol A (order stability)  : envelope-order comb SNR at k*BPFO / k*BPFI,
                                same bearing, 4 operating conditions.
Protocol B (cross-condition)  : train on N15_M07_F10, test on the other three
                                conditions (1500->900 rpm and load change).
Protocol C (LOBO)             : leave-one-bearing-out over 9 bearings.
"""
import collections
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as sig

import pb_load

OUT = Path(__file__).resolve().parent / "out_w1"
OUT.mkdir(exist_ok=True)

FS = 64000.0
Z, d, D = 8, 6.75, 28.5
K = dict(BPFO=Z / 2 * (1 - d / D),
         BPFI=Z / 2 * (1 + d / D),
         BSF=D / (2 * d) * (1 - (d / D) ** 2),
         FTF=0.5 * (1 - d / D))
NH = 8
# bearing -> class ; KAt damage table (Table 4/5 of the KAt publication)
LABEL = {"K001": "healthy", "K003": "healthy", "K004": "healthy", "K006": "healthy",
         "KA04": "outer", "KA15": "outer", "KA16": "outer", "KA22": "outer",
         "KB23": "inner"}
CLASSES = ["healthy", "outer", "inner"]


def bands():
    return [(1000, 2500), (1500, 3000), (2000, 3500), (2000, 4000),
            (3000, 5000), (4000, 5500), (5000, 7000), (7000, 9000),
            (9000, 12000), (12000, 16000), (16000, 20000), (20000, 26000)]


def band_env(x, band):
    sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
    return np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))


def kurt(x):
    x = x - x.mean()
    v = np.mean(x ** 2)
    return float(np.mean(x ** 4) / (v * v + 1e-30))


def pick_band(x):
    best = (-1.0, (2000.0, 4000.0))
    for b in bands():
        k = kurt(band_env(x, b))
        if k > best[0]:
            best = (k, b)
    return best[1], best[0]


def env_order(env, fr, omax=20.0, ppr=512):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0.0, ang[-1], int(max(ang[-1], 2 * np.pi) / (2 * np.pi) * ppr))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    rev = au[-1] / (2 * np.pi)
    o = np.fft.rfftfreq(len(ea), d=rev / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    m = o <= omax
    return o[m], a[m]


def comb_k(o, a, order0, kmax=NH, tol=0.10):
    v = []
    for k in range(1, kmax + 1):
        lo, hi = order0 * 0.55 * max(k - 1, 1), order0 * 0.95 * k
        m0 = (o > lo) & (o < hi)
        if not m0.any():
            continue
        base = np.median(a[m0]) + 1e-30
        m = np.abs(o - k * order0) <= tol * k
        if m.any():
            v.append(a[m].max() / base)
    if not v:
        return float("nan"), float("nan")
    return float(np.mean(v)), float(np.max(v))


def feats(x, fr, band):
    e = band_env(x, band)
    o, a = env_order(e, fr)
    sO, pO = comb_k(o, a, K["BPFO"])
    sI, pI = comb_k(o, a, K["BPFI"])
    return dict(phi=float(np.log((sI + 1e-9) / (sO + 1e-9))), sO=sO, sI=sI,
                smax=float(np.nanmax([sO, sI])),
                lrms=float(np.log(e.std() + 1e-30)))


def main():
    import glob
    files = sorted(glob.glob(pb_load.PB + "/*/*.mat"))
    print(f"{len(files)} records")
    rows = []
    for i, f in enumerate(files):
        try:
            r = pb_load.load(f)
        except Exception as e:
            print("skip", f, e); continue
        vib = r["vib"]; fr = pb_load.rpm(r) / 60.0
        if not np.isfinite(fr) or fr <= 0:
            fr = {"09": 900.0, "15": 1500.0}[r["code"][1:3]] / 60.0
        band, kb = pick_band(vib)
        d_ = feats(vib, fr, band)
        d_.update(code=r["code"], brg=r["brg"], label=LABEL.get(r["brg"], "?"),
                  cond=f"{r['speed_code']}_{r['load_code']}_{r['force_code']}",
                  rpm=round(fr * 60, 1), band=band, kurt=round(kb, 2))
        rows.append(d_)
        if i % 80 == 0:
            print(f"  {i}/{len(files)} {d_['code']} phi={d_['phi']:.2f} sO={d_['sO']:.1f} sI={d_['sI']:.1f}", flush=True)

    print("\n=== order-comb SNR by bearing (median over records) ===")
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        agg[r["brg"]][r["cond"]].append((r["sO"], r["sI"], r["phi"]))
    for brg in sorted(agg):
        lab = LABEL.get(brg, "?")
        line = []
        for cond in sorted(agg[brg]):
            a = np.array(agg[brg][cond])
            line.append(f"{cond}: sO={np.nanmedian(a[:,0]):6.1f} sI={np.nanmedian(a[:,1]):6.1f}")
        print(f"{brg:5s} {lab:8s} " + " | ".join(line))

    # ---- protocol B: train on 15_7_10, test on other conditions
    tr = [r for r in rows if r["cond"] == "15_7_10"]
    print(f"\n=== protocol B: train {len(tr)} (1500rpm/0.7Nm/1000N) ===")
    X = np.array([[r["phi"], np.log(r["smax"] + 1.0)] for r in tr])
    y = np.array([r["label"] for r in tr])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = (X - mu) / sd
    names = [c for c in CLASSES if (y == c).any()]
    C = np.stack([A[y == c].mean(0) for c in names])
    resB = {}
    for cond in ("09_7_10", "15_1_10", "15_7_04"):
        te = [r for r in rows if r["cond"] == cond]
        if not te:
            continue
        B = (np.array([[r["phi"], np.log(r["smax"] + 1.0)] for r in te]) - mu) / sd
        pred = [names[i] for i in ((B[:, None] - C[None]) ** 2).sum(2).argmin(1)]
        yt = [r["label"] for r in te]
        acc = float(np.mean(np.array(pred) == np.array(yt)))
        cm = np.zeros((3, 3), int)
        for t_, p_ in zip(yt, pred):
            cm[CLASSES.index(t_), CLASSES.index(p_)] += 1
        resB[cond] = dict(n=len(te), acc=acc, confusion=cm.tolist())
        print(f"  -> {cond}: n={len(te)} acc={acc*100:.1f}%  cm={cm.tolist()}")

    # ---- protocol C: leave-one-bearing-out, all conditions pooled
    print("\n=== protocol C: leave-one-bearing-out ===")
    brgs = sorted(set(r["brg"] for r in rows if r["label"] != "?"))
    yt, yp, per = [], [], {}
    for b in brgs:
        trr = [r for r in rows if r["brg"] != b]
        ter = [r for r in rows if r["brg"] == b]
        if not ter:
            continue
        Xtr = np.array([[r["phi"], np.log(r["smax"] + 1.0)] for r in trr])
        ytr = np.array([r["label"] for r in trr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        A = (Xtr - mu) / sd
        nm = [c for c in CLASSES if (ytr == c).any()]
        C = np.stack([A[ytr == c].mean(0) for c in nm])
        Xte = np.array([[r["phi"], np.log(r["smax"] + 1.0)] for r in ter])
        B = (Xte - mu) / sd
        pred = [nm[i] for i in ((B[:, None] - C[None]) ** 2).sum(2).argmin(1)]
        vl = [r["label"] for r in ter]
        acc = float(np.mean(np.array(pred) == np.array(vl)))
        per[b] = dict(label=LABEL[b], n=len(ter), acc=acc,
                      pred={c: pred.count(c) for c in CLASSES})
        yt += vl; yp += pred
        print(f"  {b:5s} {LABEL[b]:8s} n={len(ter):3d} acc={acc*100:5.1f}% {per[b]['pred']}")
    cm = np.zeros((3, 3), int)
    for t_, p_ in zip(yt, yp):
        cm[CLASSES.index(t_), CLASSES.index(p_)] += 1
    acc = float(np.trace(cm) / cm.sum())
    print(f"  pooled acc = {acc*100:.1f}%  (fold mean {np.mean([v['acc'] for v in per.values()])*100:.1f}%)")
    for i, c in enumerate(CLASSES):
        print(f"    true {c:7s} -> " + "  ".join(f"{CLASSES[j]}:{cm[i,j]:3d}" for j in range(3)))

    out = dict(geometry=dict(Z=Z, d=d, D=D, orders={k: round(v, 4) for k, v in K.items()}),
               n_records=len(rows), params="phi + log(s_max)", nharm=NH,
               protocolB=resB, protocolC=dict(per_bearing=per, pooled=acc,
                                              confusion=cm.tolist(), classes=CLASSES))
    (OUT / "w3_paderborn.json").write_text(json.dumps(out, indent=2))
    np.save(OUT / "w3_rows.npy", np.array(rows, dtype=object), allow_pickle=True)
    print("\nwrote", OUT / "w3_paderborn.json")


if __name__ == "__main__":
    main()
