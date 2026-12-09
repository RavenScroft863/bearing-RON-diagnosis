#!/usr/bin/env python3
"""W12 -- 多频带梳状谱投票：不依赖"自动选带"，8 个频带全算，取前 3 名的中位数。

理由：w11 发现 w5 自动选带（包络峭度最大）在健康轴承上也会选到 12-16 kHz 共振带，
选错带会把整段分析带偏。多带投票不需要选带环节，也符合现场"不知道共振带在哪"的处境。
"""
import glob, json, os.path as op
import numpy as np
import scipy.signal as sig
import pb_load

FS = 64000.0
Z, d, D = 8, 6.75, 28.5
K = dict(BPFO=Z / 2 * (1 - d / D), BPFI=Z / 2 * (1 + d / D))
BANDS = [(1000, 2500), (2000, 4000), (3000, 5000), (5000, 7000), (7000, 9000),
         (9000, 12000), (12000, 16000), (16000, 24000)]
WIN = int(0.5 * FS)
PPR = 512
NH = 8


def env_order(env, fr):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0, ang[-1], int(max(ang[-1], 2 * np.pi) / (2 * np.pi) * PPR))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    o = np.fft.rfftfreq(len(ea), d=(au[-1] / (2 * np.pi)) / len(ea))
    return o, np.abs(np.fft.rfft(ea)) / len(ea) * 2


def comb(o, a, t0, mult=0.12):
    keep = np.ones(len(o), bool)
    for k in range(1, 13):
        keep &= np.abs(o - k) > mult
    o, a = o[keep], a[keep]
    vals = []
    for k in range(1, NH + 1):
        c = k * t0
        if c >= o[-1] - 0.2:
            break
        m = (o >= 0.55 * t0 * max(k - 1, 1) + 0.05) & (o <= 0.95 * t0 * k)
        if m.sum() < 3:
            continue
        base = float(np.median(a[m]))
        pk = np.abs(o - c) <= 0.035 * t0
        if base <= 0 or pk.sum() == 0:
            continue
        vals.append(float(a[pk].max()) / base)
    return float(np.median(vals)) if vals else 0.0


def one(path, sweeps=3):
    r = pb_load.load(path)
    vib = r["vib"]
    fr = pb_load.rpm(r) / 60
    so, si = [], []
    for s in range(0, min(len(vib) - WIN + 1, sweeps * WIN), WIN):
        x = vib[s:s + WIN]
        vo, vi = [], []
        for band in BANDS:
            sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
            e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))
            o, a = env_order(e, fr)
            vo.append(comb(o, a, K["BPFO"]))
            vi.append(comb(o, a, K["BPFI"]))
        so.append(np.sort(vo)[-3:].mean())
        si.append(np.sort(vi)[-3:].mean())
    return r["brg"], f"{r['speed_code']}_{r['load_code']}_{r['force_code']}", \
        float(np.median(so)), float(np.median(si))


if __name__ == "__main__":
    H = {"K001", "K003", "K004", "K006"}
    O = {"KA04", "KA15", "KA16", "KA22"}
    I = {"KI01", "KI16", "KI18"}
    rows = []
    for b in sorted(H | O | I):
        allf = sorted(glob.glob(f"{pb_load.PB}/{b}/N15_*.mat"))
        tags = sorted({op.basename(f).rsplit("_", 1)[0] for f in allf})
        for tag in tags:
            fs = [f for f in allf if op.basename(f).startswith(tag + "_")][:2]
            res = [one(f) for f in fs]
            sO, sI = np.median([r[2] for r in res]), np.median([r[3] for r in res])
            lab = "healthy" if b in H else ("outer" if b in O else "inner")
            cond = tag.split("_", 1)[1].rsplit("_", 1)[0]
            rows.append(dict(brg=b, label=lab, cond=cond, sO=float(sO), sI=float(sI)))
            print(f"{b:6s} {lab:7s} {cond:9s} sO={sO:6.2f} sI={sI:6.2f}", flush=True)
    json.dump(rows, open("out_w1/w12_mband.json", "w"), ensure_ascii=False, indent=1)
