#!/usr/bin/env python3
"""W13 -- 把 PU 上验证过的"多频带投票 + 转频谐波剔除"搬到 CWRU，四条协议一次跑完。

协议
  A  免训练阈值判别（sO>2 判外圈、sI>1.9 判内圈，阈值照抄 PU 上定下的值）
  B  留一录制 LORO（train 除该录制外全部，1D-ResNet + 物理量）
  C  留一转速（130/131/132/133/97 五个不同转速健康 + 各故障录制）
  D  同一录制内 70/30 切分（可判别性上界）

数据：/data/datasets/cwru/*.mat（13 个录制，SKF 6205，FS=12 kHz）
输出：out_w1/w13_cwru.json
"""
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as sig

DATA = Path.home() / "datasets" / "cwru"
OUT = Path(__file__).resolve().parent / "out_w1"
OUT.mkdir(exist_ok=True)

FS = 12000.0
Z, d, D = 9, 7.94, 39.04
K = dict(BPFO=Z / 2 * (1 - d / D), BPFI=Z / 2 * (1 + d / D),
         BSF=D / (2 * d) * (1 - (d / D) ** 2), FTF=0.5 * (1 - d / D))
WIN = int(0.5 * FS)
PPR = 512
OMAX = 20.0
NBIN = 480
NH = 8
BANDS = [(500, 1000), (1000, 1800), (1500, 2500), (2000, 3000),
         (2500, 3500), (3000, 4000), (3500, 4500), (4500, 5500)]

META = {
    "97":  ("healthy", 1796), "130": ("healthy", 1796), "131": ("healthy", 1773),
    "132": ("healthy", 1750), "133": ("healthy", 1725), "100": ("healthy", 1725),
    "107": ("healthy", 1796),
    "118": ("outer", 1796), "185": ("outer", 1796), "222": ("outer", 1796),
    "135": ("outer", 1796),
    "105": ("inner", 1797), "169": ("inner", 1796),
    "209": ("ball", 1797),
}
CLS = {"healthy": 0, "outer": 1, "inner": 2, "ball": 3}


def load(fid):
    m = sio.loadmat(DATA / f"{fid}.mat")
    k = [x for x in m if x.endswith("DE_time")][0]
    return m[k].ravel().astype(float)


def env_order(env, fr):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0, ang[-1], int(max(ang[-1], 2 * np.pi) / (2 * np.pi) * PPR))
    ea = np.interp(au, ang, env)
    ea -= ea.mean()
    o = np.fft.rfftfreq(len(ea), d=(au[-1] / (2 * np.pi)) / len(ea))
    return o, np.abs(np.fft.rfft(ea)) / len(ea) * 2


def drop_shaft(o, a, mult=0.12):
    keep = np.ones(len(o), bool)
    for k in range(1, 13):
        keep &= np.abs(o - k) > mult
    return o[keep], a[keep]


def comb(o, a, t0):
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


def rebin(o, a):
    g = np.linspace(0, OMAX, NBIN + 1)
    idx = np.clip(np.digitize(o, g) - 1, 0, NBIN - 1)
    v = np.zeros(NBIN)
    np.maximum.at(v, idx, a)
    return v


def features(fid):
    """返回 (n_win, 2, NBIN) 阶次图、(n_win, 7) 物理量，每个窗都做多带投票。"""
    lab, rpm = META[fid]
    x = load(fid)
    fr = rpm / 60.0
    ims, phys = [], []
    for s in range(0, len(x) - WIN + 1, WIN):
        seg = x[s:s + WIN]
        vo, vi = [], []
        best_lv = None
        for band in BANDS:
            sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
            e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, seg)))
            o, a = env_order(e, fr)
            o2, a2 = drop_shaft(o, a)
            vo.append(comb(o2, a2, K["BPFO"]))
            vi.append(comb(o2, a2, K["BPFI"]))
            if band == BANDS[2]:     # 2-3 kHz 作为图通道的固定带（CWRU 已知共振带）
                best_lv = rebin(o, a)
        sO = float(np.sort(vo)[-3:].mean())
        sI = float(np.sort(vi)[-3:].mean())
        lv = np.log(best_lv + 1e-9)
        lv = (lv - lv.mean()) / (lv.std() + 1e-9)
        pad = np.pad(best_lv, 10, mode="edge")
        med = np.array([np.median(pad[i:i + 21]) for i in range(NBIN)]) + 1e-12
        rn = best_lv / med
        rn = (rn - rn.mean()) / (rn.std() + 1e-9)
        ims.append(np.stack([lv, rn]).astype(np.float32))
        # c1 版本（w11 的窄带谱线比）也一起存，方便对照
        phys.append([np.log((sI + 1e-9) / (sO + 1e-9)), np.log(max(sO, sI) + 1e-9),
                     np.log(np.std(seg) + 1e-30), np.log(sO + 1e-9), np.log(sI + 1e-9),
                     sO, sI])
    return np.stack(ims), np.array(phys, np.float32), lab


def build_cache():
    X, F, y, rec = [], [], [], []
    for fid in sorted(META):
        im, ph, lab = features(fid)
        X.append(im); F.append(ph)
        y += [CLS[lab]] * len(im)
        rec += [fid] * len(im)
        print(f"  {fid} {lab:8s} {len(im):4d} windows  "
              f"sO_med={np.median(ph[:, 5]):5.2f} sI_med={np.median(ph[:, 6]):5.2f}", flush=True)
    X = np.concatenate(X); F = np.concatenate(F)
    y = np.array(y, dtype=np.int64); rec = np.array(rec)
    np.savez_compressed("/data/cache/cwru_w13.npz", X=X, F=F, y=y, rec=rec)
    return X, F, y, rec


if __name__ == "__main__":
    import sys
    if "--cache" in sys.argv:
        build_cache()
