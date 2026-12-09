#!/usr/bin/env python3
"""W11 -- 调制/倒谱特征：外圈故障特征频率是否在包络谱上被调制出来。

不看绝对信噪比，只看"包络谱里有没有 BPFO 这条线"，用两种稳健指标：
  c1 = 对应阶次附近的谱峰 / 邻域中位数（窄带，±0.15 阶）
  c2 = 倒谱（阶次域）在 1/BPFO 处的峰高比 —— 调制存在时更明显
对每个 (轴承, 工况) 取中位数，按健康/外圈/内圈分组比较。
"""
import glob, json, os
import numpy as np
import os.path as op
import scipy.signal as sig
import pb_load

FS = 64000.0
Z, d, D = 8, 6.75, 28.5
ORD = {"BPFO": Z / 2 * (1 - d / D), "BPFI": Z / 2 * (1 + d / D)}
H = {"K001", "K003", "K004", "K006"}
O = {"KA04", "KA15", "KA16", "KA22"}
I = {"KI01", "KI16", "KI18"}
BANDS = [(1000, 2500), (2000, 4000), (3000, 5000), (5000, 7000),
         (7000, 9000), (9000, 12000), (12000, 16000), (16000, 24000)]
WIN = int(0.5 * FS)
SPEED = "15"   # 只取 1500 rpm 组，剔除 900 rpm（低速分辨率不足）
PPR = 512


def env_order(env, fr):
    ang = 2 * np.pi * fr * np.arange(len(env)) / FS
    au = np.linspace(0, ang[-1], int(max(ang[-1], 2 * np.pi) / (2 * np.pi) * PPR))
    ea = np.interp(au, ang, env)
    ea = ea - ea.mean()
    o = np.fft.rfftfreq(len(ea), d=(au[-1] / (2 * np.pi)) / len(ea))
    a = np.abs(np.fft.rfft(ea)) / len(ea) * 2
    return o, a


def line_ratio(o, a, k):
    """±0.15 阶窗口内的峰 / 两侧 [k+0.4,k+1.2] 与 [k-1.2,k-0.4] 的中位数"""
    m = (o > k - 0.15) & (o < k + 0.15)
    if m.sum() == 0:
        return np.nan
    pk = a[m].max()
    lo = (o > max(k - 1.2, 0.1)) & (o < k - 0.4)
    hi = (o > k + 0.4) & (o < k + 1.2)
    base = np.median(np.r_[a[lo], a[hi]]) + 1e-12
    return float(pk / base)


def run(b, c, rep):
    f = f"/data/datasets/paderborn/{b}/N{c.split('_')[0] if False else ''}"
    pass


def one(path):
    r = pb_load.load(path)
    b, c = r["brg"], f"{r['speed_code']}_{r['load_code']}_{r['force_code']}"
    vib = r["vib"]
    fr = pb_load.rpm(r) / 60
    # 取能量最大的频带（外圈共振带）
    best = None
    for band in BANDS:
        sos = sig.butter(4, list(band), btype="band", fs=FS, output="sos")
        x = sig.sosfiltfilt(sos, vib[: int(2 * FS)])
        e = np.abs(sig.hilbert(x))
        k = float(np.mean(e ** 4) / (np.mean(e ** 2) ** 2 + 1e-30))
        if best is None or k > best[0]:
            best = (k, band, sos)
    k, band, sos = best
    out = {"c1o": [], "c1i": [], "co": [], "ci": []}
    for s in range(0, len(vib) - WIN + 1, WIN):
        e = np.abs(sig.hilbert(sig.sosfiltfilt(sos, vib[s:s + WIN])))
        o, a = env_order(e, fr)
        out["c1o"].append(line_ratio(o, a, ORD["BPFO"]))
        out["c1i"].append(line_ratio(o, a, ORD["BPFI"]))
        # 倒谱：对包络谱做 log 后 IFFT，看 1/BPFO 处的峰
        m = (o > 0.5) & (o < 20)
        lg = np.log(a[m] + 1e-30)
        q = np.abs(np.fft.rfft(lg - lg.mean()))
        qord = np.arange(len(q)) / (o[m].max() - o[m].min())
        def pk(t):
            j = np.argmin(np.abs(qord - t))
            return float(q[max(j - 2, 0):j + 3].max() / (np.median(q) + 1e-12))
        out["co"].append(pk(1 / ORD["BPFO"]))
        out["ci"].append(pk(1 / ORD["BPFI"]))
    return b, c, {kk: float(np.nanmedian(v)) for kk, v in out.items()}, band


if __name__ == "__main__":
    rows = []
    for b in sorted(H | O | I):
        allf = sorted(glob.glob(f"{pb_load.PB}/{b}/N{SPEED}_*.mat"))
        tags = sorted({op.basename(f).rsplit("_", 1)[0] for f in allf})
        for tag in tags:
            fs = sorted(f for f in allf if op.basename(f).startswith(tag + "_"))
            c = tag
            res = []
            for f in fs[:2]:
                print(f"  ... {op.basename(f)}", flush=True)
                _, _, r, band = one(f)
                res.append(r)
            agg = {k: float(np.median([x[k] for x in res])) for k in res[0]}
            lab = "healthy" if b in H else ("outer" if b in O else "inner")
            cc = tag.split("_", 1)[1].rsplit("_", 1)[0]
            rows.append(dict(brg=b, label=lab, cond=cc, **agg))
            print(f"{b:6s} {lab:7s} {cc:9s} c1o={agg['c1o']:5.2f} c1i={agg['c1i']:5.2f} "
                  f"co={agg['co']:5.2f} ci={agg['ci']:5.2f}")
    json.dump(rows, open("out_w1/w11_mod.json", "w"), ensure_ascii=False, indent=1)
