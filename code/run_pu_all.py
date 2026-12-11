#!/usr/bin/env python3
"""run_pu_all.py -- Paderborn 全量多带投票（可并行、断点续跑、最后汇总判据）

用途：把 w12_mband 的单文件打分 `one()` 跑到全部 2560 个录制（含 900 rpm / 各载荷），
落盘到 CACHE 目录（每文件一个 npz），然后读回来按轴承×工况取中位、出判据表。

用法（多核并行，n 建议 = 核数）：
    python run_pu_all.py --nproc 32
    python run_pu_all.py --summarize        # 只汇总，不重算
断点续跑：已存在的 npz 自动跳过，中断后重跑同一命令即可。

数据路径：环境变量 PB_DIR（默认 ~/datasets/paderborn），见 pb_load.PB。
缓存路径：环境变量 OUT_DIR（默认 ~/cache/export_w12_full）。
"""
import argparse
import glob
import json
import os
import os.path as op
import sys
import time

import numpy as np

import pb_load
import w12_mband as W12

OUT = os.environ.get("OUT_DIR", op.join(op.expanduser("~"), "cache", "export_w12_full"))

H = {"K001", "K003", "K004", "K006"}
O = {"KA04", "KA15", "KA16", "KA22"}
I = {"KI01", "KI16", "KI18"}


def lab(b):
    return "healthy" if b in H else "outer" if b in O else "inner" if b in I else "ball"


def outpath(f):
    # 用 轴承/工况/号码 做扁平文件名，避免重名
    base = op.basename(f).rsplit(".", 1)[0]           # N15_M07_F10_KA04_3
    parts = base.split("_")
    brg, rep = parts[3], parts[4]
    cond = "_".join(parts[:3])
    return op.join(OUT, f"{brg}__{cond}__{rep}.npz")


def one_file(f):
    dst = outpath(f)
    if op.exists(dst):
        return ("skip", dst)
    try:
        r = W12.one(f)                # (o?, sO, sI, ...) 见 w12_mband.one
    except Exception as e:            # 单文件失败不拖垮整体
        return ("fail", f"{dst} :: {type(e).__name__}: {e}")
    code = op.basename(f).rsplit(".", 1)[0]
    p = code.split("_")
    info = dict(code=code, brg=p[3], cond="_".join(p[:3]), rep=int(p[4]), path=f)
    np.savez_compressed(dst, info=np.array(info, dtype=object),
                        scores=np.asarray(r[2:], dtype=float))
    return ("ok", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    if not a.summarize:
        fs = sorted(glob.glob(op.join(pb_load.PB, "*", "*.mat")))
        if a.limit:
            fs = fs[: a.limit]
        todo = [f for f in fs if not op.exists(outpath(f))]
        print(f"total={len(fs)} todo={len(todo)} out={OUT} nproc={a.nproc}", flush=True)
        t0 = time.time()
        done = 0
        if a.nproc <= 1:
            it = map(one_file, todo)
        else:
            from multiprocessing import Pool
            pool = Pool(a.nproc)
            it = pool.imap_unordered(one_file, todo, chunksize=1)
        for st, msg in it:
            done += 1
            if st != "ok":
                print(f"[{st}] {msg}", flush=True)
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / done * (len(todo) - done) / 60
                print(f"  {done}/{len(todo)}  {el/60:.1f} min  eta {eta:.1f} min", flush=True)
        if a.nproc > 1:
            pool.close()
            pool.join()

    summarize()


def summarize():
    rows = []
    for f in sorted(glob.glob(op.join(OUT, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        i = z["info"].item()
        s = z["scores"]
        s = np.ravel(s)
        # 落盘的是 one() 去掉 (brg, cond) 之后的 [sO, sI]
        sO, sI = float(s[0]), float(s[1])
        rows.append(dict(brg=i["brg"], cond=i["cond"], rep=i["rep"], sO=sO, sI=sI))
    if not rows:
        print("no cached results"); return
    json.dump(rows, open(op.join(OUT, "rows.json"), "w"), ensure_ascii=False, indent=1)

    agg = {}
    for r in rows:
        agg.setdefault((r["brg"], r["cond"]), []).append(r)
    tab = {f"{b}|{c}": dict(sO=float(np.median([x["sO"] for x in v])),
                            sI=float(np.median([x["sI"] for x in v])),
                            n=len(v))
           for (b, c), v in agg.items()}
    json.dump(tab, open(op.join(OUT, "table.json"), "w"), ensure_ascii=False, indent=1)

    print(f"\n=== files={len(rows)} bearings={len({r['brg'] for r in rows})}")
    conds = sorted({c for _, c in agg})
    print("conds:", conds)
    for b in sorted({r["brg"] for r in rows}):
        vs = [tab[f"{b}|{c}"] for c in conds if f"{b}|{c}" in tab]
        if not vs:
            continue
        sO = float(np.median([x["sO"] for x in vs]))
        sI = float(np.median([x["sI"] for x in vs]))
        print(f"{b:6s} {lab(b):8s} sO={sO:5.2f} sI={sI:5.2f}  (n_cond={len(vs)})")

    print("\n=== 判据：内圈 sI>1.9 且 sI>=sO；否则外圈 max(sO,sI)>2.0")
    hit = {}
    for k, t in tab.items():
        b, c = k.split("|")
        L = lab(b)
        if t["sI"] > 1.9 and t["sI"] >= t["sO"]:
            pred = "inner"
        elif max(t["sO"], t["sI"]) > 2.0:
            pred = "outer"
        else:
            pred = "healthy"
        h = hit.setdefault(L, [0, 0])
        h[1] += 1
        h[0] += int(pred == L)
    for L, (a1, n) in sorted(hit.items()):
        print(f"{L:8s} {a1}/{n} = {a1/max(n,1):.2f}")


if __name__ == "__main__":
    sys.exit(main())
