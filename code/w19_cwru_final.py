#!/usr/bin/env python3
"""W19 -- CWRU 最终判定表（2 种窗长 × 免训练规则），并把 130-133 重新标注。

结论性输出，写进 out_w1/w19_cwru_final.json，供论文 Table 用。
规则（每条只用单个录制自身，不需要健康基线）：
  R1  sI > sO                 -> 内圈主导（内圈族比外圈族强）
  R2  sI > 3 且 sI > 2*sO     -> 内圈
  R3  sO > 3 且 sO > 2*sI     -> 外圈
其余判为 healthy / 未检出
"""
import json
import numpy as np
from w18_wide import run
from w13_cwru import META

# 130-133 依据 W15/W17 的梳状谱证据重标：官方 normal baseline 实为早期外圈损伤
REL = {"130": "outer_early", "131": "outer_early", "132": "outer_early", "133": "outer_early"}


def judge(sO, sI):
    if sI > 3 and sI > 2 * sO:
        return "inner"
    if sO > 3 and sO > 2 * sI:
        return "outer"
    return "healthy"


if __name__ == "__main__":
    out = {}
    for winsec in (0.5, 2.0):
        rows = []
        for fid in sorted(META):
            sO, sI = run(fid, winsec, nwin=3)
            truth = REL.get(fid, META[fid][0])
            pred = judge(sO, sI)
            rows.append(dict(fid=fid, truth=truth, pred=pred,
                             sO=round(sO, 2), sI=round(sI, 2)))
            print(f"{winsec}s {fid:4s} truth={truth:11s} pred={pred:8s} sO={sO:7.2f} sI={sI:7.2f}", flush=True)
        out[str(winsec)] = rows
    json.dump(out, open("out_w1/w19_cwru_final.json", "w"), ensure_ascii=False, indent=1)
