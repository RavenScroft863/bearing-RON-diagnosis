#!/usr/bin/env python3
"""W22 -- 汇总表：CWRU + PU 两个数据集上的全部实测数字，供论文改数用。"""
import json
import numpy as np

out = {}
# CWRU 免训练判别（0.5 s / 2 s 窗）
d = json.load(open("out_w1/w19_cwru_final.json"))
for w, rows in d.items():
    hit = [r["fid"] for r in rows if r["pred"] != "healthy"]
    out[f"cwru_rule_{w}s"] = {
        "detected": hit,
        "n_outer_early": 4, "n_outer_early_hit": sum(1 for r in rows if r["truth"] == "outer_early" and r["pred"] == "outer"),
        "n_outer": 4, "n_outer_hit": sum(1 for r in rows if r["truth"] == "outer" and r["pred"] == "outer"),
        "n_inner": 2, "n_inner_hit": sum(1 for r in rows if r["truth"] == "inner" and r["pred"] == "inner"),
        "n_healthy": 3, "n_healthy_false_alarm": sum(1 for r in rows if r["truth"] == "healthy" and r["pred"] != "healthy"),
    }
# CWRU 学习型头
h = json.load(open("out_w1/w20_cwru_head.json"))
out["cwru_head_A_within"] = h["A_within"]["pooled"]
out["cwru_loro_hold97"] = json.load(open("out_w1/w21_loro.json"))["97"]["acc"]
# PU
out["pu_multiband"] = json.load(open("out_w1/w12_mband.json"))
out["pu_loro_r2_pooled"] = json.load(open("out_w1/eval_cpu_C_r2_s0.json"))["pooled"]
out["pu_loro_r1_pooled"] = json.load(open("out_w1/eval_cpu_C_r1_s0.json"))["pooled"]
json.dump(out, open("out_w1/w22_summary.json", "w"), ensure_ascii=False, indent=1)

print("=== CWRU 免训练规则（阈值 sO>3&sO>2sI 判外圈 / sI>3&sI>2sO 判内圈）")
for k, v in out.items():
    if k.startswith("cwru_rule"):
        print(f"  {k}: 早期外圈 {v['n_outer_early_hit']}/{v['n_outer_early']}  "
              f"外圈 {v['n_outer_hit']}/{v['n_outer']}  内圈 {v['n_inner_hit']}/{v['n_inner']}  "
              f"健康误报 {v['n_healthy_false_alarm']}/{v['n_healthy']}")
print(f"=== CWRU 学习型头 录制内 70/30 pooled = {out['cwru_head_A_within']:.3f}")
print(f"=== CWRU 留录制 hold=97 acc = {out['cwru_loro_hold97']:.3f}")
print(f"=== PU LORO pooled r1={out['pu_loro_r1_pooled']:.3f} r2={out['pu_loro_r2_pooled']:.3f}")
