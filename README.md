# bearing-RON-diagnosis

托辊/滚动轴承故障诊断 —— RON 阶次归一化 + 免选带多频带梳状谱投票 + RLP 负载一致性。

论文稿件：MDPI Machines (MME)，见 `NOTES.md` 里的口径与实验结果。

## 目录

- `code/` —— 全部实验脚本（`pb_load.py` 为数据读取公共模块，`w12_mband.py` 为主方法，`w2x_*` 为评测/汇总）
- `results_20261125/` —— 关键实验 JSON / 日志 / 论文 PDF
- `NOTES.md` —— 实验记录与结论（含负面结果，重要）
- `IDEA_roller_fault.md` —— 方向方案

## 数据（不入仓库，需自行下载）

1. **Paderborn (PU/KAT)** —— https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
   下载后放到 `~/datasets/paderborn/<bearing>/...`，或 `/data/datasets/paderborn`。
2. **CWRU** —— https://engineering.case.edu/bearingdatacenter
   放到 `~/datasets/cwru/*.mat`（SKF 6205，fs=12 kHz）。

脚本按 `Path.home()/"datasets"/...` 和 `/data/datasets/...` 两种路径找数据。

## 环境

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy scipy matplotlib scikit-learn torch
```

## 跑

```bash
cd code
python pb_load.py                           # 自检：能否读到全部录制
PB_DIR=~/datasets/paderborn \
OUT_DIR=~/cache/export_w12_full \
python run_pu_all.py --nproc 32             # 主方法：全量 2560 条多带投票（并行、断点续跑）
python run_pu_all.py --summarize            # 只汇总：每轴承×工况中位 + 判据命中
python w12_mband.py                         # 旧版：只跑 N15 部分轴承
python w23_pu_final.py / w24_judge2.py       # 旧版判据（依赖 /data/cache/export_w7mb 旧缓存）
```

`run_pu_all.py` 是最小可复现入口：只要 numpy/scipy + Paderborn 原始数据，
每文件约 0.2 s（单核），2560 条约 9 分钟单核、2-3 分钟 32 核。
输出 `rows.json`（每录制 sO/sI）、`table.json`（轴承×工况中位）与判据命中率。

超过 10 分钟的计算请用 GPU 机 / 32 核并行，本机 2 核定位于调试。

## 结论摘要（详见 NOTES.md）

- PU 上 5 维梳状谱物理量 + 轻量 CNN 头跨轴承/同轴承/跨工况全部接近抛硬币 —— **不做分类准确率卖点**。
- 主卖点：RON 阶次归一化的物理可解释性 + 免选带多带投票（健康 sO 1.32-1.58，KA04/KA16 2.72-5.12）+ 转频谐波剔除 + RLP 负载一致性。
- 免训练阈值：sO>2 判外圈，sI>1.9 判内圈（报警而非分类）。
