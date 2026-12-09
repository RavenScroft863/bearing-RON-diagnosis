# 换机器后续跑清单（2026-11-25 15:07，服务器 16:00 到期）

## 已完成，不用重跑
- `w19_cwru_final.json` CWRU 免训练规则表（0.5 s / 2 s 窗）
- `w20_cwru_head.json` CWRU 学习型头：录制内 70/30 = 1.000；留转速 = 0.166（healthy 0/140）
- `w21_loro.json` CWRU 留录制 hold=97 = 0.000
- `w23_pu_final.json` PU 单带（自动选带）全量，结论：外圈无信号、内圈可靠
- PU 抽查（3 轴承 × 3 录制，多带投票）：健康 sO 1.27 / KA04 sO 2.70 / KI01 sI 1.99

## 需要续跑（断点续跑，已实现）
1. `python w6_pb_feats.py cache` — 已落盘 ~150/2557 到 `/data/cache/export_w7mb`，每文件 ~7 s，
   剩余约 4.7 h。跑完执行 `python w24_judge2.py` 得最终判据表。
2. `w20_head.py` 的 B 协议（留录制 LORO，14 折 × 40 epoch，本机约 2.5 h）：
   用 `_proto/w20_head.py` 里 `B_loro` 分支，或照 `w21_loro.py` 改造。
3. XJTU-SY 下载（六镜像都是网盘，本机不可达）：换有 MEGA/Google Drive 访问权的机器，
   或直接在论文里用 CWRU 130-133 当早期故障证据（数据已有）。

## 路径依赖
- 数据：`/data/datasets/{cwru,paderborn}`（软链 `~/datasets` 也指向这里）
- 缓存：`/data/cache/{cwru_w13.npz,export_w6,export_w7mb,F_w5.npy,X_w5.npy,meta_w5.npy}`
- 把整个 `/data/cache` 和 `/data/datasets` 一起迁走最省事。
