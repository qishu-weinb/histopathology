# 实验台帐

> 本文件是项目实验的**唯一事实来源**。每次训练前先登记一行，训练结束后回填
> hold-out 指标与结论。不要只靠日志文件名推断某次训练——历史上日志命名有过串号
> （`train_bach_cv.log` 曾混入两轮训练）。

## 如何登记一次实验

1. 训练前：填 ID / 日期 / 目的 / 数据 / 输入尺寸 / recipe / checkpoint 目录 / 日志文件。
2. 训练后：回填 hold-out（或验证集）指标与结论。
3. 若结论推翻了某个假设（例如"128 够用"），在"结论/备注"里明确写出来，不要只在聊天里说。

## 实验记录

| ID | 日期 | 目的 | 输入尺寸 | 数据 | checkpoint | 日志 | hold-out acc / AUC / F1 | 结论 / 备注 |
|----|------|------|----------|------|-----------|------|--------------------------|-------------|
| 001 | 10-16 | 二分类（旧 dataset_split，按 patch 随机划分） | 128 | 二分类 patch，0/1 类约 8:3 不平衡 | checkpoints_legacy_leak | train_legacy_leak.log | val acc≈0.92 / auc≈0.97（虚高） | **有数据泄漏**（同来源 patch 跨 train/val），指标不可信，已废弃 |
| 002 | 10-17 | BACH 四分类 5 折 CV（切片级） | 224 | BACH（train 74706 / val 18684，4 类均衡） | checkpoints_bach_cv | train_bach_cv.log | **0.7645 / 0.9369 / 0.7648** | 产出 ensemble_bach_calibrated.pt（15:25 由 evaluate_ensemble.py 评估） |
| 003 | 10-17 | BACH 四分类 5 折 CV，验证 128 是否够用、能否提速 | 128 | 同上 | checkpoints_bach_cv_128 | train_bach_cv_128.log | **0.7375 / 0.9271 / 0.7378** | 产出 ensemble_bach_128.pt。比 224 掉 2.6 acc / 0.009 AUC |

## 待补 / 已知未知

- 002、003 的实际 epochs 为 10（日志显示 ep 9/10），并非默认 30；完整 recipe
  （EMA/mixup/warmup 等）未逐一核实，因为旧版 `train_cv.py` 的训练循环是精简版。
- `train_bach_cv.log` 混入两轮训练（224 轮 00:15–14:08 与 128 轮 16:52–18:47），
  因此上表 002/003 的"日志"列不唯一，应以 checkpoint 时间戳为准。
- 224 轮在 `train_bach_cv.log` 里缺 fold-4 的"最优"行，但 checkpoint 齐全
  （fold0–4 均于 10-17 14:25 前生成）。

## 结论

- **224 > 128**：同一 hold-out 上差 2.6 个准确率点、0.009 AUC。128 可作**快速迭代
  实验**用，但正式/部署应回 224——"128 影响不大"只在愿意接受 2.6 点损失时成立。
