# light_net：面向乳腺组织病理图像的池化前空间预蒸馏与流形锚定轻量化框架

本仓库为乳腺病理四分类（良性 `Benign` / 原位癌 `InSitu` / 浸润癌 `Invasive` / 正常 `Normal`）及跨中心迁移实验代码与完整实验台账库。核心目标是在保持极低推理成本（**`2.17M` 参数、`3.73 GFLOPs` @ `384×384`、推理期零外挂投影头**）与入门级硬件预算（单卡 **RTX 4060 Laptop 8 GB**）的前提下，将 `1.14B` 病理基础模型（`kaiko-ai/midnight`，MIT 许可）的空间病理表征无损压缩至边缘轻量模型，并通过患者/切片级簇统计检验严格评估域内性能与跨中心泛化边界。

完整实验演进、正负结果、审计修正与局限披露以 [docs/experiments.md](docs/experiments.md) 为唯一事实来源。

---

## 1. 核心架构与定型两阶段方法

1. **轻量学生主干（`fusion`，[model.py](model.py)）**：
   - 双分支异构特征提取：`SqueezeNetSEMauto`（局部纹理卷积 + SE 通道加权）与 `MobileViT-XXS`（多尺度全局上下文），经 `1×1 Conv + BN + ReLU` 融合为池化前空间特征图（`384×384` 输入下为 `24×24×512`），再经全局平均池化（GAP）与单层线性头输出 4 类对数几率（总参数量 `2,168,580 ≈ 2.17M`，较 `1.14B` 老师压缩 **`524.1×`**，纯 CPU 单张中位延迟 **`42.88 ms`**，提速 **`21.74×`**）。
   - 框架同时无缝适配标准轻量/紧凑骨干：`MobileViT-XXS (0.95M)`、`ShuffleNetV2-x1.0 (1.26M)`、`MobileNetV3-Small (1.52M)`、`ConvNeXt-Tiny (27.82M)`（见 [exp052_backbones_and_distill.py](exp052_backbones_and_distill.py)）。
2. **阶段 B-1：大规模无标签池化前 `12×12` 空间联合预蒸馏（`050-U`，[train_stage_b_spatial_pretrain.py](train_stage_b_spatial_pretrain.py)）**：
   - 在 `18,757` 张无标签病理视野池（BACH Part B 30 张 WSI 等效视野 `16,500` 张 + `BRACS train` `2,257` 张，零 BACH Photos、零 `BRACS val/test`）上，联合对齐 `Midnight-12k` 老师的 `3072` 维全局向量与池化前 `12×12×1536` 空间特征图（配合图像与老师空间网格同步 $D_4$ 二面体几何增强）。训练期外挂的轻量投影头在预蒸馏结束后全部卸载，导出权重与原生骨架 `strict=True` 100% 同构。
3. **阶段 B-2：流形锚定防遗忘微调（`051-A3` / `051-B1`，[train_cv_anti_forgetting_051.py](train_cv_anti_forgetting_051.py)）**：
   - **单域零外部微调标签方案（`051-A3`）**：主干关闭向零 `weight_decay`，施加与交叉熵量纲匹配的 L2-SP 预蒸馏起点锚定（`lambda_sp=0.2`），同时释放线性分类头步长（`fc_lr=5e-4 -> 5e-5`，主干 `lr=2e-5 -> 2e-6`）；
   - **跨中心双域解耦头方案（`051-B1`）**：当第二中心（`BRACS train`）有训练标签时，共享 `2.17M` 主干并配备双域解耦线性分类头联合微调，推理期仅保留原生单头 `Head_BACH` 即可大幅提升跨中心及未见第三中心泛化；
   - **新医院零 GPU 极少样本快速校准（`056-B`，[exp056_breakhis_calib_and_fusion_in1k.py](exp056_breakhis_calib_and_fusion_in1k.py)）**：主干 100% 冻结，仅用目标新中心 `8` 名患者（每患者 4 张分倍率图，共 `32` 张 ROI）在 CPU 上拟合线性头，患者级 ROC-AUC 即可从单域零样本 `0.5603` 恢复至 **`0.9006 ± 0.0253`**。

---

## 2. 环境配置

建议使用 Python `3.11+` 与支持 CUDA 的 PyTorch 环境（实测环境为 `conda` 环境 `th-gpu`）：

```powershell
# 1. 安装 CUDA 版 PyTorch (以 CUDA 13.0 为例)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130

# 2. 安装其余固定版本依赖
pip install -r requirements.txt

# 3. 建议设置大模型与预训练权重缓存目录（避免占用系统 C 盘）
$env:LIGHT_NET_HF_HOME = "G:/hf_cache"
$env:HF_HOME = "G:/hf_cache"
```

---

## 3. 数据集目录布局与防泄漏红线

在仓库根目录下放置（或软链接）以下数据集目录（均已由 [.gitignore](.gitignore) 忽略）：

```text
light_net/
├── ICIAR2018_BACH_Challenge/
│   ├── Photos/                  # BACH Part A 400 张有标签显微图 (Benign / InSitu / Invasive / Normal)
│   └── WSI/                     # BACH Part B 30 张全切片 (.svs)，仅用于无标签预蒸馏视野采样
├── BRACS_pre2048/               # 预裁剪 BRACS 四类子集 (train 2257 / val 176 / test 326，按 WSI 严格互斥)
├── Breakhis/                    # 外部未见第三中心 BreakHis (原始 7909 张，053-A 像素去重清洗后 80 患者 7661 张)
└── data_metadata/
    └── bach_microscopy_patients.json  # BACH 官方已知患者映射表（防同患者跨折泄漏）
```

**防泄漏硬性规范**：
- BACH `320` 张开发池按已知患者整体不可拆构建冻结 `5×3`（15 折）分组交叉验证清单（[cv_grouped_splits.py](cv_grouped_splits.py)），原 `80` 张 `bach_test_80` 与 `326` 张 `bracs_test_326` 在 `049–052`、`054–056` 算法开发期均由代码硬编码拦截访问，仅在 `053-C2` 按“固定划分历史对照口径”一次性只读出表；
- 第三中心 `BreakHis` 从未进入任何预蒸馏或微调训练池，`053-A` 强制执行 RGB 像素级 SHA256 去重并隔离跨亚型重复病例 `14-13412`；
- 主统计检验统一采用按患者/WSI 来源簇整体有放回重采样的 `10,000` 次配对 **Cluster Bootstrap**（配合精确 McNemar 检验与逐簇剔除敏感性核查）。

---

## 4. 主线实验复现入口速查

| 阶段 | 脚本入口 | 核心功能与对应台账章节 |
|---|---|---|
| 1. 分组 CV 清单与无标签池 | [cv_grouped_splits.py](cv_grouped_splits.py) / [prepare_unlabeled_distill_pool.py](prepare_unlabeled_distill_pool.py) | 构建冻结 `5×3` 患者分组 CV 清单与 `18,757` 无标签病理图池（实验 `043` / `047`） |
| 2. 老师空间特征离线缓存 | [extract_spatial_teacher_features.py](extract_spatial_teacher_features.py) | 提取 `Midnight-12k` 全局特征与 `12×12` 空间 `memmap` 缓存（实验 `049-B`） |
| 3. 阶段 B-1 空间预蒸馏 | [train_stage_b_spatial_pretrain.py](train_stage_b_spatial_pretrain.py) | 训练 `050-U` 池化前 `12×12` 空间+全局联合预蒸馏主干（实验 `050`） |
| 4. 阶段 B-2 流形锚定微调 | [train_cv_anti_forgetting_051.py](train_cv_anti_forgetting_051.py) / [eval_051_bracs_val_and_15fold.py](eval_051_bracs_val_and_15fold.py) | 运行 `051-A3`（单域 L2-SP）、`051-B1`（双域解耦头）、`054` 消融与 `055` 同微调无蒸馏基线（15 折） |
| 5. 经典蒸馏、跨骨干与测速 | [exp052_backbones_and_distill.py](exp052_backbones_and_distill.py) / [benchmark_deployment_efficiency_052.py](benchmark_deployment_efficiency_052.py) | 同池对比 `Logits-KD / RKD / FitNets / GlobalOnly`（15 折）、4 大标准轻量骨干横评与 CPU/GPU 延迟基准（实验 `052`） |
| 6. BreakHis 外测与可解释性 | [exp053_breakhis_external_and_closing.py](exp053_breakhis_external_and_closing.py) | BreakHis 像素去重审计、Zero-Shot 盲测、5 折患者隔离探针、历史保留集出表与 `12×12` Grad-CAM（实验 `053`） |
| 7. 少样本校准与零标签血统闭环 | [exp056_breakhis_calib_and_fusion_in1k.py](exp056_breakhis_calib_and_fusion_in1k.py) | BreakHis `055` 外测补齐、极少样本（Few-Shot）跨中心快速校准曲线与 `ImageNet-1k` 起点 `fusion` 零病理标签对照（实验 `056`） |
| 8. 部署模型导出 | [export_model.py](export_model.py) | 剥离训练断点状态，导出含预处理契约的 `fp32` 与保留整型缓冲区的安全 `fp16` 部署权重 |

---

## 5. 运行自动化单元测试

全仓所有合成单元测试均统一继承标准库 `unittest.TestCase`，无需真实病理数据集、无需联网即可在本地秒级回归验证（覆盖分组防泄漏、配方合同、空间特征对齐、L2-SP/双域头、簇级 Bootstrap、BreakHis 像素去重、少样本校准及安全 `fp16` 导出）：

```powershell
python -m unittest discover -s tests -v
```
