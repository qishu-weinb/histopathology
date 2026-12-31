# Global and Spatial Distillation for Lightweight Breast Histopathology Classification and Few-Shot Adaptation

Official implementation, frozen cross-validation manifests, pixel-deduplication audits, and statistical verification suite for our study on compressing a 1.14B-parameter pathology foundation model ([Midnight-12k](https://huggingface.co/kaiko-ai/midnight), MIT license) into a **2.17M-parameter (8.41 MiB, 524× smaller)** breast histopathology classifier with **zero deployment overhead** and **<2.4 s CPU local few-shot adaptation**.

> A Chinese project overview is archived in [docs/README_zh.md](docs/README_zh.md), and the full chronological experimental ledger is documented in [docs/experiments.md](docs/experiments.md).

---

## Overview

```text
Stage I: Zero-Overhead Offline Pre-Distillation (18,757 fields; zero labels in distillation loss)
  Frozen 1.14B Midnight-12k Teacher (cached global 3,072-d + pre-pooling 12x12x1536 spatial grid)
        │  Synchronized D4 dihedral augmentations + transient MLP / 1x1-conv projectors
        ▼
  Compact 2.17M CNN-ViT Student (SqueezeNetSEMauto + MobileViT-XXS, 3.73 GFLOPs @ 384x384)
        │  Discard teacher and all auxiliary projectors -> native 8.41 MiB FP32 backbone
        ▼
Stage II: Decoupled-Step L2-SP Anchored Fine-Tuning (fixed Epoch 50, zero outer-fold selection)
        │
        ├──► In-domain / Cross-cohort 4-class evaluation (BACH 15-fold grouped CV & BRACS val)
        └──► External deployment (BreakHis): freeze backbone + fit L2 linear head on 8 local patients (32 ROIs) in <2.4 s on a 4-thread CPU
```

### Key Results (Strict Fixed Epoch 50, Zero Outer-Fold Early Stopping)

All primary BACH and BRACS metrics below are evaluated strictly at the pre-specified final epoch (`Epoch 50`) on 5-fold × 3-repeat (15-fold) grouped cross-validation (`221` BACH source clusters: `22` known patients + `199` unlinked singletons), paired with 10,000-resample cluster bootstrap inference.

#### 1. Pure ImageNet-1k 15-Fold Ablation & Zero-BRACS Control (2.17M `Fusion`)

| Method (2.17M Fusion, Pure IN1k) | BACH 3-Rep Macro-F1 | BACH `c2nm` (Malignant Misses) | BRACS Val 15-Ens. F1 | BreakHis Linear Probe (Img / Pat AUC) | BreakHis Few-Shot (8-Pat 32-ROI AUC) |
|---|---:|---:|---:|---:|---:|
| A. No-Distill (Matched FT) | `0.7672 ± 0.0062` | `22.33` | `0.4198` | `0.7626 / 0.8698` | `0.6013` |
| B2. Part-B-Only Joint (**Zero BRACS**) | `0.8519 ± 0.0098` (`+8.47 pp`, *p* = 0.0054) | `5.67` | `0.5575` (`+13.78 pp`, *p* = 0.0040) | `0.9133 / 0.9591` | `0.8664` |
| B. Global-Only Distill | `0.8870 ± 0.0082` | `4.33` | `0.5841` | `0.9118 / 0.9665` | `0.8610` |
| C. Spatial-Only Distill (FitNets) | `0.8878 ± 0.0064` | `7.33` | **`0.6296`** | `0.9251 / 0.9695` | **`0.8911`** |
| **D. Joint Distill + L2-SP (Ours)** | **`0.9078 ± 0.0079`** (`+14.06 pp`, *p* = 0.0002) | **`4.33`** (`-80.6%`) | `0.6260` (`+20.63 pp`, *p* = 0.0002) | **`0.9271 / 0.9754`** | `0.8869` |
| E. Joint Distill, No L2-SP ($\lambda_{\text{sp}}=0$) | `0.9099 ± 0.0128` | `4.67` | `0.6083` | *(same Stage I as D)* | *(same Stage I as D)* |

- **Cross-architecture generality (5/5 ImageNet-1k backbones, 0.95M–27.82M):** Joint distillation significantly improves all 5/5 models (`MobileViT-XXS`, `ShuffleNetV2`, `MobileNetV3-Small`, `Fusion`, `ConvNeXt-Tiny`) on both BACH ($p_{\text{Holm}} \le 0.0114$) and BRACS validation ($p_{\text{Holm}} \le 0.0038$), while transparently documenting unresolved cross-cohort BRACS `1_PB` benign taxonomy shift without target labels.
- **External BreakHis (pixel-deduplicated `7,909 → 7,661` images, `80` independent patient groups):** Unadapted direct transfer of fixed single-domain 2.17M classifiers fails (`0.5603` BRACS-init 15-ens `best.pt`; `0.6235 / 0.5952` BRACS-init Fold-0; `0.5565` IN1k Fold-0). Freezing the distilled backbone and fitting an $\ell_2$ linear head on **8 local patients (32 ROIs)** recovers group-level ROC-AUC to **`0.8789`** (same deployed BRACS-init Fold-0 `best.pt`; full-fold `0.9568`) and **`0.8869–0.9006`** (Stage-I pre-distilled backbones; full-fold `0.9717–0.9754`).
- **Edge CPU efficiency (Intel Core i9-13980HX):** Single-image latency is **`42.88 ms`** forward-only at 24 threads (**21.74×** faster than the 1.14B teacher at `932.13 ms`) and **`73.57–98.95 ms`** end-to-end including real disk image decoding at 4 CPU threads (`763.8 MiB` peak RSS; 32-ROI linear fit in **`2.16 ms`**, total 8-patient adaptation **`< 2.4 s`** without a GPU).

---

## Environment Setup

Tested with Python `3.11+` and PyTorch with CUDA support on a single RTX 4060 Laptop GPU (8 GB VRAM):

```bash
# 1. Install PyTorch (adjust CUDA index URL to match your system, or use CPU wheel)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130

# 2. Install remaining dependencies
pip install -r requirements.txt

# 3. Optional: set Hugging Face cache directory for Midnight-12k teacher download
export HF_HOME="/path/to/hf_cache"
```

---

## Dataset Directory Layout

Download the public datasets from their official portals and place (or symlink) them under the repository root:

```text
histopathology/
├── ICIAR2018_BACH_Challenge/
│   ├── Photos/                          # BACH Part A (400 labeled microscopy images)
│   └── WSI/                             # BACH Part B (30 unlabeled whole-slide images)
├── BRACS_pre2048/                       # Pre-cropped 4-class BRACS ROIs (train 2,257 / val 176 / test 326)
├── Breakhis/                            # External BreakHis dataset (7,909 raw -> 7,661 deduplicated)
└── data_metadata/
    └── bach_microscopy_patients.json    # Official BACH patient mapping for grouped CV
```

All dataset directories, model checkpoints, and large memmap caches are ignored by [.gitignore](.gitignore).

---

## Reproducing Key Experiments

| Stage | Script | Purpose |
|---|---|---|
| 1. Grouped CV & Unlabeled Pool | [cv_grouped_splits.py](cv_grouped_splits.py), [prepare_unlabeled_distill_pool.py](prepare_unlabeled_distill_pool.py) | Build frozen 5×3 patient-grouped BACH CV splits and Stage-I histology field pool |
| 2. Offline Teacher Caching | [extract_spatial_teacher_features.py](extract_spatial_teacher_features.py) | Extract frozen Midnight-12k global (3,072-d) and 12×12 spatial feature memmaps |
| 3. Stage I Pre-Distillation | [train_stage_b_spatial_pretrain.py](train_stage_b_spatial_pretrain.py) | Train zero-overhead global + pre-pooling spatial distillation (`050-U`) |
| 4. Stage II Fine-Tuning & Ablations | [train_cv_anti_forgetting_051.py](train_cv_anti_forgetting_051.py), [eval_051_bracs_val_and_15fold.py](eval_051_bracs_val_and_15fold.py) | L2-SP anchored fine-tuning (`051-A3`), dual-domain reference (`051-B1`), and L2-SP ablations (`054`, `055`) |
| 5. Classical KD, Backbones & Latency | [exp052_backbones_and_distill.py](exp052_backbones_and_distill.py), [benchmark_deployment_efficiency_052.py](benchmark_deployment_efficiency_052.py) | Matched `Logits-KD / RKD / FitNets / Global-Only` benchmarks, 5-architecture generality, and CPU/GPU profiling |
| 6. BreakHis Audit & Few-Shot | [exp053_breakhis_external_and_closing.py](exp053_breakhis_external_and_closing.py), [exp056_breakhis_calib_and_fusion_in1k.py](exp056_breakhis_calib_and_fusion_in1k.py) | Pixel deduplication (`7,909 -> 7,661`), direct transfer, few-shot linear adaptation, and Grad-CAM spatial alignment |
| 7. Fixed-Epoch Audit & CPU E2E | [exp057_review_audit.py](exp057_review_audit.py) | Read-only fixed Epoch-50 audit across all models, exact McNemar/LOCO/Holm tests, and 4-thread CPU E2E latency |
| 8. Pure IN1k Ablation & Zero-BRACS | [exp058_in1k_ablation_and_nobracs.py](exp058_in1k_ablation_and_nobracs.py) | Complete 5-group pure ImageNet-1k 15-fold ablation + Part-B-Only (Zero-BRACS) cross-center control |
| 9. Deployment Export | [export_model.py](export_model.py) | Strip training state and export clean FP32 / safe-FP16 inference weights with preprocessing contract |

---

## Archived Frozen Manifests & Statistical Audit Summaries

To support transparent peer review without bundling multi-gigabyte datasets or checkpoints, the following frozen manifests and read-only audit JSON outputs are included directly in this repository:

- **Frozen 5×3 Grouped BACH CV Manifest:** `.scratch/cv-5x3-20261214/cv_manifest.json`
- **Pure IN1k 5-Group 15-Fold & Zero-BRACS Summary:** `.scratch/exp058-in1k-ablation-and-nobracs-20261228/eval_summary/exp058_combo1_summary.json`
- **Fixed Epoch-50 Audit (BACH + BRACS + 5 Backbones):** `.scratch/exp057-review-audit-20261228/fixed_epoch_audit/fixed_epoch_audit_summary.json`
- **BreakHis Pixel-Deduplication Audit:** `.scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_audit_report.json`
- **BreakHis Same-Weight Few-Shot Summary & 50-Episode Manifests:**
  - `.scratch/exp057-review-audit-20261228/breakhis_alignment/breakhis_alignment_summary.json`
  - `.scratch/exp057-review-audit-20261228/breakhis_alignment/breakhis_fewshot_k4_episode_manifests.json`
- **4-Thread / 24-Thread CPU End-to-End Profiling:** `.scratch/exp057-review-audit-20261228/cpu_e2e_benchmark/cpu_e2e_benchmark_summary.json`
- **Grad-CAM Spatial Alignment & Historical Fixed-Split Audits:**
  - `.scratch/exp053-breakhis-and-closing-20261223/gradcam/gradcam_alignment_summary.json`
  - `.scratch/exp053-breakhis-and-closing-20261223/historical_tests/historical_tests_15fold_summary.json`
  - `.scratch/exp053-breakhis-and-closing-20261223/zeroshot/zeroshot_breakhis_summary.json`

---

## Running Offline Unit Tests

All **332 unit tests** run entirely offline on synthetic data (no real pathology datasets or internet access required) and cover source-cluster leakage guards, spatial feature alignment, L2-SP anchoring, paired cluster bootstrap, BreakHis pixel deduplication, few-shot adaptation, fixed-epoch auditing, and safe FP16 export:

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{zeng2026lightweight,
  title   = {Global and Spatial Distillation for Lightweight Breast Histopathology Classification and Few-Shot Adaptation},
  author  = {Zeng, Yujie and Yu, Chunyu},
  journal = {Manuscript under review},
  year    = {2026},
  url     = {https://github.com/qishu-weinb/histopathology}
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party datasets (BACH, BRACS, BreakHis) and pretrained weights (Midnight-12k, ImageNet-1k) remain subject to their respective licenses.
