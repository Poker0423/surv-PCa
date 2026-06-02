# SurvPCa: Multi-Modal Survival Analysis for Prostate Cancer BCR Prediction
# SurvPCa：前列腺癌生化复发多模态生存分析

A PyTorch implementation of **ScalableDeepHit** — a Transformer-based multi-modal survival model for predicting **Biochemical Recurrence (BCR)** after radical prostatectomy in prostate cancer (TCGA-PRAD cohort).

基于 PyTorch 的 **ScalableDeepHit** 实现 —— 一个用于预测前列腺癌根治性切除术后**生化复发（BCR）**的 Transformer 多模态生存分析模型（TCGA-PRAD 队列）。

This repository contains the complete experimental code for an undergraduate thesis, covering four progressive study phases: clinical feature baselines, WSI-based pathology, 3D MRI segmentation, and WSI encoder ablation.

本仓库包含本科毕业论文的完整实验代码，涵盖四个递进的研究阶段：临床特征基线、基于 WSI 的病理分析、3D MRI 分割验证，以及 WSI 编码器消融实验。

---

## Table of Contents · 目录

- [Overview · 概述](#overview--概述)
- [Key Results · 主要实验结果](#key-results--主要实验结果)
- [Repository Structure · 仓库结构](#repository-structure--仓库结构)
- [Model Architecture · 模型架构](#model-architecture--模型架构)
- [Dataset · 数据集](#dataset--数据集)
- [Installation · 安装](#installation--安装)
- [Usage · 使用方法](#usage--使用方法)
- [Experiment Phases · 实验阶段](#experiment-phases--实验阶段)
- [Acknowledgements · 致谢](#acknowledgements--致谢)

---

## Overview · 概述

Biochemical recurrence (rising PSA after surgery) is the primary early indicator of prostate cancer relapse, occurring in ~30% of patients within 10 years. This project investigates whether integrating whole-slide histopathology images (WSI) and 3D MRI with clinical data improves BCR-free survival prediction beyond clinical baselines.

生化复发（术后 PSA 升高）是前列腺癌复发的主要早期指标，约 30% 的患者在术后 10 年内发生复发。本项目探究将全切片病理图像（WSI）和 3D MRI 与临床数据融合，能否在临床基线之上进一步提升无 BCR 生存预测性能。

**Modalities · 输入模态：**
- Clinical features — Gleason score, T-stage, surgical margins, age, etc. · 临床特征（Gleason 评分、T 分期、切缘状态、年龄等）
- H&E whole-slide images (WSI) — TCGA-PRAD SVS files · H&E 全切片病理图像（TCGA-PRAD SVS 格式）
- T2-weighted 3D MRI — Prostate158 public dataset · T2 加权 3D MRI（Prostate158 公开数据集）

**Prediction task · 预测任务：** Discrete-time survival prediction of DFS (disease-free survival) within a 60-month follow-up window. · 60 个月随访窗口内的离散时间无病生存预测。

---

## Key Results · 主要实验结果

### Phase 1 — Clinical Feature Baselines · 阶段一：临床特征基线（n = 452，5 折交叉验证）

| Model · 模型 | C-index | ±std | 95% CI |
|---|---:|---:|---|
| Cox PH | 0.7132 | 0.033 | [0.685, 0.742] |
| CAPRA score (proxy) · CAPRA 评分（代理） | 0.7115 | 0.038 | [0.651, 0.763] |
| Random Survival Forest · 随机生存森林 | 0.6882 | 0.060 | [0.638, 0.739] |
| DeepSurv (MLP-Cox) | 0.7039 | 0.019 | [0.687, 0.720] |
| GBM Survival · 梯度提升生存 | 0.6596 | 0.054 | [0.613, 0.704] |
| MLP + DeepHit (ours · 本文) | 0.6445 | 0.070 | [0.572, 0.699] |

> Cox PH and CAPRA set a strong clinical-only ceiling of ~0.71 C-index on this cohort.
>
> Cox PH 与 CAPRA 评分在本队列上确立了约 0.71 的纯临床特征性能上限。

### Phase 2 — WSI + Clinical Fusion · 阶段二：WSI 与临床特征融合（n ≈ 35，5 折交叉验证）

| Model · 模型 | C-index | 3yr AUC · 3 年 AUC |
|---|---:|---:|
| Clinical-only (subset) · 仅临床（子集） | 0.480 | 0.471 |
| WSI-only · 仅 WSI | 0.505 | 0.493 |
| Clinical + WSI fusion · 临床 + WSI 融合 | 0.557 | 0.553 |

> Sample size constraint (n ≈ 35 matched cases) limits statistical power; wide confidence intervals are expected.
>
> 受匹配样本量（n ≈ 35）限制，统计效能较低，置信区间较宽属正常现象。

### Phase 3 — Prostate MRI Segmentation · 阶段三：前列腺 MRI 分割（Prostate158，n = 19 测试样本）

| Region · 解剖区域 | Dice | ±std |
|---|---:|---:|
| Central Gland (CG) · 中央腺体 | 0.877 | 0.025 |
| Peripheral Zone (PZ) · 外周带 | 0.758 | 0.057 |
| **Mean · 均值** | **0.817** | — |

> Validated using the MONAI Prostate MRI Anatomy Bundle (UNet) on the Prostate158 public benchmark.
>
> 使用 MONAI Prostate MRI Anatomy Bundle（UNet）在 Prostate158 公开基准数据集上验证。

### Phase 4 — WSI Encoder Ablation · 阶段四：WSI 编码器消融（10×5 重复交叉验证）

| Encoder · 编码器 | C-index | ±std | 95% CI |
|---|---:|---:|---|
| ResNet50-RandomInit · 随机初始化 | 0.529 | 0.282 | [0.242, 0.733] |
| ResNet50-ImageNet | 0.518 | 0.357 | [0.218, 0.833] |
| MUSK *(⚠ data leakage · 数据泄露)* | 0.519 | 0.317 | [0.247, 0.791] |
| TITAN (CONCH v1.5) | 0.462 | 0.238 | [0.220, 0.616] |

> ⚠ MUSK was pretrained on TCGA datasets including TCGA-PRAD. Results on this cohort may be inflated. Compare against ResNet50-RandomInit (~0.01 difference) to gauge leakage-adjusted gain.
>
> ⚠ MUSK 的预训练数据包含 TCGA-PRAD，在本队列上的表现可能存在数据泄露导致的虚高。与 ResNet50-RandomInit 对比（差值约 0.01）可评估泄露调整后的实际增益。

### Phase 4 — Fusion Mechanism Ablation · 阶段四：融合机制消融（H2）

| Fusion · 融合方式 | C-index | 95% CI |
|---|---:|---|
| Concatenation · 拼接 | 0.565 | [0.482, 0.644] |
| TFN (rank-32) · 张量融合网络 | 0.566 | [0.484, 0.646] |
| **Transformer-CLS (ours · 本文)** | 0.548 | [0.459, 0.634] |
| Simple Attention · 标量注意力 | 0.492 | [0.404, 0.574] |

---

## Repository Structure · 仓库结构

```
surv-pca/
├── deephitmodel/                    # Core model implementations · 核心模型实现
│   ├── multimodel.py                # ScalableDeepHit + ablation variants + Loss
│   ├── train.py                     # Example training script · 训练示例脚本
│   └── utlis/
│       ├── util_data.py             # process_labels() — continuous→discrete time · 时间离散化
│       ├── svs2jpg.py               # SVS whole-slide image → JPG (OpenSlide)
│       ├── segsvs.py                # HSV-based tissue segmentation · HSV 组织分割
│       └── segtrail.py              # Morphological tissue extraction · 形态学组织提取
│
├── experiments/                     # Reproducible experiment scripts · 可复现实验脚本
│   ├── phase1_clinical_baselines.py # Cox / CAPRA / GBM / RSF / DeepSurv / DeepHit
│   ├── phase2_wsi_preprocessing.py  # SVS tiling + ResNet50 feature extraction · WSI 分块+特征提取
│   ├── phase2_sampling.py           # Patient subset selection · 患者子集选取
│   ├── phase2_wsi_experiments.py    # Clinical + WSI fusion evaluation · 融合评估
│   ├── phase3_full_wsi_download.py  # TCGA-PRAD SVS download pipeline · SVS 下载流水线
│   ├── phase3_mri_segmentation.py   # MONAI Prostate158 Dice evaluation · MRI 分割评估
│   ├── phase3_full_wsi_experiment.py
│   ├── phase4_h2_fusion_ablation.py # Fusion mechanism comparison · 融合机制对比
│   ├── phase4_h3_encoder_features.py# Multi-encoder WSI feature extraction · 多编码器特征提取
│   ├── phase4_h3_encoder_ablation.py# Encoder comparison · 编码器对比
│   ├── generate_figures.py          # Publication-ready figures · 论文图表生成
│   ├── run_after_download.sh        # Bash orchestration · 批量执行脚本
│   ├── features/                    # Patient lists (JSON) · 患者列表
│   └── results/                     # Pre-computed experiment outputs (JSON) · 预计算结果
│
├── examples/
│   └── tissue_slices/               # Sample tissue segmentation images · 组织分割示例图
│
├── trail.py                         # Tissue ROI extraction prototype · 组织 ROI 提取原型
├── seg.ipynb                        # MONAI 3D segmentation notebook · 3D 分割探索 notebook
├── requirements.txt
└── .gitignore
```

---

## Model Architecture · 模型架构

### ScalableDeepHit

A Transformer-based multi-modal survival model that accepts any combination of three modalities at inference time.

基于 Transformer 的多模态生存分析模型，推理时支持三种模态的任意组合输入。

```
Text / Clinical  (d=8–768) ──► text_proj ──────┐
                                                ├──► [CLS] + Transformer Encoder (2L)
Pathology WSI    (d=2048)  ──► path_proj ──────┤         ↓
                                                │    [CLS] token
3D MRI           (128³)    ──► MSI3DEncoder ───┘         ↓
  4× Conv3d + BN + ReLU + MaxPool3d              DeepHit Head → PMF(60 bins)
  Global AvgPool → FC(256)
```

**Key design choices · 关键设计：**

- **Discrete-time survival (60 bins) · 离散时间生存预测（60 个月分箱）** — DeepHit NLL loss
- **Missing-modality support · 缺失模态支持** — absent modalities contribute no tokens; model adapts to available inputs · 缺失模态不产生 token，模型自动适配当前输入
- **Modality type embeddings · 模态类型嵌入** — learnable per-modality offset, similar to BERT segment embeddings · 类似 BERT 分段嵌入的可学习模态偏移
- **Event-weighted sampling · 事件加权采样** — 4.5× oversampling of observed events to address ~17% BCR event rate · 4.5 倍过采样缓解约 17% 的事件率不平衡
- **CosineAnnealingLR + early stopping · 余弦退火调度 + 早停**（patience = 20–30 epochs）

**Ablation variants · 消融对比变体**（all in `deephitmodel/multimodel.py`）：

| Class · 类 | Fusion · 融合方式 |
|---|---|
| `ScalableDeepHit` | Transformer-CLS (default · 默认) |
| `ConcatFusionDeepHit` | Early concatenation · 早期拼接 + MLP |
| `SimpleAttentionFusionDeepHit` | Scalar ABMIL-style attention · 标量注意力 |
| `TFNDeepHit` | Tensor Fusion Network (low-rank, rank=32) · 低秩张量融合网络 |

### DeepHitNLLLoss

Standard DeepHit negative log-likelihood over discrete PMF · 离散概率质量函数上的 DeepHit 负对数似然：

- **Observed events · 有事件样本**（`E=1`）: minimize `-log P(T=t)`
- **Censored · 删失样本**（`E=0`）: minimize `-log S(T>t)`, where `S = 1 − CDF`

---

## Dataset · 数据集

### TCGA-PRAD (clinical + WSI · 临床特征 + 全切片图像)

- **Source · 来源：** [The Cancer Genome Atlas — Prostate Adenocarcinoma](https://portal.gdc.cancer.gov/projects/TCGA-PRAD)
- **Access · 访问：** Requires free GDC account; controlled-access data requires dbGaP approval · 需注册 GDC 账号；受控数据需申请 dbGaP 权限
- **Survival endpoint · 生存终点：** Disease-Free Survival (DFS) · 无病生存期，来自 `DFS_MONTHS` / `DFS_STATUS` 列
- **Cohort · 队列：** n = 452 patients with complete clinical data; n ≈ 35–52 with matched SVS downloads · 452 例有完整临床数据，35–52 例有匹配的 SVS 文件
- **Event rate · 事件率：** ~17% BCR within 60 months · 60 个月内约 17% 发生 BCR

**Clinical features used · 使用的临床特征：**

| Feature · 特征 | Column in TSV · TSV 列名 |
|---|---|
| Age at diagnosis · 诊断年龄 | `AGE` |
| Gleason score (total) · Gleason 总分 | `GLEASON_SCORE` |
| Gleason primary pattern · Gleason 主模式 | `GLEASON_PATTERN_PRIMARY` |
| Gleason secondary pattern · Gleason 次模式 | `GLEASON_PATTERN_SECONDARY` |
| Pathological T-stage · 病理 T 分期 | `PATH_T_STAGE` |
| Surgical margin status · 手术切缘状态 | `RESIDUAL_TUMOR` |
| Lymph node count · 淋巴结检查数 | `LYMPH_NODES_EXAMINED_HE_COUNT` |
| Clinical M-stage · 临床 M 分期 | `CLIN_M_STAGE` |

### Prostate158 (MRI segmentation · MRI 分割)

- **Source · 来源：** [Prostate158 Dataset](https://zenodo.org/record/6481141)
- **Task · 任务：** T2w MRI prostate zonal segmentation (Central Gland + Peripheral Zone) · T2 加权 MRI 前列腺区域分割（中央腺体 + 外周带）
- **Test set · 测试集：** 19 cases (Prostate158 official split) · 19 例（官方测试划分）
- **Model · 模型：** MONAI Prostate MRI Anatomy Bundle (pre-trained UNet) · MONAI 预训练 UNet

### Data directory setup · 数据目录结构

```
/path/to/data/
├── TCGA-PRAD/
│   └── clinical/
│       └── clinical_patient.tsv       # Download from GDC Data Portal · 从 GDC 数据门户下载
└── Prostate158/
    └── prostate158_test/
        └── test/
            ├── case_001/
            │   ├── t2.nii.gz
            │   └── t2_anatomy_reader1.nii.gz
            └── ...
```

Update the hardcoded paths at the top of each experiment script (`CLINICAL_TSV`, `DATA_DIR`) to point to your local data directories.

请将每个实验脚本顶部的硬编码路径（`CLINICAL_TSV`、`DATA_DIR`）修改为本地数据目录。

---

## Installation · 安装

### Prerequisites · 前置要求

- Python 3.10+
- CUDA 11.8+ (optional, CPU runs supported · 可选，支持 CPU 运行)
- OpenSlide system library (required for WSI processing · WSI 处理必需):
  ```bash
  # macOS
  brew install openslide
  # Ubuntu
  sudo apt-get install openslide-tools
  ```

### Setup · 环境配置

```bash
git clone https://github.com/<your-username>/surv-pca.git
cd surv-pca

# Create conda environment · 创建 conda 环境（推荐）
conda create -n pca4 python=3.10
conda activate pca4

# Install dependencies · 安装依赖
pip install -r requirements.txt

# Install MUSK vision-language model · 安装 MUSK 视觉语言模型（阶段四编码器消融需要）
pip install -e MUSK/
# or from upstream · 或从上游安装:
# pip install git+https://github.com/mahmoodlab/MUSK.git

# Download MONAI bundle for MRI segmentation · 下载 MRI 分割 MONAI 模型包（阶段三需要）
python -c "import monai; monai.bundle.load('prostate_mri_anatomy', bundle_dir='MONAI/bundles')"
```

---

## Usage · 使用方法

All scripts are run from the repository root with the `pca4` conda environment.

所有脚本均在仓库根目录下使用 `pca4` conda 环境运行。

```bash
conda activate pca4
```

### Reproduce all results · 复现全部实验结果

```bash
# Phase 1: Clinical baselines · 阶段一：临床基线（仅需临床 TSV 文件）
python experiments/phase1_clinical_baselines.py

# Phase 2: WSI feature extraction + fusion · 阶段二：WSI 特征提取 + 融合（需 SVS 文件）
python experiments/phase2_wsi_preprocessing.py
python experiments/phase2_wsi_experiments.py

# Phase 3: MRI segmentation · 阶段三：MRI 分割（需 Prostate158 数据）
python experiments/phase3_mri_segmentation.py

# Phase 4: Encoder ablation · 阶段四：编码器消融（先提取特征，再对比）
python experiments/phase4_h3_encoder_features.py
python experiments/phase4_h3_encoder_ablation.py

# Phase 4: Fusion mechanism ablation · 阶段四：融合机制消融
python experiments/phase4_h2_fusion_ablation.py

# Generate thesis figures from results JSON · 从结果 JSON 生成论文图表
python experiments/generate_figures.py
```

### Output locations · 输出路径

| Script · 脚本 | Output · 输出 |
|---|---|
| `phase1_clinical_baselines.py` | `experiments/results/phase1_clinical_baselines.json` |
| `phase2_wsi_experiments.py` | `experiments/results/phase2_wsi_experiments.json` |
| `phase3_mri_segmentation.py` | `experiments/results/phase3_mri_segmentation.json` |
| `phase4_h2_fusion_ablation.py` | `experiments/results/phase4_h2_fusion_ablation.json` |
| `phase4_h3_encoder_ablation.py` | `experiments/results/phase4_h3_encoder_ablation.json` |
| `generate_figures.py` | `thesis/figures/fig_*.pdf` |

Pre-computed results JSON files are included in `experiments/results/` — you can inspect findings without re-running experiments.

`experiments/results/` 中已包含预计算结果 JSON 文件，无需重新运行即可查阅实验数据。

---

## Experiment Phases · 实验阶段

### Phase 1 — Clinical Feature Baselines · 阶段一：临床特征基线

Evaluates six survival models on clinical features alone using 5-fold stratified cross-validation, establishing the performance ceiling that multimodal models must exceed.

仅使用临床特征对六种生存分析模型进行 5 折分层交叉验证，确立多模态模型需超越的性能基准。

**Models · 模型：** Cox PH · CAPRA score · GBM Survival · Random Survival Forest · DeepSurv · MLP + DeepHit

**Metrics · 评估指标：** Harrell C-index（+95% Bootstrap CI，n=2000）· 时间依赖 AUC（1/3/5 年）· 综合 Brier 评分（IBS）

### Phase 2 — WSI Pathology Integration · 阶段二：WSI 病理图像融合

Tiles H&E SVS slides at 20× magnification (256×256 px), filters by tissue coverage (≥50%), extracts ResNet50-ImageNet features per tile, mean-pools to a 2048-dim slide vector, then reduces to 128 dims via PCA before fusion.

以 20× 放大倍率对 H&E SVS 切片进行 256×256 像素分块，按组织覆盖率（≥50%）过滤，提取 ResNet50-ImageNet 特征后均值池化为 2048 维切片向量，PCA 降维至 128 维后融合。

**Pipeline · 处理流程：** `SVS → Otsu 组织掩膜 → 分块 → ResNet50 → 均值池化 → PCA(128) → ScalableDeepHit`

### Phase 3 — 3D MRI Prostate Segmentation · 阶段三：3D MRI 前列腺分割

Validates the MONAI Prostate MRI Anatomy Bundle on the Prostate158 public test set (n=19), reporting Dice coefficients for Central Gland (CG) and Peripheral Zone (PZ).

在 Prostate158 公开测试集（n=19）上验证 MONAI Prostate MRI Anatomy Bundle，报告中央腺体（CG）和外周带（PZ）的 Dice 系数。

### Phase 4 — Ablation Studies · 阶段四：消融实验

**H2 (Fusion mechanisms · 融合机制):** Compares Transformer-CLS vs. concatenation vs. scalar attention (ABMIL) vs. Tensor Fusion Network (TFN, rank=32).

**H2（融合机制）：** 对比 Transformer-CLS、拼接融合、标量注意力（ABMIL 风格）和张量融合网络（TFN，秩=32）。

**H3 (WSI encoders · WSI 编码器):** Compares downstream BCR prediction across four encoders — ResNet50-ImageNet · ResNet50-RandomInit · MUSK (vision-language, Nature 2025) · TITAN (CONCH v1.5, Nature Medicine 2025).

**H3（WSI 编码器）：** 对比四种编码器的下游 BCR 预测性能：ResNet50-ImageNet · ResNet50-RandomInit · MUSK（视觉语言模型，Nature 2025）· TITAN（CONCH v1.5，Nature Medicine 2025）。

---

## WSI Preprocessing Utilities · WSI 预处理工具

`deephitmodel/utlis/segsvs.py` — **HSV-based tissue segmentation · HSV 组织分割**：

```python
from deephitmodel.utlis.segsvs import extract_connected_tissue_slices
slices = extract_connected_tissue_slices("slide.svs", min_area=5000)
```

`deephitmodel/utlis/svs2jpg.py` — **SVS → JPG conversion · SVS 转 JPG**（OpenSlide）：

```python
from deephitmodel.utlis.svs2jpg import svs_to_jpg
svs_to_jpg("slide.svs", "output.jpg", target_size=(2048, 2048))
```

---

## Acknowledgements · 致谢

- [MUSK](https://github.com/mahmoodlab/MUSK) — Multi-Scale Knowledge distillation for pathology vision-language model (Nature 2025, Mahmood Lab / Harvard) · 多尺度病理视觉语言模型
- [TITAN](https://github.com/mahmoodlab/TITAN) — Pathology slide foundation model (Nature Medicine 2025, Mahmood Lab) · 病理切片基础模型
- [MONAI](https://github.com/Project-MONAI/MONAI) — Medical Open Network for AI, PyTorch ecosystem · 医学影像 AI 开源框架
- [scikit-survival](https://scikit-survival.readthedocs.io/) — Survival analysis in Python · Python 生存分析库
- [Prostate158](https://zenodo.org/record/6481141) — Public prostate MRI segmentation benchmark · 前列腺 MRI 分割公开基准数据集
- TCGA-PRAD cohort via the GDC Data Portal · TCGA-PRAD 队列数据来自 GDC 数据门户

---

## License · 许可证

Code in this repository is released under the MIT License. Third-party components (MUSK, MONAI, TITAN) retain their respective licenses. TCGA-PRAD clinical and genomic data are subject to the TCGA Data Use Agreement.

本仓库代码以 MIT 协议发布。第三方组件（MUSK、MONAI、TITAN）保留各自的许可证。TCGA-PRAD 临床及基因组数据受 TCGA 数据使用协议约束。
