# Unsupervised Multivariate Time-Series Anomaly Prediction Using Cross-Domain Multi-View Evidence

## CMAP

This repository contains the implementation of **CMAP** for unsupervised multivariate time-series anomaly prediction.

Zhengyu Li · Yan Qiao · Jingwei Zhang · Meng Li  
Hefei University of Technology

[Overview](#overview-of-cmap) · [Train and Inference](#train-and-inference) · [Experiments](#experiments) · [Acknowledgement](#acknowledgement)

## Summary

CMAP combines three complementary evidence views: forecast-behavior discrepancy, task-specific representation density, and frozen foundation-model representation density. Calibrated scores are combined through drift-aware, domain-level fusion to assess future anomaly risk.

Given a history window ending at time `t`, the task is to predict whether an anomaly occurs in the next four timestamps. The released setting uses a look-back window of **32**, prediction horizon **4**, three random seeds, and **no point adjustment**.

## Overview of CMAP

![CMAP framework](assets/framework.png)

*Manuscript framework, reproduced unchanged. Its local score, global representation and fusion formula differ from the released implementation; the code-specific definitions below apply to this repository.*

| Evidence view | Released implementation |
| :--- | :--- |
| Local | Forecast discrepancy + 0.3 × time-frequency representation discrepancy |
| Global | Density scoring of the task-specific time representation |
| External | Density scoring of frozen Chronos-T5-small representations |

The local representation discrepancy is `1 - cosine_similarity(time_repr, freq_repr)`. Reference-score calibration and KS distribution-shift estimation precede margin-only, domain-level fusion. Weights use reference and unlabeled target score distributions: this is a **transductive setting**, not a strictly online deployment claim. See [implementation and evaluation details](docs/evaluation.md).

## Train and Inference

### 1. Environment

Install a suitable PyTorch build for your platform, then install the dependencies:

```bash
python -m venv .venv
# Activate the virtual environment before continuing.
python -m pip install -r requirements.txt
python -B scripts/check_release.py
python -B scripts/smoke_test.py
```

`requirements-lock.txt` records the archived environment. Local smoke tests passed, but a clean-environment end-to-end reproduction has not been completed.

### 2. Data preparation

Obtain the datasets under their original access terms and follow the [dataset directory specification](docs/datasets_archived.md). Dataset files belong under `utils/datasets/{train,test,test_label}/{DATASET}/` at the repository root.

Raw datasets, trained checkpoints and per-point score caches are **not distributed**. Generate checkpoints and caches locally. Chronos weights are obtained separately under upstream terms.

### 3. Training

Run from the repository root. The following launchers train the configured datasets and seeds; these are full training jobs, not quick tests.

**Linux / Bash**

```bash
bash scripts/run_train.sh
```

**Windows / PowerShell**

```powershell
powershell -File scripts/run_train.ps1
```

### 4. Scoring and fusion

```bash
# Inspect checkpoint rescoring options.
python -m cmap.scoring.rescore_backbone --help

# Example: extract frozen-model scores for GECCO.
python -m cmap.scoring.tsfm_extract GECCO

# Run only after producing all required source-domain and target caches.
python -m cmap.fusion.run_shift_router_ablation --jobs 1 --methods relative_joint_margin
```

The fusion stage needs all required source-domain caches, not just GECCO. See the [reproduction guide](docs/reproduction.md) for prerequisites and the [directory guide](docs/directory_layout.md) for module entry points.

## Experiments

### 1. Quantitative results

Archived anomaly-prediction F1 (%), from the ordinary-Mahalanobis `relative_joint_margin` rows in the [result table](reference_results/shift_router_ablation_results.csv):

| SWaT | SMD | GECCO | PSM | SWAN | MSL | SMAP | Macro |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 76.74 | 44.07 | 42.00 | 51.10 | 72.67 | 31.84 | 25.22 | **49.09** |

These are archived results, not a new reproduction. F1 uses test-best selection among **39 candidate thresholds**: a candidate-oracle benchmark, not a label-free deployed threshold. See the [evaluation protocol](docs/evaluation.md).

### 2. Visualizations of Anomaly Prediction

<p align="center">
  <img src="assets/case_study.png" alt="Four-segment anomaly prediction case study" width="850">
</p>

*Author-supplied visualization, reproduced unchanged. Dataset/channel identification and displayed score/threshold scaling have not been independently verified for this release. This is not a raw-score export or evidence of a shared native threshold between methods.*

### 3. Archived ablation outputs

The [reference_results](reference_results/) directory contains aggregate ablation results and fusion-weight tables, not model checkpoints or per-point score caches. These files are historical outputs; complete reproduction remains to be validated.

## Repository Structure

```text
CMAP/
├── cmap/                 # Model, data, scoring, fusion and utilities
├── scripts/              # Training launchers and software checks
├── docs/                 # Reproduction and evaluation protocol
├── assets/               # Framework and case-study figures
├── reference_results/    # Aggregate archived outputs
├── licenses/             # Third-party license texts
├── requirements.txt
├── requirements-lock.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

## Acknowledgement

Parts of the backbone and utilities are adapted from [IGCL](https://github.com/zhkai/IGCL), with permission from Kai Zhao. We acknowledge the following work:

Kai Zhao, Zhihao Zhuang, Chenjuan Guo, Hao Miao, Christian S. Jensen, Yunyao Cheng, and Bin Yang. **Unsupervised Time Series Anomaly Prediction with Importance-based Generative Contrastive Learning.** KDD 2025. [Paper](https://doi.org/10.1145/3711896.3737174).

We also acknowledge [Graph WaveNet](https://github.com/nnzhan/Graph-WaveNet) and [RobustAutoencoder](https://github.com/zc8340311/RobustAutoencoder). Attribution and retained notices are provided in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The code is released under the [MIT License](LICENSE), with third-party notices retained separately. Dataset and pretrained-model terms remain separate from the project license.

## Citation

The project title and author order are listed above. Public paper URL and formal citation metadata will be added once confirmed. No conference acceptance is claimed.
