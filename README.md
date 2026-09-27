<div align="center">

# CMAP

### Unsupervised Multivariate Time-Series Anomaly Prediction Using Cross-Domain Multi-View Evidence

Zhengyu Li · Yan Qiao · Jingwei Zhang · Meng Li  
Hefei University of Technology

**Anticipating future anomalies through complementary normality evidence.**

[Method](#method-at-a-glance) · [Results](#archived-results) · [Reproduction](docs/reproduction.md) · [Protocol](docs/evaluation.md)

</div>

> **Research code release.** Source files and archived results are provided. Local smoke tests passed; a clean-environment end-to-end reproduction has not yet been completed. No conference acceptance is claimed. Trained checkpoints and per-point score caches are not distributed.

## Predicting anomalies, not detecting the present

Given a multivariate history window ending at time `t`, CMAP scores whether an anomaly will occur in the next four timestamps:

`history: x[t-31 : t]` → `future target: any anomaly in x[t+1 : t+4]`.

The paper setting uses **h = 32**, **f = 4**, three seeds, and **no point adjustment**.

## Method at a glance

![CMAP manuscript framework](assets/framework.png)

*Author-supplied manuscript framework, reproduced unchanged. The local score, global representation and fusion formula shown in this figure differ from the released implementation; the implementation details below describe the code.*

| Evidence | Information source | Implementation terminology |
| :--- | :--- | :--- |
| Local | Forecast discrepancy + 0.3 × time-frequency representation discrepancy | BASE |
| Global | Task-specific representation density | DEN |
| External | Frozen Chronos-T5-small representation density | TSFM |

The released implementation retains the author-confirmed local score: forecast discrepancy plus `0.3 * (1 - cosine_similarity(time_repr, freq_repr))`. No algorithm code was changed to match a simplified manuscript formula.

Reference-score calibration is followed by KS distribution-shift estimation and margin-only, domain-level fusion. Fusion weights are computed from reference and unlabeled target score distributions; they are not per-timestamp adaptive weights. The use of a full target distribution is a transductive evaluation setting, not a strictly online deployment claim. The supplied PDF's fusion formula and global representation description still require reconciliation with the implementation; see [evaluation details](docs/evaluation.md).


## Archived results

These are rounded values from the ordinary-Mahalanobis `relative_joint_margin` rows in [the archived results](reference_results/shift_router_ablation_results.csv), not a new reproduction.

| SWaT | SMD | GECCO | PSM | SWAN | MSL | SMAP | Macro |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 76.74 | 44.07 | 42.00 | 51.10 | 72.67 | 31.84 | 25.22 | **49.09** |

**Evaluation qualification:** F1 (%) uses the test-best selection among 39 candidate thresholds. This is a candidate-oracle benchmark, **not** a label-free deployed threshold. Weight fitting and threshold selection have different label-access assumptions; see [evaluation details](docs/evaluation.md).

## Getting started

### Qualitative case study

<p align="center">
  <img src="assets/case_study.png" alt="Author-supplied four-segment anomaly prediction case study" width="850">
</p>

*Author-supplied four-segment visualization, reproduced unchanged. Dataset/channel identification and the displayed score/threshold scaling have not been independently verified for this release; this image is not a raw-score export or evidence of a shared native threshold between methods.*

### Installation

Install an appropriate PyTorch build for your platform, then install the remaining dependencies:

```bash
python -m venv .venv
# Activate the environment using your platform's standard command.
python -m pip install -r requirements.txt
python scripts/check_release.py
```

`requirements-lock.txt` records the archived environment; it is not a claim of cross-platform compatibility. The check above performs static/package checks only. Raw data, model checkpoints, and score caches are not distributed in this candidate.

For stage-specific commands and external inputs, see [reproduction](docs/reproduction.md). Do not treat successful static checks as successful training or numerical reproduction.

## Repository map

See [directory layout and migration](docs/directory_layout.md) for the new module commands and local regression checks. Run commands from the repository root.

| Component | Files |
| :--- | :--- |
| Task backbone | `cmap/models/main.py`, `cmap/config.py` |
| Data and paper recipe | `cmap/data/data_provider.py`, `cmap/paper_config.py` |
| External evidence | `cmap/scoring/tsfm_features.py`, `cmap/scoring/tsfm_extract.py` |
| Task score extraction | `cmap/scoring/rescore_backbone.py` |
| Drift-aware fusion | `cmap/fusion/complementarity_router/`, `cmap/fusion/run_shift_router_ablation.py` |
| Threshold evaluation | `cmap/scoring/threshold_selectors.py`, `cmap/fusion/tsfm_fusion_sweep.py` |
| Archived measurements | `reference_results/` |

## Licensing and attribution

CMAP is released under the [MIT License](LICENSE), with third-party notices retained separately. Parts of the backbone and utilities are adapted from [IGCL](https://github.com/zhkai/IGCL), with permission from Kai Zhao. We acknowledge IGCL and its [KDD 2025 paper](https://doi.org/10.1145/3711896.3737174), as well as Graph WaveNet and RobustAutoencoder. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and licenses. Dataset and pretrained-weight terms are separate from the code license.

## Citation

Title and author order follow the author-supplied PDF. Public paper URL and citation metadata remain pending confirmation. No fabricated DOI, venue status, or placeholder BibTeX is provided.
