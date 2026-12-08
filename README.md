# Unsupervised Multivariate Time-Series Anomaly Prediction Using Cross-Domain Multi-View Evidence

## CMAP

This repository contains code for the paper, **Unsupervised Multivariate Time-Series Anomaly Prediction Using Cross-Domain Multi-View Evidence**.

## Abstract

Predicting anomalies before their onset enables early intervention but is challenging because precursors are often subtle, unlabeled, and domain-dependent. Existing methods often learn dataset-specific patterns from a single perspective, limiting their ability to generalize across heterogeneous time-series domains. We propose CMAP, an unsupervised framework that captures precursor evidence from three complementary views: Local evidence captures local variations that may evolve into future anomalies; global evidence captures the deviation precursor from normal patterns; and external evidence uses a frozen time-series foundation model to identify the precursor by leveraging external pretrained knowledge. An adaptive fusion mechanism adjusts the weights of the three views, enabling CMAP to capture anomaly precursors across diverse domains. Experiments on seven public datasets show that CMAP performs consistently well across all datasets, improving the average F1-score by 6.89 percentage points over the strongest baseline and demonstrating robust generalization across heterogeneous domains. Ablation studies confirm the contributions of all three views and the adaptive fusion mechanism. Code is available at https://github.com/forlongyue/CMAP.

## Overview of CMAP

![Overview of CMAP](assets/framework.png)

## Train and Inference

```bash
pip install -r requirements.txt
bash scripts/run_train.sh
```

See [Reproduction Guide](docs/reproduction.md) for data preparation and inference.

## Experiments

### 1.Comparison experiment

![Table 1. Anomaly-prediction F1 on seven benchmarks, cropped directly from the manuscript](assets/comparison_table.png)

*Table 1, directly cropped from page 4 of the supplied manuscript. These are archived manuscript results, not newly reproduced measurements. The released F1 evaluation uses test-best selection among 39 candidate thresholds, not a label-free deployment threshold.*

![Table 3. Average training and inference time per batch, cropped directly from the manuscript](assets/efficiency_table.png)

*Table 3, directly cropped from page 4. Timing values are reproduced unchanged from the manuscript and were not remeasured for this README.*

### 2.Visualizations of Anomaly Prediction Performance

<div align="center">
  <img src="assets/case_study.png" alt="Four representative anomaly-prediction cases on SMD" width="850">
</div>

*Representative anomaly-prediction cases on SMD. According to the manuscript's Figure 2 caption, pink shading denotes anomaly intervals, blue shading marks the four-step prediction windows following selected CMAP alarms, and markers indicate the first positive prediction. Scores are normalized by their respective thresholds, with a displayed threshold of 0.5. The supplied image is shown unchanged.*

### 3.Ablation Study of CMAP

<div align="center">
  <img src="assets/ablation_table.png" alt="Table 2. Evidence-score removal and three-view fusion ablation results, cropped directly from the manuscript" width="850">
</div>

*Table 2, directly cropped from page 4 of the supplied manuscript, including all dataset rows, average scores and changes in the average.*

### 4.Threshold-Free and Matched-FAR Evaluation

The protocol behind Table 1 fixes the operating threshold by test-best F1 over 39 candidates (see Section 1). Because that selection is threshold-dependent and oracle-assisted, we report two additional analyses on the same predictions, datasets and seeds. Neither depends on a single threshold choice.

**ROC-AUC (threshold-free).** Computed over all prediction windows of each dataset. Per-dataset values and their unweighted mean:

| Dataset | CMAP | A2P (strongest baseline) |
| --- | --- | --- |
| SWaT | 83.32 | 82.74 |
| SMD | 80.62 | 82.37 |
| GECCO | 56.44 | 59.79 |
| PSM | 70.23 | 68.81 |
| SWAN | 68.53 | 67.98 |
| MSL | 72.32 | 59.41 |
| SMAP | 61.88 | 39.87 |
| Mean | **70.5** | **65.85** |

CMAP is higher on five of the seven datasets and on the mean. Per-dataset values are archived in [`reference_results/roc_auc_by_dataset.csv`](reference_results/roc_auc_by_dataset.csv).

**F1 at matched false-alarm rates.** For each dataset and each target FAR in {1%, 5%, 10%, 20%, 30%}, the operating threshold is the score quantile that yields that alarm rate, taken over the target score distribution; no labels are used to place it. F1 is measured on the same windows and averaged over the seven datasets.

| FAR target | 1% | 5% | 10% | 20% | 30% |
| --- | --- | --- | --- | --- | --- |
| CMAP F1 | 32.05 | 39.28 | 43.04 | 46.44 | 48.03 |
| A2P F1 | 30.55 | 37.42 | 39.51 | 42.71 | 44.44 |
| Difference | +1.50 | +1.86 | +3.53 | +3.73 | +3.59 |

CMAP leads at every budget. The values are archived in [`reference_results/far_auc_results.csv`](reference_results/far_auc_results.csv). As with the fusion weights, the alarm-rate quantile is computed from the unlabeled target score distribution; see [Evaluation semantics](docs/evaluation.md).

## Acknowledgement

I sincerely thank my supervisor, Yan Qiao, for their guidance and support throughout this work.

We thank [IGCL](https://github.com/zhkai/IGCL) ([paper](https://doi.org/10.1145/3711896.3737174)), [Graph WaveNet](https://github.com/nnzhan/Graph-WaveNet), and [RobustAutoencoder](https://github.com/zc8340311/RobustAutoencoder) for their code. See [Third-party notices](THIRD_PARTY_NOTICES.md).

The code is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for retained attribution and third-party license notices. Dataset and pretrained-model terms are separate.
