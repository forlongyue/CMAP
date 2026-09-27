# Unsupervised Multivariate Time-Series Anomaly Prediction Using Cross-Domain Multi-View Evidence

## CMAP

This repository contains code for the paper, **Unsupervised Multivariate Time-Series Anomaly Prediction Using Cross-Domain Multi-View Evidence**.

Zhengyu Li · Yan Qiao · Jingwei Zhang · Meng Li  
Hefei University of Technology

## Abstract

Predicting anomalies before their onset enables early intervention but is challenging because precursors are often subtle, unlabeled, and domain-dependent. Existing methods often learn dataset-specific patterns from a single perspective, limiting their ability to generalize across heterogeneous time-series domains. We propose CMAP, an unsupervised framework that captures precursor evidence from three complementary views: Local evidence captures local variations that may evolve into future anomalies; global evidence captures the deviation precursor from normal patterns; and external evidence uses a frozen time-series foundation model to identify the precursor by leveraging external pretrained knowledge. An adaptive fusion mechanism adjusts the weights of the three views, enabling CMAP to capture anomaly precursors across diverse domains. Experiments on seven public datasets show that CMAP performs consistently well across all datasets, improving the average F1-score by 6.89 percentage points over the strongest baseline and demonstrating robust generalization across heterogeneous domains. Ablation studies confirm the contributions of all three views and the adaptive fusion mechanism. Code is available at https://github.com/forlongyue/CMAP.

## Overview of CMAP

![Overview of CMAP](assets/framework.png)

<details>
<summary>Released implementation and manuscript consistency</summary>

The abstract and framework above are reproduced from the supplied manuscript. The released implementation retains forecast discrepancy plus `0.3 * (1 - cosine_similarity(time_repr, freq_repr))`, uses the task encoder's time representation for global evidence, and blends the drift prior with a routed specialist in margin-only fusion. These differ from the manuscript framework's local score, global representation and fusion equation. Fusion uses full target-domain score distributions and is transductive, not strictly online. See [evaluation details](docs/evaluation.md).

</details>

## Train and Inference

Run commands from the repository root. Install a suitable PyTorch build and the remaining dependencies, and prepare data following the [reproduction guide](docs/reproduction.md).

```bash
python -m pip install -r requirements.txt

# Train all configured datasets and seeds (full training).
bash scripts/run_train.sh

# Inspect task-backbone scoring options.
python -m cmap.scoring.rescore_backbone --help

# Example of frozen-model score extraction.
python -m cmap.scoring.tsfm_extract GECCO

# Fuse after all required source-domain and target score caches are generated.
python -m cmap.fusion.run_shift_router_ablation --jobs 1 --methods relative_joint_margin
```

On Windows, use `powershell -File scripts/run_train.ps1` for training. Raw datasets, trained checkpoints and per-point score caches are not included. Local smoke tests passed; complete clean-environment reproduction remains unverified. The GECCO command alone does not generate all caches required for fusion.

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

## Acknowledgement

Parts of the backbone and utilities are adapted from [IGCL](https://github.com/zhkai/IGCL), with permission from Kai Zhao. We acknowledge Kai Zhao et al., **Unsupervised Time Series Anomaly Prediction with Importance-based Generative Contrastive Learning**, KDD 2025 ([paper](https://doi.org/10.1145/3711896.3737174)). We also acknowledge [Graph WaveNet](https://github.com/nnzhan/Graph-WaveNet) and [RobustAutoencoder](https://github.com/zc8340311/RobustAutoencoder).

The code is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for retained attribution and third-party license notices. Dataset and pretrained-model terms are separate.
