# Third-party notices

Source filenames below refer to the original layout. The files now reside
under `cmap/models/`, `cmap/data/`, `cmap/scoring/` and `cmap/utils/`;
configuration is under `cmap/`. Relocation does not change attribution.

## IGCL

Parts of the prediction backbone and utilities are adapted from
https://github.com/zhkai/IGCL, including portions of main.py, config.py,
data_provider.py, metrics.py, outputs.py, logger.py and utils.py.
Kai Zhao granted permission by email on 2026-09-26 to modify and release
the reused code under MIT, conditional on citing the paper and acknowledging
the code source. Correspondence is retained privately by the maintainer.
This does not assert that the upstream repository itself adopted MIT.

Kai Zhao, Zhihao Zhuang, Chenjuan Guo, Hao Miao, Christian S. Jensen,
Yunyao Cheng, and Bin Yang. 2025. Unsupervised Time Series Anomaly Prediction
with Importance-based Generative Contrastive Learning. KDD '25.
https://doi.org/10.1145/3711896.3737174

## Graph WaveNet

The graph-convolution components nconv, linear and gcn in main.py match
Graph WaveNet (with a changed default support_len in gcn). The graph-temporal
backbone also follows this implementation lineage.
Source: https://github.com/nnzhan/Graph-WaveNet
Copyright (c) <2019> <Zonghan Wu>.
See [the retained MIT notice](licenses/Graph-WaveNet-MIT.txt).

## RobustAutoencoder

The shrinkage helpers in utils.py match or adapt implementations from
https://github.com/zc8340311/RobustAutoencoder/tree/master/model/shrink.
Original author comments are retained. Copyright (c) 2018 Chong Zhou.
See [the retained MIT notice](licenses/RobustAutoencoder-MIT.txt).

## External dependencies and assets

Installed dependencies retain their own licenses. Chronos weights are
downloaded separately and remain subject to upstream terms. Datasets,
trained checkpoints and per-point score caches are not distributed.
Aggregate result tables are included.

The unused legacy SPOT implementation, pot_eval wrapper and layer.py were
removed. No SPOT implementation is distributed.
