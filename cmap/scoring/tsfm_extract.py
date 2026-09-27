"""Generate the deterministic Chronos/TSFM score cache from raw datasets.

The final TSFM score is the *squared* Mahalanobis distance returned by
``sklearn.covariance.LedoitWolf.mahalanobis``.  This matches the cached results
used by the paper. Test scoring is checkpointed so long SWAT/SMD jobs can resume.

Examples:
    python tsfm_extract.py GECCO PSM
    python tsfm_extract.py SWAT
    python tsfm_extract.py SMD
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

from cmap.data.data_provider import read_dataset
import cmap.scoring.diagnose_score_components as D
from cmap.paper_config import (CHRONOS_MODEL_ID, CHRONOS_REVISION, DATASET_CONFIG,
                          OUT_DIM, ROOT)
from cmap.scoring.tsfm_features import configure, embed_windows

OUT_DIR = ROOT / "tsfm_scores"


def _windows(data, indices, lookback):
    return np.stack([data[j:j + lookback] for j in indices]).astype(np.float32)


def embed_all(windows, outer_chunk):
    """Bound host/GPU memory for very long arrays."""
    import torch

    feats = np.empty((len(windows), 1024), dtype=np.float32)
    for start in range(0, len(windows), outer_chunk):
        stop = min(start + outer_chunk, len(windows))
        feats[start:stop] = embed_windows(windows[start:stop])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"    embedded {stop}/{len(windows)}", flush=True)
    return feats


def extract_one(train_file, test_file, label_file, lookback, out_name, args):
    output = OUT_DIR / f"{out_name}.npz"
    if output.exists() and not args.force:
        print(f"  [skip] {out_name}: cache exists", flush=True)
        return

    train, test, labels = read_dataset(
        train_file, test_file, label_file, normalize=True,
        file_logger=logging.getLogger("tsfm"), negative_sample=False,
        ratio=0.05, predicted=False, pre_window=OUT_DIM,
    )
    train = np.nan_to_num(np.asarray(train))
    test = np.nan_to_num(np.asarray(test))
    if train.ndim == 1:
        train = train[:, None]
    if test.ndim == 1:
        test = test[:, None]

    n_train = len(train) - lookback - OUT_DIM + 1
    n_test = len(test) - lookback - OUT_DIM + 1
    if n_train < 2 or n_test < 1:
        raise ValueError(f"{out_name}: series is too short for lookback={lookback}")
    split = min(max(1, int(n_train * 0.7)), n_train - 1)
    train_idx = np.linspace(0, split - 1, min(args.train_cap, split), dtype=int)
    val_count = min(args.val_cap, n_train - split)
    val_idx = split + np.linspace(0, n_train - split - 1, val_count, dtype=int)

    fit_features = embed_all(_windows(train, train_idx, lookback), args.outer_chunk)
    mean = fit_features.mean(axis=0)
    std = fit_features.std(axis=0) + 1e-8
    estimator = LedoitWolf().fit((fit_features - mean) / std)

    def score(features):
        return estimator.mahalanobis((features - mean) / std).astype(np.float32)

    train_score = score(fit_features)
    val_score = score(embed_all(_windows(train, val_idx, lookback), args.outer_chunk))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part = OUT_DIR / f"{out_name}.te.part.npy"
    progress = OUT_DIR / f"{out_name}.progress.txt"
    start = 0
    if part.exists() and not args.force:
        test_score = np.lib.format.open_memmap(part, mode="r+")
        if test_score.shape != (n_test,):
            raise ValueError(f"{part.name} has shape {test_score.shape}, expected {(n_test,)}")
        start = int(progress.read_text(encoding="utf-8")) if progress.exists() else 0
        print(f"    resuming test scoring at {start}/{n_test}", flush=True)
    else:
        for stale in (part, progress):
            if stale.exists():
                stale.unlink()
        test_score = np.lib.format.open_memmap(
            part, mode="w+", dtype=np.float32, shape=(n_test,)
        )

    for start_idx in range(start, n_test, args.score_chunk):
        stop = min(start_idx + args.score_chunk, n_test)
        idx = np.arange(start_idx, stop)
        feats = embed_all(_windows(test, idx, lookback), args.outer_chunk)
        test_score[idx] = score(feats)
        test_score.flush()
        progress.write_text(str(stop), encoding="utf-8")
        print(f"    scored {stop}/{n_test}", flush=True)

    final_test_score = np.asarray(test_score).copy()
    del test_score
    anomaly = np.asarray(labels).reshape(-1) == -1
    csum = np.r_[0, np.cumsum(anomaly)]
    window_labels = (
        csum[lookback + OUT_DIM:lookback + OUT_DIM + n_test]
        - csum[lookback:lookback + n_test]
    ) > 0
    np.savez_compressed(
        output, tr=train_score, val=val_score, te=final_test_score,
        lab=window_labels.astype(np.int8),
    )
    for temp in (part, progress):
        if temp.exists():
            temp.unlink()
    print(f"  saved {out_name}: {n_test} test windows", flush=True)


def dataset_files(dataset):
    paths = D.dataset2path[dataset]
    train_dir = Path(paths["train"])
    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"missing {train_dir}; see utils/datasets/README.md for data layout"
        )
    for train_file in sorted(p for p in train_dir.iterdir() if p.is_file()):
        yield train_file, Path(paths["test"]) / train_file.name, \
            Path(paths["test_label"]) / train_file.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=list(DATASET_CONFIG))
    parser.add_argument("--model-id", default=CHRONOS_MODEL_ID)
    parser.add_argument("--revision", default=CHRONOS_REVISION)
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu, or a device map")
    parser.add_argument("--embed-batch-windows", type=int, default=64)
    parser.add_argument("--outer-chunk", type=int, default=4096)
    parser.add_argument("--score-chunk", type=int, default=20000)
    parser.add_argument("--train-cap", type=int, default=3000)
    parser.add_argument("--val-cap", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    unknown = sorted(set(args.datasets) - set(DATASET_CONFIG))
    if unknown:
        parser.error(f"unknown datasets: {', '.join(unknown)}")
    configure(args.model_id, args.revision, args.device, args.embed_batch_windows)

    for dataset in args.datasets:
        lookback = DATASET_CONFIG[dataset][1]
        files = list(dataset_files(dataset))
        if dataset == "SMD" and len(files) != 28:
            raise RuntimeError(f"SMD requires 28 machines, found {len(files)}")
        for train_file, test_file, label_file in files:
            out_name = f"SMD_{train_file.stem}" if dataset == "SMD" else dataset
            print(f"[{out_name}]", flush=True)
            extract_one(train_file, test_file, label_file, lookback, out_name, args)
    print("[done] TSFM cache extraction complete", flush=True)


if __name__ == "__main__":
    main()

