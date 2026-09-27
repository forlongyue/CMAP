"""Strict alignment of bundled BASE, DEN, and TSFM score caches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class FusionUnit:
    dataset: str
    seed: int
    entity: str
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    labels: np.ndarray

    def __post_init__(self):
        for name in ("train", "validation", "test"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 2 or value.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n, 3), got {value.shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
        if self.labels.ndim != 1 or len(self.labels) != len(self.test):
            raise ValueError("test labels are not aligned")
        if not set(np.unique(self.labels)).issubset({0, 1}):
            raise ValueError("labels must be binary 0/1")


def _indices(length, target):
    if length < 1 or target < 1:
        raise ValueError(f"invalid alignment lengths: {length}, {target}")
    return np.linspace(0, length - 1, min(length, target), dtype=int)


def _scalar(value):
    return max(float(np.asarray(value).reshape(())), 1e-8)


def _ordinary_mahalanobis(values):
    """Convert sklearn's squared Mahalanobis output to ordinary distance."""
    values = np.asarray(values, dtype=np.float64)
    if np.any(values < -1e-10):
        raise ValueError("TSFM squared Mahalanobis scores contain negative values")
    return np.sqrt(np.clip(values, 0.0, None))


def load_unit(dataset, seed, entity, backbone_path, tsfm_path):
    with np.load(backbone_path) as backbone, np.load(tsfm_path) as tsfm:
        base_mean = float(np.asarray(backbone["mean_base"]).reshape(()))
        den_mean = float(np.asarray(backbone["mean_density"]).reshape(()))
        base_std = _scalar(backbone["std_base"])
        den_std = _scalar(backbone["std_density"])
        tsfm_train = _ordinary_mahalanobis(tsfm["tr"])
        tsfm_mean = float(np.mean(tsfm_train))
        tsfm_std = max(float(np.std(tsfm_train)), 1e-8)

        def aligned(split):
            base = (np.asarray(backbone[f"{split}_base"], dtype=np.float64)
                    - base_mean) / base_std
            den = (np.asarray(backbone[f"{split}_density"], dtype=np.float64)
                   - den_mean) / den_std
            foundation = (_ordinary_mahalanobis(tsfm[split])
                          - tsfm_mean) / tsfm_std
            if split in ("tr", "val"):
                idx = _indices(len(base), len(foundation))
                base, den = base[idx], den[idx]
            if not (len(base) == len(den) == len(foundation)):
                raise ValueError(
                    f"{dataset}/{entity}/seed{seed} {split} is misaligned: "
                    f"{len(base)}, {len(den)}, {len(foundation)}"
                )
            return np.column_stack((base, den, foundation))

        train = aligned("tr")
        validation = aligned("val")
        test = aligned("te")
        labels = np.asarray(tsfm["lab"], dtype=np.int8).reshape(-1)
        backbone_labels = (
            np.asarray(backbone["lab"]).reshape(-1) == -1
        ).astype(np.int8)
        if not np.array_equal(labels, backbone_labels):
            raise ValueError(
                f"label mismatch: {Path(backbone_path).name} vs {Path(tsfm_path).name}"
            )
    return FusionUnit(dataset, int(seed), str(entity), train, validation, test, labels)


def _discover(root, dataset, seeds=(0, 1, 2)):
    root = Path(root)
    score_dir = root / "rescore_cache"
    tsfm_dir = root / "tsfm_scores"
    allowed = sorted(set(int(seed) for seed in seeds))
    found = []
    if dataset != "SMD":
        stem = dataset.lower() if dataset == "SWAT" else dataset
        tsfm = tsfm_dir / f"{dataset}.npz"
        if not tsfm.exists():
            raise FileNotFoundError(tsfm)
        for seed in allowed:
            matches = sorted(score_dir.glob(
                f"GWN_*{stem}_pid=*trim_seed{seed}_*.npz"
            ))
            if len(matches) != 1:
                raise RuntimeError(
                    f"{dataset} seed{seed}: expected one cache, found {len(matches)}"
                )
            found.append((seed, dataset, matches[0], tsfm))
        return found

    tsfm_files = sorted(tsfm_dir.glob("SMD_machine-*.npz"))
    if len(tsfm_files) != 28:
        raise RuntimeError(f"SMD: expected 28 TSFM caches, found {len(tsfm_files)}")
    for tsfm in tsfm_files:
        entity = tsfm.stem.removeprefix("SMD_")
        for seed in allowed:
            matches = sorted(score_dir.glob(
                f"GWN_*{entity}_pid=*trim_seed{seed}_*.npz"
            ))
            if len(matches) != 1:
                raise RuntimeError(
                    f"SMD/{entity} seed{seed}: expected one cache, found {len(matches)}"
                )
            found.append((seed, entity, matches[0], tsfm))
    return found


def load_dataset_units(root, dataset, seeds=(0, 1, 2)):
    return [
        load_unit(dataset, seed, entity, backbone, tsfm)
        for seed, entity, backbone, tsfm in _discover(root, dataset, seeds)
    ]
