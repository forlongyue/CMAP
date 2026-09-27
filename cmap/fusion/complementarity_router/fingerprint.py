"""Label-free source-to-target fingerprints for all three score views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp


@dataclass(frozen=True)
class ShiftFingerprint:
    """Dataset-level score shift without identity, metadata, or labels."""

    ks_base: float
    ks_den: float
    ks_tsfm: float = 0.0

    @property
    def density_advantage(self):
        return float(self.ks_den - self.ks_base)

    @property
    def joint_graph_shift(self):
        return float(min(self.ks_base, self.ks_den))

    @property
    def ks_values(self):
        """KS values in the canonical BASE, DEN, TSFM order."""
        return np.asarray(
            (self.ks_base, self.ks_den, self.ks_tsfm), dtype=np.float64
        )

    def as_array(self):
        return np.asarray(
            (self.density_advantage, self.joint_graph_shift), dtype=np.float64
        )


def fingerprint_unit(normal_train_scores, unlabeled_target_scores):
    train = np.asarray(normal_train_scores, dtype=np.float64)
    target = np.asarray(unlabeled_target_scores, dtype=np.float64)
    if train.ndim != 2 or target.ndim != 2:
        raise ValueError("score arrays must be two-dimensional")
    if train.shape[1] != 3 or target.shape[1] != 3:
        raise ValueError("score arrays must contain BASE, DEN, and TSFM columns")
    if len(train) == 0 or len(target) == 0:
        raise ValueError("score arrays must be non-empty")
    if not np.all(np.isfinite(train)) or not np.all(np.isfinite(target)):
        raise ValueError("score arrays must be finite")
    return ShiftFingerprint(
        ks_base=float(ks_2samp(train[:, 0], target[:, 0]).statistic),
        ks_den=float(ks_2samp(train[:, 1], target[:, 1]).statistic),
        ks_tsfm=float(ks_2samp(train[:, 2], target[:, 2]).statistic),
    )


def aggregate_fingerprints(values):
    """Median aggregate with one output vote for the supplied population."""
    values = list(values)
    if not values:
        raise ValueError("at least one fingerprint is required")
    if any(not isinstance(item, ShiftFingerprint) for item in values):
        raise TypeError("values must contain ShiftFingerprint objects")
    return ShiftFingerprint(
        ks_base=float(np.median([item.ks_base for item in values])),
        ks_den=float(np.median([item.ks_den for item in values])),
        ks_tsfm=float(np.median([item.ks_tsfm for item in values])),
    )


def fingerprint_units(units):
    """Return unit fingerprints so routing stability can be measured."""
    return [fingerprint_unit(unit.train, unit.test) for unit in units]


def fingerprint_dataset(units):
    """Median aggregate across seeds/entities; labels are never accessed."""
    return aggregate_fingerprints(fingerprint_units(units))
