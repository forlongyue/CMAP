"""Dataset-ID-free routing toward the strongest complementary score view."""

from .cache import FusionUnit, load_dataset_units
from .fingerprint import (
    ShiftFingerprint,
    aggregate_fingerprints,
    fingerprint_dataset,
    fingerprint_unit,
    fingerprint_units,
)
from .protocol import SOURCE_GROUPS, source_for
from .router import (
    ComplementarityRegimeRouter,
    DirectKSSoftmaxRouter,
    PRIOR_WEIGHTS,
    PriorFreeContinuousRouter,
    SourceCalibratedSoftRouter,
)

__all__ = [
    "FusionUnit",
    "load_dataset_units",
    "ShiftFingerprint",
    "aggregate_fingerprints",
    "fingerprint_dataset",
    "fingerprint_unit",
    "fingerprint_units",
    "ComplementarityRegimeRouter",
    "DirectKSSoftmaxRouter",
    "SourceCalibratedSoftRouter",
    "PriorFreeContinuousRouter",
    "PRIOR_WEIGHTS",
    "SOURCE_GROUPS",
    "source_for",
]
