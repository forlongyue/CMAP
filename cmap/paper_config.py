"""Central constants for the paper reproduction package."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIM = 4
SEEDS = (0, 1, 2)

# dataset: hidden dimension, look-back, epochs, batch size
DATASET_CONFIG = {
    "GECCO": (8, 32, 20, 128),
    "SWAN": (4, 32, 20, 128),
    "MSL": (8, 32, 20, 128),
    "SMAP": (4, 32, 20, 128),
    "PSM": (8, 32, 20, 128),
    "SWAT": (8, 32, 20, 128),
    "SMD": (4, 32, 10, 32),
}

EXPECTED_UNITS = {
    "GECCO": 1,
    "SWAN": 1,
    "MSL": 1,
    "SMAP": 1,
    "PSM": 1,
    "SWAT": 1,
    "SMD": 28,
}

CHRONOS_MODEL_ID = "amazon/chronos-t5-small"
CHRONOS_REVISION = "a971ba21945c4f1796b17a91fe69214b5f4ad472"
