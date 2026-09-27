# Dataset layout

Raw benchmark data are intentionally not redistributed in this archive because
the seven datasets are about 4.7 GiB in the prepared form and have separate
licenses/terms. Use the same preprocessed splits as the IGCL/KDD'25 protocol and
place them as follows:

```text
utils/datasets/
├── train/<DATASET>/<file>.pkl
├── test/<DATASET>/<file>.pkl
└── test_label/<DATASET>/<file>.pkl
```

`<DATASET>` is one of `GECCO`, `SWAN`, `MSL`, `SMAP`, `PSM`, `SWAT`, or
`SMD`. The first six each contain one file per split. SMD contains the 28 files
`machine-1-1.pkl` through the standard Server Machine Dataset entity list, with
the same filenames in all three split directories.

The loader expects numeric arrays serialized with Python pickle. Test labels use
`-1` for anomaly and `1` for normal. Run this after placing the data:

```powershell
python artifact_check.py --require-data
```

Only load pickle files obtained from a trusted source; pickle is not safe for
untrusted input.

