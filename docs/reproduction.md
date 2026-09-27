# Reproduction checklist

This release candidate has not yet passed a fresh-environment complete run.

## Checks completed locally (2026-09-26)

- Python static parsing and archived main-table macro verification passed.
- Main training, TSFM extraction and fusion `--help` entry points loaded.
- `python -B scripts/smoke_test.py` passed CPU forward, backward, an optimizer step and local-score computation using synthetic software-test inputs. This is not an experimental result.
- Removed SPOT import and unused POT wrapper; unchanged statistical threshold functions passed regression fixtures.
- The archived `--use_spot` configuration flag is retained for compatibility but is not a supported POT evaluation path in this release.
- `cmap/scoring/diagnose_score_components.py` is imported for shared helpers; its standalone historical RUNS list is not the paper reproduction entry point. Use `cmap/paper_config.py` and the staged runners.

## External inputs

1. Obtain datasets under their original access terms. See `datasets_archived.md` for the archived directory contract; acquisition links and feature-selection details still need review.
2. Place trusted dataset files under `utils/datasets/{train,test,test_label}/{DATASET}/`. Pickle input is only safe for trusted sources.
3. The TSFM extractor downloads the pinned Chronos-T5-small revision in `cmap/paper_config.py`. Check model terms before use.

## Pipeline stages (pending end-to-end validation)

```bash
# All paper datasets and three seeds; this is a long-running training job.
bash scripts/run_train.sh

# Frozen TSFM scores, whose on-disk contract is squared Mahalanobis.
python -m cmap.scoring.tsfm_extract GECCO

# Inspect supported checkpoint rescoring arguments.
python -m cmap.scoring.rescore_backbone --help

# After all required BASE/DEN and TSFM caches have been produced:
python -m cmap.fusion.run_shift_router_ablation --jobs 1 --methods relative_joint_margin
```

The fusion stage requires all source-domain caches, not only GECCO. Trained checkpoints and per-point score caches will not be published; users must generate them locally from the datasets. The source-controlled archive contains aggregate result tables only. This is not data-free reproduction.

## Release acceptance gates

- Fresh environment import and CLI checks.
- Training/scoring smoke test with clearly identified test data.
- Cache naming, timestamps, feature columns and future-label alignment verified.
- Ordinary-distance conversion applied exactly once.
- Archived 49.09% rows reproduced from verified caches.
- Exact final figures and author metadata confirmed.
- All hard-coded local paths and credentials reviewed before publication.
- Preserve the project MIT license and all third-party notices when redistributing.
