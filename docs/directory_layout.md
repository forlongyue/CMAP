# Directory layout and migration

Run Python commands from the repository root using module mode:

```bash
python -m cmap.models.main --help
python -m cmap.scoring.rescore_backbone --help
python -m cmap.scoring.tsfm_extract --help
python -m cmap.fusion.run_shift_router_ablation --help
python -m cmap.fusion.tsfm_fusion_sweep --help
python -B scripts/check_release.py
python -B scripts/smoke_test.py
```

Training launchers: `bash scripts/run_train.sh` or
`powershell -File scripts/run_train.ps1`. These launch full training, not a smoke test.

- `cmap/models`: task model and training implementation.
- `cmap/data`: dataset loading.
- `cmap/scoring`: score extraction, frozen representations and thresholds.
- `cmap/fusion`: fusion and routing.
- `cmap/utils`: shared utilities.
- `cmap/config.py`, `cmap/paper_config.py`: configuration.

Data and generated outputs still resolve under the repository root, including
`utils/datasets/`, `save_model/` and score-cache folders. They are not distributed.
Do not execute the nested source files as stand-alone paths; use `python -m`.

## Local checks (2026-09-27)

In the existing local environment, all five CLI help entry points passed.
Synthetic CPU forward/backward and one Adam step passed. With a fixed seed,
loss, predictions, scores and updated state-dict bytes exactly matched the
previous flat layout. Root paths and static checks passed.
This is not a fresh-install check, full dataset reproduction, or a real Chronos run.

## Updating an existing repository

Uploading new folders alone does not delete the old root-level Python files.
Remove the old root-level Python modules, old root-level `complementarity_router/`,
and root-level `run_train.sh` / `run_train.ps1` as part of the same reviewed migration.
Keep the README, licenses, assets, docs and result tables. Prefer a Git commit
on a migration branch so additions and deletions can be reviewed together.
