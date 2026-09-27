#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
shopt -s nullglob

force=0
if [[ "${1:-}" == "--force" ]]; then force=1; fi

run_dataset() {
  local ds=$1 h=$2 lookback=$3 epochs=$4 batch=$5 pid=$6 expected=$7
  local seed files count
  for seed in 0 1 2; do
    files=(save_model/"$ds"/GWN_*_pid="${pid}_seed${seed}_"*.pt)
    count=${#files[@]}
    if [[ $force -eq 0 && $count -eq $expected ]]; then
      echo "[skip] $ds seed=$seed ($count/$expected checkpoints complete)"
      continue
    fi
    if [[ $count -gt 0 ]]; then
      echo "[warn] $ds seed=$seed has $count/$expected checkpoints; rerunning the complete seed"
    fi
    echo "[run] $ds seed=$seed"
    python -m cmap.models.main --dataset "$ds" --h_dim "$h" --rolling_size "$lookback" \
      --out_dim 4 --epochs "$epochs" --milestone_epochs "$epochs" \
      --batch_size "$batch" --seed "$seed" --pid "$pid" \
      --igcl_contrast_weight 0 --igcl_reg_weight 0 --redf_aux_weight 0 \
      --use_correlation False
    files=(save_model/"$ds"/GWN_*_pid="${pid}_seed${seed}_"*.pt)
    if [[ ${#files[@]} -lt $expected ]]; then
      echo "[error] $ds seed=$seed incomplete: ${#files[@]}/$expected checkpoints" >&2
      exit 1
    fi
  done
}

run_dataset GECCO 8 32 20 128 gecco_trim 1
run_dataset SWAN  4 32 20 128 swan_trim 1
run_dataset MSL   8 32 20 128 msl_trim 1
run_dataset SMAP  4 32 20 128 smap_trim 1
run_dataset PSM   8 32 20 128 psm_h32_trim 1
run_dataset SWAT  8 32 20 128 swat_trim 1
run_dataset SMD   4 32 10 32  smd_trim 28

echo "Training stage complete."
