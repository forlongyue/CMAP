param(
  [switch]$Force,
  [string[]]$Datasets = @("GECCO", "SWAN", "MSL", "SMAP", "PSM", "SWAT", "SMD")
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:MPLBACKEND = "Agg"

$jobs = @{
  GECCO = @(8, 32, 20, 128, "gecco_trim", 1)
  SWAN  = @(4, 32, 20, 128, "swan_trim", 1)
  MSL   = @(8, 32, 20, 128, "msl_trim", 1)
  SMAP  = @(4, 32, 20, 128, "smap_trim", 1)
  PSM   = @(8, 32, 20, 128, "psm_h32_trim", 1)
  SWAT  = @(8, 32, 20, 128, "swat_trim", 1)
  SMD   = @(4, 32, 10, 32,  "smd_trim", 28)
}

function Invoke-Python([string[]]$PythonArgs) {
  & python @PythonArgs
  if ($LASTEXITCODE -ne 0) {
    throw "python $($PythonArgs -join ' ') failed with exit code $LASTEXITCODE"
  }
}

foreach ($dataset in $Datasets) {
  if (-not $jobs.ContainsKey($dataset)) { throw "Unknown dataset: $dataset" }
  $h, $lookback, $epochs, $batch, $pidTag, $expected = $jobs[$dataset]
  foreach ($seed in 0, 1, 2) {
    $pattern = "GWN_*_pid=${pidTag}_seed${seed}_*.pt"
    $count = @(Get-ChildItem "save_model/$dataset" -Filter $pattern -ErrorAction SilentlyContinue).Count
    if (-not $Force -and $count -eq $expected) {
      Write-Host "[skip] $dataset seed=$seed ($count/$expected checkpoints complete)"
      continue
    }
    if ($count -gt 0) {
      Write-Warning "$dataset seed=$seed has $count/$expected checkpoints; rerunning the complete seed"
    }
    Write-Host "[run] $dataset seed=$seed"
    $cmd = @(
      "-m", "cmap.models.main", "--dataset", $dataset, "--h_dim", "$h",
      "--rolling_size", "$lookback", "--out_dim", "4",
      "--epochs", "$epochs", "--milestone_epochs", "$epochs",
      "--batch_size", "$batch", "--seed", "$seed", "--pid", $pidTag,
      "--igcl_contrast_weight", "0", "--igcl_reg_weight", "0",
      "--redf_aux_weight", "0", "--use_correlation", "False"
    )
    Invoke-Python $cmd
    $newCount = @(Get-ChildItem "save_model/$dataset" -Filter $pattern -ErrorAction SilentlyContinue).Count
    if ($newCount -lt $expected) {
      throw "$dataset seed=$seed incomplete after training: $newCount/$expected checkpoints"
    }
  }
}

Write-Host "Training stage complete. Next run python -m cmap.scoring.rescore_backbone --help."
