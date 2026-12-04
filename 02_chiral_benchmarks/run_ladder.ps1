$ErrorActionPreference = "Stop"

if (-not $env:DATA) { throw "Set `$env:DATA = 'path\to\export' first." }

$HERE   = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$DATA   = $env:DATA
$FEAT   = if ($env:FEAT)   { $env:FEAT }   else { "features" }
$OUT    = if ($env:OUT)    { $env:OUT }    else { "runs" }
$TASKS  = if ($env:TASKS)  { $env:TASKS.Trim() -split '\s+' } else { @("cls", "rt", "dt") }
$MODEL  = if ($env:MODEL)  { $env:MODEL }  else { "lgbm" }
$DEVICE = if ($env:DEVICE) { $env:DEVICE } else { "cpu" }
$GROUP  = if ($env:GROUP)  { $env:GROUP }  else { "auto" }
$JOBS   = if ($env:JOBS)   { $env:JOBS }   else { [Math]::Max(1, [Environment]::ProcessorCount - 1) }
$EXTRA  = if ($env:EXTRA)  { $env:EXTRA.Trim() -split '\s+' } else { @() }

function Invoke-CheckedPython {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$ArgsList)
    & python @ArgsList
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}

if (-not (Test-Path "$FEAT\symchiral_ecfp.npz") -or -not (Test-Path "$FEAT\stereo_env.parquet")) {
    Invoke-CheckedPython "$HERE\featurize_mol.py" --data-dir "$DATA" --out-dir "$FEAT" --n-jobs "$JOBS"
}

function Run-Step {
    param(
        [string]$Name,
        [string]$Task,
        [string]$Blocks,
        [Parameter(ValueFromRemainingArguments=$true)][string[]]$ExtraArgs
    )
    Write-Host "`n################ $Name"
    Invoke-CheckedPython "$HERE\benchmark.py" --data-dir "$DATA" --feat-dir "$FEAT" --out-dir "$OUT" --run-name "$Name" `
        --task "$Task" --blocks "$Blocks" --model "$MODEL" --device "$DEVICE" --group "$GROUP" --n-jobs "$JOBS" @EXTRA @ExtraArgs
}

$M = "csp,eluent"
foreach ($T in $TASKS) {
    Run-Step "L0method_$T" $T $M
    Run-Step "L0mol_$T"    $T "ecfp,physchem"
    Run-Step "L1_$T"       $T "ecfp,physchem,$M"
    Run-Step "L2_$T"       $T "chiral_ecfp,physchem,$M"
    Run-Step "L2s_$T"      $T "symchiral_ecfp,physchem,$M"
    Run-Step "L2x_$T"      $T "symchiral_ecfp,physchem,$M,stereo_flags,stereo_env"
    if (Test-Path "$FEAT\rem3di.parquet") {
        Run-Step "L3_$T"   $T "symchiral_ecfp,physchem,$M,stereo_flags,stereo_env,rem3di"
    }
}

if ($TASKS -contains "cls") { Run-Step "L1margin_cls" "cls" "ecfp,physchem,$M" --label-margin "0.03,0.08" }
if ($TASKS -contains "rt")  { Run-Step "L1vr_rt"      "rt"  "ecfp,physchem,$M" --rt-target log_vr_max }
if ($TASKS -contains "rt")  { Run-Step "L1all_rt"     "rt"  "ecfp,physchem,$M" --rt-records all }
if ($TASKS -contains "cls") { Run-Step "L1scaf_cls"   "cls" "ecfp,physchem,$M" --group scaffold }
if ($TASKS -contains "cls") { Run-Step "L2xscaf_cls"  "cls" "symchiral_ecfp,physchem,$M,stereo_flags,stereo_env" --group scaffold }

Invoke-CheckedPython "$HERE\summarize_runs.py" --out-dir "$OUT"
