# SPDX-License-Identifier: AGPL-3.0-only
param(
    [string]$Plan = "configs/phase3_plan.yaml",
    [switch]$DeferBenchmark
)
$ErrorActionPreference = "Continue"
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Plan)) {
    throw "The measured Phase 3 plan must exist before running the queue."
}
$experiments = & $python -c "import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1],encoding='utf-8-sig'))['experiments']))" $Plan | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Could not read plan." }
$lockPath = Join-Path (Resolve-Path "runs/phase3") "queue.lock"
$lock = [System.IO.File]::Open($lockPath, "OpenOrCreate", "ReadWrite", "None")
try {
foreach ($experiment in $experiments) {
    $name = $experiment.name
    $runDir = Join-Path "runs/phase3" $name
    if (Test-Path -LiteralPath (Join-Path $runDir "val_metrics.json")) {
        Write-Host "Already completed: $name"
        continue
    }
    $argsList = @("-u", "-m", "src.training.train", "--config", $experiment.config, "--mode", "full", "--name", $name)
    if (Test-Path -LiteralPath (Join-Path $runDir "run.json")) {
        $argsList += "--resume"
    }
    Write-Host "Running $name (training and validation only)"
    & $python @argsList *>> (Join-Path "runs/phase3" "$name.log")
    if ($LASTEXITCODE -ne 0) { throw "Run $name failed; inspect its log and resume after resolving the error." }
}
Write-Host "Training queue complete. Test evaluation starts only after validation selection is recorded."
& $python -u -m src.evaluation.compare --plan $Plan *> "runs/phase3/comparison.log"
if ($LASTEXITCODE -ne 0) { throw "Comparison failed. Inspect runs/phase3/comparison.log; the test ledger prevents repeated inference." }

if ($DeferBenchmark) {
    Write-Host "Training and test capture complete. CPU benchmarks deferred until Phase 4 preparation finishes."
    return
}
foreach ($experiment in $experiments) {
    $benchmark = Join-Path "reports/phase3" ($experiment.name + "_benchmark.json")
    if (-not (Test-Path -LiteralPath $benchmark)) {
        & $python -u -m src.inference.benchmark --checkpoint (Join-Path "runs/phase3" ($experiment.name + "/weights/best.pt")) --report $benchmark --imgsz $experiment.imgsz
        if ($LASTEXITCODE -ne 0) { throw "CPU benchmark failed for $($experiment.name)." }
    }
}
& $python -m src.evaluation.report
if ($LASTEXITCODE -ne 0) { throw "Report generation failed." }

} finally { $lock.Dispose() }
