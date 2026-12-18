param(
    [string]$Plan = "configs/phase3_plan.yaml"
)
$ErrorActionPreference = "Continue"
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Plan)) {
    throw "The measured Phase 3 plan must exist before running the queue."
}
$experiments = & $python -c "import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1],encoding='utf-8-sig'))['experiments']))" $Plan | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Could not read plan." }
foreach ($experiment in $experiments) {
    $name = $experiment.name
    $runDir = Join-Path "runs/phase3" $name
    if (Test-Path -LiteralPath (Join-Path $runDir "val_metrics.json")) {
        Write-Host "Already completed: $name"
        continue
    }
    $argsList = @("-u", "-m", "src.training.train", "--config", $experiment.config, "--mode", "full", "--name", $name)
    if (Test-Path -LiteralPath (Join-Path $runDir "run.json")) {
        if (-not (Test-Path -LiteralPath (Join-Path $runDir "weights/last.pt"))) {
            throw "Run $name has metadata but no resumable checkpoint. Inspect its log."
        }
        $argsList += "--resume"
    }
    Write-Host "Running $name (training and validation only)"
    & $python @argsList *> (Join-Path "runs/phase3" "$name.log")
    if ($LASTEXITCODE -ne 0) { throw "Run $name failed; inspect its log and resume after resolving the error." }
}
Write-Host "Training queue complete. Test evaluation starts only after validation selection is recorded."
& $python -u -m src.evaluation.compare --plan $Plan *> "runs/phase3/comparison.log"
if ($LASTEXITCODE -ne 0) { throw "Comparison failed. Inspect runs/phase3/comparison.log; the test ledger prevents repeated inference." }

foreach ($experiment in $experiments) {
    $benchmark = Join-Path "reports/phase3" ($experiment.name + "_benchmark.json")
    if (-not (Test-Path -LiteralPath $benchmark)) {
        & $python -u -m src.inference.benchmark --checkpoint (Join-Path "runs/phase3" ($experiment.name + "/weights/best.pt")) --report $benchmark
        if ($LASTEXITCODE -ne 0) { throw "CPU benchmark failed for $($experiment.name)." }
    }
}
& $python -m src.evaluation.report
if ($LASTEXITCODE -ne 0) { throw "Report generation failed." }
