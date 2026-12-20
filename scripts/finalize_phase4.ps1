# SPDX-License-Identifier: AGPL-3.0-only
param([int]$QueuePid)
$ErrorActionPreference = "Stop"
if ($QueuePid -gt 0) {
    $queue = Get-Process -Id $QueuePid -ErrorAction SilentlyContinue
    if ($queue) { Wait-Process -Id $QueuePid }
}
# No CPU benchmarks until the training/evaluation queue has exited.
$gpu = & nvidia-smi --query-compute-apps=pid --format=csv,noheader
if ($LASTEXITCODE -ne 0 -or ($gpu | Where-Object { $_ -match '^\s*\d+\s*$' })) {
    throw "GPU compute process still active; postpone CPU benchmark."
}
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& .\.venv\Scripts\python.exe -u -m src.inference.finalize
if ($LASTEXITCODE -ne 0) { throw "Phase 4 finalization failed; inspect logs." }
