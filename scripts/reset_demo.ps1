$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
& .\.venv\Scripts\python.exe -m src.storage.reset_demo
if ($LASTEXITCODE -ne 0) { throw "Demo reset failed" }
