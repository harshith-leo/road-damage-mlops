# SPDX-License-Identifier: AGPL-3.0-only
# Phase 1 local commands (run from the repository root).
$ErrorActionPreference = 'Stop'
$env:DVC_SITE_CACHE_DIR = Join-Path $PWD '.dvc-store/site-cache'
$env:DVC_NO_ANALYTICS = 'true'
& .\.venv\Scripts\dvc.exe @args
exit $LASTEXITCODE
