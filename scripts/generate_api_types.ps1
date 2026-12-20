# SPDX-License-Identifier: AGPL-3.0-only
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
& .\.venv\Scripts\python.exe -c "import json; from pathlib import Path; from src.api.app import app; Path('dashboard/openapi.json').write_text(json.dumps(app.openapi(), indent=2), encoding='utf-8')"
if ($LASTEXITCODE -ne 0) { throw "OpenAPI export failed" }
npm --prefix dashboard run generate:api
if ($LASTEXITCODE -ne 0) { throw "Type generation failed" }
