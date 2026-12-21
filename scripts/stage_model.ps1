# SPDX-License-Identifier: AGPL-3.0-only
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$artifactDir = Join-Path (Get-Location) 'runs\phase9\model-publication'
$graph = 'models\road_damage.onnx'
$checkpoint = 'runs\phase3\scope-combined-s43\weights\best.pt'
$metadata = 'configs\model.yaml'
$provenance = & .\.venv\Scripts\python.exe -c "import json,yaml; print(json.dumps(yaml.safe_load(open('configs/model.yaml'))))" | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Could not read model provenance' }
if ((Get-FileHash $graph -Algorithm SHA256).Hash -ne $provenance.onnx_sha256) { throw 'ONNX hash mismatch' }
if ((Get-FileHash $checkpoint -Algorithm SHA256).Hash -ne $provenance.checkpoint_sha256) { throw 'Checkpoint hash mismatch' }
New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
Copy-Item -LiteralPath $graph -Destination (Join-Path $artifactDir 'road_damage.onnx')
Copy-Item -LiteralPath $checkpoint -Destination (Join-Path $artifactDir 'best.pt')
Copy-Item -LiteralPath $metadata -Destination $artifactDir
Copy-Item -LiteralPath 'docs\model-card.md' -Destination (Join-Path $artifactDir 'README.md')
Copy-Item -LiteralPath 'LICENSE' -Destination $artifactDir
Get-ChildItem -LiteralPath $artifactDir | Select-Object Name,Length
Write-Host "Staged files: $artifactDir"
