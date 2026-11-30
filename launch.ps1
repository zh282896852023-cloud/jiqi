param([int]$Port = 5000)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "请先从项目目录运行 .\setup.ps1"
}

& $Python -u -B (Join-Path $PSScriptRoot "app.py") --port $Port
exit $LASTEXITCODE
