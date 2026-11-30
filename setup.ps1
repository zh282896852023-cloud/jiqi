param(
    [ValidateSet("cpu", "cu132")]
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    py -3.12 -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $Python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $Python -m pip install --index-url "https://download.pytorch.org/whl/$Device" "torch==2.14.1+$Device" "torchvision==0.29.1+$Device"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $Python -B (Join-Path $PSScriptRoot "restore_data.py")
exit $LASTEXITCODE
