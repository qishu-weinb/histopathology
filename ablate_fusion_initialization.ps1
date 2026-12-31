param(
    [switch]$Run,
    [string]$OutputDirectory = 'checkpoints_bach_fusion_initialization_20261023',
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "GPU Python does not exist: $PythonExecutable"
}
$env:HF_HUB_OFFLINE = '1'
$batchArgs = @('-X', 'utf8', '-u', 'ablate_fusion_initialization.py', '--output-dir', $OutputDirectory)
if ($Run) { $batchArgs += '--run' }
& $PythonExecutable @batchArgs
if ($LASTEXITCODE -ne 0) { throw "Initialization batch failed: $LASTEXITCODE. Preserve all logs." }
