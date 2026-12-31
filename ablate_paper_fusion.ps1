param(
    [switch]$Run,
    [switch]$FinalTest,
    [string]$OutputDirectory = 'checkpoints_bach_paper_fusion_20261022',
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "GPU Python does not exist: $PythonExecutable"
}
$env:HF_HUB_OFFLINE = '1'
$batchArgs = @('-X', 'utf8', '-u', 'ablate_paper_fusion.py', '--output-dir', $OutputDirectory)
if ($Run) { $batchArgs += '--run' }
if ($FinalTest) { $batchArgs += '--final-test' }
& $PythonExecutable @batchArgs
if ($LASTEXITCODE -ne 0) { throw "Paper fusion batch failed: $LASTEXITCODE. Preserve all logs." }
