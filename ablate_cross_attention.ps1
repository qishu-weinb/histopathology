param(
    [switch]$Run,
    [string]$OutputDirectory = 'checkpoints_bach_cross_attention_20261027',
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:HF_HUB_OFFLINE = '1'
$batchArgs = @('-X', 'utf8', '-u', 'ablate_cross_attention.py', '--output-dir', $OutputDirectory)
if ($Run) { $batchArgs += '--run' }
& $PythonExecutable @batchArgs
if ($LASTEXITCODE -ne 0) { throw "Cross-attention batch failed: $LASTEXITCODE. Preserve all logs." }
