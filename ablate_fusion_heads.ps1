param(
    [switch]$Run,
    [string]$OutputDirectory = 'checkpoints_bach_fusion_heads_20261026',
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:HF_HUB_OFFLINE = '1'
$batchArgs = @('-X', 'utf8', '-u', 'ablate_fusion_heads.py', '--output-dir', $OutputDirectory)
if ($Run) { $batchArgs += '--run' }
& $PythonExecutable @batchArgs
if ($LASTEXITCODE -ne 0) { throw "Fusion head batch failed: $LASTEXITCODE. Preserve all logs." }
