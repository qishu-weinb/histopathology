param(
    [switch]$Run,
    [string]$OutputDirectory = 'checkpoints_bach_fusion_aspect_20261024',
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:HF_HUB_OFFLINE = '1'
$batchArgs = @('-X', 'utf8', '-u', 'ablate_fusion_aspect.py', '--output-dir', $OutputDirectory)
if ($Run) { $batchArgs += '--run' }
& $PythonExecutable @batchArgs
if ($LASTEXITCODE -ne 0) { throw "Aspect batch failed: $LASTEXITCODE. Preserve all logs." }
