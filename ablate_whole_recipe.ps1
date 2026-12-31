param(
    [switch]$Run,
    [string]$OutputDirectory = 'checkpoints_bach_whole_recipe_20261024',
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:HF_HUB_OFFLINE = '1'
$batchArgs = @('-X', 'utf8', '-u', 'ablate_whole_recipe.py', '--output-dir', $OutputDirectory)
if ($Run) { $batchArgs += '--run' }
& $PythonExecutable @batchArgs
if ($LASTEXITCODE -ne 0) { throw "Recipe batch failed: $LASTEXITCODE. Preserve all logs." }
