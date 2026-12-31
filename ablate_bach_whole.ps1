param(
    [switch]$Run,
    [switch]$FinalTest,
    [string]$PythonExecutable = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "GPU Python 不存在：$PythonExecutable"
}
$env:HF_HUB_OFFLINE = '1'
$ablationArgs = @('-X', 'utf8', '-u', 'ablate_bach_whole.py')
if ($Run) { $ablationArgs += '--run' }
if ($FinalTest) { $ablationArgs += '--final-test' }
& $PythonExecutable @ablationArgs
if ($LASTEXITCODE -ne 0) {
    throw "消融任务退出，代码 $LASTEXITCODE。请保留全部日志与断点。"
}
