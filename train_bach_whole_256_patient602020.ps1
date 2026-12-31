param(
    [switch]$PrepareOnly,
    [string]$PythonExecutable = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "GPU Python 不存在：$PythonExecutable"
}
$env:HF_HUB_OFFLINE = '1'

$trainArgs = @(
    '-X', 'utf8', '-u', 'train.py',
    '--data-layout', 'bach-whole',
    '--data-dir', 'ICIAR2018_BACH_Challenge',
    '--num-classes', '4',
    '--input-size', '256',
    '--patient-map', 'data_metadata/bach_microscopy_patients.json',
    '--unknown-patient-policy', 'singleton',
    '--val-ratio', '0.2',
    '--test-ratio', '0.2',
    '--seed', '0',
    '--epochs', '50',
    '--batch-size', '16',
    '--workers', '2',
    '--lr', '0.0001',
    '--vit-lr-scale', '1.0',
    '--warmup-epochs', '0',
    '--label-smoothing', '0',
    '--mixup', '0',
    '--cutmix', '0',
    '--ema-decay', '0',
    '--class-weights', 'none',
    '--no-tta',
    '--device', 'cuda',
    '--amp',
    '--resume', 'auto',
    '--log-every', '10',
    '--ckpt-dir', 'checkpoints_bach_whole_256_patient602020',
    '--log-file', 'train_bach_whole_256_patient602020_20261022.log',
    '--metrics-file', 'metrics_bach_whole_256_patient602020.csv',
    '--pred-file', 'predictions_bach_whole_256_patient602020_val.csv',
    '--test-pred-file', 'predictions_bach_whole_256_patient602020_test.csv'
)
if ($PrepareOnly) {
    $trainArgs += '--prepare-only'
}
& $PythonExecutable @trainArgs
if ($LASTEXITCODE -ne 0) {
    throw "BACH 已知患者分组任务退出，代码 $LASTEXITCODE。请保留日志和断点。"
}
