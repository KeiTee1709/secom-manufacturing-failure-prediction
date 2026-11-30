$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$LogDirectory = Join-Path $ProjectRoot "logs"
$LogFile = Join-Path $LogDirectory "validation.log"
$PythonPath = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonPath)) {
    $PythonPath = (Get-Command python).Source
}

New-Item `
    -ItemType Directory `
    -Path $LogDirectory `
    -Force |
    Out-Null
Set-Location $ProjectRoot
"SECOM validation workflow started" |
    Set-Content $LogFile
"Project root: $ProjectRoot" |
    Add-Content $LogFile
"Start time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
    Add-Content $LogFile
"Python executable: $PythonPath" |
    Add-Content $LogFile

try {
    Write-Host "Running tests..."
    & $PythonPath -m pytest -v 2>&1 |
        Tee-Object `
            -FilePath $LogFile `
            -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Tests failed with exit code $LASTEXITCODE"
    }
    Write-Host "Running inference smoke test..."
    & $PythonPath -m src.inference 2>&1 |
        Tee-Object `
            -FilePath $LogFile `
            -Append
    $BatchInputPath = Join-Path `
    $ProjectRoot `
    "data\sample\batch_input_10.csv"
    $BatchSummaryPath = Join-Path `
    $ProjectRoot `
    "results\batch_summary.json"
    $BatchOutputPath = Join-Path `
        $ProjectRoot `
        "results\batch_predictions_10.csv"
    Write-Host "Running batch inference smoke test..."
    & $PythonPath `
        -m src.batch_inference `
        --input $BatchInputPath `
        --output $BatchOutputPath `
        --summary-output $BatchSummaryPath `
        --batch-id "validation_batch_001" `
        2>&1 |
        Tee-Object `
            -FilePath $LogFile `
            -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Batch inference failed with " + "exit code $LASTEXITCODE"
    }
    if (-not (Test-Path $BatchOutputPath)) {
        throw "Batch prediction output file " + "was not created"
    }
    if (-not (Test-Path $BatchSummaryPath)) {
        throw "Batch monitoring summary " + "was not created"
    }
    $BatchSummary = Get-Content `
        $BatchSummaryPath `
        -Raw |
        ConvertFrom-Json
    if ($BatchSummary.status -ne "success") {
        throw "Batch monitoring status is not success"
    }
    if ($BatchSummary.batch_id -ne "validation_batch_001") {
        throw "Unexpected batch ID: " + $BatchSummary.batch_id
    }
    if ($BatchSummary.model_version -ne "v1") {
        throw "Unexpected model version: " + $BatchSummary.model_version
    }
    if ($BatchSummary.input_samples -ne 10) {
        throw "Unexpected batch input count: " + $BatchSummary.input_samples
    }
    if ($BatchSummary.predicted_failures -ne 3) {
        throw "Unexpected predicted failure count: " + $BatchSummary.predicted_failures
    }
    if (
        [math]::Abs(
            $BatchSummary.inspection_rate - 0.3
        ) -gt 0.000001
    ) {
        throw "Unexpected inspection rate: " + $BatchSummary.inspection_rate
    }
    if (
        $BatchSummary.mean_failure_probability -lt 0 `
        -or
        $BatchSummary.mean_failure_probability -gt 1
    ) {
        throw "Mean failure probability is outside [0, 1]: " + $BatchSummary.mean_failure_probability
    }
    if (
        $BatchSummary.p95_failure_probability -lt 0 `
        -or
        $BatchSummary.p95_failure_probability -gt 1
    ) {
        throw "P95 failure probability is outside [0, 1]: " + $BatchSummary.p95_failure_probability
    }
    if ($BatchSummary.runtime_seconds -lt 0) {
        throw "Runtime must not be negative: " + $BatchSummary.runtime_seconds
    }
    Write-Host "Monitoring summary validation passed."
    "End time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
        Add-Content $LogFile
    "Validation workflow completed successfully." |
        Tee-Object `
            -FilePath $LogFile `
            -Append
    exit 0
}

catch {
    $ErrorMessage = $_.Exception.Message
    "Validation workflow failed: $ErrorMessage" |
        Tee-Object `
            -FilePath $LogFile `
            -Append
    "Failure time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
        Add-Content $LogFile
    exit 1
}

