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
    $BatchOutputPath = Join-Path `
        $ProjectRoot `
        "results\batch_predictions_10.csv"
    Write-Host "Running batch inference smoke test..."
    & $PythonPath `
        -m src.batch_inference `
        --input $BatchInputPath `
        --output $BatchOutputPath `
        2>&1 |
        Tee-Object `
            -FilePath $LogFile `
            -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Batch inference failed with "
            + "exit code $LASTEXITCODE"
    }
    if (-not (Test-Path $BatchOutputPath)) {
        throw "Batch inference output file "
            + "was not created"
        }
    if ($LASTEXITCODE -ne 0) {
        throw "Inference failed with exit code $LASTEXITCODE"
    }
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

