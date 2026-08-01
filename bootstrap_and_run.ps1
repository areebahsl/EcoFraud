$ErrorActionPreference = "Stop"

$ProjectName = "EcoFraud"
$PythonMinMajor = 3
$PythonMinMinor = 9
$OllamaModel = if ($env:OLLAMA_MODEL) { $env:OLLAMA_MODEL } else { "llama3.2" }
$AppFile = "streamlit_app.py"
$VenvDir = ".venv"
$Port = if ($env:PORT) { $env:PORT } else { "8501" }

function Write-Step {
    param([string]$Message)
    Write-Host "[$ProjectName] $Message" -ForegroundColor Cyan
}

function Write-Warn {
    param([string]$Message)
    Write-Host "[$ProjectName warning] $Message" -ForegroundColor Yellow
}

function Stop-WithError {
    param([string]$Message)
    Write-Host "[$ProjectName error] $Message" -ForegroundColor Red
    exit 1
}

function Test-Command {
    param([string]$Command)
    return [bool](Get-Command $Command -ErrorAction SilentlyContinue)
}

function Test-PythonVersion {
    param([string]$PythonCommand)
    try {
        $code = @"
import sys
raise SystemExit(0 if sys.version_info >= ($PythonMinMajor, $PythonMinMinor) else 1)
"@
        & $PythonCommand -c $code | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Find-Python {
    $candidates = @("py", "python", "python3")
    foreach ($candidate in $candidates) {
        if (-not (Test-Command $candidate)) {
            continue
        }

        if ($candidate -eq "py") {
            try {
                $code = @"
import sys
raise SystemExit(0 if sys.version_info >= ($PythonMinMajor, $PythonMinMinor) else 1)
"@
                & py -3 -c $code | Out-Null
                if ($LASTEXITCODE -eq 0) {
                    return "py -3"
                }
            } catch {}
        } elseif (Test-PythonVersion $candidate) {
            return $candidate
        }
    }
    return $null
}

function Invoke-Python {
    param(
        [string]$PythonCommand,
        [string[]]$Arguments
    )
    if ($PythonCommand -eq "py -3") {
        & py -3 @Arguments
    } else {
        & $PythonCommand @Arguments
    }
}

function Ensure-Winget {
    if (-not (Test-Command "winget")) {
        Stop-WithError "winget is required for automatic Windows setup. Install App Installer from Microsoft Store, then rerun this script."
    }
}

function Install-Python {
    Ensure-Winget
    Write-Step "Installing Python with winget."
    winget install --id Python.Python.3.12 --exact --source winget --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
}

function Ensure-Python {
    $script:PythonCommand = Find-Python
    if ($script:PythonCommand) {
        Write-Step "Using Python: $script:PythonCommand"
        return
    }

    Write-Step "Python $PythonMinMajor.$PythonMinMinor+ not found."
    Install-Python

    $script:PythonCommand = Find-Python
    if (-not $script:PythonCommand) {
        Stop-WithError "Python installation finished, but Python is still unavailable. Restart Terminal and rerun this script."
    }
    Write-Step "Using Python: $script:PythonCommand"
}

function Ensure-ProjectFiles {
    if (-not (Test-Path $AppFile)) {
        Stop-WithError "$AppFile not found. Run this script from the EcoFraud project directory."
    }
    if (-not (Test-Path "LLM_NATIVE_KDD_READY_COMPLETE.py")) {
        Stop-WithError "LLM_NATIVE_KDD_READY_COMPLETE.py not found."
    }
    if (-not (Test-Path "requirements.txt")) {
        Stop-WithError "requirements.txt not found."
    }
    if (-not (Test-Path "ieee-fraud-detection\train_transaction.csv")) {
        Stop-WithError "Dataset file ieee-fraud-detection\train_transaction.csv is missing. Put the IEEE-CIS CSV files in ieee-fraud-detection\, then rerun."
    }
}

function Create-VenvAndInstallDeps {
    if (-not (Test-Path $VenvDir)) {
        Write-Step "Creating Python virtual environment in $VenvDir."
        Invoke-Python $script:PythonCommand @("-m", "venv", $VenvDir)
    }

    $venvPython = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path $venvPython)) {
        Stop-WithError "Virtual environment Python not found at $venvPython."
    }

    Write-Step "Installing/updating Python dependencies."
    & $venvPython -m pip install --upgrade pip setuptools wheel
    & $venvPython -m pip install -r requirements.txt
}

function Test-OllamaApi {
    try {
        Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Ensure-OllamaInstalled {
    if (Test-Command "ollama") {
        Write-Step "Ollama is installed."
        return
    }

    Ensure-Winget
    Write-Step "Installing Ollama with winget."
    winget install --id Ollama.Ollama --exact --source winget --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

    if (-not (Test-Command "ollama")) {
        Stop-WithError "Ollama installation finished, but ollama is still unavailable. Restart Terminal and rerun this script."
    }
}

function Start-Ollama {
    if (Test-OllamaApi) {
        Write-Step "Ollama service is already running."
        return
    }

    Write-Step "Starting Ollama service."
    $ollamaPath = (Get-Command ollama).Source
    Start-Process -FilePath $ollamaPath -ArgumentList "serve" -WindowStyle Hidden

    Write-Step "Waiting for Ollama API."
    for ($i = 0; $i -lt 60; $i++) {
        if (Test-OllamaApi) {
            Write-Step "Ollama is running."
            return
        }
        Start-Sleep -Seconds 1
    }

    Stop-WithError "Ollama did not start. Check .ollama-server.log / .ollama-server.err.log or run 'ollama serve' manually, then rerun this script."
}

function Ensure-OllamaModel {
    $models = ""
    try {
        $models = (& ollama list | Out-String)
    } catch {}

    if ($models -match [regex]::Escape($OllamaModel)) {
        Write-Step "Ollama model $OllamaModel is already available."
        return
    }

    Write-Step "Pulling Ollama model $OllamaModel. This can take several minutes."
    ollama pull $OllamaModel
}

function Launch-App {
    $venvPython = Join-Path $VenvDir "Scripts\python.exe"
    Write-Step "Launching Streamlit on http://localhost:$Port"
    & $venvPython -m streamlit run $AppFile --server.address localhost --server.port $Port
}

function Main {
    Set-Location $PSScriptRoot
    Ensure-ProjectFiles
    Ensure-Python
    Create-VenvAndInstallDeps
    Ensure-OllamaInstalled
    Start-Ollama
    Ensure-OllamaModel
    Launch-App
}

Main
