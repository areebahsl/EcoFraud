#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME="EcoFraud"
PYTHON_MIN_MAJOR=3
PYTHON_MIN_MINOR=9
OLLAMA_MODEL="${OLLAMA_MODEL:-llama3.2}"
APP_FILE="streamlit_app.py"
VENV_DIR=".venv"
PORT="${PORT:-8501}"

log() {
  printf "\033[1;36m[%s]\033[0m %s\n" "$PROJECT_NAME" "$1"
}

warn() {
  printf "\033[1;33m[%s warning]\033[0m %s\n" "$PROJECT_NAME" "$1"
}

fail() {
  printf "\033[1;31m[%s error]\033[0m %s\n" "$PROJECT_NAME" "$1" >&2
  exit 1
}

command_exists() {
  command -v "$1" >/dev/null 2>&1
}

detect_os() {
  case "$(uname -s)" in
    Darwin) echo "macos" ;;
    Linux) echo "linux" ;;
    *) echo "unsupported" ;;
  esac
}

python_is_usable() {
  local py="$1"
  "$py" - "$PYTHON_MIN_MAJOR" "$PYTHON_MIN_MINOR" <<'PY' >/dev/null 2>&1
import sys
major = int(sys.argv[1])
minor = int(sys.argv[2])
raise SystemExit(0 if sys.version_info >= (major, minor) else 1)
PY
}

find_python() {
  for candidate in python3 python; do
    if command_exists "$candidate" && python_is_usable "$candidate"; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

ensure_homebrew() {
  if command_exists brew; then
    return 0
  fi

  log "Homebrew not found. Installing Homebrew so Python/Ollama can be installed."
  if ! command_exists curl; then
    fail "curl is required to install Homebrew. Install curl, then rerun this script."
  fi

  NONINTERACTIVE=1 /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

  if [ -x /opt/homebrew/bin/brew ]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
  elif [ -x /usr/local/bin/brew ]; then
    eval "$(/usr/local/bin/brew shellenv)"
  fi

  command_exists brew || fail "Homebrew installation finished, but brew is still not on PATH. Restart Terminal and rerun this script."
}

install_python_macos() {
  ensure_homebrew
  log "Installing Python with Homebrew."
  brew install python
}

install_python_linux() {
  log "Installing Python with the system package manager."
  if command_exists apt-get; then
    sudo apt-get update
    sudo apt-get install -y python3 python3-venv python3-pip curl
  elif command_exists dnf; then
    sudo dnf install -y python3 python3-pip curl
  elif command_exists yum; then
    sudo yum install -y python3 python3-pip curl
  elif command_exists pacman; then
    sudo pacman -Sy --noconfirm python python-pip curl
  elif command_exists zypper; then
    sudo zypper install -y python3 python3-pip curl
  else
    fail "No supported package manager found. Install Python ${PYTHON_MIN_MAJOR}.${PYTHON_MIN_MINOR}+ manually, then rerun this script."
  fi
}

ensure_python() {
  local os_name="$1"
  if PYTHON_BIN="$(find_python)"; then
    log "Using Python: $PYTHON_BIN"
    return 0
  fi

  log "Python ${PYTHON_MIN_MAJOR}.${PYTHON_MIN_MINOR}+ not found."
  case "$os_name" in
    macos) install_python_macos ;;
    linux) install_python_linux ;;
    *) fail "Unsupported OS. This bootstrap script supports macOS and Linux." ;;
  esac

  PYTHON_BIN="$(find_python)" || fail "Python installation did not produce a usable python3 command."
  log "Using Python: $PYTHON_BIN"
}

ensure_project_files() {
  [ -f "$APP_FILE" ] || fail "$APP_FILE not found. Run this script from the EcoFraud project directory."
  [ -f "LLM_NATIVE_KDD_READY_COMPLETE.py" ] || fail "LLM_NATIVE_KDD_READY_COMPLETE.py not found."
  [ -f "requirements.txt" ] || fail "requirements.txt not found."

  if [ ! -f "ieee-fraud-detection/train_transaction.csv" ]; then
    fail "Dataset file ieee-fraud-detection/train_transaction.csv is missing. Put the IEEE-CIS CSV files in ieee-fraud-detection/, then rerun."
  fi
}

create_venv_and_install_deps() {
  if [ ! -d "$VENV_DIR" ]; then
    log "Creating Python virtual environment in $VENV_DIR."
    "$PYTHON_BIN" -m venv "$VENV_DIR" || {
      warn "venv creation failed. Trying to install venv support."
      if [ "$OS_NAME" = "linux" ] && command_exists apt-get; then
        sudo apt-get update
        sudo apt-get install -y python3-venv
      fi
      "$PYTHON_BIN" -m venv "$VENV_DIR"
    }
  fi

  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  log "Installing/updating Python dependencies."
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install -r requirements.txt
}

ollama_api_ready() {
  curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1
}

install_ollama_macos() {
  ensure_homebrew
  log "Installing Ollama with Homebrew."
  brew install ollama
}

install_ollama_linux() {
  log "Installing Ollama using the official installer."
  command_exists curl || fail "curl is required to install Ollama."
  curl -fsSL https://ollama.com/install.sh | sh
}

ensure_ollama_installed() {
  if command_exists ollama; then
    log "Ollama is installed: $(command -v ollama)"
    return 0
  fi

  case "$OS_NAME" in
    macos) install_ollama_macos ;;
    linux) install_ollama_linux ;;
    *) fail "Unsupported OS for automatic Ollama installation. On Windows, run bootstrap_and_run.bat or bootstrap_and_run.ps1." ;;
  esac

  command_exists ollama || fail "Ollama installation finished, but ollama is not on PATH. Restart Terminal and rerun this script."
}

start_ollama() {
  if ollama_api_ready; then
    log "Ollama service is already running."
    return 0
  fi

  log "Starting Ollama service."
  if [ "$OS_NAME" = "macos" ]; then
    if command_exists brew; then
      brew services start ollama >/dev/null 2>&1 || true
    fi
    if ! ollama_api_ready; then
      nohup ollama serve > .ollama-server.log 2>&1 &
    fi
  elif [ "$OS_NAME" = "linux" ]; then
    if command_exists systemctl; then
      sudo systemctl start ollama >/dev/null 2>&1 || true
    fi
    if ! ollama_api_ready; then
      nohup ollama serve > .ollama-server.log 2>&1 &
    fi
  fi

  log "Waiting for Ollama API."
  for _ in $(seq 1 60); do
    if ollama_api_ready; then
      log "Ollama is running."
      return 0
    fi
    sleep 1
  done

  fail "Ollama did not start. Check .ollama-server.log or run 'ollama serve' manually, then rerun this script."
}

ensure_ollama_model() {
  if ollama list 2>/dev/null | awk 'NR > 1 {print $1}' | grep -Fq "$OLLAMA_MODEL"; then
    log "Ollama model $OLLAMA_MODEL is already available."
    return 0
  fi

  log "Pulling Ollama model $OLLAMA_MODEL. This can take several minutes."
  ollama pull "$OLLAMA_MODEL"
}

launch_app() {
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  log "Launching Streamlit on http://localhost:${PORT}"
  python -m streamlit run "$APP_FILE" --server.address localhost --server.port "$PORT"
}

main() {
  cd "$(dirname "$0")"
  OS_NAME="$(detect_os)"
  [ "$OS_NAME" != "unsupported" ] || fail "Unsupported OS. Use this script on macOS/Linux. On Windows, run bootstrap_and_run.bat or bootstrap_and_run.ps1."

  ensure_project_files
  ensure_python "$OS_NAME"
  create_venv_and_install_deps
  ensure_ollama_installed
  start_ollama
  ensure_ollama_model
  launch_app
}

main "$@"
