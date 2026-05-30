#!/usr/bin/env bash

set -euo pipefail

MIN_PYTHON_MAJOR=3
MIN_PYTHON_MINOR=10
PYTHON_VERSION_FILE=".python-version"
TARGET_PYTHON_VERSION="${TARGET_PYTHON_VERSION:-}"
VENV_DIR=".venv"
REQUIREMENTS_FILE="requirements.txt"
ENV_FILE=".env"
ENV_EXAMPLE_FILE=".env.example"
API_KEY_PLACEHOLDER="your_nebius_api_key_here"

if [[ -z "$TARGET_PYTHON_VERSION" && -f "$PYTHON_VERSION_FILE" ]]; then
  TARGET_PYTHON_VERSION="$(sed -n '1p' "$PYTHON_VERSION_FILE" | tr -d '[:space:]')"
fi
TARGET_PYTHON_VERSION="${TARGET_PYTHON_VERSION:-3.13}"

log() {
  printf '[run_full_project] %s\n' "$1" >&2
}

fail() {
  printf '[run_full_project] ERROR: %s\n' "$1" >&2
  exit 1
}

version_is_compatible() {
  local python_bin="$1"

  "$python_bin" - <<PY
import sys
raise SystemExit(0 if sys.version_info >= (${MIN_PYTHON_MAJOR}, ${MIN_PYTHON_MINOR}) else 1)
PY
}

python_version() {
  "$1" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
PY
}

find_compatible_python() {
  local candidates=(
    "${PYTHON:-}"
    "python${TARGET_PYTHON_VERSION}"
    "python3.13"
    "python3.12"
    "python3.11"
    "python3.10"
    "python"
    "python3"
  )

  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null 2>&1; then
      if version_is_compatible "$candidate"; then
        command -v "$candidate"
        return 0
      fi
    fi
  done

  return 1
}

install_python_with_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    fail "No Python >= ${MIN_PYTHON_MAJOR}.${MIN_PYTHON_MINOR} found, and 'uv' is not installed. Install Python ${TARGET_PYTHON_VERSION}+ or install uv, then rerun this script."
  fi

  log "No compatible Python found. Installing Python ${TARGET_PYTHON_VERSION} with uv."
  uv python install "$TARGET_PYTHON_VERSION" >&2
  uv python find "$TARGET_PYTHON_VERSION"
}

check_runtime_env() {
  if [[ -n "${NEBIUS_API_KEY:-}" && "${NEBIUS_API_KEY}" != "$API_KEY_PLACEHOLDER" ]]; then
    log "Using NEBIUS_API_KEY from the current shell environment"
    return 0
  fi

  if [[ ! -f "$ENV_FILE" ]]; then
    if [[ -f "$ENV_EXAMPLE_FILE" ]]; then
      fail "Missing ${ENV_FILE}. Run 'cp ${ENV_EXAMPLE_FILE} ${ENV_FILE}', then set NEBIUS_API_KEY before starting the agent."
    fi
    fail "Missing ${ENV_FILE} and ${ENV_EXAMPLE_FILE}. Create ${ENV_FILE} with NEBIUS_API_KEY before starting the agent."
  fi

  if ! grep -Eq '^NEBIUS_API_KEY=.+' "$ENV_FILE"; then
    fail "${ENV_FILE} is missing NEBIUS_API_KEY."
  fi

  local key_line
  local key_value
  key_line="$(grep -E '^NEBIUS_API_KEY=' "$ENV_FILE" | tail -n 1)"
  key_value="${key_line#NEBIUS_API_KEY=}"
  key_value="${key_value%\"}"
  key_value="${key_value#\"}"
  key_value="${key_value%\'}"
  key_value="${key_value#\'}"

  if [[ -z "$key_value" || "$key_value" == "$API_KEY_PLACEHOLDER" ]]; then
    fail "${ENV_FILE} contains a placeholder NEBIUS_API_KEY. Replace it with a real Nebius Token Factory key."
  fi
}

if [[ ! -f "$REQUIREMENTS_FILE" ]]; then
  fail "Missing ${REQUIREMENTS_FILE}"
fi

PYTHON_BIN="$(find_compatible_python || true)"

if [[ -z "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(install_python_with_uv)"
fi

if ! version_is_compatible "$PYTHON_BIN"; then
  fail "Selected Python is not compatible: ${PYTHON_BIN}"
fi

log "Using Python ${PYTHON_BIN} ($(python_version "$PYTHON_BIN"))"

if [[ ! -d "$VENV_DIR" ]]; then
  log "Creating virtual environment at ${VENV_DIR}"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  log "Virtual environment already exists at ${VENV_DIR}"
fi

VENV_PYTHON="${VENV_DIR}/bin/python"
VENV_PIP="${VENV_DIR}/bin/pip"

if [[ ! -x "$VENV_PYTHON" ]]; then
  fail "Virtual environment Python not found at ${VENV_PYTHON}"
fi

if ! version_is_compatible "$VENV_PYTHON"; then
  log "Existing virtual environment uses Python $(python_version "$VENV_PYTHON"), which is too old. Recreating it."
  rm -rf "$VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

log "Virtual environment Python: $(python_version "$VENV_PYTHON")"

log "Upgrading pip, setuptools, and wheel"
"$VENV_PYTHON" -m pip install --upgrade pip setuptools wheel

log "Installing dependencies from ${REQUIREMENTS_FILE}"
"$VENV_PIP" install -r "$REQUIREMENTS_FILE"

log "Setup complete"
check_runtime_env

if [[ -s "main.py" ]]; then
  log "Starting CLI application"
  exec "$VENV_PYTHON" main.py "$@"
else
  log "main.py is missing or empty, so setup finished without starting the app."
fi
