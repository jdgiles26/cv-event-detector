#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# macOS development bootstrap for the CV Event Detector.
#
# Creates the virtual environment, installs the portable requirements, fetches
# checksum-verified detector weights, optionally brings up a local Ollama with a
# vision model, and starts the service with the operator console.
#
# Everything is idempotent: re-running it is the normal way to pick up a
# dependency change.
#
#   ./scripts/dev-macos.sh                 # install, then serve on :8000
#   ./scripts/dev-macos.sh --review        # also start Ollama and enable review
#   ./scripts/dev-macos.sh --no-serve      # install only
#   ./scripts/dev-macos.sh --test          # install, then run the test suite
#   ./scripts/dev-macos.sh --port 8800 --detector yolox-tiny
#
# On Apple Silicon, onnxruntime's CoreML execution provider is used
# automatically; nothing here installs torch or CUDA.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV="${CVED_VENV:-$REPO_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-}"
PORT="${CVED_PORT:-8000}"
DETECTOR="${CVED_DETECTOR:-yolox-nano}"
VISION_MODEL="${CVED_LLM_VISION_MODEL:-qwen2.5vl:3b}"
WANT_REVIEW=0
WANT_SERVE=1
WANT_TEST=0

# ------------------------------------------------------------------- arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --review)     WANT_REVIEW=1; shift ;;
    --no-serve)   WANT_SERVE=0; shift ;;
    --test)       WANT_TEST=1; WANT_SERVE=0; shift ;;
    --port)       PORT="${2:?--port needs a value}"; shift 2 ;;
    --detector)   DETECTOR="${2:?--detector needs a value}"; shift 2 ;;
    --model)      VISION_MODEL="${2:?--model needs a value}"; shift 2 ;;
    -h|--help)    sed -n '3,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)            echo "error: unknown option: $1" >&2; exit 2 ;;
  esac
done

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# ----------------------------------------------------------------- environment
if [[ "$(uname -s)" != "Darwin" ]]; then
  warn "this script targets macOS; on Linux it still works but installs the same CPU wheels"
fi

if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PYTHON_BIN="$candidate"; break; fi
  done
fi
[[ -n "$PYTHON_BIN" ]] || die "no python3 found. Install it with: brew install python@3.12"

# The project needs 3.10+; onnxruntime publishes macOS arm64 wheels for 3.10-3.13.
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)'; then
  die "$PYTHON_BIN is $("$PYTHON_BIN" -V); 3.10 or newer is required"
fi
say "Using $("$PYTHON_BIN" -V) at $(command -v "$PYTHON_BIN")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  warn "ffmpeg is not installed, so clips stay in the mp4v codec and will not play in a browser."
  warn "Install it with: brew install ffmpeg"
fi

# ------------------------------------------------------------------ virtualenv
if [[ ! -x "$VENV/bin/python" ]]; then
  say "Creating virtual environment at $VENV"
  "$PYTHON_BIN" -m venv "$VENV"
fi

say "Installing dependencies"
"$VENV/bin/python" -m pip install --quiet --upgrade pip setuptools wheel
"$VENV/bin/python" -m pip install --quiet -r requirements-portable.txt
"$VENV/bin/python" -m pip install --quiet -r requirements-dev.txt
"$VENV/bin/python" -m pip install --quiet --no-deps --no-build-isolation -e .

# --------------------------------------------------------------------- weights
say "Fetching detector weights ($DETECTOR)"
CVED_DETECTOR="$DETECTOR" "$VENV/bin/cved" weights pull "$DETECTOR"

PROVIDERS="$("$VENV/bin/python" - <<'PY'
try:
    import onnxruntime
    print(", ".join(onnxruntime.get_available_providers()))
except Exception as exc:  # pragma: no cover - diagnostics only
    print(f"unavailable ({exc})")
PY
)"
say "ONNX Runtime providers: $PROVIDERS"
case "$PROVIDERS" in
  *CoreML*) say "CoreML is available; detection will use the Apple Neural Engine / GPU." ;;
  *)        warn "CoreML provider not present; detection falls back to CPU." ;;
esac

# ---------------------------------------------------------------------- Ollama
if [[ "$WANT_REVIEW" -eq 1 ]]; then
  if ! command -v ollama >/dev/null 2>&1; then
    die "ollama is not installed. Install it with: brew install ollama"
  fi
  if ! curl -fsS --max-time 3 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
    say "Starting Ollama in the background (logs: $REPO_ROOT/output/ollama.log)"
    mkdir -p "$REPO_ROOT/output"
    nohup ollama serve >>"$REPO_ROOT/output/ollama.log" 2>&1 &
    for _ in $(seq 1 30); do
      curl -fsS --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break
      sleep 1
    done
    curl -fsS --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1 \
      || die "Ollama did not come up; see $REPO_ROOT/output/ollama.log"
  fi
  say "Ollama is serving on 127.0.0.1:11434"

  if ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$VISION_MODEL"; then
    say "Vision model $VISION_MODEL is already present"
  else
    say "Pulling $VISION_MODEL (one-time download, several GB)"
    ollama pull "$VISION_MODEL"
  fi

  export CVED_REVIEW_ENABLED=true
  export CVED_LLM_BASE_URL="${CVED_LLM_BASE_URL:-http://127.0.0.1:11434/v1}"
  export CVED_LLM_VISION_MODEL="$VISION_MODEL"
  say "Review enabled against $CVED_LLM_BASE_URL ($VISION_MODEL)"
fi

# ------------------------------------------------------------------------ test
if [[ "$WANT_TEST" -eq 1 ]]; then
  say "Running the test suite"
  exec "$VENV/bin/python" -m pytest -q
fi

# ----------------------------------------------------------------------- serve
if [[ "$WANT_SERVE" -eq 0 ]]; then
  cat <<EOF

Ready. Activate the environment and run the service with:

  source $VENV/bin/activate
  cved serve --port $PORT

Or process a file without a server:

  $VENV/bin/cved process /path/to/video.mp4 --json

EOF
  exit 0
fi

export CVED_DETECTOR="$DETECTOR"
export CVED_PORT="$PORT"
export CVED_HOST="${CVED_HOST:-127.0.0.1}"
export CVED_LOG_JSON="${CVED_LOG_JSON:-false}"

say "Operator console: http://127.0.0.1:$PORT/   (API docs at /docs)"
exec "$VENV/bin/cved" serve --port "$PORT" --detector "$DETECTOR"
