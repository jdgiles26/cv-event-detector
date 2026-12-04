#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Compatibility wrapper. The macOS bootstrap now lives in
# scripts/dev-macos.sh, which installs the portable requirements (no torch),
# fetches checksum-verified YOLOX weights (Apache-2.0, not the AGPL-3.0
# YOLOv8 asset this script used to download), reports which ONNX Runtime
# providers are available, and starts the service with the operator console.
#
# Every argument is passed straight through:
#
#   ./start_macos.sh                 # install, then serve on :8000
#   ./start_macos.sh --review        # also start Ollama and enable review
#   ./start_macos.sh --test          # install, then run the test suite
#   ./start_macos.sh --help

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cat >&2 <<'EOF'
note: start_macos.sh now delegates to scripts/dev-macos.sh.
      Use that directly; this wrapper will keep working.
EOF

exec "$REPO_ROOT/scripts/dev-macos.sh" "$@"
