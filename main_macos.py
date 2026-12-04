#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the previous macOS script.

The single-file macOS detector this module used to contain has been replaced by
the ``cved`` package, which runs the same pipeline on macOS (CoreML), Linux
(CPU or CUDA) and in a container, and which is covered by the test suite under
``tests/``. This file stays so that ``python main_macos.py`` and anything that
drives it keep working.

What changed, and what did not:

* The detector is YOLOX on ONNX Runtime instead of a YOLOv8 ``.onnx`` download.
  Weights are fetched on first use and checksum-verified, and YOLOX is
  Apache-2.0, so the project no longer depends on an AGPL-3.0 model.
* torch is no longer installed. ONNX Runtime's CoreML execution provider gives
  Apple Silicon acceleration without a ~2 GB dependency.
* The legacy environment variables are still read: ``PORT``, ``OUTPUT_FOLDER``,
  ``CLIP_CACHE_PRE_EV_TIME``, ``CLIP_CACHE_POST_EV_TIME``, ``VLM_MODEL``,
  ``OPENAI_BASE_URL`` and ``OPENAI_API_KEY`` all map onto the current settings.
  ``CVED_*`` names take precedence where both are set.
* The default port is 8000, which is what ``start_macos.sh`` always printed and
  what the container and exe.dev deployments use. Set ``PORT=8080`` for the old
  value.

The supported entry points are ``cved serve`` (service plus operator console)
and ``cved process <video>`` (one file, no server). ``./scripts/dev-macos.sh``
installs everything and starts the service.
"""

from __future__ import annotations

import os
import sys

BANNER = """\
============================================================
  CV Event Detector — macOS
============================================================
  main_macos.py is now a thin wrapper. The equivalent
  commands are:

      cved serve                     # this, directly
      cved process video.mp4 --json  # one file, no server
      ./scripts/dev-macos.sh         # install, then serve

  Legacy environment variables (PORT, OUTPUT_FOLDER,
  CLIP_CACHE_PRE_EV_TIME, CLIP_CACHE_POST_EV_TIME, VLM_MODEL,
  OPENAI_BASE_URL) are still read.
============================================================
"""


def main() -> int:
    try:
        from cved.main import main as cved_main
    except ModuleNotFoundError:
        sys.stderr.write(
            "error: the 'cved' package is not installed in this interpreter.\n"
            "\n"
            "Install it with:\n"
            "    ./scripts/dev-macos.sh --no-serve\n"
            "or, by hand:\n"
            "    python3 -m venv .venv && source .venv/bin/activate\n"
            "    pip install -r requirements-portable.txt\n"
            "    pip install -e .\n"
        )
        return 1

    sys.stderr.write(BANNER)

    # The previous script bound 0.0.0.0 so the UI was reachable from another
    # device on the LAN. Keep that, but let an explicit setting win.
    os.environ.setdefault("CVED_HOST", "0.0.0.0")
    # Human-readable logs: this path is run interactively from a terminal.
    os.environ.setdefault("CVED_LOG_JSON", "false")

    # Anything after the script name is passed through, so
    # `python main_macos.py --port 9000` and `python main_macos.py process a.mp4`
    # both work.
    argv = sys.argv[1:] or ["serve"]
    return cved_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
