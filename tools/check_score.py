#!/usr/bin/env python3
"""Fail if a mutation report's score is below a floor.

Used by CI to turn a measured mutation score into a gate. The floor is the
score the module has actually reached, so this catches a *regression* -- a
test deleted or weakened such that mutants start surviving again -- rather
than demanding an arbitrary target.

Usage:  check_score.py <report.json> <floor>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2

    report_path = Path(sys.argv[1])
    try:
        floor = float(sys.argv[2])
    except ValueError:
        print(f"floor must be a number, got {sys.argv[2]!r}", file=sys.stderr)
        return 2

    if not report_path.is_file():
        print(f"no mutation report at {report_path}", file=sys.stderr)
        return 2

    report = json.loads(report_path.read_text())
    score = float(report["score"])
    module = report.get("module", str(report_path))
    survived = report.get("survived", [])

    if score + 1e-9 < floor:
        print(f"FAIL {module}: mutation score {score:.1f}% is below the {floor:.1f}% floor.")
        print(f"      {len(survived)} mutant(s) survived:")
        for mutant in survived:
            print(f"        line {mutant['line']:>4}  {mutant['kind']:<12} {mutant['detail']}")
        print(
            "\n      A drop here means a test stopped noticing a change it used to catch.\n"
            "      Fix the suite rather than lowering the floor."
        )
        return 1

    print(f"OK   {module}: {score:.1f}% >= {floor:.1f}% ({len(survived)} survivor(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
