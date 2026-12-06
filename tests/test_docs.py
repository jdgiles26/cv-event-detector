"""The documentation is checked, not trusted.

Settings are the whole operator-facing surface of this service: there is no
config file and no flags beyond ``serve``, so a setting nobody wrote down is a
setting nobody can use. Documentation drifts silently, and the drift is only
ever noticed by the person who needed the missing line, so it is asserted here
instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cved.config import Settings

REPO = Path(__file__).resolve().parent.parent

#: Every document that describes configuration. A variable named in any of
#: them counts: they are written for different readers (operator, deployer,
#: agent) and none is expected to repeat the whole table.
DOCS = ("README_portable.md", "DEPLOYMENT.md", "AGENTS.md")


@pytest.fixture(scope="module")
def documentation() -> str:
    return "\n".join((REPO / name).read_text(encoding="utf-8") for name in DOCS)


def test_every_setting_is_documented(documentation: str) -> None:
    undocumented = sorted(
        f"CVED_{name.upper()}"
        for name in Settings.model_fields
        if f"CVED_{name.upper()}" not in documentation
    )
    assert not undocumented, "these settings exist but no document mentions them: " + ", ".join(
        undocumented
    )


#: Where a variable that is not a ``Settings`` field may legitimately be read:
#: compose files, the deployment scripts and the test harness all set some.
SOURCES = (
    "compose.portable.yaml",
    "compose.yaml",
    "Dockerfile.portable",
    "scripts",
    "tests",
    "cved",
)


def _readable_names() -> set[str]:
    """Every ``CVED_*`` name something in the repository actually reads."""
    names: set[str] = {f"CVED_{field.upper()}" for field in Settings.model_fields}
    for entry in SOURCES:
        target = REPO / entry
        if not target.exists():
            continue
        files = sorted(target.rglob("*")) if target.is_dir() else [target]
        for file in files:
            if not file.is_file() or file.suffix == ".md":
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            names.update(re.findall(r"\bCVED_[A-Z0-9_]+\b", text))
    return names


def test_no_document_invents_a_setting(documentation: str) -> None:
    """The other direction: a variable that was renamed or removed.

    A documented variable that nothing reads is worse than an undocumented
    one -- an operator sets it, nothing happens, and the service silently runs
    on the default.

    There is deliberately no allow-list here. A name that is not a ``Settings``
    field earns its place by being read somewhere in the repository (compose,
    the deploy scripts, the test harness); a hand-maintained exception list
    would rot in exactly the way this test exists to prevent.
    """
    mentioned = set(re.findall(r"\bCVED_[A-Z0-9_]+\b", documentation))
    invented = sorted(mentioned - _readable_names())
    assert not invented, (
        "documented, but nothing in the repository reads them "
        "(renamed or removed?): " + ", ".join(invented)
    )
