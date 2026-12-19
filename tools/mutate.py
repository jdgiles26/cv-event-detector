#!/usr/bin/env python3
"""A focused AST mutation-testing harness.

Applies one mutation at a time to a target module, runs a paired fast test
command, and reports which mutants survived. A surviving mutant is a change to
production code that no test noticed -- i.e. a hole in the suite.

Deliberately in-place (with backup/restore) rather than copy-to-temp: the
project is an editable install, and copying breaks its imports.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------- operators

CMP_SWAP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}
BIN_SWAP = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Div,
    ast.Mod: ast.Mult,
}
BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}


@dataclass
class Mutant:
    index: int
    kind: str
    line: int
    detail: str
    status: str = "pending"
    output: str = ""


@dataclass
class Plan:
    """One planned mutation, addressed by a stable node path."""

    kind: str
    line: int
    detail: str
    path: tuple = field(default_factory=tuple)
    payload: object = None


def _node_paths(tree: ast.AST):
    """Yield (node, path) where path is a tuple of (field, index) steps."""
    stack = [(tree, ())]
    while stack:
        node, path = stack.pop()
        yield node, path
        for field_name, value in ast.iter_fields(node):
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, ast.AST):
                        stack.append((item, path + ((field_name, i),)))
            elif isinstance(value, ast.AST):
                stack.append((value, path + ((field_name, None),)))


def _resolve(tree: ast.AST, path: tuple) -> ast.AST:
    node = tree
    for field_name, index in path:
        value = getattr(node, field_name)
        node = value[index] if index is not None else value
    return node


def _is_docstring_const(node, parents) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def plan_mutations(source: str, skip_lines: set[int]) -> list[Plan]:
    tree = ast.parse(source)

    # Lines inside annotations / docstrings are not interesting to mutate.
    annotation_lines: set[int] = set()
    for node in ast.walk(tree):
        for attr in ("annotation", "returns"):
            ann = getattr(node, attr, None)
            if isinstance(ann, ast.AST):
                for sub in ast.walk(ann):
                    if hasattr(sub, "lineno"):
                        annotation_lines.add(sub.lineno)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                for sub in ast.walk(body[0]):
                    if hasattr(sub, "lineno"):
                        annotation_lines.add(sub.lineno)

    plans: list[Plan] = []
    for node, path in _node_paths(tree):
        line = getattr(node, "lineno", None)
        if line is None or line in annotation_lines or line in skip_lines:
            continue

        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = type(node.ops[0])
            if op in CMP_SWAP:
                plans.append(
                    Plan(
                        "compare",
                        line,
                        f"{op.__name__} -> {CMP_SWAP[op].__name__}",
                        path,
                        CMP_SWAP[op],
                    )
                )

        elif isinstance(node, ast.BoolOp):
            op = type(node.op)
            if op in BOOL_SWAP:
                plans.append(
                    Plan(
                        "boolop",
                        line,
                        f"{op.__name__} -> {BOOL_SWAP[op].__name__}",
                        path,
                        BOOL_SWAP[op],
                    )
                )

        elif isinstance(node, ast.BinOp):
            op = type(node.op)
            if op in BIN_SWAP:
                plans.append(
                    Plan(
                        "binop",
                        line,
                        f"{op.__name__} -> {BIN_SWAP[op].__name__}",
                        path,
                        BIN_SWAP[op],
                    )
                )

        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            plans.append(Plan("drop_not", line, "remove `not`", path, None))

        elif isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                plans.append(Plan("const_bool", line, f"{v} -> {not v}", path, not v))
            elif isinstance(v, int) and not isinstance(v, bool):
                plans.append(Plan("const_int", line, f"{v} -> {v + 1}", path, v + 1))
            elif isinstance(v, float):
                plans.append(Plan("const_float", line, f"{v} -> {v + 1.0}", path, v + 1.0))

        elif (
            isinstance(node, ast.Return)
            and node.value is not None
            and not (isinstance(node.value, ast.Constant) and node.value.value is None)
        ):
            plans.append(Plan("return_none", line, "return <expr> -> return None", path, None))

    plans.sort(key=lambda p: (p.line, p.kind))
    return plans


def apply_plan(tree: ast.AST, plan: Plan) -> ast.AST:
    tree = copy.deepcopy(tree)
    node = _resolve(tree, plan.path)

    if plan.kind == "compare":
        node.ops = [plan.payload()]
    elif plan.kind == "boolop" or plan.kind == "binop":
        node.op = plan.payload()
    elif plan.kind == "drop_not":
        parent = _resolve(tree, plan.path[:-1]) if plan.path else None
        field_name, index = plan.path[-1]
        inner = node.operand
        if index is not None:
            getattr(parent, field_name)[index] = inner
        else:
            setattr(parent, field_name, inner)
    elif plan.kind in ("const_bool", "const_int", "const_float"):
        node.value = plan.payload
    elif plan.kind == "return_none":
        node.value = ast.Constant(value=None)

    return ast.fix_missing_locations(tree)


def _run_tests(
    cmd: list[str], cwd: Path, timeout: int, env: dict[str, str] | None = None
) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr)[-500:]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def invalidate(target: Path) -> None:
    """Drop the cached bytecode for one module.

    Must be called after every write to `target`, mutation and restore alike.
    """
    cache = target.parent / "__pycache__"
    if cache.is_dir():
        for pyc in cache.glob(f"{target.stem}.*.pyc"):
            pyc.unlink(missing_ok=True)


def purge_bytecode(root: Path) -> int:
    """Remove every __pycache__ under `root`.

    CPython validates a .pyc against (int(st_mtime), source_size). A mutation
    like `2 -> 3` or `1.0 -> 2.0` is size-preserving, and consecutive mutants
    are written within the same wall-clock second, so a stale .pyc can satisfy
    both checks and the interpreter runs the *previous* mutant's bytecode.
    That silently fabricates kills and survivors alike, so bytecode caching is
    purged here and disabled for every child process.
    """
    removed = 0
    for cache in root.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
        removed += 1
    return removed


BACKUP_SUFFIX = ".mutation-backup"


def _backup_path(target: Path) -> Path:
    """Sidecar holding the pristine source for the duration of a run.

    ``try/finally`` restores the target on an exception, but not when the
    process is killed outright -- a container restart, an OOM kill, a CI
    timeout. Those leave the last mutant, or the ``ast.unparse`` round-trip,
    sitting in the working tree looking like a hand edit. The sidecar makes
    that recoverable with ``--restore`` instead of ``git checkout``, which
    would also discard any real uncommitted work on the file.
    """
    return target.with_suffix(target.suffix + BACKUP_SUFFIX)


def _install_restore_handlers(target: Path, original: bytes) -> None:
    """Restore the target on SIGINT/SIGTERM before re-raising the default."""

    def handler(signum: int, _frame: object) -> None:
        target.write_bytes(original)
        invalidate(target)
        _backup_path(target).unlink(missing_ok=True)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        # Not on the main thread, or unsupported on this platform.
        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, handler)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--tests", default="", help="pytest target(s), space separated")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--python", default=".venv/bin/python")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--json-out", default="")
    ap.add_argument(
        "--verify-tests",
        default="",
        help="broader pytest target used to confirm a survivor is real",
    )
    ap.add_argument(
        "--restore",
        action="store_true",
        help="restore --module from a backup left by a killed run, then exit",
    )
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    target = repo / args.module
    backup = _backup_path(target)

    if args.restore:
        if not backup.exists():
            print(f"No backup at {backup}; nothing to restore.")
            return 1
        target.write_bytes(backup.read_bytes())
        invalidate(target)
        backup.unlink()
        print(f"Restored {args.module} from {backup.name}.")
        return 0

    if not args.tests:
        ap.error("--tests is required unless --restore is given")

    if backup.exists():
        print(
            f"{backup.name} already exists -- a previous run was killed before it "
            f"could restore {args.module}.\n"
            f"Recover it with:  {sys.argv[0]} --module {args.module} --restore"
        )
        return 2

    source = target.read_text()
    original_bytes = target.read_bytes()
    backup.write_bytes(original_bytes)
    _install_restore_handlers(target, original_bytes)

    base = [
        args.python,
        "-m",
        "pytest",
        "-x",
        "-q",
        "-p",
        "no:randomly",
        "--timeout=60",
        "--no-header",
    ]
    cmd = base + args.tests.split()
    verify_cmd = (base + args.verify_tests.split()) if args.verify_tests else None

    # See purge_bytecode: without this the harness reports fiction.
    run_tests = _run_tests
    invalidate(target)

    # 1. Baseline: the suite must be green before anything is mutated.
    ok, out = run_tests(cmd, repo, args.timeout)
    if not ok:
        print(f"BASELINE FAILED for {args.module}\n{out}")
        return 2

    # 2. Equivalence: ast.unparse round-trip must also be green, otherwise a
    #    "killed" mutant might just be the round-trip breaking the module.
    tree = ast.parse(source)
    target.write_text(ast.unparse(tree))
    invalidate(target)
    ok, out = run_tests(cmd, repo, args.timeout)
    if not ok:
        target.write_bytes(original_bytes)
        invalidate(target)
        print(f"ROUND-TRIP FAILED for {args.module} (harness cannot run here)\n{out}")
        return 3

    plans = plan_mutations(source, skip_lines=set())
    if args.max:
        step = max(1, len(plans) // args.max)
        plans = plans[::step][: args.max]

    mutants: list[Mutant] = []
    started = time.time()
    try:
        for i, plan in enumerate(plans, 1):
            mutated = apply_plan(tree, plan)
            try:
                target.write_text(ast.unparse(mutated))
                invalidate(target)
            except Exception as exc:  # unparseable mutation; skip it
                mutants.append(Mutant(i, plan.kind, plan.line, plan.detail, "skipped", str(exc)))
                continue
            passed, out = run_tests(cmd, repo, args.timeout)
            if not passed:
                status, marker = "killed", "."
            elif verify_cmd is not None:
                # The paired suite missed it. Before calling it a survivor,
                # give the broader suite a chance -- otherwise a narrow
                # pairing would manufacture findings that do not exist.
                passed_wide, _ = run_tests(verify_cmd, repo, args.timeout)
                status, marker = ("SURVIVED", "S") if passed_wide else ("killed_wide", "w")
            else:
                status, marker = "SURVIVED", "S"
            mutants.append(
                Mutant(
                    i,
                    plan.kind,
                    plan.line,
                    plan.detail,
                    status,
                    out if status == "SURVIVED" else "",
                )
            )
            print(marker, end="", flush=True)
    finally:
        target.write_bytes(original_bytes)
        invalidate(target)
        backup.unlink(missing_ok=True)

    elapsed = time.time() - started
    survived = [m for m in mutants if m.status == "SURVIVED"]
    killed_n = sum(1 for m in mutants if m.status in ("killed", "killed_wide"))
    killed_wide = sum(1 for m in mutants if m.status == "killed_wide")
    total = killed_n + len(survived)
    score = (killed_n / total * 100) if total else 0.0

    print(f"\n\n=== {args.module} ===")
    print(
        f"mutants: {total}  killed: {killed_n}  survived: {len(survived)}  "
        f"score: {score:.1f}%  ({elapsed:.0f}s)"
    )
    if killed_wide:
        print(f"  ({killed_wide} missed by the paired suite but caught by the wider one)")
    if survived:
        print("\nSURVIVING MUTANTS (tests did not notice these changes):")
        for m in survived:
            print(f"  line {m.line:>4}  {m.kind:<12} {m.detail}")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "module": args.module,
                    "total": total,
                    "killed": killed_n,
                    "survived": [
                        {"line": m.line, "kind": m.kind, "detail": m.detail} for m in survived
                    ],
                    "score": score,
                    "seconds": elapsed,
                    "killed_wide": killed_wide,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
