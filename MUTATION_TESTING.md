# Mutation testing

Line coverage says a line ran. It does not say a test would have *noticed* had
that line been wrong. Mutation testing answers the second question: change one
operator or constant in production code, re-run the suite, and see whether
anything fails. A mutant that survives is a change no test objected to, which
means the suite has a hole exactly there.

## Running it

```bash
# one module against its paired test file
.venv/bin/python tools/mutate.py \
    --module cved/events/engine.py \
    --tests tests/test_event_engine.py \
    --python .venv/bin/python

# the whole campaign (serial, ~40 minutes)
bash tools/mutation-campaign.sh
```

`tools/mutate.py` mutates the target **in place** and restores it afterwards,
because this project is an editable install and copying the tree to a temp
directory breaks its imports. Three consequences worth knowing:

- It writes a `<module>.py.mutation-backup` sidecar before it starts and deletes
  it on a clean exit. If a run is killed outright — container restart, OOM, CI
  timeout — `try/finally` never runs, and the sidecar is how you get the file
  back: `tools/mutate.py --module <path> --restore`. A new run refuses to start
  while a sidecar exists, rather than overwriting it.
- It installs SIGINT/SIGTERM/SIGHUP handlers that restore before exiting, so
  Ctrl-C is safe.
- **Do not run it on a dirty working tree.** The restore puts back what was there
  when the run began, which is correct, but a crash plus `git checkout` would
  discard real uncommitted work.

### The bytecode trap

An earlier version of this harness reported numbers that were partly fiction.
CPython validates a cached `.pyc` against `(int(st_mtime), source_size)`. A
mutation that preserves source length — `2` → `3`, `1.0` → `2.0` — written
within the same wall-clock second as the previous write produces a file that
looks unchanged to the cache, so Python executes the *previous* mutant's
bytecode. That fabricates both kills and survivors.

`invalidate()` drops the target's cached bytecode after **every** write, mutation
and restore alike. It is not an optimisation; without it the output cannot be
trusted. Precise per-module invalidation costs nothing measurable (zones.py:
39s), whereas setting `PYTHONDONTWRITEBYTECODE=1` across the run cost 2.4×.

## Reading a result

A surviving mutant is one of three things, and they need different responses:

1. **A real gap.** A test should have caught it and none did. Write the test.
2. **An equivalent mutant.** The change cannot alter observable behaviour, so no
   test can catch it and none should try. Record why, in the ledger below.
3. **A cosmetic difference** — log-string formatting, JSON rounding precision
   past what any consumer reads. Judgement call; usually leave it.

Writing a test whose only purpose is to kill a category-2 or category-3 mutant
raises the score and improves nothing. The score is a diagnostic, not a target.

## Scores

Verified by re-running the harness after each round of test-writing, not inferred
from the tests passing.

| module | mutants | killed | survived | score |
|---|---:|---:|---:|---:|
| `cved/events/zones.py` | 54 | 52 | 2 | 96.3% |
| `cved/store/retention.py` | 13 | 12 | 1 | 92.3% |
| `cved/events/engine.py` | 96 | 81 | 15 | 84.4% |
| `cved/review/schema.py` | 69 | 53 | 16 | 76.8% |
| `cved/detect/yolox.py` | 132 | 89 | 43 | 67.4% |
| `cved/config.py` | 48 | 30 | 18 | 62.5% |
| `cved/store/sqlite_store.py` | 46 | 28 | 18 | 60.9% |
| `cved/detect/prompts.py` | 34 | 19 | 15 | 55.9% |
| `cved/track/tracker.py` | 122 | 67 | 55 | 54.9% |
| `cved/review/breaker.py` | 31 | 17 | 14 | 54.8% |
| `cved/events/clip.py` | 87 | 37 | 50 | 42.5% |

The three at the top were worked. The rest are a measured baseline, not a claim
of adequacy — see "Known debt".

## Equivalence ledger

Why each surviving mutant in a worked module cannot be killed, or is not worth
killing. Anything not listed here in a worked module is an unexamined survivor.

### `cved/events/engine.py` — 15 survivors

Provably equivalent:

| line | mutation | why no test can catch it |
|---|---|---|
| 47, 62 | `@dataclass(slots=True)` → `slots=False` | Memory layout. No behavioural difference. |
| 133 | `fps > 0` → `fps >= 0` | Guarded by `fps and ...`, which already rejects `0`. Negative values fail both. |
| 152 | `max(1, int(pre*fps) + 2)` → `max(2, ...)` | The `+ 2` makes the operand ≥ 2 unconditionally, so both maxima return it. |
| 161–165 | `__init__` seeds `0.0`/`0`/`False` → `1.0`/`1`/`True` | `_open()` overwrites all five before any code path can read them, and nothing observable happens until an event opens. |
| 206 | `min_dwell_seconds > 0.0` → `>= 0.0` | `Track.dwell_seconds` is `max(0.0, …)`, so the extra `dwell < 0.0` comparison the mutant enables is never true. |
| 207 | `get(track_id or -1, 0.0)` → `-2` | Both are sentinels no real track uses. |
| 248 | `class_counts.get(name, 0)` → `1` | Counts are ≥ 1 by construction, so `max(default, count)` is `count` either way. |
| 260 | `self._truncated = True` → `False` | On that path `reason` is already `"frame_cap"`, and `close_reason` is `"frame_cap" if self._truncated else reason`. Identical output. |

Cosmetic, deliberately not chased:

| line | mutation | why left |
|---|---|---|
| 104 | `round(self.fps, 3)` → `4` | JSON precision past what the UI renders. |
| 346 | `event.event_id[:8]` → `[:9]` | Length of an id prefix inside a log message. |

### `cved/store/retention.py` — 1 survivor

| line | mutation | why no test can catch it |
|---|---|---|
| 36 | `removed <= 0` → `removed < 0` | `EventStore.prune` returns a `DELETE` rowcount, never negative. With `removed == 0` the mutant skips the early return, finds an empty orphan set, and returns the same `0`. |

### `cved/events/zones.py` — 2 survivors

| line | mutation | why no test can catch it |
|---|---|---|
| 28 | `@dataclass(slots=True)` → `slots=False` | Memory layout. |
| 52 | `cv2.pointPolygonTest(..., False)` → `True` | Returns a signed distance instead of ±1; the `>= 0` test on the result is unchanged. Slower, identical. |

## Known debt

Eight modules sit between 42% and 77% and have not been worked. Priority order,
by what a silent defect would cost:

1. `cved/events/clip.py` (42.5%) — pre/post-roll offsets decide what an operator
   actually sees in the evidence clip. Wrong offsets produce a clip of the wrong
   moment, which looks like a working system.
2. `cved/track/tracker.py` (54.9%) — IoU matching and track confirmation gate
   every event. Survivors here are mostly in the association maths.
3. `cved/review/breaker.py` (54.8%) — thresholds and the half-open transition. A
   breaker that never opens, or never recovers, fails quietly either way.
