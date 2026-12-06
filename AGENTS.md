# AGENTS.md

Guidance for an agent (or a new contributor) changing this repository. It
states what must not break, where each concern lives, and how to prove a change
is correct before proposing it.

Read this, then `README_portable.md` for the user-facing contract and
`DEPLOYMENT.md` for the three deployment targets.

---

## 1. The one rule: no mocks, no stubs

Every test in `tests/` exercises the real thing.

| Concern | What the tests actually use |
| --- | --- |
| Detection | Real YOLOX ONNX weights through real ONNX Runtime. |
| Video | Real files written and read by OpenCV, probed with `ffprobe`. |
| Event store | A real SQLite database in WAL mode, including a 4-thread concurrent-write test. |
| HTTP API | A real ASGI transport, and a real `uvicorn.Server` on an ephemeral port for the streaming endpoints. |
| Model review | A real `ThreadingHTTPServer` speaking the OpenAI chat-completions protocol (`tests/llmserver.py`), plus an opt-in suite against a real local model. |
| CLI | `main()` invoked in-process with real videos and real output directories. |

There is no `unittest.mock` anywhere in `tests/`, and adding one is a
regression. If something seems to need a mock, the usual reason is that a
seam is missing — add the seam.

Two consequences to respect:

* **`httpx`'s in-process ASGI transport buffers the whole response body**, so
  it cannot test an endpoint that never stops sending. The SSE endpoint
  (`/api/events/stream`) and the MJPEG preview
  (`/api/streams/{id}/preview.mjpg`) are tested through the `served` fixture,
  which starts a real `uvicorn.Server` on port 0. Do not "fix" a hanging
  stream test by switching it back to `ASGITransport`; it will hang forever.
* **Tests that need a real model are opt-in.** They are marked
  `@pytest.mark.requires_llm` and skip unless `CVED_TEST_LLM_BASE_URL` is set.
  Slow end-to-end tests are marked `slow`. Both are expected to pass; see §5.

---

## 2. Module map

```
cved/
  config.py          Settings: one pydantic-settings model, the only place
                     environment variables are read.
  main.py            CLI: serve | weights | config | process | version.
  manager.py         PipelineRegistry + StreamManager: owns workers.
  worker.py          StreamWorker: one thread per stream, decode -> detect ->
                     event engine -> clip -> store -> bus.
  bus.py             In-process pub/sub that feeds SSE.
  overlay.py         Bounding-box drawing.
  detect/
    base.py          Detection / Detector protocol.
    registry.py      Name -> detector, provider selection.
    runtime.py       ONNX Runtime session and provider ordering.
    weights.py       Checksum-verified download and cache.
    yolox.py         YOLOX pre/post-processing. See §3.
    prompts.py       Free-text prompt -> COCO class ids.
  events/
    engine.py        Open/extend/close an event from per-frame detections.
    clip.py          JPEG ring buffer, clip encode, H.264 transcode, keyframes.
    zones.py         Region-of-interest containment.
  track/tracker.py   IoU tracker producing stable per-object tracks.
  review/
    client.py        OpenAI-compatible vision client.
    schema.py        ReviewVerdict and JSON extraction. See §4.
    reviewer.py      Retry, backoff, concurrency, circuit breaker.
    breaker.py       Circuit breaker.
  store/sqlite_store.py  Event persistence and queries.
  telemetry/         Prometheus metrics, optional OpenTelemetry.
  api/               FastAPI app, routes, request/response schemas, state.
  ui/                Operator console: one HTML file, one CSS file, one ES
                     module. No framework, no CDN, no build step.
```

---

## 3. The YOLOX decode contract

This is the easiest thing in the repository to break silently: wrong
preprocessing still produces plausible-looking boxes, just in the wrong places
or with the wrong confidence. `cved/detect/yolox.py` must keep all of this:

* **Letterbox pads to the top-left with the value 114**, not centred, not 0.
  The scale is `min(target_h / h, target_w / w)`.
* **No `/255` normalization** and **no BGR→RGB swap.** YOLOX's ONNX export
  expects raw BGR uint8 values cast to float.
* **Decode**: for each stride level, `xy = (raw_xy + grid) * stride` and
  `wh = exp(raw_wh) * stride`. Strides are 8, 16, 32.
* **Score** is `objectness * class_probability`, not either one alone.
* Boxes are mapped back by dividing by the letterbox scale, then clipped to
  the original frame.

`tests/test_detect.py` asserts on real inference over a real photograph, so a
change here fails loudly. If you are tempted to adjust a threshold to make a
test pass, the preprocessing is wrong instead.

**Licensing**: the detector is YOLOX (Apache-2.0), deliberately not Ultralytics
YOLOv8/YOLO11 (AGPL-3.0). AGPL would require offering source to anyone served
over a network, which is exactly how this project is deployed. Do not
re-introduce an Ultralytics dependency or weight download. `cved/detect/yolo.py`
exists only to load a user-supplied `onnx:/path.onnx`; the registry never
fetches one.

---

## 4. Review: what a local model is allowed to do to you

The reviewer talks to whatever the operator pointed it at — possibly a 256M
model that has never produced valid JSON in its life. The contract:

* `extract_json_object` handles a fenced block, JSON embedded in prose, and
  nested braces. It is not `json.loads`.
* `ReviewVerdict` has `mode="before"` validators that **coerce** rather than
  reject: a prose field arriving as a dict or a list is flattened to text and
  truncated (`summary` 600, `rationale` 2000, `false_positive_reason` 600
  characters). A tiny model echoing the schema back must not lose the review.
* `parse_verdict` raises `ReviewError`, never a bare `ValidationError`. This
  matters because the reviewer treats `ReviewError` as **retryable** and
  anything else as terminal. A schema violation from a small model is exactly
  the case where a retry helps.
* **Retries are capped at 3**, with exponential backoff and jitter. Do not
  raise the cap; a runaway retry loop against a slow local model will wedge the
  review queue.
* The circuit breaker opens after 5 consecutive failures and half-opens after
  60 s. Its state is reported by `/health` and by
  `cved_review_breaker_state`.
* **The verdict schema is sent to the server, not just described in the
  prompt.** `response_format: {"type": "json_schema", …}` carries
  `ReviewVerdict.model_json_schema()`, which llama.cpp compiles to a GBNF
  grammar and vLLM and Ollama handle equivalently. A reply that violates the
  schema becomes unrepresentable rather than merely discouraged. Measured on
  SmolVLM-256M: without it the model answers `{}` and burns all three
  attempts; with it the same model is correct on attempt 1.
* **Support is negotiated by downgrading, not by probing.** A capability
  check before every review would cost a round trip each time, so the client
  asks for the most it can use and steps down on a 400/404/422/501:
  `json_schema` → `json_object` → no `response_format`. `_downgrade_json_mode`
  owns that ladder. A downgrade is transport, not a failed verdict, so it does
  **not** consume one of the three review attempts.
* `strict` is deliberately not set on the schema. It obliges
  `additionalProperties: false` and every field to be required, which a
  pydantic schema carrying defaults does not satisfy; the grammar constraint
  works without it.
* Images go as `image_url` data URIs and must be **byte-identical** to the
  stored keyframes; `tests/test_review.py` asserts that.

Review never blocks event persistence. An event is written, then reviewed, and
its `review.status` moves from `pending` to one of the terminal states in
`ReviewStatus`: `confirmed`, `rejected`, `inconclusive`, `unavailable` or
`error` (`disabled` when review is off). There is no `failed`.

A restart is the one case where nothing can report an outcome, so
`cved/store/startup.py` reconciles it: an event still at `pending` is
re-reviewed when its keyframes are still on disk, and otherwise closed out as
`unavailable`. Nothing may leave an event at `pending` permanently.

---

## 5. Verifying a change

Run, in this order:

```bash
# Fast: everything but the slow end-to-end suite.
.venv/bin/python -m pytest -q -m "not slow"

# Everything, including real video through the real pipeline.
.venv/bin/python -m pytest -q

# With a real local model. Start one first, for example:
#   python -m llama_cpp.server --model <vlm>.gguf \
#     --clip_model_path <mmproj>.gguf --chat_format llava-1-5 --port 18080
CVED_TEST_LLM_BASE_URL=http://127.0.0.1:18080/v1 \
CVED_TEST_LLM_VISION_MODEL=<model-alias> \
  .venv/bin/python -m pytest -q -m requires_llm
```

467 tests are collected. The whole suite must pass; `requires_llm` must pass
whenever a model is reachable. With a model server running, the expected
result is 467 passed and **nothing skipped** -- a skip there means the server
was not actually reached.

Then prove the thing actually runs:

```bash
# Real video, no server, machine-readable result.
.venv/bin/cved process media/<clip>.mp4 --prompt "person . car" --json

# Container: build, serve, stream, read the event back.
docker build -f Dockerfile.portable -t cv-event-detector:portable .
docker compose -f compose.portable.yaml up -d detector
curl -fsS localhost:8000/ready
```

`DEPLOYMENT.md` §"Verifying a deployment" has the full API sequence.

A change is not finished until `cved process` on a real file still produces an
event with a browser-playable clip. Unit tests passing while the binary no
longer detects anything has happened here before — that is what
`tests/test_e2e.py` and `tests/test_cli.py` exist to catch.

---

## 6. Invariants

Things that look like details and are not:

1. **`Settings` is the only reader of the environment.** No
   `os.environ.get("CVED_...")` anywhere else. Legacy names (`OUTPUT_FOLDER`,
   `PORT`, `CLIP_CACHE_PRE_EV_TIME`, `VLM_MODEL`, `OPENAI_BASE_URL`, …) are
   kept as `AliasChoices` and must keep working.
2. **`populate_by_name=True` must stay on `SettingsConfigDict`.** Without it,
   a field with a `validation_alias` is alias-only, so `Settings(output_dir=…)`
   is silently ignored — which the tests construct constantly.
3. **List fields read from the environment need `Annotated[..., NoDecode]`.**
   pydantic-settings JSON-decodes a list field before any `mode="before"`
   validator runs, so `CVED_CORS_ORIGINS=a,b` crashes at boot without it.
4. **`PipelineParams` must derive from `Settings`**, via
   `PipelineParams.from_settings`. Hardcoded defaults there shadow
   `CVED_MIN_EVENT_OBJECTS` and friends, and the symptom is "no events, no
   error". `PipelineParamsModel` fields are therefore `| None`, and
   `resolve()` merges them over the service defaults — an explicit `0` must
   still win.
5. **Event timing comes from presentation timestamps**, never `time.time()`.
   A file processed faster than real time must still report wall-clock-correct
   event boundaries.
6. **The pre-roll buffer is a bounded JPEG ring.** Do not buffer decoded
   frames; a 1080p stream with 5 s of pre-roll would be hundreds of megabytes.
   `buffered_bytes` on `/api/streams` is expected to be non-zero at the end of
   a stream.
7. **`/metrics` uses its own `CollectorRegistry`.** Never the default global
   one; an imported library's collectors must not appear.
8. **Clips are transcoded to H.264 when `ffmpeg` is present.** `mp4v` does not
   play in a browser. The event payload reports `video.browser_playable`
   honestly either way — do not claim `true` without checking.
9. **The UI has no build step and no CDN.** `cved/ui/` is plain HTML, CSS and
   one ES module, served by the app itself and vendored into the image. Every
   interpolation goes through `escapeHtml`. Adding a bundler, a framework or a
   `<script src="https://…">` breaks offline and air-gapped deployment.
10. **Only `cved serve` logs to stdout.** Every other subcommand logs to
    stderr, because `--json` output on stdout must stay parseable.
11. **The weights registry is checksum-verified.** A new entry needs its real
    SHA-256, its licence and its input size. Never `allow_download=True`
    without verification.
12. **Secrets are `SecretStr` and never printed.** `cved config` masks them as
    `***set***`; `repr(Settings)` must not contain them.

---

## 7. Working style

* **Read before writing.** This codebase has non-obvious contracts (§3, §4,
  §6). Grep for the invariant before changing code near it.
* **Test first.** Every behaviour above was added as a failing test, then made
  to pass. Two real production bugs — settings kwargs being ignored, and
  pipeline defaults shadowing configuration — were found exactly this way.
* **Keep the seams.** Detectors satisfy a protocol; the reviewer talks HTTP;
  the store is a class with a path. That is what makes real-thing testing
  possible without mocks.
* **Change one layer at a time.** A detection change should not touch the API;
  an API change should not touch the event engine.
* **State what you did not verify.** `DEPLOYMENT.md` says plainly that no real
  exe.dev VM was provisioned. Do the same for anything you could not run.
* **Do not commit** `.onnx` weights, `output/`, `*.mp4` outside
  `tests/fixtures/`, `events.db`, or any file holding a credential.

---

## 8. Machine-readable surfaces

For an agent driving this service rather than editing it:

| Need | Surface |
| --- | --- |
| Full API schema | `GET /openapi.json` |
| Liveness / readiness | `GET /health`, `GET /ready` |
| Effective configuration | `cved config --format json`, `GET /api/system` |
| Available detectors | `GET /api/detectors`, `cved weights list` |
| Process one file | `cved process <video> --json` |
| Create a pipeline | `POST /api/pipeline` → `{"id": …}` |
| Start a stream | `POST /api/addstream` |
| Stream state | `GET /api/streams`, `GET /api/streams/{id}/status` |
| Live events | `GET /api/events/stream` (Server-Sent Events) |
| Query events | `GET /api/events?stream_id=&status=&class=&min_objects=&limit=&offset=` |
| Event artefacts | `/api/events/{id}/clip`, `/keyframe/{n}`, `/metadata` |
| Record a human verdict | `POST /api/events/{id}/review` |
| Metrics | `GET /metrics` (OpenMetrics) |

Note the two-step start: `POST /api/pipeline` returns the pipeline under `id`,
and `POST /api/addstream` needs that value as `pipeline_id`. Detection classes
are set per stream through `cv_params.gdinoprompt` — the field keeps its
open-vocabulary name for API compatibility, and `/api/streams` reports
`unresolved_prompt_terms` for anything the detector's class list does not
cover.

If `CVED_API_KEY` is set, send `X-API-Key` on every `/api/*` request --
**reads included**: listing events discloses what a camera saw, and the clip
and keyframe routes serve the footage. `/health`, `/ready` and `/metrics` stay
open so an orchestrator can probe the service before it has a credential.

`Authorization: Bearer <key>` and `?api_key=<key>` are accepted too. The query
form is not a convenience: `<img>`, `<video>` and `EventSource` issue their
own requests and cannot set a header, so the live preview, inline playback and
the event feed have no other way to authenticate. `CVED_API_KEY_ALLOW_QUERY`
turns it off for deployments behind a URL-logging proxy, at the cost of those
three in-page features. When adding a route that a browser will load by URL
rather than by `fetch`, it must keep working under the query form; when adding
one that takes a credential any other way, do not.
