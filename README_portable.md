# CV Event Detector

Portable computer-vision event detection with second-stage review by a locally
hosted open-source vision-language model.

Point it at a video file or an RTSP camera, say which objects matter, and it
records a clip whenever enough of them appear at once — then asks a local model
whether the clip really shows what the detector thought it saw. Nothing leaves
the host.

Runs on Apple Silicon (CoreML), NVIDIA (CUDA/TensorRT) and plain CPU-only Linux
VMs from the same source tree and the same configuration.

```bash
pip install -r requirements-portable.txt
cved serve                      # http://localhost:8000
```

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [The operator console](#the-operator-console)
- [Local model review](#local-model-review)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Detector weights](#detector-weights)
- [Deployment](#deployment)
- [Observability](#observability)
- [Testing](#testing)
- [Architecture](#architecture)
- [Licensing](#licensing)

---

## What it does

```
          ┌──────────┐   ┌──────────┐   ┌─────────┐   ┌──────────────┐
 source ─►│  decode  ├──►│  YOLOX   ├──►│ tracker ├──►│ event engine │
 file or  │ (OpenCV) │   │  (ONNX)  │   │  (IoU)  │   │  (state m/c) │
 RTSP     └──────────┘   └──────────┘   └─────────┘   └──────┬───────┘
                                                             │ closed event
                              ┌──────────────────────────────┴─────────┐
                              ▼                                        ▼
                     ┌─────────────────┐                      ┌────────────────┐
                     │ clip + keyframes│                      │ SQLite  store  │
                     │  (H.264 + JSON) │                      │  (WAL mode)    │
                     └────────┬────────┘                      └───────┬────────┘
                              │ keyframes                             │
                              ▼                                       ▼
                     ┌─────────────────┐                      ┌────────────────┐
                     │  local VLM      │─── verdict ─────────►│  REST + SSE    │
                     │ (OpenAI-compat) │                      │  + console     │
                     └─────────────────┘                      └────────────────┘
```

1. **Detection** — YOLOX (Apache-2.0) through ONNX Runtime, on the best
   execution provider the host offers.
2. **Tracking** — class-aware greedy IoU association with a confirmation gate,
   so a single-frame false positive cannot raise an alert, plus per-track dwell
   time and displacement.
3. **Event decisioning** — a clip opens when at least *N* wanted objects are
   present at once inside the regions of interest, and closes after the
   post-roll quiet period, at the maximum duration, or at end of stream. All
   timing comes from presentation timestamps, so a file processed at 40× real
   time behaves exactly like a live camera.
4. **Clip writing** — H.264 (browser-playable) with a JSON sidecar holding
   per-frame boxes, plus sampled keyframes for review.
5. **Review** — the keyframes go to a local vision model over the OpenAI
   chat-completions API. Its reply is validated against a strict schema before
   it is stored, with bounded retries and a circuit breaker.
6. **Serving** — a REST API, a live Server-Sent Events feed, MJPEG previews and
   a dependency-free operator console.

---

## Quick start

### macOS (Apple Silicon or Intel)

```bash
./scripts/dev-macos.sh
```

That script creates `.venv`, installs the portable requirements, fetches and
checksum-verifies the detector weights, starts Ollama with a vision model if it
is installed, and launches the service with reload enabled. It is safe to
re-run; everything it does is idempotent.

Manually, if you prefer:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-portable.txt
cved weights pull yolox-nano          # ~3.6 MB, checksum-verified
cved serve --reload
```

On Apple Silicon, ONNX Runtime selects the **CoreML** execution provider
automatically; `/api/system` reports which provider is live.

### Linux (CPU-only, including an exe.dev VM)

```bash
pip install -r requirements-portable.txt
cved serve --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker compose -f compose.portable.yaml up -d          # service + Ollama
docker compose -f compose.portable.yaml --profile gpu up -d   # swap Ollama for vLLM
```

### First stream

```bash
curl -X POST http://localhost:8000/api/addstream \
  -H 'Content-Type: application/json' \
  -d '{
        "stream_url": "/path/to/driveway.mp4",
        "pipeline_id": "default-pipeline",
        "stream_name": "driveway",
        "cv_params": {"gdinoprompt": "person . car . dog", "gdinothreshold": 0.35}
      }'
```

Then open <http://localhost:8000> and watch it work.

---

## The operator console

Served at `/` from the package itself — no CDN, no build step, no network
access required, which is what makes it usable on an air-gapped VM.

| Panel | What it gives you |
| --- | --- |
| **Live** | Submit a stream, watch MJPEG previews with detection overlays, per-stream counters (frames, fps, objects in frame, events, buffered bytes, engine state), and a running activity log fed by Server-Sent Events. |
| **Events** | A clip gallery with inline H.264 playback, review verdict badges, and filters by camera, class, review status, minimum object count and time order. Open any event for its keyframes, per-track dwell and displacement, the model's rationale, and downloads. |
| **System** | Live runtime facts: detector and execution provider, local-model reachability and whether the model is actually pulled, event statistics, and the effective configuration. |

The console also has a light theme, keyboard refresh, and it degrades to
polling if a proxy strips streaming responses.

---

## Local model review

Detection answers "is there a shape here that looks like a person?". It cannot
answer "is this actually someone trying the door handle?". The second stage
asks a vision-language model running on the same machine.

One client speaks to every harness worth running locally, because they all
expose the same `/v1/chat/completions` surface:

| Harness | Base URL | Typical model |
| --- | --- | --- |
| **Ollama** (default) | `http://localhost:11434/v1` | `qwen2.5vl:3b` |
| llama.cpp (`llama-server`) | `http://localhost:8080/v1` | any vision GGUF |
| vLLM | `http://localhost:8000/v1` | `Qwen/Qwen2.5-VL-3B-Instruct` |
| LM Studio | `http://localhost:1234/v1` | any loaded VLM |

Switching harness is two environment variables, not a code change:

```bash
export CVED_REVIEW_ENABLED=true
export CVED_LLM_BASE_URL=http://localhost:11434/v1
export CVED_LLM_VISION_MODEL=qwen2.5vl:3b
```

With Ollama:

```bash
ollama pull qwen2.5vl:3b        # ~3.2 GB, runs on Metal or CPU
ollama serve
```

### What makes it safe to depend on

Local model servers get restarted, swapped and overwhelmed, and small local
models are far less obedient about output format than hosted ones. Every one of
those failure modes is handled here rather than left to the caller:

- **Strict schemas.** Every reply is parsed out of whatever the model wrapped it
  in — a ```` ```json ```` fence, leading commentary, trailing prose — and
  validated against a Pydantic v2 model. `"85%"` becomes `0.85`, `"severe"`
  becomes `critical`, `"yes"` becomes `true`; anything unusable is a retry, never
  a silently corrupt record.
- **Bounded retries.** Three attempts maximum, hard-capped in both the settings
  schema and the reviewer, with exponential backoff and jitter. A non-retryable
  failure (a bad API key) stops after one attempt instead of three.
- **A circuit breaker.** After consecutive failures the breaker opens and calls
  fail fast, so an unavailable reviewer cannot stall detection. One trial call
  after the reset window decides whether to close it again.
- **Graceful degradation.** A review that cannot complete marks the event
  `error` or `unavailable`. The event, its clip and its keyframes are always
  kept; `/health` still reports `healthy`, because a missing optional reviewer is
  not a dead service.
- **A bounded worker pool.** `CVED_REVIEW_CONCURRENCY` caps in-flight reviews so
  a burst of events cannot stampede a CPU-only model server.

Verdicts are stored with the event and can be re-run on demand:

```bash
curl -X POST http://localhost:8000/api/events/<id>/review -d '{"force": true}'
```

---

## Configuration

Everything is set by environment variable, `.env`, or `.env.local` (which
overrides `.env` and should stay out of version control). Legacy variable names
from the previous deployment are still accepted, so existing compose files and
launch scripts keep working unchanged.

### Core

| Variable | Default | Meaning |
| --- | --- | --- |
| `CVED_HOST` / `CVED_PORT` | `0.0.0.0` / `8000` | Listen address. |
| `CVED_OUTPUT_DIR` | `/tmp/via/output` | Clips, keyframes and metadata. |
| `CVED_DB_PATH` | `<output>/events.db` | SQLite event store. |
| `CVED_WEIGHTS_DIR` | `~/.cache/cved/models` | Detector weight cache. |
| `CVED_API_KEY` | unset | When set, **every** `/api/*` route requires a key; `/health`, `/ready` and `/metrics` stay open. |
| `CVED_API_KEY_ALLOW_QUERY` | `true` | Also accept the key as `?api_key=`. `<img>`, `<video>` and `EventSource` cannot send headers, so the live preview, inline playback and the event feed need this. Turn it off behind a proxy that logs URLs. |
| `CVED_EVENT_RETENTION` | `0` | Keep only the newest N events; older rows and the clips, keyframes and metadata they referenced are deleted at startup. `0` = unlimited. |
| `CVED_CORS_ORIGINS` | `*` | Comma-separated allowed origins. |

### Detection

| Variable | Default | Meaning |
| --- | --- | --- |
| `CVED_DETECTOR` | `yolox-nano` | Registered name, or `onnx:/path/to/model.onnx`. |
| `CVED_DETECTOR_PROVIDERS` | auto | Comma-separated ONNX Runtime providers. |
| `CVED_CONF_THRESHOLD` | `0.30` | Minimum detection confidence. |
| `CVED_IOU_THRESHOLD` | `0.45` | NMS IoU threshold. |
| `CVED_MAX_DETECTIONS` | `100` | Boxes kept per frame after NMS. |
| `CVED_DETECTOR_INTRA_THREADS` | `0` | ONNX Runtime intra-op threads. `0` lets the runtime choose; pin it on a shared or small VM so inference cannot take every core. |
| `CVED_FRAME_STRIDE` | `0` | Process every (stride+1)-th frame. |
| `CVED_ALLOW_WEIGHT_DOWNLOAD` | `true` | Set `false` for an air-gapped host. |

### Events

| Variable | Default | Meaning |
| --- | --- | --- |
| `CVED_MIN_EVENT_OBJECTS` | `3` | Simultaneous wanted objects that open an event. |
| `CVED_MIN_DWELL_SECONDS` | `0` | The objects must also persist this long before an event opens. Rejects a car crossing the frame while keeping one that parks. `0` = off. |
| `CVED_PRE_EVENT_SECONDS` | `5` | Context kept before the trigger. |
| `CVED_POST_EVENT_SECONDS` | `10` | Quiet period before the clip closes. |
| `CVED_MIN_CLIP_SECONDS` | `1` | Shorter events are discarded. |
| `CVED_MAX_CLIP_SECONDS` | `30` | Hard cap on one clip. |
| `CVED_EVENT_COOLDOWN_SECONDS` | `3` | Suppresses near-duplicate events. |
| `CVED_OVERLAY` | `true` | Draw boxes, zones and status onto frames. |
| `CVED_PREVIEW_ENABLED` | `true` | Serve MJPEG previews and snapshots. |
| `CVED_PREVIEW_MAX_WIDTH` | `960` | Previews are downscaled to this width. Only the preview is affected; clips and keyframes keep the source resolution. |

These values are the defaults for a pipeline the caller does not tune. An
explicit `params` block on `POST /api/pipeline` always wins.

The clip-padding variables also accept the legacy nanosecond form: anything
≥ 1000 is divided by 1e9, so `CLIP_CACHE_PRE_EV_TIME=5000000000` means five
seconds.

### Review

| Variable | Default | Meaning |
| --- | --- | --- |
| `CVED_REVIEW_ENABLED` | `false` | Enable second-stage review. |
| `CVED_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint. |
| `CVED_LLM_VISION_MODEL` | `qwen2.5vl:3b` | Model id to request. |
| `CVED_LLM_API_KEY` | unset | Sent as a bearer token when set. |
| `CVED_REVIEW_KEYFRAMES` | `3` | Frames sampled per event (1–16). |
| `CVED_REVIEW_TIMEOUT_SECONDS` | `90` | Per-request timeout. |
| `CVED_REVIEW_MAX_RETRIES` | `3` | Hard-capped at 3. |
| `CVED_REVIEW_CONCURRENCY` | `1` | Simultaneous reviews (1–8). |
| `CVED_REVIEW_BREAKER_THRESHOLD` | `5` | Consecutive failures that open the breaker. |
| `CVED_REVIEW_BREAKER_RESET_SECONDS` | `60` | How long it stays open. |

### Observability

| Variable | Default | Meaning |
| --- | --- | --- |
| `CVED_METRICS_ENABLED` | `true` | Serve `/metrics`. |
| `CVED_OTEL_ENABLED` | `false` | Emit OpenTelemetry spans. |
| `CVED_OTEL_SERVICE_NAME` | `cv-event-detector` | Service name in traces. |
| `CVED_LOG_LEVEL` | `INFO` | Root log level. |
| `CVED_LOG_JSON` | `false` | One JSON object per log line. |

---

## HTTP API

Interactive documentation is at `/docs`; the schema is at `/openapi.json`.

### System

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness plus a rolled-up status. Always 200 while the process lives. |
| `GET` | `/ready` | Readiness gate: 503 until the detector is loaded and the store is writable. |
| `GET` | `/metrics` | Prometheus exposition. |
| `GET` | `/api/system` | Effective configuration, runtime and model-server reachability. |
| `GET` | `/api/detectors` | Registered weights and the active detector. |

### Pipelines and streams

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/pipeline` | Create a pipeline. |
| `GET` | `/api/pipelines` · `/api/pipelines/{id}` | List or fetch. |
| `DELETE` | `/api/pipeline` | Delete a pipeline and stop its streams. |
| `POST` | `/api/addstream` | Submit a stream. 202; processing is asynchronous. |
| `GET` | `/api/streams` · `/api/streams/{id}/status` | List or fetch stream state. |
| `DELETE` | `/api/stream` | Stop a stream and wait for its worker to exit. |
| `POST` | `/api/streams/prune` | Forget finished streams. |
| `GET` | `/api/streams/{id}/snapshot.jpg` | Latest annotated frame. |
| `GET` | `/api/streams/{id}/preview.mjpg` | Live MJPEG preview. |

A file source is validated before the worker starts, so a typo returns 404
rather than a stream that reports `running` and never produces an event.

### Events

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/events` | Query with `stream_id`, `class_name`, `review_status`, `min_objects`, `since`, `until`, `limit`, `offset`, `order`. |
| `GET` | `/api/events/stream` | **Server-Sent Events**: live event and stream updates. |
| `GET` | `/api/events/statistics` | Aggregates by camera and review status. |
| `GET` | `/api/events/{id}` | One event. |
| `GET` | `/api/events/{id}/clip` | The H.264 clip. |
| `GET` | `/api/events/{id}/metadata` | Full per-frame metadata. |
| `GET` | `/api/events/{id}/keyframe/{n}` | One review keyframe. |
| `POST` | `/api/events/{id}/review` | Review or re-review with the local model. |
| `DELETE` | `/api/events/{id}` | Delete the event, optionally keeping its files. |

An event whose clip has been swept off disk answers **410 Gone**, not 404: the
record exists, the file does not, and that is a different fault to diagnose.

---

## Detector weights

| Name | Input | Size | License |
| --- | --- | --- | --- |
| `yolox-nano` (default) | 416×416 | 3.6 MB | Apache-2.0 |
| `yolox-tiny` | 416×416 | 20 MB | Apache-2.0 |
| `yolox-s` | 640×640 | 36 MB | Apache-2.0 |

Weights are fetched on first use and verified against a pinned SHA-256; a
mismatch is an error, never a warning. For an air-gapped host, copy the files
into `CVED_WEIGHTS_DIR` and set `CVED_ALLOW_WEIGHT_DOWNLOAD=false`.

```bash
cved weights pull yolox-nano       # fetch and verify
cved weights list                  # registry + what is cached locally
```

**Why YOLOX and not Ultralytics YOLOv8.** Ultralytics is AGPL-3.0, which would
impose copyleft on anything deploying this service. YOLOX is Apache-2.0, matches
this project's license, and `yolox-nano` is a quarter the size of `yolov8n`.
An Ultralytics backend is still available opt-in (`CVED_DETECTOR=ultralytics:…`)
with no pinned weights and an explicit license warning.

Custom models are loaded directly:

```bash
export CVED_DETECTOR=onnx:/models/my-detector.onnx
```

---

## Deployment

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for the full guide. In summary:

| Target | How | Notes |
| --- | --- | --- |
| macOS development | `./scripts/dev-macos.sh` | CoreML provider, Ollama on Metal. |
| Docker, any host | `compose.portable.yaml` | Service + Ollama, healthchecks, persistent volumes. |
| Docker, NVIDIA host | `--profile gpu` | Swaps Ollama for vLLM. |
| exe.dev VM | `./scripts/exedev-deploy.sh` | CPU-only, one command, see below. |

### exe.dev

exe.dev VMs are persistent CPU-only Linux machines. Everything here runs on
one, which is the reason detection uses ONNX Runtime rather than torch and the
reason the default detector is 3.6 MB:

```bash
./scripts/exedev-deploy.sh <vm-name> --create --cpu 4 --memory 8
```

One command: it provisions the VM with `scripts/exedev-setup.sh` as its
first-boot setup script, rsyncs the repository, builds the image on the VM,
starts the stack, points the exe.dev HTTPS proxy at port 8000 and waits for
`/health`. Re-run it to redeploy. `--dry-run` prints every command first.

By hand, the provisioning step is a pipe, because the control plane reads the
script from standard input:

```bash
cat scripts/exedev-setup.sh | ssh exe.dev new --name <vm-name> --setup-script /dev/stdin
ssh exe.dev share port <vm-name> 8000
```

The console is then at `https://<vm-name>.exe.xyz/`, private to your exe.dev
account unless you run `ssh exe.dev share set-public`.

exe.dev gives 2 GiB of memory per vCPU, so a local vision model needs a 4 vCPU
VM or larger. On a 2 vCPU VM, either run the detector alone (`--no-review`),
use a sub-1B model, or pass `--llm-gateway` to use exe.dev's managed
`llm.int.exe.xyz` endpoint instead — that one is hosted inference, not a local
model.

---

## Observability

**Prometheus** at `/metrics`, on a dedicated registry so nothing leaks between
test runs or embedded uses:

| Metric | Type | Labels |
| --- | --- | --- |
| `cved_frames_processed_total` | counter | `stream` |
| `cved_frame_failures_total` | counter | `stream`, `reason` |
| `cved_detections_total` | counter | `stream`, `class_name` |
| `cved_inference_seconds` | histogram | `detector` |
| `cved_frame_pipeline_seconds` | histogram | `stream` |
| `cved_events_total` | counter | `stream`, `reason` |
| `cved_events_discarded_total` | counter | `stream` |
| `cved_clip_write_seconds` | histogram | — |
| `cved_reviews_total` | counter | `status` |
| `cved_review_seconds` | histogram | — |
| `cved_review_breaker_open` | gauge | — |
| `cved_stream_buffer_bytes` | gauge | `stream` |
| `cved_streams_active` | gauge | — |

**OpenTelemetry** spans wrap each frame's pipeline, each clip write and each
review. Enable with `CVED_OTEL_ENABLED=true` and the OTLP endpoint variables;
without the optional dependencies installed, tracing is a no-op rather than an
import error.

**Logs** go to stdout, optionally as one JSON object per line
(`CVED_LOG_JSON=true`).

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest                             # whole suite
pytest -m "not slow"               # fast subset
pytest --cov=cved --cov-report=term-missing
```

The suite uses no mocks and no stubs. That is a design rule, not an accident:

- The detector tests load the real ONNX graph and run it over a real
  photograph, asserting the predicted box against a known location.
- Clips are encoded and then decoded back with OpenCV, so a test fails if the
  video is not actually playable.
- Events are written to a real SQLite database, including a concurrency test
  with four writer threads.
- The API is exercised through a real ASGI transport, and the streaming
  endpoints (SSE and MJPEG) through a real uvicorn listener on a loopback port,
  because an in-process transport cannot observe a response that never ends.
- The review client and reviewer talk to a real HTTP server implementing the
  OpenAI chat-completions protocol, which is how timeouts, 5xx responses,
  JSON-mode rejection and unparseable content are reproduced faithfully.
- The end-to-end tests push a generated video containing real photographic
  objects through the whole chain and assert on the clip, the database row, the
  SSE feed and the stored verdict.

Tests needing something the machine may not have are marked and skipped with a
reason rather than quietly passing:

```bash
pytest -m requires_llm                     # needs a model server
export CVED_TEST_LLM_BASE_URL=http://localhost:11434/v1
export CVED_TEST_LLM_VISION_MODEL=qwen2.5vl:3b
```

---

## Architecture

```
cved/
├── config.py           Typed settings, legacy variable compatibility
├── main.py             CLI: serve, weights, process, version
├── manager.py          Pipeline and stream registries, shared detectors
├── worker.py           Per-stream thread: decode → detect → track → events
├── bus.py              Thread-safe pub/sub for the SSE feed
├── overlay.py          Box, zone and status rendering; JPEG encoding
├── detect/             YOLOX decode, ONNX Runtime provider selection,
│                       pinned weight registry, prompt resolution
├── track/              Class-aware IoU tracker with dwell analytics
├── events/             Event state machine, zones, clip and keyframe writing
├── store/              SQLite event store (WAL)
├── review/             OpenAI-compatible vision client, strict schemas,
│                       circuit breaker, bounded-retry reviewer
├── telemetry/          Prometheus metrics, optional OpenTelemetry
├── api/                FastAPI app, routes, dependencies
└── ui/                 Operator console (no build step, no CDN)
```

Design decisions worth knowing about:

- **Frames are buffered as JPEG, not raw arrays.** A 1080p BGR frame is 6 MB;
  the same frame as JPEG is roughly 150 KB. The pre-roll is a ring buffer and an
  active event has a frame cap, so memory is bounded by configuration rather
  than by how long something stays in view.
- **Detectors are shared, not per-stream.** Each ONNX Runtime session owns its
  own copy of the weights and its own arena, so eight streams used to mean eight
  copies of the model in memory. They are now cached per confidence threshold.
- **Event timing is presentation-based.** Wall-clock timing meant a file
  processed faster than real time never accumulated post-roll, so the clip
  boundaries differed between a file and a camera.
- **Clips are transcoded to H.264.** `mp4v` is not playable in a browser, which
  would make the console's clip gallery useless. If ffmpeg is present the clip
  is transcoded with `libx264 -movflags +faststart`; the stored metadata records
  the codec and whether the result is browser-playable.
- **The event store is SQLite in WAL mode.** Concurrent readers with one writer,
  no service to run, and the database is a single file you can copy.

An agent-facing description of these invariants — what must not be broken and
how to verify a change — is in **[AGENTS.md](AGENTS.md)**.

---

## Licensing

This project is Apache-2.0. The default detector weights (YOLOX) are
Apache-2.0. The optional Ultralytics backend is AGPL-3.0 and is opt-in with an
explicit warning; no AGPL weights are pinned or downloaded by default.

Review models are whatever you pull locally; their licenses are their own.
`qwen2.5vl:3b` is Apache-2.0, `moondream` is Apache-2.0, `llava` is Apache-2.0
with Llama-derived weights — check before redistributing.
