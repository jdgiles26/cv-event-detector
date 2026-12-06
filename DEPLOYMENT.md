# Deployment

Three targets, one image, one configuration surface:

| Target | Command | Model review |
| --- | --- | --- |
| macOS development | `./scripts/dev-macos.sh --review` | Ollama on Metal |
| Any Docker host | `docker compose -f compose.portable.yaml up -d` | Ollama container |
| exe.dev VM | `./scripts/exedev-deploy.sh <vm> --create` | Ollama container on the VM |

Nothing here needs a GPU, an NVIDIA runtime, DeepStream, torch, or a hosted
model API. The detector is YOLOX on ONNX Runtime (Apache-2.0 weights, fetched
and checksum-verified on first use) and the reviewer talks to any
OpenAI-compatible `/v1/chat/completions` endpoint, so Ollama, llama.cpp, vLLM
and LM Studio are interchangeable.

---

## 1. macOS development

```bash
git clone <this repo> && cd cv-event-detector
./scripts/dev-macos.sh --review
```

The script is idempotent — re-run it after a dependency change. It:

1. finds a Python 3.10+ interpreter and creates `.venv`;
2. installs `requirements-portable.txt` and `requirements-dev.txt`, then the
   package itself (`-e .`, no build isolation);
3. pulls the configured detector weights and prints which ONNX Runtime
   execution providers are present — on Apple Silicon you should see
   `CoreMLExecutionProvider`;
4. with `--review`, starts `ollama serve` if it is not already listening,
   pulls the vision model, and exports `CVED_REVIEW_ENABLED=true`;
5. starts `cved serve`.

| Flag | Effect |
| --- | --- |
| `--review` | Start Ollama and enable event review. |
| `--model <name>` | Vision model to pull (default `qwen2.5vl:3b`). |
| `--no-serve` | Install only, then print the commands to run. |
| `--test` | Install, then run the full test suite. |
| `--port`, `--detector` | Override the bind port and detector. |

Prerequisites, all from Homebrew: `brew install python@3.12 ffmpeg ollama`.
`ffmpeg` is what transcodes clips to browser-playable H.264; without it clips
are still written but stay in the `mp4v` codec, which Safari and Chrome will
not play, and `browser_playable` in the event payload reports `false`.

`./start_macos.sh` and `python main_macos.py` still work; both now delegate to
the same code path. The legacy environment variables (`PORT`,
`OUTPUT_FOLDER`, `CLIP_CACHE_PRE_EV_TIME`, `CLIP_CACHE_POST_EV_TIME`,
`VLM_MODEL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`) are read as aliases of the
current settings, with `CVED_*` taking precedence.

---

## 2. Docker

```bash
docker compose -f compose.portable.yaml up -d          # detector + Ollama
docker compose -f compose.portable.yaml logs -f detector
open http://localhost:8000/
```

Services:

| Service | Profile | Notes |
| --- | --- | --- |
| `detector` | default | Built from `Dockerfile.portable`. 2 CPU / 2 GiB limits. |
| `ollama` | default | CPU inference, one request at a time, 8 GiB limit. |
| `model-pull` | default | One-shot, idempotent model download, then exits. |
| `vllm` | `gpu` | NVIDIA alternative. Same API, so only `CVED_LLM_BASE_URL` changes. |
| `prometheus`, `grafana` | `observability` | Scrapes `/metrics`; Grafana on `:3000`. |

```bash
docker compose -f compose.portable.yaml --profile gpu up -d
docker compose -f compose.portable.yaml --profile observability up -d
```

Put footage in `./media` (mounted read-only at `/media`) or override
`CVED_MEDIA_DIR`. Clips, keyframes and `events.db` live in the `cved-data`
volume and survive `down`/`up`; `down -v` deletes them.

### Building the image

```bash
docker build -f Dockerfile.portable -t cv-event-detector:portable .
```

Multi-stage, `python:3.12-slim-bookworm`, runs as uid 10001, about 360 MB
compressed. The runtime layer adds `ffmpeg`, `libgl1`, `libglib2.0-0`, `curl`
and `tini`; `tini` is there so `docker stop` closes decoder threads cleanly
instead of being killed after the grace period. The detector weights are
fetched during the build, so a cold start on a rate-limited or air-gapped host
needs no network.

Behind a TLS-inspecting corporate proxy, pass the proxy's root certificate as
a BuildKit secret — it is mounted only for the two steps that use the network
and never lands in a layer:

```bash
DOCKER_BUILDKIT=1 docker build -f Dockerfile.portable -t cv-event-detector:portable \
  --network host \
  --build-arg HTTPS_PROXY="$HTTPS_PROXY" \
  --secret id=ca_bundle,src=/path/to/corporate-ca.crt .
```

On an ordinary network, omit both and nothing changes.

---

## 3. exe.dev

exe.dev gives you persistent CPU-only Linux VMs whose API is SSH: `ssh exe.dev
<command>` reaches the control plane, `ssh <vm>.exe.xyz <command>` runs on the
VM. Each VM gets an HTTPS proxy at `https://<vm>.exe.xyz/`, private to your
exe.dev account by default.

### One command

```bash
./scripts/exedev-deploy.sh cved --create --cpu 4 --memory 8
```

That provisions the VM with `scripts/exedev-setup.sh` as its first-boot setup
script, waits for SSH, rsyncs the repository to `/srv/cved/app`, writes an
`.env` with the deployment's configuration, builds the image on the VM, starts
the stack, points the exe.dev proxy at port 8000 and waits for `/health`.

Re-run it after any code change: it syncs, rebuilds and restarts, and keeps the
data volume.

| Flag | Effect |
| --- | --- |
| `--create` | Provision the VM if it does not exist. |
| `--cpu N --memory M` | `ssh exe.dev resize` before deploying. |
| `--model <name>` | Vision model for the on-VM Ollama. |
| `--no-review` | Detector only; start no model server. |
| `--llm-gateway` | Point the reviewer at exe.dev's managed gateway instead of a local model. |
| `--profile observability` | Also start Prometheus and Grafana. |
| `--public` | `ssh exe.dev share set-public` — see the warning below. |
| `--dry-run` | Print every command without running it. |

### Step by step, if you would rather do it by hand

```bash
# 1. Provision. The setup script arrives on stdin; the control plane never
#    needs a copy of the repository.
cat scripts/exedev-setup.sh | ssh exe.dev new --name cved --setup-script /dev/stdin

# 2. Give it room for a vision model (2 GiB of memory per vCPU).
ssh exe.dev resize cved --cpu=4 --memory=8

# 3. Allow general outbound access so image and model pulls work.
ssh exe.dev egress cved all

# 4. Copy the code and start the stack.
rsync -az --exclude '.git/' --exclude '.venv/' ./ cved.exe.xyz:/srv/cved/app/
ssh cved.exe.xyz 'cd /srv/cved/app && docker compose -f compose.portable.yaml up -d'

# 5. Point the HTTPS proxy at the service.
ssh exe.dev share port cved 8000
```

Then open `https://cved.exe.xyz/`.

### Sizing

exe.dev pool capacity comes in units of 2 vCPU / 4 GiB, so memory is 2 GiB per
vCPU, with 100 GB of included disk per 2 vCPU.

| VM | What fits | Review latency |
| --- | --- | --- |
| 2 vCPU / 4 GiB | Detector only, or `--llm-gateway`, or a sub-1B model | — |
| 4 vCPU / 8 GiB | Detector + a 3B quantized VLM (`qwen2.5vl:3b`) | ~10–40 s per event |
| 8 vCPU / 16 GiB | Detector + a 7B VLM, several streams | ~10–25 s per event |

Review runs once per event, not once per frame, so tens of seconds is
acceptable; detection itself is the real-time part. On 4 vCPUs YOLOX-nano at
416×416 keeps up with a single 10–15 fps stream without frame skipping — raise
`CVED_FRAME_STRIDE` for more streams or higher source frame rates.

The deploy script warns when the VM has under 6 GiB and you asked for a local
3B model, and tells you how to resize.

### Access control

`https://<vm>.exe.xyz/` is private by default: a browser is redirected to an
exe.dev login, and API clients and WebSockets get a `401`. That is the right
setting for an operator console.

If you run `--public` (or `ssh exe.dev share set-public <vm>`), anyone with the
URL reaches the console and the API. Set `CVED_API_KEY` in
`/srv/cved/app/.env` first. Every `/api/*` route then requires a key,
**reads included** — enumerating events discloses what a camera saw, and the
clip and keyframe routes hand over the footage itself. Only `/health`,
`/ready` and `/metrics` stay open, so an orchestrator can still probe the
service. The console prompts for the key and keeps it in `localStorage`.

A key may be presented three ways: an `X-API-Key` header, an
`Authorization: Bearer` header, or an `api_key` query parameter. The query
form exists because the live MJPEG preview, the inline clip player and the
event feed are issued by `<img>`, `<video>` and `EventSource`, none of which
can set a header. It does mean the key appears in browser history and in any
proxy's access log, so behind a logging proxy set
`CVED_API_KEY_ALLOW_QUERY=false` — the REST API is then unaffected and only
those three in-page features stop working.

Ports 3000–9999 are proxied too, at `https://<vm>.exe.xyz:3456/`, so the
Grafana of the `observability` profile is reachable at
`https://<vm>.exe.xyz:3000/` without changing the shared port. Only one port
can be made public.

### exe.dev's managed LLM gateway

`--llm-gateway` points the reviewer at `https://llm.int.exe.xyz/v1`, which
exe.dev exposes inside attached VMs with no provider keys stored on the VM.
This is **not** a local open-source model — it is hosted inference, metered
against your exe.dev credit. It exists here for a 2 vCPU VM that cannot host a
model of its own. List the model IDs with:

```bash
ssh cved.exe.xyz curl -s https://llm.int.exe.xyz/v1/models
CVED_LLM_GATEWAY_MODEL=<id> ./scripts/exedev-deploy.sh cved --llm-gateway
```

The local path stays the default everywhere else.

---

## Configuration

Every setting is an environment variable, documented in full in
[README_portable.md](README_portable.md). The ones that matter for a
deployment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CVED_HOST`, `CVED_PORT` | `0.0.0.0`, `8000` | Bind address. |
| `CVED_API_KEY` | unset | When set, every `/api/*` route (reads included) requires a key. |
| `CVED_API_KEY_ALLOW_QUERY` | `true` | Also accept `?api_key=`; needed by `<img>`/`EventSource`. |
| `CVED_EVENT_RETENTION` | `0` | Keep only the newest N events, deleting older rows **and their files**. `0` = unlimited. |
| `CVED_MIN_DWELL_SECONDS` | `0` | Objects must persist this long before an event opens. |
| `CVED_OUTPUT_DIR` | `./output` | Clips, keyframes, metadata sidecars. |
| `CVED_DB_PATH` | `<output>/events.db` | SQLite event store (WAL). |
| `CVED_DETECTOR` | `yolox-nano` | `yolox-nano`/`-tiny`/`-s`, or `onnx:/path.onnx`. |
| `CVED_CONF_THRESHOLD` | `0.30` | Detection confidence floor. |
| `CVED_MIN_EVENT_OBJECTS` | `2` | Simultaneous objects that open an event. |
| `CVED_PRE_EVENT_SECONDS` | `5` | Pre-roll kept in the JPEG ring buffer. |
| `CVED_POST_EVENT_SECONDS` | `10` | Tail recorded after the last detection. |
| `CVED_FRAME_STRIDE` | `0` | Process every Nth frame (0 = every frame). |
| `CVED_REVIEW_ENABLED` | `false` | Turn on VLM review of each event. |
| `CVED_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | Any OpenAI-compatible endpoint. |
| `CVED_LLM_VISION_MODEL` | `qwen2.5vl:3b` | Model ID at that endpoint. |
| `CVED_REVIEW_KEYFRAMES` | `3` | Images sent per review. |
| `CVED_LOG_JSON` | `false` | One JSON object per log line. |
| `CVED_OTEL_ENABLED` | `false` | Export OpenTelemetry spans. |

`cved config` prints the effective configuration with secrets masked;
`cved config --format env` prints it as a shell-sourceable list.

---

## Verifying a deployment

The service answers four questions without any client:

```bash
curl -fsS http://localhost:8000/health   # detector loaded? streams? review?
curl -fsS http://localhost:8000/ready    # detector_loaded + store_writable
curl -fsS http://localhost:8000/api/system
curl -fsS http://localhost:8000/metrics  # Prometheus / OpenMetrics
```

`/ready` is the one to wire into a load balancer or a container healthcheck: it
reports `not_ready` when the detector failed to load or the event store is not
writable, while `/health` stays up so you can read the reason.

End to end, with real footage:

```bash
# Without a server at all:
cved process /path/to/video.mp4 --prompt "person . car" --json

# Through the API:
PID=$(curl -fsS -X POST localhost:8000/api/pipeline \
        -H 'content-type: application/json' \
        -d '{"name":"driveway"}' | jq -r .id)

curl -fsS -X POST localhost:8000/api/addstream \
  -H 'content-type: application/json' \
  -d "{\"stream_url\":\"/media/driveway.mp4\",\"pipeline_id\":\"$PID\",
       \"stream_name\":\"driveway\",\"cv_params\":{\"gdinoprompt\":\"person\"}}"

curl -fsS 'localhost:8000/api/events?limit=5' | jq '.events[0]'
```

`stream_url` also takes an RTSP or HTTP URL. A live source keeps running until
you `DELETE /api/stream`; a file source stops at the end unless
`loop_source: true`.

### What was verified on this build

Run inside a container from `cv-event-detector:portable`, CPU-only, no GPU:

* `/health`, `/ready`, `/`, `/ui/app.js`, `/metrics` and `/api/system` all serve;
* a real 60-frame video (`media/driveway.mp4`) produced 78 detections and
  1 event — peak 4 objects over 5.8 s, `{"dog": 2, "cat": 2}`;
* the clip is H.264, 854×480, yuv420p, 60 frames, 6.0 s, and
  `browser_playable` is `true` — `ffprobe` on the bytes actually served by
  `/api/events/{id}/clip` confirms the codec;
* three keyframes and the metadata sidecar serve over HTTP;
* with `CVED_API_KEY` set, `/api/events`, `/api/system`, `/api/pipelines`, the
  clip and the keyframes each return `401` unauthenticated and `200` with the
  key, while `/health`, `/ready` and `/metrics` stay open. `/ready` reports
  `{"detector_loaded": true, "store_writable": true}` from a real write probe;
* the operator console was driven by a real headless Chromium against the
  secured server: the SSE feed reached `live` and the MJPEG preview decoded at
  854×480, with **zero 401s, zero failed requests and zero console errors**.
  Without a stored key the same page degrades honestly — 16 `401`s, a
  `reconnecting` feed and a visible error toast, rather than a blank panel;
* with `CVED_REVIEW_ENABLED=true` against a real llama.cpp server running
  SmolVLM-256M, the event reached `review.status = "confirmed"` in 9.8 s on
  **attempt 1**, with the verdict stored and served in the event payload.
  Before the schema was sent to the server this same model returned `{}` three
  times and the review failed;
* **restart reconciliation**: an event left at `pending` (the state a crash
  leaves) was re-reviewed automatically on the next start — `Re-queued 1
  interrupted review(s)` — and reached `confirmed`;
* **retention**: with `CVED_EVENT_RETENTION=1`, startup logged `removed 1
  event(s) beyond the newest 1, unlinked 5 file(s)`; the directory went from
  10 files to 5 and the surviving event's clip still served 100,916 bytes, so
  only genuinely orphaned files were removed.

`scripts/exedev-setup.sh` was executed in a disposable Ubuntu 24.04 container,
with and without network: it exits 0 either way, records each step's outcome in
`/etc/cved-setup-report.txt`, and leaves no half-made swapfile behind when
`swapon` is refused. `scripts/exedev-deploy.sh --dry-run` prints every command
it would run.

What was **not** run: an actual exe.dev VM. This container has no exe.dev
credentials. Every exe.dev command used is from the published API — `new
--setup-script /dev/stdin`, `ls --json`, `resize --cpu --memory`, `egress`,
`share port`, `share set-public` — and the deploy script checks its access
before touching anything, so the first real run tells you immediately if a
command or a key is missing.

---

## Operating notes

**Logs.** `CVED_LOG_JSON=true` (the container default) emits one JSON object
per line with `ts`, `level`, `logger` and `msg`. Only `cved serve` logs to
stdout; every other subcommand logs to stderr so that `--json` output stays
machine-readable.

**Metrics.** `/metrics` is OpenMetrics on a dedicated registry, so nothing
from an imported library leaks in. The series worth alerting on:

| Metric | Why |
| --- | --- |
| `cved_frames_processed_total{stream}` | Flat while a stream is `running` means a stalled source. |
| `cved_events_total{stream}` | Event rate per camera. |
| `cved_detect_seconds` | Inference latency histogram; rising means CPU contention. |
| `cved_clip_write_seconds` | Clip encode latency; rising means I/O or ffmpeg pressure. |
| `cved_review_total{outcome}` | `failed` climbing means the model server is unwell. |
| `cved_review_breaker_state` | 1 while the circuit breaker is open. |

**Backups.** Everything stateful is in `CVED_OUTPUT_DIR`: the clips, the
keyframes, the metadata sidecars and `events.db`. On exe.dev that is a Docker
volume on the VM's persistent NVMe; exe.dev streams disk changes off-machine
for regional durability, and `ssh exe.dev backup new --bucket=... <vm>`
configures object-storage backups on plans that offer it.

**Upgrades.** Re-run `scripts/exedev-deploy.sh` or
`docker compose -f compose.portable.yaml up -d --build`. The schema is created
with `CREATE TABLE IF NOT EXISTS` and migrated in place, so a newer image reads
an older `events.db`.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `/ready` says `not_ready`, `detector_loaded: false` | Weights missing or corrupt. `cved weights pull yolox-nano`; inside the container, `docker compose exec detector cved weights list`. |
| Clips download but will not play | `ffmpeg` is absent, so clips stayed `mp4v`. Install it; the event payload's `video.browser_playable` tells you which it is. |
| Container exits immediately: `sqlite3.OperationalError: unable to open database file` | A **bind-mounted** data directory the image's user cannot write. The image runs as uid 10001; a named volume is chowned for you, a host directory is not. `sudo chown -R 10001:10001 <dir>`, or use the named volume in `compose.portable.yaml`. |
| Review stuck on `pending`, then `unavailable` | The model server is unreachable or the model ID is wrong. `curl $CVED_LLM_BASE_URL/models`. The circuit breaker opens after 5 consecutive failures and half-opens after 60 s; `/health` shows its state. |
| Review ends in `error` with a timeout on a small VM | A 3B model on 2 vCPUs can take minutes. Raise `CVED_REVIEW_TIMEOUT_SECONDS`, cut `CVED_REVIEW_KEYFRAMES` to 1, use a smaller model, or resize the VM. |
| Events never open | `CVED_MIN_EVENT_OBJECTS` is above what the scene contains, or the prompt names classes the detector does not have. `/api/streams` reports `unresolved_prompt_terms`; COCO's 80 classes are what YOLOX knows. |
| No events but detections climb | Same cause. Try `cved process <file> --min-objects 1 --json` to see the detections without the event rule. |
| Docker build fails with `certificate verify failed` | A TLS-inspecting proxy. Pass `--secret id=ca_bundle,src=<ca.crt>` and `--network host`, as above. |
| `429 Too Many Requests` pulling the base image | Docker Hub's anonymous rate limit. Retry, or `docker login`. |
| `https://<vm>.exe.xyz/` returns 401 to curl | The proxy is private — expected. Use the browser, or `ssh <vm>.exe.xyz curl -s localhost:8000/...`. |
| exe.dev deploy stops at "cannot reach the control plane" | Run `ssh exe.dev` once interactively to register the key. |
| Image or model pulls fail on the VM | Egress policy is `integrations`, which does not reach Docker Hub. `ssh exe.dev egress <vm> all`. |

---

## Agentic operation

The repository is written to be driven by an agent as well as a person: the
CLI is machine-readable (`cved process --json`, `cved config --format json`),
the API is fully described at `/openapi.json`, every state change is
observable through `/health`, `/api/streams` and `/metrics`, and the event
stream is available as Server-Sent Events at `/api/events/stream`.

[AGENTS.md](AGENTS.md) states the invariants an agent must not break and how to
verify a change before proposing it.
