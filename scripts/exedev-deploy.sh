#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Deploy the CV Event Detector to an exe.dev VM.
#
# exe.dev's API is SSH: `ssh exe.dev <command>` talks to the control plane and
# `ssh <vm>.exe.xyz <command>` runs on the VM itself. This script uses only
# documented commands — ls, new, share port, resize, egress — and nothing that
# needs a token on disk beyond your normal exe.dev SSH access.
#
#   ./scripts/exedev-deploy.sh cved                 # deploy to an existing VM
#   ./scripts/exedev-deploy.sh cved --create        # create it first
#   ./scripts/exedev-deploy.sh cved --create --cpu 4 --memory 8
#   ./scripts/exedev-deploy.sh cved --profile observability
#   ./scripts/exedev-deploy.sh cved --no-review     # detector only, no model
#   ./scripts/exedev-deploy.sh cved --public        # make the console public
#   ./scripts/exedev-deploy.sh cved --dry-run       # print, do not run
#
# The default model server is Ollama running on the VM — a local open-source
# model, no API keys. exe.dev's own managed gateway is an alternative:
#
#   ./scripts/exedev-deploy.sh cved --llm-gateway
#
# which points the reviewer at https://llm.int.exe.xyz/v1 instead and starts no
# model container. That is not a local model; it is there for a 2 vCPU VM that
# cannot host one.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VM=""
CREATE=0
CPU=""
MEMORY=""
PROFILE=""
WANT_REVIEW=1
USE_GATEWAY=0
MAKE_PUBLIC=0
DRY_RUN=0
APP_DIR=/srv/cved/app
VISION_MODEL="${CVED_LLM_VISION_MODEL:-qwen2.5vl:3b}"
GATEWAY_MODEL="${CVED_LLM_GATEWAY_MODEL:-}"
SHARE_PORT=8000

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  \033[2m$ %s\033[0m\n' "$*"
    return 0
  fi
  "$@"
}

# ------------------------------------------------------------------- arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --create)      CREATE=1; shift ;;
    --cpu)         CPU="${2:?--cpu needs a value}"; shift 2 ;;
    --memory)      MEMORY="${2:?--memory needs a value}"; shift 2 ;;
    --profile)     PROFILE="${2:?--profile needs a value}"; shift 2 ;;
    --no-review)   WANT_REVIEW=0; shift ;;
    --llm-gateway) USE_GATEWAY=1; shift ;;
    --model)       VISION_MODEL="${2:?--model needs a value}"; shift 2 ;;
    --public)      MAKE_PUBLIC=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     sed -n '3,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*)            die "unknown option: $1" ;;
    *)             [[ -z "$VM" ]] || die "give exactly one VM name"; VM="$1"; shift ;;
  esac
done

[[ -n "$VM" ]] || die "usage: $0 <vm-name> [--create] [--profile gpu|observability]"
[[ "$VM" =~ ^[a-z0-9][a-z0-9-]{0,61}$ ]] \
  || die "'$VM' is not a valid VM name (lowercase letters, digits and hyphens)"

command -v ssh   >/dev/null 2>&1 || die "ssh is required"
command -v rsync >/dev/null 2>&1 || die "rsync is required (brew install rsync)"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new)
VM_HOST="$VM.exe.xyz"

exe()    { ssh "${SSH_OPTS[@]}" exe.dev "$@"; }
on_vm()  { ssh "${SSH_OPTS[@]}" "$VM_HOST" "$@"; }

# -------------------------------------------------------------- control plane
say "Checking exe.dev access"
if [[ "$DRY_RUN" -eq 0 ]]; then
  exe ls --json >/dev/null 2>&1 \
    || die "cannot reach the exe.dev control plane. Run 'ssh exe.dev' once to register this key."
fi

vm_exists() {
  exe ls --json 2>/dev/null \
    | tr ',' '\n' \
    | grep -qE "\"name\"[[:space:]]*:[[:space:]]*\"$VM\""
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  say "(dry run) would check whether '$VM' exists with: ssh exe.dev ls --json"
elif vm_exists; then
  say "VM '$VM' exists"
  [[ "$CREATE" -eq 1 ]] && warn "--create ignored: '$VM' already exists"
else
  [[ "$CREATE" -eq 1 ]] || die "VM '$VM' not found. Pass --create to provision it."
  say "Creating VM '$VM' with scripts/exedev-setup.sh as its first-boot setup"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  \033[2m$ cat scripts/exedev-setup.sh | ssh exe.dev new --name %s --setup-script /dev/stdin\033[0m\n' "$VM"
  else
    # The setup script arrives on stdin, so the control plane never needs a
    # copy of the repository.
    ssh "${SSH_OPTS[@]}" exe.dev new --name "$VM" --setup-script /dev/stdin \
      < scripts/exedev-setup.sh
  fi
fi

if [[ -n "$CPU$MEMORY" ]]; then
  args=(resize "$VM")
  [[ -n "$CPU" ]]    && args+=("--cpu=$CPU")
  [[ -n "$MEMORY" ]] && args+=("--memory=$MEMORY")
  say "Resizing: ${args[*]}"
  run ssh "${SSH_OPTS[@]}" exe.dev "${args[@]}"
fi

# Pulling images and models needs general outbound access. 'integrations' only
# reaches exe.dev integration hosts, which is enough for --llm-gateway but not
# for Docker Hub, so widen it unless the operator has already chosen a policy.
if [[ "$DRY_RUN" -eq 0 ]]; then
  CURRENT_EGRESS="$(exe egress "$VM" 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ "$CURRENT_EGRESS" != *all* ]]; then
    say "Egress policy is '${CURRENT_EGRESS:-unknown}'; setting it to 'all' so image and model pulls work"
    exe egress "$VM" all || warn "could not change the egress policy; image pulls may fail"
  fi
fi

# ------------------------------------------------------------ wait for the VM
say "Waiting for $VM_HOST to accept SSH"
if [[ "$DRY_RUN" -eq 0 ]]; then
  for attempt in $(seq 1 60); do
    if on_vm true >/dev/null 2>&1; then
      say "SSH is up after ${attempt}0s at most"
      break
    fi
    sleep 10
    [[ "$attempt" -eq 60 ]] && die "$VM_HOST never answered; check 'ssh exe.dev ls'"
  done

  if on_vm test -f /etc/cved-setup-report.txt; then
    say "First-boot setup report:"
    on_vm cat /etc/cved-setup-report.txt | sed 's/^/    /'
    if on_vm grep -q '^FAILED' /etc/cved-setup-report.txt; then
      warn "some setup steps failed; see /var/log/cved-setup.log on the VM"
    fi
  else
    warn "no /etc/cved-setup-report.txt — this VM was not provisioned with scripts/exedev-setup.sh."
    warn "Installing the prerequisites now."
    on_vm 'sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
           sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
             rsync curl jq ffmpeg libgl1 libglib2.0-0' \
      || warn "prerequisite install failed; continuing"
  fi

  on_vm docker compose version >/dev/null 2>&1 \
    || die "docker compose is not available on $VM_HOST. Re-provision with scripts/exedev-setup.sh."
fi

# ------------------------------------------------------------------- transfer
say "Syncing the repository to $VM_HOST:$APP_DIR"
run ssh "${SSH_OPTS[@]}" "$VM_HOST" "sudo mkdir -p $APP_DIR && sudo chown -R \$(id -u):\$(id -g) /srv/cved"
if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '  \033[2m$ rsync -az --delete ... ./ %s:%s/\033[0m\n' "$VM_HOST" "$APP_DIR"
else
  rsync -az --delete \
    --exclude '.git/' \
    --exclude '.venv/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.ruff_cache/' \
    --exclude 'output/' \
    --exclude 'models/' \
    --exclude '*.onnx' \
    --exclude '*.engine' \
    --exclude '.DS_Store' \
    -e "ssh ${SSH_OPTS[*]}" \
    ./ "$VM_HOST:$APP_DIR/"
fi

# ---------------------------------------------------------------- environment
# compose.portable.yaml reads these from an .env file next to it, so the VM
# holds the deployment's configuration and a redeploy does not have to repeat
# the flags. No secrets are written: the local-model path needs none.
COMPOSE_ENV=$(cat <<EOF
# Written by scripts/exedev-deploy.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ). Edit and
# re-run 'docker compose -f compose.portable.yaml up -d' to change the deployment.
CVED_PORT=$SHARE_PORT
CVED_MEDIA_DIR=/srv/cved/media
CVED_LOG_JSON=true
CVED_DETECTOR=${CVED_DETECTOR:-yolox-nano}
CVED_MIN_EVENT_OBJECTS=${CVED_MIN_EVENT_OBJECTS:-2}
CVED_CONF_THRESHOLD=${CVED_CONF_THRESHOLD:-0.30}
EOF
)

if [[ "$WANT_REVIEW" -eq 0 ]]; then
  say "Review disabled; no model server will be started"
  COMPOSE_ENV+=$'\n'"CVED_REVIEW_ENABLED=false"
  COMPOSE_SERVICES=(detector)
elif [[ "$USE_GATEWAY" -eq 1 ]]; then
  say "Review will use exe.dev's managed LLM gateway (not a local model)"
  COMPOSE_ENV+=$'\n'"CVED_REVIEW_ENABLED=true"
  COMPOSE_ENV+=$'\n'"CVED_LLM_BASE_URL=https://llm.int.exe.xyz/v1"
  if [[ -n "$GATEWAY_MODEL" ]]; then
    COMPOSE_ENV+=$'\n'"CVED_LLM_VISION_MODEL=$GATEWAY_MODEL"
  else
    warn "no gateway model set. List them with:"
    warn "  ssh $VM_HOST curl -s https://llm.int.exe.xyz/v1/models"
    warn "then re-run with CVED_LLM_GATEWAY_MODEL=<id>"
  fi
  COMPOSE_SERVICES=(detector)
else
  say "Review will use a local Ollama with $VISION_MODEL"
  COMPOSE_ENV+=$'\n'"CVED_REVIEW_ENABLED=true"
  COMPOSE_ENV+=$'\n'"CVED_LLM_BASE_URL=http://ollama:11434/v1"
  COMPOSE_ENV+=$'\n'"CVED_LLM_VISION_MODEL=$VISION_MODEL"
  COMPOSE_SERVICES=(detector ollama model-pull)
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '  \033[2m$ write %s/.env\033[0m\n' "$APP_DIR"
else
  printf '%s\n' "$COMPOSE_ENV" | on_vm "cat > $APP_DIR/.env.deploy && mv $APP_DIR/.env.deploy $APP_DIR/.env"
fi

# ---------------------------------------------------------------- memory check
if [[ "$DRY_RUN" -eq 0 && "$WANT_REVIEW" -eq 1 && "$USE_GATEWAY" -eq 0 ]]; then
  MEM_GIB="$(on_vm "awk '/MemTotal/ {printf \"%d\", \$2/1048576}' /proc/meminfo" 2>/dev/null || echo 0)"
  if [[ "$MEM_GIB" -gt 0 && "$MEM_GIB" -lt 6 ]]; then
    warn "$VM_HOST has ${MEM_GIB} GiB of memory. A 3B vision model needs about 4 GiB"
    warn "on top of the detector. Either resize the VM:"
    warn "  ssh exe.dev resize $VM --cpu=4 --memory=8"
    warn "or use a smaller model (--model moondream) or --llm-gateway."
  fi
fi

# -------------------------------------------------------------------- build up
BUILD_ARGS=(-f compose.portable.yaml)
[[ -n "$PROFILE" ]] && BUILD_ARGS+=(--profile "$PROFILE")

say "Building the image on $VM_HOST (first build takes a few minutes)"
run ssh "${SSH_OPTS[@]}" "$VM_HOST" "cd $APP_DIR && docker compose ${BUILD_ARGS[*]} build detector"

say "Starting: ${COMPOSE_SERVICES[*]}${PROFILE:+ (+ profile $PROFILE)}"
if [[ -n "$PROFILE" ]]; then
  run ssh "${SSH_OPTS[@]}" "$VM_HOST" "cd $APP_DIR && docker compose ${BUILD_ARGS[*]} up -d"
else
  run ssh "${SSH_OPTS[@]}" "$VM_HOST" "cd $APP_DIR && docker compose ${BUILD_ARGS[*]} up -d ${COMPOSE_SERVICES[*]}"
fi

# ------------------------------------------------------------------- the proxy
say "Pointing the exe.dev HTTPS proxy at port $SHARE_PORT"
run ssh "${SSH_OPTS[@]}" exe.dev share port "$VM" "$SHARE_PORT"
if [[ "$MAKE_PUBLIC" -eq 1 ]]; then
  warn "Making https://$VM_HOST/ reachable without an exe.dev login."
  warn "Set CVED_API_KEY in $APP_DIR/.env before doing this on a real deployment."
  run ssh "${SSH_OPTS[@]}" exe.dev share set-public "$VM"
fi

# ------------------------------------------------------------------- health
if [[ "$DRY_RUN" -eq 0 ]]; then
  say "Waiting for the detector to report healthy"
  HEALTHY=0
  for attempt in $(seq 1 60); do
    if on_vm "curl -fsS --max-time 3 http://127.0.0.1:$SHARE_PORT/health" >/dev/null 2>&1; then
      HEALTHY=1
      break
    fi
    sleep 5
  done

  if [[ "$HEALTHY" -eq 1 ]]; then
    say "Healthy. Service state:"
    on_vm "curl -fsS http://127.0.0.1:$SHARE_PORT/health" \
      | python3 -c 'import json,sys
d = json.load(sys.stdin)
det = d.get("detector", {})
rev = d.get("review", {})
print(f"    version   {d.get(\"version\")}")
print(f"    detector  {det.get(\"name\")} on {\", \".join(det.get(\"providers\") or []) or \"cpu\"} (loaded={det.get(\"loaded\")})")
print(f"    review    enabled={rev.get(\"enabled\")} model={rev.get(\"model\")} url={rev.get(\"base_url\")}")
' 2>/dev/null || on_vm "curl -fsS http://127.0.0.1:$SHARE_PORT/health" | head -c 400
  else
    warn "the detector did not become healthy. Logs:"
    on_vm "cd $APP_DIR && docker compose -f compose.portable.yaml logs --tail 40 detector" || true
    die "deployment incomplete"
  fi

  if [[ "$WANT_REVIEW" -eq 1 && "$USE_GATEWAY" -eq 0 ]]; then
    say "Model download progress (model-pull exits when the model is ready):"
    on_vm "cd $APP_DIR && docker compose -f compose.portable.yaml logs --tail 5 model-pull" || true
  fi
fi

cat <<EOF

$(say "Deployed")

  Console   https://$VM_HOST/
  API docs  https://$VM_HOST/docs
  Health    https://$VM_HOST/health

  Logs      ssh $VM_HOST 'cd $APP_DIR && docker compose -f compose.portable.yaml logs -f detector'
  Restart   ssh $VM_HOST 'cd $APP_DIR && docker compose -f compose.portable.yaml restart detector'
  Stop      ssh $VM_HOST 'cd $APP_DIR && docker compose -f compose.portable.yaml down'
  Footage   scp yourvideo.mp4 $VM_HOST:/srv/cved/media/    (mounted read-only at /media)

  Redeploy after a code change: re-run this script. It rsyncs, rebuilds and
  restarts; clips and events.db live in a Docker volume and are kept.

EOF
