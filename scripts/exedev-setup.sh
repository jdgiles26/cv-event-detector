#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# exe.dev first-boot setup script for a CV Event Detector VM.
#
# The exeuntu image runs /exe.dev/setup once, on first boot, before anything
# else is on the machine. Provision a VM with it:
#
#   cat scripts/exedev-setup.sh | ssh exe.dev new --name cved --setup-script /dev/stdin
#
# or make it the default for every new VM:
#
#   cat scripts/exedev-setup.sh | ssh exe.dev defaults write dev.exe new.setup-script
#
# A setup script that exits non-zero leaves the VM in a bad state, so every
# step here is guarded and the script always exits 0. What actually failed is
# recorded in /var/log/cved-setup.log and summarised in
# /etc/cved-setup-report.txt, which `scripts/exedev-deploy.sh` reads.

set -uo pipefail

LOG=/var/log/cved-setup.log
REPORT=/etc/cved-setup-report.txt
DATA_DIR=/srv/cved
APP_DIR=/srv/cved/app

exec > >(tee -a "$LOG") 2>&1
echo "=== cved setup starting $(date -Is) ==="

export DEBIAN_FRONTEND=noninteractive
STATUS=()

note() { echo "[cved-setup] $*"; }
record() { STATUS+=("$1"); }

step() {
  local label="$1"; shift
  note "--- $label"
  if "$@"; then
    record "ok       $label"
    return 0
  fi
  note "!!! $label FAILED (continuing)"
  record "FAILED   $label"
  return 1
}

# ---------------------------------------------------------------- apt packages
# ffmpeg lets the detector transcode clips to browser-playable H.264 when it
# runs natively; the others are for the native (non-Docker) fallback path and
# for the deploy script's own health checks.
apt_install() {
  apt-get update -qq || return 1
  apt-get install -y -qq --no-install-recommends \
    ca-certificates curl jq rsync tini \
    ffmpeg libgl1 libglib2.0-0 \
    python3 python3-venv python3-pip
}
step "apt packages" apt_install

# ----------------------------------------------------------------------- docker
# exeuntu ships Docker. Install it from the official convenience script only if
# it is genuinely absent, and never fail the boot over it.
if command -v docker >/dev/null 2>&1; then
  record "ok       docker present ($(docker --version 2>/dev/null | head -1))"
else
  install_docker() {
    curl -fsSL --max-time 120 https://get.docker.com -o /tmp/get-docker.sh || return 1
    sh /tmp/get-docker.sh || return 1
    rm -f /tmp/get-docker.sh
  }
  step "install docker" install_docker
fi

if docker compose version >/dev/null 2>&1; then
  record "ok       docker compose plugin present"
else
  step "install docker compose plugin" apt-get install -y -qq docker-compose-plugin
fi

step "enable docker at boot" systemctl enable --now docker

# ------------------------------------------------------------------ directories
# /srv/cved is on the VM's persistent NVMe disk and survives reboots. The
# deploy script rsyncs the repository into $APP_DIR and the compose stack keeps
# clips, keyframes and events.db in the named volume.
make_dirs() {
  mkdir -p "$DATA_DIR" "$APP_DIR" "$DATA_DIR/media" "$DATA_DIR/output" || return 1
  chmod 0755 "$DATA_DIR"
}
step "create $DATA_DIR" make_dirs

# ------------------------------------------------------------------ swap space
# A 2 vCPU / 4 GiB exe.dev VM running a quantized vision model alongside the
# detector benefits from swap headroom during model load. Skipped when the VM
# already has swap, and never fatal.
add_swap() {
  if [ "$(swapon --show --noheadings 2>/dev/null | wc -l)" -gt 0 ]; then
    note "swap already configured"
    return 0
  fi
  # Leave no half-made swapfile behind if any step is refused (which is what
  # happens in an unprivileged container, where swapon is not permitted).
  cleanup() { swapoff /swapfile 2>/dev/null; rm -f /swapfile; return 1; }
  fallocate -l 4G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=4096 || cleanup || return 1
  chmod 600 /swapfile || cleanup || return 1
  mkswap /swapfile >/dev/null || cleanup || return 1
  swapon /swapfile || cleanup || return 1
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  # Prefer RAM, but allow swap rather than an OOM kill mid-inference.
  sysctl -w vm.swappiness=10 >/dev/null || true
}
step "4 GiB swap file" add_swap

# ---------------------------------------------------------------------- report
{
  echo "cved setup report — $(date -Is)"
  echo "host: $(hostname)"
  echo "kernel: $(uname -sr)"
  echo "cpus: $(nproc)  memory: $(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
  echo "disk: $(df -h / | awk 'NR==2 {print $4" free of "$2}')"
  echo
  printf '%s\n' "${STATUS[@]}"
} > "$REPORT"

cat "$REPORT"
echo "=== cved setup finished $(date -Is) ==="

# Always succeed: a failed step is reported, not a broken VM.
exit 0
