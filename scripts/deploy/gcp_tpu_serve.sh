#!/usr/bin/env bash
# Manage a Google Cloud TPU VM that runs `mini_infer.api.server` as a systemd
# service behind LiteLLM Proxy (ADR-069).
#
# Use this worker for scheduled daytime overflow or large models that do not
# fit on local GPUs. Stop the VM outside work hours so compute billing pauses
# while the disk and persistent XLA compilation cache remain intact.
#
# Commands:
#   create   Create the TPU VM, upload mini-infer, install TorchTPU, start service
#   start    Start a stopped TPU VM (the systemd service boots automatically)
#   stop     Stop the TPU VM to pause compute charges
#   tunnel   Forward local port (default 8001) to the worker over SSH
#   status   Show VM state and query /health on the worker
#   delete   Delete the TPU VM permanently
#
# Example:
#   MINI_INFER_API_KEY=<secret> \
#   MINI_INFER_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
#   PROJECT=my-gcp-project \
#     bash scripts/deploy/gcp_tpu_serve.sh create

set -euo pipefail

CMD="${1:-}"
if [[ -z "$CMD" ]]; then
  echo "Usage: bash scripts/deploy/gcp_tpu_serve.sh <create|start|stop|tunnel|status|delete>" >&2
  exit 1
fi

PROJECT="${PROJECT:-mini-infer}"
ACCEL="${ACCEL:-v5litepod-1}"
VM_NAME="${VM_NAME:-mini-infer-tpu-worker}"
SPOT="${SPOT:-1}"
MINI_INFER_MODEL="${MINI_INFER_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
MINI_INFER_SERVED_MODEL_NAME="${MINI_INFER_SERVED_MODEL_NAME:-$MINI_INFER_MODEL}"
MINI_INFER_HOST="${MINI_INFER_HOST:-127.0.0.1}"
MINI_INFER_PORT="${MINI_INFER_PORT:-8000}"
MINI_INFER_ATTENTION_BACKEND="${MINI_INFER_ATTENTION_BACKEND:-tpu_pallas}"
MINI_INFER_TPU_COMPILE="${MINI_INFER_TPU_COMPILE:-1}"
MINI_INFER_PREFIX_CACHE="${MINI_INFER_PREFIX_CACHE:-1}"
MINI_INFER_NUM_BLOCKS="${MINI_INFER_NUM_BLOCKS:-1024}"
MINI_INFER_API_KEY="${MINI_INFER_API_KEY:-}"
HF_TOKEN="${HF_TOKEN:-}"

TARBALL=""
ENVFILE=""

if [[ -n "${ZONE:-}" ]]; then
  ZONES=("$ZONE")
elif [[ "$ACCEL" == v6e-* ]]; then
  ZONES=(europe-west4-a us-east1-d us-central1-a us-east5-b)
else
  ZONES=(us-south1-a us-west4-a europe-west4-b europe-west4-a us-central1-a us-west1-c)
fi

if [[ -z "${RUNTIME:-}" ]]; then
  if [[ "$ACCEL" == v6e-* ]]; then
    RUNTIME="v2-alpha-tpuv6e"
  else
    RUNTIME="v2-alpha-tpuv5-lite"
  fi
fi

SPOT_FLAG=()
if [[ "$SPOT" == "1" ]]; then
  SPOT_FLAG=(--spot)
fi

cleanup_tmp() {
  rm -f -- "$TARBALL" "$ENVFILE"
}

write_systemd_env() {
  local key="$1"
  local val="$2"
  case "$val" in
    *$'\n'*|*$'\r'*)
      echo "ERROR: ${key} must not contain newline characters." >&2
      exit 1
      ;;
  esac
  val="${val//\\/\\\\}"
  val="${val//\"/\\\"}"
  val="${val//\$/\\\$}"
  val="${val//\`/\\\`}"
  printf '%s="%s"\n' "$key" "$val"
}

require_zone() {
  if [[ -z "${ZONE:-}" ]]; then
    echo "ERROR: set ZONE=<zone> for ${CMD} (for example ZONE=europe-west4-a)." >&2
    exit 1
  fi
}

create_worker() {
  if [[ -z "$MINI_INFER_API_KEY" ]]; then
    echo "ERROR: set MINI_INFER_API_KEY before creating a TPU worker." >&2
    exit 1
  fi

  umask 077
  TARBALL="$(mktemp "${TMPDIR:-/tmp}/mini-infer-src.XXXXXX")"
  ENVFILE="$(mktemp "${TMPDIR:-/tmp}/mini-infer-worker-env.XXXXXX")"
  trap cleanup_tmp EXIT INT TERM

  echo "==> Packaging repository into ${TARBALL}..."
  COPYFILE_DISABLE=1 tar -czf "$TARBALL" \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='.mypy_cache' \
    --exclude='.pytest_cache' \
    --exclude='.ruff_cache' \
    --exclude='tpu_traces' \
    -C "$(pwd)" .

  {
    write_systemd_env MINI_INFER_MODEL "$MINI_INFER_MODEL"
    write_systemd_env MINI_INFER_SERVED_MODEL_NAME "$MINI_INFER_SERVED_MODEL_NAME"
    write_systemd_env MINI_INFER_HOST "$MINI_INFER_HOST"
    write_systemd_env MINI_INFER_PORT "$MINI_INFER_PORT"
    write_systemd_env MINI_INFER_ATTENTION_BACKEND "$MINI_INFER_ATTENTION_BACKEND"
    write_systemd_env MINI_INFER_TPU_COMPILE "$MINI_INFER_TPU_COMPILE"
    write_systemd_env MINI_INFER_PREFIX_CACHE "$MINI_INFER_PREFIX_CACHE"
    write_systemd_env MINI_INFER_NUM_BLOCKS "$MINI_INFER_NUM_BLOCKS"
    write_systemd_env MINI_INFER_API_KEY "$MINI_INFER_API_KEY"
    write_systemd_env HF_TOKEN "$HF_TOKEN"
    write_systemd_env XLA_PERSISTENT_CACHE_PATH "/var/cache/mini-infer/xla"
  } > "$ENVFILE"

  local active_zone=""
  for candidate_zone in "${ZONES[@]}"; do
    echo "==> Creating TPU VM ${VM_NAME} (accel=${ACCEL}, runtime=${RUNTIME}, zone=${candidate_zone}, spot=${SPOT})..."
    if gcloud compute tpus tpu-vm create "$VM_NAME" \
      --project="$PROJECT" \
      --zone="$candidate_zone" \
      --accelerator-type="$ACCEL" \
      --version="$RUNTIME" \
      ${SPOT_FLAG[@]+"${SPOT_FLAG[@]}"}; then
      active_zone="$candidate_zone"
      ZONE="$candidate_zone"
      break
    fi
    echo "==> Create failed in ${candidate_zone}; trying next zone..."
  done

  if [[ -z "$active_zone" ]]; then
    echo "ERROR: could not create ${ACCEL} in any of: ${ZONES[*]}" >&2
    exit 1
  fi

  echo "==> Uploading source archive and worker environment to ${VM_NAME} (${ZONE})..."
  gcloud compute tpus tpu-vm scp "$TARBALL" "${VM_NAME}:/tmp/mini-infer.tar.gz" \
    --project="$PROJECT" \
    --zone="$ZONE"
  gcloud compute tpus tpu-vm scp "$ENVFILE" "${VM_NAME}:/tmp/worker.env" \
    --project="$PROJECT" \
    --zone="$ZONE"

  echo "==> Installing TorchTPU and enabling mini-infer-worker.service..."
  gcloud compute tpus tpu-vm ssh "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --command="bash -lc '
      set -euo pipefail
      sudo mkdir -p /opt/mini-infer /etc/mini-infer /var/cache/mini-infer/xla
      sudo chown -R \"\$(whoami)\":\"\$(whoami)\" /opt/mini-infer /var/cache/mini-infer
      tar -xzf /tmp/mini-infer.tar.gz -C /opt/mini-infer
      rm -f /tmp/mini-infer.tar.gz

      sudo mv /tmp/worker.env /etc/mini-infer/worker.env
      sudo chmod 600 /etc/mini-infer/worker.env
      sudo chown root:root /etc/mini-infer/worker.env

      cd /opt/mini-infer
      if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
      fi
      export PATH=\"\$HOME/.local/bin:\$PATH\"
      uv venv --python 3.11 .venv
      source .venv/bin/activate
      uv pip install \"torch>=2.15,<2.16\" torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
      uv pip install jax transformers fastapi \"uvicorn[standard]\" pydantic safetensors huggingface_hub
      uv pip install --no-deps -e .

      USER_NAME=\"\$(whoami)\"
      sudo tee /etc/systemd/system/mini-infer-worker.service >/dev/null <<UNIT
[Unit]
Description=mini-infer TPU worker
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=\${USER_NAME}
WorkingDirectory=/opt/mini-infer
EnvironmentFile=/etc/mini-infer/worker.env
ExecStart=/opt/mini-infer/.venv/bin/python -m mini_infer.api.server
LimitMEMLOCK=infinity
LimitNOFILE=1048576
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

      sudo systemctl daemon-reload
      sudo systemctl enable --now mini-infer-worker.service
      sudo systemctl status mini-infer-worker.service --no-pager || true
    '"

  echo "==> TPU worker ${VM_NAME} is deployed in zone ${ZONE}."
  echo "    Forward port locally with: PROJECT=${PROJECT} ZONE=${ZONE} VM_NAME=${VM_NAME} bash scripts/deploy/gcp_tpu_serve.sh tunnel 8001"
}

start_worker() {
  require_zone
  echo "==> Starting TPU VM ${VM_NAME} in ${ZONE}..."
  gcloud compute tpus tpu-vm start "$VM_NAME" --project="$PROJECT" --zone="$ZONE"
}

stop_worker() {
  require_zone
  echo "==> Stopping TPU VM ${VM_NAME} in ${ZONE}..."
  gcloud compute tpus tpu-vm stop "$VM_NAME" --project="$PROJECT" --zone="$ZONE"
}

tunnel_worker() {
  require_zone
  local local_port="${2:-8001}"
  echo "==> Forwarding 127.0.0.1:${local_port} -> ${VM_NAME}:127.0.0.1:${MINI_INFER_PORT} (${ZONE})..."
  exec gcloud compute tpus tpu-vm ssh "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    -- -N -L "127.0.0.1:${local_port}:127.0.0.1:${MINI_INFER_PORT}"
}

status_worker() {
  require_zone
  gcloud compute tpus tpu-vm describe "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --format="value(name,state,acceleratorType,networkEndpoints[0].ipAddress)"
  gcloud compute tpus tpu-vm ssh "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --command="curl -fsS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:${MINI_INFER_PORT}/health" || true
}

delete_worker() {
  require_zone
  echo "==> Deleting TPU VM ${VM_NAME} in ${ZONE}..."
  gcloud compute tpus tpu-vm delete "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet
}

case "$CMD" in
  create) create_worker ;;
  start) start_worker ;;
  stop) stop_worker ;;
  tunnel) tunnel_worker "$@" ;;
  status) status_worker ;;
  delete) delete_worker ;;
  *)
    echo "Unknown command: ${CMD}. Expected create, start, stop, tunnel, status, or delete." >&2
    exit 1
    ;;
esac
