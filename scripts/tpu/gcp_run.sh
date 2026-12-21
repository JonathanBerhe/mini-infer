#!/usr/bin/env bash
# Create an ephemeral Spot GCP TPU VM, run TorchTPU parity + XProf profiling,
# copy traces back locally, and ALWAYS delete the VM on exit.
#
# Defaults are set for minimal cost (~0.20 EUR per 20-min run on Spot v5e):
#   PROJECT=mini-infer
#   ZONE=europe-west4-a
#   ACCEL=v5litepod-1   (or v6e-1 for Trillium)
#   TIMEOUT_SEC=1200    (20-minute hard cap on the remote run)
#
# Usage:
#   bash scripts/tpu/gcp_run.sh
#   ACCEL=v6e-1 bash scripts/tpu/gcp_run.sh --compile

set -euo pipefail

PROJECT="${PROJECT:-mini-infer}"
ACCEL="${ACCEL:-v5litepod-1}"
SPOT="${SPOT:-1}"
NPROC="${NPROC:-1}"
SCRIPT="${SCRIPT:-scripts/tpu/run_torchtpu_e2e.py}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.15.0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-1200}"
RUN_ID="$(date +%Y%m%d-%H%M%S)"
VM_NAME="mini-infer-tpu-${RUN_ID}"
LOCAL_TRACE_DIR="${LOCAL_TRACE_DIR:-tpu_traces/${RUN_ID}}"
EXTRA_ARGS=("$@")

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

TARBALL="/tmp/${VM_NAME}.tar.gz"
ACTIVE_ZONE=""

cleanup() {
  local exit_code=$?
  rm -f "$TARBALL"
  if [[ -n "$ACTIVE_ZONE" ]]; then
    echo "==> Deleting TPU VM ${VM_NAME} in ${ACTIVE_ZONE} (preventing idle spend)..."
    gcloud compute tpus tpu-vm delete "$VM_NAME" \
      --project="$PROJECT" \
      --zone="$ACTIVE_ZONE" \
      --quiet || true
  fi
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

echo "==> Packaging local repo into ${TARBALL}..."
COPYFILE_DISABLE=1 tar -czf "$TARBALL" \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.mypy_cache' \
  --exclude='.pytest_cache' \
  --exclude='.ruff_cache' \
  --exclude='tpu_traces' \
  -C "$(pwd)" .

for candidate_zone in "${ZONES[@]}"; do
  echo "==> Creating TPU VM ${VM_NAME} (accel=${ACCEL}, runtime=${RUNTIME}, zone=${candidate_zone}, spot=${SPOT})..."
  if gcloud compute tpus tpu-vm create "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$candidate_zone" \
    --accelerator-type="$ACCEL" \
    --version="$RUNTIME" \
    ${SPOT_FLAG[@]+"${SPOT_FLAG[@]}"}; then
    ACTIVE_ZONE="$candidate_zone"
    ZONE="$candidate_zone"
    break
  fi
  echo "==> Create failed in ${candidate_zone}; trying next zone..."
done

if [[ -z "$ACTIVE_ZONE" ]]; then
  echo "ERROR: Could not create ${ACCEL} in any of: ${ZONES[*]}" >&2
  exit 1
fi

echo "==> Uploading repo archive to ${VM_NAME}..."
gcloud compute tpus tpu-vm scp "$TARBALL" "${VM_NAME}:/tmp/mini-infer.tar.gz" \
  --project="$PROJECT" \
  --zone="$ZONE"

echo "==> Installing TorchTPU and running E2E parity + profiler (timeout=${TIMEOUT_SEC}s)..."
REMOTE_INNER='
  set -euo pipefail
  TORCH_SPEC="$1"
  NPROC="$2"
  SCRIPT="$3"
  shift 3
  mkdir -p ~/mini-infer /tmp/tpu_profile
  tar -xzf /tmp/mini-infer.tar.gz -C ~/mini-infer
  cd ~/mini-infer
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  uv venv --python 3.11 .venv
  source .venv/bin/activate
  uv pip install torch_tpu "$TORCH_SPEC" --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
  uv pip install jax transformers fastapi uvicorn pydantic safetensors huggingface_hub
  uv pip install --no-deps -e .
  set +e
  if [[ "$NPROC" -gt 1 ]]; then
    python -m torch.tpu.distributed > /tmp/tpu_dist_env.sh || true
    cat /tmp/tpu_dist_env.sh
    set -a
    source /tmp/tpu_dist_env.sh || true
    set +a
    export TORCH_TPU_SPMD_HANDSHAKE_STAGE=COMPILE_STAGE
    torchrun --nproc_per_node="$NPROC" "$SCRIPT" --profile-dir /tmp/tpu_profile "$@"
  else
    python "$SCRIPT" --profile-dir /tmp/tpu_profile "$@"
  fi
  RUN_STATUS=$?
  set -e
  if [[ -d /tmp/plugins/profile ]]; then
    cp -r /tmp/plugins/profile /tmp/tpu_profile/xprof_xplanes || true
  fi
  tar -czf /tmp/tpu_profile.tar.gz -C /tmp tpu_profile || true
  exit "$RUN_STATUS"
'
printf -v REMOTE_CMD 'timeout %q bash -lc %q _ %q %q %q' \
  "$TIMEOUT_SEC" "$REMOTE_INNER" "$TORCH_SPEC" "$NPROC" "$SCRIPT"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  for extra_arg in "${EXTRA_ARGS[@]}"; do
    printf -v REMOTE_CMD '%s %q' "$REMOTE_CMD" "$extra_arg"
  done
fi

SSH_STATUS=0
gcloud compute tpus tpu-vm ssh "$VM_NAME" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --command="$REMOTE_CMD" || SSH_STATUS=$?

mkdir -p "$LOCAL_TRACE_DIR"
echo "==> Downloading XProf traces to ${LOCAL_TRACE_DIR}..."
if gcloud compute tpus tpu-vm scp "${VM_NAME}:/tmp/tpu_profile.tar.gz" "${LOCAL_TRACE_DIR}/tpu_profile.tar.gz" \
  --project="$PROJECT" \
  --zone="$ZONE"; then
  tar -xzf "${LOCAL_TRACE_DIR}/tpu_profile.tar.gz" -C "$LOCAL_TRACE_DIR"
  rm -f "${LOCAL_TRACE_DIR}/tpu_profile.tar.gz"
  echo "==> Traces saved to ${LOCAL_TRACE_DIR}/tpu_profile (inspect with: xprof --logdir=${LOCAL_TRACE_DIR}/tpu_profile)"
else
  echo "==> Warning: could not download /tmp/tpu_profile.tar.gz from ${VM_NAME}" >&2
fi

exit "$SSH_STATUS"
