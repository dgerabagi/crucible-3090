#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash launch-llama.sh [replica|layer|tensor] [0|3|5|7]'
    exit 0
fi
if (( $# > 2 )); then
    echo 'Pass a layout and draft depth. See --help.' >&2
    exit 2
fi

layout=${1:-replica}
depth=${2:-0}
: "${MODEL_PATH:?Set MODEL_PATH to the target GGUF or first shard}"
case "$layout" in
    replica) split=none; default_devices=0; default_slots=1 ;;
    layer|tensor) split=$layout; default_devices=0,1; default_slots=6 ;;
    *) echo 'Unknown layout. See --help.' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$default_devices}
if [[ $layout == replica && $CUDA_VISIBLE_DEVICES == *,* ]]; then
    echo 'Each replica needs exactly one visible GPU. Start the second on a separate port.' >&2
    exit 2
fi
if [[ $layout != replica && ! $CUDA_VISIBLE_DEVICES =~ ^[^,]+,[^,]+$ ]]; then
    echo 'A split layout needs two visible GPUs.' >&2
    exit 2
fi

slots=${SLOTS:-$default_slots}
context=${CONTEXT:-131072}
if [[ ! $slots =~ ^[1-9][0-9]{0,2}$ || ! $context =~ ^[1-9][0-9]{0,7}$ ]]; then
    echo 'SLOTS and CONTEXT must be positive decimal integers.' >&2
    exit 2
fi
pool_tokens=${POOL_TOKENS:-$((slots * context))}
kv_dtype=${KV_DTYPE:-q8_0}
args=(-m "$MODEL_PATH" --alias "${MODEL_ALIAS:-qwen4-35b-a3b}"
      --host 127.0.0.1 --port "${PORT:-8000}" --parallel "$slots" --ctx-size "$pool_tokens"
      -ctk "$kv_dtype" -ctv "$kv_dtype" --no-context-shift -ngl 99
      --split-mode "$split" --fit off --lazy-mode "${LAZY_MODE:-auto}"
      -ot "${TENSOR_OVERRIDE:-per_layer_token_embd=CPU}" -t "${THREADS:-1}"
      -tb "${BATCH_THREADS:-24}" -b "${BATCH_TOKENS:-2048}" -ub "${MICRO_BATCH_TOKENS:-512}"
      --poll 100 -bs -fa on --cache-ram "${CACHE_RAM_MIB:-4096}"
      --no-cache-idle-slots --metrics --slots --jinja --no-webui)
if (( slots > 1 )); then args+=(--kv-unified --kv-unified-per-slot "$context"); fi
if [[ $layout != replica ]]; then args+=(--tensor-split "${TENSOR_SPLIT:-1,1}"); fi
if [[ -n ${PLE_PATH:-} ]]; then args+=(--ple "$PLE_PATH"); fi
if [[ -n ${LOAD_MODE:-} ]]; then args+=(--load-mode "$LOAD_MODE"); fi

case "$depth" in
    0) args+=(--spec-type none) ;;
    3|5|7)
        : "${DRAFT_PATH:?Set DRAFT_PATH to the local Q4_0 or Q8_0 DFlash2 GGUF}"
        args+=(--spec-type draft-dflash2 -md "$DRAFT_PATH" --spec-draft-ngl 99 --spec-draft-n-max "$depth")
        ;;
    *) echo 'Unknown draft depth. See --help.' >&2; exit 2 ;;
esac

exec "${LLAMA_SERVER:-llama-server}" "${args[@]}"
