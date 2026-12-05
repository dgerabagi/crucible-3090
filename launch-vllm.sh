#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash launch-vllm.sh [off|mtp1|mtp2|mtp3|dflash3|dflash5|dflash7]'
    exit 0
fi
if (( $# > 1 )); then
    echo 'Pass one draft mode. See --help.' >&2
    exit 2
fi

mode=${1:-off}
: "${MODEL_PATH:?Set MODEL_PATH to the local W4A16-FP8PLE checkpoint directory}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
# CUSTOM_ALLREDUCE=1 keeps vLLM's custom all-reduce (the cards write into each other's memory); it needs peer access,
# NCCL_P2P_DISABLE=0 (NVLink, or PCIe with a P2P driver and NCCL_P2P_LEVEL).
allreduce=(--disable-custom-all-reduce)
if [[ ${CUSTOM_ALLREDUCE:-0} == 1 ]]; then
    [[ $NCCL_P2P_DISABLE == 0 ]] || { echo 'CUSTOM_ALLREDUCE=1 needs NCCL_P2P_DISABLE=0.' >&2; exit 2; }
    allreduce=()
fi
args=(serve "$MODEL_PATH" --host 127.0.0.1 --port "${PORT:-8000}"
      --served-model-name "${MODEL_ALIAS:-qwen4-35b-a3b}"
      --trust-remote-code --dtype bfloat16 --tensor-parallel-size 2
      "${allreduce[@]}" --engram-config.disk_offload false
      --engram-config.cpu_offload true --engram-config.use_thp "${USE_THP:-true}"
      --max-model-len "${CONTEXT:-131072}" --max-num-seqs "${MAX_SEQS:-8}"
      --max-num-batched-tokens "${BATCH_TOKENS:-4096}"
      --gpu-memory-utilization "${GPU_MEMORY:-0.94}" --kv-cache-dtype "${KV_DTYPE:-fp8}"
      --enable-prefix-caching --enable-prompt-tokens-details --disable-log-requests
      --limit-mm-per-prompt '{"image":4,"video":0}'
      --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)

case "$mode" in
    off) ;;
    mtp[123])
        args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${mode: -1},\"index_share_for_mtp_iteration\":true}")
        ;;
    dflash[357])
        : "${DRAFT_PATH:?Set DRAFT_PATH to the local DFlash2 checkpoint directory}"
        export QWEN4_DFLASH_TAP=mix
        draft_config=$(python3 - "$DRAFT_PATH" "${mode: -1}" <<'PY'
import json
import sys

print(json.dumps({
    "method": "dflash",
    "model": sys.argv[1],
    "num_speculative_tokens": int(sys.argv[2]),
    "kv_cache_dtype": "bfloat16",
}))
PY
        )
        args+=(--speculative-config "$draft_config")
        BLOCK_SIZE=${BLOCK_SIZE:-2304}
        ;;
    *) echo 'Unknown draft mode. See --help.' >&2; exit 2 ;;
esac
if [[ -n ${BLOCK_SIZE:-} ]]; then args+=(--block-size "$BLOCK_SIZE"); fi
if [[ -n ${COMPILATION_CONFIG:-} ]]; then args+=(--compilation-config "$COMPILATION_CONFIG"); fi

exec "${VLLM_BIN:-vllm}" "${args[@]}"
