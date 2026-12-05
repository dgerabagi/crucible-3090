# Optional raw host all-reduce

Stock NCCL stays the default. `HOST_ALLREDUCE=raw` is an explicit, experimental opt-in for the
PCIe RTX 3090 pair: tensor-parallel all-reduces of at most 262144 bytes (BF16, FP16, FP32) go
through a mapped pinned-host kernel (4 CTAs, 256 threads); larger or unsupported inputs use NCCL.
This public route has not been independently qualified for throughput, so no speedup is claimed.

Requirements and refusals:

- `runtime/setup_vllm.py` has prepared `VLLM_RUNTIME_CACHE` with the pinned image.
- Two distinct RTX 3090 cards and `NCCL_P2P_DISABLE=1` (the launcher default).
- `off` and `mtp` modes only. DFlash modes are refused with `HOST_ALLREDUCE=raw`.
- Weights and every other launcher setting are unchanged.

## 1. Build without GPUs or network

    VLLM_RUNTIME_CACHE=/path/to/cache python3 runtime/setup_hostar.py build

This compiles the extension inside the pinned image with networking unshared, no NVIDIA device
nodes, an empty `CUDA_VISIBLE_DEVICES` and at most two compiler jobs, then reloads it with every
build file read-only to show that serving cannot rebuild it. Results live in
`$VLLM_RUNTIME_CACHE/hostar/v1-<identity>/`. Model startup never compiles; it refuses a missing,
stale or modified build.

## 2. Qualify the GPU pair during a manual idle window

The smoke test needs both selected cards to itself. Before starting it, stop every job using
those cards yourself and keep them idle until it finishes (about six minutes at most). The tool
refuses to start if either card has a compute process. It never stops, kills or restarts
processes, never changes power limits (it reads them and requires them unchanged), and does not
talk to schedulers or leases.

    CUDA_VISIBLE_DEVICES=<card-a>,<card-b> VLLM_RUNTIME_CACHE=/path/to/cache python3 runtime/setup_hostar.py smoke

It compares raw results bit-for-bit with NCCL and checks fallbacks, CUDA graph replay and startup
consensus. It then waits up to 30 seconds for both cards to show no compute processes and only
after that writes `smoke-<pair>.json`. A failed or interrupted run leaves a non-passing receipt.

## 3. Serve

    HOST_ALLREDUCE=raw CUDA_VISIBLE_DEVICES=<card-a>,<card-b> VLLM_RUNTIME_CACHE=/path/to/cache VLLM_BIN=$PWD/runtime/vllm MODEL_PATH=/path/to/checkpoint bash launch-vllm.sh mtp1

The launcher refuses before starting the model when the source, stock communicator, build,
image, driver version or card pair (in order) differ from a passing receipt. Rerun the smoke
after a driver update or a change of cards.

Each raw launch prints a fresh progress directory. Its JSON lines are once-per-second copies of
the per-CTA sequence numbers the GPUs publish; growing `min_by_rank` values show that the raw path
ran. If startup consensus fell back to NCCL, the directory stays empty.

Licensing: see `NOTICE`.
