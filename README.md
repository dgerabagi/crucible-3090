# Crucible 3090

Crucible serves Qwen4-35B-A3B on two 24 GiB RTX 3090s over PCIe, with eight scheduler slots, 131,072-token context, native two-token MTP drafting and pinned sm_86 overlays: eight on the stock driver, five with PCIe peer-to-peer. The reference cards run at **350 W each** with no NVLink. The default launch needs no peer access; the reference machine has served the peer-to-peer profile since 6 December 2026.

- **Stock driver → PCIe peer-to-peer.** With the P2P open kernel modules and FlashInfer's PCIe IPC all-reduce, eight growing 54K–130K conversations rose from **549.41 to 609.73 tok/s (+11.0%)**, and six from **486.37 to 551.51 (+13.4%)**. All twelve stages of the qualification run passed on this profile, which the reference machine has served since 6 December 2026. [P2P measurements](RESULTS.md#pcie-peer-to-peer-screens-5-december-2026)
- **Raw MTP1 → overlays and MTP2.** At eight growing 54K/90K/114K conversations, aggregate output rose from **435.25 to 549.41 tok/s (+26.2%)**. Median per-conversation decode rose from **85.29 to 98.07 tok/s**, and all six warm rounds kept their cache. One 90K conversation decodes at **278–289 tok/s, up from 182–206**. Quality, tool, vision and Hermes checks passed, along with 28/28 Java and 16/16 public coding jobs. [Before and after](RESULTS.md#overlays-and-mtp-2-5-december-2026)
- **Previous installed profile → Crucible.** At eight offered 90K conversations, aggregate output rose from **492.37 to 785.27 tok/s (+59.5%)** in the second warm wave. The installed profile reached six active sequences and Crucible reached eight. This screening comparison includes all profile changes and used different harness and counter-settling revisions.
- **Tuned stock → raw, same eight-slot settings.** At eight growing 54K/90K/114K conversations, aggregate output rose from **359.06 to 435.25 tok/s (+21.2%)**. Median per-conversation decode after the first output rose from **78.89 to 85.29 tok/s**. Both retained all six warm rounds. [Benchmark results and qualification](RESULTS.md)

## Connect another harness

Use an OpenAI-compatible Chat Completions client with the launcher's base URL, model alias and a nonempty API-key placeholder. With the launch command below these are `http://127.0.0.1:8000/v1`, `qwen4-35b-a3b` and `local`. The service accepts native tool calls, streaming and image content. A remote client needs an SSH forward to the loopback listener. Reuse the running listener rather than loading another copy of the model.

The inference service can supply an agent harness such as Hermes. Hermes provides its own agent loop, tools and workspace; it connects to this service as a custom OpenAI-compatible provider.

## Requirements

Use x86-64 Linux, Bash, Python 3.10 or newer, an existing NVIDIA driver compatible with CUDA 13.2, Git, and the Hugging Face `hf` CLI. GPU memory sampling uses `nvidia-smi`. The launchers run in the foreground and bind to `127.0.0.1`. Stop the server in its terminal before switching configurations. Check that the chosen devices and ports are available before launch.

## Build, qualify the GPU pair, and serve

The [Tech2wild W4A16-FP8PLE checkpoint](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) uses `--trust-remote-code`. Review the pinned checkpoint code before serving it. The setup script verifies the official vLLM image at build `f247de72ba79b767ef778ec3b8ae042f77f56c13` (`0.1.dev26393+gf247de72b`) and all registry layers before unpacking with pinned umoci 0.6.0. Use a filesystem with about 35 GiB available for the image cache and its unpacked root, plus room for model files and runtime caches. The image contains the CUDA toolkit. The host provides the driver libraries and selected GPU devices.

Install or make available `curl` and a version of `bwrap` supporting `--disable-userns` and `--size`. The host must permit Bubblewrap user namespaces. Setup and serving run as the current user without a Docker daemon. The launcher uses the host network for its loopback endpoint, and mounts the checkpoint and image read-only.

```bash
git clone https://github.com/dgerabagi/crucible-3090.git
cd crucible-3090
export VLLM_RUNTIME_CACHE="$HOME/.cache/crucible/vllm"
python3 runtime/setup_vllm.py --cache-dir "$VLLM_RUNTIME_CACHE"
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  --revision b5b81334ebd51ef075cca0ea0049260800b432eb \
  --local-dir models/Qwen4-35B-A3B-W4A16-FP8PLE

export MODEL_PATH="$PWD/models/Qwen4-35B-A3B-W4A16-FP8PLE"
export CUDA_VISIBLE_DEVICES=0,1  # select two RTX 3090s by nvidia-smi index
export NCCL_P2P_DISABLE=1
chmod +x runtime/vllm
export VLLM_BIN="$PWD/runtime/vllm"
python3 runtime/setup_overlays.py --cache-dir "$VLLM_RUNTIME_CACHE"

export MODEL_ALIAS=qwen4-35b-a3b PORT=8000
export CONTEXT=131072 MAX_SEQS=8 BATCH_TOKENS=4096 GPU_MEMORY=0.94
export KV_DTYPE=fp8 BLOCK_SIZE=2176
export COMPILATION_CONFIG='{"decode_cudagraph_capture_request_sizes":[1,2,4,6,8]}'
OVERLAYS=skinny86,hostar_ce,hostll,draftw8,w8dense,pov,hcfuse,moefast bash launch-vllm.sh mtp2
```

`setup_overlays.py` downloads the [lulakien/qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090) overlays at commit `40e5cb27` and checks each file's SHA-256. At launch the wrapper checks them again, and checks that every image file an overlay replaces still has the stock bytes it was written against. The files are mounted read-only over the image, and overlay runs keep their own compile caches. `skinny86` and `moefast` replace small-batch GEMM and MoE kernels; `w8dense` runs the dense projections with 8-bit weights; `hcfuse` fuses the hyper-connection step; `draftw8` gives the MTP head 8-bit weights and a reduced draft vocabulary; `hostar_ce` and `hostll` replace small all-reduces with a pinned host path; and `pov` overlaps prefill with communication. The selection leaves out `qsa86` and `gdn86`: together with `w8dense` they shifted decoding enough that the model added a duplicate tool call. MTP2 needs `BLOCK_SIZE=2176`. With 2,112, vLLM rounds the hybrid page up to 4,224 tokens, shrinking the KV pool and stopping prefix reuse.

On a driver that allows GeForce peer access (the tinygrad P2P open kernel modules), set `NCCL_P2P_DISABLE=0` and `NCCL_P2P_LEVEL=SYS` (cards on different root complexes) and leave out `hostar_ce`, `hostll` and `pov`, which require host staging. `CUSTOM_ALLREDUCE=1` keeps vLLM's custom all-reduce, and `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` adds FlashInfer's PCIe IPC all-reduce for decode. The reference machine runs with both set. The defaults stay without peer access. [P2P measurements](RESULTS.md#pcie-peer-to-peer-screens-5-december-2026)

```bash
NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS CUSTOM_ALLREDUCE=1 \
OVERLAYS=skinny86,draftw8,w8dense,hcfuse,moefast bash launch-vllm.sh mtp2
```

The previous profile remains the control: raw host all-reduce, MTP1 and a 2,112-token page. Build and smoke-test the raw extension with both selected cards idle, then launch with `BLOCK_SIZE=2112` and no `OVERLAYS`:

```bash
python3 runtime/setup_hostar.py build
python3 runtime/setup_hostar.py smoke
BLOCK_SIZE=2112 HOST_ALLREDUCE=raw bash launch-vllm.sh mtp1
```

The raw extension builds with GPUs and networking hidden. The GPU smoke requires both selected cards idle. It checks raw operations against NCCL, fallbacks and CUDA graph replay. Launch requires a passing smoke receipt for the driver version and ordered GPU pair. The scripts leave configured power limits alone. [Raw host all-reduce guide](runtime/hostar/README.md)

Crucible uses one TP2 listener, FP8 KV, prefix caching and ordinary CPU-pinned FP8 Engram. The pinned allocator ignores the `use_thp` flag. Native MTP uses the head in the target checkpoint. In the raw control, eligible all-reduces up to 262,144 bytes use mapped pinned host memory. Other reductions use NCCL. From another terminal, check the public alias `qwen4-35b-a3b` at `http://127.0.0.1:8000/v1/models`. For the same-settings stock collective control, stop the foreground server and restart with `HOST_ALLREDUCE=stock bash launch-vllm.sh mtp1`. To isolate drafting, hold the collective fixed and change only `mtp1` to `off`.

<details>
<summary>Alternative recipes for vLLM DFlash2, llama.cpp and PolyStrata</summary>

### vLLM with DFlash2

Use a fresh shell with the pinned vLLM cache and target paths from the main setup. Leave `HOST_ALLREDUCE` and `BLOCK_SIZE` unset so the launcher selects stock collectives and the DFlash2 block size. For DFlash2, install the [Tech2wild two-file patch](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090/blob/f096eabd229052461170fb5c08299ec042713146/patches/qwen4_dflash2_taps.diff) and download the [RadixArk draft snapshot](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7). Setup requires GNU `patch` for this step and verifies the patch and the stock and patched source files against the hashes in [setup_vllm.py](runtime/setup_vllm.py). The DFlash2 modes mount the patch over the image at launch. The off and MTP modes use the stock image.

```bash
python3 runtime/setup_vllm.py --cache-dir "$VLLM_RUNTIME_CACHE" --dflash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir models/qwen4-dflash2
sha256sum --check --ignore-missing runtime/models.sha256
export DRAFT_PATH="$PWD/models/qwen4-dflash2"
bash launch-vllm.sh dflash7
# Separate run with the same patched runtime and target settings
bash launch-vllm.sh dflash5
```

DFlash2 selects the mixed-attention input tap, BF16 draft KV, and a target block size of 2,304 unless overridden. The block-eight draft supports up to seven proposals. The server uses Qwen4 tool-call and reasoning parsers. The synthetic benchmark requests thinking off and uses protocol and retrieval checks alongside log-probability observations where supported.

### llama.cpp with GGUF and optional DFlash2

The build script checks out [winjw7/llama.cpp at `aa17c1ca5b649f70f3671e61bd56ed2a9ec6a3cf`](https://github.com/winjw7/llama.cpp/blob/aa17c1ca5b649f70f3671e61bd56ed2a9ec6a3cf/QWEN4_DFLASH2.md) and builds the SM86 server and quantizer. Provide Git, a CUDA 13.2 toolkit, a compatible C/C++ compiler, CMake, and Ninja. The reference used GCC 13.3.0, CMake 3.28.3, Ninja 1.13.0, and the fork's default Flash Attention quant list, with `GGML_CUDA_FA_ALL_QUANTS=OFF`. The build omits NCCL to match the reference binary's resolved dependencies.

```bash
export LLAMA_BUILD_DIR="$HOME/.cache/qwen4-llama"
bash runtime/build_llama.sh "$LLAMA_BUILD_DIR" /usr/local/cuda-13.2
export LLAMA_SERVER="$LLAMA_BUILD_DIR/build/bin/llama-server"

hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 93903a4ac761af2b3f55e5f42e42a5264031f542 \
  --include 'UD-IQ4_XS/*' --local-dir models
# Add external Q8_0 Engram when comparing the standalone table
hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --revision 93903a4ac761af2b3f55e5f42e42a5264031f542 --local-dir models
sha256sum --check --ignore-missing runtime/models.sha256
```

Set `MODEL_PATH` to the first shard and keep both target shards in the same directory. For `UD-Q4_K_XL` or `UD-Q5_K_S` split experiments, change the include pattern to the corresponding quant directory. The target shard hashes at the pinned download revision match the measured files. The launcher maps `per_layer_token_embd` onto CPU. When `PLE_PATH` is set, confirm that the loader skips the bundled PLE shard and loads the external table on CPU. Omit `PLE_PATH` for a bundled-table control. The external GGUF table uses mmap-backed pages. [Unsloth Engram instructions](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/93903a4ac761af2b3f55e5f42e42a5264031f542/engram/README.md)

For DFlash2, download the same pinned RadixArk draft used by vLLM, then fetch the matching [Qwen target tokenizer metadata](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920/tokenizer-compat). Install the fork's conversion requirements in a separate Python environment.

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir models/qwen4-dflash2
hf download Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --include 'config.json' 'tokenizer-compat/*' --local-dir models/target-meta
sha256sum --check --ignore-missing runtime/models.sha256
cp -- models/target-meta/tokenizer-compat/{chat_template.jinja,merges.txt,tokenizer_config.json,tokenizer.json,vocab.json} \
  models/target-meta/

python3 -m venv .venv
.venv/bin/python -m pip install -r "$LLAMA_BUILD_DIR/source/requirements/requirements-convert_hf_to_gguf.txt"
.venv/bin/python "$LLAMA_BUILD_DIR/source/convert_hf_to_gguf.py" models/qwen4-dflash2 \
  --target-model-dir models/target-meta --outtype bf16 --outfile models/qwen4-dflash2-bf16.gguf
CUDA_VISIBLE_DEVICES='' "$LLAMA_BUILD_DIR/build/bin/llama-quantize" \
  models/qwen4-dflash2-bf16.gguf models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf Q4_0 1
# Optional Q8_0 draft, quantized from the same BF16 file
CUDA_VISIBLE_DEVICES='' "$LLAMA_BUILD_DIR/build/bin/llama-quantize" \
  models/qwen4-dflash2-bf16.gguf models/Qwen4-35B-A3B-Dflash2-Q8_0.gguf Q8_0 1
```

```bash
export MODEL_PATH="$PWD/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
export PLE_PATH="$PWD/models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export DRAFT_PATH="$PWD/models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf"

# Open two terminals with the same exported paths.
CUDA_VISIBLE_DEVICES=0 PORT=8000 bash launch-llama.sh replica 5
CUDA_VISIBLE_DEVICES=1 PORT=8001 bash launch-llama.sh replica 5

# Stop replicas before running a shared-engine comparison.
CUDA_VISIBLE_DEVICES=0,1 SLOTS=6 POOL_TOKENS=786432 bash launch-llama.sh layer 5
```

Use depth `0` for matched non-drafting runs, `3`, `5`, or `7` for DFlash2, and change `DRAFT_PATH` to compare draft quantization. The `layer` and experimental `tensor` modes are distinct placements. Inspect the startup log for actual placement and physical KV allocation. `CONTEXT` defaults to 131,072 tokens, `KV_DTYPE` to `q8_0`, `CACHE_RAM_MIB` to 4,096 per listener, and `POOL_TOKENS` to `SLOTS × CONTEXT`. To run three slots per replica with a shared 294,912-token pool, set `SLOTS=3 POOL_TOKENS=294912` for both listeners. Each slot can use up to 131,072 tokens, subject to space in that pool. To compare fully resident page locking with mmap, use `LOAD_MODE=mmap+mlock LAZY_MODE=off` only where the fork supports them and the existing process lock limit permits it. Verify actual locked bytes after startup.

| Asset | Reference SHA-256 |
| --- | --- |
| Standalone Q8_0 Engram | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| Reference Q4_0 GGUF derived from the RadixArk draft | `ecbf3a3737f15085368fd8855437937dc297dec48141c81a556354d7ec94b520` |
| Reference Q8_0 GGUF derived from the RadixArk draft | `a146db372f1f84d3cdaab496f513e23ea0936b65b76d796bebd5a76de8b5a2f9` |
| Reference SM86 llama-server build | `7cd5a595ebc0bbb3f22a7f24161db8a272bf300cbd90fc2c0abd18bf7542db50` |

Build products can vary with toolchain and conversion options. Record your compiler and CUDA versions, binary hashes and model revisions with each result.

### PolyStrata with GGUF and optional DFlash2

`setup_poly.py` stages the Linux CUDA 13 release engine and matching Python frontend from PolyStrata `v0.2.20-poly.10` at commit `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`. It verifies the archive SHA-256 `69a297b4cd44f4220faf582af410f9caf4d2f206c5daefffeb5054bb28362b8b` before unpacking, and checks the source commit and SM86 build metadata. The archive requires glibc 2.34 or newer, the GCC 12 `libstdc++` ABI or newer, and CUDA 13 libraries. Set `POLY_CUDA_LIB_DIR` if those libraries are outside the system loader path. [PolyStrata release](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.10) and [pinned Qwen4 model documentation](https://github.com/simplexai-labs/PolyStrata/blob/df2c3ff3002cd8af4c914c7fe4ee21379a5210d3/docs/models/qwen4.md).

```bash
export POLY_RUNTIME_CACHE="$HOME/.cache/qwen4-poly"
python3 runtime/setup_poly.py --cache-dir "$POLY_RUNTIME_CACHE"
export POLY_TERMINAL="$POLY_RUNTIME_CACHE/v0.2.20-poly.10/source/terminal"
python3 -m venv "$POLY_RUNTIME_CACHE/venv"
export POLY_PYTHON="$POLY_RUNTIME_CACHE/venv/bin/python"
"$POLY_PYTHON" -m pip install -r "$POLY_TERMINAL/requirements.txt"
export POLY_CUDA_LIB_DIR=/usr/local/cuda-13.2/lib64  # omit when configured system-wide

hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 93903a4ac761af2b3f55e5f42e42a5264031f542 \
  --include 'UD-IQ4_XS/*' --local-dir models
sha256sum --check --ignore-missing runtime/models.sha256
export MODEL_PATH="$PWD/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
export POLY_TOKENIZER="$POLY_RUNTIME_CACHE/ud-iq4-xs/tokenizer"
"$POLY_PYTHON" "$POLY_TERMINAL/tools/strata_tokenizer.py" \
  --gguf "$MODEL_PATH" --out "$(dirname -- "$POLY_TOKENIZER")"
unset PLE_PATH  # the llama.cpp recipe may have left this set
```

Keep both target shards next to one another. PolyStrata maps the bundled Engram shard, while the llama.cpp recipe above provides the standalone Q8_0 Engram comparison. For a split run with another target quant such as `UD-Q4_K_XL` or `UD-Q5_K_S`, change the download pattern and `MODEL_PATH` and export its tokenizer into a separate directory. If the export lacks `chat_template.jinja`, use the template from `models/target-meta/tokenizer-compat/` prepared above.

```bash
# One terminal per GPU for the two-replica control
CUDA_VISIBLE_DEVICES=0 PORT=8000 bash launch-poly.sh replica off
CUDA_VISIBLE_DEVICES=1 PORT=8001 bash launch-poly.sh replica off

# For DFlash2, keep the published RadixArk safetensors and config together.
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir models/qwen4-dflash2
sha256sum --check --ignore-missing runtime/models.sha256
export DRAFT_PATH="$PWD/models/qwen4-dflash2"
CUDA_VISIBLE_DEVICES=0 PORT=8000 bash launch-poly.sh replica q4_0
CUDA_VISIBLE_DEVICES=1 PORT=8001 bash launch-poly.sh replica q4_0

# Stop the replicas first for a two-GPU layer placement comparison.
CUDA_VISIBLE_DEVICES=0,1 PORT=8000 bash launch-poly.sh layer off
```

Use `off` for the layer split or multiple slots per listener. For single-slot replicas, `q4_0` and `q8_0` select the engine's internal weight quantization of the same published block-eight draft. The pinned Qwen4 engine disables DFlash2 when layer splitting or native batching is active. Use `nvidia-smi` indices for `CUDA_VISIBLE_DEVICES`. The defaults are 131,072 tokens (`CONTEXT`), Q8_0 target KV, one requested slot per listener (`SLOTS`), 12 CPU threads (`THREADS`), and a 4,096 MiB conversation cache per listener (`CACHE_RAM_MIB`). `POLY_SPLIT_LAYER` defaults to 20. The listener uses `127.0.0.1` and disables upstream acquisition. It prints the path to its own run directory, including the engine log, under `$POLY_RUNTIME_CACHE/runs` or `POLY_RUN_DIR`.

PolyStrata also has a suffix lookup heuristic. `LOOKUP_TOKENS` defaults to `0`, which disables it; values from `1` to `64` enable that many proposed tokens. The launcher passes this setting explicitly because the engine otherwise defaults to three even with `--no-draft`. With `off` and the default lookup setting, both sources of speculation are disabled. Record both settings when comparing DFlash2 with its control.

Check the effective layout in the engine log and look for `DFlash2 drafter loaded` before running a draft-enabled comparison. The launcher keeps the upstream source checkout and release archive contents, including their license notices, in the local runtime cache.

</details>

## Run matched benchmarks

Wait for a healthy endpoint with the expected model name. To compare Crucible and tuned stock collectives, keep `mtp1` and the launch settings above fixed. Run the same commands on fresh launches, changing only `HOST_ALLREDUCE` and the output paths. Keep the run IDs fixed. To compare draft modes, hold the collective fixed and start with drafting off. For two independent replicas, list both listeners separated by a comma and pass `--slots` on llama.cpp. For vLLM use one listener and omit `--slots`.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 -m unittest -v

# Short quality checks and native tool protocol checks.
python3 quality_checks.py --url http://127.0.0.1:8000 \
  --model qwen4-35b-a3b --output results/quality-off.json
python3 benchmark.py --urls http://127.0.0.1:8000 \
  --model qwen4-35b-a3b --quality --output-dir results/protocol-off

# Fixed-output control. Use the loaded draft mode in the description.
python3 benchmark.py --urls http://127.0.0.1:8000 \
  --model qwen4-35b-a3b --widths 1,2,6,8 --prompt-tokens 90000 \
  --output-tokens 480 --draft-description MTP1 --run-id collective-comparison --output-dir results/fixed-first
```

For a draft comparison, pass the first quality result as `--reference` to `quality_checks.py` and label the actual draft head and cap in `--draft-description`. To check JSON response mode, add `--json-mode` in both arms. For a two-replica comparison use the same two listeners in both throughput arms and collect short quality results for each listener.

`summary.json` reports aggregate output tokens per wall second and estimates decode rate after the first token. Request and sample files retain timings, prompt and cached token counts, active and waiting requests, and available draft and GPU metrics. Keep proposed and accepted counters as unavailable where the server does not expose reliable readings. The default raw fixture requests a service review. For longer code generation, use `--fixture-json fixtures/long-output.json --output-tokens 3369`. Use the compiled benchmark below to verify executable repairs.

For PolyStrata, pass `--backend strata` to `benchmark.py`, `steady_load.py`, and `coding_benchmark.py`. The clients size prompts with PolyStrata's `/v1/messages/count_tokens` endpoint, which `quality_checks.py` discovers automatically. Compare the tokenizer count with the actual prompt usage returned by chat completions. The raw and steady benchmarks report proposed and accepted drafts from native per-request timings when every request in the group provides those counts.

For sustained conversations, keep the input mix and output budget fixed across runs.

```bash
python3 steady_load.py --urls http://127.0.0.1:8000 --backend vllm \
  --model qwen4-35b-a3b --widths 6,8 --initial-lengths 54000,90000,114000 \
  --rounds 6 --output-tokens 480 --run-id steady-comparison --draft-description MTP1 \
  --output-dir results/steady-first
```

### Compiled coding jobs

Run with Python 3.10+ and Java 11+ on PATH. The reference used Java 21. Set `JAVA_BIN` to an absolute Java executable path to select a specific installation. The model server needs an enabled native tool parser and enough context for the initial prompt, tool turns, and continued dialogue.

```bash
python3 coding_benchmark.py --backend vllm \
  --urls http://127.0.0.1:8000 --model qwen4-35b-a3b \
  --widths 2,6,8 --seed 1986 --run-id coding-comparison --output results/coding-off.jsonl
```

Keep the run ID and seed fixed across freshly started backends, then change the output path for each run. The client uses top-level `reasoning_effort: xhigh` and sizes the fixture to 90,484 prompt tokens at width two. At width four and above the final two lanes target 98,280 and 113,913 tokens. It verifies actual prompt lengths with the server's reported first-turn usage. The cold tolerance is 1.2% with a minimum of 350 tokens. The warm wave permits another 2,200 tokens for retained dialogue. The published default catalog contains 30 synthetic benchmark tools, including the three implemented fixture tools. The compiled Java screening runs in Results used a separate 30-tool catalog from the serving workload. The public run matches the context length targets and uses different request bytes. `--catalog` accepts a local JSON list of 30 distinct native functions or an object with a `tools` list. The harness executes only the three fixture tools.

Each job checks that the original program fails, verifies the model's patch in a fresh temporary directory, and requires the final answer to quote the marker from that job's passing Java test. Warm requests continue the actual successful cold exchange on its original endpoint, including the assistant's tool calls and replies. The runner records cold-parent verification separately from reported cache reuse. To qualify, the first cold turn must report at most 20% cached tokens and the first warm turn must report at least 90%.

The JSONL contains per-turn server token usage and timings, job checks, activity samples and wave summaries. The whole-job rate divides all reported completion tokens across all executed turns by the full wave wall time. Missing completion usage leaves the rate unavailable and the affected job unqualified. Activity samples count engine requests and waiting requests where the server exposes them. PolyStrata’s Prometheus aliases count frontend handlers and waiters. Use native slot telemetry to establish engine occupancy. JSONL records are written as the run progresses and contain no prompt text, model text, tool arguments or marker values. The client exits with status 1 when any requested job fails to qualify.

## Host memory planning

The reference host reported about 503 GiB of usable RAM on one 48-core EPYC socket with an eight-channel memory controller and both PCIe 4.0 ×16 links in the same NUMA node. Crucible's two vLLM workers used **38.56 GiB combined PSS at readiness**. This is proportional resident process memory at one point in time. Budget separately for the rest of the system and verify the peak under your workload. CPU-KV experiments used **61.5–61.9 GiB** across the two workers at readiness. A 64 GiB host has no demonstrated fit for that tier. The 64 GiB and 128 GiB classes are untested planning tiers. [Memory measurements](RESULTS.md#memory-and-portability)

## Credits and licenses

Original launcher and benchmark code in this repository is [MIT licensed](LICENSE). Obtain third-party software and weights through their publishers. Qwen's original checkpoint and Tech2wild's derivative carry Apache-2.0 terms. The Qwen4 vLLM build and its Tech2wild DFlash2 patch use Apache-2.0, while Tech2wild's launcher scripts use MIT. See the respective repositories for [vLLM](https://github.com/vllm-project/vllm), [Tech2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090), [llama.cpp](https://github.com/winjw7/llama.cpp), and [PolyStrata](https://github.com/simplexai-labs/PolyStrata). Unsloth publishes the [target GGUF and Engram](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and RadixArk publishes the [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). This repository distributes scripts and synthetic fixtures. It bundles no model weights, compiled binaries or production workload data. The raw all-reduce incorporates Apache-2.0 components with attribution. [Raw host all-reduce notices](runtime/hostar/NOTICE)
