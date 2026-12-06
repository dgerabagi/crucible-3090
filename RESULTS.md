# Crucible benchmark results

**435.25 → 549.41 output tok/s (+26.2%)** across eight growing 54K–130K conversations, with all six warm rounds retained, after eight sm_86 overlays and two-token MTP replaced the raw-collective MTP1 profile. One 90K conversation decodes at **278–289 tok/s, up from 182–206**. Every quality check, 28/28 Java jobs and 16/16 public coding jobs qualified.

## Overlays and MTP 2, 5 December 2026

Crucible now loads eight of the ten [lulakien sm_86 overlays](https://github.com/lulakien/qwen4-35b-a3b-2x3090) at commit `40e5cb27`: `skinny86`, `hostar_ce`, `hostll`, `draftw8`, `w8dense`, `pov`, `hcfuse` and `moefast`. It drafts two tokens with the checkpoint's native MTP head, on a 2,176-token hybrid page. The target, TP2, FP8 KV, CPU-pinned Engram, batch 4,096, eight slots, 0.94 requested GPU fraction, 131,072-token context and CUDA graph capture sizes 1/2/4/6/8 are unchanged. Before is the raw MTP1 profile: the same-settings raw run in the collective comparison below, or the release validation run where marked. P2P stays disabled and no kernel module was changed.

| Six warm rounds of growing histories | Before / after aggregate output tok/s | Before / after median per-conversation decode tok/s | Before / after rounds retained |
| --- | ---: | ---: | ---: |
| 6 conversations | 411.94 / **486.37** (+18.1%) | 96.23 / **117.21** | 6/6 / 6/6 |
| 8 conversations | 435.25 / **549.41** (+26.2%) | 85.29 / **98.07** | 6/6 / 6/6 |

The fixed 90K waves are reported for both warm waves because the page size changes how much of each warm prompt is recomputed. On the second warm wave the 2,112-token page reuses all but about 300 tokens of each 91,116-token prompt, while the 2,176-token page reuses 89,216 tokens and recomputes about 1,900. On the first warm wave the order reverses: 1,853 recomputed tokens before, 1,341 after. Conversations that grow by arbitrary amounts recompute about half a page on average with either size.

| Fixed 90K conversations, 480 output tokens | Before warm-1 / warm-2 aggregate tok/s | After warm-1 / warm-2 aggregate tok/s | Before warm-1 / warm-2 median decode | After warm-1 / warm-2 median decode |
| --- | ---: | ---: | ---: | ---: |
| 1 | 162.21 / 193.40 | **249.33 / 237.53** | 182.12 / 204.98 | **288.69 / 278.10** |
| 2 | 278.26 / 298.44 | **439.93 / 415.35** | 162.85 / 170.52 | **277.79 / 272.28** |
| 6 | 508.85 / 651.17 | **635.36** / 610.26 | 108.41 / 124.58 | **134.83 / 128.66** |
| 8 | 569.28 / 785.27 | **741.74** / 677.49 | 92.92 / 114.29 | **118.58** / 110.96 |

The long-generation check sends 90K prompts and asks for 3,369 output tokens, so it is dominated by decode. Against the release validation run, warm aggregate output rose from **202–204 to 346–348 tok/s** for one conversation, **750–776 to 936–966** for six and **893–932 to 1,009–1,074** for eight. A cold 90K long-tail request completed in 12.2 s instead of 17.1 s.

| Compiled Java jobs | Before cold / warm wall s | After cold / warm wall s | Before / after warm whole-job output tok/s | Before / after qualified |
| --- | ---: | ---: | ---: | ---: |
| 6 per wave | 94.43 / 8.07 | **72.08** / 8.51 | 328.68 / 287.1 | 12/12 / 12/12 |
| 8 per wave | 117.36 / 9.74 | **89.68** / 12.35 | 377.85 / 345.8 | 16/16 / 16/16 |

Cold Java waves finished 24% sooner: summed time to first output for the same 543K–690K uncached prompt tokens fell from 550 to 413 s at six and from 915 to 692 s at eight. In the warm eight-job wave the model wrote 4,270 tokens instead of 3,681 and recomputed 46,880 prompt tokens instead of 28,990, so its wall time rose. The release validation run measured 337.6 tok/s for the same wave.

The public coding stage qualified **16 of 16** jobs; the release validation run qualified 14 of 16. Strict JSON retrieval at 54K, 90K and 114K, the two-call tool checks, long generation and natural stopping, Hermes at low and xhigh reasoning, the four-image vision canary and the loaded client checks passed on the after profile. The second launch for the growing test passed the quality checks again.

The extended multi-tool check was repeated 20 times streamed and 20 times plain at temperature 0, then 80 times at temperature 0.7, top-p 0.8 and top-k 20 with fixed seeds. The after profile made the expected two calls in **40/40** greedy and **160/160** sampled requests across two launches. The before profile made two calls in 35/40 greedy requests, one call in the other five, and two calls in 38/40 sampled requests. At the stop after the second call, the before profile gave the token that would start a third call a probability of 0–0.12 across its greedy samples. The after profile gave it 0.0046.

| Memory | Before | After |
| --- | ---: | ---: |
| vLLM-reported available KV cache memory, rank 0 | 7.98 GiB | 9.04 GiB |
| Logical KV pool | 899,481 tokens (6.86 × 131,072) | **968,654 tokens (7.39 × 131,072)** |
| Ready free MiB per card | 2,968 | 3,006 |
| Minimum sampled free MiB under load | 1,926 | 1,942 |
| Worker PSS at readiness | 38.56 GiB | 38.27 GiB |

### Short prompts and the uraniumchonk comparison

The [uraniumchonk 2 × RTX 3090 vLLM recipe](https://github.com/uraniumchonk/llm-engine-qwen-optimization) reports cold aggregate output for about 1K-token prompts with 512 output tokens per request, including time to first output. Both Crucible profiles ran that shape on fresh launches, followed by two warm waves of the same conversations. The warm prompts stayed under one page, so no prefix was reused.

| Requests | Before cold / warm-1 / warm-2 | After cold / warm-1 / warm-2 | uraniumchonk MTP2, cold |
| ---: | ---: | ---: | ---: |
| 1 | 182.02 / 177.70 / 180.08 | **274.65 / 270.88 / 262.41** | 282 |
| 2 | 310.32 / 290.02 / 293.49 | **434.64 / 420.83 / 421.14** | 458 |
| 4 | 501.75 / 466.03 / 430.11 | **691.71 / 607.24 / 556.95** | 741 |
| 8 | 746.69 / 620.96 / 579.69 | 684.03 / **745.86 / 615.13** | 1,130 |

Averaged over the three waves, the after profile is 50% faster than before at one request, 43% at two and 33% at four. Its cold rows are within 3–7% of the published ones. At eight it averages 682 tok/s against 649 before and 1,130 published. The published setup enables PCIe peer-to-peer through a PCIe switch with NVIDIA's open kernel modules and the GeForce P2P patch, and credits it with 10–15% at one request and 54.6% at eight. It also uses BF16 KV with a 597,328-token pool at 262,144 maximum context, and its MoE runs are not bit-repeatable. Crucible keeps P2P disabled and the stock kernel modules. The MTP2 page-size finding came from that repository.

### Rejected overlay sets

All rows use MTP1 on the 2,112-token page unless stated. Speeds are aggregate output tok/s on the 90K warm-2 wave at one / two / eight conversations; that wave favors the 2,112-token page, as explained above.

| Trial | Speed | KV pool | Why it was not adopted |
| --- | --- | ---: | --- |
| All ten overlays | 227 / 399 / 965 | 1,043,660 | Every greedy multi-tool request added a duplicate third call. The probability of starting a third call was 0.92. |
| Nine overlays, all but `hcfuse` | 224 / 368 / 957 | 1,042,022 | Probability of a third call 0.20; only 31/40 sampled requests made both calls, the rest stopped after one. |
| Adopted eight overlays, MTP1 | 269 / 404 / 670 | **1,043,660** | Clean (80/80 sampled) and holds 7.96 full contexts instead of 7.39. Averaged over both warm waves and both MTP2 launches, MTP2 decoded 5% faster at one conversation and 14% faster at two, with 16% more aggregate output at eight. |
| Eight overlays without `w8dense` and `hcfuse` | 230 / 371 / 895 | 894,566 | Clean (80/80 sampled), but decode at one and two conversations was 248 and 200–207 tok/s, with a smaller pool. |
| Adopted set, MTP2 on a forced 2,112-token page | — | — | vLLM rounded the hybrid page up to 4,224 tokens, which shrank the KV pool and stopped prefix reuse. |

`hostar_ce`, `hostll` and `pov` produced output distributions identical to the raw collective on the probes. The regression came from `w8dense` together with `qsa86` and `gdn86`, and grew when `hcfuse` was added. `w8dense` and `hcfuse` without the other two stayed within the before profile's own spread. MTP2 keeps a second draft step's KV, so its pool is 7% smaller than the same overlays with MTP1. It is still 8% larger than the before profile.

## PCIe peer-to-peer screens, 5 December 2026

The [tinygrad P2P open kernel modules](https://github.com/tinygrad/open-gpu-kernel-modules) (580.178.04-p2p) give the two cards peer access. They sit on different root complexes with no PCIe switch, so NCCL needs `NCCL_P2P_LEVEL=SYS`. Peer copies run at 26.40 / 26.39 GB/s, against 10.96 / 11.04 GB/s staged through host memory, with every byte verified. BAR1 grows from 256 MiB to 32 GiB. With peer access `hostar_ce`, `hostll` and `pov` do not apply, so the P2P runs load the other five overlays (`skinny86`, `draftw8`, `w8dense`, `hcfuse`, `moefast`). MTP2, the 2,176-token page and every other setting are unchanged. Each P2P run is compared with the adopted profile on the stock driver, measured the same day with the same harness and prompts. Every P2P run passed its quality checks.

| Short prompts, mean of three waves, aggregate output tok/s | 1 | 2 | 4 | 8 | KV pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adopted profile, no P2P | 269.31 | 425.54 | 618.63 | 681.67 | 968,654 |
| P2P, NCCL only (custom all-reduce off) | 268.18 | 424.19 | 632.22 | 827.06 (+21.3%) | 906,314 |
| P2P, vLLM custom all-reduce (`CUSTOM_ALLREDUCE=1`) | 285.27 (+5.9%) | 456.06 (+7.2%) | 680.29 (+10.0%) | 862.96 (+26.6%) | 939,882 |
| P2P, FlashInfer PCIe IPC all-reduce for decode, then custom | 292.82 (+8.7%) | 486.81 (+14.4%) | 709.88 (+14.7%) | 882.18 (+29.4%) | 930,291 |

With vLLM custom all-reduce, six warm rounds of growing 54K–130K histories reached **541.29 tok/s at six conversations (+11.3% over 486.37) and 590.05 at eight (+7.4% over 549.41)**. p95 time to first token fell from 2.83 to 2.55 s at six and from 3.53 to 3.31 s at eight. Extended quality, including strict retrieval, passed.

On 6 December the FlashInfer path ran the same growing histories: **551.51 tok/s at six conversations (+13.4% over 486.37) and 609.73 at eight (+11.0% over 549.41)**, 1.9% and 3.3% above the custom all-reduce. It then passed all twelve stages of the qualification run on the P2P driver: quality, extended quality, repeated tools, throughput, Java, long generation, long tail, Hermes at both reasoning settings, vision, loaded clients and public coding.

The open modules do not support Pascal cards, so a GTX 1080 in the same machine disappears from the driver. That card's work moved to another machine, and since 6 December 2026 the reference machine serves the P2P profile with FlashInfer's PCIe IPC all-reduce. The stock-driver profile remains the default launch and the rollback.

## Previous profile

**492.37 → 785.27 output tok/s (+59.5%)** across eight offered long-context conversations in the second warm wave. The previous installed configuration peaked at six active sequences. Crucible peaked at eight. This preliminary comparison includes changes to batching, slot count, Engram placement and the collective. The installed run also used an older harness and counter-settling protocol.

## Release validation, 5 December 2026

The final public-launcher run used the selected eight-slot raw collective, TP2, ordinary CPU-pinned Engram, FP8 KV and native MTP1 profile. Its [sanitized validation record](validation.json) preserves the overall **failed** status: 10 of 11 stages passed, and the generic public coding stage qualified **14 of 16** jobs. In one cold six-worker job the model read and patched the file, then stopped before calling the required test tool; its paired warm job was unavailable. This is a model workflow limitation. The service was deployed with this limitation recorded; the full suite did not pass.

The production-catalog Java stage qualified **28/28 individual jobs** across six and eight workers, cold and warm. The eight-worker warm wave reached eight active sequences and completed in **9.46 s**. The six-worker warm wave completed correctly but peaked at four active sequences, so it is not evidence of six simultaneous warm jobs. Retrieval and strict JSON, exact multi-tool use, long generation and natural stopping, Hermes at both tested reasoning settings, vision, and the loaded client checks passed. The loaded checks used six growing conversations; their overlap guard passed, without establishing full-width activity in every warm round.

The fixed-output 90K test's second warm wave measured the following. Each conversation emitted 480 output tokens, with 91,115–91,117 prompt tokens and about 90,816 cached tokens. These are aggregate wall rates for output generation, not completed coding-job throughput. Per-conversation decode excludes time to first output. The checkpoint's native MTP head was loaded; the final counters did not establish verified proposed and accepted totals, and no fresh matched drafting-off run accompanied this validation.

| Offered / peak active conversations | Aggregate output tok/s | Median per-conversation decode tok/s |
| --- | ---: | ---: |
| 1 / 1 | 195.20 | 206.38 |
| 2 / 2 | 322.71 | 177.24 |
| 6 / 6 | 676.11 | 126.95 |
| 8 / 8 | 798.91 | 114.05 |

This is one additional candidate run. The earlier installed baseline was not repeated with this final harness, so 798.91 does not turn the preliminary installed-versus-candidate comparison into a controlled final comparison. No verified 7× improvement over the retired 27B deployment is claimed.

## Installed profile and Crucible

Each of eight requests completed and emitted 480 tokens. The fixed-output wave started at about 90K tokens before warm follow-ups. Both runs used the same Tech2wild Qwen4-35B-A3B-W4A16-FP8PLE weights, TP2, FP8 KV, native Qwen4ExpMTP at depth one, and the same two 350 W RTX 3090s. Input lengths and cached token counts were measured on the second warm wave.

| Profile | HTTP accepted / completed | Peak active / waiting | Input tokens per request | Cached tokens per request | Aggregate wall output tok/s | Median post-first-output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Installed, stock collectives, disk Engram, batch 2,048, six slots, 0.90 | 8/8 | 6 / 5 | 91,116–91,117 | 90,816 | 492.37 | 107.56 |
| Crucible, raw host all-reduce, CPU-pinned Engram, batch 4,096, eight slots, 0.94 | 8/8 | 8 / 0 | 91,114–91,117 | 90,816 | 785.27 | 114.29 |

## Same-settings collective comparison

The two tuned controls kept the target, native MTP1, CPU-pinned Engram, FP8 KV, batch 4,096, eight slots, 0.94 requested GPU fraction, 2,112-token pages, 131,072-token context and CUDA graph capture sizes 1/2/4/6/8 fixed. The raw profile changes the small-payload all-reduce path. The same fixed-output test improved **738.46 → 785.27 aggregate tok/s (+6.3%)**. In the separate eight-growing workload, the change was **359.06 → 435.25 (+21.2%)**. The trials reported different realized KV allocations.

| Workload | Tuned stock / raw aggregate output tok/s | Tuned stock / raw median post-first-output tok/s | Tuned stock / raw peak active | Tuned stock / raw peak waiting |
| --- | ---: | ---: | ---: | ---: |
| Second warm wave, 2 × 90K | 284.89 / 298.44 | 156.36 / 170.52 | 2 / 2 | 0 / 0 |
| Second warm wave, 6 × 90K | 615.25 / 651.17 | 116.73 / 124.58 | 6 / 6 | 0 / 4 |
| Second warm wave, 8 × 90K | 738.46 / 785.27 | 105.84 / 114.29 | 8 / 8 | 6 / 0 |
| Six warm rounds, 6 growing histories | 339.41 / 411.94 | 93.05 / 96.23 | 6 / 6 | 5 / 4 |
| Six warm rounds, 8 growing histories | 359.06 / 435.25 | 78.89 / 85.29 | 8 / 8 | 6 / 7 |

Each eight-wide growing run accepted and completed 48 warm requests and retained all six rounds. The stock run proposed and accepted 12,243 / 10,770 MTP tokens. The raw run proposed and accepted 12,027 / 10,990. At six growing, the respective counts were 9,084 / 8,176 and 9,024 / 8,243. In the two eight-wide fixed waves the median cached fraction was 99.67%. Their older draft-counter format lacks the request coverage used to attribute counts in the growing trials.

Wall output rate divides reported completion tokens by elapsed time from submission to last completion. Warm growing results include the client gaps between rounds. Per-conversation decode is estimated from SSE output timing after the first output and can be noisy with bursty delivery. Sampled activity and waiting are separate maxima. Growing histories started at 54K, 90K and 114K, then added about 2.2K input tokens per round plus the previous answer. The largest late prompts were about 130.1K. A round retained cache when every conversation reported reuse of at least 90% of its previous prompt plus output.

## Qualification and production-shaped work

Crucible passed the strict JSON retrieval checks at 54K, 90K and 114K and the two-call tool checks. All **28 compiled Java screen jobs** completed correctly and met per-job qualification at six and eight offered, cold and warm. The tuned stock controls also qualified all 28. The six-job warm result improved in this run. The eight-job warm result was similar by wall time despite a higher output rate from a different number of generated tokens.

| Configuration | Jobs per wave | Cold / warm qualified | Cold / warm wall seconds | Warm whole-job output tok/s |
| --- | ---: | ---: | ---: | ---: |
| Tuned stock | 6 | 6 / 6 | 95.72 / 23.50 | 118.96 |
| Crucible | 6 | 6 / 6 | 94.43 / 8.07 | 328.68 |
| Tuned stock | 8 | 8 / 8 | 118.47 / 9.53 | 352.76 |
| Crucible | 8 | 8 / 8 | 117.36 / 9.74 | 377.85 |

The Java rate includes model turns, tool execution, compilation and result verification. Screening used the serving workload’s held-out tool catalog. The public Java runner uses 30 synthetic tools, the same context-length targets and different request bytes. Run it locally as described in the [README](README.md#compiled-coding-jobs).

## Other measured configurations

| Trial | Measured result | Qualification and limits |
| --- | --- | --- |
| vLLM raw, nine slots, 0.96 | Eight growing histories reached **450.68** output tok/s and retained 6/6 rounds. Nine growing reached **115.94**, with 2 retained out of 3 completed rounds. Ten offered reached nine active and lost a prefix on the first warm round. | All 46 Java jobs correct and qualified. Nine sustained growing histories exceeded reliable prefix capacity in this screen. |
| vLLM native CPU KV, 24 GiB, 12 slots, MTP1 | At 8 / 10 / 12 / 14 offered, warm throughput was **381.23 / 370.18 / 359.69 / 380.53** tok/s. Warm sampled peak active was 8 / 10 / 10 / 10. All six growth rounds retained at each width. | All 56 Java jobs correct and qualified. Warm ten- and twelve-job waves both peaked at nine active. |
| vLLM native CPU KV, 24 GiB, 16 slots, drafting off | At 8 / 12 / 16 / 18 offered, warm throughput was **374.53 / 369.73 / 346.20 / 357.55** tok/s. Sampled active peaks were 8 / 12 / 13 / 14. All six growth rounds retained at each width. | All 68 Java jobs qualified individually. The warm 16-job wave peaked at 12 active. The profile failed the extended two-tool check, passing one of two cases. |
| vLLM Inductor request | **296.07** output tok/s at eight growing, all six rounds retained. | The model reported no `torch.compile` support and selected `FULL_DECODE_ONLY`. This measures the decode-graph fallback. |
| llama.cpp, Unsloth UD-IQ4_XS, 2 × 3 slots, external Q8_0 Engram, Q8_0 KV and CPU expert spill | Six fixed warm 90K active, drafting off → RadixArk Q4_0 DFlash2 cap five **192.46 → 298.69** wall output tok/s, **34.12 → 60.08** median post-first-output. Drafted / accepted **3,620 / 2,144** in that draft-on wave. | Off qualified 6/6 cold and warm Java. Draft-on qualified 5/6 in each. The corresponding no-spill Q8 KV attempt ran out of room allocating its prefill buffer. |
| llama.cpp, same target and Engram, Q4_0 KV and GPU experts | Six growing, off → the same DFlash2 cap five **162.65 → 206.44** wall output tok/s, **38.54 → 59.13** median post-first-output. Six active and all six rounds retained. Drafted / accepted **29,305 / 11,355**. | Both qualified 6/6 cold and warm Java and failed extended multi-tool qualification. At eight offered both peaked at six active and lost a prefix. |
| PolyStrata, Unsloth UD-IQ4_XS, one replica slot/card, Q8_0 KV and suffix lookup zero | Two fixed warm 90K streams, true off → Poly Q4_0 DFlash2 at depth seven **251.20 → 314.20** wall output tok/s. Drafted / accepted **903 / 515** with DFlash2. | Each qualified 2/2 cold and warm Java, and each failed extended multi-tool qualification. |
| PolyStrata, same target, Q8_0 KV, true off, eight parked entries | Six growing, 3 slots/card and 16 GiB parking/listener **168.37** wall output tok/s. Shared six slots and 32 GiB parking **108.40**. Each retained 6/6 rounds at width six. Replicas retained 6/6 at eight and ten offered, and the shared profile lost a prefix on its first warm round at eight offered. | Steady counters measured frontend handlers. Native Java measured up to six engine slots on the replicas. Replica width-eight warm Java qualified 8/8 individual jobs with six active. Shared warm width-six qualified 5/6. Both failed extended multi-tool qualification. |
| EXL3 Q8 target KV, drafting off, layer split | **105.44** wall output tok/s at six growing, **115.24** at eight growing, and **138.58** in the second fixed 90K warm wave at eight. Both growing widths retained all six rounds. | All 28 layer-split Java jobs qualified. This uses different `4.17bpw_h5_ng8` target weights. The base TP2 variant measured **110.40** at eight growing and its Java harness exited at preflight before any model request. |
| SGLang SM86 attention primitive | Four numerical cases passed across both GPUs, with 65,536 bytes of shared memory per block. | Primitive eager and graph replay evidence only. |

GGUF and Poly use Unsloth revision `93903a4ac761af2b3f55e5f42e42a5264031f542`. The GGUF DFlash2 source is RadixArk revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` converted to Q4_0 for the pinned llama.cpp fork. Poly quantizes the same source in its own runtime. The EXL3 target is turboderp Qwen4-35B-A3B EXL3 revision `c8255d8730af5ab02f503ca81cad3c89b3f0d112`. Download and build pins for the public recipes are in the [README](README.md). These screens are single runs. Repeated interleaved trials, raw-plus-CPU-KV and raw-plus-DFlash2 combinations, the full SGLang model and the Q8 draft grid were outside this release comparison. A matched comparison with the earlier separate 27B deployment was also outside this screen.

## Memory and portability

The reference host used one AMD EPYC 7643P 48-core socket and approximately 503 GiB usable RAM. Both 24 GiB cards ran at 350 W with PCIe 4.0 ×16 links in one NUMA node and peer access disabled. Table values list both cards. TP2 stores partitions on both cards and counts the logical KV pool once. Free VRAM is a sampled device-level measurement.

| Profile | GPU KV GiB per card → total | Logical target tokens | Ready free MiB | Minimum sampled load free MiB |
| --- | ---: | ---: | ---: | ---: |
| Tuned stock MTP1 | 6.67 / 6.67 → 13.34 | 876,544 | 2,974 / 2,974 | 1,932 / 1,932 |
| Crucible MTP1 | 6.84 / 6.84 → 13.68 | 899,481 | 2,968 / 2,968 | 1,926 / 1,926 |
| Raw nine slots MTP1 | 6.79 / 6.79 → 13.58 | 892,928 | 2,974 / 2,974 | 1,932 / 1,932 |
| Native CPU KV MTP1, 12 slots | 6.51 / 6.51 → 13.02 | 855,244 | 2,970 / 2,970 | 1,908 / 1,908 |
| Native CPU KV off, 16 slots | 7.03 / 7.03 → 14.06 | 1,069,271 | 2,946 / 2,946 | 1,904 / 1,904 |
| EXL3 layer split, drafting off | 8.25 / 5.50 → 13.75 | 1,048,576 | 2,362 / 11,690 | 1,628 / 11,160 |
| EXL3 base TP2, drafting off | 6.875 / 6.875 → 13.75 | 1,048,576 | 6,253 / 6,653 | 5,673 / 6,041 |

The vLLM figures are rounded allocator reports. MTP1 rows combine target and MTP KV and leave the separate draft bytes unknown. Off rows have no draft KV. EXL3 reports direct target KV plus QSA tensor bytes. Crucible's 899,481-token pool can hold eight homogeneous ~106.2K prompts or six ~130.2K prompts by arithmetic before paging overhead and generation. Actual cache retention depends on history and workload.

Crucible's two workers used **38.56 GiB combined PSS at readiness**. The tested CPU-KV profiles used **61.5–61.9 GiB** across their workers at readiness, with 24 GiB total configured native CPU KV. Worker PSS includes shared pages in proportion and describes neither total host memory nor peak under load. CPU resources, other processes, mapped files and cache residency matter. **64 and 128 GiB are untested planning tiers**, and the 64 GiB tier has no demonstrated CPU-KV fit.

Each GGUF replica configured a 327,680-cell pool. Timed runs omitted disaggregated buffer bytes. The external Q8_0 Engram tensor occupies about 20.27 GiB of its file. Resident mmap pages may be shared across listeners. In PolyStrata’s 16 GiB/listener timed run the peak parked payloads were **15.999 / 15.997 GiB** with **65 cumulative evictions per listener** across the whole trial. Those evictions coexisted with all six retained rounds at each tested offered width.
