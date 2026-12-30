# Pure-Pascal (`sm_61`) Architecture & Speed v2 Optimization Deep Dive

This document details the pure-Pascal (`sm_61`, `0` Tensor Cores, `0` `sm_70+`, `0` `AVX2/FMA3/BMI2`) kernel architecture of **`Inkling-2-Mini-Pascal-sFNX`** (`pascal-v1.4`) and the hardware-measured speedups across **Stages 0–4B** plus the **`pascal-v1.3`/`v1.4` DMA, FP64 Loop Accuracy, Kraken Wave 2 Loop-Aware Quantization, Adaptive Speculation, Multi-Slot Prefix Pool, Concurrent SSE Streaming, Skills/MCP, Variable-Loop & Temperature Adaptation** upgrades.

---

## 1. Target Model Geometry (`inkling2_loop`)

`thinkingmachines/Inkling-2-Mini` uses a looped Mixture-of-Experts architecture with short convolutions and blockwise residual attention (`AttnRes`):

| Parameter | Value | Pascal `sm_61` Mapping |
| :--- | :--- | :--- |
| Embedding / Hidden Dim (`N_EMB`) | `2,304` (`9 × 256`) | Exact multiple of `256` (`Q4_K`/`Q6_K`) & `32` (`Q8_0`/`Q4_1`/`Q4_0`) |
| Physical -> Virtual Layers | `24` physical (`[6, 18) × 3` loop = `48` virtual) | Loop control weights fused in `float4` F32 (`inkling_dense_opt.cuh`) |
| Attention Topology | `40` SWA (`1024`) + `8` global full-attn (`GQA`) | Separate SWA ring & full-attn KV (`FP16` or `KV8` INT8) |
| Routed MoE Experts | `128` experts/layer, `top-8`, `FF = 1,152` (`36 × 32`) | Active-expert compacted grid `min(N_EXP, T*TOP_K)` |
| Activation & Short Conv | `SiTU` (`beta=4.0, linear_beta=25.0`), `SCONV_K=4` | Rollback-safe short-conv snapshots for speculative verify |
| Vocabulary & Softcap | `200,058` unpadded (`201,024` padded), `softcap=30.0` | Lossless `6+2` split-plane `VHead6p2` (`cols % 256 == 0`) |
| Speculative Drafter (`DSpark`) | `3`-layer TP=`NCARD` (`386 MiB` `Q8_0`), taps `[5,23,41,48]`, `7`-step RNN Markov head | CUDA-graphed `int4 4× __dp4a` body + auto-VRAM `markov_w1` |

---

## 2. Why Pure Pascal `sm_61` Requires Even-Bitwidth Linear Quants

Pascal `GP102` / `GP104` has **zero FP16/BF16 Tensor Cores** (`FP16` runs at `1/64` of `FP32` rate on `sm_61`) and relies on **`__dp4a` (`INT8×4 -> INT32` dot product)** for peak compute (`~30.6 TOPS` on Quadro P6000) and `128 B` GDDR5X cache-line coalescing:

- **Allowed (`704/704` audited):** `Q4_K` (`144 B` block, `128 B` nibble payload), `Q4_1` / `Q4_0` (`ne[0] = 1152 = 36 × 32`, since `1152 % 256 != 0` prohibits `Q4_K` on `ffn_down_exps`), `Q6_K`, `Q8_0` (repacked in-place to coalesced Split-`Q8S` `[q | d]` with `0 B` extra VRAM), and `F32` norms/routers/convs/loop controls.
- **Banned (`0/704`):** `BF16`, `FP16`, `IQ*` (non-linear LUT adds `9` ALU ops per `int32` on `sm_61`), and odd-bitwidth `Q3_K` / `Q5_K` (unaligned high-bit bitmasks).

---

## 3. Stage-by-Stage Speed Optimization Breakdown (`Stage 0 -> Stage 4B`)

Measured on Dual Quadro P6000 (`real_coding_prompt`, `43` tok prompt -> `256` gen, `N=3` medians) and live `:8098` `coding_eval_v1` (`N=20`):

| Stage | Core Optimizations | `GP104-Q4_1` (`real_coding`) | `P6000-Opt` (`real_coding`) | `Pure Q8_0` (`real_coding`) | Live `coding_eval_v1` Med `tg` (`Q4_1` / `Opt` / `Q8_0`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 0 (v1.1)** | Baseline (`p_cum=0`, host `w1`, ungraphed `DSpark`, `TB=4` dense, unfused `loop_ctrl`, full `lm_head`) | `66.53 tok/s` | `56.68 tok/s` | `51.33 tok/s` | `77.3` / `66.2` / `64.7` |
| **Stages 1–3b** | Adaptive `p_cum=0.45` + `T=1..8` graphs + auto-VRAM `w1` + graphed `DSpark` + `sm_61` radix Top-64 + compact MoE (`exact xsum`, `LPR=4/8`) + `TB=8` dense + fused `float4` `loop_ctrl` | `89.96 tok/s` (`+35.2%`) | `71.91 tok/s` (`+26.9%`) | `88.20 tok/s` (`+71.8%`) | — |
| **Stage 4A** | `16B int4` `4× __dp4a` `k_ds_gemm_q8s` (unrolled `T=1/7/8`, `40` regs) + `float4` `k_ds_res_rms_norm_q8` (`DSpark body` `6.02 -> 2.50 ms/rd`) | `104.35 tok/s` | — | `103.10 tok/s` | — |
| **Stage 4B (v1.2)** | Lossless `6+2` split-plane `VHead6p2` (`cols % 256 == 0`, `0 MiB` extra weight VRAM, target `lm_head` `1.79 -> 0.83 ms`, total `DSpark` `7.4 -> 2.5 ms/rd`) + `win_graphs_nohead[T]` | **`106.28` (`2×1080Ti` balloon)** | — | — | **`103.70`** / **`97.50`** / **`96.25`** (`+34.2%` / `+47.3%` / `+48.8%`) |

### Key Kernel Details

1. **Exact int32 `xsum` in `k_moe_gu_q4k_grp` (`src/inkling_moe.cuh`):**
   Replacing FP16-rounded `BlockQ8_1::s` with exact int32 activation block sums computed directly inside `rms_norm_quant` eliminated `BlockQ8_1` in MoE, cut `Q4_K` quantization error **`3.3×`** (`1.086e-5` vs `3.527e-5`, `cos = 1.0000000`), and contributed to lifting `GP104-Q4_1` `coding_eval_v1` `pass@1` from `18/20 (90%)` -> **`19/20 (95%)`**.
2. **Empirically Tuned Auto `LPR` (`down` MoE):**
   Sweeping rows-per-CTA on Pascal `GP102` (`30` SMs) proved `LPR = 4` (`Q4_0`/`Q4_1`) and `LPR = 8` (`Q8S`) maximize L2 weight reuse without tail wave under-occupancy.
3. **Fused `float4` F32 `loop_control` (`src/inkling_dense_opt.cuh`):**
   Replaces scalar unfused `8`-CTA loop-control passes (`5.71 ms/step`) with `k_loop_ctrl_gate_in_f32`, `64`-CTA `k_loop_ctrl_down_f32<TB>`, and `2 KB` SMEM `LPR=4` `k_loop_ctrl_up_combine_f32<TB>`, cutting loop-control latency **`-41%`**.
4. **Lossless `6+2` Split-Plane `VHead6p2` (`src/lm_head_6p2.cuh`):**
   Repacks `output.weight` (`2304 × 201024` `Q8_0`) in-place into `6`-bit coarse + `2`-bit fine planes (`2448 B/row`, `0 MiB` extra weight VRAM, `+13.46 MiB/card` scratch). Exact monotonic `softcap(30.0)` interval pruning skips exact-`2`-bit refinement on provably non-winning rows while preserving **`256/256` bit-exact greedy parity (`max_err = 0.000e+00`)**.

---

## 4. Transparent Post-Mortem: Why `DSpark FASTHEAD` Clustering Was Ruled Out

We implemented and benchmarked spherical k-means `output.weight` clustering (`K = 128..384`) for `DSpark`'s Markov head (analogous to `Q4R`'s `DFlash2 FASTHEAD`). Although the kernel passed `28/28` lossless `VHead6p2` parity tests, live runs showed `dspark_acc` collapsing from **`61.0%` down to `17.7%–28.0%`** (`104.3 -> 56.2–63.2 tok/s`).

**Root Cause:** Unlike `DFlash2`, `DSpark` adds an RNN `markov_w2` logit residual *after* projecting `base_logits = output.weight @ h`. That residual shifts winning tokens outside the top `output.weight` k-means clusters, breaking cluster recall.

**Decision:** Keep lossless `VHead6p2` (`vhead_6p2 = true`) and default `dspark_fasthead = 0` across all presets and Studio GUIs. Total `DSpark` latency is already **`2.5 ms/round` (`3.0×` faster than Stage 0)** with zero clustering overhead and zero extra VRAM.

---

## 5. Tight-VRAM `2× 8 GB` GP104 Residency (`CLOCK ExpertCache` + `KV8` + Host `markov_w1`)

On `2× 8 GB` cards (`GTX 1070`, `GTX 1080`, `Quadro P4000`), `sfnx-inkling2-pascal` automatically engages three memory-saving mechanisms:
1. **Host-RAM `tok_embd` (`0 MiB` VRAM)** — row lookups happen on CPU during token ingest.
2. **Auto Host-RAM `markov_w1` (`0 MiB` VRAM)** — `markov_w1` (`51.9 MiB`) is only promoted to VRAM when `free_after_reserve >= 256 MiB`.
3. **`KV8` INT8 Per-Head KV Cache + Dynamic `CLOCK` ExpertCache** — holds `87.0%` (`2,673 / 3,072`) of routed experts hot in VRAM with pinned DDR3/DDR4 cold staging, achieving **`94.50 tok/s` med** on physical `8,192 MiB`/card balloons with `0` OOM.

---

## 6. `pascal-v1.3` Architecture & Runtime Upgrades (CUDA `12.9.86`, `158/158` Unit Tests)

1. **Multi-Slab Bulk-Pin DMA + OS `MemAvailable` Guard (`src/model.cpp`, `src/platform.hpp`):**
   - Replaces per-tensor `cudaHostRegister` calls with 4K-aligned multi-slab pinned pools (`aligned_alloc_4k`) and coalesced async H2D uploads, guarded by `/proc/meminfo` `MemAvailable` (or Win32 `GlobalMemoryStatusEx`) reserve (`INK_PIN_RESERVE_GIB=8`, automatic pageable fallback when RAM headroom is tight).
2. **Loop-Core 3× CLOCK Priority & Multi-CTA Parallel Cold-Expert UVA DMA (`src/model.cpp`, `src/inkling_moe.cuh`):**
   - Weights looped-core experts (`blk.6..17`) by `hp_.loop_passes` (`3×`) in initial residency ranking and initializes their `CLOCK` `ref` counter to `loop_passes` (`3 -> 2 -> 1 -> 0`) so prelude/epilogue (`1×`) experts evict first.
   - Splits cold-expert DMA into a 2-stage CUDA-Graph-safe pipeline: `k_moe_ecache_plan` (single-CTA lock-free `CLOCK` eviction & miss list) followed by `k_moe_ecache_copy<<<min(32, max(8, T*TOP_K)), 256>>>` parallelizing `16B int4` UVA pulls across up to `32` SMs (`INK_COLD_DMA_MULTI_CTA=1`).
3. **Strict IEEE-754 + FP64 3-Pass Loop Reductions & Selective Coin-Flip Tie-Breaker (`Makefile`, `src/sm61_ops.cuh`, `src/engine.cu`):**
   - Removes `--use_fast_math` across all `sm_61` targets (`0` spills) and upgrades warp/block reductions inside RMSNorm, Softmax/GQA attention, `AttnRes`, and `loop_control` to IEEE `double` (`FP64`) so rounding error never compounds across the 3× recurrent core.
   - Whenever greedy Top-1 vs Top-2 margin `< 1e-3` (`INK_COINFLIP_F64=1`, `INK_COINFLIP_MARGIN=1e-3`), `refine_coinflip_row_f64()` recomputes the borderline rows directly from host/VRAM `output.weight` in `double` at `< 0.01 ms` amortized cost.
4. **Native `sm_61` `Split-Q4_1`/`Q4_0` Dense & MoE `gate_up_exps` Kernels (`src/inkling_kernels.cuh`, `src/inkling_moe.cuh`):**
   - Adds native `Q4_1` / `Q4_0` `__dp4a` kernels for dense projections (`Q/K/V/O`, shared FFN) and MoE `gate_up_exps` (required by Kraken Wave 2 Tier-3 `inkling-2-mini-PF-Q4_1.gguf`), keeping `0 B` spills and `max_err <= 9.59e-6` vs CPU `double` reference.
5. **4-Gram Suffix N-Gram Cascade + EMA Adaptive `DSpark` Horizon (`src/suffix_ngram.hpp`, `src/main_server.cpp`):**
   - Runs a `< 2 µs` CPU 4-gram history matcher (`INK_SUFFIX_SPEC=1`) ahead of `DSpark`, emitting lossless Dirac `q` drafts on verbatim code/identifier repetitions, while `AdaptiveHorizon` (`INK_ADAPTIVE_BLK=1`) tracks `DSpark` EMA acceptance to shrink `eff_blk` during high-entropy reasoning spans and expand back to full `block_size` during predictable syntax.
6. **SWA-Safe Multi-Turn Prefix Cache (`src/engine.hpp`, `src/engine.cu`, `src/prefill.cu`):**
   - Caches KV + `ShortConv` (`0.00e+00` restore error) + `DSpark` prefix checkpoints (`INK_PREFIX_CACHE=1`), enforcing exact circular-SWA non-overwrite safety (`max_written_pos <= SWA_WINDOW || max_written_pos - ckpt_pos < INK_MAXT`) so multi-turn chats skip redundant prompt prefill without corrupting sliding-window rings.
7. **Runtime Variable Loop Passes (`--loop-passes 1..6`, `src/model.cpp`, `src/engine.cu`, `tools/ink_run.cpp`):**
   - Reads `inkling2_loop.loop.count` dynamically (`[1..6]`, `24..84` virtual layers) with `--loop-passes` / `INK_LOOP_PASSES` runtime override, dynamically sizing per-card KV and `ShortConv` buffers and validating `DSpark` tap layers against `hp_.n_virt()`.
8. **Entropy-Driven `DynTemp` & Long-Loop `ThinkLoopGuard` (`src/sampler.hpp`, `src/main_server.cpp`, `front/server.py`):**
   - `compute_dyntemp()` maps base-1.0 `double` Shannon entropy normalized against `H_ref = ln(min(k, 64))` (identical scale across Target Top-128 and `DSpark` Top-64) into `T_eff = max(0, T - range) + (max_t - min_t) * u^exp`, preserving exact Leviathan/Chen rejection sampling (`mc_err = 0.0016` over `200K` trials) and zero-copy greedy answers (`ans_temp = 0.0`).
   - `ThinkLoopGuard` combines an **`O(1)` full-trace 12-gram cycle index** (`INK_THINK_LOOP_WINDOW=8192`, `INK_THINK_LOOP_BOOST=0.25`, `INK_THINK_LOOP_BURST=32`, `INK_THINK_LOOP_MAX_BURSTS=3`) catching `300–8,192`-token verbatim cycles with a **rolling 4-gram novelty-collapse guard** (`INK_THINK_NOVELTY_BLOCK=512`, `INK_THINK_NOVELTY_GRACE=1024`, `INK_THINK_NOVELTY_MIN=0.28`, `INK_THINK_NOVELTY_BLOCKS=2`) that leaves productive deep derivations untouched (`~0.55–0.85` novelty) while firing a `+0.25` escape burst and cleanly triggering `force_close_think()` if a paraphrased overthinking spiral fails to recover novelty.

---

## 7. `pascal-v1.4` Serving, Tooling, Skills, MCP & Loop-Aware Quantization (`159/159` Unit Tests)

1. **Concurrent Multi-Request SSE Queue + Async `req_id` Cancel + 4-Slot KV-Safe LRU Prefix Pool (`front/server.py`, `src/engine.hpp`, `src/main_server.cpp`):**
   - `RequestScheduler` queues concurrent `/v1/chat/completions` requests in bounded FIFO order (`--max-queued=16`), emits SSE `: queued position=N` keep-alive comments every `2s` so reverse proxies and coding agents never time out, returns HTTP `429` when full, and propagates client disconnects immediately to an async C++ stdin reader thread (`{"cmd":"cancel","req_id":...}`) that aborts generation mid-step.
   - `PrefixLruPool` (`INK_PREFIX_SLOTS=4`) stores up to 4 SWA-validated KV + `ShortConv` + `DSpark` prefix checkpoints and calls `invalidate_after(write_pos)` before every prefill/decode write so diverged client branches are invalidated while shared system/tool prefixes (`pos <= write_pos`) remain bit-exact and reusable across interleaved sessions.
2. **OpenAI `tool_choice`, Parallel Tool-Call JSON Repair, Read-Only Skills Runtime & `inkling-pascal` MCP Bridge (`front/tokenizer_inkling.py`, `front/skills.py`, `mcp/inkling_mcp.py`):**
   - Implements full OpenAI `tool_choice` (`"auto"`, `"none"`, `"required"`, and named `{"type":"function","function":{"name":...}}`) plus parallel tool-call extraction with tolerant balanced-brace & trailing-comma JSON repair.
   - Adds opt-in sandboxed read-only local skills (`pascal_driver_audit`, `vram_fit_calc`, `python_ast_check`, `workspace_search`) over `GET /api/skills` + `POST /api/skills/exec` (`use_builtin_skills: true`) and a zero-dependency stdio MCP bridge (`mcp/inkling_mcp.py`) exposing `inkling_ask`, `inkling_code_review`, `inkling_status`, and `inkling_skills`.
3. **Loop-Aware Pascal `sm_61` Quantization (`tools/quantize_pascal.sh` `--only pf-opt | pf-q4_1 | pf-all`):**
   - Because Inkling-2-Mini runs `[6, 18) × 3`, those 12 core layers account for **36 of 48 virtual layers (`75%` of total forward depth)**. `--only pf-opt` derives `inkling-2-mini-PF-P6000-Optimum.gguf` (`18.61 GiB`, `6.13 BPW`) from Kraken Wave 2 `PF-Q8_0` with `blk.6..17` at `Q6_K`/`Q8_0`, `1×` edge layers `blk.0..5,18..23` at `Q4_K`/`Q4_1`, `output.weight` at `Q8_0` (`VHead6p2` active), and all 478 norms/routers/loop controllers in `F32`.
   - `--only pf-q4_1` builds repaired `inkling-2-mini-PF-Q4_1.gguf` (`14.99 GiB`, `4.94 BPW`), fixing the legacy `17.13 GiB` `F32 lm_head` -> `Q8_0` (`-2.14 GiB` VRAM, re-enabling lossless `VHead6p2` on Dual P6000 and Dual GTX 1080 Ti) while auditing all `704/704` tensors (`0` `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`).
