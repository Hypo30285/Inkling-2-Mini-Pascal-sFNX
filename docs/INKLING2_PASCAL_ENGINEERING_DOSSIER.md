# Inkling-2-Mini Pure-Pascal (`sm_61`) `sFNX` + `DSpark` Multi-GPU Engine — Engineering Dossier

**Date:** December 30, 2026 *(v1.2 live benchmarks: Dec 14, 2026; v1.3/v1.4 engine, GUI, streaming, skills/MCP & quant tooling verification: Dec 30, 2026)* · **Owner:** Tom (`Hypo30285` / `Beer-Gut-Boomer`) · **Workstation:** HP Z420 (`Intel Xeon E5-2697 v2` `12C/24T` Ivy Bridge-EP `AVX1+F16C`, `128 GiB` DDR3-1866 ECC [`EDAC CE = 0`], Dual `NVIDIA Quadro P6000 24 GB` Pascal `GP102 sm_61`, `Samsung SSD 9100 PRO 2TB` + `8 TB WD HDD` SHA-256 Master Mirror)
**GitHub Repository:** https://github.com/Hypo30285/Inkling-2-Mini-Pascal-sFNX (`pascal-v1.4`)
**Hugging Face Models (Apache 2.0):** https://huggingface.co/Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF (`PF-Q4_1`, `PF-Q8_0`, `GP104-Q4_1`, `GP104-Q4_0`, `P6000-Optimum`, `Pure Q8_0`, `DSpark Q8_0`)
**Interactive HTML Version (Live Rendered Web Page):** https://hypo30285.github.io/Inkling-2-Mini-Pascal-sFNX/INKLING2_PASCAL_ENGINEERING_DOSSIER.html *(interactive charts, Pascal VRAM/download calculator, 20-problem `coding_eval_v1` explorer, Dark/Light high-contrast toggle; HTML source in [`INKLING2_PASCAL_ENGINEERING_DOSSIER.html`](INKLING2_PASCAL_ENGINEERING_DOSSIER.html); also served locally at `http://127.0.0.1:8098/dossier`)*

---

## 1. Executive Summary

This engineering program built a clean-sheet, **Pure-Pascal (`sm_61` ONLY — zero `sm_70+` Volta/Turing/Ampere/Hopper/Blackwell code, zero Tensor Cores, zero `AVX2/FMA3/BMI2` host instructions)** multi-GPU (`1 / 2 / 4 / 8` GPUs) `sFNX` + `DSpark` inference engine, OpenAI-compatible frontend, cross-platform installer, and 3 Studio GUIs (`Native Linux GTK3`, `Cross-Platform Python Tkinter`, and `Browser Studio`) for Thinking Machines' **`Inkling-2-Mini` (`inkling2_loop`)** across NVIDIA Pascal **GP104** (`GTX 1070`, `GTX 1080`, `Quadro P4000`, `P5000`) and **GP102** (`GTX 1080 Ti`, `Titan Xp`, `Quadro P6000`, `Tesla P40`) hardware.

Across three disciplined engineering waves — **Initial Engine & GP104/GP102 Quant Suite (`Row #10`)**, **Accuracy Optimization (`Row #10b`)**, and **Stages 1–5 Speed Optimization (`Row #10c` / `pascal-v1.2`)** — the engine exceeded both goals: **`>100 tok/s` sustained coding throughput** and **`95%–100%` 1-shot / `100%` (`<=1` self-repair) accuracy** on the 20-problem execution-verified `coding_eval_v1` benchmark, with **`EDAC CE = 0`** across the entire test campaign.

### Headline Scoreboard (`pascal-v1.2` vs. `v1.1` Baseline & `llama.cpp-upstream`)

| Model / Hardware Configuration | Size / Fit | **`pass@1` (1-Shot)** | **`repair <= 1`** | Med `pp` (t/s) | **Med `tg` (Peak)** | Speed Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`GP104-Q4_1` (`2× P6000`, `:8098`)** | `14.98 GiB` (`2× 1080 Ti`) | **`19/20 (95.0%)`** | **`20/20 (100%)`** | **`407.15`** | **`103.70`** (**`145.90`** pk) | **`+34.2%`** vs v1.1 (`77.3`) |
| **`P6000-Optimum` (`2× P6000`, `:8098`)** | `19.62 GiB` (`2×/1× P6000`) | **`19/20 (95.0%)`** | **`20/20 (100%)`** | `348.10` | **`97.50`** (`117.80` pk) | **`+47.3%`** vs v1.1 (`66.2`) |
| **`Pure Q8_0` (`2× P6000`, `:8098`)** | `25.91 GiB` (`2× P6000/P5000`) | **`20/20 (100.0%)`** | **`20/20 (100%)`** | `343.35` | **`96.25`** (`120.30` pk) | **`+48.8%`** vs v1.1 (`64.7`) |
| **`2× 11 GB GTX 1080 Ti` Balloon (`nvdriver BAR1_P2P`)** | `GP104-Q4_1 + KV8 64K + VRAM w1` | `256/256` exact | — | — | **`106.28`** (`109.38` pk) | **`+15.9%`** vs `HOST_UVA` (`91.68`) |
| **`2× 8 GB GP104` Balloon (`nvdriver BAR1_P2P`)** | `GP104-Q4_0 + KV8 32K + 87% CLOCK` | `0` OOM | — | — | **`94.50`** | Auto host-RAM `markov_w1` |
| *Reference: `llama.cpp-upstream` (`P6000-Opt`, `32K`)* | *`2× P6000` (`Q8_0` OOMs)* | — | — | — | *`25.57`* | **`3.8×` slower than `sFNX`** |

---

## 2. Mandatory NVIDIA Pascal (`sm_61`) Driver & `nvdriver` P2P Requirement

- **Current NVIDIA drivers (`590+` / `R595+`) and CUDA `13.0+` WILL NOT WORK with Pascal (`sm_61`).** CUDA `12.8` or `12.9` (`< 13.0`) is mandatory.
- **Multi-GPU GeForce GTX / Titan (`GTX 1070`, `GTX 1080`, `GTX 1080 Ti`, `Titan Xp`) MUST use `nvdriver`** to unlock direct `BAR1_P2P` (`https://github.com/nvdriver/nvdriver` on Linux; `https://github.com/nvdriver/nvdriver-windows` on Windows). Stock NVIDIA drivers disable P2P on GeForce cards, dropping `2× 1080 Ti` throughput from **`106.28 tok/s` to `91.68 tok/s` (`-13.7%`)**.
- **Factory NVIDIA `580 LTS` drivers** are supported **ONLY** for **Quadro / Tesla** GPUs (`P4000`, `P5000`, `P6000`, `P40`) or **single-GPU** Pascal setups.

---

## 3. Z420 PolyStrata Eval Tracker (`Rows #10, #10b, #10c`)

### 3.1 Ground Rules
1. Change one variable / stage per verification run.
2. Lock prompts, seeds, sampling parameters, and method card settings across runs.
3. Measure medians of `>= 3` runs (and full `N=20` live suites) with prefill (`pp`) and decode (`tg`) separated.
4. Preserve raw JSON outputs, engine logs, `nvidia-smi`, `sensors`, and EDAC `ce_count` for every row.
5. Re-run parity and control baselines whenever kernels change.

### 3.2 Method Card

| Setting | Verified Production Value (`pascal-v1.4`) |
| :--- | :--- |
| Base Architecture | `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, `N_EMB=2304`, `24` phys / runtime `1..6` loop passes default `[6,18)×3 = 48` virt layers, `128` top-8 experts, `FF=1152`, `SiTU`, `AttnRes`, `SCONV_K=4`, `200,058` unpadded vocab, `30.0` softcap) |
| Audited Pascal Quants | `PF-P6000-Optimum` (`18.61 GiB`, loop-aware `blk.6..17` `Q6_K/Q8_0`), `PF-Q4_1` (`14.99 GiB` v2 `Q8_0 lm_head` / `17.13 GiB` v1), `PF-Q8_0` (`25.91 GiB`), `GP104-Q4_1` (`14.98 GiB`), `GP104-Q4_0` (`14.52 GiB`), `P6000-Optimum` (`19.62 GiB`), `Pure Q8_0` (`25.91 GiB`) — all `704/704` tensors audited (`0` `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`) |
| Speculative Drafter | 4-gram Suffix N-Gram cascade (`< 2 µs`, lossless Dirac `q`) + `dspark-Inkling-2-Mini-Z420-Q8_0.gguf` (`386 MiB`, `3`-layer TP=`NCARD`, taps `[5,23,41,48]`, `7`-step RNN Markov head, auto-VRAM `markov_w1`, `p_cum=0.45`, EMA adaptive horizon, `dspark_graphs=true`) |
| LM Head & Sampling | Lossless `6+2` split-plane `VHead6p2` (`vhead_6p2=true`, `dspark_fasthead=0`), selective `FP64` coin-flip logit tie-breaker (`margin < 1e-3`), GPU Top-128 + sparse penalties, exact Leviathan/Chen acceptance, entropy `DynTemp` + 12-gram `ThinkLoopGuard` (`+0.25` escape burst) |
| `coding_eval_v1` Recipe | `reasoning_effort=medium`, `T_think=0.6`, `T_ans=0.0` (zero-copy greedy fast-path), `retry_think_T=0.9`, `top_p=0.95`, `top_k=0`, `presence_penalty=0.0`, `DRY=0.0`, `budget=24,576`, `max_tokens=32,768`, `seeds=42/43/44` |
| Build Flags & Toolchain | CUDA `12.9.86`, `-O3 -gencode arch=compute_61,code=sm_61` (**zero `--use_fast_math`**), `-march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma` |
| Thermals & Hardware Integrity | Dual Quadro P6000 `75–76°C`, `~81 W`/card, Xeon E5-2697 v2 `39–44°C`, **`EDAC CE = 0`** (`mc0=0, mc1=0`) |

### 3.3 Results Log Progression

| Row | Milestone | `coding_eval_v1` `pass@1` (`N=20`) | `repair <= 1` | Live Med `pp` (t/s) | Live Med `tg` (Peak) | Hardware / Audit Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **#10** | Initial Pure-Pascal Engine + GP104 `Q4_1`/`Q4_0` (`--no-thinking` baseline) | `Q4_1: 11/20` · `Opt: 10/20` · `Q8_0: 10/20` · `Q4_0: 7/20` | — | `262.2–351.1` | `82.0–100.9` (`131.8` pk) | `832/832` Gate 2 Parity, `0` spills |
| **#10b** | Accuracy Opt: GPU Top-128, Leviathan/Chen `DSpark`, Split-Temp, `pen=0.0`, Budget Closer, `<=2` Self-Repair | `Opt: 20/20 (100%)` · `Q4_1: 18/20 (90%)` · `Q8_0: 17/20 (85%)` *(Control `pen=0.5`: `16/20`)* | **`20/20 (100%)`** all 3 | `Q4_1: 365.9` · `Q8_0: 289.1` · `Opt: 285.8` | `Q4_1: 77.3` (`110.1` pk) · `Opt: 66.2` · `Q8_0: 64.7` | `65/65` 2-GPU & `56/56` 1-GPU unit tests, `EDAC CE=0` |
| **#10c** | **Speed v2 (`pascal-v1.2`, Stages 1–4B):** Adaptive `p_cum=0.45`, Auto-VRAM `w1`, Graphed `int4` `DSpark`, Compact MoE (`exact xsum`, `LPR=4/8`), `TB=8` Dense + Fused `loop_ctrl`, Lossless `VHead6p2` | **`Q4_1: 19/20 (95%)`** · **`Opt: 19/20 (95%)`** · **`Q8_0: 20/20 (100%)`** | **`20/20 (100%)`** all 3 | **`Q4_1: 407.15`** · **`Opt: 348.10`** · **`Q8_0: 343.35`** | **`Q4_1: 103.70` (`145.90` pk)** · **`Opt: 97.50` (`117.80` pk)** · **`Q8_0: 96.25` (`120.30` pk)** | **`145/145`** 2-GPU & **`136/136`** 1-GPU tests, `dp4a=7,284`, `0` spills, `0` banned ISA, `EDAC CE=0` |
| **#10d** | **`pascal-v1.3` / `v1.4` (`c967e37..8f9327a`, Dec 30 · 17 Atomic Code Commits):** Bulk-pin DMA + `MemAvailable` guard, zero `--use_fast_math` + `FP64` 3-pass loop reductions + coin-flip tie-breaker, native `Split-Q4_1`/`Q4_0` + loop-aware `PF-P6000-Optimum` (`18.61 GiB`) & repaired `PF-Q4_1 v2` (`14.99 GiB`, `VHead6p2`, 13 presets), 4-gram Suffix + adaptive horizon, 4-slot KV-safe `PrefixLruPool`, 3× loop-core CLOCK + multi-CTA cold DMA, `--loop-passes 1..6`, `DynTemp` + `O(1)` long-cycle & 4-gram novelty `ThinkLoopGuard`, concurrent FIFO SSE scheduler + async cancel, OpenAI `tool_choice` + parallel tool-call JSON repair + read-only skills + `inkling-pascal` MCP bridge | *Queued (live Dual-P6000 jobs active)* | *Queued* | *Queued* | *Queued* | **CUDA `12.9.86`: `159/159`** unit tests, `dp4a=14,412`, `0` spills, `0` fast_math, `0` banned ISA, GTK3 `7/7`, Tk `6/6`, Server `12/12`, Tok `7/7`, Skills `5/5`, MCP `3/3` |

---

## 4. Engineering Deep Dive: Closing the Speed Gap with `Q4R`

Stage 0 `INK_PHASE_TRACE=1` profiling established that `Inkling-2-Mini`'s `48` virtual layers (`[6, 18) × 3`) were **not** an insurmountable architectural wall — the true bottlenecks were software-solvable:

1. **Adaptive `DSpark` Early-Stop & `T=1..8` Verify Graphs (Stage 1):** Replaced fixed `T=8` verification with online Milakov–Gimelshein full-200K `p_step = 1/Z` early stopping (`p_cum=0.45`, `min_drafts=1`), pre-captured `T=1..8` target CUDA graphs, and a zero-copy answer-phase greedy fast-path.
2. **Auto-VRAM `markov_w1`, CUDA-Graphed `DSpark`, and `int4` `4× __dp4a` Body GEMM (Stages 2 & 4A):** Auto-uploading `markov_w1` (`51.9 MiB`) when `>=256 MiB` VRAM is free, capturing `body_graphs[B]` + `markov_graph_{greedy,topk}`, replacing CPU Top-K with pure-`sm_61` 4-pass radix Top-64 (`30` regs), and vectorizing `k_ds_gemm_q8s` to `16B int4` + `4× __dp4a` cut total `DSpark` latency **`3.0×` (`7.4 -> 2.5 ms/rd`)**.
3. **Compact MoE + Exact int32 `xsum` + `TB=8` Dense + Fused `float4` `loop_control` (Stages 3 & 3b):** `__ballot_sync` active-expert compaction (`grid.y = min(N_EXP, T*TOP_K)`), exact int32 `xsum` Split-Q8 `Q4_K`/`Q6_K` (`3.3×` lower `Q4_K` quantization error), auto `LPR=4/8` `down`, `TB=8` `k_dense_q8s` (`T >= 5`), and fused `float4` `loop_control` (`-41%`).
4. **Lossless `6+2` Split-Plane `VHead6p2` (Stage 4B):** Adapted `6+2` split-plane quantization to `cols % 256 == 0` (`N_EMB = 2304`, `0 MiB` extra weight VRAM), cutting target `lm_head` **`2.16×` (`1.79 -> 0.83 ms/step`)** with `256/256` bit-exact parity (`max_err = 0.0`).
5. **Ruled-Out Hypothesis (Documented Transparently):** Spherical k-means `DSpark FASTHEAD` (`K=128..384`) was empirically falsified because `DSpark`'s RNN `markov_w2` shift moves winning tokens outside `output.weight` clusters (`dspark_acc` fell `61.0% -> 17.7%–28.0%`). Defaulted `dspark_fasthead=0` and `vhead_6p2=true`.

### 4.1 `pascal-v1.3` Reliability, Precision, DMA & Adaptive Decoding Wave (`Dec 30, 2026`, 12 Atomic Code Commits)

1. **Multi-Slab Bulk-Pin DMA + OS RAM Reserve Guard (`c967e37`, `b74565b`):** 4K-aligned multi-slab `cudaHostRegister` pools with coalesced async H2D uploads and an `8 GiB` `MemAvailable` guard (`INK_PIN_RESERVE_GIB`).
2. **Strict IEEE-754 + FP64 3-Pass Loop Reductions & Coin-Flip Tie-Breaker (`5f63be9`, `1416c11`):** Removed `--use_fast_math`, upgraded RMSNorm/Softmax/`AttnRes`/`loop_control` reductions to `FP64`, and added selective `FP64` logit re-evaluation when Top-1 vs Top-2 greedy margin `< 1e-3`.
3. **Kraken Wave 2 Tier-3 Native `Split-Q4_1`/`Q4_0` Kernels & 12 Presets (`63cb6b9`, `8296c22`, `9459540`):** Full `sm_61 __dp4a` dense + MoE `gate_up_exps` kernels (`max_err <= 9.59e-6`) plus `PF-Q4_1` / `PF-Q8_0` presets across all 3 Studio GUIs.
4. **4-Gram Suffix N-Gram Cascade + EMA Adaptive Horizon (`26468fa`):** `< 2 µs` exact 4-gram history speculation ahead of `DSpark` (lossless Dirac `q`, `mc_err = 0.0015`) + acceptance-driven block horizon adaptation.
5. **SWA-Safe Multi-Turn Prefix Cache (`4baa52e`):** Exact circular-SWA-validated KV + `ShortConv` (`0.00e+00` restore error) + `DSpark` prefix reuse across turns.
6. **3× Loop-Core CLOCK Priority & Multi-CTA Parallel Cold DMA (`30f5632`):** Weighted looped-core (`blk.6..17`) retention (`4/4` kept under eviction pressure) + CUDA-Graph-safe 2-stage parallel cold-expert UVA DMA (`k_moe_ecache_plan` + `k_moe_ecache_copy`).
7. **Runtime Variable Loop Depth (`ca11d70`):** Dynamic `inkling2_loop.loop.count` (`1..6` passes, `24..84` virtual layers) + `--loop-passes` / `INK_LOOP_PASSES` override.
8. **Temperature Adaptation & Long-Loop Guard (`63701ed`, `1874c56`):** Entropy-driven `DynTemp` (`H_ref = ln(min(k,64))`, `mc_err = 0.0016` Leviathan/Chen parity) + `O(1)` full-trace `8192`-tok 12-gram long-cycle index + rolling `512`-tok 4-gram novelty-collapse detector (`< 0.28` × 2 after `1024`-tok grace -> `+0.25` escape burst -> automatic `force_close_think()` on unescaped spirals).

### 4.2 `pascal-v1.4` Studio GUI, Multi-Request Streaming, Tooling/Skills/MCP & Loop-Aware Quantization Wave (`Dec 30, 2026`, Commits `79ba8c2..8f9327a`)

1. **Studio GUI Parity (`79ba8c2`):** Exposed `DynTemp`, Long-Loop Guard, variable `loop_passes`, suffix/prefix toggles, live telemetry, and structured tool-call cards across GTK3 (`7/7`), Tkinter (`6/6`), and Browser Studio (JS syntax verified).
2. **Concurrent SSE Queue + Async Cancel + 4-Slot KV-Safe `PrefixLruPool` (`a35125d`):** Bounded FIFO request scheduler with SSE `: queued` keep-alive heartbeats, HTTP `429` backpressure, immediate C++ `req_id` cancellation on client disconnect, and 4-slot SWA/KV-safe prefix pool (`159/159` unit tests, `9/9` server tests).
3. **OpenAI `tool_choice`, Parallel Tool-Call JSON Repair, Built-In Skills & `inkling-pascal` MCP (`5838c44` + Local Z420 Harness `625a986`/`fb2535e`):** Full `tool_choice` (`auto`/`none`/`required`/named), tolerant JSON repair, opt-in read-only local skills (`/api/skills`, `/api/skills/exec`, `5/5` PASS), stdio MCP bridge (`mcp/inkling_mcp.py`, `3/3` PASS), and `z420-harness.sh` `:8098` routes (`12/12` server tests).
4. **Loop-Aware `PF-P6000-Optimum` (`18.61 GiB`) & Repaired `PF-Q4_1 v2` (`14.99 GiB`, `VHead6p2`) Quantization Recipes (`8f9327a`):** Added `--only pf-opt|pf-q4_1|pf-all` and strict `704/704` per-layer audits to `tools/quantize_pascal.sh` plus the 13th hardware preset `serve/2xp6000-pf-opt.json` and `vhead_6p2=true` on `PF-Q4_1` presets (local CPU-only quantization & HF replacement queued behind the in-progress `PF-Q8_0` master download and active Dual-P6000 jobs).

---

## 5. Verified Artifact & SHA-256 Registry

### Production Engine & Studio Binaries (`pascal-v1.4`, CUDA `12.9.86`, `sm_61` + Ivy Bridge, `0` `--use_fast_math`)

| Binary | Target | Static Audit (`SASS` / `Host ISA`) | SHA-256 |
| :--- | :--- | :--- | :--- |
| `bin/sfnx-inkling` | `INK_NCARD=2` Server | `sm_61` only, `dp4a=14,412`, `0` spills, `0` banned host ISA | `75daa32f820fa630b1aeb31cbb70360f9e324ddaa3af4b02e4edd3866d29b963` |
| `bin/sfnx-inkling-1gpu` | `INK_NCARD=1` Server | `sm_61` only, `0` spills, `0` banned host ISA | `9c1359ecfdedb56bae202462d43a24b0d2effacbbfebc0e91dda72edf68a9acf` |
| `bin/ink_run` | `INK_NCARD=2` CLI | `sm_61` only, `dp4a=14,412`, `0` banned host ISA | `c82c3df4ff81978a853d890682d37f7b35d78d722f5e59dee088ad6cbbeaa2cd` |
| `bin/inkling-studio` | Native Linux GTK3 GUI (High-Contrast WCAG AAA, 13 presets) | `0` Electron/Node, `0` banned host ISA | `070aac30bd6cd695ce1195d78c61b6f0e5bc56a6a7fb32a22054cb8749e8f771` |

### Published & Staged Pascal `sm_61` GGUFs (`Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF`)

| File | Size | SHA-256 | Status |
| :--- | :---: | :--- | :--- |
| `inkling-2-mini-PF-P6000-Optimum.gguf` *(Loop-Aware Kraken Wave 2)* | `18.61 GiB` | `a539e04ce39bb68cbc66c2ce3679b2b9394194479bb589e5edaeea869ea729ff` | Built, `704/704` audited, staged (pending live GPU gate & HF upload) |
| `inkling-2-mini-PF-Q4_1.gguf` *(Repaired v2, `Q8_0 lm_head` + `VHead6p2`)* | `14.99 GiB` | `49c794fc40a8e22195e5d81aea91eb100e8a643e465e706db3e45b6468d05707` | Built, `704/704` audited, staged (replaces v1 on HF after GPU gate) |
| `inkling-2-mini-PF-Q4_1.gguf` *(Legacy v1 on HF, `F32 lm_head`)* | `17.13 GiB` | `00f11686c39bc15cd0db599bae86a26e534ee32596c85b45ad9fe265ea9e0283` | Live on HF (being superseded by `14.99 GiB` v2) |
| `inkling-2-mini-PF-Q8_0.gguf` *(Kraken Wave 2 Tier-3)* | `25.91 GiB` | `a964797cbcb3b719c0834977c8dccff3a8b4046d30f8da9b092b1069d250bd1b` | Live on HF & NVMe-staged |
| `Inkling-2-Mini-Pascal-GP104-Q4_1.gguf` | `14.98 GiB` | `a63d075af562e3926b68d5ca2c30bcc30046204a3c8149a8dbbb16051a791b06` | Live on HF & verified |
| `Inkling-2-Mini-Pascal-GP104-Q4_0.gguf` | `14.52 GiB` | `d7dbd977094af031b8c1610146901d095efd9292ee1c21cf9623c2fc4d1fd37e` | Live on HF & verified |
| `Inkling-2-Mini-P6000-Optimum.gguf` | `19.62 GiB` | `7179f7f05bf0e1cc9eb4e4afef254937ac91aa3e77ada796dd15bbd8c825f326` | Live on HF & verified |
| `Inkling-2-Mini-Q8_0.gguf` | `25.91 GiB` | `d57542f8aea5d7639beba5fc4ae7f584754916f63ac5d5a69328c27f652f45da` | Live on HF & verified |
| `dspark-Inkling-2-Mini-Z420-Q8_0.gguf` | `386 MiB` | `88967b6b7cc558117d786204b95b712137eca6b77c0835cc18752b4b2cc0e236` | Live on HF & verified |

---

## 6. Per-Run Verification Checklist
- [x] Engine commits, build flags (`sm_61` + Ivy Bridge), and portable `serve/*.json` launch configs recorded
- [x] Method card 100% populated
- [x] Separate prefill and decode medians logged (`N=3` physical balloons + `N=20` live `:8098` `coding_eval_v1` across all 3 models)
- [x] Raw JSON artifacts committed under `results/`
- [x] `nvidia-smi`, `sensors`, and `EDAC CE = 0` captured before & after every run
- [x] Warm page cache / `100%` VRAM & `CLOCK` residency states explicitly documented
- [x] Production `Q4R :8099` (`p6000-vision-gpu`) restored and verified healthy (`HTTP 200`, `131K`, `images: true`)

---

## 7. Standard OpenAI-Compatible API & Monitoring Endpoint Hooks (`:8098`)

`front/server.py` exposes drop-in standard endpoints (with CORS and optional `Authorization: Bearer` auth) compatible with the OpenAI Python/JS SDKs, OpenCode, Cline, Roo Code, Continue.dev, Aider, Open WebUI, LiteLLM, LangChain, and Prometheus:

| Endpoint | Standard Hook / Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | Standard OpenAI Chat Completions (concurrent FIFO SSE streaming with `: queued` heartbeats & cancel, non-streaming, `tools`/`tool_choice`/parallel `tool_calls` with JSON repair/`use_builtin_skills`, `reasoning_content`, `reasoning_effort`, split `think_temperature`/`answer_temperature`, `dyntemp_range`/`dyntemp_exp`, `think_loop_boost`, `thinking_budget_tokens`, `usage`, `timings`) |
| `GET /v1/models` | Standard OpenAI model discovery list (`id`, `max_context`, `effort_levels`) |
| `GET /health` | Live JSON readiness, P2P transport (`BAR1_P2P`/`HOST_UVA`), `queue` stats, Pascal driver audit, per-GPU VRAM/Temp/Watts |
| `GET /metrics` | Prometheus text exposition incl. queue/cancel gauges (`?format=json` for JSON telemetry) |
| `GET /api/skills` & `POST /api/skills/exec` | Opt-in read-only local skills catalog & executor (`pascal_driver_audit`, `vram_fit_calc`, `python_ast_check`, `workspace_search`) |
| `GET /api/{driver-check,presets,config}` & `POST /api/mode` | Live Pascal driver audit, 13-preset inspection, and programmatic preset switching/stopping |
| `GET /` & `mcp/inkling_mcp.py` | Built-in Browser Studio UI & zero-dep stdio MCP bridge (`inkling_ask`, `inkling_code_review`, `inkling_status`, `inkling_skills`) |
