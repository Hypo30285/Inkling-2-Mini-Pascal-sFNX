# ⚡ `sfnx-inkling2-pascal` — Pure-Pascal (`sm_61`) Engine & Studio for Inkling-2-Mini

**Pure NVIDIA Pascal (`sm_61` ONLY — GP104 & GP102, Zero Tensor Cores, Zero `sm_70+`) Multi-GPU Tensor-Parallel (`1 / 2 / 4 / 8` GPUs) Inference Engine + `DSpark` Block-Diffusion Speculative Decoding + Lightweight OpenAI Frontend + Native GTK3 & Cross-Platform Tkinter Studio GUIs.**

---

> [!CAUTION]
> ## ⚠️ MANDATORY NVIDIA PASCAL (`sm_61`) DRIVER REQUIREMENT — READ FIRST
>
> 1. **Current NVIDIA drivers (`590+` / `R595+`) WILL NOT WORK with Pascal (`sm_61`).** You **MUST** build and run with **CUDA `12.8` or `12.9` (`< 13.0`)**.
> 2. **Multi-GPU GeForce GTX / Titan (`GTX 1070`, `GTX 1080`, `GTX 1080 Ti`, `Titan Xp`) MUST use `nvdriver`** to unlock direct BAR1 Peer-to-Peer (`BAR1_P2P`):
>    - **Linux:** [https://github.com/nvdriver/nvdriver](https://github.com/nvdriver/nvdriver)
>    - **Windows:** [https://github.com/nvdriver/nvdriver-windows](https://github.com/nvdriver/nvdriver-windows)
>    - *Hardware-verified on dual `GTX 1080 Ti` running [`Qwen4-35B-A3B-Pascal-GP102-sFNX-Race`](https://github.com/Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race) at `>110 tok/s` in `Q4`.*
> 3. **Factory NVIDIA `580 LTS` drivers** are supported **ONLY** for **Quadro / Tesla** cards (`P4000`, `P5000`, `P6000`, `P40`) or **single-GPU** Pascal setups.

| Pascal Hardware Configuration | Recommended Driver | CUDA Toolkit | P2P Transport |
| :--- | :--- | :---: | :---: |
| **Multi-GPU GeForce GTX / Titan** (`1070`, `1080`, `1080 Ti`, `Titan Xp`) | **`nvdriver` (REQUIRED)** | `12.8` / `12.9` (`< 13.0`) | Direct `BAR1_P2P` |
| **Multi-GPU Quadro / Tesla** (`P4000`, `P5000`, `P6000`, `P40`) | **Factory NVIDIA `580 LTS`** or `nvdriver` | `12.8` / `12.9` (`< 13.0`) | Direct `BAR1_P2P` |
| **Single-GPU Pascal** (any GP104 / GP102) | **Factory NVIDIA `580 LTS`** or `nvdriver` | `12.8` / `12.9` (`< 13.0`) | Single-card (`NCARD=1`) |
| **Any Pascal GPU on NVIDIA `590+` / `R595+` or CUDA `13.0+`** | **❌ UNSUPPORTED — WILL NOT RUN** | — | — |

---

## Architecture & Pure-Pascal Design

`sfnx-inkling2-pascal` implements Thinking Machines' **`Inkling-2-Mini` (`inkling2_loop`)** directly in native Pascal `sm_61 __dp4a` CUDA kernels without `llama.cpp`'s 10.4 GiB static compute graph:

- **Looped MoE Geometry & Compact `sm_61` Kernels:** `N_EMB = 2304`, `24` physical layers with looped core `[6, 18) × 3` passes (`48` virtual layers), `128` routed experts (`top-8`, `FF = 1152`), `SiTU` activation (`beta = 4.0`, `linear_beta = 25.0`), `AttnRes` (`block_size = 6`), `40` SWA (`1024`) + `8` global full-attention layers, `SCONV_K = 4` short convolutions, `200,058` unpadded vocabulary (`30.0` logit softcap). Active-expert MoE compaction (`grid.y = min(N_EXP, T*TOP_K)`), coalesced `int4` Split-Q8 `Q4_K`/`Q6_K` with exact int32 `xsum`, auto-tuned `down` LPR (`4` for `Q4_0`/`Q4_1`, `8` for `Q8S`), `TB=8` `k_dense_q8s` (`T >= 5`), fused `float4` F32 `loop_control` (`-41%` loop-ctrl time), and lossless `6+2` split-plane `VHead6p2` LM head (`cols % 256 == 0`, `0 MiB` extra weight VRAM, `2.16×` faster target `lm_head`).
- **`DSpark` Block-Diffusion Speculative Drafter (Speed v2):** `3`-layer TP=`NCARD` drafter (`dspark-Inkling-2-Mini-Z420-Q8_0.gguf`, `386 MiB`) with `4`-tap target injection (`[5, 23, 41, 48]`), `16B int4 4× __dp4a` `k_ds_gemm_q8s` (`body` cut `6.02 -> 1.97 ms/rd`), auto-VRAM `markov_w1` (`51.9 MiB` `Q8_0` when `free_after_reserve >= 256 MiB`, automatic host-RAM fallback on `2× 8 GB GP104`), per-card CUDA-graphed `DSpark` body & Markov head (`body_graphs[B]`, `markov_graph_{greedy,topk}`), pure-`sm_61` 4-pass radix Top-64, lossless `VHead6p2` (`dspark_fasthead=0`), adaptive cumulative-probability early-stop (`dspark_p_cum=0.45`, `min_drafts=1`, `T=1..8` pre-captured verify graphs), and rollback-safe short-conv snapshots (`7.4 -> 2.5 ms/rd`, `3.0×` faster).
- **Exact Pascal `sm_61` + Ivy Bridge Host ISA Hygiene:**
  - Device SASS audited via `make sass-check`: strictly `sm_61` ONLY (`0` `HMMA/IMMA`, `0` `HFMA2/HMUL2/HADD2`, `>0` `IDP4A`).
  - Host binaries (engine + native GTK3 GUI) compiled strictly with `-march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma` and verified via `objdump -d` (`0` `AVX2`, `FMA3`, `BMI2`, or `AVX-512` instructions).
- **Zero-Blocker Multi-GPU Ring:** Early `< 4 MiB` ring allocation works even on `256 MiB` BAR1 GP104/GP102 cards, with live `probe_ring_buffers()` selecting `BAR1_P2P` (or automatic `HOST_UVA` fallback) and optional `INK_RING_F32=1` exact FP32 wire mode.
- **Dynamic CLOCK `ExpertCache` + `KV8`:** Fits `16 GB` (`2× 8 GB` GP104 or `1× P5000`) and `22 GB` (`2× GTX 1080 Ti`) setups cleanly with host-RAM `tok_embd` (`0 MiB` VRAM), INT8 per-head KV cache (`KV8`), and dynamic CLOCK hot-expert caching.

---

## GP104 & GP102 Hardware Presets (`serve/*.json`)

All 9 presets bind to **`http://127.0.0.1:8098`** by default so `sfnx-inkling2-pascal` never collides with `Q4R` on `:8099`.

| Preset ID (`serve/<id>.json`) | Target Pascal Hardware | Quantization (Size) | `NCARD` | Context / KV | Residency Mode |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`2xp6000-opt`** *(Default)* | `2× Quadro P6000 / P40` (`48 GB`) | `P6000-Optimum` (`19.62 GiB`) | `2` | `262K` / `FP16` | `100% VRAM` (`~14.5 GiB/card`) |
| **`2xp6000-q8_0`** | `2× Quadro P6000 / P40` (`48 GB`) | `Pure Q8_0` (`25.91 GiB`) | `2` | `131K` / `FP16` | `100% VRAM` (`~15.4 GiB/card`) |
| **`2xp6000-q4_1`** | `2× Quadro P6000 / P40` (`48 GB`) | `GP104-Q4_1` (`14.98 GiB`) | `2` | `262K` / `FP16` | `100% VRAM` (`~12.0 GiB` free/card) |
| **`1xp6000-opt`** | `1× Quadro P6000 / P40` (`24 GB`) | `P6000-Optimum` (`19.62 GiB`) | `1` (`bin/sfnx-inkling-1gpu`) | `64K` / `KV8` | `100% VRAM` (`~21.0 GiB`) |
| **`2xp5000-q8_0`** | `2× Quadro P5000` (`32 GB`) | `Pure Q8_0` (`25.91 GiB`) | `2` | `32K` / `KV8` | `100% VRAM` (`~13.6 GiB/card`) |
| **`1xp5000-q4_0`** | `1× Quadro P5000` (`16 GB`) | `GP104-Q4_0` (`14.52 GiB`) | `1` (`bin/sfnx-inkling-1gpu`) | `16K–32K` / `KV8` | `100% VRAM` (`16K`) / `CLOCK` (`32K`) |
| **`2x1080ti-q4_1`** | `2× GTX 1080 Ti / Titan Xp` (`22–24 GB`) | `GP104-Q4_1` (`14.98 GiB`) | `2` | `64K` / `KV8` | `100% VRAM` (`~8.5 GiB/card`, **`nvdriver`**) |
| **`4x8gb-gp104-q4_1`** | `4× 8 GB` GP104 (`1070 / 1080 / P4000`) | `GP104-Q4_1` (`14.98 GiB`) | `4` | `64K` / `FP16` | `100% VRAM` (`~4.7 GiB/card`) |
| **`2x8gb-gp104-q4_0`** | `2× 8 GB` GP104 (`1070 / 1080 / P4000`) | `GP104-Q4_0` (`14.52 GiB`) | `2` | `16K–32K` / `KV8` | `CLOCK ExpertCache` (`~6.8 GiB/card`) |

---

## Verified Benchmarks & Parity (HP Z420 · Dual Quadro P6000 `GP102` + Ivy Bridge E5-2697 v2)

All benchmarks below were measured on the HP Z420 (`Intel Xeon E5-2697 v2` `12C/24T`, `128 GiB` DDR3-1866 ECC [`EDAC CE delta = 0`], Dual `24 GB` NVIDIA Quadro P6000 `GP102`, Driver `580.196.07`, CUDA `12.8.93`, `75–76°C` max load). Raw JSON logs live in [`results/`](results/).

### 1. Gate 2 Greedy Parity vs. `llama.cpp-upstream` (`832/832` Tokens = `100.00%` PASS)

Zero divergences across all 5 Pascal quants (`results/gate2_parity_summary.json`), plus bit-identical `HOST_UVA == BAR1_P2P`, `KV8`, and exact lossless `DSpark` verification:

| Quantization | Tensor Composition (`704/704` Audited, `0` Banned) | `P_CODE` (64 tok) | `P_MATH` (64 tok) | Step-0 `prob_cos` | Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Pure Q8_0`** (`25.91 GiB`) | `F32` norms + `Q8_0` all weights | `64/64 (100%)` | `64/64 (100%)` | `0.9990–0.9991` | `PASS` |
| **`Q6_K`** (`21.68 GiB`) | `F32` norms + `Q6_K` / `Q8_0` | `64/64 (100%)` | `64/64 (100%)` | `0.9958–0.9986` | `PASS` |
| **`P6000-Optimum`** (`19.62 GiB`) | `Q8_0` attn/embed + `Q4_K`/`Q6_K` experts | `64/64 (100%)` | `64/64 (100%)` | `0.9981–0.9994` | `PASS` |
| **`GP104-Q4_1`** (`14.98 GiB`) | `F32=478, Q4_1=24, Q4_K=24, Q8_0=178` | `64/64 (100%)` | `64/64 (100%)` | `0.9989–0.9994` | `PASS` |
| **`GP104-Q4_0`** (`14.52 GiB`) | `F32=478, Q4_0=24, Q4_K=24, Q8_0=178` | `64/64 (100%)` | `64/64 (100%)` | `0.9966–0.9996` | `PASS` |

*(Additional parity checks on `GP104-Q4_1`: `HOST_UVA` `64/64` bit-identical to `BAR1_P2P`, `KV8` `64/64` [`prob_cos=0.9999`], `DSpark` `64/64` exact lossless; `P6000-Optimum` `128/128` vs `llama-server + DSpark`.)*

### 2. Core Engine Throughput (`bin/ink_run`, `N=3` Medians, `results/z420_eval_2gpu_and_balloons.json`)

| Quantization | Context | `pp512` (tok/s) | Plain `tg128` (tok/s) | **`+ DSpark` `tg128` (tok/s)** | `DSpark` Acc / Timing | VRAM Residency (`2× P6000`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`GP104-Q4_0`** (`14.52 GiB`) | `32K` | `359.38` | `57.62` | **`85.62`** | `48.28%` (`7.8 / 43.2 ms`) | `100% VRAM` (`6.41 GiB` exp/card) |
| **`GP104-Q4_1`** (`14.98 GiB`) | `32K` / `131K` | `378.41` | `57.79` | **`83.80`** (`83.27` @ `131K`) | `46.67%` (`7.7 / 42.6 ms`) | `100% VRAM` (`6.64 GiB` exp/card) |
| **`P6000-Optimum`** (`19.62 GiB`) | `32K` / `131K` | `288.59` | `53.34` | **`70.38`** (**`70.93`** @ `131K`) | `46.67%` (`7.8 / 51.8 ms`) | `100% VRAM` (`8.96 GiB` exp/card) |
| **`Q6_K`** (`21.68 GiB`) | `32K` | `169.86` | `38.44` | **`56.06`** | `50.51%` (`6.3 / 74.4 ms`) | `100% VRAM` (`10.26 GiB` exp/card) |
| **`Pure Q8_0`** (`25.91 GiB`) | `32K` / `131K` | `285.56` | `54.73` | **`54.69`** (`54.48` @ `131K`) | `33.83%` (`7.7 / 53.2 ms`) | `100% VRAM` (`12.10 GiB` exp/card) |
| *Ref: `llama.cpp-upstream` (`P6000-Opt`)* | *`32K`* | — | — | *`25.57` (`2.77×` slower)* | *`43.38%`* | *`Q8_0` OOMs on CUDA0 (`22.4 GiB`)* |

### 3. Physical VRAM-Balloon Hardware Matrix (`bin/vram_balloon` — GP104 & GP102) & Single-GPU (`INK_NCARD=1`)

Real physical `cudaMalloc` VRAM balloons (`results/z420_eval_2gpu_and_balloons.json` & `results/z420_eval_1gpu_and_p5000.json`, plus Speed v2 real coding prompt `N=3` medians) quantify exact residency and the **`+12.9%` to `+15.9%` decode speedup of `nvdriver BAR1_P2P` vs. stock `HOST_UVA`**:

| Target Pascal Hardware Envelope | Quant & Config | Transport | `pp` Med (tok/s) | **`+ DSpark` `tg` Med (tok/s)** | Residency / Headroom |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`2× 11 GB` GTX 1080 Ti / Titan Xp (Speed v2)** (`11264 MiB`/card) | `GP104-Q4_1 + KV8` (`64K`, `VRAM w1`) | **`BAR1_P2P` (`nvdriver`)** | — | **`106.28` (`109.38` pk, `+15.9%`)** | `100% VRAM` (`>= 1.93 GiB` free, `256/256` exact) |
| **`2× 11 GB` GTX 1080 Ti (Speed v2)** *(Stock driver fallback)* | `GP104-Q4_1 + KV8` (`64K`, `VRAM w1`) | `HOST_UVA` | — | `91.68` (`-13.7%`, `256/256` exact) | `100% VRAM` (`>= 1.93 GiB` free) |
| **`2× 8 GB` GP104 (Speed v2)** (`1070/1080/P4000`, `8192 MiB`/card) | `GP104-Q4_0 + KV8` (`32K`, `host w1`) | **`BAR1_P2P` (`nvdriver`)** | — | **`94.50`** (`0` OOM) | `CLOCK` (`87.0%` VRAM, auto host-RAM `markov_w1`) |
| **`2× 16 GB` Quadro P5000** (`16384 MiB`/card, v1.0 baseline) | `Pure Q8_0 + KV8` (`32K`) | `BAR1_P2P` | `234.45` | **`62.07`** | `100% VRAM` (`>= 1.47 GiB` free) |
| **`2× 11 GB` GTX 1080 Ti / Titan Xp** (`11264 MiB`/card, v1.0 baseline) | `GP104-Q4_1 + KV8` (`32K`) | **`BAR1_P2P` (`nvdriver`)** | **`314.71`** | **`85.64`** (**`+15.3%`**) | `100% VRAM` (`>= 1.93 GiB` free) |
| **`2× 11 GB` GTX 1080 Ti** *(v1.0 stock driver fallback)* | `GP104-Q4_1 + KV8` (`32K`) | `HOST_UVA` | `258.28` | `74.29` (`-13.3%`) | `100% VRAM` (`>= 1.93 GiB` free) |
| **`2× 8 GB` GP104** (`1070/1080/P4000`, `8192 MiB`/card, v1.0 baseline) | `GP104-Q4_0 + KV8` (`16K`) | **`BAR1_P2P` (`nvdriver`)** | **`169.23`** | **`76.07`** (**`+12.9%`**) | `CLOCK` (`87.0%` VRAM, `2673/3072`) |
| **`2× 8 GB` GP104** *(v1.0 stock driver fallback)* | `GP104-Q4_0 + KV8` (`16K`) | `HOST_UVA` | `152.85` | `67.37` | `CLOCK` (`87.1%` VRAM, `2676/3072`) |
| **`1× 24 GB` Quadro P6000** (`INK_NCARD=1`) | `GP104-Q4_0` (`32K`) | `1-GPU` | `188.55` | **`56.69`** | `100% VRAM` (`>= 7.73 GiB` free) |
| **`1× 24 GB` Quadro P6000** (`INK_NCARD=1`) | `GP104-Q4_1` (`32K`) | `1-GPU` | `230.03` (`pp512`) | **`47.83`** | `100% VRAM` (`>= 7.26 GiB` free) |
| **`1× 24 GB` Quadro P6000** (`INK_NCARD=1`) | `P6000-Optimum + KV8` (`32K`) | `1-GPU` | `176.56` (`pp512`) | **`46.71`** | `100% VRAM` (`>= 2.63 GiB` free) |
| **`1× 16 GB` Quadro P5000** (`16384 MiB`, `INK_NCARD=1`) | `GP104-Q4_0 + KV8` (`16K`) | `1-GPU` | `193.91` | **`59.88`** | `100% VRAM` (`>= 1.13 GiB` free) |

### 4. End-to-End Live OpenAI `:8098` `coding_eval_v1` (`N=20` Execution-Verified Suite)

#### 4a. High-Accuracy CoT 1-Shot & Execution-Verified `<= 2` Self-Repair *(Speed v2 `pascal-v1.2` Production Recipe)*

Powered by Stages 1–4B (**adaptive `DSpark` early-stop `p_cum=0.45` + `T=1..8` verify graphs**, **auto-VRAM `markov_w1` + CUDA-graphed `int4 4× __dp4a` `DSpark` + pure-`sm_61` radix Top-64**, **compact MoE with exact int32 `xsum` & `LPR=4/8`**, **`TB=8` dense + fused `float4` `loop_control`**, and **lossless `6+2` `VHead6p2` LM head with `dspark_fasthead=0`**), paired with **GPU Top-128 + sparse penalties**, **exact Leviathan/Chen stochastic `DSpark` rejection sampling**, **phase-aware split temperature (`T_think=0.6` -> `T_ans=0.0` zero-copy greedy)**, **graceful thinking-budget closer (`24,576` tok)**, and **`presence_penalty=0.0` / `DRY=0.0`**. Retries (`<=2`) use zero-hint local execution feedback with `retry_think_T=0.9` and incremented seeds (`42, 43, 44`):

| Quantization (`+ DSpark`, `2× P6000`) | Size / Target GPUs | **`pass@1` (1-Shot)** | 1-Shot Tracks (`PyAlgo/PySys/C++17`) | **`repair <= 1`** | **`repair <= 2`** | Med `pp` / **Med `tg` (Peak)** | Speedup vs v1.1 / `EDAC CE` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GP104-Q4_1`** *(Fastest · `2× 1080 Ti`)* | **`14.98 GiB`** (`2× 1080 Ti`, `4× 8GB`) | **`19/20 (95.0%)`** | `10/10 · 5/5 · 4/5` | **`20/20 (100%)`** | **`20/20 (100%)`** | **`407.2`** / **`103.7`** (**`145.9`**) | **`+34.2%`** (`77.3 -> 103.7`) / `0` |
| **`P6000-Optimum`** *(Balanced `2×/1× P6000`)* | `19.62 GiB` (`2×/1× P6000/P40`) | **`19/20 (95.0%)`** | `9/10 · 5/5 · 5/5` | **`20/20 (100%)`** | **`20/20 (100%)`** | `348.1` / **`97.5`** (`117.8`) | **`+47.3%`** (`66.2 -> 97.5`) / `0` |
| **`Pure Q8_0`** *(100% Lossless `Q8`)* | `25.91 GiB` (`2× P6000`, `2× P5000`) | **`20/20 (100.0%)`** | `10/10 · 5/5 · 5/5` | **`20/20 (100%)`** | **`20/20 (100%)`** | `343.4` / **`96.25`** (`120.3`) | **`+48.8%`** (`64.7 -> 96.25`) / `0` |
| *v1.1 Baseline: `GP104-Q4_1` / `Opt` / `Q8_0`* | *Pre-Speed-Opt (`results/coding_eval_v1_repair_*.json`)* | *`18/20` · `20/20` · `17/20`* | — | *`20/20` all 3* | *`20/20` all 3* | *`77.3` / `66.2` / `64.7` med* | *Baseline / `0`* |
| *Control: `P6000-Optimum` (`pen=0.5`)* | *Ablation (`presence_penalty=0.5`)* | *`16/20 (80.0%)`* | *`9/10 · 4/5 · 3/5`* | — | — | *`287.1` / `62.5` (`83.2`)* | *Thermal `75°C` / `0`* |

> **Key Accuracy & Speed Findings:**
> - **Why `presence_penalty = 0.0` + exact int32 `xsum` matter:** Setting `presence_penalty = 0.0` (`DRY = 0.0`) prevents identifier drift across `<|content_thinking|>` -> `<|content_text|>`, while replacing FP16-rounded `BlockQ8_1::s` with exact int32 `xsum` in `k_moe_gu_q4k_grp` cuts `Q4_K` quantization error `3.3×` (`1.086e-5` vs `3.527e-5`, `cos=1.0000000`). Across Speed v2, **`GP104-Q4_1`** reaches **`103.7 tok/s` med (`145.9` pk, `14/20` problems `>=100 tok/s`)** at **`19/20 (95%)` 1-shot / `20/20 (100%)` @ `<=1` repair**, **`P6000-Optimum`** hits **`97.5 tok/s` med (`117.8` pk, `+47.3%`)** at **`19/20 (95%)` 1-shot / `20/20 (100%)`**, and **`Pure Q8_0`** hits **`96.25 tok/s` med (`120.3` pk, `+48.8%`)** at **`20/20 (100.0%)` 1-shot** — with zero problems needing retry #2!
> - **Why `dspark_fasthead = 0` (Lossless `VHead6p2` Only):** Spherical k-means clustering (`K=128..384`) on `output.weight` was empirically tested and ruled out (`dspark_acc` collapsed `61.0% -> 17.7%–28.0%` because `DSpark`'s RNN `markov_w2` shifts winning tokens outside `output.weight` clusters). Lossless `6+2` (`vhead_6p2=true, dspark_fasthead=0`) already cuts target `lm_head` `2.16×` (`1.79 -> 0.83 ms/step`) and total `DSpark` `3.0×` (`7.4 -> 2.5 ms/rd`) with `256/256` bit-exact parity (`max_err = 0.000e+00`).

```bash
# Reproduce strict 1-shot coding_eval_v1 (N=20)
python3 bench/coding_eval_v1.py --self-test
python3 bench/coding_eval_v1.py \
  --base-url http://127.0.0.1:8098/v1 --model-label inkling2-opt \
  --engine sfnx --engine-bin bin/sfnx-inkling \
  --reasoning-effort medium --think-temperature 0.6 --temperature 0.0 \
  --top-p 0.95 --top-k 0 --presence-penalty 0.0 --penalty-last-n 4096 \
  --thinking-budget 24576 --max-tokens 32768 --out-json results/out_1shot.json

# Reproduce execution-verified <=2 self-repair (pass@1, repair<=1, repair<=2)
python3 bench/coding_eval_v1_repair.py \
  --base-url http://127.0.0.1:8098/v1 --model-label inkling2-q4_1-repair2 \
  --reasoning-effort medium --think-temperature 0.6 --retry-think-temperature 0.9 \
  --temperature 0.0 --top-p 0.95 --top-k 0 --presence-penalty 0.0 \
  --thinking-budget 24576 --max-tokens 32768 --max-retries 2 \
  --out-json results/out_repair2.json
```

#### 4b. Instant `--no-thinking` Baseline (`max_tokens=2048`, Greedy, Speed Reference)

| Quantization (`+ DSpark` on `2× P6000`) | Pass Rate (`N=20`) | Tracks (`PyAlgo / PySys / C++17`) | Med Prefill (tok/s) | **Med Decode (tok/s)** | **Peak Decode** | Thermal / `EDAC CE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GP104-Q4_1`** (`14.98 GiB`) | `11/20 (55.0%)` | `5/10` · `3/5` · `3/5` | **`351.08`** | **`99.44`** | **`131.0 tok/s`** | `75–76°C` / `0` |
| **`P6000-Optimum`** (`19.62 GiB`) | `10/20 (50.0%)` | `4/10` · `3/5` · `3/5` | `270.37` | **`85.47`** | **`112.9 tok/s`** | `75°C` / `0` |
| **`Pure Q8_0`** (`25.91 GiB`) | `10/20 (50.0%)` | `3/10` · `4/5` · `3/5` | `262.15` | **`82.03`** | **`107.0 tok/s`** | `75°C` / `0` |
| **`GP104-Q4_0`** (`14.52 GiB`) | `7/20 (35.0%)` | `3/10` · `2/5` · `2/5` | `342.63` | **`100.90`** | **`131.8 tok/s`** | `75°C` / `0` |

> **Key Takeaway:** `GP104-Q4_1` (linear 4-bit + per-block `min` offset) outperforms `GP104-Q4_0` by **`+20.0` percentage points** on instant coding (`11/20` vs `7/20`) and reaches **`90.0%` 1-shot / `100.0%` @ `<=1` repair** with CoT enabled, while fitting `100%` in VRAM on **`2× 11 GB GTX 1080 Ti`** (`nvdriver`).

### 5. Static Audit Gates (Both `INK_NCARD=2` and `INK_NCARD=1`)

- **`make sass-check`:** `.target sm_61` ONLY · `mma = 0` · `f16x2/sm70_ops = 0` · `dp4a = 7,284` · `0 B` stack frame / `0` spills · `k_topk_rows = 30` regs / `3,148 B` smem · `k_ds_radix_top64 = 30` regs / `1,100 B` smem · `max_regs <= 64` · `max_smem <= 48 KB`.
- **`make isa-check`:** `banned_host_isa = 0` (`AVX2/FMA3/BMI2/AVX-512`) across `bin/sfnx-inkling`, `bin/ink_run`, `bin/sfnx-inkling-1gpu`, and `bin/inkling-studio`.
- **Unit & Integration Tests:** `./bin/unit_tests` (`145/145` 2-GPU & `136/136` 1-GPU incl. Suite `[7]` `28/28` lossless `VHead6p2` `max_err=0.0`, radix Top-64, GPU Top-128 + sparse penalties, Leviathan/Chen stochastic target distribution, exact int32 `xsum` MoE, `TB=8` dense & fused `loop_ctrl`), `front/tokenizer_inkling.py --self-test` (`6/6`), `front/server.py --self-test` (`8/8`), `bin/inkling-studio --self-test` (`7/7`), `gui/inkling_studio.py --self-test` (`6/6`), `bench/coding_eval_v1.py --self-test` (`20/20`).

---

## Quick Start

### Linux (Ubuntu / Debian / Arch / Rocky — Ivy Bridge Xeon v2+)

```bash
# 1. Run Pascal driver preflight + build engine & native GTK3 Studio
./install.sh

# Or inspect driver/CUDA status without building:
./install.sh --check-only

# Or build manually for a specific GPU count (1, 2, 4, or 8):
./build_pascal.sh --ncard=2 --with-gui

# 2. Start the OpenAI + Browser Studio server on http://127.0.0.1:8098
./serve/inkling_ctl.sh --switch 2xp6000-opt

# 3. Launch Native Linux GTK3 Studio (zero Electron, zero Node.js, zero libgtk-3-dev)
./bin/inkling-studio --host 127.0.0.1 --port 8098

# Or launch the zero-dependency Cross-Platform Python Tkinter Studio:
python3 gui/inkling_studio.py --host 127.0.0.1 --port 8098

# Or open the built-in Browser Studio UI directly:
#   http://127.0.0.1:8098/
```

### Windows 10 / 11

```bat
REM 1. Double-click install.bat or run from PowerShell (checks nvdriver-windows + CUDA 12.8/12.9)
install.bat

REM 2. Start the OpenAI + Browser Studio server on http://127.0.0.1:8098
python -m front.server --config serve\2x1080ti-q4_1.json --host 127.0.0.1 --port 8098

REM 3. Launch Inkling 2 Pascal Studio (built-in Python tkinter, zero extra packages)
Launch_Inkling_Studio.bat
```

---

## Inkling 2 Pascal Studio GUIs (Native GTK3 · Cross-Platform Tkinter · Browser)

All three Studio interfaces share the same layout, live telemetry, and full engine controls:

- **Top Control Strip:** Inkling-2 Reasoning Effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), `🧠 Show Think`, `📡 Sidecar` (live `O(1) stat()` Agent Bus), `🪟 Pop Out` viewer, `📌 Pin` always-on-top, and `🌙 Dark / ☀️ Light` theme toggle.
- **Mode Bar:** Switch live across all 9 GP104/GP102 presets (`⚡ Apply` via `serve/inkling_ctl.sh`) or `⏹ Stop Server` to free all VRAM.
- **Ornith-Style Hardware Telemetry Strip:** Live per-GPU VRAM progress bars + Temp + Watts (`nvidia-smi`), Driver & P2P transport badge, Decode/Prefill `tok/s`, and `DSpark` acceptance %.
- **4-Tab Notebook:**
  1. **💬 Chat** — Streaming SSE with `[Thinking]` blocks, per-turn `[⚡ Decode | PP | DSpark | Think tok]` footer, quick prompt chips, Send/Stop/Copy/Clear.
  2. **⚙️ Advanced Settings** — Live per-card **VRAM Fit Meter** plus 4 clean grouped sections covering every engine knob:
     - *Model & Speculation:* model `.gguf`, `DSpark` enable & drafter `.gguf`, `block_size` (`1..8`), `p_min`, `p_cum_min` (`0.45`), `min_drafts` (`1`), `markov_w1` VRAM (`auto`/`on`/`off`), `DSpark` CUDA Graphs, `VHead 6+2` lossless head, `DSpark FastHead` (`0` default), `CUDA Graphs`, `INK_PHASE_TRACE`
     - *Context & KV:* `4K..262K`, `FP16` vs `KV8`, batch lanes (`1..8`), prefill chunk `PF_C` (`64/128/256`)
     - *Sampling & Decoding:* Temperature, split Think Temp vs Answer Temp, Top-P, Top-K, Min-P, Repeat/Presence/Frequency penalties, Penalty Last-N, Max Output Tokens, Thinking Token Budget, Seed, Stop Sequences, Tool Calling & Structured JSON toggles
     - *Pascal Hardware & P2P:* `CUDA_VISIBLE_DEVICES`, `NCARD` (`1/2/4/8`), Transport (`auto/bar1/host`), `INK_RING_F32`, GPU Reserve MiB, ExpertCache RAM GiB, Arena toggle, Route Profile path, Host/Port/API Key
     - *Buttons:* `💾 Save Custom Profile`, `⚡ Apply & Restart Server`, `↺ Reset Defaults`
  3. **📝 System Prompt** — Persistent prompt editor + presets.
  4. **📖 Guide & Driver Check** — Live Pascal driver audit, mandatory `nvdriver`/`580 LTS` banner, and `🌐 Open Browser Studio` launcher.

---

## OpenAI API & Inkling-2 Reasoning Effort

`front/server.py` extracts `tokenizer.ggml.tokens`, `merges`, `eos_token_id` (`200006`), and `tokenizer.chat_template` directly from the GGUF file (zero external tokenizer files required) and serves standard OpenAI endpoints on `:8098`:

```bash
curl -s http://127.0.0.1:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-optimum-2xp6000",
    "reasoning_effort": "medium",
    "temperature": 0.6,
    "answer_temperature": 0.0,
    "max_tokens": 1024,
    "stream": true,
    "messages": [
      {"role": "user", "content": "Explain why Pascal GP102 loves Q4_K and Q8_0."}
    ]
  }'
```

- **Endpoints:** `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus & `?format=json`), `GET /api/driver-check`, `GET /api/presets`, `GET /` (Browser Studio).
- **Inkling-2 `effort_map`:** `"none"` (`0.0`), `"minimal"` (`0.1`), `"low"` (`0.2`), `"medium"` (`0.7`), `"high"` (`0.9`), `"xhigh"` (`0.99`), `"max"` (`0.99`).

### Engine Subprocess IPC Protocol (`front/server.py` <-> `bin/sfnx-inkling`)

`bin/sfnx-inkling` communicates over newline-delimited JSON on `stdin` / `stdout`:
- `{"cmd":"init","model":"...","dspark":"...","max_ctx":32768,"kv8":false,"p2p_mode":"auto","ring_f32":false,"gpu_reserve_mib":1024,"expert_ram_gib":-1,"cuda_graphs":true,"dspark_block":8,"dspark_p_min":0.0,"dspark_p_cum":0.45,"min_drafts":1,"dspark_w1_vram":"auto","dspark_graphs":true,"vhead_6p2":true,"dspark_fasthead":0,"route_profile":""}`
  -> `{"ok":true,"n_vocab":200058,"transport":"BAR1_P2P","driver":"...","vram_used_mib":[...],"vram_free_mib":[...]}`
- `{"cmd":"generate","req_id":1,"tokens":[...],"max_tokens":1024,"temp":0.6,"think_temp":0.6,"ans_temp":0.0,"top_p":0.95,"top_k":50,"min_p":0.0,"repeat_penalty":1.0,"presence_penalty":0.0,"frequency_penalty":0.0,"penalty_last_n":64,"seed":0,"stop_tokens":[200006]}`
  -> streams `{"event":"tok","req_id":1,"token":123,"is_draft":true,"t_ms":...}` and finishes with `{"event":"done","req_id":1,"pp_tok":N,"pp_ms":...,"tg_tok":M,"tg_ms":...,"dspark_acc":0.74,"dspark_tok_per_rd":4.2}`
- `{"cmd":"cancel","req_id":1}` · `{"cmd":"health"}` · `{"cmd":"shutdown"}`

---

## Verification Commands

```bash
# Native Linux GTK3 Studio build + Ivy Bridge ISA audit + offline self-test
make -C gui isa-check test

# Pure-Python GGUF tokenizer & chat template self-test
python3 front/tokenizer_inkling.py --self-test /mnt/nvme_storage/models/gguf/Inkling-2-Mini/Inkling-2-Mini-P6000-Optimum.gguf

# Lightweight OpenAI frontend + mock IPC + SSE self-test (zero GPU touch)
python3 front/server.py --self-test

# Cross-platform Tkinter Studio offline self-test
python3 gui/inkling_studio.py --self-test

# Shell syntax & Pascal driver preflight audit
bash -n install.sh serve/inkling_ctl.sh && ./install.sh --check-only
```
