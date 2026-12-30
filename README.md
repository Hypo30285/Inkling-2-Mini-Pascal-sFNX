<!-- PF_ECOSYSTEM_BAR_START -->
<p align="center">
  <a href="https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide"><img src="https://img.shields.io/badge/Pascal_Factory-Flagship_Suite-00E5A0?style=flat-square&logo=github&logoColor=000" alt="Pascal Factory"></a>
  <a href="https://github.com/Hypo30285"><img src="https://img.shields.io/badge/GitHub-Hypo30285_Hub-181717?style=flat-square&logo=github&logoColor=white" alt="Hypo30285 Hub"></a>
  <a href="https://huggingface.co/Beer-Gut-Boomer"><img src="https://img.shields.io/badge/Hugging_Face-Beer--Gut--Boomer-FFD21E?style=flat-square&logo=huggingface&logoColor=000" alt="Hugging Face"></a>
  <a href="https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide"><img src="https://img.shields.io/badge/HF_Space-sm__61_Guide-C084FC?style=flat-square&logo=huggingface&logoColor=000" alt="HF Space"></a>
  <a href="https://hypo30285.github.io/pascal-factory-monitor/"><img src="https://img.shields.io/badge/Live_Monitor-Read--Only-38BDF8?style=flat-square&logo=githubpages&logoColor=000" alt="Live Monitor"></a>
  <a href="https://github.com/Hypo30285/Pascal-Model-Quantization-Guide"><img src="https://img.shields.io/badge/Quant_Guide-sm__61_Linear-F59E0B?style=flat-square" alt="Quant Guide"></a>
</p>
<!-- PF_ECOSYSTEM_BAR_END -->

# ⚡ `Inkling-2-Mini-Pascal-sFNX` — Pure-Pascal (`sm_61`) Multi-GPU Engine & Studio

![Inkling-2-Mini Pascal sFNX + DSpark Multi-GPU Engine](docs/brand/inkling_pascal_banner.png)

**Pure NVIDIA Pascal (`sm_61` ONLY — GP104 & GP102, Zero Tensor Cores, Zero `sm_70+`) Multi-GPU Tensor-Parallel (`1 / 2 / 4 / 8` GPUs) Inference Engine + `DSpark` Block-Diffusion Speculative Decoding + OpenAI API Server + Native GTK3, Cross-Platform Tkinter, and Browser Studio GUIs for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini).**

- **🤗 Audited Pascal `sm_61` GGUF Models (`PF-Q4_1`, `PF-Q8_0`, `GP104-Q4_1`, `GP104-Q4_0`, `P6000-Optimum`, `Pure Q8_0` + `DSpark Q8_0`):** [**`Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF`**](https://huggingface.co/Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF)
- **🔧 Mandatory Pascal Driver & `nvdriver` GTX P2P Guide:** [`docs/PASCAL_DRIVER_AND_NVDRIVER_GUIDE.md`](docs/PASCAL_DRIVER_AND_NVDRIVER_GUIDE.md)
- **🧠 Pure-Pascal `sm_61` Architecture & Speed v2 Deep Dive:** [`docs/ARCHITECTURE_AND_OPTIMIZATION.md`](docs/ARCHITECTURE_AND_OPTIMIZATION.md)
- **📋 Complete Z420 Engineering Dossier & Eval Tracker:** [**Interactive HTML Dossier (Live Web Page)**](https://hypo30285.github.io/Inkling-2-Mini-Pascal-sFNX/INKLING2_PASCAL_ENGINEERING_DOSSIER.html) · [`Markdown Dossier`](docs/INKLING2_PASCAL_ENGINEERING_DOSSIER.md) · [`HTML Source`](docs/INKLING2_PASCAL_ENGINEERING_DOSSIER.html) *(also served locally at `http://127.0.0.1:8098/dossier`)*
- **🏁 Sister Project (`Qwen4-35B-A3B` on Pascal `GP102`):** [`Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race`](https://github.com/Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race)

---

> [!CAUTION]
> ## ⚠️ MANDATORY NVIDIA PASCAL (`sm_61`) DRIVER & `nvdriver` REQUIREMENT — READ FIRST
>
> 1. **Multi-GPU GeForce GTX / Titan (`GTX 1070`, `GTX 1080`, `GTX 1080 Ti`, `Titan Xp`) MUST use `nvdriver` to unlock direct BAR1 Peer-to-Peer (`BAR1_P2P`):**
>    - **Linux:** [**`https://github.com/nvdriver/nvdriver`**](https://github.com/nvdriver/nvdriver)
>    - **Windows:** [**`https://github.com/nvdriver/nvdriver-windows`**](https://github.com/nvdriver/nvdriver-windows)
>    - *Factory NVIDIA drivers artificially block Peer-to-Peer on consumer GeForce cards, forcing slower `HOST_UVA` PCIe staging (`-13.7%` to `-15.9%` throughput loss). With `nvdriver`, dual `GTX 1080 Ti` hits **`106.28 tok/s` med (`109.38` peak)** on `GP104-Q4_1` (vs. `91.68 tok/s` without P2P) and dual `GTX 1080 Ti` is hardware-verified at `>110 tok/s` on [`Qwen4-35B-A3B-Pascal-GP102-sFNX-Race`](https://github.com/Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race).*
> 2. **Factory NVIDIA `580 LTS` drivers** are supported **ONLY** for **Quadro / Tesla** cards (`P4000`, `P5000`, `P6000`, `P40`) or **single-GPU** Pascal setups.
> 3. **Current NVIDIA drivers (`590+` / `R595+`) and CUDA `13.0+` WILL NOT WORK with Pascal (`sm_61`).** You **MUST** build and run with **CUDA `12.8` or `12.9` (`< 13.0`)**.

| Pascal Hardware Configuration | Required Driver | CUDA Toolkit | P2P Transport |
| :--- | :--- | :---: | :---: |
| **Multi-GPU GeForce GTX / Titan** (`1070`, `1080`, `1080 Ti`, `Titan Xp`) | **`nvdriver` (REQUIRED)** | `12.8` / `12.9` (`< 13.0`) | Direct `BAR1_P2P` (`+15.9%` faster) |
| **Multi-GPU Quadro / Tesla** (`P4000`, `P5000`, `P6000`, `P40`) | **Factory NVIDIA `580 LTS`** or `nvdriver` | `12.8` / `12.9` (`< 13.0`) | Direct `BAR1_P2P` |
| **Single-GPU Pascal** (any GP104 / GP102) | **Factory NVIDIA `580 LTS`** or `nvdriver` | `12.8` / `12.9` (`< 13.0`) | Single-card (`INK_NCARD=1`) |
| **Any Pascal GPU on NVIDIA `590+` / `R595+` or CUDA `13.0+`** | **❌ UNSUPPORTED — WILL NOT RUN** | — | — |

See [`docs/PASCAL_DRIVER_AND_NVDRIVER_GUIDE.md`](docs/PASCAL_DRIVER_AND_NVDRIVER_GUIDE.md) for complete Linux & Windows installation and BAR1 verification steps.

---

## Headline Performance (`pascal-v1.2` Speed v2 · Dual Quadro P6000 & `2× 1080 Ti` Balloon)

All coding benchmarks use the execution-verified 20-problem **`coding_eval_v1`** suite (`Python Algorithms`, `Python Systems`, `C++17`) over the live OpenAI `:8098` server with CoT (`reasoning_effort=medium`, `T_think=0.6`, `T_ans=0.0`, `presence_penalty=0.0`, `DRY=0.0`, `budget=24,576`, `EDAC CE=0`):

| Model (`+ DSpark` on `2× P6000`) | Size / Fits | **`pass@1` (1-Shot)** | **`repair <= 1`** | Med `pp` (t/s) | **Med `tg` (Peak)** | Gain vs v1.1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`GP104-Q4_1`** *(Fastest · `2× 1080 Ti`)* | **`14.98 GiB`** (`2× 1080 Ti`, `4× 8GB`) | **`19/20 (95.0%)`** | **`20/20 (100%)`** | **`407.2`** | **`103.7`** (**`145.9`** pk) | **`+34.2%`** |
| **`P6000-Optimum`** *(Balanced `2×/1× P6000`)* | `19.62 GiB` (`2×/1× P6000/P40`) | **`19/20 (95.0%)`** | **`20/20 (100%)`** | `348.1` | **`97.5`** (`117.8` pk) | **`+47.3%`** |
| **`Pure Q8_0`** *(100% Lossless `Q8`)* | `25.91 GiB` (`2× P6000`, `2× P5000`) | **`20/20 (100.0%)`** | **`20/20 (100%)`** | `343.4` | **`96.25`** (`120.3` pk) | **`+48.8%`** |
| **`2× 11 GB GTX 1080 Ti`** *(Physical Balloon)* | `GP104-Q4_1 + KV8 64K + VRAM w1` | `256/256` exact | — | — | **`106.28`** (`109.38` pk) | **`+15.9%` vs `HOST_UVA`** |
| **`2× 8 GB GP104`** *(Physical Balloon)* | `GP104-Q4_0 + KV8 32K + 87% CLOCK` | `0` OOM | — | — | **`94.50`** | Auto host-RAM `w1` |

- **Zero problems needed retry #2** across all 3 models (`repair <= 1 == 20/20 = 100%`).
- **`832/832` (`100.00%`) Gate 2 greedy token parity** vs. `llama.cpp-upstream` across all 5 Pascal quants (`prob_cos = 0.9958–0.9996`), plus `256/256` bit-exact `VHead6p2` (`max_err = 0.000e+00`) and `BAR1_P2P == HOST_UVA`.

---

## 🤗 Downloading the Audited Pascal `sm_61` Models (Hugging Face)

All models are published at [**`Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF`**](https://huggingface.co/Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF) with **`704/704` tensors audited** for pure Pascal `sm_61 __dp4a` (even-bitwidth linear `Q4_K` / `Q4_1` / `Q4_0` / `Q6_K` / `Q8_0` + `F32` norms/routers ONLY — **ZERO `BF16`**, **ZERO `F16`**, **ZERO `IQ*`**, **ZERO `Q3_K`/`Q5_K`**) and verified `SHA256SUMS`.

| Hugging Face File | Size | Tensor Mix (`704/704` Audited) | Recommended Pascal Hardware |
| :--- | :---: | :--- | :--- |
| **`dspark-Inkling-2-Mini-Z420-Q8_0.gguf`** | `386 MiB` | `Q8_0` + `F32` (`3`-layer drafter) | **Required for ALL setups** (`3.0×` faster speculation) |
| **`Inkling-2-Mini-Pascal-GP104-Q4_1.gguf`** | `14.98 GiB` | `24 Q4_K` gate/up + `24 Q4_1` down + `178 Q8_0` + `478 F32` | **`2× GTX 1080 Ti` (`nvdriver`)**, `4× 8GB GP104`, `2× P6000` (fastest) |
| **`Inkling-2-Mini-Pascal-GP104-Q4_0.gguf`** | `14.52 GiB` | `24 Q4_K` gate/up + `24 Q4_0` down + `178 Q8_0` + `478 F32` | **`2× 8 GB GP104` (`1070/1080/P4000`)**, `1× P5000 16GB` |
| **`Inkling-2-Mini-P6000-Optimum.gguf`** | `19.62 GiB` | `Q8_0` attn/embd + `Q4_K`/`Q6_K` routed experts + `F32` | **`2×` or `1× Quadro P6000 / Tesla P40` (`24–48 GB`)** |
| **`Inkling-2-Mini-Q8_0.gguf`** | `25.91 GiB` | `100%` lossless `Q8_0` weights + `F32` norms | **`2× Quadro P6000 / P40`**, `2× Quadro P5000` (`32–48 GB`) |
| **`inkling-2-mini-PF-Q4_1.gguf`** *(Kraken Wave 2 Tier-3)* | `17.13 GiB` | `FP64` I-Matrix + `DoRA`: `Q4_1` dense & MoE + `Q8_0`/`F32` (`704/704` clean) | **`2× GTX 1080 Ti` (`nvdriver`)**, `2× P6000` (native `Split-Q4_1` `dp4a`) |
| **`inkling-2-mini-PF-Q8_0.gguf`** *(Kraken Wave 2 Tier-3)* | `25.91 GiB` | `FP64` I-Matrix + `DoRA`: `100%` lossless `Q8_0` + `F32` (`704/704` clean) | **`2× Quadro P6000 / P40`**, `2× Quadro P5000` (`32–48 GB`) |

### One-Command Model Downloads (Saves Directly to `models/Inkling-2-Mini/`)

```bash
# Install Hugging Face CLI if needed: pip install -U "huggingface_hub[cli]"

# 1. Recommended for 2x GTX 1080 Ti (nvdriver) / Fastest 100+ tok/s (15.4 GiB total):
hf download Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF \
  Inkling-2-Mini-Pascal-GP104-Q4_1.gguf \
  dspark-Inkling-2-Mini-Z420-Q8_0.gguf \
  SHA256SUMS \
  --local-dir models/Inkling-2-Mini

# 2. Recommended for 2x/1x Quadro P6000 / P40 Balanced (20.0 GiB total):
hf download Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF \
  Inkling-2-Mini-P6000-Optimum.gguf \
  dspark-Inkling-2-Mini-Z420-Q8_0.gguf \
  SHA256SUMS \
  --local-dir models/Inkling-2-Mini

# 3. Recommended for 2x Quadro P6000 / 2x P5000 Lossless Pure Q8_0 (26.3 GiB total):
hf download Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF \
  Inkling-2-Mini-Q8_0.gguf \
  dspark-Inkling-2-Mini-Z420-Q8_0.gguf \
  SHA256SUMS \
  --local-dir models/Inkling-2-Mini

# 4. Recommended for 2x 8 GB GP104 (GTX 1070/1080/P4000) or 1x P5000 (14.9 GiB total):
hf download Beer-Gut-Boomer/Inkling-2-Mini-Pascal-sm61-GGUF \
  Inkling-2-Mini-Pascal-GP104-Q4_0.gguf \
  dspark-Inkling-2-Mini-Z420-Q8_0.gguf \
  SHA256SUMS \
  --local-dir models/Inkling-2-Mini

# Verify checksums of downloaded files:
(cd models/Inkling-2-Mini && sha256sum -c --ignore-missing SHA256SUMS)
```

---

## Quick Start

### Linux (Ubuntu / Debian / Arch / Rocky — Ivy Bridge Xeon E5 v2+ & Newer)

```bash
# 1. Clone the repo
git clone https://github.com/Hypo30285/Inkling-2-Mini-Pascal-sFNX.git
cd Inkling-2-Mini-Pascal-sFNX

# 2. Run Pascal driver/CUDA (< 13.0) preflight & compile engine + native GTK3 Studio
./install.sh

# (Optional) Override non-standard CUDA 12.8/12.9 path or GPU count (1, 2, 4, or 8):
# CUDA=/path/to/cuda-12.8 ./build_pascal.sh --ncard=2 --with-gui

# 3. Start the OpenAI + Browser Studio server on http://127.0.0.1:8098
#    Pick the preset matching your hardware (e.g. 2x1080ti-q4_1, 2xp6000-opt, 2xp6000-q4_1, 2xp6000-q8_0, 2x8gb-gp104-q4_0):
./serve/inkling_ctl.sh --switch 2x1080ti-q4_1

# 4. Open your preferred Studio GUI:
./bin/inkling-studio --host 127.0.0.1 --port 8098        # Native Linux GTK3 (zero Electron/Node)
python3 gui/inkling_studio.py --host 127.0.0.1 --port 8098  # Cross-platform Python Tkinter
# Or browse directly to: http://127.0.0.1:8098/
```

### Windows 10 / 11

```bat
REM 1. Install nvdriver-windows (for multi-GPU GTX/Titan) + CUDA 12.8/12.9 (< 13.0)
REM 2. Run installer preflight & build:
install.bat

REM 3. Start the OpenAI + Browser Studio server on http://127.0.0.1:8098:
python -m front.server --config serve\2x1080ti-q4_1.json --host 127.0.0.1 --port 8098

REM 4. Launch Inkling 2 Pascal Studio (built-in Python Tkinter, zero extra packages):
Launch_Inkling_Studio.bat
```

---

## GP104 & GP102 Hardware Presets (`serve/*.json`)

All **13** presets use portable relative `models/Inkling-2-Mini/...` paths, bind to **`http://127.0.0.1:8098`** (never colliding with `Q4R` on `:8099`), and ship with `pascal-v1.4` defaults (`dspark_p_cum=0.45`, `min_drafts=1`, `dspark_w1_vram="auto"`, `dspark_graphs=true`, `vhead_6p2=true`, `dspark_fasthead=0`):

| Preset ID (`serve/<id>.json`) | Target Pascal Hardware | Model File | `NCARD` | Context / KV | Residency Mode |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`2xp6000-pf-opt`** *(Loop-Aware Kraken Wave 2)* | `2× Quadro P6000 / P40` (`48 GB`) | `PF-P6000-Optimum` (`18.61 GiB`) | `2` | `262K` / `FP16` | `100% VRAM` (`blk.6..17` `Q6_K/Q8_0`, edges `Q4_K/Q4_1`, `VHead6p2`) |
| **`2xp6000-opt`** *(Default)* | `2× Quadro P6000 / P40` (`48 GB`) | `P6000-Optimum` (`19.62 GiB`) | `2` | `262K` / `FP16` | `100% VRAM` (`~14.5 GiB/card`) |
| **`2xp6000-q4_1`** | `2× Quadro P6000 / P40` (`48 GB`) | `GP104-Q4_1` (`14.98 GiB`) | `2` | `262K` / `FP16` | `100% VRAM` (`~10.2 GiB` free/card) |
| **`2xp6000-pf-q4_1`** *(Kraken Wave 2)* | `2× Quadro P6000 / P40` (`48 GB`) | `PF-Q4_1` (`14.99 GiB` v2 / `17.13` v1) | `2` | `262K` / `FP16` | `100% VRAM` (`Split-Q4_1` + `VHead6p2` on v2) |
| **`2xp6000-pf-q8_0`** *(Kraken Wave 2)* | `2× Quadro P6000 / P40` (`48 GB`) | `PF-Q8_0` (`25.91 GiB`) | `2` | `131K` / `FP16` | `100% VRAM` (`FP64` I-Matrix + `DoRA`) |
| **`2xp6000-q8_0`** | `2× Quadro P6000 / P40` (`48 GB`) | `Pure Q8_0` (`25.91 GiB`) | `2` | `131K` / `FP16` | `100% VRAM` (`~17.4 GiB/card`) |
| **`2x1080ti-q4_1`** | `2× GTX 1080 Ti / Titan Xp` (`22–24 GB`) | `GP104-Q4_1` (`14.98 GiB`) | `2` | `64K` / `KV8` | `100% VRAM` (`>=1.93 GiB` free, **`nvdriver`**) |
| **`2x1080ti-pf-q4_1`** *(Kraken Wave 2)* | `2× GTX 1080 Ti / Titan Xp` (`22–24 GB`) | `PF-Q4_1` (`14.99 GiB` v2 / `17.13` v1) | `2` | `64K` / `KV8` | `100% VRAM` (`VHead6p2` on v2, **`nvdriver`**) |
| **`4x8gb-gp104-q4_1`** | `4× 8 GB` GP104 (`1070 / 1080 / P4000`) | `GP104-Q4_1` (`14.98 GiB`) | `4` | `64K` / `FP16` | `100% VRAM` (`~4.7 GiB/card`, **`nvdriver`**) |
| **`2x8gb-gp104-q4_0`** | `2× 8 GB` GP104 (`1070 / 1080 / P4000`) | `GP104-Q4_0` (`14.52 GiB`) | `2` | `32K` / `KV8` | `CLOCK ExpertCache` (`87%` VRAM, host `w1`) |
| **`2xp5000-q8_0`** | `2× Quadro P5000` (`32 GB`) | `Pure Q8_0` (`25.91 GiB`) | `2` | `32K` / `KV8` | `100% VRAM` (`>=1.47 GiB` free) |
| **`1xp6000-opt`** | `1× Quadro P6000 / P40` (`24 GB`) | `P6000-Optimum` (`19.62 GiB`) | `1` | `64K` / `KV8` | `100% VRAM` (`bin/sfnx-inkling-1gpu`) |
| **`1xp5000-q4_0`** | `1× Quadro P5000` (`16 GB`) | `GP104-Q4_0` (`14.52 GiB`) | `1` | `16K–32K` / `KV8` | `100% VRAM` (`16K`) / `CLOCK` (`32K`) |

---

## Architecture & Pure-Pascal `sm_61` Highlights

<img src="docs/brand/inkling_pascal_icon.png" alt="Inkling-2-Mini Pascal Studio Emblem" width="88" align="left" hspace="14" vspace="4">

`Inkling-2-Mini-Pascal-sFNX` implements Thinking Machines' **`inkling2_loop`** architecture directly in native Pascal `sm_61 __dp4a` CUDA kernels without `llama.cpp`'s 10.4 GiB static compute graph:

- **Looped MoE Core (`48` Virtual Layers from `24` Physical):** `N_EMB = 2304`, looped core `[6, 18) × 3`, `128` routed experts (`top-8`, `FF = 1152`), `SiTU` (`beta = 4.0`, `linear_beta = 25.0`), `AttnRes` (`block_size = 6`), `40` SWA (`1024`) + `8` global full-attention layers, `SCONV_K = 4`, `200,058` unpadded vocabulary (`30.0` softcap).
- **Speed v2 (`pascal-v1.2`) Kernel Suite:**
  1. **Adaptive `DSpark` Early-Stop + `T=1..8` Verify Graphs (`src/dspark.cu`):** Online Milakov–Gimelshein full-200K `p_step = 1/Z` stopping at `p_cum = 0.45` (`min_drafts = 1`), pre-captured `T=1..8` verify graphs, and zero-copy answer greedy fast-path.
  2. **Auto-VRAM `markov_w1` + Graphed `int4 4× __dp4a` `DSpark`:** Auto-uploads `markov_w1` (`51.9 MiB` `Q8_0`) when `free_after_reserve >= 256 MiB` (auto host-RAM fallback on `2× 8 GB GP104`), per-card CUDA-graphed `body` + `markov` (`body` cut `6.02 -> 1.97 ms/rd`), pure-`sm_61` 4-pass radix Top-64 (`30` regs, `1,100 B` smem) — cutting total `DSpark` from **`7.4 -> 2.5 ms/rd` (`3.0×`)**.
  3. **Compact Active-Expert MoE + Exact int32 `xsum` + `TB=8` Dense + Fused `loop_control` (`src/inkling_moe.cuh`, `src/inkling_dense_opt.cuh`):** 4-warp `__ballot_sync` compaction (`grid.y = min(N_EXP, T*TOP_K)`), coalesced `int4` Split-Q8 `Q4_K`/`Q6_K` with exact int32 `xsum` (`3.3×` lower `Q4_K` quantization error), empirically tuned `LPR = 4/8` `down`, `TB = 8` `k_dense_q8s` (`T >= 5`), and fused `float4` F32 `loop_control` (`-41%`).
  4. **Lossless `6+2` Split-Plane `VHead6p2` (`src/lm_head_6p2.cuh`):** Adapted to `cols % 256 == 0` (`N_EMB = 2304`, `0 MiB` extra weight VRAM), monotonic `softcap(30.0)` interval pruning, `2.16×` faster target `lm_head` (`1.79 -> 0.83 ms/step`), `256/256` bit-exact (`max_err = 0.0`). *(Spherical k-means `DSpark FASTHEAD` was empirically falsified — `dspark_acc` collapsed `61.0% -> 17.7%–28.0%` due to RNN `markov_w2` shift — and is disabled by default.)*
- **`pascal-v1.3` Reliability, Accuracy, DMA & Adaptive Speculation Suite:**
  1. **Multi-Slab Bulk-Pin DMA + OS RAM Reserve Guard (`src/model.cpp`, `src/platform.hpp`):** Coalesced `cudaHostRegister` 4K-aligned slab pinning + async H2D uploads guarded by OS `MemAvailable` (`INK_PIN_RESERVE_GIB=8`, zero OOM/swap risk), **3× looped-core (`blk.6..17`) CLOCK priority** (`ref = loop_passes`), and **2-stage multi-CTA parallel cold-expert UVA DMA** (`k_moe_ecache_plan` + `k_moe_ecache_copy`, CUDA-Graph-safe).
  2. **Zero `--use_fast_math` + FP64 3-Pass Loop Reductions + Selective FP64 Coin-Flip Tie-Breaker (`Makefile`, `src/sm61_ops.cuh`, `src/engine.cu`):** Strict IEEE-754 `sm_61` FP32/FP64 arithmetic, `double` accumulators in RMSNorm, Softmax/GQA, `AttnRes`, and `loop_control` reductions across the 3× looped core, plus automatic `FP64` `output.weight` re-evaluation whenever Top-1 vs Top-2 greedy margin `< 1e-3` (`INK_COINFLIP_F64=1`).
  3. **Native `sm_61` `Split-Q4_1`/`Q4_0` Dense & MoE `gate_up_exps` Support (`src/inkling_kernels.cuh`, `src/inkling_moe.cuh`):** Full native `sm_61 __dp4a` kernels for Kraken Wave 2 Tier-3 `inkling-2-mini-PF-Q4_1.gguf` (`max_err <= 9.59e-6` vs CPU `double` reference).
  4. **Zero-Cost 4-Gram Suffix Lookup Cascade + EMA Adaptive `DSpark` Horizon + SWA-Safe Multi-Turn Prefix Cache (`src/suffix_ngram.hpp`, `src/engine.cu`, `src/main_server.cpp`):** `< 2 µs` exact 4-gram history speculation ahead of `DSpark` (lossless Dirac `q`), EMA adaptive block-horizon sizing (`2..8`), and exact SWA-validated KV + `ShortConv` + `DSpark` prefix reuse across turns (`0.00e+00` restore error).
  5. **Runtime Variable Loop Depth (`--loop-passes 1..6`), Temperature Adaptation & Long-Loop Guard (`src/model.cpp`, `src/sampler.hpp`, `front/server.py`):** Dynamic `inkling2_loop.loop.count` (`24..84` virtual layers) + `--loop-passes` / `INK_LOOP_PASSES` override; **Entropy-Driven `DynTemp`** (`dyntemp_range` / `dyntemp_exp`, identical `H_ref = ln(min(k,64))` across Target & `DSpark`) + **Long-Loop `ThinkLoopGuard`** (`O(1)` full-trace `8192`-tok 12-gram cycle index + rolling `512`-tok 4-gram novelty-collapse detector after `1024`-tok grace -> `+0.25` escape burst -> automatic `force_close_think()` on unescaped spirals).
- **`pascal-v1.4` Multi-Request Streaming, Tooling, Skills, MCP & Loop-Aware Quantization Suite:**
  1. **Concurrent Multi-Request SSE Queue + Async `req_id` Cancel + 4-Slot KV-Safe LRU Prefix Pool (`front/server.py`, `src/engine.hpp`, `src/main_server.cpp`):** Bounded FIFO scheduler (`--max-queued`, HTTP `429` backpressure, SSE `: queued` keep-alive heartbeats, immediate client-disconnect cancel to C++ backend) paired with a 4-slot KV-safe `PrefixLruPool` (`invalidate_after(write_pos)` keeps shared system/tool prefixes bit-exact across interleaved clients).
  2. **OpenAI `tool_choice` + Parallel Tool-Call JSON Repair + Read-Only Skills Runtime + `inkling-pascal` MCP Bridge (`front/tokenizer_inkling.py`, `front/skills.py`, `mcp/inkling_mcp.py`):** Supports `tool_choice` (`auto`/`none`/`required`/named function), multi-tool extraction with trailing-comma/balanced-brace repair, opt-in sandboxed read-only skills (`GET /api/skills`, `POST /api/skills/exec`, `use_builtin_skills: true`), and a zero-dependency stdio MCP server (`inkling_ask`, `inkling_code_review`, `inkling_status`, `inkling_skills`).
  3. **Loop-Aware `PF-P6000-Optimum` (`18.61 GiB`) & Repaired `PF-Q4_1 v2` (`14.99 GiB`, `VHead6p2`) Quantization Recipes (`tools/quantize_pascal.sh`):** Builds `704/704` Pascal-audited GGUFs from Kraken Wave 2 `PF-Q8_0` — protecting the `3×` looped core (`blk.6..17`, `75%` of virtual depth) at `Q6_K/Q8_0` while keeping `1×` edge layers at `Q4_K/Q4_1`, and repairing legacy `PF-Q4_1` `F32 lm_head` -> `Q8_0` (`-2.14 GiB` VRAM, re-enabling lossless `VHead6p2`).
- **Zero-Blocker Multi-GPU Ring (`256 MiB` BAR1 Safe):** Early `< 4 MiB` ring allocation works cleanly on `256 MiB` BAR1 GP104/GP102 cards, with live `probe_ring_buffers()` choosing `BAR1_P2P` (`nvdriver` / Quadro) or automatic L2-coherent `HOST_UVA` fallback (`sm61_membar_sys()`).

<br clear="left"/>

---

## Verified Benchmarks & Audit Gates (HP Z420 · Dual Quadro P6000 `GP102` + Xeon E5-2697 v2)

All benchmarks ran on an HP Z420 (`Intel Xeon E5-2697 v2` `12C/24T` Ivy Bridge-EP, `128 GiB` DDR3-1866 ECC [`EDAC CE delta = 0`], Dual `24 GB` NVIDIA Quadro P6000 `GP102`, Driver `580.196.07`, CUDA `12.8.93`, `75–76°C` max load). Raw JSON artifacts live in [`results/`](results/).

### 1. Live `:8098` `coding_eval_v1` (`N=20`, CoT 1-Shot & `<=2` Self-Repair)

| Quantization (`+ DSpark`, `2× P6000`) | Size / Target GPUs | **`pass@1` (1-Shot)** | 1-Shot Tracks (`PyAlgo/PySys/C++17`) | **`repair <= 1`** | Med `pp` / **Med `tg` (Peak)** | Speedup vs v1.1 / `EDAC CE` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`GP104-Q4_1`** *(Fastest · `2× 1080 Ti`)* | **`14.98 GiB`** (`2× 1080 Ti`, `4× 8GB`) | **`19/20 (95.0%)`** | `10/10 · 5/5 · 4/5` | **`20/20 (100%)`** | **`407.2`** / **`103.7`** (**`145.9`**) | **`+34.2%`** (`77.3 -> 103.7`) / `0` |
| **`P6000-Optimum`** *(Balanced `2×/1× P6000`)* | `19.62 GiB` (`2×/1× P6000/P40`) | **`19/20 (95.0%)`** | `9/10 · 5/5 · 5/5` | **`20/20 (100%)`** | `348.1` / **`97.5`** (`117.8`) | **`+47.3%`** (`66.2 -> 97.5`) / `0` |
| **`Pure Q8_0`** *(100% Lossless `Q8`)* | `25.91 GiB` (`2× P6000`, `2× P5000`) | **`20/20 (100.0%)`** | `10/10 · 5/5 · 5/5` | **`20/20 (100%)`** | `343.4` / **`96.25`** (`120.3`) | **`+48.8%`** (`64.7 -> 96.25`) / `0` |
| *v1.1 Baseline (`coding_eval_v1_repair_*.json`)* | *Pre-Speed-Opt (`Q4_1` / `Opt` / `Q8_0`)* | *`18/20` · `20/20` · `17/20`* | — | *`20/20` all 3* | *`77.3` / `66.2` / `64.7` med* | *Baseline / `0`* |
| *Control (`Opt, presence_penalty=0.5`)* | *Penalty ablation* | *`16/20 (80.0%)`* | *`9/10 · 4/5 · 3/5`* | — | *`287.1` / `62.5` (`83.2`)* | *`75°C` / `0`* |

### 2. Physical VRAM-Balloon Hardware Matrix (`bin/vram_balloon` — GP104 & GP102) & 1-GPU

| Target Pascal Hardware Envelope | Quant & Config | Transport | `pp` Med (tok/s) | **`+ DSpark` `tg` Med (tok/s)** | Residency / Headroom |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`2× 11 GB` GTX 1080 Ti (Speed v2)** (`11264 MiB`/card) | `GP104-Q4_1 + KV8` (`64K`, `VRAM w1`) | **`BAR1_P2P` (`nvdriver`)** | — | **`106.28` (`109.38` pk, `+15.9%`)** | `100% VRAM` (`>= 1.93 GiB` free, `256/256` exact) |
| **`2× 11 GB` GTX 1080 Ti (Speed v2)** *(Stock driver)* | `GP104-Q4_1 + KV8` (`64K`, `VRAM w1`) | `HOST_UVA` | — | `91.68` (`-13.7%`, `256/256` exact) | `100% VRAM` (`>= 1.93 GiB` free) |
| **`2× 8 GB` GP104 (Speed v2)** (`8192 MiB`/card) | `GP104-Q4_0 + KV8` (`32K`, `host w1`) | **`BAR1_P2P` (`nvdriver`)** | — | **`94.50`** (`0` OOM) | `CLOCK` (`87.0%` VRAM, auto host `markov_w1`) |
| **`2× 16 GB` Quadro P5000** (`16384 MiB`/card, v1.0) | `Pure Q8_0 + KV8` (`32K`) | `BAR1_P2P` | `234.45` | `62.07` | `100% VRAM` (`>= 1.47 GiB` free) |
| **`1× 24 GB` Quadro P6000** (`INK_NCARD=1`, v1.0) | `GP104-Q4_0` / `Q4_1` / `Opt` | `1-GPU` | `188.6–230.0` | `56.69` / `47.83` / `46.71` | `100% VRAM` (`2.6–7.7 GiB` free) |
| **`1× 16 GB` Quadro P5000** (`INK_NCARD=1`, v1.0) | `GP104-Q4_0 + KV8` (`16K`) | `1-GPU` | `193.91` | `59.88` | `100% VRAM` (`>= 1.13 GiB` free) |

### 3. Gate 2 Greedy Parity vs. `llama.cpp-upstream` (`832/832` Tokens = `100.00%` PASS)

| Quantization | Tensor Composition (`704/704` Audited, `0` Banned) | `P_CODE` (64 tok) | `P_MATH` (64 tok) | Step-0 `prob_cos` | Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Pure Q8_0`** (`25.91 GiB`) | `F32` norms + `Q8_0` all weights | `64/64 (100%)` | `64/64 (100%)` | `0.9990–0.9991` | `PASS` |
| **`P6000-Optimum`** (`19.62 GiB`) | `Q8_0` attn/embed + `Q4_K`/`Q6_K` experts | `64/64 (100%)` | `64/64 (100%)` | `0.9981–0.9994` | `PASS` |
| **`GP104-Q4_1`** (`14.98 GiB`) | `F32=478, Q4_1=24, Q4_K=24, Q8_0=178` | `64/64 (100%)` | `64/64 (100%)` | `0.9989–0.9994` | `PASS` |
| **`GP104-Q4_0`** (`14.52 GiB`) | `F32=478, Q4_0=24, Q4_K=24, Q8_0=178` | `64/64 (100%)` | `64/64 (100%)` | `0.9966–0.9996` | `PASS` |
| **`Q6_K`** (`21.68 GiB`) | `F32` norms + `Q6_K` / `Q8_0` | `64/64 (100%)` | `64/64 (100%)` | `0.9958–0.9986` | `PASS` |

### 4. Static Hardware & Hygiene Gates (`pascal-v1.4` · CUDA `12.9.86` · Both `INK_NCARD=2` and `INK_NCARD=1`)

- **`make sass-check`:** `.target sm_61` ONLY · `mma = 0` · `f16x2/sm70_ops = 0` · `dp4a = 14,412` (`NCARD=2`) · `0` `--use_fast_math` · `0 B` stack / `0` spills · `max_regs <= 64` · `max_smem <= 48 KB`.
- **`make isa-check`:** `banned_host_isa = 0` (`AVX2/FMA3/BMI2/AVX-512`) across `bin/sfnx-inkling`, `bin/ink_run`, `bin/sfnx-inkling-1gpu`, and `bin/inkling-studio`.
- **Automated Test Suites:** `bin/unit_tests` (**`159/159`** PASS incl. DMA guard, FP64 loop cascade, coin-flip tie-breaker, Split-`Q4_1`/`Q4_0`, 4-gram Suffix + adaptive horizon, SWA prefix cache, 4-slot KV-safe `PrefixLruPool`, 3× loop-core CLOCK + multi-CTA cold DMA, variable `loop_passes`, `DynTemp` + `ThinkLoopGuard`, and `28/28` `VHead6p2`), `front/tokenizer_inkling.py --self-test` (`7/7`), `front/skills.py --self-test` (`5/5`), `mcp/inkling_mcp.py --self-test` (`3/3`), `front/server.py --self-test` (`12/12`), `bin/inkling-studio --self-test` (`7/7`), `gui/inkling_studio.py --self-test` (`6/6`), `bench/coding_eval_v1.py --self-test` (`20/20`).

---

## Inkling 2 Pascal Studio GUIs (Native GTK3 · Tkinter · Browser)

All three Studio interfaces share live per-GPU VRAM/Temp/Watt telemetry, Pascal driver & `nvdriver` status badges, **13-preset** mode switching (including Kraken Wave 2 Loop-Aware `PF-P6000-Optimum`, `PF-Q4_1`, and `PF-Q8_0`), live prefix/suffix/loop-guard telemetry, structured tool-call cards, and every engine knob under **⚙️ Advanced Settings** (`model`, `DSpark`, `block_size`, `p_min`, `p_cum_min`, `min_drafts`, `markov_w1` VRAM mode, `DSpark` CUDA graphs, `VHead 6+2`, `4-Gram Suffix`, `Adaptive Horizon`, `Prefix Cache`, `loop_passes 1..6`, `max_ctx`, `KV8`, split Think/Answer temperature, `DynTemp`, `Long-Loop Guard`, thinking budget, `NCARD`, P2P transport, `CLOCK ExpertCache` sizing, and live VRAM Fit Meter) — with **zero Electron and zero Node.js**.

---

## Standard OpenAI-Compatible API & Endpoint Hooks (`http://127.0.0.1:8098/v1`)

`front/server.py` exposes standard **OpenAI-compatible HTTP endpoints**, **Prometheus metrics**, **CORS preflight**, optional **`Authorization: Bearer`** authentication, and local preset-control hooks out of the box — with zero external tokenizer downloads (vocab, merges, and chat template are extracted straight from the GGUF).

### Built-In HTTP Endpoints

| Method & Path | Purpose & Compatibility |
| :--- | :--- |
| **`POST /v1/chat/completions`** | Standard OpenAI Chat Completions — concurrent FIFO SSE streaming (`: queued` heartbeats, HTTP `429` backpressure, client-disconnect cancel) & non-streaming, OpenAI `tools` / `tool_choice` (`auto`/`none`/`required`/named) / parallel `tool_calls` (with JSON repair) / `use_builtin_skills`, `reasoning_content` + `reasoning_effort`, `think_temperature` / `answer_temperature`, `dyntemp_range` / `dyntemp_exp`, `think_loop_boost` / `think_loop_window` / `think_novelty_min`, `thinking_budget_tokens`, `top_p`, `top_k`, `min_p`, penalties, `stop`, `seed`, plus `usage` & `timings` (`prefix_reused`, `suffix_accepted`, `think_loop_bursts`, `think_novelty_bursts`, `long_loop_closed`) |
| **`GET /v1/models`** | Standard OpenAI model discovery list (active model ID, `max_context`, supported `effort_levels`) |
| **`GET /health`** | Live readiness JSON (loaded model, `max_context`, `BAR1_P2P`/`HOST_UVA` transport, `queue` depth stats, Pascal driver audit, per-GPU VRAM/Temp/Watts, last timings) |
| **`GET /metrics`** | **Prometheus** scrape endpoint (`inkling_decode_tokens_per_second`, `inkling_dspark_acceptance_rate`, `inkling_queue_depth`, `inkling_requests_active`, `inkling_requests_cancelled_total`, per-GPU VRAM/Temp/Watts); append `?format=json` for JSON telemetry |
| **`GET /api/driver-check`** | Live Pascal `sm_61` + `nvdriver` + CUDA `< 13.0` audit JSON |
| **`GET /api/skills`** & **`POST /api/skills/exec`** | Enumerate and invoke opt-in read-only local skills (`pascal_driver_audit`, `vram_fit_calc`, `python_ast_check`, `workspace_search`) |
| **`GET /api/presets`** & **`GET /api/config`** | Enumerate all 13 `serve/*.json` hardware presets and active engine config |
| **`POST /api/mode`** | Programmatic preset switcher / custom config applier / clean server stop (`{"profile":"2x1080ti-q4_1"}` or `{"action":"stop"}`) |
| **`GET /` · `GET /dossier`** | Built-in Browser Studio UI & Interactive HTML Engineering Dossier (charts, VRAM calculator, 20-problem eval explorer) |
| **`mcp/inkling_mcp.py`** *(Stdio MCP Bridge)* | Zero-dependency JSON-RPC 2.0 MCP server exposing `inkling_ask`, `inkling_code_review`, `inkling_status`, and `inkling_skills` over `http://127.0.0.1:8098` |

> **Drop-In Client & Coding-Agent Compatibility:** Point any OpenAI-compatible client (**OpenAI Python/JS SDK**, **OpenCode**, **Cline**, **Roo Code**, **Continue.dev**, **Aider**, **Hermes Agent**, **Open WebUI**, **LiteLLM**, **LangChain**) at **`http://127.0.0.1:8098/v1`** with any non-empty API key (e.g., `local`, unless `--api-key` is configured). *(Note: uses standard OpenAI Chat Completions `/v1/chat/completions` + `/v1/models`; Anthropic `/v1/messages` and legacy `/v1/completions` are not exposed directly.)*

### Quick Integration Examples

```python
# Standard OpenAI Python SDK (drop-in)
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8098/v1", api_key="local")
resp = client.chat.completions.create(
    model="inkling-2-mini-q4_1-2x1080ti",
    messages=[{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    temperature=0.0,
    extra_body={"reasoning_effort": "medium", "think_temperature": 0.6, "answer_temperature": 0.0},
)
print(resp.choices[0].message.content)
```

```bash
# Direct cURL streaming chat completion on :8098
curl -s http://127.0.0.1:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-q4_1-2x1080ti",
    "reasoning_effort": "medium",
    "think_temperature": 0.6,
    "answer_temperature": 0.0,
    "presence_penalty": 0.0,
    "max_tokens": 2048,
    "stream": true,
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}]
  }'

# Standard discovery, health & Prometheus hooks
curl -s http://127.0.0.1:8098/v1/models
curl -s http://127.0.0.1:8098/health
curl -s http://127.0.0.1:8098/metrics

# Offline self-tests & static ISA/SASS checks
make sass-check isa-check
make -C gui isa-check test
python3 front/tokenizer_inkling.py --self-test models/Inkling-2-Mini/Inkling-2-Mini-P6000-Optimum.gguf
python3 front/skills.py --self-test
python3 mcp/inkling_mcp.py --self-test
python3 -m front.server --self-test
python3 gui/inkling_studio.py --self-test
bash -n install.sh serve/inkling_ctl.sh tools/quantize_pascal.sh && ./install.sh --check-only
```

---

## License & Attribution

- **Engine, Frontend, Studio GUIs & Benchmarks:** MIT License ([`LICENSE`](LICENSE)).
- **Base Model & Audited Pascal GGUFs:** Derived from [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) under the **Apache License 2.0** ([`NOTICE`](NOTICE)).
- **Multi-GPU GTX/Titan P2P Driver:** [`nvdriver`](https://github.com/nvdriver/nvdriver) / [`nvdriver-windows`](https://github.com/nvdriver/nvdriver-windows).
