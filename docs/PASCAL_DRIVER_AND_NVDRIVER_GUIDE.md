# Pascal (`sm_61`) Driver, `nvdriver` Peer-to-Peer, and CUDA `< 13.0` Guide

> [!CAUTION]
> **Current NVIDIA drivers (`590+` / `R595+`) and CUDA `13.0+` dropped NVIDIA Pascal (`sm_61`) support and WILL NOT RUN this engine.**
> **Multi-GPU GeForce GTX / Titan (`1070`, `1080`, `1080 Ti`, `Titan Xp`) MUST install `nvdriver` to enable direct BAR1 Peer-to-Peer (`BAR1_P2P`).**

---

## 1. Compatibility Matrix (GP104 & GP102)

| Card Family | Example Models | Single GPU (`INK_NCARD=1`) | Multi-GPU (`INK_NCARD=2 / 4 / 8`) | CUDA Toolkit |
| :--- | :--- | :--- | :--- | :---: |
| **GeForce GTX / Titan** | GTX 1070, GTX 1070 Ti, GTX 1080, GTX 1080 Ti, Titan X (Pascal), Titan Xp | Factory NVIDIA `580 LTS` **or** `nvdriver` | **`nvdriver` REQUIRED** for `BAR1_P2P` | `12.8` or `12.9` |
| **Quadro / Tesla** | Quadro P4000, P5000, P6000, Tesla P40 | Factory NVIDIA `580 LTS` **or** `nvdriver` | Factory NVIDIA `580 LTS` **or** `nvdriver` | `12.8` or `12.9` |
| **Any Pascal Card on `590+` / CUDA `13.0+`** | All GP104 / GP102 | ❌ Unsupported | ❌ Unsupported | ❌ Unsupported |

---

## 2. Why Multi-GPU GeForce GTX Cards Need `nvdriver`

Factory NVIDIA `580 LTS` drivers allow direct GPU-to-GPU BAR1 Peer-to-Peer (`cudaDeviceCanAccessPeer == 1`) on Quadro and Tesla cards, **but artificially disable P2P on consumer GeForce GTX / Titan silicon** even though `GP104` and `GP102` support it in hardware.

Without `nvdriver`, `sfnx-inkling2-pascal` automatically detects the blocked peer link in `probe_ring_buffers()` and falls back safely to L2-coherent pinned host staging (`HOST_UVA` with `sm61_membar_sys()`). That preserves `100%` bit-exact output (`256/256` tokens), **but costs `13.7%`–`15.9%` decode speed**:

| Hardware Envelope (`bin/vram_balloon`) | Quant & Config | `BAR1_P2P` (`nvdriver` / Quadro) | `HOST_UVA` (Stock GTX Driver) | `nvdriver` Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **`2× 11 GB` GTX 1080 Ti** (Speed v2) | `GP104-Q4_1 + KV8 64K + VRAM w1` | **`106.28 tok/s`** (`109.38` pk) | `91.68 tok/s` | **`+15.9%`** |
| **`2× 8 GB` GP104** (v1.0) | `GP104-Q4_0 + KV8 16K + CLOCK` | **`76.07 tok/s`** | `67.37 tok/s` | **`+12.9%`** |

### Installing `nvdriver`

- **Linux (`nvdriver`):** Follow the official kernel-module build instructions at [**`https://github.com/nvdriver/nvdriver`**](https://github.com/nvdriver/nvdriver).
- **Windows 10 / 11 (`nvdriver-windows`):** Follow the official patched driver instructions at [**`https://github.com/nvdriver/nvdriver-windows`**](https://github.com/nvdriver/nvdriver-windows).

---

## 3. Installing CUDA `12.8` or `12.9` (`< 13.0`)

Pascal `sm_61` code generation (`-gencode arch=compute_61,code=sm_61`) was removed starting in CUDA `13.0`. Install **CUDA `12.8`** or **CUDA `12.9`** alongside your `580 LTS` or `nvdriver` kernel module:

- **Linux:** Install the CUDA `12.8` / `12.9` toolkit-only runfile or package (do **not** overwrite your working `580 LTS` / `nvdriver` display driver!). If installed in a non-standard directory, pass `CUDA=/path/to/cuda-12.8` when building:
  ```bash
  CUDA=/path/to/cuda-12.8 ./build_pascal.sh --ncard=2 --with-gui
  ```
- **Windows:** Install CUDA Toolkit `12.8` or `12.9` (uncheck Driver Component so `nvdriver-windows` stays intact) and verify `nvcc --version` reports `release 12.8` or `12.9`.

---

## 4. Verifying P2P, `256 MiB` BAR1 Safety, and Driver Health

```bash
# 1. Run built-in Pascal driver + CUDA preflight audit
./install.sh --check-only

# 2. Inspect PCIe topology and P2P links
nvidia-smi topo -m

# 3. Verify live BAR1_P2P selection on startup
#    Look for: "ring transport: BAR1_P2P" in server / ink_run stderr
./bin/ink_run --model models/Inkling-2-Mini/Inkling-2-Mini-Pascal-GP104-Q4_1.gguf --prompt "Hello" --n 16
```

### `256 MiB` BAR1 Compatibility (No ReBAR BIOS Required)

Many Pascal cards and older PCIe 3.0 motherboards expose only a `256 MiB` BAR1 aperture per GPU. `sfnx-inkling2-pascal` allocates its multi-GPU AllReduce ring **first** (under `< 4 MiB`, well inside `256 MiB` BAR1) before any model weights or KV caches are allocated, so `BAR1_P2P` works reliably **without requiring Resizable BAR BIOS mods**.

### Forcing or Testing Transport Modes

| Option / Env Var | Behavior |
| :--- | :--- |
| `"p2p_mode": "auto"` *(Default)* | Live `probe_ring_buffers()` picks `BAR1_P2P` if peer write/read passes, else `HOST_UVA` |
| `"p2p_mode": "bar1"` | Require `BAR1_P2P` (fails loudly if `nvdriver`/Quadro P2P is missing) |
| `"p2p_mode": "host"` | Force L2-coherent `HOST_UVA` (useful for A/B testing or IOMMU/ACS-isolated PCIe topologies) |
| `INK_RING_F32=1` | Use full FP32 ring wire format instead of FP16 (`cos = 1.0000000` diagnostic parity mode) |
