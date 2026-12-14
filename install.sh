#!/usr/bin/env bash
# ============================================================================
# install.sh — Linux Installer & Pascal (sm_61) Driver Preflight
# for sfnx-inkling2-pascal (GP104 & GP102 Pure Pascal + DSpark + Studio)
# ============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
CHECK_ONLY="0"
DO_BUILD="1"
WITH_GUI="1"
NCARD_OVERRIDE=""
SKIP_DRIVER_GATE="0"

usage() {
    cat <<'EOF'
Usage: ./install.sh [options]
  --check-only         Run Pascal sm_61 driver, CUDA, and GPU audit only
  --no-build           Skip compiling engine/GUI (still runs driver check & installs launchers)
  --ncard=N            Force INK_NCARD (1, 2, 4, or 8; default auto-detected from GPU count)
  --no-gui             Skip compiling native GTK3 bin/inkling-studio
  --skip-driver-check  Continue even if driver audit detects an unsupported configuration
  -h, --help           Show this help
EOF
}

for arg in "$@"; do
    case "$arg" in
        --check-only) CHECK_ONLY="1" ;;
        --no-build) DO_BUILD="0" ;;
        --no-gui) WITH_GUI="0" ;;
        --with-gui) WITH_GUI="1" ;;
        --ncard=*) NCARD_OVERRIDE="${arg#*=}" ;;
        --skip-driver-check) SKIP_DRIVER_GATE="1" ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

cat <<'BANNER'
╔═══════════════════════════════════════════════════════════════════════════╗
║  ⚡ sfnx-inkling2-pascal — Pure Pascal (sm_61) Installer (Linux)         ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  ⚠️  MANDATORY PASCAL (sm_61) DRIVER REQUIREMENT:                         ║
║  1. Current NVIDIA drivers (590+ / R595+) WILL NOT WORK with Pascal.     ║
║     You MUST use CUDA 12.8 or 12.9 (< 13.0).                             ║
║  2. Multi-GPU GeForce GTX / Titan (1070, 1080, 1080 Ti, Titan Xp)        ║
║     MUST use nvdriver: https://github.com/nvdriver/nvdriver              ║
║     (Hardware-verified on dual 1080 Ti running Qwen4-35B sFNX >110 t/s)  ║
║  3. Factory NVIDIA 580 LTS is supported ONLY for Quadro / Tesla cards    ║
║     (P4000, P5000, P6000, P40) or single-GPU Pascal setups.              ║
╚═══════════════════════════════════════════════════════════════════════════╝
BANNER

# 1. Detect GPUs & Driver
GPU_COUNT=0
DRIVER_VER=""
DRIVER_MAJOR=0
HAS_GEFORCE=0
HAS_QUADRO=0
IS_NVDRIVER=0
DRIVER_BLOCKED=0

if [ -r /proc/driver/nvidia/version ]; then
    if grep -qiE 'nvdriver|nvidia_rs' /proc/driver/nvidia/version; then
        IS_NVDRIVER=1
    fi
fi
if [ "$IS_NVDRIVER" -eq 0 ] && [ -r /proc/modules ]; then
    if grep -q '^nvidia_rs ' /proc/modules; then
        IS_NVDRIVER=1
    fi
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    while IFS=',' read -r idx name vram drv; do
        idx="$(echo "$idx" | xargs)"
        name="$(echo "$name" | xargs)"
        vram="$(echo "$vram" | xargs)"
        drv="$(echo "$drv" | xargs)"
        [ -n "$name" ] || continue
        GPU_COUNT=$((GPU_COUNT + 1))
        [ -z "$DRIVER_VER" ] && DRIVER_VER="$drv"
        echo "  [GPU ${idx}] ${name} (${vram} MiB) | Driver: ${drv}"
        if echo "$name" | grep -qiE 'GeForce|GTX|Titan'; then
            HAS_GEFORCE=1
        fi
        if echo "$name" | grep -qiE 'Quadro|Tesla'; then
            HAS_QUADRO=1
        fi
    done < <(nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null || true)
else
    echo "  [WARN] nvidia-smi not found in PATH."
fi

if [ -n "$DRIVER_VER" ]; then
    DRIVER_MAJOR="${DRIVER_VER%%.*}"
fi

echo ""
echo "=== Pascal (sm_61) Driver & CUDA Audit ==="
if [ "$GPU_COUNT" -eq 0 ]; then
    echo "  [WARN] No NVIDIA GPUs detected via nvidia-smi."
elif [ "$DRIVER_MAJOR" -ge 590 ]; then
    echo "  [ERROR] NVIDIA driver ${DRIVER_VER} (590+/R595+) detected!"
    echo "          Current NVIDIA drivers (590+/R595+) WILL NOT WORK with Pascal (sm_61)."
    echo "          Install nvdriver (https://github.com/nvdriver/nvdriver) for GeForce/Titan"
    echo "          or Factory NVIDIA 580 LTS for Quadro/Tesla + CUDA 12.8/12.9 (< 13.0)."
    DRIVER_BLOCKED=1
elif [ "$IS_NVDRIVER" -eq 1 ]; then
    echo "  [OK] nvdriver detected (${DRIVER_VER:-nvidia_rs}) — Direct BAR1 P2P supported."
elif [ "$GPU_COUNT" -gt 1 ] && [ "$HAS_GEFORCE" -eq 1 ]; then
    echo "  [WARN] Multi-GPU GeForce GTX / Titan detected with Factory NVIDIA ${DRIVER_VER}!"
    echo "         Multi-GPU GeForce GTX/Titan (1070/1080/1080 Ti/Titan Xp) MUST use nvdriver:"
    echo "         https://github.com/nvdriver/nvdriver"
    echo "         (Stock NVIDIA 580 LTS blocks GeForce P2P and degrades multi-GPU speed.)"
elif [ "$DRIVER_MAJOR" -ge 550 ] && [ "$DRIVER_MAJOR" -lt 590 ]; then
    if [ "$HAS_QUADRO" -eq 1 ] || [ "$GPU_COUNT" -eq 1 ]; then
        echo "  [OK] Factory NVIDIA ${DRIVER_VER} LTS verified for Quadro/Tesla or single-GPU Pascal."
    else
        echo "  [WARN] NVIDIA ${DRIVER_VER} detected; verify P2P or install nvdriver."
    fi
else
    echo "  [WARN] Driver '${DRIVER_VER:-unknown}' — verify Pascal sm_61 support."
fi

# 2. Detect CUDA Toolkit (< 13.0 required)
CUDA_BIN=""
for cand in "${CUDA:-}/bin/nvcc" "${CUDA_HOME:-}/bin/nvcc" "${CUDA_PATH:-}/bin/nvcc" /usr/local/cuda-12.9/bin/nvcc /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda/bin/nvcc; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        CUDA_BIN="$cand"
        break
    fi
done
if [ -z "$CUDA_BIN" ] && command -v nvcc >/dev/null 2>&1; then
    CUDA_BIN="$(command -v nvcc)"
fi

if [ -n "$CUDA_BIN" ]; then
    CUDA_VER="$("$CUDA_BIN" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1)"
    CUDA_MAJOR="${CUDA_VER%%.*}"
    echo "  [CUDA] ${CUDA_BIN} (release ${CUDA_VER:-unknown})"
    if [ -n "$CUDA_MAJOR" ] && [ "$CUDA_MAJOR" -ge 13 ]; then
        echo "  [ERROR] CUDA ${CUDA_VER} (>= 13.0) dropped Pascal sm_61 support! Install CUDA 12.8 or 12.9."
        DRIVER_BLOCKED=1
    fi
else
    echo "  [WARN] nvcc not found. Install CUDA 12.8 or 12.9 (< 13.0) to compile CUDA kernels."
fi

if [ "$DRIVER_BLOCKED" -eq 1 ] && [ "$SKIP_DRIVER_GATE" -ne 1 ]; then
    echo ""
    echo "Aborting due to incompatible driver/CUDA (re-run with --skip-driver-check to override)." >&2
    exit 1
fi

# Recommend INK_NCARD
if [ -n "$NCARD_OVERRIDE" ]; then
    INK_NCARD="$NCARD_OVERRIDE"
elif [ "$GPU_COUNT" -ge 8 ]; then
    INK_NCARD=8
elif [ "$GPU_COUNT" -ge 4 ]; then
    INK_NCARD=4
elif [ "$GPU_COUNT" -ge 2 ]; then
    INK_NCARD=2
else
    INK_NCARD=1
fi
echo "  [PLAN] Selected INK_NCARD=${INK_NCARD} (detected ${GPU_COUNT} GPU(s))"

if [ "$CHECK_ONLY" -eq 1 ]; then
    echo "=== Preflight check complete (--check-only) ==="
    exit 0
fi

# 3. Build Engine & Native GTK3 Studio
cd "$REPO"
if [ "$DO_BUILD" -eq 1 ]; then
    if [ -n "$CUDA_BIN" ] && [ -x ./build_pascal.sh ]; then
        echo ""
        echo "=== Building sfnx-inkling2-pascal (INK_NCARD=${INK_NCARD}) ==="
        BUILD_ARGS=(--ncard="${INK_NCARD}")
        [ "$WITH_GUI" -eq 1 ] && BUILD_ARGS+=(--with-gui)
        ./build_pascal.sh "${BUILD_ARGS[@]}"
    elif [ "$WITH_GUI" -eq 1 ]; then
        echo ""
        echo "=== Building Native GTK3 Studio (gui/) ==="
        make -C gui all isa-check test
    fi
fi

# 4. Install Convenience Launchers into ~/.local/bin
mkdir -p "${PREFIX}/bin"
ln -sf "${REPO}/serve/inkling_ctl.sh" "${PREFIX}/bin/inkling-ctl"
if [ -x "${REPO}/bin/inkling-studio" ]; then
    ln -sf "${REPO}/bin/inkling-studio" "${PREFIX}/bin/inkling-studio"
fi

cat <<EOF

=== Installation Complete ===
1. Start the OpenAI + Browser Studio server (default port 8098):
   ${REPO}/serve/inkling_ctl.sh --switch 2xp6000-opt
   (or: --switch 2x1080ti-q4_1 | 4x8gb-gp104-q4_1 | 2x8gb-gp104-q4_0 | 1xp6000-opt | 2xp5000-q8_0 | 1xp5000-q4_0)

2. Open Browser Studio UI:
   http://127.0.0.1:8098/

3. Launch Native Linux GTK3 Studio (0 Electron / 0 Node.js):
   ${REPO}/bin/inkling-studio --host 127.0.0.1 --port 8098

4. Launch Cross-Platform Python Tkinter Studio:
   python3 ${REPO}/gui/inkling_studio.py --host 127.0.0.1 --port 8098
EOF
