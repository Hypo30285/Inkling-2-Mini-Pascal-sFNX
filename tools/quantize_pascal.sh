#!/usr/bin/env bash
# ==============================================================================
# tools/quantize_pascal.sh — Pure-Pascal (GP104/GP102 sm_61) GGUF Builder
# ==============================================================================
# Builds custom Pascal-clean GGUFs for Inkling-2-Mini (inkling2_loop) from the
# local Q8_0 master on the 8 TB HDD, audits ALL 704/704 tensors for strict
# Pascal sm_61 compatibility (F32, Q8_0, Q6_K, Q4_K, Q4_0, Q4_1 ONLY — ZERO
# BF16/F16/IQ*/Q3_K/Q5_K), updates SHA256SUMS, and stages verified hot copies
# onto NVMe via z420-stage-model.sh without removing the 8 TB HDD masters.
#
# Targets built (from Inkling-2-Mini-Q8_0.gguf, 704 tensors):
#   1) Inkling-2-Mini-Pascal-GP104-Q4_1.gguf (~14.98 GiB)
#        - ffn_gate_up_exps (24): Q4_K  (ne[0]=2304, 9 x 256)
#        - ffn_down_exps    (24): Q4_1  (ne[0]=1152, 36 x 32, scale+min)
#        - dense/attn/embd/output (178): Q8_0
#        - norms/routers/convs/loop_ctrls (478): F32
#   2) Inkling-2-Mini-Pascal-GP104-Q4_0.gguf (~14.51 GiB)
#        - ffn_gate_up_exps (24): Q4_K  (ne[0]=2304, 9 x 256)
#        - ffn_down_exps    (24): Q4_0  (ne[0]=1152, 36 x 32, scale-only)
#        - dense/attn/embd/output (178): Q8_0
#        - norms/routers/convs/loop_ctrls (478): F32
# ==============================================================================
set -euo pipefail

MASTER_GGUF="${MASTER_GGUF:-/mnt/storage_8tb_linux/models/gguf/Inkling-2-Mini-Q8_0/Inkling-2-Mini-Q8_0.gguf}"
OUT_DIR="${OUT_DIR:-/mnt/storage_8tb_linux/models/gguf/Inkling-2-Mini}"
NVME_DIR="${NVME_DIR:-/mnt/nvme_storage/models/gguf/Inkling-2-Mini}"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-/mnt/storage_8tb_linux/python_projects/llama.cpp-upstream/build/bin/llama-quantize}"
STAGE_SCRIPT="${STAGE_SCRIPT:-/home/tom/projects/Local AI Harness/z420-stage-model.sh}"

THREADS="${THREADS:-12}"
ONLY="all"
DRY_RUN="0"
SKIP_STAGE="0"
FORCE="0"
AUDIT_ONLY="0"

TMP_FILES=()
cleanup() {
    local f
    for f in "${TMP_FILES[@]}"; do
        if [[ -n "$f" && -e "$f" ]]; then
            rm -f "$f"
        fi
    done
}
trap cleanup EXIT INT TERM

usage() {
    cat <<'EOF'
Usage: tools/quantize_pascal.sh [OPTIONS]

Options:
  -t, --threads <N>       Quantization worker threads (default: 12)
  --only <q4_1|q4_0|all>  Build a single variant or both (default: all)
  --dry-run               Run llama-quantize --dry-run without writing GGUFs
  --skip-stage            Build & audit on 8 TB HDD master only (skip NVMe staging)
  --audit-only            Audit existing GGUFs without re-quantizing or staging
  --force                 Rebuild target GGUFs even if they already exist
  -h, --help              Show this help message

Environment overrides:
  MASTER_GGUF, OUT_DIR, NVME_DIR, LLAMA_QUANTIZE, STAGE_SCRIPT, THREADS
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -t|--threads)
            [[ $# -ge 2 ]] || { echo "Error: $1 requires an integer argument" >&2; exit 2; }
            THREADS="$2"
            shift 2
            ;;
        --only)
            [[ $# -ge 2 ]] || { echo "Error: --only requires q4_1, q4_0, or all" >&2; exit 2; }
            ONLY="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN="1"
            shift
            ;;
        --skip-stage)
            SKIP_STAGE="1"
            shift
            ;;
        --audit-only)
            AUDIT_ONLY="1"
            shift
            ;;
        --force)
            FORCE="1"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$ONLY" in
    all|q4_1|q4_0) ;;
    *)
        echo "Error: --only must be one of: all, q4_1, q4_0 (got '$ONLY')" >&2
        exit 2
        ;;
esac

if ! [[ "$THREADS" =~ ^[0-9]+$ ]] || [[ "$THREADS" -lt 1 ]]; then
    echo "Error: --threads must be a positive integer (got '$THREADS')" >&2
    exit 2
fi

audit_gguf() {
    local gguf_path="$1"
    local expected_down="$2" # Q4_1 or Q4_0

    python3 - "$gguf_path" "$expected_down" <<'PYEOF'
import collections
import os
import re
import struct
import sys

path = sys.argv[1]
expected_down = sys.argv[2]

GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

PASCAL_CLEAN = {"F32", "Q8_0", "Q6_K", "Q4_K", "Q4_0", "Q4_1"}

def read_str(f):
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("unexpected EOF reading string length")
    n = struct.unpack("<Q", raw)[0]
    data = f.read(n)
    if len(data) != n:
        raise ValueError("unexpected EOF reading string bytes")
    return data.decode("utf-8", errors="replace")

def skip_val(f, vt):
    if vt in (0, 1, 7):
        f.seek(1, 1)
    elif vt in (2, 3):
        f.seek(2, 1)
    elif vt in (4, 5, 6):
        f.seek(4, 1)
    elif vt in (10, 11, 12):
        f.seek(8, 1)
    elif vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in (0, 1, 7):
            f.seek(cnt, 1)
        elif et in (2, 3):
            f.seek(2 * cnt, 1)
        elif et in (4, 5, 6):
            f.seek(4 * cnt, 1)
        elif et in (10, 11, 12):
            f.seek(8 * cnt, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        raise ValueError(f"unsupported GGUF KV value type {vt}")

if not os.path.isfile(path):
    print(f"AUDIT FAIL: file not found: {path}", file=sys.stderr)
    sys.exit(1)

fsize = os.path.getsize(path)
with open(path, "rb") as f:
    magic = f.read(4)
    if magic != b"GGUF":
        print(f"AUDIT FAIL: invalid GGUF magic {magic!r} in {path}", file=sys.stderr)
        sys.exit(1)
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    arch = None
    alignment = 32
    for _ in range(n_kv):
        k = read_str(f)
        vt = struct.unpack("<I", f.read(4))[0]
        if k == "general.architecture" and vt == 8:
            arch = read_str(f)
        elif k == "general.alignment" and vt in (4, 5):
            alignment = struct.unpack("<I", f.read(4))[0]
        else:
            skip_val(f, vt)

    type_counts = collections.Counter()
    violations = []
    tensors = []
    for _ in range(n_tensors):
        name = read_str(f)
        ndims = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
        ttype, offset = struct.unpack("<IQ", f.read(12))
        info = GGML_TYPES.get(ttype)
        if info is None:
            tname = f"UNKNOWN({ttype})"
            violations.append(f"{name}: unsupported ggml type {tname}")
        else:
            tname, blk, bbytes = info
            if tname not in PASCAL_CLEAN:
                violations.append(f"{name}: BANNED non-Pascal type {tname}")
            if dims[0] % blk != 0:
                violations.append(f"{name}: ne[0]={dims[0]} not divisible by block={blk} ({tname})")
            nrows = 1
            for d in dims[1:]:
                nrows *= d
            nbytes = (dims[0] // blk) * bbytes * nrows
            tensors.append((name, tname, dims, offset, nbytes))
        type_counts[tname] += 1

    header_end = f.tell()
    data_start = ((header_end + alignment - 1) // alignment) * alignment

    # Verify tensor data extents fit inside the file
    max_end = data_start
    for name, tname, dims, offset, nbytes in tensors:
        end_pos = data_start + offset + nbytes
        if end_pos > fsize:
            violations.append(f"{name}: tensor extent {end_pos} > file size {fsize}")
        if end_pos > max_end:
            max_end = end_pos

    # Verify architecture & Inkling-2-Mini exact tensor contract
    if arch != "inkling2_loop":
        violations.append(f"general.architecture={arch!r} (expected 'inkling2_loop')")
    if n_tensors != 704:
        violations.append(f"n_tensors={n_tensors} (expected 704)")

    gu_count = 0
    dn_count = 0
    for name, tname, dims, offset, nbytes in tensors:
        if re.fullmatch(r"blk\.\d+\.ffn_gate_up_exps\.weight", name):
            gu_count += 1
            if tname != "Q4_K":
                violations.append(f"{name}: got {tname}, expected Q4_K")
        elif re.fullmatch(r"blk\.\d+\.ffn_down_exps\.weight", name):
            dn_count += 1
            if tname != expected_down:
                violations.append(f"{name}: got {tname}, expected {expected_down}")
        elif name in ("token_embd.weight", "output.weight"):
            if tname != "Q8_0":
                violations.append(f"{name}: got {tname}, expected Q8_0")
        elif ".ffn_gate_inp." in name or ".exp_probs_b." in name or "_norm." in name or "norm.weight" in name:
            if tname != "F32":
                violations.append(f"{name}: got {tname}, expected F32")

    if gu_count != 24:
        violations.append(f"ffn_gate_up_exps count={gu_count} (expected 24)")
    if dn_count != 24:
        violations.append(f"ffn_down_exps count={dn_count} (expected 24)")

gib = fsize / (1024 ** 3)
mib = fsize / (1024 ** 2)
summary = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
print(f"  [AUDIT] {os.path.basename(path)}")
print(f"          arch={arch} ver=v{ver} tensors={n_tensors}/704 size={gib:.2f} GiB ({mib:.2f} MiB / {fsize} B)")
print(f"          types: {summary}")

if violations:
    print(f"  [AUDIT] FAIL ({len(violations)} violation(s)):", file=sys.stderr)
    for v in violations[:30]:
        print(f"          - {v}", file=sys.stderr)
    sys.exit(1)

print("  [AUDIT] PASS: 704/704 tensors verified Pascal-clean (ZERO BF16/F16/IQ*/Q3_K/Q5_K)")
PYEOF
}

update_sha256sums() {
    local target_dir="$1"
    local filename="$2"
    local digest="$3"
    local sums_file="${target_dir}/SHA256SUMS"
    local tmp_sums="${sums_file}.tmp.$$"

    TMP_FILES+=("$tmp_sums")
    if [[ -f "$sums_file" ]]; then
        awk -v target="$filename" 'NF >= 2 && $2 != target { print }' "$sums_file" > "$tmp_sums"
    else
        : > "$tmp_sums"
    fi
    printf '%s  %s\n' "$digest" "$filename" >> "$tmp_sums"
    mv -f "$tmp_sums" "$sums_file"
}

build_variant() {
    local variant="$1"       # q4_1 or q4_0
    local down_upper="$2"    # Q4_1 or Q4_0
    local filename="Inkling-2-Mini-Pascal-GP104-${down_upper}.gguf"
    local out_path="${OUT_DIR}/${filename}"
    local tmp_path="${OUT_DIR}/.${filename%.gguf}.tmp.$$.gguf"

    echo "=============================================================================="
    echo "  Target   : ${filename}"
    echo "  Master   : ${MASTER_GGUF}"
    echo "  HDD Out  : ${out_path}"
    echo "  NVMe Dir : ${NVME_DIR}"
    echo "  Recipe   : base=Q8_0, ffn_gate_up_exps=q4_k, ffn_down_exps=${variant}, norms/routers/loop=f32"
    echo "  Threads  : ${THREADS}"
    echo "=============================================================================="

    if [[ "$DRY_RUN" == "1" ]]; then
        CUDA_VISIBLE_DEVICES="" "$LLAMA_QUANTIZE" --allow-requantize --dry-run \
            --tensor-type ffn_gate_up_exps=q4_k \
            --tensor-type "ffn_down_exps=${variant}" \
            "$MASTER_GGUF" Q8_0 "$THREADS" 2>&1 | tail -n 10
        return 0
    fi

    if [[ "$AUDIT_ONLY" == "1" ]]; then
        audit_gguf "$out_path" "$down_upper"
        return 0
    fi

    mkdir -p "$OUT_DIR"

    local do_build="0"
    if [[ ! -f "$out_path" || "$FORCE" == "1" ]]; then
        do_build="1"
    else
        echo "  [INFO] Existing HDD master found, auditing before deciding whether to reuse..."
        if audit_gguf "$out_path" "$down_upper"; then
            echo "  [INFO] Reusing valid HDD master (pass --force to rebuild): ${out_path}"
        else
            echo "  [WARN] Existing file failed audit; rebuilding..."
            do_build="1"
        fi
    fi

    if [[ "$do_build" == "1" ]]; then
        TMP_FILES+=("$tmp_path")
        rm -f "$tmp_path"
        echo "  [1/4] Quantizing on 8 TB HDD master (CPU-only, threads=${THREADS})..."
        CUDA_VISIBLE_DEVICES="" "$LLAMA_QUANTIZE" --allow-requantize \
            --tensor-type ffn_gate_up_exps=q4_k \
            --tensor-type "ffn_down_exps=${variant}" \
            "$MASTER_GGUF" "$tmp_path" Q8_0 "$THREADS"

        echo "  [2/4] Auditing all 704/704 tensors..."
        audit_gguf "$tmp_path" "$down_upper"
        mv -f "$tmp_path" "$out_path"
    fi

    echo "  [3/4] Computing & recording SHA-256 into ${OUT_DIR}/SHA256SUMS..."
    local digest
    digest="$(sha256sum "$out_path" | awk '{print $1}')"
    update_sha256sums "$OUT_DIR" "$filename" "$digest"
    echo "  [SHA256] ${digest}  ${filename}"

    if [[ "$SKIP_STAGE" == "1" ]]; then
        echo "  [4/4] NVMe staging skipped (--skip-stage). 8 TB HDD master preserved."
        return 0
    fi

    if [[ ! -x "$STAGE_SCRIPT" ]]; then
        echo "Error: stage script not executable: ${STAGE_SCRIPT}" >&2
        exit 1
    fi
    mkdir -p "$NVME_DIR"
    echo "  [4/4] Staging verified copy to NVMe via z420-stage-model.sh (8 TB HDD master preserved)..."
    "$STAGE_SCRIPT" --verify-sha256 "$out_path" "${NVME_DIR}/"
    update_sha256sums "$NVME_DIR" "$filename" "$digest"

    echo "  [VERIFY] Checking HDD master remains intact: $(stat -c '%s' "$out_path") bytes"
    echo "  [VERIFY] Checking NVMe staged copy: $(stat -c '%s' "${NVME_DIR}/${filename}") bytes"
}

if [[ "$AUDIT_ONLY" != "1" ]]; then
    if [[ ! -f "$MASTER_GGUF" ]]; then
        echo "Error: master GGUF not found: ${MASTER_GGUF}" >&2
        exit 1
    fi
    if [[ ! -x "$LLAMA_QUANTIZE" ]]; then
        echo "Error: llama-quantize binary not executable: ${LLAMA_QUANTIZE}" >&2
        exit 1
    fi
fi

if [[ "$ONLY" == "all" || "$ONLY" == "q4_1" ]]; then
    build_variant "q4_1" "Q4_1"
fi

if [[ "$ONLY" == "all" || "$ONLY" == "q4_0" ]]; then
    build_variant "q4_0" "Q4_0"
fi

echo "=== quantize_pascal.sh completed cleanly ==="
