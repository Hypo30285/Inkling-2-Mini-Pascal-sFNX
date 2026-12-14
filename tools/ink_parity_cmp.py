#!/usr/bin/env python3
"""tools/ink_parity_cmp.py — Greedy Token & Logit Parity Harness for sfnx-inkling2-pascal.

Compares Pure-Pascal `bin/ink_run` greedy token sequences and logit dumps against
llama.cpp (`llama-completion`, `llama-cli`, `llama-perplexity`, or an isolated
`llama-server` HTTP endpoint) on the deterministic 50-prompt suite in
`data/parity_ref/prompts_50.json` (or 5-prompt smoke subset via `--quick`).

Metrics computed per prompt and aggregated across the suite:
  - Greedy token exact match, token-level agreement, prefix length, first divergence
  - Logit top-1 argmax agreement
  - Logit cosine similarity (float64)
  - Logit max absolute difference, mean absolute difference, relative L2 / RMSE
  - Top-5 token-set overlap and forward KL divergence KL(P_ref || P_cand)
  - Strict NaN / Inf detection (automatic hard failure)

Safety:
  - `--self-test` and `--compare-files` / `--compare-dirs` perform ZERO GPU calls.
  - Live GPU execution refuses to launch if a live server is listening on :8099
    (e.g. Q4R) unless `--allow-live-gpu` is explicitly passed.

Examples:
  # Validate all metrics, file formats, and the 50-prompt dataset offline (0 GPU)
  python3 tools/ink_parity_cmp.py --self-test

  # Offline comparison of two logit dump files (.f32, .npy, .lgr, .json)
  python3 tools/ink_parity_cmp.py --compare-files ref.f32 cand.f32 --vocab-size 200058

  # Offline comparison of pre-dumped reference & candidate directories
  python3 tools/ink_parity_cmp.py --compare-dirs data/parity_ref/ref_q8 data/parity_ref/cand_q8 --quick

  # Live isolated GPU comparison (only when Coordinator schedules isolated GPU slot)
  python3 tools/ink_parity_cmp.py --model /mnt/nvme_storage/models/gguf/Inkling-2-Mini/Inkling-2-Mini-Pascal-GP104-Q4_1.gguf --quick --allow-live-gpu
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # Pure-Python fallback below


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS_PATH = REPO_ROOT / "data" / "parity_ref" / "prompts_50.json"
DEFAULT_INK_BIN = REPO_ROOT / "bin" / "ink_run"
DEFAULT_LLAMA_BIN_DIR = Path("/mnt/storage_8tb_linux/python_projects/llama.cpp-upstream/build/bin")
DEFAULT_LLAMA_COMPLETION = DEFAULT_LLAMA_BIN_DIR / "llama-completion"
DEFAULT_VOCAB_UNPAD = 200058
Q4R_GUARD_PORT = 8099


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class StepLogitMetrics:
    step: int
    ref_top1: int
    cand_top1: int
    top1_match: bool
    cosine_sim: float
    max_abs_diff: float
    max_abs_idx: int
    mean_abs_diff: float
    rmse: float
    rel_l2: float
    top5_overlap: float
    kl_div: float
    nonfinite_ref: int = 0
    nonfinite_cand: int = 0


@dataclass
class TokenComparison:
    n_ref: int
    n_cand: int
    n_compared: int
    n_matched: int
    token_agreement: float
    exact_match: bool
    prefix_match_len: int
    first_divergence_idx: Optional[int]
    first_divergence_pair: Optional[Tuple[int, int]]


@dataclass
class PromptParityResult:
    prompt_id: str
    category: str
    passed: bool
    reasons: List[str] = field(default_factory=list)
    tokens: Optional[TokenComparison] = None
    n_logit_steps: int = 0
    top1_agreement: Optional[float] = None
    min_cosine_sim: Optional[float] = None
    mean_cosine_sim: Optional[float] = None
    max_abs_diff: Optional[float] = None
    mean_abs_diff: Optional[float] = None
    max_rel_l2: Optional[float] = None
    mean_top5_overlap: Optional[float] = None
    max_kl_div: Optional[float] = None
    nonfinite_count: int = 0
    ref_ms: Optional[float] = None
    cand_ms: Optional[float] = None


@dataclass
class ParityThresholds:
    min_top1_agree: float = 0.98
    min_cosine: float = 0.9990
    max_abs_diff: float = 0.15
    min_token_agree: float = 0.98
    require_zero_nan: bool = True


# ---------------------------------------------------------------------------
# Pure-Python + Optional NumPy Numerical Primitives
# ---------------------------------------------------------------------------

def _to_float_list(vec: Any) -> List[float]:
    if np is not None and isinstance(vec, np.ndarray):
        return [float(x) for x in vec.ravel().tolist()]
    return [float(x) for x in vec]


def compare_logits_step(ref_vec: Any, cand_vec: Any, step: int = 0) -> StepLogitMetrics:
    """Compute exact float64 parity metrics for a single step's dense logit vector."""
    if np is not None:
        r = np.asarray(ref_vec, dtype=np.float64).ravel()
        c = np.asarray(cand_vec, dtype=np.float64).ravel()
        if r.shape != c.shape:
            raise ValueError(f"step {step}: logit shape mismatch ref={r.shape} vs cand={c.shape}")
        if r.size == 0:
            raise ValueError(f"step {step}: empty logit vector")

        nf_r = int(np.count_nonzero(~np.isfinite(r)))
        nf_c = int(np.count_nonzero(~np.isfinite(c)))
        if nf_r > 0 or nf_c > 0:
            return StepLogitMetrics(
                step=step,
                ref_top1=-1,
                cand_top1=-1,
                top1_match=False,
                cosine_sim=float("nan"),
                max_abs_diff=float("inf"),
                max_abs_idx=-1,
                mean_abs_diff=float("inf"),
                rmse=float("inf"),
                rel_l2=float("inf"),
                top5_overlap=0.0,
                kl_div=float("inf"),
                nonfinite_ref=nf_r,
                nonfinite_cand=nf_c,
            )

        ref_top1 = int(np.argmax(r))
        cand_top1 = int(np.argmax(c))
        diff = np.abs(r - c)
        max_abs_idx = int(np.argmax(diff))
        max_abs = float(diff[max_abs_idx])
        mean_abs = float(np.mean(diff))
        l2_diff = float(np.linalg.norm(r - c))
        rmse = l2_diff / math.sqrt(float(r.size))
        r_norm = float(np.linalg.norm(r))
        c_norm = float(np.linalg.norm(c))
        rel_l2 = l2_diff / (r_norm + 1e-30)
        if r_norm == 0.0 and c_norm == 0.0:
            cos = 1.0
        elif r_norm == 0.0 or c_norm == 0.0:
            cos = 0.0
        else:
            cos = float(np.dot(r, c) / (r_norm * c_norm))
            cos = max(-1.0, min(1.0, cos))

        k = min(5, r.size)
        if k == r.size:
            r_top5 = set(int(i) for i in range(k))
            c_top5 = set(int(i) for i in range(k))
        else:
            r_top5 = set(int(i) for i in np.argpartition(r, -k)[-k:].tolist())
            c_top5 = set(int(i) for i in np.argpartition(c, -k)[-k:].tolist())
        top5_overlap = len(r_top5 & c_top5) / float(k)

        # Stable forward KL(P_ref || P_cand)
        r_shift = r - float(np.max(r))
        c_shift = c - float(np.max(c))
        r_lse = math.log(float(np.sum(np.exp(r_shift))))
        c_lse = math.log(float(np.sum(np.exp(c_shift))))
        log_pr = r_shift - r_lse
        log_pc = c_shift - c_lse
        pr = np.exp(log_pr)
        kl = float(np.sum(pr * (log_pr - log_pc)))
        if kl < 0.0 and kl > -1e-12:
            kl = 0.0

        return StepLogitMetrics(
            step=step,
            ref_top1=ref_top1,
            cand_top1=cand_top1,
            top1_match=(ref_top1 == cand_top1),
            cosine_sim=cos,
            max_abs_diff=max_abs,
            max_abs_idx=max_abs_idx,
            mean_abs_diff=mean_abs,
            rmse=rmse,
            rel_l2=rel_l2,
            top5_overlap=top5_overlap,
            kl_div=kl,
            nonfinite_ref=0,
            nonfinite_cand=0,
        )

    # Pure-Python fallback (zero third-party dependencies)
    r = _to_float_list(ref_vec)
    c = _to_float_list(cand_vec)
    if len(r) != len(c):
        raise ValueError(f"step {step}: logit length mismatch ref={len(r)} vs cand={len(c)}")
    n = len(r)
    if n == 0:
        raise ValueError(f"step {step}: empty logit vector")

    nf_r = sum(1 for x in r if not math.isfinite(x))
    nf_c = sum(1 for x in c if not math.isfinite(x))
    if nf_r > 0 or nf_c > 0:
        return StepLogitMetrics(
            step=step,
            ref_top1=-1,
            cand_top1=-1,
            top1_match=False,
            cosine_sim=float("nan"),
            max_abs_diff=float("inf"),
            max_abs_idx=-1,
            mean_abs_diff=float("inf"),
            rmse=float("inf"),
            rel_l2=float("inf"),
            top5_overlap=0.0,
            kl_div=float("inf"),
            nonfinite_ref=nf_r,
            nonfinite_cand=nf_c,
        )

    ref_top1 = 0
    cand_top1 = 0
    r_max = r[0]
    c_max = c[0]
    dot = 0.0
    r_sq = 0.0
    c_sq = 0.0
    diff_sq = 0.0
    sum_abs = 0.0
    max_abs = -1.0
    max_abs_idx = 0

    for i in range(n):
        rv = r[i]
        cv = c[i]
        if rv > r_max:
            r_max = rv
            ref_top1 = i
        if cv > c_max:
            c_max = cv
            cand_top1 = i
        dot += rv * cv
        r_sq += rv * rv
        c_sq += cv * cv
        d = abs(rv - cv)
        sum_abs += d
        diff_sq += d * d
        if d > max_abs:
            max_abs = d
            max_abs_idx = i

    r_norm = math.sqrt(r_sq)
    c_norm = math.sqrt(c_sq)
    l2_diff = math.sqrt(diff_sq)
    rmse = math.sqrt(diff_sq / n)
    rel_l2 = l2_diff / (r_norm + 1e-30)
    if r_norm == 0.0 and c_norm == 0.0:
        cos = 1.0
    elif r_norm == 0.0 or c_norm == 0.0:
        cos = 0.0
    else:
        cos = max(-1.0, min(1.0, dot / (r_norm * c_norm)))

    k = min(5, n)
    r_top5 = set(sorted(range(n), key=lambda i: (-r[i], i))[:k])
    c_top5 = set(sorted(range(n), key=lambda i: (-c[i], i))[:k])
    top5_overlap = len(r_top5 & c_top5) / float(k)

    r_exp = [math.exp(x - r_max) for x in r]
    c_exp = [math.exp(x - c_max) for x in c]
    r_lse = math.log(sum(r_exp))
    c_lse = math.log(sum(c_exp))
    kl = 0.0
    for i in range(n):
        log_pr = (r[i] - r_max) - r_lse
        log_pc = (c[i] - c_max) - c_lse
        kl += math.exp(log_pr) * (log_pr - log_pc)
    if kl < 0.0 and kl > -1e-12:
        kl = 0.0

    return StepLogitMetrics(
        step=step,
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        top1_match=(ref_top1 == cand_top1),
        cosine_sim=cos,
        max_abs_diff=max_abs,
        max_abs_idx=max_abs_idx,
        mean_abs_diff=sum_abs / n,
        rmse=rmse,
        rel_l2=rel_l2,
        top5_overlap=top5_overlap,
        kl_div=kl,
        nonfinite_ref=0,
        nonfinite_cand=0,
    )


def compare_sparse_topk_step(
    ref_topk: Sequence[Tuple[int, float]],
    cand_topk: Sequence[Tuple[int, float]],
    step: int = 0,
) -> StepLogitMetrics:
    """Compare sparse top-K (token_id, logit) lists (e.g. LGR1 / llama-server n_probs)."""
    if not ref_topk or not cand_topk:
        raise ValueError(f"step {step}: empty sparse top-K record")

    ref_sorted = sorted(ref_topk, key=lambda kv: (-kv[1], kv[0]))
    cand_sorted = sorted(cand_topk, key=lambda kv: (-kv[1], kv[0]))
    ref_map = {int(tid): float(val) for tid, val in ref_sorted}
    cand_map = {int(tid): float(val) for tid, val in cand_sorted}

    nf_r = sum(1 for v in ref_map.values() if not math.isfinite(v))
    nf_c = sum(1 for v in cand_map.values() if not math.isfinite(v))
    if nf_r > 0 or nf_c > 0:
        return StepLogitMetrics(
            step=step,
            ref_top1=-1,
            cand_top1=-1,
            top1_match=False,
            cosine_sim=float("nan"),
            max_abs_diff=float("inf"),
            max_abs_idx=-1,
            mean_abs_diff=float("inf"),
            rmse=float("inf"),
            rel_l2=float("inf"),
            top5_overlap=0.0,
            kl_div=float("inf"),
            nonfinite_ref=nf_r,
            nonfinite_cand=nf_c,
        )

    shared_ids = sorted(set(ref_map.keys()) & set(cand_map.keys()))
    ref_top1 = int(ref_sorted[0][0])
    cand_top1 = int(cand_sorted[0][0])
    k5 = min(5, len(ref_sorted), len(cand_sorted))
    r_top5 = {int(tid) for tid, _ in ref_sorted[:k5]}
    c_top5 = {int(tid) for tid, _ in cand_sorted[:k5]}
    top5_overlap = len(r_top5 & c_top5) / float(k5)

    if not shared_ids:
        return StepLogitMetrics(
            step=step,
            ref_top1=ref_top1,
            cand_top1=cand_top1,
            top1_match=(ref_top1 == cand_top1),
            cosine_sim=0.0,
            max_abs_diff=float("inf"),
            max_abs_idx=-1,
            mean_abs_diff=float("inf"),
            rmse=float("inf"),
            rel_l2=float("inf"),
            top5_overlap=top5_overlap,
            kl_div=float("inf"),
        )

    r_shared = [ref_map[tid] for tid in shared_ids]
    c_shared = [cand_map[tid] for tid in shared_ids]
    dense_m = compare_logits_step(r_shared, c_shared, step=step)
    max_abs_token_id = shared_ids[dense_m.max_abs_idx] if dense_m.max_abs_idx >= 0 else -1
    return StepLogitMetrics(
        step=step,
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        top1_match=(ref_top1 == cand_top1),
        cosine_sim=dense_m.cosine_sim,
        max_abs_diff=dense_m.max_abs_diff,
        max_abs_idx=max_abs_token_id,
        mean_abs_diff=dense_m.mean_abs_diff,
        rmse=dense_m.rmse,
        rel_l2=dense_m.rel_l2,
        top5_overlap=top5_overlap,
        kl_div=dense_m.kl_div,
        nonfinite_ref=0,
        nonfinite_cand=0,
    )


def compare_token_sequences(ref_tokens: Sequence[int], cand_tokens: Sequence[int]) -> TokenComparison:
    """Compare two greedy token ID sequences."""
    r = [int(t) for t in ref_tokens]
    c = [int(t) for t in cand_tokens]
    n_ref = len(r)
    n_cand = len(c)
    n_cmp = min(n_ref, n_cand)
    n_max = max(n_ref, n_cand)

    n_matched = 0
    prefix_len = 0
    in_prefix = True
    first_div_idx: Optional[int] = None
    first_div_pair: Optional[Tuple[int, int]] = None

    for i in range(n_cmp):
        if r[i] == c[i]:
            n_matched += 1
            if in_prefix:
                prefix_len += 1
        else:
            if in_prefix:
                in_prefix = False
                first_div_idx = i
                first_div_pair = (r[i], c[i])

    if first_div_idx is None and n_ref != n_cand:
        first_div_idx = n_cmp
        first_div_pair = (r[n_cmp] if n_cmp < n_ref else -1, c[n_cmp] if n_cmp < n_cand else -1)

    agree = (n_matched / float(n_max)) if n_max > 0 else 1.0
    return TokenComparison(
        n_ref=n_ref,
        n_cand=n_cand,
        n_compared=n_cmp,
        n_matched=n_matched,
        token_agreement=agree,
        exact_match=(r == c),
        prefix_match_len=prefix_len,
        first_divergence_idx=first_div_idx,
        first_divergence_pair=first_div_pair,
    )


def evaluate_prompt_parity(
    prompt_id: str,
    category: str,
    thresholds: ParityThresholds,
    ref_tokens: Optional[Sequence[int]] = None,
    cand_tokens: Optional[Sequence[int]] = None,
    step_metrics: Optional[Sequence[StepLogitMetrics]] = None,
    ref_ms: Optional[float] = None,
    cand_ms: Optional[float] = None,
) -> PromptParityResult:
    """Aggregate token and per-step logit metrics into a pass/fail prompt parity result."""
    reasons: List[str] = []
    tok_cmp: Optional[TokenComparison] = None

    if ref_tokens is not None and cand_tokens is not None:
        tok_cmp = compare_token_sequences(ref_tokens, cand_tokens)
        if tok_cmp.token_agreement < thresholds.min_token_agree:
            reasons.append(
                f"token_agreement={tok_cmp.token_agreement:.4f} < {thresholds.min_token_agree:.4f} "
                f"(first_div={tok_cmp.first_divergence_idx}, pair={tok_cmp.first_divergence_pair})"
            )

    steps = list(step_metrics or [])
    if not steps:
        return PromptParityResult(
            prompt_id=prompt_id,
            category=category,
            passed=(len(reasons) == 0),
            reasons=reasons,
            tokens=tok_cmp,
            n_logit_steps=0,
            ref_ms=ref_ms,
            cand_ms=cand_ms,
        )

    nonfinite = sum(m.nonfinite_ref + m.nonfinite_cand for m in steps)
    top1_agree = sum(1 for m in steps if m.top1_match) / float(len(steps))
    finite_cos = [m.cosine_sim for m in steps if math.isfinite(m.cosine_sim)]
    min_cos = min(finite_cos) if finite_cos else float("nan")
    mean_cos = (sum(finite_cos) / len(finite_cos)) if finite_cos else float("nan")
    max_abs = max(m.max_abs_diff for m in steps)
    mean_abs = sum(m.mean_abs_diff for m in steps) / float(len(steps))
    max_rel_l2 = max(m.rel_l2 for m in steps)
    mean_top5 = sum(m.top5_overlap for m in steps) / float(len(steps))
    max_kl = max(m.kl_div for m in steps)

    if thresholds.require_zero_nan and nonfinite > 0:
        reasons.append(f"nonfinite_logits={nonfinite}")
    if top1_agree < thresholds.min_top1_agree:
        reasons.append(f"top1_agree={top1_agree:.4f} < {thresholds.min_top1_agree:.4f}")
    if not math.isfinite(min_cos) or min_cos < thresholds.min_cosine:
        reasons.append(f"min_cosine={min_cos:.6f} < {thresholds.min_cosine:.6f}")
    if not math.isfinite(max_abs) or max_abs > thresholds.max_abs_diff:
        reasons.append(f"max_abs_diff={max_abs:.5f} > {thresholds.max_abs_diff:.5f}")

    return PromptParityResult(
        prompt_id=prompt_id,
        category=category,
        passed=(len(reasons) == 0),
        reasons=reasons,
        tokens=tok_cmp,
        n_logit_steps=len(steps),
        top1_agreement=top1_agree,
        min_cosine_sim=min_cos,
        mean_cosine_sim=mean_cos,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_rel_l2=max_rel_l2,
        mean_top5_overlap=mean_top5,
        max_kl_div=max_kl,
        nonfinite_count=nonfinite,
        ref_ms=ref_ms,
        cand_ms=cand_ms,
    )


# ---------------------------------------------------------------------------
# Logit & Token Dump File I/O (.f32/.bin, .npy, .lgr LGR1, .json/.jsonl)
# ---------------------------------------------------------------------------

@dataclass
class DumpPayload:
    kind: str  # "dense", "sparse_topk", "tokens_only"
    tokens: Optional[List[int]] = None
    dense_logits: Optional[List[Any]] = None  # list of 1D float arrays/lists, one per step
    sparse_topk: Optional[List[List[Tuple[int, float]]]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def _read_lgr1(path: Path) -> DumpPayload:
    """Read binary LGR1 top-K logit record file (compatible with sfnx / fnx_run)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"LGR1":
            raise ValueError(f"{path}: invalid LGR1 magic {magic!r}")
        k, np_len = struct.unpack("<Ii", f.read(8))
        prompt_toks = list(struct.unpack(f"<{np_len}i", f.read(4 * np_len))) if np_len > 0 else []
        n_steps = struct.unpack("<i", f.read(4))[0]
        taken: List[int] = []
        sparse: List[List[Tuple[int, float]]] = []
        for _ in range(n_steps):
            tok, _lse = struct.unpack("<if", f.read(8))
            taken.append(int(tok))
            entries: List[Tuple[int, float]] = []
            for _ in range(k):
                tid, val = struct.unpack("<if", f.read(8))
                entries.append((int(tid), float(val)))
            sparse.append(entries)
    return DumpPayload(
        kind="sparse_topk",
        tokens=taken,
        sparse_topk=sparse,
        meta={"format": "LGR1", "k": k, "prompt_tokens": prompt_toks},
    )


def write_lgr1(
    path: Path,
    prompt_tokens: Sequence[int],
    taken_tokens: Sequence[int],
    sparse_steps: Sequence[Sequence[Tuple[int, float]]],
) -> None:
    """Write binary LGR1 top-K logit file."""
    if not sparse_steps:
        raise ValueError("write_lgr1: sparse_steps must be non-empty")
    k = len(sparse_steps[0])
    with open(path, "wb") as f:
        f.write(b"LGR1")
        f.write(struct.pack("<Ii", k, len(prompt_tokens)))
        if prompt_tokens:
            f.write(struct.pack(f"<{len(prompt_tokens)}i", *[int(t) for t in prompt_tokens]))
        f.write(struct.pack("<i", len(sparse_steps)))
        for tok, entries in zip(taken_tokens, sparse_steps):
            if len(entries) != k:
                raise ValueError(f"write_lgr1: inconsistent K ({len(entries)} != {k})")
            mx = max(v for _, v in entries)
            lse = mx + math.log(sum(math.exp(v - mx) for _, v in entries))
            f.write(struct.pack("<if", int(tok), float(lse)))
            for tid, val in entries:
                f.write(struct.pack("<if", int(tid), float(val)))


def _read_npy_fallback(path: Path) -> List[List[float]]:
    """Minimal NumPy .npy v1.0/v2.0 reader for float32/float64 C-order arrays."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: invalid .npy magic")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            hlen = struct.unpack("<H", f.read(2))[0]
        elif major in (2, 3):
            hlen = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported .npy version {major}.{minor}")
        header = f.read(hlen).decode("latin1")
        m_descr = re.search(r"'descr'\s*:\s*'([^']+)'", header)
        m_shape = re.search(r"'shape'\s*:\s*\(([^)]*)\)", header)
        if not m_descr or not m_shape:
            raise ValueError(f"{path}: malformed .npy header: {header!r}")
        descr = m_descr.group(1)
        shape = tuple(int(x.strip()) for x in m_shape.group(1).split(",") if x.strip())
        raw = f.read()
    typecode = "f" if descr in ("<f4", "f4") else ("d" if descr in ("<f8", "f8") else None)
    if typecode is None:
        raise ValueError(f"{path}: unsupported .npy dtype {descr} (expected <f4 or <f8)")
    arr = array.array(typecode)
    arr.frombytes(raw)
    if len(shape) == 1:
        return [list(arr)]
    if len(shape) == 2:
        rows, cols = shape
        return [list(arr[i * cols : (i + 1) * cols]) for i in range(rows)]
    raise ValueError(f"{path}: expected 1D or 2D array, got shape {shape}")


def load_logits_file(path: Path, vocab_size: int = DEFAULT_VOCAB_UNPAD) -> DumpPayload:
    """Load dense logits, sparse top-K logits, or token dumps from .f32/.bin/.npy/.lgr/.json/.txt."""
    suf = path.suffix.lower()
    if suf == ".txt":
        raw_txt = path.read_text(encoding="utf-8").strip()
        toks = [int(x) for x in re.findall(r"-?\d+", raw_txt)]
        return DumpPayload(kind="tokens_only", tokens=toks, meta={"format": "csv_tokens"})

    if suf == ".lgr":
        return _read_lgr1(path)

    if suf == ".npy":
        if np is not None:
            arr = np.load(str(path), allow_pickle=False)
            if arr.ndim == 1:
                rows = [arr.astype(np.float64)]
            elif arr.ndim == 2:
                rows = [arr[i].astype(np.float64) for i in range(arr.shape[0])]
            else:
                raise ValueError(f"{path}: expected 1D or 2D .npy, got ndim={arr.ndim}")
        else:
            rows = _read_npy_fallback(path)
        return DumpPayload(kind="dense", dense_logits=rows, meta={"format": "npy"})

    if suf in (".f32", ".bin"):
        raw = path.read_bytes()
        if len(raw) % 4 != 0:
            raise ValueError(f"{path}: byte length {len(raw)} not divisible by 4")
        n_floats = len(raw) // 4
        if vocab_size <= 0 or n_floats % vocab_size != 0:
            raise ValueError(
                f"{path}: {n_floats} float32 values not divisible by vocab_size={vocab_size}"
            )
        n_steps = n_floats // vocab_size
        if np is not None:
            arr = np.frombuffer(raw, dtype="<f4").reshape(n_steps, vocab_size)
            rows = [arr[i] for i in range(n_steps)]
        else:
            vals = array.array("f")
            vals.frombytes(raw)
            rows = [list(vals[i * vocab_size : (i + 1) * vocab_size]) for i in range(n_steps)]
        return DumpPayload(kind="dense", dense_logits=rows, meta={"format": "f32", "vocab": vocab_size})

    if suf in (".json", ".jsonl"):
        text = path.read_text(encoding="utf-8").strip()
        if suf == ".jsonl" and "\n" in text:
            recs = [json.loads(line) for line in text.splitlines() if line.strip()]
            data: Dict[str, Any] = {"steps": recs}
        else:
            data = json.loads(text)

        tokens = data.get("tokens")
        if tokens is not None:
            tokens = [int(t) for t in tokens]

        if "logits" in data and data["logits"] is not None:
            lg = data["logits"]
            if lg and isinstance(lg[0], (int, float)):
                lg = [lg]
            return DumpPayload(kind="dense", tokens=tokens, dense_logits=lg, meta={"format": "json"})

        if "steps" in data and data["steps"]:
            sparse_list: List[List[Tuple[int, float]]] = []
            inferred_tokens: List[int] = []
            for st in data["steps"]:
                if "token" in st:
                    inferred_tokens.append(int(st["token"]))
                elif "top1" in st:
                    inferred_tokens.append(int(st["top1"]))
                if "topk" in st:
                    sparse_list.append([(int(p[0]), float(p[1])) for p in st["topk"]])
            if sparse_list:
                return DumpPayload(
                    kind="sparse_topk",
                    tokens=tokens if tokens is not None else (inferred_tokens or None),
                    sparse_topk=sparse_list,
                    meta={"format": "json_sparse"},
                )

        if tokens is not None:
            return DumpPayload(kind="tokens_only", tokens=tokens, meta={"format": "json_tokens"})
        raise ValueError(f"{path}: JSON contains neither 'logits', 'steps', nor 'tokens'")

    raise ValueError(f"{path}: unsupported dump extension '{suf}' (use .f32, .bin, .npy, .lgr, .json)")


def compare_dump_payloads(
    ref: DumpPayload,
    cand: DumpPayload,
    prompt_id: str,
    category: str,
    thresholds: ParityThresholds,
) -> PromptParityResult:
    """Compare two loaded DumpPayloads (dense, sparse top-K, or tokens-only)."""
    step_metrics: List[StepLogitMetrics] = []
    ref_toks = ref.tokens
    cand_toks = cand.tokens

    if ref.kind == "dense" and cand.kind == "dense":
        assert ref.dense_logits is not None and cand.dense_logits is not None
        n_steps = min(len(ref.dense_logits), len(cand.dense_logits))
        for i in range(n_steps):
            step_metrics.append(compare_logits_step(ref.dense_logits[i], cand.dense_logits[i], step=i))
        if ref_toks is None:
            ref_toks = [m.ref_top1 for m in step_metrics]
        if cand_toks is None:
            cand_toks = [m.cand_top1 for m in step_metrics]
    elif ref.kind == "sparse_topk" and cand.kind == "sparse_topk":
        assert ref.sparse_topk is not None and cand.sparse_topk is not None
        n_steps = min(len(ref.sparse_topk), len(cand.sparse_topk))
        for i in range(n_steps):
            step_metrics.append(compare_sparse_topk_step(ref.sparse_topk[i], cand.sparse_topk[i], step=i))
        if ref_toks is None:
            ref_toks = [m.ref_top1 for m in step_metrics]
        if cand_toks is None:
            cand_toks = [m.cand_top1 for m in step_metrics]
    elif ref.kind == "dense" and cand.kind == "sparse_topk":
        assert ref.dense_logits is not None and cand.sparse_topk is not None
        n_steps = min(len(ref.dense_logits), len(cand.sparse_topk))
        for i in range(n_steps):
            r_vec = _to_float_list(ref.dense_logits[i])
            k = len(cand.sparse_topk[i])
            top_idx = sorted(range(len(r_vec)), key=lambda idx: (-r_vec[idx], idx))[:k]
            r_sparse = [(idx, r_vec[idx]) for idx in top_idx]
            step_metrics.append(compare_sparse_topk_step(r_sparse, cand.sparse_topk[i], step=i))
    elif ref.kind == "sparse_topk" and cand.kind == "dense":
        assert ref.sparse_topk is not None and cand.dense_logits is not None
        n_steps = min(len(ref.sparse_topk), len(cand.dense_logits))
        for i in range(n_steps):
            c_vec = _to_float_list(cand.dense_logits[i])
            k = len(ref.sparse_topk[i])
            top_idx = sorted(range(len(c_vec)), key=lambda idx: (-c_vec[idx], idx))[:k]
            c_sparse = [(idx, c_vec[idx]) for idx in top_idx]
            step_metrics.append(compare_sparse_topk_step(ref.sparse_topk[i], c_sparse, step=i))
    elif ref.kind == "tokens_only" or cand.kind == "tokens_only":
        pass
    else:
        raise ValueError(f"incompatible payload kinds: ref={ref.kind}, cand={cand.kind}")

    return evaluate_prompt_parity(
        prompt_id=prompt_id,
        category=category,
        thresholds=thresholds,
        ref_tokens=ref_toks,
        cand_tokens=cand_toks,
        step_metrics=step_metrics,
    )


# ---------------------------------------------------------------------------
# Prompt Suite Loader
# ---------------------------------------------------------------------------

def load_prompt_suite(
    path: Path = DEFAULT_PROMPTS_PATH,
    quick: bool = False,
    prompt_ids: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    prompts = list(data.get("prompts", []))
    if not prompts:
        raise ValueError(f"{path}: no prompts found")

    if quick:
        quick_set = set(data.get("quick_ids", []))
        if quick_set:
            prompts = [p for p in prompts if p["id"] in quick_set]
        else:
            prompts = [p for p in prompts if p.get("quick")]

    if prompt_ids:
        wanted = set(prompt_ids)
        prompts = [p for p in prompts if p["id"] in wanted]

    if limit is not None and limit > 0:
        prompts = prompts[:limit]

    return prompts


# ---------------------------------------------------------------------------
# Live GPU Safety Guard & Execution Backends
# ---------------------------------------------------------------------------

def is_tcp_port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def enforce_live_gpu_guard(allow_live_gpu: bool, llama_url: Optional[str] = None) -> None:
    if llama_url and f":{Q4R_GUARD_PORT}" in llama_url:
        raise RuntimeError(
            f"Refusing to target :{Q4R_GUARD_PORT} (reserved for live Q4R server). "
            "Use an isolated llama-server port scheduled by the Coordinator."
        )
    if not allow_live_gpu and is_tcp_port_open("127.0.0.1", Q4R_GUARD_PORT):
        raise RuntimeError(
            f"Live GPU server detected on 127.0.0.1:{Q4R_GUARD_PORT} (Q4R). "
            "Keep GPU tests off until Coordinator schedules an isolated GPU run, "
            "or pass --allow-live-gpu explicitly when GPUs are free."
        )


def resolve_llama_binary(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"specified --llama-bin not found: {p}")
        return p
    for name in ("llama-completion", "llama-cli", "llama-perplexity"):
        cand = DEFAULT_LLAMA_BIN_DIR / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_llama_server_greedy(
    base_url: str,
    prompt_text: str,
    max_tokens: int,
    n_probs: int = 64,
    seed: int = 0,
) -> Tuple[DumpPayload, float]:
    """Query an isolated llama-server /completion endpoint with greedy temp=0 and top-K logprobs."""
    t0 = time.perf_counter()
    url = base_url.rstrip("/") + "/completion"
    resp = _http_post_json(
        url,
        {
            "prompt": prompt_text,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "seed": seed,
            "n_probs": n_probs,
            "cache_prompt": False,
        },
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    probs_steps = resp.get("completion_probabilities") or []
    tokens: List[int] = []
    sparse_steps: List[List[Tuple[int, float]]] = []
    for st in probs_steps:
        tid = st.get("id")
        if tid is not None:
            tokens.append(int(tid))
        top_list = st.get("top_logprobs") or st.get("probs") or []
        entries: List[Tuple[int, float]] = []
        for item in top_list:
            if "id" in item:
                val = item.get("logprob")
                if val is None and "prob" in item:
                    val = math.log(max(float(item["prob"]), 1e-38))
                if val is not None:
                    entries.append((int(item["id"]), float(val)))
        if entries:
            sparse_steps.append(entries)

    if sparse_steps:
        return (
            DumpPayload(
                kind="sparse_topk",
                tokens=tokens or None,
                sparse_topk=sparse_steps,
                meta={"backend": "llama-server", "content": resp.get("content", "")},
            ),
            elapsed_ms,
        )
    return (
        DumpPayload(
            kind="tokens_only",
            tokens=tokens,
            meta={"backend": "llama-server", "content": resp.get("content", "")},
        ),
        elapsed_ms,
    )


def run_llama_cli_greedy(
    llama_bin: Path,
    model_path: Path,
    prompt_text: str,
    max_tokens: int,
    ctx_size: int = 4096,
    ngl: int = 999,
    seed: int = 0,
    extra_args: Optional[Sequence[str]] = None,
) -> Tuple[DumpPayload, float]:
    """Run llama-completion / llama-cli with deterministic greedy sampling."""
    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "-p", prompt_text,
        "-n", str(max_tokens),
        "-c", str(ctx_size),
        "-ngl", str(ngl),
        "--temp", "0",
        "--top-k", "1",
        "--top-p", "1",
        "--repeat-penalty", "1.0",
        "--seed", str(seed),
        "--no-display-prompt",
    ]
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"{llama_bin.name} exited with code {proc.returncode}:\n{proc.stderr[-1000:]}"
        )

    # Parse token IDs if emitted, or keep text for GGUF re-tokenization
    out_text = proc.stdout
    tok_match = re.search(r"TOKENS:\s*([0-9,\s]+)", out_text)
    if tok_match:
        toks = [int(x) for x in re.findall(r"\d+", tok_match.group(1))]
        return DumpPayload(kind="tokens_only", tokens=toks, meta={"backend": llama_bin.name, "text": out_text}), elapsed_ms
    return DumpPayload(kind="tokens_only", tokens=None, meta={"backend": llama_bin.name, "text": out_text}), elapsed_ms


def _load_gguf_tokenizer(model_path: Path) -> Any:
    """Optionally load front/tokenizer_inkling.py for pure-Python GGUF tokenization."""
    front_dir = REPO_ROOT / "front"
    if (front_dir / "tokenizer_inkling.py").is_file():
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from front.tokenizer_inkling import InklingTokenizer  # type: ignore
        return InklingTokenizer(str(model_path))
    return None


def run_ink_run_greedy(
    ink_bin: Path,
    model_path: Path,
    prompt_tokens: Sequence[int],
    max_tokens: int,
    dump_logits_path: Optional[Path] = None,
    dump_tokens_path: Optional[Path] = None,
    ctx_size: int = 4096,
    vocab_size: int = DEFAULT_VOCAB_UNPAD,
    extra_args: Optional[Sequence[str]] = None,
) -> Tuple[DumpPayload, float]:
    """Run bin/ink_run in deterministic greedy mode, collecting generated token IDs and logits.

    Matches exact CLI of tools/ink_run.cpp:
      ink_run --model <gguf> --tokens <csv> --gen <N> --max-ctx <C>
              --dump-logits <file.bin> --dump-tokens <file.txt>
    """
    if not ink_bin.is_file():
        raise FileNotFoundError(f"bin/ink_run not found at {ink_bin} (compile with `make cli` first)")

    tok_csv = ",".join(str(int(t)) for t in prompt_tokens)
    cmd = [
        str(ink_bin),
        "--model", str(model_path),
        "--tokens", tok_csv,
        "--gen", str(max_tokens),
        "--max-ctx", str(ctx_size),
    ]
    if dump_logits_path is not None:
        cmd.extend(["--dump-logits", str(dump_logits_path)])
    if dump_tokens_path is not None:
        cmd.extend(["--dump-tokens", str(dump_tokens_path)])
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"{ink_bin.name} exited with code {proc.returncode}:\n{proc.stderr[-1000:]}"
        )

    gen_tokens: Optional[List[int]] = None
    if dump_tokens_path is not None and dump_tokens_path.is_file():
        raw_toks = dump_tokens_path.read_text(encoding="utf-8").strip()
        if raw_toks:
            gen_tokens = [int(x) for x in re.findall(r"-?\d+", raw_toks)]

    if gen_tokens is None:
        for line in reversed(proc.stdout.splitlines()):
            s = line.strip()
            if not s:
                continue
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if "tokens" in obj and isinstance(obj["tokens"], list):
                        gen_tokens = [int(x) for x in obj["tokens"]]
                        break
                except json.JSONDecodeError:
                    pass
            m = re.search(r"(?:TOKENS|GEN_TOKENS)\s*[:=]\s*\[?([0-9,\s]+)\]?", s)
            if m:
                gen_tokens = [int(x) for x in re.findall(r"\d+", m.group(1))]
                break

    if dump_logits_path is not None and dump_logits_path.is_file() and dump_logits_path.stat().st_size > 0:
        payload = load_logits_file(dump_logits_path, vocab_size=vocab_size)
        if gen_tokens is not None:
            payload.tokens = gen_tokens
        payload.meta["backend"] = "ink_run"
        return payload, elapsed_ms

    return DumpPayload(kind="tokens_only", tokens=gen_tokens or [], meta={"backend": "ink_run"}), elapsed_ms


# ---------------------------------------------------------------------------
# Summary & Reporting
# ---------------------------------------------------------------------------

def summarize_suite(results: Sequence[PromptParityResult]) -> Dict[str, Any]:
    n_total = len(results)
    n_passed = sum(1 for r in results if r.passed)
    tok_agrees = [r.tokens.token_agreement for r in results if r.tokens is not None]
    tok_exact = [1.0 if r.tokens.exact_match else 0.0 for r in results if r.tokens is not None]
    top1s = [r.top1_agreement for r in results if r.top1_agreement is not None]
    cos_means = [r.mean_cosine_sim for r in results if r.mean_cosine_sim is not None and math.isfinite(r.mean_cosine_sim)]
    cos_mins = [r.min_cosine_sim for r in results if r.min_cosine_sim is not None and math.isfinite(r.min_cosine_sim)]
    max_diffs = [r.max_abs_diff for r in results if r.max_abs_diff is not None and math.isfinite(r.max_abs_diff)]
    total_nonfinite = sum(r.nonfinite_count for r in results)

    return {
        "n_prompts": n_total,
        "n_passed": n_passed,
        "n_failed": n_total - n_passed,
        "all_passed": (n_total > 0 and n_passed == n_total),
        "mean_token_agreement": (sum(tok_agrees) / len(tok_agrees)) if tok_agrees else None,
        "exact_token_match_rate": (sum(tok_exact) / len(tok_exact)) if tok_exact else None,
        "mean_top1_agreement": (sum(top1s) / len(top1s)) if top1s else None,
        "mean_cosine_sim": (sum(cos_means) / len(cos_means)) if cos_means else None,
        "worst_cosine_sim": min(cos_mins) if cos_mins else None,
        "worst_max_abs_diff": max(max_diffs) if max_diffs else None,
        "total_nonfinite": total_nonfinite,
    }


def print_report(results: Sequence[PromptParityResult], summary: Dict[str, Any]) -> None:
    print("========================================================================================")
    print("  sfnx-inkling2-pascal Parity Report (bin/ink_run vs llama.cpp)")
    print("========================================================================================")
    print(f"{'ID':5s} {'Category':14s} {'Status':6s} {'TokAgree':9s} {'Top1':8s} {'MinCos':10s} {'MaxAbs':10s} {'Notes'}")
    print("-" * 88)
    for r in results:
        st = "PASS" if r.passed else "FAIL"
        tok_s = f"{r.tokens.token_agreement*100:6.2f}%" if r.tokens is not None else "    n/a"
        t1_s = f"{r.top1_agreement*100:6.2f}%" if r.top1_agreement is not None else "   n/a"
        cos_s = f"{r.min_cosine_sim:9.6f}" if r.min_cosine_sim is not None else "      n/a"
        mad_s = f"{r.max_abs_diff:9.5f}" if r.max_abs_diff is not None else "      n/a"
        notes = "; ".join(r.reasons) if r.reasons else (
            f"exact({r.tokens.n_compared} tok)" if (r.tokens and r.tokens.exact_match) else "ok"
        )
        print(f"{r.prompt_id:5s} {r.category:14s} {st:6s} {tok_s:>9s} {t1_s:>8s} {cos_s:>10s} {mad_s:>10s} {notes}")
    print("-" * 88)
    print(
        f"SUMMARY: {summary['n_passed']}/{summary['n_prompts']} PASSED | "
        f"top1={_fmt_pct(summary['mean_top1_agreement'])} | "
        f"min_cos={_fmt_f(summary['worst_cosine_sim'], 6)} | "
        f"worst_max_abs={_fmt_f(summary['worst_max_abs_diff'], 5)} | "
        f"nonfinite={summary['total_nonfinite']}"
    )
    print("========================================================================================")


def _fmt_pct(v: Optional[float]) -> str:
    return f"{v*100:.2f}%" if v is not None else "n/a"


def _fmt_f(v: Optional[float], prec: int) -> str:
    return f"{v:.{prec}f}" if (v is not None and math.isfinite(v)) else "n/a"


# ---------------------------------------------------------------------------
# Comprehensive Offline Self-Test (ZERO GPU touch)
# ---------------------------------------------------------------------------

def _gen_synthetic_logits(rng: random.Random, n_steps: int, vocab: int) -> List[List[float]]:
    """Generate deterministic realistic softcapped logits in [-15, +24] with clear argmax peaks."""
    rows: List[List[float]] = []
    for s in range(n_steps):
        row = [rng.gauss(0.0, 2.5) for _ in range(vocab)]
        peak = (s * 997 + 42) % vocab
        runner = (peak + 17) % vocab
        row[peak] = 18.5 + 0.1 * s
        row[runner] = 16.0 + 0.05 * s
        rows.append(row)
    return rows


def run_self_test(prompts_path: Path = DEFAULT_PROMPTS_PATH) -> int:
    print("========================================================================================")
    print("  tools/ink_parity_cmp.py --self-test (Offline Synthetic Logits, ZERO GPU calls)")
    print(f"  NumPy backend: {'enabled (' + np.__version__ + ')' if np is not None else 'pure-Python stdlib fallback'}")
    print("========================================================================================")

    rng = random.Random(20261214)
    thresholds = ParityThresholds(
        min_top1_agree=0.98,
        min_cosine=0.9990,
        max_abs_diff=0.15,
        min_token_agree=0.98,
    )
    checks: List[Tuple[str, bool, str]] = []

    # 1. Dataset integrity (50-prompt full suite + 5-prompt --quick subset)
    full_suite = load_prompt_suite(prompts_path, quick=False)
    quick_suite = load_prompt_suite(prompts_path, quick=True)
    ids = [p["id"] for p in full_suite]
    ds_ok = (
        len(full_suite) == 50
        and len(set(ids)) == 50
        and len(quick_suite) == 5
        and all(isinstance(p.get("prompt"), str) and len(p["prompt"]) > 10 for p in full_suite)
    )
    checks.append((
        "dataset_50_and_quick_5",
        ds_ok,
        f"full={len(full_suite)} unique={len(set(ids))} quick={len(quick_suite)} ({[p['id'] for p in quick_suite]})",
    ))

    # 2. Exact identity on full Inkling-2-Mini unpadded vocab (200,058)
    if np is not None:
        nrng = np.random.default_rng(20261214)
        v_full = nrng.normal(0.0, 2.5, size=(DEFAULT_VOCAB_UNPAD,)).astype(np.float32)
        v_full[12345] = 22.0
        m_full = compare_logits_step(v_full, v_full.copy(), step=0)
    else:
        v_small = _gen_synthetic_logits(rng, 1, 2048)[0]
        m_full = compare_logits_step(v_small, list(v_small), step=0)
    id_ok = (
        m_full.top1_match
        and abs(m_full.cosine_sim - 1.0) < 1e-12
        and m_full.max_abs_diff == 0.0
        and m_full.top5_overlap == 1.0
        and abs(m_full.kl_div) < 1e-12
    )
    checks.append((
        "exact_identity_full_vocab",
        id_ok,
        f"vocab={DEFAULT_VOCAB_UNPAD if np is not None else 2048} top1={m_full.ref_top1}=={m_full.cand_top1} "
        f"cos={m_full.cosine_sim:.8f} max_abs={m_full.max_abs_diff:.2e} kl={m_full.kl_div:.2e}",
    ))

    # 3. Realistic Pascal FP16/dp4a noise across 5-prompt --quick suite (8 steps/prompt, vocab=2048)
    vocab_sim = 2048
    n_steps_sim = 8
    quick_results: List[PromptParityResult] = []
    for p in quick_suite:
        ref_rows = _gen_synthetic_logits(rng, n_steps_sim, vocab_sim)
        cand_rows = [[v + rng.gauss(0.0, 1.5e-3) for v in row] for row in ref_rows]
        steps = [compare_logits_step(ref_rows[i], cand_rows[i], step=i) for i in range(n_steps_sim)]
        ref_toks = [m.ref_top1 for m in steps]
        cand_toks = [m.cand_top1 for m in steps]
        quick_results.append(
            evaluate_prompt_parity(p["id"], p["category"], thresholds, ref_toks, cand_toks, steps)
        )
    quick_sum = summarize_suite(quick_results)
    noise_ok = (
        quick_sum["all_passed"]
        and quick_sum["mean_top1_agreement"] == 1.0
        and quick_sum["worst_cosine_sim"] > 0.9999
        and quick_sum["worst_max_abs_diff"] < 0.03
    )
    checks.append((
        "pascal_noise_5prompt_pass",
        noise_ok,
        f"passed={quick_sum['n_passed']}/{quick_sum['n_prompts']} top1={quick_sum['mean_top1_agreement']*100:.1f}% "
        f"min_cos={quick_sum['worst_cosine_sim']:.6f} worst_max_abs={quick_sum['worst_max_abs_diff']:.5f}",
    ))

    # 4. Controlled regression detection: injected top-1 flip + +1.5 logit drift must FAIL
    ref_reg = _gen_synthetic_logits(rng, 6, 1024)
    cand_reg = [list(row) for row in ref_reg]
    # Flip argmax at step 2 by boosting runner-up by +4.0
    peak2 = (2 * 997 + 42) % 1024
    runner2 = (peak2 + 17) % 1024
    cand_reg[2][runner2] = cand_reg[2][peak2] + 1.75
    steps_reg = [compare_logits_step(ref_reg[i], cand_reg[i], step=i) for i in range(6)]
    res_reg = evaluate_prompt_parity(
        "SYN_REG",
        "synthetic",
        thresholds,
        [m.ref_top1 for m in steps_reg],
        [m.cand_top1 for m in steps_reg],
        steps_reg,
    )
    reg_ok = (
        not res_reg.passed
        and res_reg.tokens is not None
        and res_reg.tokens.first_divergence_idx == 2
        and res_reg.tokens.prefix_match_len == 2
        and res_reg.max_abs_diff is not None
        and res_reg.max_abs_diff >= 4.0
        and res_reg.top1_agreement is not None
        and abs(res_reg.top1_agreement - (5.0 / 6.0)) < 1e-9
    )
    checks.append((
        "divergence_and_drift_caught",
        reg_ok,
        f"passed={res_reg.passed} first_div={res_reg.tokens.first_divergence_idx if res_reg.tokens else None} "
        f"top1={res_reg.top1_agreement:.4f} max_abs={res_reg.max_abs_diff:.4f}",
    ))

    # 5. NaN / Inf hard failure detection
    ref_nan = _gen_synthetic_logits(rng, 2, 512)
    cand_nan = [list(row) for row in ref_nan]
    cand_nan[1][13] = float("nan")
    steps_nan = [compare_logits_step(ref_nan[i], cand_nan[i], step=i) for i in range(2)]
    res_nan = evaluate_prompt_parity("SYN_NAN", "synthetic", thresholds, step_metrics=steps_nan)
    nan_ok = (not res_nan.passed) and (res_nan.nonfinite_count == 1)
    checks.append((
        "nan_hard_fail_caught",
        nan_ok,
        f"passed={res_nan.passed} nonfinite={res_nan.nonfinite_count} reasons={res_nan.reasons}",
    ))

    # 6. File I/O round-trip (.f32, .npy, .lgr LGR1, .json)
    io_ok = True
    io_notes: List[str] = []
    with tempfile.TemporaryDirectory(prefix="ink_parity_selftest_") as td:
        tdir = Path(td)
        v_io = 256
        s_io = 4
        ref_io = _gen_synthetic_logits(rng, s_io, v_io)
        cand_io = [[v + 1e-4 for v in row] for row in ref_io]

        # .f32 round-trip
        p_rf32 = tdir / "ref.f32"
        p_cf32 = tdir / "cand.f32"
        arr_r = array.array("f", [v for row in ref_io for v in row])
        arr_c = array.array("f", [v for row in cand_io for v in row])
        p_rf32.write_bytes(arr_r.tobytes())
        p_cf32.write_bytes(arr_c.tobytes())
        r_f32 = compare_dump_payloads(
            load_logits_file(p_rf32, vocab_size=v_io),
            load_logits_file(p_cf32, vocab_size=v_io),
            "IO_F32", "io", thresholds,
        )
        io_ok = io_ok and r_f32.passed and (r_f32.n_logit_steps == s_io)
        io_notes.append(f"f32={r_f32.passed}")

        # .lgr LGR1 round-trip
        p_rlgr = tdir / "ref.lgr"
        p_clgr = tdir / "cand.lgr"
        r_sparse = [
            [(idx, row[idx]) for idx in sorted(range(v_io), key=lambda i: (-row[i], i))[:16]]
            for row in ref_io
        ]
        c_sparse = [
            [(idx, row[idx]) for idx in sorted(range(v_io), key=lambda i: (-row[i], i))[:16]]
            for row in cand_io
        ]
        taken = [sp[0][0] for sp in r_sparse]
        write_lgr1(p_rlgr, [1, 2, 3], taken, r_sparse)
        write_lgr1(p_clgr, [1, 2, 3], taken, c_sparse)
        r_lgr = compare_dump_payloads(
            load_logits_file(p_rlgr),
            load_logits_file(p_clgr),
            "IO_LGR1", "io", thresholds,
        )
        io_ok = io_ok and r_lgr.passed and (r_lgr.n_logit_steps == s_io)
        io_notes.append(f"lgr1={r_lgr.passed}")

        # .json round-trip
        p_rjson = tdir / "ref.json"
        p_cjson = tdir / "cand.json"
        p_rjson.write_text(json.dumps({"tokens": taken, "logits": ref_io}), encoding="utf-8")
        p_cjson.write_text(json.dumps({"tokens": taken, "logits": cand_io}), encoding="utf-8")
        r_js = compare_dump_payloads(
            load_logits_file(p_rjson),
            load_logits_file(p_cjson),
            "IO_JSON", "io", thresholds,
        )
        io_ok = io_ok and r_js.passed and (r_js.n_logit_steps == s_io)
        io_notes.append(f"json={r_js.passed}")

        # .txt CSV token dump round-trip (matches ink_run --dump-tokens)
        p_rtxt = tdir / "ref_tokens.txt"
        p_ctxt = tdir / "cand_tokens.txt"
        p_rtxt.write_text(",".join(str(t) for t in taken) + "\n", encoding="utf-8")
        p_ctxt.write_text(",".join(str(t) for t in taken) + "\n", encoding="utf-8")
        r_txt = compare_dump_payloads(
            load_logits_file(p_rtxt),
            load_logits_file(p_ctxt),
            "IO_TXT", "io", thresholds,
        )
        io_ok = io_ok and r_txt.passed and (r_txt.tokens is not None and r_txt.tokens.exact_match)
        io_notes.append(f"txt={r_txt.passed}")

        # .npy round-trip (if numpy present)
        if np is not None:
            p_rnpy = tdir / "ref.npy"
            p_cnpy = tdir / "cand.npy"
            np.save(str(p_rnpy), np.asarray(ref_io, dtype=np.float32))
            np.save(str(p_cnpy), np.asarray(cand_io, dtype=np.float32))
            r_npy = compare_dump_payloads(
                load_logits_file(p_rnpy),
                load_logits_file(p_cnpy),
                "IO_NPY", "io", thresholds,
            )
            io_ok = io_ok and r_npy.passed and (r_npy.n_logit_steps == s_io)
            io_notes.append(f"npy={r_npy.passed}")

    checks.append(("file_io_roundtrip", io_ok, " ".join(io_notes)))

    all_ok = True
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:28s} {detail}")
        if not ok:
            all_ok = False

    print("-" * 88)
    print(f"  SELF-TEST OVERALL: {'PASS' if all_ok else 'FAIL'} ({sum(1 for _, ok, _ in checks if ok)}/{len(checks)} checks)")
    print("========================================================================================")
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compare sfnx-inkling2-pascal (bin/ink_run) greedy tokens & logits against llama.cpp."
    )
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic logit & dataset self-test (0 GPU).")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS_PATH, help="Path to prompts JSON suite (default: 50-prompt set).")
    ap.add_argument("--quick", action="store_true", help="Use the 5-prompt deterministic smoke subset.")
    ap.add_argument("--prompt-ids", type=str, default=None, help="Comma-separated prompt IDs to run (e.g. P01,P06).")
    ap.add_argument("--limit", type=int, default=None, help="Cap number of prompts evaluated.")
    ap.add_argument("--max-tokens", type=int, default=None, help="Override greedy max tokens per prompt.")

    # Offline comparison modes
    ap.add_argument("--compare-files", nargs=2, metavar=("REF", "CAND"), help="Compare two dump files offline (.f32/.npy/.lgr/.json).")
    ap.add_argument("--compare-dirs", nargs=2, metavar=("REF_DIR", "CAND_DIR"), help="Compare matched <prompt_id>.* files across two directories offline.")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_UNPAD, help=f"Vocab width for raw .f32/.bin dumps (default: {DEFAULT_VOCAB_UNPAD}).")

    # Live comparison mode (disabled while :8099 is active unless --allow-live-gpu)
    ap.add_argument("--model", type=Path, default=None, help="GGUF model path for live comparison.")
    ap.add_argument("--ink-bin", type=Path, default=DEFAULT_INK_BIN, help=f"Path to bin/ink_run (default: {DEFAULT_INK_BIN}).")
    ap.add_argument("--ink-extra", type=str, default="", help="Extra space-separated flags passed to bin/ink_run (e.g. '--kv8 --ring-f32').")
    ap.add_argument("--llama-bin", type=str, default=None, help="Path to llama-completion / llama-cli / llama-perplexity.")
    ap.add_argument("--llama-url", type=str, default=None, help="Optional isolated llama-server base URL (e.g. http://127.0.0.1:8100).")
    ap.add_argument("--ctx-size", type=int, default=4096, help="Context size for llama.cpp CLI (default: 4096).")
    ap.add_argument("--save-ref-dir", type=Path, default=None, help="Optional directory to persist llama.cpp reference dumps.")
    ap.add_argument("--allow-live-gpu", action="store_true", help="Explicitly permit live GPU runs (required if :8099 is active).")

    # Parity thresholds & output
    ap.add_argument("--min-top1-agree", type=float, default=0.98, help="Min top-1 logit agreement (default: 0.98).")
    ap.add_argument("--min-cosine", type=float, default=0.9990, help="Min logit cosine similarity (default: 0.9990).")
    ap.add_argument("--max-abs-diff", type=float, default=0.15, help="Max allowed absolute logit difference (default: 0.15).")
    ap.add_argument("--min-token-agree", type=float, default=0.98, help="Min greedy token sequence agreement (default: 0.98).")
    ap.add_argument("--json-out", type=Path, default=None, help="Write full JSON parity report to this path.")
    return ap.parse_args(argv)


def _find_prompt_dump(directory: Path, prompt_id: str) -> Optional[Path]:
    for ext in (".f32", ".npy", ".lgr", ".json", ".bin", ".txt"):
        cand = directory / f"{prompt_id}{ext}"
        if cand.is_file():
            return cand
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        return run_self_test(prompts_path=args.prompts)

    thresholds = ParityThresholds(
        min_top1_agree=args.min_top1_agree,
        min_cosine=args.min_cosine,
        max_abs_diff=args.max_abs_diff,
        min_token_agree=args.min_token_agree,
    )

    # Offline single-file comparison
    if args.compare_files:
        ref_p = Path(args.compare_files[0])
        cand_p = Path(args.compare_files[1])
        res = compare_dump_payloads(
            load_logits_file(ref_p, vocab_size=args.vocab_size),
            load_logits_file(cand_p, vocab_size=args.vocab_size),
            prompt_id=ref_p.stem,
            category="file_cmp",
            thresholds=thresholds,
        )
        results = [res]
        summary = summarize_suite(results)
        print_report(results, summary)
        if args.json_out:
            args.json_out.write_text(
                json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2),
                encoding="utf-8",
            )
        return 0 if summary["all_passed"] else 1

    prompt_ids = [s.strip() for s in args.prompt_ids.split(",") if s.strip()] if args.prompt_ids else None
    prompts = load_prompt_suite(args.prompts, quick=args.quick, prompt_ids=prompt_ids, limit=args.limit)

    # Offline directory comparison
    if args.compare_dirs:
        ref_dir = Path(args.compare_dirs[0])
        cand_dir = Path(args.compare_dirs[1])
        results: List[PromptParityResult] = []
        for p in prompts:
            rf = _find_prompt_dump(ref_dir, p["id"])
            cf = _find_prompt_dump(cand_dir, p["id"])
            if rf is None or cf is None:
                results.append(
                    PromptParityResult(
                        prompt_id=p["id"],
                        category=p["category"],
                        passed=False,
                        reasons=[f"missing dump (ref={rf}, cand={cf})"],
                    )
                )
                continue
            results.append(
                compare_dump_payloads(
                    load_logits_file(rf, vocab_size=args.vocab_size),
                    load_logits_file(cf, vocab_size=args.vocab_size),
                    prompt_id=p["id"],
                    category=p["category"],
                    thresholds=thresholds,
                )
            )
        summary = summarize_suite(results)
        print_report(results, summary)
        if args.json_out:
            args.json_out.write_text(
                json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2),
                encoding="utf-8",
            )
        return 0 if summary["all_passed"] else 1

    # Live comparison mode
    if args.model is None:
        print("Error: specify --self-test, --compare-files, --compare-dirs, or --model <gguf>", file=sys.stderr)
        return 2

    enforce_live_gpu_guard(allow_live_gpu=args.allow_live_gpu, llama_url=args.llama_url)
    llama_bin = None if args.llama_url else resolve_llama_binary(args.llama_bin)
    if args.llama_url is None and llama_bin is None:
        print(
            "Error: no llama-completion / llama-cli / llama-perplexity found under "
            f"{DEFAULT_LLAMA_BIN_DIR}; pass --llama-bin or --llama-url http://127.0.0.1:<isolated_port>",
            file=sys.stderr,
        )
        return 2

    tokenizer = _load_gguf_tokenizer(args.model)
    if tokenizer is None:
        print("Error: front/tokenizer_inkling.py is required to tokenize prompts for bin/ink_run", file=sys.stderr)
        return 2

    if args.save_ref_dir:
        args.save_ref_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with tempfile.TemporaryDirectory(prefix="ink_parity_live_") as td:
        tdir = Path(td)
        for p in prompts:
            pid = p["id"]
            max_tok = args.max_tokens if args.max_tokens is not None else int(p.get("max_tokens", 64))
            prompt_text = p["prompt"]
            prompt_tokens = tokenizer.encode(prompt_text)

            if args.llama_url:
                ref_payload, ref_ms = run_llama_server_greedy(args.llama_url, prompt_text, max_tok)
            else:
                assert llama_bin is not None
                ref_payload, ref_ms = run_llama_cli_greedy(
                    llama_bin, args.model, prompt_text, max_tok, ctx_size=args.ctx_size
                )
                if ref_payload.tokens is None and "text" in ref_payload.meta:
                    ref_payload.tokens = tokenizer.encode(ref_payload.meta["text"])

            if args.save_ref_dir:
                out_ref = args.save_ref_dir / f"{pid}.json"
                dump_obj: Dict[str, Any] = {"prompt_id": pid, "tokens": ref_payload.tokens}
                if ref_payload.sparse_topk is not None:
                    dump_obj["steps"] = [
                        {"token": (ref_payload.tokens[i] if ref_payload.tokens and i < len(ref_payload.tokens) else sp[0][0]),
                         "topk": [[tid, val] for tid, val in sp]}
                        for i, sp in enumerate(ref_payload.sparse_topk)
                    ]
                out_ref.write_text(json.dumps(dump_obj), encoding="utf-8")

            cand_dump = tdir / f"{pid}.f32"
            cand_toks_dump = tdir / f"{pid}_tokens.txt"
            ink_extra = args.ink_extra.split() if args.ink_extra.strip() else None
            cand_payload, cand_ms = run_ink_run_greedy(
                args.ink_bin,
                args.model,
                prompt_tokens,
                max_tok,
                dump_logits_path=cand_dump,
                dump_tokens_path=cand_toks_dump,
                ctx_size=args.ctx_size,
                vocab_size=args.vocab_size,
                extra_args=ink_extra,
            )

            res = compare_dump_payloads(ref_payload, cand_payload, pid, p["category"], thresholds)
            res.ref_ms = ref_ms
            res.cand_ms = cand_ms
            results.append(res)

    summary = summarize_suite(results)
    print_report(results, summary)
    if args.json_out:
        args.json_out.write_text(
            json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2),
            encoding="utf-8",
        )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
