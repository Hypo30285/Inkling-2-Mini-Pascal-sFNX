#!/usr/bin/env python3
"""Lightweight OpenAI-Compatible HTTP Frontend & IPC Manager for sfnx-inkling2-pascal.

Default bind: http://127.0.0.1:8098 (never collides with Q4R on :8099).
Zero third-party dependencies beyond Python 3 stdlib (+ optional jinja2/regex
used by front/tokenizer_inkling.py).

Endpoints:
  GET  /                    Browser Studio UI (front/web/index.html)
  GET  /health              Engine readiness, transport, driver, GPU telemetry, timings
  GET  /metrics             Prometheus text metrics (or JSON with ?format=json)
  GET  /v1/models           OpenAI model listing
  POST /v1/chat/completions OpenAI chat completions (SSE streaming & non-streaming)
  GET  /api/driver-check    Live Pascal sm_61 driver & multi-GPU nvdriver audit
  GET  /api/presets         Available serve/*.json hardware presets
  GET  /api/config          Current active server/engine config
  POST /api/mode            Switch local server preset or stop via serve/inkling_ctl.sh

IPC Contract with bin/sfnx-inkling (JSON lines on stdin/stdout):
  -> {"cmd":"init","model":"...","dspark":"...","max_ctx":32768,"kv8":false,
      "p2p_mode":"auto","ring_f32":false,"gpu_reserve_mib":1024,"expert_ram_gib":-1,
      "cuda_graphs":true,"dspark_block":8,"dspark_p_min":0.0,"dspark_p_cum":0.0,
      "route_profile":""}
  <- {"ok":true,"n_vocab":200058,"transport":"BAR1_P2P","driver":"...",
      "vram_used_mib":[...],"vram_free_mib":[...]}
  -> {"cmd":"generate","req_id":1,"tokens":[...],"max_tokens":1024,"temp":0.6,
      "think_temp":0.6,"ans_temp":0.0,"top_p":0.95,"top_k":50,"min_p":0.0,
      "repeat_penalty":1.0,"presence_penalty":0.0,"frequency_penalty":0.0,
      "penalty_last_n":64,"seed":0,"stop_tokens":[200006]}
  <- {"event":"tok","req_id":1,"token":123,"is_draft":true,"t_ms":...}
  <- {"event":"done","req_id":1,"pp_tok":N,"pp_ms":...,"tg_tok":M,"tg_ms":...,
      "dspark_acc":0.74,"dspark_tok_per_rd":4.2}
  -> {"cmd":"cancel","req_id":1} / {"cmd":"health"} / {"cmd":"shutdown"}
"""

from __future__ import annotations

import argparse
import glob
import http.server
import json
import os
import platform
import queue
import re
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional, Tuple

try:
    from front.tokenizer_inkling import (
        EFFORT_MAP,
        InklingStreamParser,
        InklingTokenizer,
        resolve_reasoning_effort,
    )
    from front.skills import SKILL_REGISTRY, execute_skill, get_openai_tool_schemas
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from front.tokenizer_inkling import (
        EFFORT_MAP,
        InklingStreamParser,
        InklingTokenizer,
        resolve_reasoning_effort,
    )
    from front.skills import SKILL_REGISTRY, execute_skill, get_openai_tool_schemas


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
SERVE_DIR = os.path.join(REPO_ROOT, "serve")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8098


# ---------------------------------------------------------------------------
# Pascal Hardware Telemetry & Mandatory Driver Audit
# ---------------------------------------------------------------------------

def query_nvidia_gpus() -> List[Dict[str, Any]]:
    """Query live GPU metrics via nvidia-smi (Linux & Windows compatible)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=2.5).decode("utf-8", errors="replace")
    except Exception:
        return []

    gpus: List[Dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            used = int(float(parts[2]))
            total = int(float(parts[3]))
            temp = int(float(parts[4])) if parts[4] not in ("", "N/A", "[N/A]") else 0
            watts = float(parts[5]) if parts[5] not in ("", "N/A", "[N/A]") else 0.0
            drv = parts[6] if len(parts) > 6 else ""
            gpus.append({
                "index": idx,
                "name": name,
                "used_mib": used,
                "total_mib": total,
                "free_mib": max(0, total - used),
                "temp_c": temp,
                "power_w": round(watts, 1),
                "driver_version": drv,
            })
        except ValueError:
            continue
    return gpus


def detect_pascal_driver_audit(gpus: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Audit NVIDIA Pascal (sm_61) driver compatibility & multi-GPU nvdriver rules."""
    if gpus is None:
        gpus = query_nvidia_gpus()

    is_windows = platform.system().lower().startswith("win")
    driver_raw = ""
    is_nvdriver = False

    if not is_windows:
        try:
            with open("/proc/driver/nvidia/version", "r", encoding="utf-8", errors="replace") as f:
                driver_raw = f.readline().strip()
            if "nvdriver" in driver_raw.lower() or "nvidia_rs" in driver_raw.lower():
                is_nvdriver = True
        except OSError:
            pass
        if not is_nvdriver:
            try:
                with open("/proc/modules", "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if line.startswith("nvidia_rs "):
                            is_nvdriver = True
                            if not driver_raw:
                                driver_raw = "nvdriver (nvidia_rs.ko)"
                            break
            except OSError:
                pass
    else:
        # Windows: check nvidia-smi driver version & optional nvdriver registry/service marker
        if gpus and gpus[0].get("driver_version"):
            driver_raw = f"Windows NVIDIA {gpus[0]['driver_version']}"

    driver_version = gpus[0].get("driver_version", "") if gpus else ""
    if not driver_version and driver_raw:
        m = re.search(r"(\d{3}\.\d+(?:\.\d+)?)", driver_raw)
        if m:
            driver_version = m.group(1)

    major_ver = 0
    if driver_version:
        m = re.match(r"^(\d+)", driver_version)
        if m:
            major_ver = int(m.group(1))

    has_geforce = any(
        any(tag in g["name"].upper() for tag in ("GEFORCE", "GTX", "TITAN"))
        for g in gpus
    )
    has_quadro_tesla = any(
        any(tag in g["name"].upper() for tag in ("QUADRO", "TESLA"))
        for g in gpus
    )
    multi_gpu = len(gpus) > 1

    # Detect nvcc version if available
    cuda_version = ""
    cands = []
    for env_k in ("CUDA", "CUDA_HOME", "CUDA_PATH"):
        ev = os.environ.get(env_k, "").strip()
        if ev:
            cands.append(os.path.join(ev, "bin", "nvcc.exe" if os.name == "nt" else "nvcc"))
    cands.extend([
        "/usr/local/cuda-12.9/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "nvcc.exe" if os.name == "nt" else "nvcc",
    ])
    for cand in cands:
        if os.path.sep in cand and not os.path.isfile(cand):
            continue
        try:
            out = subprocess.check_output([cand, "--version"], stderr=subprocess.DEVNULL, timeout=2.0).decode()
            m = re.search(r"release\s+(\d+\.\d+)", out)
            if m:
                cuda_version = m.group(1)
                break
        except Exception:
            continue

    status = "ok"
    badge = "OK"
    messages: List[str] = []

    if not gpus:
        status = "warn"
        badge = "NO GPU DETECTED"
        messages.append("nvidia-smi did not report any GPUs.")
    elif major_ver >= 590:
        status = "error"
        badge = f"UNSUPPORTED DRIVER {driver_version} (590+)"
        messages.append(
            "CRITICAL: NVIDIA 590+ / R595+ drivers DO NOT support Pascal (sm_61). "
            "Install nvdriver (GeForce/Titan multi-GPU) or Factory NVIDIA 580 LTS (Quadro/Tesla or single-GPU) with CUDA 12.8/12.9 (< 13.0)."
        )
    elif is_nvdriver:
        status = "ok"
        badge = f"nvdriver {driver_version or '(nvidia_rs)'}"
        messages.append(
            "nvdriver detected — full direct BAR1 P2P supported on multi-GPU GeForce GTX/Titan & Quadro Pascal cards."
        )
    elif multi_gpu and has_geforce:
        status = "warn"
        badge = f"FACTORY {driver_version} ON MULTI-GPU GTX (NEED nvdriver)"
        messages.append(
            "Multi-GPU GeForce GTX / Titan (1070, 1080, 1080 Ti, Titan Xp) MUST use nvdriver "
            "(https://github.com/nvdriver/nvdriver on Linux, https://github.com/nvdriver/nvdriver-windows on Windows) "
            "for direct BAR1 P2P. Stock NVIDIA 580 LTS blocks GeForce P2P and falls back to slower host UVA ring."
        )
    elif major_ver >= 550 and major_ver < 590:
        if has_quadro_tesla or not multi_gpu:
            status = "ok"
            badge = f"NVIDIA {driver_version} LTS ({'Quadro/Tesla' if has_quadro_tesla else 'Single-GPU'})"
            messages.append(
                f"Factory NVIDIA {driver_version} LTS verified for {'Quadro/Tesla' if has_quadro_tesla else 'single-GPU Pascal'}."
            )
        else:
            status = "warn"
            badge = f"NVIDIA {driver_version}"
    else:
        status = "warn"
        badge = f"Driver {driver_version or 'unknown'}"

    if cuda_version:
        try:
            c_maj = int(cuda_version.split(".")[0])
            if c_maj >= 13:
                status = "error"
                messages.append(f"CUDA {cuda_version} detected — Pascal sm_61 requires CUDA 12.8 or 12.9 (< 13.0).")
        except ValueError:
            pass

    return {
        "status": status,
        "badge": badge,
        "driver_version": driver_version,
        "driver_raw": driver_raw,
        "is_nvdriver": is_nvdriver,
        "cuda_version": cuda_version,
        "gpu_count": len(gpus),
        "has_geforce": has_geforce,
        "has_quadro_tesla": has_quadro_tesla,
        "gpus": gpus,
        "messages": messages,
        "nvdriver_linux_url": "https://github.com/nvdriver/nvdriver",
        "nvdriver_windows_url": "https://github.com/nvdriver/nvdriver-windows",
    }


def estimate_vram_fit(
    model_size_gib: float,
    ncard: int = 2,
    max_ctx: int = 32768,
    kv8: bool = False,
    dspark_enabled: bool = True,
    gpu_reserve_mib: int = 1024,
    card_vram_mib: int = 24576,
    expert_ram_gib: float = -1.0,
) -> Dict[str, Any]:
    """Analytical per-card VRAM fit calculator for Inkling-2-Mini (inkling2_loop)."""
    ncard = max(1, int(ncard))
    # tok_embd (~0.48 GiB) stays in host RAM (0 MiB VRAM)
    gpu_weights_mib = max(0.0, (model_size_gib - 0.48) * 1024.0)
    weights_per_card = gpu_weights_mib / ncard

    # KV cache: 40 SWA slots (1040 pos) + 8 global slots (max_ctx pos)
    kv_dim_card = 1024.0 / ncard
    elem_bytes = 1.03125 if kv8 else 2.0  # KV8 includes per-head fp16 scale
    swa_kv_mib = (40.0 * 1040.0 * kv_dim_card * 2.0 * elem_bytes) / (1024.0 * 1024.0)
    global_kv_mib = (8.0 * float(max_ctx) * kv_dim_card * 2.0 * elem_bytes) / (1024.0 * 1024.0)
    kv_per_card = swa_kv_mib + global_kv_mib

    # DSpark drafter (~335 MiB sharded + ~45 MiB KV/scratch)
    dspark_per_card = (335.0 / ncard + 45.0) if dspark_enabled else 0.0

    # Engine workspace + CUDA graphs + short-conv rollback snapshots + ring
    workspace_per_card = 340.0

    # ExpertCache host-RAM spillover reduction if explicitly set
    ram_spill_per_card = (expert_ram_gib * 1024.0 / ncard) if expert_ram_gib > 0.0 else 0.0
    eff_weights = max(weights_per_card - ram_spill_per_card, weights_per_card * 0.25)

    total_used_mib = eff_weights + kv_per_card + dspark_per_card + workspace_per_card
    usable_mib = max(512.0, float(card_vram_mib) - float(gpu_reserve_mib))
    free_after_mib = float(card_vram_mib) - total_used_mib

    if total_used_mib <= usable_mib:
        mode = "100% VRAM" if expert_ram_gib <= 0 else f"ExpertCache ({expert_ram_gib:.1f} GiB RAM)"
        fits = True
    else:
        needed_ram_gib = round(((total_used_mib - usable_mib) * ncard) / 1024.0 + 0.5, 1)
        if needed_ram_gib <= model_size_gib * 0.72:
            mode = f"Auto ExpertCache (~{needed_ram_gib:.1f} GiB RAM)"
            fits = True
        else:
            mode = "OVER VRAM — lower ctx/quant or add GPUs"
            fits = False

    pct = min(100.0, max(0.0, (total_used_mib / max(1.0, float(card_vram_mib))) * 100.0))
    return {
        "fits": fits,
        "mode": mode,
        "weights_mib": round(eff_weights),
        "kv_mib": round(kv_per_card),
        "dspark_mib": round(dspark_per_card),
        "workspace_mib": round(workspace_per_card),
        "reserve_mib": int(gpu_reserve_mib),
        "total_used_mib": round(total_used_mib),
        "card_vram_mib": int(card_vram_mib),
        "free_after_mib": round(free_after_mib),
        "used_pct": round(pct, 1),
    }


# ---------------------------------------------------------------------------
# Subprocess JSON-Line IPC Backend (bin/sfnx-inkling)
# ---------------------------------------------------------------------------

class EngineIPCClient:
    """Manages the bin/sfnx-inkling subprocess using the JSON-line stdin/stdout contract."""

    def __init__(self, config: Dict[str, Any], mock_mode: bool = False) -> None:
        self.config = dict(config)
        self.mock_mode = mock_mode
        self.proc: Optional[subprocess.Popen[str]] = None
        self._write_lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._req_seq = 0
        self._pending: Dict[int, "queue.Queue[Dict[str, Any]]"] = {}
        self._init_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._health_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self.stderr_tail: List[str] = []

        self.ready = False
        self.loaded = False
        self.init_info: Dict[str, Any] = {}
        self.last_error: str = ""
        self.last_timings: Dict[str, Any] = {
            "pp_tok": 0,
            "pp_ms": 0.0,
            "prompt_per_second": 0.0,
            "tg_tok": 0,
            "tg_ms": 0.0,
            "predicted_per_second": 0.0,
            "dspark_acc": 0.0,
            "dspark_tok_per_rd": 0.0,
        }
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_generated_tokens = 0
        self.active_requests = 0

    def _resolve_path(self, p: str) -> str:
        if not p:
            return ""
        if os.path.isabs(p):
            return p
        return os.path.join(REPO_ROOT, p)

    def start_and_init(self) -> Dict[str, Any]:
        if self.mock_mode:
            self.init_info = {
                "ok": True,
                "n_vocab": 200058,
                "transport": "BAR1_P2P",
                "driver": "mock-nvdriver",
                "vram_used_mib": [9800, 9800],
                "vram_free_mib": [14776, 14776],
            }
            self.ready = True
            self.loaded = True
            return self.init_info

        exe_rel = self.config.get("exe") or ("bin/sfnx-inkling.exe" if os.name == "nt" else "bin/sfnx-inkling")
        exe = self._resolve_path(exe_rel)
        if not os.path.isfile(exe):
            raise FileNotFoundError(f"Engine binary not found: {exe} (build with ./build_pascal.sh)")

        env = os.environ.copy()
        for k, v in (self.config.get("env") or {}).items():
            if v is not None:
                env[str(k)] = str(v)

        # Apply explicit hardware/engine env overrides from config
        if self.config.get("cuda_visible_devices"):
            env["CUDA_VISIBLE_DEVICES"] = str(self.config["cuda_visible_devices"])
        if self.config.get("ring_f32"):
            env["INK_RING_F32"] = "1"
        if self.config.get("phase_trace"):
            env["INK_PHASE_TRACE"] = "1"
        if self.config.get("pf_c"):
            env["INK_PF_C"] = str(self.config["pf_c"])
        if self.config.get("batch_lanes"):
            env["INK_BATCH"] = str(self.config["batch_lanes"])
        if self.config.get("arena") is not None:
            env["INK_ARENA"] = "1" if self.config.get("arena") else "0"
        if self.config.get("min_drafts") is not None:
            env["INK_DSPARK_MIN_DRAFTS"] = str(self.config["min_drafts"])

        lib_dirs = self.config.get("lib_dirs") or []
        if lib_dirs and os.name != "nt":
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            extra = ":".join(d for d in lib_dirs if os.path.isdir(d))
            if extra:
                env["LD_LIBRARY_PATH"] = f"{extra}:{cur_ld}" if cur_ld else extra

        cmd = [exe] + [str(a) for a in (self.config.get("args") or [])]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            bufsize=1,
        )

        self._reader_thread = threading.Thread(target=self._stdout_loop, name="ipc-stdout", daemon=True)
        self._stderr_thread = threading.Thread(target=self._stderr_loop, name="ipc-stderr", daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

        model_path = self.config.get("model") or ""
        dspark_path = self.config.get("dspark") or ""
        if self.config.get("dspark_enabled") is False:
            dspark_path = ""

        init_cmd: Dict[str, Any] = {
            "cmd": "init",
            "model": model_path,
            "dspark": dspark_path,
            "max_ctx": int(self.config.get("max_ctx", 32768)),
            "kv8": bool(self.config.get("kv8", False)),
            "p2p_mode": str(self.config.get("p2p_mode", "auto")),
            "ring_f32": bool(self.config.get("ring_f32", False)),
            "gpu_reserve_mib": int(self.config.get("gpu_reserve_mib", 1024)),
            "expert_ram_gib": float(self.config.get("expert_ram_gib", -1)),
            "cuda_graphs": bool(self.config.get("cuda_graphs", True)),
            "dspark_block": int(self.config.get("dspark_block", 8)),
            "dspark_p_min": float(self.config.get("dspark_p_min", 0.0)),
            "dspark_p_cum": float(self.config.get("dspark_p_cum", 0.45)),
            "dspark_w1_vram": str(self.config.get("dspark_w1_vram", "auto")),
            "dspark_graphs": bool(self.config.get("dspark_graphs", True)),
            "vhead_6p2": bool(self.config.get("vhead_6p2", True)),
            "dspark_fasthead": int(self.config.get("dspark_fasthead", 0)),
            "route_profile": str(self.config.get("route_profile", "")),
        }
        if self.config.get("min_drafts") is not None:
            init_cmd["dspark_min_drafts"] = int(self.config["min_drafts"])
        if self.config.get("pf_c") is not None:
            init_cmd["prefill_chunk"] = int(self.config["pf_c"])
        if self.config.get("phase_trace") is not None:
            init_cmd["phase_trace"] = bool(self.config["phase_trace"])
        if self.config.get("loop_passes") is not None and int(self.config["loop_passes"]) > 0:
            init_cmd["loop_passes"] = int(self.config["loop_passes"])

        self._send_json(init_cmd)
        try:
            resp = self._init_queue.get(timeout=240.0)
        except queue.Empty:
            self.last_error = "Timed out waiting for bin/sfnx-inkling init response"
            raise RuntimeError(self.last_error)

        if not resp.get("ok"):
            self.last_error = str(resp.get("error") or f"Engine init failed: {resp}")
            raise RuntimeError(self.last_error)

        self.init_info = resp
        self.ready = True
        self.loaded = True
        return resp

    def _send_json(self, obj: Dict[str, Any]) -> None:
        if self.mock_mode:
            return
        if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            raise RuntimeError("bin/sfnx-inkling process is not running")
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        with self._write_lock:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()

    def _stdout_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self.stderr_tail.append(f"[stdout] {line}")
                if len(self.stderr_tail) > 100:
                    del self.stderr_tail[:-100]
                continue

            if "event" in msg and "req_id" in msg:
                rid = int(msg["req_id"])
                with self._req_lock:
                    q = self._pending.get(rid)
                if q is not None:
                    q.put(msg)
            elif "ok" in msg and ("n_vocab" in msg or "transport" in msg or not self.loaded):
                self._init_queue.put(msg)
            else:
                self._health_queue.put(msg)

        # Subprocess exited — unblock all pending waiters
        self.ready = False
        self.loaded = False
        rc = self.proc.poll()
        err_ev = {"event": "error", "error": f"Engine exited (code={rc})"}
        self._init_queue.put({"ok": False, "error": err_ev["error"]})
        with self._req_lock:
            for q in self._pending.values():
                q.put(err_ev)

    def _stderr_loop(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for raw in self.proc.stderr:
            line = raw.rstrip("\r\n")
            if line:
                sys.stderr.write(f"[sfnx-inkling] {line}\n")
                sys.stderr.flush()
                self.stderr_tail.append(line)
                if len(self.stderr_tail) > 100:
                    del self.stderr_tail[:-100]

    def generate(
        self,
        tokens: List[int],
        params: Dict[str, Any],
    ) -> Tuple[int, "queue.Queue[Dict[str, Any]]"]:
        with self._req_lock:
            self._req_seq += 1
            req_id = self._req_seq
            q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
            self._pending[req_id] = q
            self.active_requests += 1
            self.total_requests += 1
            self.total_prompt_tokens += len(tokens)

        if self.mock_mode:
            threading.Thread(
                target=self._run_mock_generate,
                args=(req_id, tokens, params, q),
                daemon=True,
            ).start()
            return req_id, q

        cmd = {
            "cmd": "generate",
            "req_id": req_id,
            "tokens": tokens,
            "max_tokens": int(params.get("max_tokens", 1024)),
            "temp": float(params.get("temp", 0.6)),
            "think_temp": float(params.get("think_temp", params.get("temp", 0.6))),
            "ans_temp": float(params.get("ans_temp", params.get("temp", 0.0))),
            "top_p": float(params.get("top_p", 0.95)),
            "top_k": int(params.get("top_k", 0)),
            "min_p": float(params.get("min_p", 0.0)),
            "repeat_penalty": float(params.get("repeat_penalty", 1.0)),
            "presence_penalty": float(params.get("presence_penalty", 0.0)),
            "frequency_penalty": float(params.get("frequency_penalty", 0.0)),
            "penalty_last_n": int(params.get("penalty_last_n", 64)),
            "seed": int(params.get("seed", 0)),
            "stop_tokens": [int(x) for x in params.get("stop_tokens", [200006])],
            "repeat_stop_tokens": int(params.get("repeat_stop_tokens", 256)),
            "reasoning_close_retry": bool(params.get("reasoning_close_retry", True)),
        }
        if params.get("thinking_budget_tokens") is not None:
            cmd["thinking_budget_tokens"] = int(params["thinking_budget_tokens"])
        if params.get("answer_reserve_tokens") is not None:
            cmd["answer_reserve_tokens"] = int(params["answer_reserve_tokens"])
        if params.get("dyntemp_range") is not None:
            cmd["dyntemp_range"] = float(params["dyntemp_range"])
        if params.get("dyntemp_exp") is not None:
            cmd["dyntemp_exp"] = float(params["dyntemp_exp"])
        if params.get("think_loop_boost") is not None:
            cmd["think_loop_boost"] = float(params["think_loop_boost"])
        if params.get("think_loop_window") is not None:
            cmd["think_loop_window"] = int(params["think_loop_window"])
        if params.get("think_loop_burst_tokens") is not None:
            cmd["think_loop_burst_tokens"] = int(params["think_loop_burst_tokens"])
        if params.get("think_loop_max_bursts") is not None:
            cmd["think_loop_max_bursts"] = int(params["think_loop_max_bursts"])
        if params.get("think_loop_ngram") is not None:
            cmd["think_loop_ngram"] = int(params["think_loop_ngram"])
        if params.get("think_novelty_min") is not None:
            cmd["think_novelty_min"] = float(params["think_novelty_min"])
        if params.get("think_novelty_block") is not None:
            cmd["think_novelty_block"] = int(params["think_novelty_block"])
        if params.get("think_novelty_grace") is not None:
            cmd["think_novelty_grace"] = int(params["think_novelty_grace"])
        if params.get("think_novelty_blocks") is not None:
            cmd["think_novelty_blocks"] = int(params["think_novelty_blocks"])
        if params.get("suffix_spec") is not None:
            cmd["suffix_spec"] = bool(params["suffix_spec"])
        if params.get("adaptive_blk") is not None:
            cmd["adaptive_blk"] = bool(params["adaptive_blk"])
        if params.get("prefix_cache") is not None:
            cmd["prefix_cache"] = bool(params["prefix_cache"])
        if params.get("session_id"):
            cmd["session_id"] = str(params["session_id"])

        try:
            self._send_json(cmd)
        except Exception as exc:
            q.put({"event": "error", "req_id": req_id, "error": str(exc)})
        return req_id, q

    def _run_mock_generate(
        self,
        req_id: int,
        tokens: List[int],
        params: Dict[str, Any],
        q: "queue.Queue[Dict[str, Any]]",
    ) -> None:
        mock_toks = params.get("_mock_tokens") or [200001, 200008, 72, 200010, 200001, 200004, 79, 75, 200010, 200006]
        delay_s = max(0.0, float(params.get("_mock_delay_ms") or 0.0) / 1000.0)
        t0 = time.monotonic()
        for idx, tid in enumerate(mock_toks):
            if delay_s > 0.0:
                time.sleep(delay_s)
            q.put({
                "event": "tok",
                "req_id": req_id,
                "token": int(tid),
                "is_draft": (idx % 2 == 1),
                "t_ms": round((time.monotonic() - t0) * 1000.0, 2),
            })
        q.put({
            "event": "done",
            "req_id": req_id,
            "pp_tok": len(tokens),
            "pp_ms": 12.5,
            "tg_tok": len(mock_toks),
            "tg_ms": 50.0,
            "dspark_acc": 0.78,
            "dspark_tok_per_rd": 4.4,
        })

    def finish_request(self, req_id: int, done_ev: Optional[Dict[str, Any]] = None) -> None:
        with self._req_lock:
            self._pending.pop(req_id, None)
            self.active_requests = max(0, self.active_requests - 1)
            if done_ev:
                pp_tok = int(done_ev.get("pp_tok") or 0)
                pp_ms = float(done_ev.get("pp_ms") or 0.0)
                tg_tok = int(done_ev.get("tg_tok") or 0)
                tg_ms = float(done_ev.get("tg_ms") or 0.0)
                self.total_generated_tokens += tg_tok
                self.last_timings = {
                    "pp_tok": pp_tok,
                    "pp_ms": round(pp_ms, 2),
                    "prompt_per_second": round((pp_tok * 1000.0 / pp_ms), 2) if pp_ms > 0 else 0.0,
                    "tg_tok": tg_tok,
                    "tg_ms": round(tg_ms, 2),
                    "predicted_per_second": round((tg_tok * 1000.0 / tg_ms), 2) if tg_ms > 0 else 0.0,
                    "dspark_acc": round(float(done_ev.get("dspark_acc") or 0.0), 4),
                    "dspark_tok_per_rd": round(float(done_ev.get("dspark_tok_per_rd") or 0.0), 2),
                    "prefix_reused": int(done_ev.get("prefix_reused") or 0),
                    "suffix_accepted": int(done_ev.get("suffix_accepted") or 0),
                    "think_loop_bursts": int(done_ev.get("think_loop_bursts") or 0),
                    "think_novelty_bursts": int(done_ev.get("think_novelty_bursts") or 0),
                    "long_loop_closed": bool(done_ev.get("long_loop_closed") or False),
                }

    def cancel(self, req_id: int) -> None:
        try:
            self._send_json({"cmd": "cancel", "req_id": req_id})
        except Exception:
            pass

    def probe_health(self) -> Dict[str, Any]:
        if self.mock_mode:
            return {"ok": True, "ready": self.ready, "loaded": self.loaded}
        if self.proc is None or self.proc.poll() is not None:
            self.ready = False
            self.loaded = False
            return {"ok": False, "ready": False, "loaded": False}
        try:
            self._send_json({"cmd": "health"})
            return self._health_queue.get(timeout=1.5)
        except Exception:
            return {"ok": self.ready, "ready": self.ready, "loaded": self.loaded}

    def shutdown(self) -> None:
        if self.mock_mode or self.proc is None:
            return
        try:
            self._send_json({"cmd": "shutdown"})
            self.proc.wait(timeout=4.0)
        except Exception:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.ready = False
        self.loaded = False


# ---------------------------------------------------------------------------
# Server State & Preset Discovery
# ---------------------------------------------------------------------------

def list_serve_presets() -> List[Dict[str, Any]]:
    presets: List[Dict[str, Any]] = []
    if not os.path.isdir(SERVE_DIR):
        return presets
    for path in sorted(glob.glob(os.path.join(SERVE_DIR, "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            pid = os.path.splitext(os.path.basename(path))[0]
            presets.append({
                "id": pid,
                "label": data.get("label") or pid,
                "path": os.path.relpath(path, REPO_ROOT),
                "model": data.get("model", ""),
                "dspark": data.get("dspark", ""),
                "ncard": data.get("ncard", 2),
                "max_ctx": data.get("max_ctx", 32768),
                "kv8": bool(data.get("kv8", False)),
                "config": data,
            })
        except Exception:
            continue
    return presets


class QueueFullError(Exception):
    """Raised when the concurrent request queue reaches max_queued_requests."""


class RequestTicket:
    def __init__(self, seq: int) -> None:
        self.seq = seq
        self.turn_event = threading.Event()
        self.active = False
        self.released = False


class RequestScheduler:
    """Bounded FIFO scheduler supporting concurrent HTTP/SSE connections with
    keep-alive queue-position heartbeats and zero-GPU-cost pre-execution cancel."""

    def __init__(self, max_queued: int = 16) -> None:
        self.max_queued = max(1, int(max_queued))
        self._lock = threading.Lock()
        self._seq = 0
        self._active: Optional[RequestTicket] = None
        self._waiters: List[RequestTicket] = []
        self.total_queued = 0
        self.total_cancelled = 0
        self.peak_queue_depth = 0

    def enqueue(self) -> Tuple[RequestTicket, int]:
        with self._lock:
            if self._active is not None and len(self._waiters) >= self.max_queued:
                raise QueueFullError(f"Request queue full ({self.max_queued} pending)")
            self._seq += 1
            tk = RequestTicket(self._seq)
            if self._active is None:
                self._active = tk
                tk.active = True
                tk.turn_event.set()
                return tk, 0
            self._waiters.append(tk)
            self.total_queued += 1
            pos = len(self._waiters)
            if pos > self.peak_queue_depth:
                self.peak_queue_depth = pos
            return tk, pos

    def position(self, tk: RequestTicket) -> int:
        with self._lock:
            if self._active is tk:
                return 0
            try:
                return self._waiters.index(tk) + 1
            except ValueError:
                return 0

    def release(self, tk: RequestTicket, cancelled: bool = False) -> None:
        with self._lock:
            if tk.released:
                return
            tk.released = True
            if cancelled:
                self.total_cancelled += 1
            if self._active is tk:
                tk.active = False
                self._active = None
                while self._waiters:
                    nxt = self._waiters.pop(0)
                    if not nxt.released:
                        self._active = nxt
                        nxt.active = True
                        nxt.turn_event.set()
                        break
            else:
                try:
                    self._waiters.remove(tk)
                except ValueError:
                    pass

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "active": 1 if self._active is not None else 0,
                "queue_depth": len(self._waiters),
                "max_queued": self.max_queued,
                "peak_queue_depth": self.peak_queue_depth,
                "total_queued": self.total_queued,
                "total_cancelled": self.total_cancelled,
            }


class InklingServerState:
    def __init__(
        self,
        config: Dict[str, Any],
        tokenizer: Optional[InklingTokenizer],
        ipc: EngineIPCClient,
        api_key: str = "",
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.ipc = ipc
        self.api_key = api_key
        self.host = host
        self.port = port
        self.started_at = time.time()
        self.model_id = str(config.get("model_name") or (tokenizer.model_name if tokenizer else "inkling-2-mini-pascal"))
        self.scheduler = RequestScheduler(max_queued=int(config.get("max_queued_requests", 16)))


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------

class InklingHTTPHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "sfnx-inkling2-pascal/1.0"

    @property
    def state(self) -> InklingServerState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _check_auth(self) -> bool:
        key = self.state.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {key}":
            return True
        self._send_json(401, {"error": {"message": "Unauthorized: invalid Bearer API key", "type": "auth_error"}})
        return False

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _send_text(self, code: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        raw = text.encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 32 * 1024 * 1024:
            return {}
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            idx_path = os.path.join(WEB_DIR, "index.html")
            if os.path.isfile(idx_path):
                with open(idx_path, "r", encoding="utf-8") as f:
                    self._send_text(200, f.read(), "text/html; charset=utf-8")
            else:
                self._send_text(404, "Browser Studio UI not found (front/web/index.html)")
            return

        if path in ("/dossier", "/dossier.html"):
            d_path = os.path.join(REPO_ROOT, "docs", "INKLING2_PASCAL_ENGINEERING_DOSSIER.html")
            if os.path.isfile(d_path):
                with open(d_path, "r", encoding="utf-8") as f:
                    self._send_text(200, f.read(), "text/html; charset=utf-8")
            else:
                self._send_text(404, "Interactive Engineering Dossier not found")
            return

        if path in ("/brand/inkling_pascal_banner.png", "/brand/inkling_pascal_icon.png"):
            img_name = os.path.basename(path)
            img_path = os.path.join(REPO_ROOT, "docs", "brand", img_name)
            if os.path.isfile(img_path):
                with open(img_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_text(404, "Brand artwork not found")
            return

        if path == "/health":
            gpus = query_nvidia_gpus()
            audit = detect_pascal_driver_audit(gpus)
            st = self.state
            ipc = st.ipc
            self._send_json(200, {
                "status": "ok" if ipc.ready else "standby",
                "ready": ipc.ready,
                "loaded": ipc.loaded,
                "model": st.model_id,
                "architecture": st.tokenizer.architecture if st.tokenizer else "inkling2_loop",
                "max_context": int(st.config.get("max_ctx", 32768)),
                "kv8": bool(st.config.get("kv8", False)),
                "loop_passes": int(ipc.init_info.get("loop_passes") or st.config.get("loop_passes") or 3),
                "n_virt": int(ipc.init_info.get("n_virt") or (24 + (int(st.config.get("loop_passes") or 3) - 1) * 12)),
                "dspark_enabled": bool(st.config.get("dspark")) and st.config.get("dspark_enabled", True),
                "transport": ipc.init_info.get("transport", st.config.get("p2p_mode", "auto")),
                "driver": ipc.init_info.get("driver") or audit.get("badge", ""),
                "driver_audit": audit,
                "vram_used_mib": ipc.init_info.get("vram_used_mib", [g["used_mib"] for g in gpus]),
                "vram_free_mib": ipc.init_info.get("vram_free_mib", [g["free_mib"] for g in gpus]),
                "gpus": gpus,
                "last_timings": ipc.last_timings,
                "active_requests": ipc.active_requests,
                "queue_depth": st.scheduler.stats()["queue_depth"],
                "max_queued_requests": st.scheduler.max_queued,
                "total_cancelled": st.scheduler.stats()["total_cancelled"],
                "uptime_s": round(time.time() - st.started_at, 1),
                "port": st.port,
            })
            return

        if path == "/v1/models":
            if not self._check_auth():
                return
            st = self.state
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": st.model_id,
                    "object": "model",
                    "created": int(st.started_at),
                    "owned_by": "sfnx-inkling2-pascal",
                    "max_context": int(st.config.get("max_ctx", 32768)),
                    "effort_levels": list(EFFORT_MAP.keys()),
                }],
            })
            return

        if path == "/metrics":
            st = self.state
            ipc = st.ipc
            lt = ipc.last_timings
            gpus = query_nvidia_gpus()
            if qs.get("format", [""])[0] == "json":
                self._send_json(200, {
                    "model": st.model_id,
                    "ready": ipc.ready,
                    "active_requests": ipc.active_requests,
                    "total_requests": ipc.total_requests,
                    "total_prompt_tokens": ipc.total_prompt_tokens,
                    "total_generated_tokens": ipc.total_generated_tokens,
                    "last_timings": lt,
                    "gpus": gpus,
                })
                return
            lines = [
                "# HELP inkling_engine_ready Engine loaded and ready (1=ready, 0=not ready)",
                "# TYPE inkling_engine_ready gauge",
                f"inkling_engine_ready {1 if ipc.ready else 0}",
                "# HELP inkling_requests_active Active generation requests",
                "# TYPE inkling_requests_active gauge",
                f"inkling_requests_active {ipc.active_requests}",
                "# HELP inkling_requests_total Total chat completion requests",
                "# TYPE inkling_requests_total counter",
                f"inkling_requests_total {ipc.total_requests}",
                "# HELP inkling_prompt_tokens_total Total prompt tokens processed",
                "# TYPE inkling_prompt_tokens_total counter",
                f"inkling_prompt_tokens_total {ipc.total_prompt_tokens}",
                "# HELP inkling_generated_tokens_total Total tokens generated",
                "# TYPE inkling_generated_tokens_total counter",
                f"inkling_generated_tokens_total {ipc.total_generated_tokens}",
                "# HELP inkling_decode_tokens_per_second Last turn decode speed (tok/s)",
                "# TYPE inkling_decode_tokens_per_second gauge",
                f"inkling_decode_tokens_per_second {lt.get('predicted_per_second', 0.0)}",
                "# HELP inkling_prefill_tokens_per_second Last turn prefill speed (tok/s)",
                "# TYPE inkling_prefill_tokens_per_second gauge",
                f"inkling_prefill_tokens_per_second {lt.get('prompt_per_second', 0.0)}",
                "# HELP inkling_dspark_acceptance_rate Last turn DSpark acceptance rate (0..1)",
                "# TYPE inkling_dspark_acceptance_rate gauge",
                f"inkling_dspark_acceptance_rate {lt.get('dspark_acc', 0.0)}",
                "# HELP inkling_dspark_tokens_per_round Last turn DSpark tokens accepted per round",
                "# TYPE inkling_dspark_tokens_per_round gauge",
                f"inkling_dspark_tokens_per_round {lt.get('dspark_tok_per_rd', 0.0)}",
                "# HELP inkling_prefix_reused_tokens Last turn prefix cache tokens reused",
                "# TYPE inkling_prefix_reused_tokens gauge",
                f"inkling_prefix_reused_tokens {lt.get('prefix_reused', 0)}",
                "# HELP inkling_suffix_accepted_tokens Last turn 4-gram suffix speculative tokens accepted",
                "# TYPE inkling_suffix_accepted_tokens gauge",
                f"inkling_suffix_accepted_tokens {lt.get('suffix_accepted', 0)}",
                "# HELP inkling_think_loop_bursts Last turn ThinkLoopGuard escape bursts",
                "# TYPE inkling_think_loop_bursts gauge",
                f"inkling_think_loop_bursts {lt.get('think_loop_bursts', 0)}",
                "# HELP inkling_requests_queued Pending concurrent requests waiting in FIFO queue",
                "# TYPE inkling_requests_queued gauge",
                f"inkling_requests_queued {st.scheduler.stats()['queue_depth']}",
                "# HELP inkling_requests_cancelled_total Total cancelled or client-disconnected requests",
                "# TYPE inkling_requests_cancelled_total counter",
                f"inkling_requests_cancelled_total {st.scheduler.stats()['total_cancelled']}",
            ]
            for g in gpus:
                lbl = f'gpu="{g["index"]}",name="{g["name"]}"'
                lines.append(f"inkling_gpu_vram_used_mib{{{lbl}}} {g['used_mib']}")
                lines.append(f"inkling_gpu_vram_total_mib{{{lbl}}} {g['total_mib']}")
                lines.append(f"inkling_gpu_temp_celsius{{{lbl}}} {g['temp_c']}")
                lines.append(f"inkling_gpu_power_watts{{{lbl}}} {g['power_w']}")
            self._send_text(200, "\n".join(lines) + "\n", "text/plain; version=0.0.4; charset=utf-8")
            return

        if path == "/api/driver-check":
            self._send_json(200, detect_pascal_driver_audit())
            return

        if path == "/api/presets":
            self._send_json(200, {"presets": list_serve_presets()})
            return

        if path == "/api/config":
            safe_cfg = dict(self.state.config)
            safe_cfg.pop("api_key", None)
            self._send_json(200, {"config": safe_cfg, "model": self.state.model_id, "port": self.state.port})
            return

        if path == "/api/skills":
            self._send_json(200, {"skills": SKILL_REGISTRY, "openai_tools": get_openai_tool_schemas()})
            return

        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/v1/chat/completions":
            if not self._check_auth():
                return
            self._handle_chat_completions()
            return

        if path == "/api/mode":
            if not self._check_auth():
                return
            self._handle_mode_switch()
            return

        if path == "/api/skills/exec":
            if not self._check_auth():
                return
            body = self._read_json_body()
            if body is None:
                self._send_json(400, {"error": {"message": "Invalid JSON body"}})
                return
            name = str(body.get("name") or "").strip()
            res = execute_skill(name, body.get("arguments") or {})
            self._send_json(200 if res.get("ok") else 400, res)
            return

        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "not_found"}})

    def _handle_mode_switch(self) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": {"message": "Invalid JSON body"}})
            return
        ctl = os.path.join(SERVE_DIR, "inkling_ctl.sh")
        if os.name == "nt" or not os.path.isfile(ctl):
            self._send_json(501, {"error": {"message": "Local mode switcher serve/inkling_ctl.sh unavailable on this platform"}})
            return
        action = str(body.get("action") or "switch")
        profile = str(body.get("profile") or "")
        custom_cfg = body.get("config")

        cmd = [ctl, "--host", self.state.host, "--port", str(self.state.port)]
        if action == "stop" or profile == "stop":
            cmd.append("--stop")
        elif isinstance(custom_cfg, dict):
            custom_path = os.path.join(SERVE_DIR, "custom-studio.json")
            with open(custom_path, "w", encoding="utf-8") as f:
                json.dump(custom_cfg, f, indent=2)
            cmd.extend(["--apply-custom", custom_path])
        elif profile:
            cmd.extend(["--switch", profile])
        else:
            self._send_json(400, {"error": {"message": "Specify profile, config, or action=stop"}})
            return

        self._send_json(202, {"ok": True, "action": action, "profile": profile})
        threading.Thread(
            target=lambda: subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
            daemon=True,
        ).start()

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
            return

        st = self.state
        if not st.ipc.ready or st.tokenizer is None:
            self._send_json(503, {"error": {"message": "Inkling-2 engine is not loaded", "type": "engine_not_ready"}})
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "'messages' must be a non-empty list", "type": "invalid_request_error"}})
            return

        # Resolve Inkling-2 reasoning_effort (supports "auto", string effort_map, or float [0.0, 0.99])
        effort = body.get("reasoning_effort")
        if effort is None:
            ctk = body.get("chat_template_kwargs") or {}
            if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
                effort = "none"
            else:
                effort = st.config.get("reasoning_effort", "high")

        auto_budget: Optional[int] = None
        if isinstance(effort, str) and effort.strip().lower() == "auto":
            user_txt = " ".join(
                str(m.get("content") or "") for m in messages if m.get("role") in ("user", "system")
            ).lower()
            is_hard = (
                len(user_txt) > 360
                or "```" in user_txt
                or any(kw in user_txt for kw in (
                    "implement", "algorithm", "c++", "python", "prove", "optimize",
                    "concurrent", "lock-free", "debug", "refactor", "assert", "complexity",
                    "failed execution verification", "root cause",
                ))
            )
            if is_hard:
                effort = "high"
                auto_budget = 24576
            elif len(user_txt) > 120:
                effort = "medium"
                auto_budget = 12288
            else:
                effort = "low"
                auto_budget = 4096

        try:
            eff_num = resolve_reasoning_effort(effort)
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        tools = list(body.get("tools") or [])
        if body.get("use_builtin_skills"):
            existing = {
                str((t.get("function") or {}).get("name") or t.get("name") or "")
                for t in tools
                if isinstance(t, dict)
            }
            for sk_tool in get_openai_tool_schemas():
                if sk_tool["function"]["name"] not in existing:
                    tools.append(sk_tool)

        # OpenAI tool_choice support: "none" | "auto" | "required" | {"type":"function","function":{"name":...}}
        tool_choice = body.get("tool_choice")
        eff_messages = [dict(m) for m in messages if isinstance(m, dict)]
        if tool_choice == "none":
            tools = []
        elif isinstance(tool_choice, dict) and tools:
            want_name = str((tool_choice.get("function") or {}).get("name") or tool_choice.get("name") or "").strip()
            if want_name:
                filtered = [
                    t for t in tools
                    if isinstance(t, dict) and str((t.get("function") or {}).get("name") or t.get("name") or "") == want_name
                ]
                if filtered:
                    tools = filtered
                    hint = f"You MUST invoke the tool '{want_name}' to answer this request."
                    if eff_messages and eff_messages[0].get("role") == "system":
                        eff_messages[0]["content"] = str(eff_messages[0].get("content") or "") + "\n" + hint
                    else:
                        eff_messages.insert(0, {"role": "system", "content": hint})
        elif tool_choice == "required" and tools:
            hint = "You MUST invoke at least one of the declared tools to answer this request."
            if eff_messages and eff_messages[0].get("role") == "system":
                eff_messages[0]["content"] = str(eff_messages[0].get("content") or "") + "\n" + hint
            else:
                eff_messages.insert(0, {"role": "system", "content": hint})

        tools_arg = tools if tools else None
        initial_parser_mode = "text" if (eff_num == 0.0 and not tools_arg) else "header"
        try:
            prompt_tokens = st.tokenizer.encode_chat(eff_messages, reasoning_effort=effort, tools=tools_arg)
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Chat template error: {exc}", "type": "invalid_request_error"}})
            return

        samp_cfg = st.config.get("sampling") or {}
        has_req_temp = ("temperature" in body and body["temperature"] is not None)
        has_req_think = ("think_temperature" in body and body["think_temperature"] is not None)
        has_req_ans = (
            ("answer_temperature" in body and body["answer_temperature"] is not None)
            or ("ans_temp" in body and body["ans_temp"] is not None)
        )
        temp = float(body["temperature"]) if has_req_temp else float(samp_cfg.get("temperature", 0.0))
        if has_req_think:
            think_temp = float(body["think_temperature"])
        elif eff_num > 0.0 and samp_cfg.get("think_temperature") is not None:
            think_temp = float(samp_cfg["think_temperature"])
        else:
            think_temp = temp

        if has_req_ans:
            ans_temp = float(body.get("answer_temperature", body.get("ans_temp")))
        elif has_req_temp:
            ans_temp = temp
        else:
            ans_temp = float(samp_cfg.get("answer_temperature", temp))

        max_tokens = int(body.get("max_tokens", body.get("max_completion_tokens", st.config.get("max_tokens", 16384))))
        top_p = float(body.get("top_p", samp_cfg.get("top_p", 0.95)))
        top_k = int(body.get("top_k", samp_cfg.get("top_k", 0)))
        min_p = float(body.get("min_p", samp_cfg.get("min_p", 0.0)))
        repeat_penalty = float(body.get("repeat_penalty", samp_cfg.get("repeat_penalty", 1.0)))
        presence_penalty = float(body.get("presence_penalty", samp_cfg.get("presence_penalty", 0.0)))
        frequency_penalty = float(body.get("frequency_penalty", samp_cfg.get("frequency_penalty", 0.0)))
        penalty_last_n = int(body.get("penalty_last_n", samp_cfg.get("penalty_last_n", 4096)))
        seed = int(body.get("seed", samp_cfg.get("seed", 0)) or 0)
        dyntemp_range = body.get("dyntemp_range", samp_cfg.get("dyntemp_range"))
        dyntemp_exp = body.get("dyntemp_exp", samp_cfg.get("dyntemp_exp"))
        think_loop_boost = body.get("think_loop_boost", samp_cfg.get("think_loop_boost"))
        think_loop_window = body.get("think_loop_window", samp_cfg.get("think_loop_window"))
        think_loop_burst_tokens = body.get("think_loop_burst_tokens", samp_cfg.get("think_loop_burst_tokens"))
        think_loop_max_bursts = body.get("think_loop_max_bursts", samp_cfg.get("think_loop_max_bursts"))
        think_loop_ngram = body.get("think_loop_ngram", samp_cfg.get("think_loop_ngram"))
        think_novelty_min = body.get("think_novelty_min", samp_cfg.get("think_novelty_min"))
        think_novelty_block = body.get("think_novelty_block", samp_cfg.get("think_novelty_block"))
        think_novelty_grace = body.get("think_novelty_grace", samp_cfg.get("think_novelty_grace"))
        think_novelty_blocks = body.get("think_novelty_blocks", samp_cfg.get("think_novelty_blocks"))
        suffix_spec = body.get("suffix_spec", st.config.get("suffix_spec"))
        adaptive_blk = body.get("adaptive_blk", st.config.get("adaptive_blk"))
        prefix_cache = body.get("prefix_cache", st.config.get("prefix_cache"))

        think_budget = body.get("reasoning_budget_tokens")
        if think_budget is None:
            think_budget = body.get("thinking_budget_tokens")
        if think_budget is None:
            think_budget = auto_budget if auto_budget is not None else st.config.get("thinking_budget_tokens")
        answer_reserve = body.get("answer_reserve_tokens", st.config.get("answer_reserve_tokens"))
        repeat_stop = int(body.get("repeat_stop_tokens", st.config.get("repeat_stop_tokens", 256)))
        close_retry = bool(body.get("reasoning_close_retry", st.config.get("reasoning_close_retry", True)))
        stream = bool(body.get("stream", False))

        stop_seqs: List[str] = []
        raw_stop = body.get("stop")
        if isinstance(raw_stop, str) and raw_stop:
            stop_seqs = [raw_stop]
        elif isinstance(raw_stop, list):
            stop_seqs = [str(s) for s in raw_stop if s]

        stop_tokens = [st.tokenizer.eos_token_id]
        if st.tokenizer.eot_token_id not in stop_tokens:
            stop_tokens.append(st.tokenizer.eot_token_id)

        gen_params: Dict[str, Any] = {
            "max_tokens": max(1, max_tokens),
            "temp": temp,
            "think_temp": think_temp,
            "ans_temp": ans_temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "penalty_last_n": penalty_last_n,
            "seed": seed,
            "stop_tokens": stop_tokens,
            "thinking_budget_tokens": think_budget,
            "answer_reserve_tokens": answer_reserve,
            "repeat_stop_tokens": repeat_stop,
            "reasoning_close_retry": close_retry,
            "dyntemp_range": dyntemp_range,
            "dyntemp_exp": dyntemp_exp,
            "think_loop_boost": think_loop_boost,
            "think_loop_window": think_loop_window,
            "think_loop_burst_tokens": think_loop_burst_tokens,
            "think_loop_max_bursts": think_loop_max_bursts,
            "think_loop_ngram": think_loop_ngram,
            "think_novelty_min": think_novelty_min,
            "think_novelty_block": think_novelty_block,
            "think_novelty_grace": think_novelty_grace,
            "think_novelty_blocks": think_novelty_blocks,
            "suffix_spec": suffix_spec,
            "adaptive_blk": adaptive_blk,
            "prefix_cache": prefix_cache,
            "session_id": str(body.get("session_id") or self.headers.get("X-Session-Id") or ""),
            "_initial_parser_mode": initial_parser_mode,
        }
        if "_mock_tokens" in body and st.ipc.mock_mode:
            gen_params["_mock_tokens"] = body["_mock_tokens"]
        if "_mock_delay_ms" in body and st.ipc.mock_mode:
            gen_params["_mock_delay_ms"] = body["_mock_delay_ms"]

        chat_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_id = str(body.get("model") or st.model_id)

        if stream:
            self._stream_chat_response(chat_id, created, model_id, prompt_tokens, gen_params, stop_seqs)
        else:
            self._blocking_chat_response(chat_id, created, model_id, prompt_tokens, gen_params, stop_seqs)

    def _emit_sse(self, payload: Any) -> bool:
        try:
            data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _emit_sse_comment(self, comment: str) -> bool:
        try:
            self.wfile.write(f": {comment}\n\n".encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _stream_chat_response(
        self,
        chat_id: str,
        created: int,
        model_id: str,
        prompt_tokens: List[int],
        gen_params: Dict[str, Any],
        stop_seqs: List[str],
    ) -> None:
        st = self.state
        assert st.tokenizer is not None
        try:
            ticket, init_pos = st.scheduler.enqueue()
        except QueueFullError as exc:
            self._send_json(429, {"error": {"message": str(exc), "type": "rate_limit_error"}})
            return

        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        parser = InklingStreamParser(st.tokenizer, initial_mode=str(gen_params.get("_initial_parser_mode", "header")))
        finish_reason = "stop"
        done_ev: Optional[Dict[str, Any]] = None
        acc_content = ""
        n_gen = 0
        was_cancelled = False

        try:
            if init_pos > 0:
                if not self._emit_sse_comment(f"queued position={init_pos} active=1"):
                    was_cancelled = True
                    return
                while not ticket.turn_event.wait(timeout=1.5):
                    qpos = st.scheduler.position(ticket)
                    if not self._emit_sse_comment(f"queued position={qpos} active=1"):
                        was_cancelled = True
                        return

            req_id, q = st.ipc.generate(prompt_tokens, gen_params)
            try:
                # Initial role delta
                if not self._emit_sse({
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }):
                    st.ipc.cancel(req_id)
                    was_cancelled = True
                    return

                while True:
                    try:
                        ev = q.get(timeout=300.0)
                    except queue.Empty:
                        st.ipc.cancel(req_id)
                        was_cancelled = True
                        self._emit_sse({"error": {"message": "Generation timed out"}})
                        break

                    etype = ev.get("event")
                    if etype == "error":
                        self._emit_sse({"error": {"message": str(ev.get("error") or "Engine error")}})
                        break

                    if etype == "tok":
                        n_gen += 1
                        tid = int(ev["token"])
                        parsed_evs = parser.feed_token(tid)
                        cancelled = False
                        for pev in parsed_evs:
                            if pev.kind == "thinking" and pev.text:
                                if not self._emit_sse({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": pev.text}, "finish_reason": None}],
                                }):
                                    cancelled = True
                                    break
                            elif pev.kind == "content" and pev.text:
                                acc_content += pev.text
                                hit_stop = any(s in acc_content for s in stop_seqs) if stop_seqs else False
                                if not self._emit_sse({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {"content": pev.text}, "finish_reason": None}],
                                }):
                                    cancelled = True
                                    break
                                if hit_stop:
                                    st.ipc.cancel(req_id)
                                    finish_reason = "stop"
                                    break
                            elif pev.kind == "tool_call":
                                tc_idx = max(0, len(parser.tool_calls) - 1)
                                finish_reason = "tool_calls"
                                if not self._emit_sse({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": tc_idx,
                                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                                "type": "function",
                                                "function": {
                                                    "name": pev.tool_name,
                                                    "arguments": json.dumps(pev.tool_args, ensure_ascii=False),
                                                },
                                            }]
                                        },
                                        "finish_reason": None,
                                    }],
                                }):
                                    cancelled = True
                                    break
                        if cancelled:
                            st.ipc.cancel(req_id)
                            was_cancelled = True
                            return

                    elif etype == "done":
                        done_ev = ev
                        for pev in parser.finish():
                            if pev.kind == "thinking" and pev.text:
                                self._emit_sse({
                                    "id": chat_id, "object": "chat.completion.chunk",
                                    "created": created, "model": model_id,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": pev.text}, "finish_reason": None}],
                                })
                            elif pev.kind == "content" and pev.text:
                                self._emit_sse({
                                    "id": chat_id, "object": "chat.completion.chunk",
                                    "created": created, "model": model_id,
                                    "choices": [{"index": 0, "delta": {"content": pev.text}, "finish_reason": None}],
                                })
                        break
            finally:
                st.ipc.finish_request(req_id, done_ev)
        finally:
            st.scheduler.release(ticket, cancelled=was_cancelled)

        if n_gen >= gen_params["max_tokens"] and finish_reason == "stop":
            finish_reason = "length"

        lt = st.ipc.last_timings
        self._emit_sse({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": len(prompt_tokens),
                "completion_tokens": n_gen,
                "reasoning_tokens": parser.thinking_tokens,
                "total_tokens": len(prompt_tokens) + n_gen,
            },
            "timings": lt,
        })
        self._emit_sse("[DONE]")

    def _blocking_chat_response(
        self,
        chat_id: str,
        created: int,
        model_id: str,
        prompt_tokens: List[int],
        gen_params: Dict[str, Any],
        stop_seqs: List[str],
    ) -> None:
        st = self.state
        assert st.tokenizer is not None
        parser = InklingStreamParser(st.tokenizer, initial_mode=str(gen_params.get("_initial_parser_mode", "header")))
        thinking_parts: List[str] = []
        content_parts: List[str] = []
        tool_calls_out: List[Dict[str, Any]] = []
        done_ev: Optional[Dict[str, Any]] = None
        n_gen = 0
        finish_reason = "stop"

        try:
            ticket, _ = st.scheduler.enqueue()
        except QueueFullError as exc:
            self._send_json(429, {"error": {"message": str(exc), "type": "rate_limit_error"}})
            return

        was_cancelled = False
        try:
            if not ticket.turn_event.wait(timeout=300.0):
                was_cancelled = True
                self._send_json(503, {"error": {"message": "Timed out waiting in request queue"}})
                return

            req_id, q = st.ipc.generate(prompt_tokens, gen_params)
            try:
                while True:
                    try:
                        ev = q.get(timeout=300.0)
                    except queue.Empty:
                        st.ipc.cancel(req_id)
                        was_cancelled = True
                        self._send_json(504, {"error": {"message": "Generation timed out"}})
                        return
                    etype = ev.get("event")
                    if etype == "error":
                        self._send_json(500, {"error": {"message": str(ev.get("error") or "Engine error")}})
                        return
                    if etype == "tok":
                        n_gen += 1
                        for pev in parser.feed_token(int(ev["token"])):
                            if pev.kind == "thinking":
                                thinking_parts.append(pev.text)
                            elif pev.kind == "content":
                                content_parts.append(pev.text)
                                if stop_seqs:
                                    joined = "".join(content_parts)
                                    if any(s in joined for s in stop_seqs):
                                        st.ipc.cancel(req_id)
                                        break
                            elif pev.kind == "tool_call":
                                finish_reason = "tool_calls"
                                tool_calls_out.append({
                                    "id": f"call_{uuid.uuid4().hex[:12]}",
                                    "type": "function",
                                    "function": {
                                        "name": pev.tool_name,
                                        "arguments": json.dumps(pev.tool_args, ensure_ascii=False),
                                    },
                                })
                    elif etype == "done":
                        done_ev = ev
                        for pev in parser.finish():
                            if pev.kind == "thinking":
                                thinking_parts.append(pev.text)
                            elif pev.kind == "content":
                                content_parts.append(pev.text)
                        break
            finally:
                st.ipc.finish_request(req_id, done_ev)
        finally:
            st.scheduler.release(ticket, cancelled=was_cancelled)

        content_str = "".join(content_parts)
        for s in stop_seqs:
            idx = content_str.find(s)
            if idx != -1:
                content_str = content_str[:idx]
        if n_gen >= gen_params["max_tokens"] and finish_reason == "stop":
            finish_reason = "length"

        msg: Dict[str, Any] = {"role": "assistant", "content": content_str}
        thinking_str = "".join(thinking_parts)
        if thinking_str:
            msg["reasoning_content"] = thinking_str
        if tool_calls_out:
            msg["tool_calls"] = tool_calls_out

        self._send_json(200, {
            "id": chat_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": len(prompt_tokens),
                "completion_tokens": n_gen,
                "reasoning_tokens": parser.thinking_tokens,
                "total_tokens": len(prompt_tokens) + n_gen,
            },
            "timings": st.ipc.last_timings,
        })


class InklingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], state: InklingServerState) -> None:
        self.state = state
        super().__init__(server_address, InklingHTTPHandler)


# ---------------------------------------------------------------------------
# Headless Self-Test (Zero GPU Touch)
# ---------------------------------------------------------------------------

def run_self_test(gguf_path: Optional[str] = None) -> int:
    import urllib.request

    passed = 0
    failed = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {label}" + (f" ({detail})" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {label}" + (f" ({detail})" if detail else ""))

    model_path = gguf_path or "models/Inkling-2-Mini/Inkling-2-Mini-P6000-Optimum.gguf"
    tok = InklingTokenizer(model_path) if os.path.isfile(model_path) else None
    check("Tokenizer ready for server self-test", tok is not None, model_path)

    cfg = {
        "model": model_path,
        "model_name": "inkling-2-mini-pascal-mock",
        "max_ctx": 32768,
        "kv8": False,
        "dspark": "mock-dspark.gguf",
    }
    ipc = EngineIPCClient(cfg, mock_mode=True)
    init_res = ipc.start_and_init()
    check("Mock IPC init contract", init_res.get("ok") is True and init_res.get("n_vocab") == 200058)

    state = InklingServerState(cfg, tok, ipc, api_key="", host="127.0.0.1", port=0)
    srv = InklingHTTPServer(("127.0.0.1", 0), state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/health", timeout=3) as r:
            health = json.loads(r.read().decode())
        check("GET /health", health.get("ready") is True and health.get("max_context") == 32768, health.get("driver", ""))

        with opener.open(f"{base}/v1/models", timeout=3) as r:
            models = json.loads(r.read().decode())
        check("GET /v1/models", len(models.get("data", [])) == 1)

        with opener.open(f"{base}/metrics", timeout=3) as r:
            metrics_txt = r.read().decode()
        check("GET /metrics (Prometheus)", "inkling_engine_ready 1" in metrics_txt)

        with opener.open(f"{base}/api/driver-check", timeout=3) as r:
            drv = json.loads(r.read().decode())
        check("GET /api/driver-check", "status" in drv and "nvdriver_linux_url" in drv, drv.get("badge", ""))

        # Test streaming /v1/chat/completions SSE
        if tok is not None:
            mock_seq = tok.encode(
                "<|message_model|><|content_thinking|>Compute 2+2=4.<|end_message|>"
                "<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>",
                parse_special=True,
            )
            req_body = json.dumps({
                "model": "inkling-2-mini-pascal-mock",
                "stream": True,
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "2+2?"}],
                "_mock_tokens": mock_seq,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            rc_acc, c_acc, got_done, got_acc = "", "", False, 0.0
            with opener.open(req, timeout=5) as r:
                for raw in r:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        got_done = True
                        break
                    obj = json.loads(data)
                    if "timings" in obj:
                        got_acc = float(obj["timings"].get("dspark_acc", 0.0))
                    ch = (obj.get("choices") or [{}])[0].get("delta") or {}
                    rc_acc += ch.get("reasoning_content", "")
                    c_acc += ch.get("content", "")
            check(
                "POST /v1/chat/completions SSE (thinking + content + DSpark timings)",
                rc_acc == "Compute 2+2=4." and c_acc == "4" and got_done and got_acc > 0.7,
                f"rc={rc_acc!r}, c={c_acc!r}, dspark_acc={got_acc}",
            )

            # Concurrent multi-request SSE queue test (2 concurrent clients + queued SSE comment heartbeat)
            conc_results: List[Dict[str, Any]] = [{}, {}]

            def run_conc(idx: int, delay_ms: int) -> None:
                body_c = json.dumps({
                    "model": "inkling-2-mini-pascal-mock",
                    "stream": True,
                    "session_id": f"sess-{idx}",
                    "reasoning_effort": "medium",
                    "messages": [{"role": "user", "content": f"2+2? #{idx}"}],
                    "_mock_tokens": mock_seq,
                    "_mock_delay_ms": delay_ms,
                }).encode("utf-8")
                req_c = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=body_c,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                saw_q = False
                c_txt = ""
                done_c = False
                with opener.open(req_c, timeout=8) as resp_c:
                    for raw_l in resp_c:
                        s = raw_l.decode("utf-8").strip()
                        if s.startswith(": queued"):
                            saw_q = True
                        elif s.startswith("data: "):
                            d = s[6:]
                            if d == "[DONE]":
                                done_c = True
                                break
                            o = json.loads(d)
                            ch0 = (o.get("choices") or [{}])[0].get("delta") or {}
                            c_txt += ch0.get("content", "")
                conc_results[idx] = {"done": done_c, "content": c_txt, "queued_comment": saw_q}

            t1 = threading.Thread(target=run_conc, args=(0, 15))
            t2 = threading.Thread(target=run_conc, args=(1, 5))
            t1.start()
            time.sleep(0.03)
            t2.start()
            t1.join(timeout=8)
            t2.join(timeout=8)
            qstats = state.scheduler.stats()
            check(
                "Concurrent multi-request SSE queue (FIFO + keep-alive comment + zero stuck queue)",
                conc_results[0].get("done") is True
                and conc_results[1].get("done") is True
                and conc_results[0].get("content") == "4"
                and conc_results[1].get("content") == "4"
                and conc_results[1].get("queued_comment") is True
                and qstats["queue_depth"] == 0
                and qstats["total_queued"] >= 1,
                f"r0={conc_results[0]}, r1={conc_results[1]}, qstats={qstats}",
            )

        # Test /api/skills & /api/skills/exec + parallel tool_calls + tool_choice
        with opener.open(f"{base}/api/skills", timeout=3) as r:
            sk_info = json.loads(r.read().decode())
        check("GET /api/skills (4 read-only built-in skills)", len(sk_info.get("skills", [])) == 4)

        sk_req = urllib.request.Request(
            f"{base}/api/skills/exec",
            data=json.dumps({"name": "python_ast_check", "arguments": {"code": "x = 1 + 2"}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(sk_req, timeout=3) as r:
            sk_res = json.loads(r.read().decode())
        check("POST /api/skills/exec (python_ast_check)", sk_res.get("ok") is True and sk_res.get("valid") is True)

        if tok is not None:
            tool_seq = tok.encode(
                '<|message_model|>get_gpu_telemetry<|content_invoke_tool_json|>{"name":"get_gpu_telemetry","args":{"gpu":0}}<|end_message|>'
                '<|message_model|>get_gpu_telemetry<|content_invoke_tool_json|>{"name":"get_gpu_telemetry","args":{"gpu":1}}<|end_message|>'
                "<|content_model_end_sampling|>",
                parse_special=True,
            )
            tc_req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "inkling-2-mini-pascal-mock",
                    "stream": False,
                    "use_builtin_skills": True,
                    "tool_choice": {"type": "function", "function": {"name": "get_gpu_telemetry"}},
                    "messages": [{"role": "user", "content": "Read both GPUs"}],
                    "_mock_tokens": tool_seq,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(tc_req, timeout=5) as r:
                tc_resp = json.loads(r.read().decode())
            ch0 = (tc_resp.get("choices") or [{}])[0]
            tcs = (ch0.get("message") or {}).get("tool_calls") or []
            check(
                "POST /v1/chat/completions parallel tool_calls + tool_choice + use_builtin_skills",
                ch0.get("finish_reason") == "tool_calls" and len(tcs) == 2
                and tcs[0]["function"]["name"] == "get_gpu_telemetry",
                f"finish={ch0.get('finish_reason')}, n_tools={len(tcs)}",
            )

        # VRAM Fit calculator sanity across GP102 & GP104
        fit_p6000 = estimate_vram_fit(19.62, ncard=2, max_ctx=131072, kv8=False, dspark_enabled=True, card_vram_mib=24576)
        fit_1080ti = estimate_vram_fit(14.98, ncard=2, max_ctx=65536, kv8=True, dspark_enabled=True, card_vram_mib=11264)
        check(
            "VRAM Fit Meter (2xP6000 & 2x1080Ti)",
            fit_p6000["fits"] and fit_1080ti["fits"] and fit_p6000["total_used_mib"] < 14000,
            f"2xP6000={fit_p6000['total_used_mib']}MiB, 2x1080Ti={fit_1080ti['total_used_mib']}MiB",
        )
    finally:
        srv.shutdown()
        srv.server_close()

    print(f"front.server self-test: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="sfnx-inkling2-pascal OpenAI HTTP Frontend")
    ap.add_argument("--config", default="", help="Path to serve/*.json preset file")
    ap.add_argument("--model", default="", help="Override model GGUF path")
    ap.add_argument("--dspark", default="", help="Override DSpark drafter GGUF path")
    ap.add_argument("--host", default="", help=f"Bind host (default {DEFAULT_HOST})")
    ap.add_argument("--port", type=int, default=0, help=f"Bind port (default {DEFAULT_PORT})")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--max-ctx", type=int, default=0, help="Override max context length")
    ap.add_argument("--kv8", action="store_true", help="Enable INT8 KV cache")
    ap.add_argument("--mock", action="store_true", help="Run with mock IPC backend (no GPU)")
    ap.add_argument("--self-test", action="store_true", help="Run offline HTTP + IPC self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.model or None)

    cfg: Dict[str, Any] = {}
    if args.config:
        cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if args.model:
        cfg["model"] = args.model
    if args.dspark:
        cfg["dspark"] = args.dspark
    if args.max_ctx > 0:
        cfg["max_ctx"] = args.max_ctx
    if args.kv8:
        cfg["kv8"] = True

    host = args.host or str(cfg.get("host") or DEFAULT_HOST)
    port = args.port or int(cfg.get("port") or DEFAULT_PORT)
    api_key = args.api_key or str(cfg.get("api_key") or os.environ.get("INKLING_API_KEY", ""))

    model_path = str(cfg.get("model") or "")
    if not model_path:
        sys.stderr.write("Error: --config with 'model' or --model <gguf> is required.\n")
        return 2

    sys.stderr.write(f"[front] Loading GGUF tokenizer from {model_path} ...\n")
    tokenizer = InklingTokenizer(model_path)
    sys.stderr.write(
        f"[front] Tokenizer ready: vocab={tokenizer.vocab_size}, eos={tokenizer.eos_token_id}, pre={tokenizer.pre_type}\n"
    )

    ipc = EngineIPCClient(cfg, mock_mode=args.mock)
    sys.stderr.write("[front] Starting bin/sfnx-inkling engine via JSON-line IPC ...\n")
    init_res = ipc.start_and_init()
    sys.stderr.write(
        f"[front] Engine ready: transport={init_res.get('transport')} driver={init_res.get('driver')} "
        f"vram_used={init_res.get('vram_used_mib')}\n"
    )

    state = InklingServerState(cfg, tokenizer, ipc, api_key=api_key, host=host, port=port)
    srv = InklingHTTPServer((host, port), state)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        sys.stderr.write("\n[front] Shutting down sfnx-inkling2-pascal server...\n")
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    sys.stderr.write(f"[front] Inkling 2 Pascal Studio & OpenAI API live at http://{host}:{port}/\n")
    try:
        srv.serve_forever()
    finally:
        ipc.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
