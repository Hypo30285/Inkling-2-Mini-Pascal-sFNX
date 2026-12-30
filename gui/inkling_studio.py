#!/usr/bin/env python3
"""Cross-Platform Zero-Dependency Tkinter Studio GUI for sfnx-inkling2-pascal.

Runs natively on Windows (10/11) and minimal Linux using only Python 3 stdlib
+ built-in tkinter/ttk (zero Electron, zero Node.js, zero pip packages!).

Feature parity with native C++17/GTK3 gui/inkling_studio.cpp:
  - Top control strip: Inkling-2 Effort (none..max), Show Think, Sidecar,
    Pop Out Agent Bus, Pin always-on-top, Dark/Light theme toggle
  - Mode bar: All 9 GP104 & GP102 presets + Apply + Stop Server
  - Ornith-style live Hardware Telemetry Strip: per-GPU VRAM bar + Temp + Watts,
    Driver/P2P badge, Decode/Prefill tok/s, DSpark acceptance %
  - 4-Tab Notebook:
      1) Chat (streaming SSE with [Thinking] blocks, per-turn speed footer, chips)
      2) Advanced Settings (Live VRAM Fit Meter + all 4 grouped sections +
         Save Custom Profile / Apply & Restart Server / Reset Defaults)
      3) System Prompt (persistent prompt + presets)
      4) Guide & Driver Check (live Pascal driver check + mandatory nvdriver/580
         warning + Open Browser Studio button)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVE_DIR = os.path.join(REPO_ROOT, "serve")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8098

EFFORT_OPTIONS: List[Tuple[str, str, float]] = [
    ("none",    "Effort: none (0.0)",    0.0),
    ("minimal", "Effort: minimal (0.1)", 0.1),
    ("low",     "Effort: low (0.2)",     0.2),
    ("medium",  "Effort: medium (0.7)",  0.7),
    ("high",    "Effort: high (0.9)",    0.9),
    ("xhigh",   "Effort: xhigh (0.99)",  0.99),
    ("max",     "Effort: max (0.99)",    0.99),
]

PRESET_OPTIONS: List[Tuple[str, str]] = [
    ("2xp6000-pf-opt",   "2x Quadro P6000/P40 (48G) · Kraken Wave 2 Loop-Aware PF-Optimum + DSpark (262K)"),
    ("2xp6000-pf-q4_1",  "2x Quadro P6000/P40 (48G) · Kraken Wave 2 PF-Q4_1 + DSpark (262K)"),
    ("2xp6000-pf-q8_0",  "2x Quadro P6000/P40 (48G) · Kraken Wave 2 PF-Q8_0 + DSpark (131K)"),
    ("2xp6000-opt",      "2x Quadro P6000/P40 (48G) · P6000-Optimum + DSpark (262K)"),
    ("2xp6000-q8_0",     "2x Quadro P6000/P40 (48G) · Pure Q8_0 + DSpark (131K)"),
    ("2xp6000-q4_1",     "2x Quadro P6000/P40 (48G) · GP104-Q4_1 + DSpark (262K)"),
    ("1xp6000-opt",      "1x Quadro P6000/P40 (24G) · P6000-Optimum + KV8 (64K)"),
    ("2xp5000-q8_0",     "2x Quadro P5000 (32G) · Pure Q8_0 + KV8 + DSpark (32K)"),
    ("1xp5000-q4_0",     "1x Quadro P5000 (16G) · GP104-Q4_0 + ExpertCache (32K)"),
    ("2x1080ti-pf-q4_1", "2x GTX 1080 Ti / Titan Xp · Kraken Wave 2 PF-Q4_1 + DSpark (64K, nvdriver)"),
    ("2x1080ti-q4_1",    "2x GTX 1080 Ti / Titan Xp · GP104-Q4_1 + DSpark (64K, nvdriver)"),
    ("4x8gb-gp104-q4_1", "4x 8GB GP104 (1070/1080/P4000) · GP104-Q4_1 + DSpark (64K)"),
    ("2x8gb-gp104-q4_0", "2x 8GB GP104 (1070/1080/P4000) · GP104-Q4_0 + ExpertCache (32K)"),
]

MODEL_SIZE_PROFILES: List[Tuple[str, float]] = [
    ("Inkling-2-Mini PF-Q8_0 / Q8_0 (25.91 GiB)", 25.91),
    ("Inkling-2-Mini-Q6_K (21.88 GiB)", 21.88),
    ("Inkling-2-Mini-P6000-Optimum (19.62 GiB)", 19.62),
    ("Inkling-2-Mini PF-P6000-Optimum Loop-Aware (18.61 GiB)", 18.61),
    ("Inkling-2-Mini PF-Q4_1 v2 / GP104-Q4_1 (14.98 GiB)", 14.98),
    ("Inkling-2-Mini PF-Q4_1 Legacy F32-head (17.13 GiB)", 17.13),
    ("Inkling-2-Mini-Pascal-GP104-Q4_0 (14.51 GiB)", 14.51),
]

DEFAULT_SYS_PROMPT = (
    "You are Inkling-2-Mini running locally on NVIDIA Pascal sm_61 GPUs via "
    "sfnx-inkling2-pascal. Be accurate, concise, and direct."
)

SYS_PRESETS: List[Tuple[str, str]] = [
    ("Default Engineering", DEFAULT_SYS_PROMPT),
    ("Pascal CUDA Expert", "You are a senior NVIDIA Pascal sm_61 CUDA & C++17 systems engineer. Provide exact, verified code."),
    ("Strict JSON", "Return valid RFC-8259 JSON only without markdown fences or extra prose."),
    ("Deep Math", "Solve mathematically step-by-step and double-check all arithmetic before concluding."),
]

PASCAL_GUIDE_TEXT = """⚠️ MANDATORY NVIDIA PASCAL (sm_61) DRIVER REQUIREMENT
═══════════════════════════════════════════════════════════════════════════
1. Current NVIDIA drivers (590+ / R595+) WILL NOT WORK with Pascal (sm_61).
   You MUST use CUDA 12.8 or 12.9 (< 13.0).

2. Multi-GPU GeForce GTX / Titan (GTX 1070, GTX 1080, GTX 1080 Ti, Titan Xp)
   MUST use nvdriver to enable direct BAR1 P2P:
     • Linux   : https://github.com/nvdriver/nvdriver
     • Windows : https://github.com/nvdriver/nvdriver-windows
   Hardware-verified on dual GTX 1080 Ti running Qwen4-35B-A3B-Pascal-GP102-sFNX-Race
   at >110 tok/s in Q4.

3. Factory NVIDIA 580 LTS drivers are supported ONLY for Quadro / Tesla cards
   (P4000, P5000, P6000, P40) or single-GPU Pascal setups.

⚡ INKLING 2 PASCAL STUDIO (Cross-Platform Python Tkinter · Zero Extra Deps)
═══════════════════════════════════════════════════════════════════════════
• Works on Windows 10/11 and minimal Linux with standard Python 3 + tkinter.
• Connects to OpenAI HTTP server on http://127.0.0.1:8098 (never collides
  with Q4R on :8099). Browser Studio UI is also live at the same URL.
• Inkling-2 Reasoning Effort Map:
    none (0.0) · minimal (0.1) · low (0.2) · medium (0.7)
    high (0.9) · xhigh (0.99) · max (0.99)
"""


# ---------------------------------------------------------------------------
# Portable Data Directory & Settings Model
# ---------------------------------------------------------------------------

def studio_data_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "InklingStudio")
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return os.path.join(xdg, "inkling-studio")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "inkling-studio")


def default_bus_path() -> str:
    env_p = os.environ.get("SFNX_AGENT_BUS_PATH")
    if env_p:
        return env_p
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "z420_agent_bus", "bus.jsonl")
    xdg = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(xdg, "z420_agent_bus", "bus.jsonl")


@dataclass
class AdvancedSettings:
    # 1. Model & Speculation
    model: str = "models/Inkling-2-Mini/Inkling-2-Mini-P6000-Optimum.gguf"
    model_size_gib: float = 19.62
    dspark_enabled: bool = True
    dspark: str = "models/Inkling-2-Mini/dspark-Inkling-2-Mini-Z420-Q8_0.gguf"
    dspark_block: int = 8
    dspark_p_min: float = 0.0
    dspark_p_cum: float = 0.45
    min_drafts: int = 1
    dspark_w1_vram: str = "auto"
    dspark_graphs: bool = True
    vhead_6p2: bool = True
    dspark_fasthead: int = 0
    loop_passes: int = 0
    suffix_spec: bool = True
    adaptive_blk: bool = True
    prefix_cache: bool = True
    cuda_graphs: bool = True
    phase_trace: bool = False

    # 2. Context & KV
    max_ctx: int = 262144
    kv8: bool = False
    batch_lanes: int = 1
    pf_c: int = 128

    # 3. Sampling & Decoding (verified 100% 1-shot coding accuracy recipe)
    temperature: float = 0.0
    think_temperature: float = 0.6
    answer_temperature: float = 0.0
    dyntemp_range: float = 0.0
    dyntemp_exp: float = 1.0
    think_loop_boost: float = 0.25
    think_loop_window: int = 8192
    think_novelty_min: float = 0.28
    think_novelty_grace: int = 1024
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    penalty_last_n: int = 4096
    max_tokens: int = 32768
    thinking_budget_tokens: int = 24576
    seed: int = 0
    stop_seqs: str = ""
    tool_calling: bool = True
    structured_json: bool = False

    # 4. Pascal Hardware & P2P
    cuda_visible_devices: str = "0,1"
    ncard: int = 2
    card_vram_mib: int = 24576
    p2p_mode: str = "auto"
    ring_f32: bool = False
    gpu_reserve_mib: int = 1536
    expert_ram_gib: float = -1.0
    arena: bool = False
    route_profile: str = ""
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    api_key: str = ""

    def to_serve_json(self) -> Dict[str, Any]:
        return {
            "id": "custom-studio",
            "label": "Custom Inkling 2 Studio Profile",
            "exe": "bin/sfnx-inkling.exe" if os.name == "nt" else "bin/sfnx-inkling",
            "model": self.model,
            "model_size_gib": self.model_size_gib,
            "dspark_enabled": self.dspark_enabled,
            "dspark": self.dspark,
            "dspark_block": self.dspark_block,
            "dspark_p_min": self.dspark_p_min,
            "dspark_p_cum": self.dspark_p_cum,
            "min_drafts": self.min_drafts,
            "dspark_w1_vram": self.dspark_w1_vram,
            "dspark_graphs": self.dspark_graphs,
            "vhead_6p2": self.vhead_6p2,
            "dspark_fasthead": self.dspark_fasthead,
            "loop_passes": self.loop_passes,
            "suffix_spec": self.suffix_spec,
            "adaptive_blk": self.adaptive_blk,
            "prefix_cache": self.prefix_cache,
            "cuda_graphs": self.cuda_graphs,
            "phase_trace": self.phase_trace,
            "max_ctx": self.max_ctx,
            "kv8": self.kv8,
            "batch_lanes": self.batch_lanes,
            "pf_c": self.pf_c,
            "ncard": self.ncard,
            "card_vram_mib": self.card_vram_mib,
            "cuda_visible_devices": self.cuda_visible_devices,
            "p2p_mode": self.p2p_mode,
            "ring_f32": self.ring_f32,
            "gpu_reserve_mib": self.gpu_reserve_mib,
            "expert_ram_gib": self.expert_ram_gib,
            "arena": self.arena,
            "route_profile": self.route_profile,
            "host": self.host,
            "port": self.port,
            "max_tokens": self.max_tokens,
            "thinking_budget_tokens": self.thinking_budget_tokens,
            "stop_seqs": self.stop_seqs,
            "tool_calling": self.tool_calling,
            "structured_json": self.structured_json,
            "sampling": {
                "temperature": self.temperature,
                "think_temperature": self.think_temperature,
                "answer_temperature": self.answer_temperature,
                "dyntemp_range": self.dyntemp_range,
                "dyntemp_exp": self.dyntemp_exp,
                "think_loop_boost": self.think_loop_boost,
                "think_loop_window": self.think_loop_window,
                "think_novelty_min": self.think_novelty_min,
                "think_novelty_grace": self.think_novelty_grace,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "min_p": self.min_p,
                "repeat_penalty": self.repeat_penalty,
                "presence_penalty": self.presence_penalty,
                "frequency_penalty": self.frequency_penalty,
                "penalty_last_n": self.penalty_last_n,
                "seed": self.seed,
            },
        }

    @classmethod
    def from_serve_json(cls, data: Dict[str, Any]) -> "AdvancedSettings":
        s = cls()
        samp = data.get("sampling") or {}
        for f in dataclasses.fields(cls):
            if f.name in data:
                setattr(s, f.name, data[f.name])
            elif f.name in samp:
                setattr(s, f.name, samp[f.name])
        return s


# ---------------------------------------------------------------------------
# Pure Logic: VRAM Fit Meter, Pascal Driver Audit, Telemetry, SSE Parser
# ---------------------------------------------------------------------------

def compute_vram_fit(a: AdvancedSettings) -> Dict[str, Any]:
    ncard = max(1, int(a.ncard))
    weights_card = max(0.0, (float(a.model_size_gib) - 0.48) * 1024.0 / ncard)
    kv_dim = 1024.0 / ncard
    bpe = 1.03125 if a.kv8 else 2.0
    kv_card = (40.0 * 1040.0 * kv_dim * 2.0 * bpe + 8.0 * float(a.max_ctx) * kv_dim * 2.0 * bpe) / (1024.0 * 1024.0)
    ds_card = (335.0 / ncard + 45.0) if a.dspark_enabled else 0.0
    work_card = 340.0
    spill = (float(a.expert_ram_gib) * 1024.0 / ncard) if a.expert_ram_gib > 0.0 else 0.0
    eff_w = max(weights_card - spill, weights_card * 0.25)

    total = round(eff_w + kv_card + ds_card + work_card)
    usable = max(512, int(a.card_vram_mib) - int(a.gpu_reserve_mib))
    pct = min(100.0, max(0.0, 100.0 * total / max(1, int(a.card_vram_mib))))

    if total <= usable:
        fits = True
        mode = f"ExpertCache ({a.expert_ram_gib:.1f} GiB RAM)" if a.expert_ram_gib > 0 else "100% VRAM"
    else:
        need_ram = round(((total - usable) * ncard) / 1024.0 + 0.5, 1)
        if need_ram <= a.model_size_gib * 0.72:
            fits = True
            mode = f"Auto ExpertCache (~{need_ram:.1f} GiB RAM)"
        else:
            fits = False
            mode = "OVER VRAM — lower ctx/quant or add GPUs"

    return {
        "fits": fits,
        "mode": mode,
        "weights_mib": round(eff_w),
        "kv_mib": round(kv_card),
        "dspark_mib": round(ds_card),
        "workspace_mib": round(work_card),
        "total_used_mib": total,
        "free_after_mib": int(a.card_vram_mib) - total,
        "used_pct": round(pct, 1),
    }


def query_nvidia_gpus() -> List[Dict[str, Any]]:
    exe = "nvidia-smi.exe" if os.name == "nt" else "nvidia-smi"
    cmd = [
        exe,
        "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        kwargs: Dict[str, Any] = {"stderr": subprocess.DEVNULL, "timeout": 2.5}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(cmd, **kwargs).decode("utf-8", errors="replace")
    except Exception:
        return []
    gpus: List[Dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "used_mib": int(float(parts[2])),
                "total_mib": int(float(parts[3])),
                "temp_c": int(float(parts[4])) if parts[4] not in ("", "N/A", "[N/A]") else 0,
                "power_w": round(float(parts[5]), 1) if parts[5] not in ("", "N/A", "[N/A]") else 0.0,
                "driver_version": parts[6] if len(parts) > 6 else "",
            })
        except ValueError:
            continue
    return gpus


def classify_pascal_driver(
    gpus: List[Dict[str, Any]],
    driver_ver: str,
    is_nvdriver: bool,
    cuda_ver: str = "",
) -> Dict[str, Any]:
    major = int(re.match(r"^(\d+)", driver_ver).group(1)) if re.match(r"^(\d+)", driver_ver or "") else 0
    has_geforce = any(any(t in g["name"].upper() for t in ("GEFORCE", "GTX", "TITAN")) for g in gpus)
    has_quadro = any(any(t in g["name"].upper() for t in ("QUADRO", "TESLA")) for g in gpus)
    multi = len(gpus) > 1

    if not gpus:
        status, badge = "warn", "NO GPU"
        summary = "No NVIDIA GPUs reported by nvidia-smi."
    elif major >= 590:
        status, badge = "error", f"UNSUPPORTED {driver_ver} (590+)"
        summary = (
            "ERROR: NVIDIA 590+ / R595+ WILL NOT WORK with Pascal (sm_61). "
            "Use nvdriver (multi-GPU GeForce/Titan) or Factory NVIDIA 580 LTS (Quadro/Tesla or 1x GPU) + CUDA 12.8/12.9."
        )
    elif is_nvdriver:
        status, badge = "ok", f"nvdriver {driver_ver or '(nvidia_rs)'}"
        summary = "OK: nvdriver active — full direct BAR1 P2P supported on Pascal GPUs."
    elif multi and has_geforce:
        status, badge = "warn", f"FACTORY {driver_ver} (NEED nvdriver)"
        summary = (
            "WARNING: Multi-GPU GeForce GTX/Titan MUST use nvdriver "
            "(https://github.com/nvdriver/nvdriver on Linux, https://github.com/nvdriver/nvdriver-windows on Windows)."
        )
    elif 550 <= major < 590 and (has_quadro or not multi):
        status = "ok"
        badge = f"NVIDIA {driver_ver} LTS ({'Quadro/Tesla' if has_quadro else '1x GPU'})"
        summary = f"OK: Factory NVIDIA {driver_ver} LTS supported for {'Quadro/Tesla' if has_quadro else 'single-GPU Pascal'}."
    else:
        status, badge = "warn", f"Driver {driver_ver or 'unknown'}"
        summary = "Verify CUDA 12.8/12.9 (< 13.0) and Pascal driver compatibility."

    if cuda_ver:
        m = re.match(r"^(\d+)", cuda_ver)
        if m and int(m.group(1)) >= 13:
            status = "error"
            summary += f" | ERROR: CUDA {cuda_ver} unsupported (requires CUDA 12.8/12.9 < 13.0)."
    return {"status": status, "badge": badge, "driver_ver": driver_ver, "cuda_ver": cuda_ver, "summary": summary}


def run_live_driver_audit(gpus: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if gpus is None:
        gpus = query_nvidia_gpus()
    is_nvdriver = False
    if os.name != "nt":
        for p in ("/proc/driver/nvidia/version", "/proc/modules"):
            try:
                txt = open(p, "r", encoding="utf-8", errors="replace").read().lower()
                if "nvdriver" in txt or "nvidia_rs" in txt:
                    is_nvdriver = True
                    break
            except OSError:
                pass
    drv = gpus[0]["driver_version"] if gpus else ""
    cuda_ver = ""
    nvcc_cands = []
    for env_k in ("CUDA", "CUDA_HOME", "CUDA_PATH"):
        ev = os.environ.get(env_k, "").strip()
        if ev:
            nvcc_cands.append(os.path.join(ev, "bin", "nvcc.exe" if os.name == "nt" else "nvcc"))
    nvcc_cands.extend([
        "/usr/local/cuda-12.9/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "nvcc.exe" if os.name == "nt" else "nvcc",
    ])
    for cand in nvcc_cands:
        try:
            out = subprocess.check_output([cand, "--version"], stderr=subprocess.DEVNULL, timeout=2.0).decode()
            m = re.search(r"release\s+(\d+\.\d+)", out)
            if m:
                cuda_ver = m.group(1)
                break
        except Exception:
            continue
    return classify_pascal_driver(gpus, drv, is_nvdriver, cuda_ver)


def parse_sse_event_json(raw_data: str) -> Dict[str, Any]:
    obj = json.loads(raw_data)
    out: Dict[str, Any] = {"content": "", "reasoning": "", "tool_calls": [], "timings": None, "usage": None, "error": ""}
    if "error" in obj:
        err = obj["error"]
        out["error"] = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        return out
    if "timings" in obj:
        out["timings"] = obj["timings"]
    if "usage" in obj:
        out["usage"] = obj["usage"]
    choices = obj.get("choices") or []
    if choices:
        delta = choices[0].get("delta") or {}
        out["reasoning"] = delta.get("reasoning_content") or ""
        out["content"] = delta.get("content") or ""
        if isinstance(delta.get("tool_calls"), list):
            out["tool_calls"] = delta["tool_calls"]
    return out


def parse_bus_jsonl(path: str, limit: int = 80) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    msgs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and (obj.get("from") or obj.get("body")):
                    msgs.append(obj)
            except json.JSONDecodeError:
                continue
    return msgs[-limit:]


def _http_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------------------
# Tkinter Studio Application (Lazy Tkinter Import for Headless Compatibility)
# ---------------------------------------------------------------------------

def launch_tkinter_gui(args: argparse.Namespace) -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
    except ImportError as exc:
        sys.stderr.write(
            f"Error: tkinter is not available ({exc}).\n"
            "On Ubuntu/Debian Linux install it via: sudo apt install python3-tk\n"
            "Or use the native Linux GTK3 binary (./bin/inkling-studio) or Browser UI (http://127.0.0.1:8098/).\n"
        )
        return 1

    class InklingTkStudio:
        def __init__(self, root: tk.Tk) -> None:
            self.root = root
            self.root.title("⚡ Inkling 2 Pascal Studio (Python / Tkinter)")
            self.root.geometry("960x820")

            self.dark_theme = True
            self.pinned = bool(args.pin)
            self.generating = False
            self.cancel_flag = False
            self.sidecar_open = False
            self.popout_win: Optional[tk.Toplevel] = None
            self.local_server_proc: Optional[subprocess.Popen[Any]] = None
            self.history: List[Dict[str, str]] = []
            self.last_reply = ""
            self.detected_model = args.model if args.model != "auto" else "inkling-2-mini-pascal"
            self.bus_path = args.bus_file or default_bus_path()

            self.adv = self._load_saved_profile()
            self.adv.host = args.host
            self.adv.port = args.port
            if args.api_key:
                self.adv.api_key = args.api_key

            if self.pinned:
                self.root.attributes("-topmost", True)

            self.style = ttk.Style(self.root)
            try:
                self.style.theme_use("clam")
            except Exception:
                pass

            self._build_ui()
            self._apply_theme()
            self._refresh_vram_fit()
            self._refresh_driver_check()
            self._poll_telemetry()

        def _profile_file(self) -> str:
            os.makedirs(studio_data_dir(), exist_ok=True)
            return os.path.join(studio_data_dir(), "custom_profile.json")

        def _sys_prompt_file(self) -> str:
            os.makedirs(studio_data_dir(), exist_ok=True)
            return os.path.join(studio_data_dir(), "system_prompt.txt")

        def _load_saved_profile(self) -> AdvancedSettings:
            p = self._profile_file()
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        return AdvancedSettings.from_serve_json(json.load(f))
                except Exception:
                    pass
            return AdvancedSettings()

        def _load_sys_prompt(self) -> str:
            p = self._sys_prompt_file()
            if os.path.isfile(p):
                txt = open(p, "r", encoding="utf-8", errors="replace").read().strip()
                if txt:
                    return txt
            return DEFAULT_SYS_PROMPT

        def _build_ui(self) -> None:
            # 1) Top Control Strip
            top = ttk.Frame(self.root, padding=(6, 4))
            top.pack(fill="x")
            self.effort_var = tk.StringVar(value=EFFORT_OPTIONS[4][1])
            ttk.Label(top, text="Inkling-2:").pack(side="left", padx=(0, 4))
            self.effort_cb = ttk.Combobox(
                top, textvariable=self.effort_var, state="readonly", width=22,
                values=[o[1] for o in EFFORT_OPTIONS],
            )
            self.effort_cb.pack(side="left", padx=2)
            self.show_think_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(top, text="🧠 Show Think", variable=self.show_think_var).pack(side="left", padx=6)

            self.theme_btn = ttk.Button(top, text="☀️ Light", command=self._toggle_theme)
            self.theme_btn.pack(side="right", padx=2)
            ttk.Button(top, text="📋 Dossier", command=self._open_dossier).pack(side="right", padx=2)
            self.pin_btn = ttk.Button(top, text="📌 Pinned" if self.pinned else "📌 Pin", command=self._toggle_pin)
            self.pin_btn.pack(side="right", padx=2)
            ttk.Button(top, text="🪟 Pop Out", command=self._open_popout).pack(side="right", padx=2)
            self.sidecar_btn = ttk.Button(top, text="📡 Sidecar", command=self._toggle_sidecar)
            self.sidecar_btn.pack(side="right", padx=2)

            # 2) Mode Bar
            mrow = ttk.Frame(self.root, padding=(6, 3))
            mrow.pack(fill="x")
            ttk.Label(mrow, text="Mode:").pack(side="left", padx=(0, 4))
            self.mode_var = tk.StringVar(value=PRESET_OPTIONS[0][1])
            self.mode_cb = ttk.Combobox(
                mrow, textvariable=self.mode_var, state="readonly",
                values=[p[1] for p in PRESET_OPTIONS],
            )
            self.mode_cb.pack(side="left", fill="x", expand=True, padx=2)
            ttk.Button(mrow, text="⚡ Apply", command=self._apply_preset).pack(side="left", padx=3)
            ttk.Button(mrow, text="⏹ Stop Server", command=self._stop_server).pack(side="left", padx=2)

            # 3) Ornith-style Live Hardware Telemetry Strip
            tstrip = ttk.Frame(self.root, padding=(6, 4))
            tstrip.pack(fill="x")
            self.gpu0_lbl = ttk.Label(tstrip, text="GPU 0: probing...")
            self.gpu0_lbl.grid(row=0, column=0, sticky="w", padx=4)
            self.gpu0_pb = ttk.Progressbar(tstrip, maximum=100, length=180)
            self.gpu0_pb.grid(row=1, column=0, sticky="ew", padx=4)

            self.gpu1_lbl = ttk.Label(tstrip, text="GPU 1: n/a")
            self.gpu1_lbl.grid(row=0, column=1, sticky="w", padx=4)
            self.gpu1_pb = ttk.Progressbar(tstrip, maximum=100, length=180)
            self.gpu1_pb.grid(row=1, column=1, sticky="ew", padx=4)

            self.drv_lbl = ttk.Label(tstrip, text="Driver / P2P: checking...")
            self.drv_lbl.grid(row=0, column=2, sticky="w", padx=6)
            self.spd_lbl = ttk.Label(tstrip, text="⚡ – tok/s · PP – | DSpark –")
            self.spd_lbl.grid(row=1, column=2, sticky="w", padx=6)
            tstrip.columnconfigure(0, weight=1)
            tstrip.columnconfigure(1, weight=1)
            tstrip.columnconfigure(2, weight=1)

            # 4) Main Paned: 4-Tab Notebook + Toggleable Agent Bus Sidecar
            self.paned = ttk.Panedwindow(self.root, orient="horizontal")
            self.paned.pack(fill="both", expand=True, padx=4, pady=2)

            self.nb = ttk.Notebook(self.paned)
            self.paned.add(self.nb, weight=3)

            self.sidecar_frame = ttk.Frame(self.paned, padding=4)
            self._build_bus_pane(self.sidecar_frame, is_popout=False)

            self._build_chat_tab()
            self._build_advanced_tab()
            self._build_sysprompt_tab()
            self._build_guide_tab()

            # Footer Status
            self.status_var = tk.StringVar(value=f"Endpoint: http://{self.adv.host}:{self.adv.port}")
            ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=(6, 2)).pack(fill="x")

        def _build_chat_tab(self) -> None:
            tab = ttk.Frame(self.nb, padding=6)
            self.nb.add(tab, text="💬 Chat")

            chips = ttk.Frame(tab)
            chips.pack(fill="x", pady=(0, 4))
            for lbl, txt in (
                ("⚡ C++17 Ring", "Write a fast C++17 lock-free SPSC ring buffer with unit tests."),
                ("🔬 Pascal sm_61", "Explain Pascal sm_61 __dp4a quantization and why Q4_K/Q4_1/Q8_0 outperform FP16."),
                ("🧮 Math Reason", "How many 4-digit integers have strictly increasing digits? Show steps."),
                ("🔍 Bug Audit", "Carefully audit the following code for bugs, races, and edge cases:\n\n"),
            ):
                ttk.Button(chips, text=lbl, command=lambda t=txt: self._insert_chip(t)).pack(side="left", padx=2)

            self.chat_text = scrolledtext.ScrolledText(tab, wrap="word", state="disabled", height=20)
            self.chat_text.pack(fill="both", expand=True)
            self.chat_text.tag_configure("user", font=("TkDefaultFont", 10, "bold"))
            self.chat_text.tag_configure("think", foreground="#78909C", font=("TkFixedFont", 9, "italic"))
            self.chat_text.tag_configure("foot", foreground="#4CAF50", font=("TkFixedFont", 9))
            self.chat_text.tag_configure("err", foreground="#EF5350")

            self.input_text = tk.Text(tab, height=3, wrap="word")
            self.input_text.pack(fill="x", pady=(6, 4))
            self.input_text.bind("<Return>", self._on_enter_key)

            brow = ttk.Frame(tab)
            brow.pack(fill="x")
            self.send_btn = ttk.Button(brow, text="🚀 Send", command=self._send_prompt)
            self.send_btn.pack(side="left", fill="x", expand=True, padx=2)
            self.stop_btn = ttk.Button(brow, text="⏹ Stop", command=self._stop_gen, state="disabled")
            self.stop_btn.pack(side="left", padx=2)
            ttk.Button(brow, text="📋 Copy", command=self._copy_last).pack(side="left", padx=2)
            ttk.Button(brow, text="🧹 Clear", command=self._clear_chat).pack(side="left", padx=2)

            self._append_chat(f"⚡ Inkling 2 Pascal Studio — http://{self.adv.host}:{self.adv.port}/\n\n", "foot")

        def _build_advanced_tab(self) -> None:
            outer = ttk.Frame(self.nb)
            self.nb.add(outer, text="⚙️ Advanced Settings")

            canvas = tk.Canvas(outer, highlightthickness=0)
            vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
            inner = ttk.Frame(canvas, padding=8)
            inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.create_window((0, 0), window=inner, anchor="nw")
            canvas.configure(yscrollcommand=vsb.set)
            canvas.pack(side="left", fill="both", expand=True)
            vsb.pack(side="right", fill="y")
            self.adv_canvas = canvas

            # Live VRAM Fit Meter
            vf = ttk.LabelFrame(inner, text=" 📊 Live Per-Card VRAM Fit Meter ", padding=6)
            vf.pack(fill="x", pady=(0, 8))
            self.vram_fit_pb = ttk.Progressbar(vf, maximum=100)
            self.vram_fit_pb.pack(fill="x", pady=2)
            self.vram_fit_lbl = ttk.Label(vf, text="Calculating...")
            self.vram_fit_lbl.pack(anchor="w")

            # Vars
            a = self.adv
            self.v_model = tk.StringVar(value=a.model)
            self.v_msize = tk.StringVar(value=MODEL_SIZE_PROFILES[2][0])
            self.v_ds_en = tk.BooleanVar(value=a.dspark_enabled)
            self.v_dspark = tk.StringVar(value=a.dspark)
            self.v_dblock = tk.IntVar(value=a.dspark_block)
            self.v_pmin = tk.DoubleVar(value=a.dspark_p_min)
            self.v_pcum = tk.DoubleVar(value=a.dspark_p_cum)
            self.v_mindraft = tk.IntVar(value=a.min_drafts)
            self.v_w1vram = tk.StringVar(value=a.dspark_w1_vram)
            self.v_dsgraphs = tk.BooleanVar(value=a.dspark_graphs)
            self.v_vhead6p2 = tk.BooleanVar(value=a.vhead_6p2)
            self.v_loops = tk.IntVar(value=a.loop_passes)
            self.v_suffix = tk.BooleanVar(value=a.suffix_spec)
            self.v_adaptblk = tk.BooleanVar(value=a.adaptive_blk)
            self.v_pcache = tk.BooleanVar(value=a.prefix_cache)
            self.v_graphs = tk.BooleanVar(value=a.cuda_graphs)
            self.v_phase = tk.BooleanVar(value=a.phase_trace)

            self.v_ctx = tk.IntVar(value=a.max_ctx)
            self.v_kv = tk.StringVar(value="KV8" if a.kv8 else "FP16")
            self.v_batch = tk.IntVar(value=a.batch_lanes)
            self.v_pfc = tk.IntVar(value=a.pf_c)

            self.v_temp = tk.DoubleVar(value=a.temperature)
            self.v_ttemp = tk.DoubleVar(value=a.think_temperature)
            self.v_atemp = tk.DoubleVar(value=a.answer_temperature)
            self.v_dynrange = tk.DoubleVar(value=a.dyntemp_range)
            self.v_dynexp = tk.DoubleVar(value=a.dyntemp_exp)
            self.v_lboost = tk.DoubleVar(value=a.think_loop_boost)
            self.v_lwin = tk.IntVar(value=a.think_loop_window)
            self.v_nmin = tk.DoubleVar(value=a.think_novelty_min)
            self.v_ngrace = tk.IntVar(value=a.think_novelty_grace)
            self.v_topp = tk.DoubleVar(value=a.top_p)
            self.v_topk = tk.IntVar(value=a.top_k)
            self.v_minp = tk.DoubleVar(value=a.min_p)
            self.v_rep = tk.DoubleVar(value=a.repeat_penalty)
            self.v_pres = tk.DoubleVar(value=a.presence_penalty)
            self.v_freq = tk.DoubleVar(value=a.frequency_penalty)
            self.v_lastn = tk.IntVar(value=a.penalty_last_n)
            self.v_maxtok = tk.IntVar(value=a.max_tokens)
            self.v_tbudget = tk.IntVar(value=a.thinking_budget_tokens)
            self.v_seed = tk.IntVar(value=a.seed)
            self.v_stop = tk.StringVar(value=a.stop_seqs)
            self.v_tools = tk.BooleanVar(value=a.tool_calling)
            self.v_json = tk.BooleanVar(value=a.structured_json)

            self.v_gpumask = tk.StringVar(value=a.cuda_visible_devices)
            self.v_ncard = tk.IntVar(value=a.ncard)
            self.v_cardvram = tk.IntVar(value=a.card_vram_mib)
            self.v_p2p = tk.StringVar(value=a.p2p_mode)
            self.v_ringf32 = tk.BooleanVar(value=a.ring_f32)
            self.v_reserve = tk.IntVar(value=a.gpu_reserve_mib)
            self.v_expram = tk.DoubleVar(value=a.expert_ram_gib)
            self.v_arena = tk.BooleanVar(value=a.arena)
            self.v_route = tk.StringVar(value=a.route_profile)
            self.v_host = tk.StringVar(value=a.host)
            self.v_port = tk.IntVar(value=a.port)
            self.v_apikey = tk.StringVar(value=a.api_key)

            def browse_into(var: tk.StringVar) -> None:
                fn = filedialog.askopenfilename(title="Select File")
                if fn:
                    var.set(fn)
                    self._refresh_vram_fit()

            # Section 1: Model & Speculation
            s1 = ttk.LabelFrame(inner, text=" 1. Model & Speculation (DSpark) ", padding=6)
            s1.pack(fill="x", pady=4)
            r = ttk.Frame(s1); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Model .gguf:", width=18).pack(side="left")
            ttk.Entry(r, textvariable=self.v_model).pack(side="left", fill="x", expand=True)
            ttk.Button(r, text="📁", width=3, command=lambda: browse_into(self.v_model)).pack(side="left", padx=2)

            r = ttk.Frame(s1); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Size Profile:", width=18).pack(side="left")
            cb_sz = ttk.Combobox(r, textvariable=self.v_msize, state="readonly", values=[m[0] for m in MODEL_SIZE_PROFILES])
            cb_sz.pack(side="left", fill="x", expand=True)
            cb_sz.bind("<<ComboboxSelected>>", lambda _e: self._refresh_vram_fit())

            r = ttk.Frame(s1); r.pack(fill="x", pady=2)
            ttk.Label(r, text="DSpark .gguf:", width=18).pack(side="left")
            ttk.Entry(r, textvariable=self.v_dspark).pack(side="left", fill="x", expand=True)
            ttk.Button(r, text="📁", width=3, command=lambda: browse_into(self.v_dspark)).pack(side="left", padx=2)

            r = ttk.Frame(s1); r.pack(fill="x", pady=2)
            ttk.Checkbutton(r, text="Enable DSpark", variable=self.v_ds_en, command=self._refresh_vram_fit).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="CUDA Graphs", variable=self.v_graphs).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="DSpark Graphs", variable=self.v_dsgraphs).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="6+2 LM Head", variable=self.v_vhead6p2).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="INK_PHASE_TRACE", variable=self.v_phase).pack(side="left", padx=4)

            r = ttk.Frame(s1); r.pack(fill="x", pady=2)
            for lbl, var, lo, hi, inc in (
                ("block_size:", self.v_dblock, 1, 8, 1),
                ("p_min:", self.v_pmin, 0.0, 1.0, 0.05),
                ("p_cum_min:", self.v_pcum, 0.0, 1.0, 0.05),
                ("min_drafts:", self.v_mindraft, 0, 7, 1),
            ):
                ttk.Label(r, text=lbl).pack(side="left", padx=(6, 2))
                ttk.Spinbox(r, textvariable=var, from_=lo, to=hi, increment=inc, width=6).pack(side="left")
            ttk.Label(r, text="w1_vram:").pack(side="left", padx=(6, 2))
            ttk.Combobox(r, textvariable=self.v_w1vram, state="readonly", width=6, values=["auto", "1", "0"]).pack(side="left")
            ttk.Label(r, text="Loops (0=auto):").pack(side="left", padx=(6, 2))
            ttk.Spinbox(r, textvariable=self.v_loops, from_=0, to=6, increment=1, width=4).pack(side="left")

            r = ttk.Frame(s1); r.pack(fill="x", pady=2)
            ttk.Checkbutton(r, text="4-Gram Suffix Cascade", variable=self.v_suffix).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="Adaptive Horizon", variable=self.v_adaptblk).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="Multi-Turn Prefix Cache", variable=self.v_pcache).pack(side="left", padx=4)

            # Section 2: Context & KV
            s2 = ttk.LabelFrame(inner, text=" 2. Context & KV Cache ", padding=6)
            s2.pack(fill="x", pady=4)
            r = ttk.Frame(s2); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Context:", width=12).pack(side="left")
            cb_ctx = ttk.Combobox(r, textvariable=self.v_ctx, state="readonly", width=10,
                                  values=[4096, 8192, 16384, 32768, 65536, 131072, 262144])
            cb_ctx.pack(side="left", padx=3)
            cb_ctx.bind("<<ComboboxSelected>>", lambda _e: self._refresh_vram_fit())
            ttk.Label(r, text="KV:").pack(side="left", padx=(8, 2))
            cb_kv = ttk.Combobox(r, textvariable=self.v_kv, state="readonly", width=8, values=["FP16", "KV8"])
            cb_kv.pack(side="left", padx=3)
            cb_kv.bind("<<ComboboxSelected>>", lambda _e: self._refresh_vram_fit())
            ttk.Label(r, text="Batch (1..8):").pack(side="left", padx=(8, 2))
            ttk.Spinbox(r, textvariable=self.v_batch, from_=1, to=8, width=5).pack(side="left")
            ttk.Label(r, text="PF_C:").pack(side="left", padx=(8, 2))
            ttk.Combobox(r, textvariable=self.v_pfc, state="readonly", width=6, values=[64, 128, 256]).pack(side="left")

            # Section 3: Sampling & Decoding
            s3 = ttk.LabelFrame(inner, text=" 3. Sampling & Decoding ", padding=6)
            s3.pack(fill="x", pady=4)
            for row_items in (
                (("Temp:", self.v_temp, 0, 2, 0.05), ("Think Temp:", self.v_ttemp, 0, 2, 0.05), ("Ans Temp:", self.v_atemp, 0, 2, 0.05)),
                (("DynTemp Range:", self.v_dynrange, 0, 1, 0.05), ("DynTemp Exp:", self.v_dynexp, 0.1, 3, 0.1)),
                (("Loop Boost:", self.v_lboost, 0, 0.5, 0.05), ("Loop Win:", self.v_lwin, 0, 24576, 256), ("Novelty Min:", self.v_nmin, 0, 0.9, 0.02), ("Grace:", self.v_ngrace, 0, 8192, 128)),
                (("Top-P:", self.v_topp, 0, 1, 0.01), ("Top-K:", self.v_topk, 0, 500, 1), ("Min-P:", self.v_minp, 0, 1, 0.01)),
                (("Repeat:", self.v_rep, 0.5, 2, 0.05), ("Presence:", self.v_pres, -2, 2, 0.05), ("Freq:", self.v_freq, -2, 2, 0.05), ("Last-N:", self.v_lastn, 0, 8192, 16)),
                (("Max Out:", self.v_maxtok, 16, 131072, 256), ("Think Budget:", self.v_tbudget, 0, 131072, 512), ("Seed:", self.v_seed, 0, 2147483647, 1)),
            ):
                r = ttk.Frame(s3); r.pack(fill="x", pady=2)
                for lbl, var, lo, hi, inc in row_items:
                    ttk.Label(r, text=lbl).pack(side="left", padx=(4, 2))
                    ttk.Spinbox(r, textvariable=var, from_=lo, to=hi, increment=inc, width=7).pack(side="left")

            r = ttk.Frame(s3); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Stop Seqs:", width=12).pack(side="left")
            ttk.Entry(r, textvariable=self.v_stop).pack(side="left", fill="x", expand=True, padx=4)
            ttk.Checkbutton(r, text="Tool Calling", variable=self.v_tools).pack(side="left", padx=4)
            ttk.Checkbutton(r, text="Structured JSON", variable=self.v_json).pack(side="left", padx=4)

            # Section 4: Pascal Hardware & P2P
            s4 = ttk.LabelFrame(inner, text=" 4. Pascal Hardware & P2P ", padding=6)
            s4.pack(fill="x", pady=4)
            r = ttk.Frame(s4); r.pack(fill="x", pady=2)
            ttk.Label(r, text="CUDA_VISIBLE_DEVICES:").pack(side="left", padx=2)
            ttk.Entry(r, textvariable=self.v_gpumask, width=12).pack(side="left", padx=2)
            ttk.Label(r, text="NCARD:").pack(side="left", padx=(8, 2))
            cb_nc = ttk.Combobox(r, textvariable=self.v_ncard, state="readonly", width=4, values=[1, 2, 4, 8])
            cb_nc.pack(side="left")
            cb_nc.bind("<<ComboboxSelected>>", lambda _e: self._refresh_vram_fit())
            ttk.Label(r, text="Card MiB:").pack(side="left", padx=(8, 2))
            cb_cv = ttk.Combobox(r, textvariable=self.v_cardvram, state="readonly", width=7, values=[8192, 11264, 12288, 16384, 24576])
            cb_cv.pack(side="left")
            cb_cv.bind("<<ComboboxSelected>>", lambda _e: self._refresh_vram_fit())

            r = ttk.Frame(s4); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Transport:").pack(side="left", padx=2)
            ttk.Combobox(r, textvariable=self.v_p2p, state="readonly", width=8, values=["auto", "bar1", "host"]).pack(side="left", padx=2)
            ttk.Checkbutton(r, text="INK_RING_F32", variable=self.v_ringf32).pack(side="left", padx=6)
            ttk.Label(r, text="Reserve MiB:").pack(side="left", padx=(6, 2))
            sp_res = ttk.Spinbox(r, textvariable=self.v_reserve, from_=256, to=8192, increment=128, width=6, command=self._refresh_vram_fit)
            sp_res.pack(side="left")
            ttk.Label(r, text="Expert RAM GiB:").pack(side="left", padx=(6, 2))
            sp_ram = ttk.Spinbox(r, textvariable=self.v_expram, from_=-1.0, to=64.0, increment=0.5, width=5, command=self._refresh_vram_fit)
            sp_ram.pack(side="left")
            ttk.Checkbutton(r, text="Arena", variable=self.v_arena).pack(side="left", padx=4)

            r = ttk.Frame(s4); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Route Profile:", width=14).pack(side="left")
            ttk.Entry(r, textvariable=self.v_route).pack(side="left", fill="x", expand=True)
            ttk.Button(r, text="📁", width=3, command=lambda: browse_into(self.v_route)).pack(side="left", padx=2)

            r = ttk.Frame(s4); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Host:").pack(side="left", padx=2)
            ttk.Entry(r, textvariable=self.v_host, width=14).pack(side="left", padx=2)
            ttk.Label(r, text="Port:").pack(side="left", padx=(8, 2))
            ttk.Spinbox(r, textvariable=self.v_port, from_=1024, to=65535, width=7).pack(side="left")
            ttk.Label(r, text="API Key:").pack(side="left", padx=(8, 2))
            ttk.Entry(r, textvariable=self.v_apikey, show="*").pack(side="left", fill="x", expand=True, padx=2)

            # Action buttons
            ab = ttk.Frame(inner)
            ab.pack(fill="x", pady=8)
            ttk.Button(ab, text="💾 Save Custom Profile", command=self._save_custom_profile).pack(side="left", padx=4)
            ttk.Button(ab, text="⚡ Apply & Restart Server", command=self._apply_custom_profile).pack(side="left", fill="x", expand=True, padx=4)
            ttk.Button(ab, text="↺ Reset Defaults", command=self._reset_defaults).pack(side="left", padx=4)

        def _build_sysprompt_tab(self) -> None:
            tab = ttk.Frame(self.nb, padding=8)
            self.nb.add(tab, text="📝 System Prompt")
            prow = ttk.Frame(tab); prow.pack(fill="x", pady=(0, 6))
            for lbl, txt in SYS_PRESETS:
                ttk.Button(prow, text=lbl, command=lambda t=txt: self._set_sys_prompt(t)).pack(side="left", padx=2)
            self.sys_text = scrolledtext.ScrolledText(tab, wrap="word", height=18)
            self.sys_text.pack(fill="both", expand=True)
            self.sys_text.insert("1.0", self._load_sys_prompt())
            ttk.Button(tab, text="💾 Save System Prompt", command=self._save_sys_prompt).pack(fill="x", pady=(6, 0))

        def _build_guide_tab(self) -> None:
            tab = ttk.Frame(self.nb, padding=8)
            self.nb.add(tab, text="📖 Guide & Driver Check")
            dbox = ttk.LabelFrame(tab, text=" 🔍 Live Pascal (sm_61) Driver Audit ", padding=6)
            dbox.pack(fill="x", pady=(0, 6))
            self.drv_detail_lbl = ttk.Label(dbox, text="Checking...", justify="left")
            self.drv_detail_lbl.pack(anchor="w")
            dbtns = ttk.Frame(dbox); dbtns.pack(fill="x", pady=(4, 0))
            ttk.Button(dbtns, text="🔄 Re-run Driver Check", command=self._refresh_driver_check).pack(side="left", padx=2)
            ttk.Button(dbtns, text="🌐 Open Browser Studio", command=self._open_browser).pack(side="left", padx=4)
            ttk.Button(dbtns, text="📋 Open HTML Dossier", command=self._open_dossier).pack(side="left", padx=4)

            gtxt = scrolledtext.ScrolledText(tab, wrap="word")
            gtxt.pack(fill="both", expand=True)
            gtxt.insert("1.0", PASCAL_GUIDE_TEXT)
            gtxt.configure(state="disabled")

        def _build_bus_pane(self, parent: ttk.Frame, is_popout: bool) -> Dict[str, Any]:
            hdr = ttk.Frame(parent); hdr.pack(fill="x")
            ttk.Label(hdr, text="📡 Agent Bus").pack(side="left")
            txt = scrolledtext.ScrolledText(parent, wrap="word", width=44, state="disabled")
            txt.pack(fill="both", expand=True, pady=4)
            ttk.Button(hdr, text="🔄", width=3, command=lambda: self._render_bus(txt)).pack(side="right", padx=2)
            if not is_popout:
                ttk.Button(hdr, text="🪟 Pop Out", command=self._open_popout).pack(side="right", padx=2)
            self._render_bus(txt)
            return {"text": txt}

        def _render_bus(self, widget: Any) -> None:
            msgs = parse_bus_jsonl(self.bus_path, limit=40)
            widget.configure(state="normal")
            widget.delete("1.0", "end")
            if not msgs:
                widget.insert("end", f"No Agent Bus messages at:\n{self.bus_path}\n")
            else:
                for m in msgs:
                    widget.insert("end", f"[#{m.get('seq', 0)} {m.get('from','')} -> {m.get('to','')}] {m.get('ts','')}\n{m.get('body','')}\n{'─'*36}\n")
            widget.configure(state="disabled")
            widget.see("end")

        def _collect_adv(self) -> AdvancedSettings:
            msize = 19.62
            for lbl, sz in MODEL_SIZE_PROFILES:
                if lbl == self.v_msize.get():
                    msize = sz
                    break
            return AdvancedSettings(
                model=self.v_model.get().strip(),
                model_size_gib=msize,
                dspark_enabled=bool(self.v_ds_en.get()),
                dspark=self.v_dspark.get().strip(),
                dspark_block=int(self.v_dblock.get()),
                dspark_p_min=float(self.v_pmin.get()),
                dspark_p_cum=float(self.v_pcum.get()),
                min_drafts=int(self.v_mindraft.get()),
                dspark_w1_vram=self.v_w1vram.get(),
                dspark_graphs=bool(self.v_dsgraphs.get()),
                vhead_6p2=bool(self.v_vhead6p2.get()),
                dspark_fasthead=0,
                loop_passes=int(self.v_loops.get()),
                suffix_spec=bool(self.v_suffix.get()),
                adaptive_blk=bool(self.v_adaptblk.get()),
                prefix_cache=bool(self.v_pcache.get()),
                cuda_graphs=bool(self.v_graphs.get()),
                phase_trace=bool(self.v_phase.get()),
                max_ctx=int(self.v_ctx.get()),
                kv8=(self.v_kv.get() == "KV8"),
                batch_lanes=int(self.v_batch.get()),
                pf_c=int(self.v_pfc.get()),
                temperature=float(self.v_temp.get()),
                think_temperature=float(self.v_ttemp.get()),
                answer_temperature=float(self.v_atemp.get()),
                dyntemp_range=float(self.v_dynrange.get()),
                dyntemp_exp=float(self.v_dynexp.get()),
                think_loop_boost=float(self.v_lboost.get()),
                think_loop_window=int(self.v_lwin.get()),
                think_novelty_min=float(self.v_nmin.get()),
                think_novelty_grace=int(self.v_ngrace.get()),
                top_p=float(self.v_topp.get()),
                top_k=int(self.v_topk.get()),
                min_p=float(self.v_minp.get()),
                repeat_penalty=float(self.v_rep.get()),
                presence_penalty=float(self.v_pres.get()),
                frequency_penalty=float(self.v_freq.get()),
                penalty_last_n=int(self.v_lastn.get()),
                max_tokens=int(self.v_maxtok.get()),
                thinking_budget_tokens=int(self.v_tbudget.get()),
                seed=int(self.v_seed.get()),
                stop_seqs=self.v_stop.get().strip(),
                tool_calling=bool(self.v_tools.get()),
                structured_json=bool(self.v_json.get()),
                cuda_visible_devices=self.v_gpumask.get().strip(),
                ncard=int(self.v_ncard.get()),
                card_vram_mib=int(self.v_cardvram.get()),
                p2p_mode=self.v_p2p.get(),
                ring_f32=bool(self.v_ringf32.get()),
                gpu_reserve_mib=int(self.v_reserve.get()),
                expert_ram_gib=float(self.v_expram.get()),
                arena=bool(self.v_arena.get()),
                route_profile=self.v_route.get().strip(),
                host=self.v_host.get().strip() or DEFAULT_HOST,
                port=int(self.v_port.get()),
                api_key=self.v_apikey.get(),
            )

        def _refresh_vram_fit(self) -> None:
            try:
                a = self._collect_adv()
                fit = compute_vram_fit(a)
                self.vram_fit_pb["value"] = fit["used_pct"]
                self.vram_fit_lbl.configure(
                    text=(
                        f"{a.ncard}x {a.card_vram_mib//1024}GB: ~{fit['total_used_mib']:,} / {a.card_vram_mib:,} MiB "
                        f"({fit['used_pct']}%) — {fit['mode']} | "
                        f"W:{fit['weights_mib']}M KV:{fit['kv_mib']}M DS:{fit['dspark_mib']}M Free:{fit['free_after_mib']}M"
                    )
                )
            except Exception:
                pass

        def _save_custom_profile(self) -> str:
            self.adv = self._collect_adv()
            p = self._profile_file()
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.adv.to_serve_json(), f, indent=2)
            self._append_chat(f"[💾 Saved custom profile: {p}]\n", "foot")
            return p

        def _apply_custom_profile(self) -> None:
            p = self._save_custom_profile()
            self._launch_server(custom_json=p)

        def _reset_defaults(self) -> None:
            self.adv = AdvancedSettings()
            self.v_model.set(self.adv.model)
            self.v_ctx.set(self.adv.max_ctx)
            self.v_kv.set("FP16")
            self.v_ncard.set(self.adv.ncard)
            self.v_cardvram.set(self.adv.card_vram_mib)
            self.v_temp.set(self.adv.temperature)
            self.v_ttemp.set(self.adv.think_temperature)
            self.v_atemp.set(self.adv.answer_temperature)
            self.v_dynrange.set(self.adv.dyntemp_range)
            self.v_dynexp.set(self.adv.dyntemp_exp)
            self.v_lboost.set(self.adv.think_loop_boost)
            self.v_lwin.set(self.adv.think_loop_window)
            self.v_nmin.set(self.adv.think_novelty_min)
            self.v_ngrace.set(self.adv.think_novelty_grace)
            self.v_loops.set(self.adv.loop_passes)
            self.v_suffix.set(self.adv.suffix_spec)
            self.v_adaptblk.set(self.adv.adaptive_blk)
            self.v_pcache.set(self.adv.prefix_cache)
            self._refresh_vram_fit()

        def _apply_preset(self) -> None:
            sel_lbl = self.mode_var.get()
            pid = next((p[0] for p in PRESET_OPTIONS if p[1] == sel_lbl), PRESET_OPTIONS[0][0])
            self._launch_server(profile_id=pid)

        def _launch_server(self, profile_id: str = "", custom_json: str = "") -> None:
            ctl = os.path.join(SERVE_DIR, "inkling_ctl.sh")
            if os.name != "nt" and os.path.isfile(ctl):
                cmd = [ctl, "--host", self.adv.host, "--port", str(self.adv.port)]
                cmd += ["--apply-custom", custom_json] if custom_json else ["--switch", profile_id]
                subprocess.Popen(cmd, cwd=REPO_ROOT)
                self._append_chat(f"[⏳ Switching server via inkling_ctl.sh ({profile_id or custom_json})...]\n", "foot")
                return
            # Windows / direct Python server spawn
            self._stop_server()
            cfg_path = custom_json or os.path.join(SERVE_DIR, f"{profile_id}.json")
            self.local_server_proc = subprocess.Popen(
                [sys.executable, "-m", "front.server", "--config", cfg_path,
                 "--host", self.adv.host, "--port", str(self.adv.port)],
                cwd=REPO_ROOT,
            )
            self._append_chat(f"[⏳ Started front.server with {os.path.basename(cfg_path)}...]\n", "foot")

        def _stop_server(self) -> None:
            ctl = os.path.join(SERVE_DIR, "inkling_ctl.sh")
            if os.name != "nt" and os.path.isfile(ctl):
                subprocess.Popen([ctl, "--host", self.adv.host, "--port", str(self.adv.port), "--stop"], cwd=REPO_ROOT)
            if self.local_server_proc and self.local_server_proc.poll() is None:
                self.local_server_proc.terminate()
                self.local_server_proc = None
            self._append_chat("[⏹ Server stopped.]\n", "foot")

        def _append_chat(self, text: str, tag: str = "") -> None:
            self.chat_text.configure(state="normal")
            if tag:
                self.chat_text.insert("end", text, tag)
            else:
                self.chat_text.insert("end", text)
            self.chat_text.configure(state="disabled")
            self.chat_text.see("end")

        def _insert_chip(self, text: str) -> None:
            self.input_text.delete("1.0", "end")
            self.input_text.insert("1.0", text)
            self.input_text.focus_set()

        def _on_enter_key(self, event: Any) -> Optional[str]:
            if not (event.state & 0x1):  # not Shift
                self._send_prompt()
                return "break"
            return None

        def _send_prompt(self) -> None:
            if self.generating:
                return
            prompt = self.input_text.get("1.0", "end").strip()
            if not prompt:
                return
            self.input_text.delete("1.0", "end")
            self._append_chat(f"You: {prompt}\n", "user")
            self.history.append({"role": "user", "content": prompt})
            self.generating = True
            self.cancel_flag = False
            self.send_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")

            a = self._collect_adv()
            eff_lbl = self.effort_var.get()
            effort_key = next((o[0] for o in EFFORT_OPTIONS if o[1] == eff_lbl), "high")
            show_think = bool(self.show_think_var.get())
            sys_prompt = self.sys_text.get("1.0", "end").strip() or DEFAULT_SYS_PROMPT

            threading.Thread(
                target=self._stream_worker,
                args=(a, effort_key, show_think, sys_prompt, list(self.history[-16:])),
                daemon=True,
            ).start()

        def _stream_worker(
            self,
            a: AdvancedSettings,
            effort_key: str,
            show_think: bool,
            sys_prompt: str,
            hist: List[Dict[str, str]],
        ) -> None:
            payload: Dict[str, Any] = {
                "model": self.detected_model,
                "stream": True,
                "reasoning_effort": effort_key,
                "max_tokens": a.max_tokens,
                "thinking_budget_tokens": a.thinking_budget_tokens,
                "temperature": a.temperature,
                "think_temperature": a.think_temperature,
                "answer_temperature": a.answer_temperature,
                "dyntemp_range": a.dyntemp_range,
                "dyntemp_exp": a.dyntemp_exp,
                "think_loop_boost": a.think_loop_boost,
                "think_loop_window": a.think_loop_window,
                "think_novelty_min": a.think_novelty_min,
                "think_novelty_grace": a.think_novelty_grace,
                "suffix_spec": a.suffix_spec,
                "adaptive_blk": a.adaptive_blk,
                "prefix_cache": a.prefix_cache,
                "top_p": a.top_p,
                "top_k": a.top_k,
                "min_p": a.min_p,
                "repeat_penalty": a.repeat_penalty,
                "presence_penalty": a.presence_penalty,
                "frequency_penalty": a.frequency_penalty,
                "penalty_last_n": a.penalty_last_n,
                "seed": a.seed,
                "messages": [{"role": "system", "content": sys_prompt}] + hist,
            }
            if a.stop_seqs:
                payload["stop"] = [s.strip() for s in a.stop_seqs.split(",") if s.strip()]
            if a.structured_json:
                payload["response_format"] = {"type": "json_object"}

            self.root.after(0, lambda: self._append_chat("Inkling-2: ", "user"))
            url = f"http://{a.host}:{a.port}/v1/chat/completions"
            headers = {"Content-Type": "application/json"}
            if a.api_key:
                headers["Authorization"] = f"Bearer {a.api_key}"

            acc_content = []
            in_think = False
            timings: Optional[Dict[str, Any]] = None
            usage: Optional[Dict[str, Any]] = None
            try:
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with _http_opener().open(req, timeout=300) as resp:
                    for raw in resp:
                        if self.cancel_flag:
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        ev = parse_sse_event_json(data)
                        if ev["error"]:
                            self.root.after(0, lambda m=ev["error"]: self._append_chat(f"\n[Error: {m}]\n", "err"))
                            break
                        if ev["timings"]:
                            timings = ev["timings"]
                        if ev["usage"]:
                            usage = ev["usage"]
                        if ev["reasoning"] and show_think:
                            prefix = "\n[Thinking] " if not in_think else ""
                            in_think = True
                            self.root.after(0, lambda t=prefix + ev["reasoning"]: self._append_chat(t, "think"))
                        if ev["content"]:
                            if in_think:
                                in_think = False
                                self.root.after(0, lambda: self._append_chat(" [/Thinking]\n", "think"))
                            acc_content.append(ev["content"])
                            self.root.after(0, lambda t=ev["content"]: self._append_chat(t))
                        if ev["tool_calls"]:
                            for tc in ev["tool_calls"]:
                                fn = (tc or {}).get("function") or {}
                                tline = f"\n[🔧 Tool Call: {fn.get('name', 'tool')}({fn.get('arguments', '{}')})]\n"
                                self.root.after(0, lambda t=tline: self._append_chat(t, "foot"))
            except Exception as exc:
                self.root.after(0, lambda m=str(exc): self._append_chat(f"\n[Connection Error: {m}]\n", "err"))

            reply = "".join(acc_content)
            if reply:
                self.history.append({"role": "assistant", "content": reply})
                self.last_reply = reply

            foot = "\n\n"
            if timings:
                rt = (usage or {}).get("reasoning_tokens", 0)
                ds = f" | DSpark: {timings.get('dspark_acc',0)*100:.0f}% ({timings.get('dspark_tok_per_rd',0):.1f} t/rd)" if timings.get("dspark_acc") else ""
                pfx = f" | Prefix: +{timings['prefix_reused']}" if timings.get("prefix_reused") else ""
                sfx = f" | Suffix: +{timings['suffix_accepted']}" if timings.get("suffix_accepted") else ""
                brst = (
                    f" | LoopBursts: {timings['think_loop_bursts']}"
                    + (" (closed)" if timings.get("long_loop_closed") else "")
                ) if timings.get("think_loop_bursts") else ""
                foot = f"\n[⚡ Decode: {timings.get('predicted_per_second',0):.1f} tok/s | PP: {timings.get('prompt_per_second',0):.0f} tok/s{ds}{pfx}{sfx}{brst} | Think: {rt} tok]\n\n"

            def finish() -> None:
                self._append_chat(foot, "foot")
                self.generating = False
                self.send_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")

            self.root.after(0, finish)

        def _stop_gen(self) -> None:
            self.cancel_flag = True

        def _copy_last(self) -> None:
            if self.last_reply:
                self.root.clipboard_clear()
                self.root.clipboard_append(self.last_reply)

        def _clear_chat(self) -> None:
            self.history.clear()
            self.last_reply = ""
            self.chat_text.configure(state="normal")
            self.chat_text.delete("1.0", "end")
            self.chat_text.configure(state="disabled")

        def _set_sys_prompt(self, text: str) -> None:
            self.sys_text.delete("1.0", "end")
            self.sys_text.insert("1.0", text)

        def _save_sys_prompt(self) -> None:
            txt = self.sys_text.get("1.0", "end").strip() or DEFAULT_SYS_PROMPT
            with open(self._sys_prompt_file(), "w", encoding="utf-8") as f:
                f.write(txt)
            self._append_chat("[💾 Saved system prompt]\n", "foot")

        def _toggle_pin(self) -> None:
            self.pinned = not self.pinned
            self.root.attributes("-topmost", self.pinned)
            self.pin_btn.configure(text="📌 Pinned" if self.pinned else "📌 Pin")

        def _toggle_theme(self) -> None:
            self.dark_theme = not self.dark_theme
            self._apply_theme()

        def _apply_theme(self) -> None:
            dark = self.dark_theme
            bg = "#0E1525" if dark else "#ECEFF4"
            card = "#152034" if dark else "#FFFFFF"
            fg = "#F8FAFC" if dark else "#0A0F1A"
            inp = "#070D17" if dark else "#FFFFFF"
            btn_bg = "#1F304B" if dark else "#FFFFFF"
            btn_hov = "#2B4266" if dark else "#E2E8F0"
            tab_bg = "#152035" if dark else "#D8E0EA"
            tab_sel = "#1E3A5F" if dark else "#FFFFFF"
            accent = "#7DD3FC" if dark else "#0B4F8A"
            border = "#5B78A3" if dark else "#475569"

            self.root.configure(bg=bg)
            self.root.option_add("*TCombobox*Listbox*Background", inp)
            self.root.option_add("*TCombobox*Listbox*Foreground", fg)
            self.root.option_add("*TCombobox*Listbox*selectBackground", "#0369A1")
            self.root.option_add("*TCombobox*Listbox*selectForeground", "#FFFFFF")

            self.style.configure(".", background=bg, foreground=fg, bordercolor=border,
                                 darkcolor=border, lightcolor=border, troughcolor="#1E293B" if dark else "#334155")
            self.style.configure("TFrame", background=bg)
            self.style.configure("TLabelframe", background=card, foreground=fg, bordercolor=border, relief="solid")
            self.style.configure("TLabelframe.Label", background=bg, foreground=accent, font=("TkDefaultFont", 10, "bold"))
            self.style.configure("TLabel", background=bg, foreground=fg)
            self.style.configure("TCheckbutton", background=bg, foreground=fg)
            self.style.map("TCheckbutton", background=[("active", bg)], foreground=[("active", fg)])
            self.style.configure("TButton", background=btn_bg, foreground=fg, bordercolor=border, padding=(8, 4))
            self.style.map("TButton", background=[("active", btn_hov), ("disabled", bg)],
                           foreground=[("disabled", "#7C8FA8" if dark else "#64748B")])
            self.style.configure("TEntry", fieldbackground=inp, foreground=fg, insertcolor=fg, bordercolor=border)
            self.style.configure("TSpinbox", fieldbackground=inp, foreground=fg, background=btn_bg,
                                 arrowcolor=fg, bordercolor=border)
            self.style.configure("TCombobox", fieldbackground=inp, foreground=fg, background=btn_bg,
                                 arrowcolor=fg, bordercolor=border)
            self.style.map("TCombobox", fieldbackground=[("readonly", inp)], foreground=[("readonly", fg)],
                           selectbackground=[("readonly", "#0369A1")], selectforeground=[("readonly", "#FFFFFF")])
            self.style.configure("TNotebook", background=bg, bordercolor=border)
            self.style.configure("TNotebook.Tab", background=tab_bg, foreground=fg, padding=(12, 6))
            self.style.map("TNotebook.Tab", background=[("selected", tab_sel), ("active", btn_hov)],
                           foreground=[("selected", "#FFFFFF" if dark else "#0A0F1A")])
            self.style.configure("TProgressbar", background="#0284C7", troughcolor="#1E293B" if dark else "#334155")
            if hasattr(self, "adv_canvas"):
                self.adv_canvas.configure(bg=bg)
            for w in (self.chat_text, self.input_text, self.sys_text):
                w.configure(bg=inp, fg=fg, insertbackground=fg, selectbackground="#0369A1", selectforeground="#FFFFFF")
            if hasattr(self, "guide_text"):
                self.guide_text.configure(bg=inp, fg=fg, selectbackground="#0369A1", selectforeground="#FFFFFF")
            self.chat_text.tag_configure("think", foreground="#CBD5E1" if dark else "#334155", font=("TkFixedFont", 9, "italic"))
            self.chat_text.tag_configure("foot", foreground="#4ADE80" if dark else "#065F2A", font=("TkFixedFont", 9, "bold"))
            self.chat_text.tag_configure("err", foreground="#FF7B7B" if dark else "#B91C1C", font=("TkFixedFont", 9, "bold"))
            self.theme_btn.configure(text="☀️ Light" if dark else "🌙 Dark")

        def _toggle_sidecar(self) -> None:
            if not self.sidecar_open:
                self.paned.add(self.sidecar_frame, weight=1)
                self.sidecar_open = True
                self.sidecar_btn.configure(text="📡 Hide Bus")
            else:
                self.paned.forget(self.sidecar_frame)
                self.sidecar_open = False
                self.sidecar_btn.configure(text="📡 Sidecar")

        def _open_popout(self) -> None:
            if self.popout_win and self.popout_win.winfo_exists():
                self.popout_win.lift()
                return
            self.popout_win = tk.Toplevel(self.root)
            self.popout_win.title("📡 Agent Bus — Inkling 2 Pascal Studio")
            self.popout_win.geometry("560x640")
            f = ttk.Frame(self.popout_win, padding=6)
            f.pack(fill="both", expand=True)
            self._build_bus_pane(f, is_popout=True)

        def _open_browser(self) -> None:
            webbrowser.open_new(f"http://{self.adv.host}:{self.adv.port}/")

        def _open_dossier(self) -> None:
            target = ""
            if getattr(self, "server_online", False):
                target = f"http://{self.adv.host}:{self.adv.port}/dossier"
            else:
                here = Path(__file__).resolve().parent.parent
                local_html = here / "docs" / "INKLING2_PASCAL_ENGINEERING_DOSSIER.html"
                if local_html.is_file():
                    target = local_html.as_uri()
                else:
                    target = "https://hypo30285.github.io/Inkling-2-Mini-Pascal-sFNX/INKLING2_PASCAL_ENGINEERING_DOSSIER.html"
            if os.name != "nt":
                for br in ("firefox", "google-chrome", "chromium", "chromium-browser", "brave-browser"):
                    if shutil.which(br):
                        try:
                            subprocess.Popen(
                                [br, "--new-window", target],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                start_new_session=True,
                            )
                            return
                        except OSError:
                            pass
            webbrowser.open_new(target)

        def _refresh_driver_check(self) -> None:
            def worker() -> None:
                gpus = query_nvidia_gpus()
                da = run_live_driver_audit(gpus)
                lines = [
                    f"Status: [{da['status'].upper()}] {da['badge']} | CUDA: {da['cuda_ver'] or 'n/a'} | GPUs: {len(gpus)}",
                    da["summary"],
                ]
                for g in gpus:
                    lines.append(f"  GPU {g['index']}: {g['name']} — {g['used_mib']}/{g['total_mib']} MiB · {g['temp_c']}°C · {g['power_w']}W")
                txt = "\n".join(lines)
                self.root.after(0, lambda: self.drv_detail_lbl.configure(text=txt))
            threading.Thread(target=worker, daemon=True).start()

        def _poll_telemetry(self) -> None:
            def worker() -> None:
                gpus = query_nvidia_gpus()
                da = run_live_driver_audit(gpus)
                health: Dict[str, Any] = {}
                try:
                    with _http_opener().open(f"http://{self.adv.host}:{self.adv.port}/health", timeout=1.5) as r:
                        health = json.loads(r.read().decode())
                except Exception:
                    pass

                def apply() -> None:
                    if gpus:
                        g0 = gpus[0]
                        self.gpu0_lbl.configure(text=f"G0 {g0['name']}: {g0['used_mib']}/{g0['total_mib']}M · {g0['temp_c']}°C · {g0['power_w']:.0f}W")
                        self.gpu0_pb["value"] = min(100.0, 100.0 * g0["used_mib"] / max(1, g0["total_mib"]))
                    if len(gpus) >= 2:
                        g1 = gpus[1]
                        self.gpu1_lbl.configure(text=f"G1 {g1['name']}: {g1['used_mib']}/{g1['total_mib']}M · {g1['temp_c']}°C · {g1['power_w']:.0f}W")
                        self.gpu1_pb["value"] = min(100.0, 100.0 * g1["used_mib"] / max(1, g1["total_mib"]))
                    trans = health.get("transport", "P2P:auto")
                    self.drv_lbl.configure(text=f"{da['badge']} · {trans}")
                    lt = health.get("last_timings") or {}
                    ds = f"DSpark {lt.get('dspark_acc',0)*100:.0f}%" if lt.get("dspark_acc") else ("DSpark Ready" if health.get("dspark_enabled") else "DSpark Off")
                    self.spd_lbl.configure(text=f"⚡ {lt.get('predicted_per_second',0):.1f} t/s · PP {lt.get('prompt_per_second',0):.0f} | {ds}")
                    self.server_online = bool(health.get("ready"))
                    if self.server_online:
                        self.detected_model = health.get("model", self.detected_model)
                        self.status_var.set(f"🟢 Online http://{self.adv.host}:{self.adv.port} · {self.detected_model} · {health.get('max_context',0)//1024}K")
                    else:
                        self.status_var.set(f"⚪ Offline http://{self.adv.host}:{self.adv.port} — select Mode & click ⚡ Apply")
                self.root.after(0, apply)
            threading.Thread(target=worker, daemon=True).start()
            self.root.after(3000, self._poll_telemetry)

    root = tk.Tk()
    InklingTkStudio(root)
    root.mainloop()
    return 0


# ---------------------------------------------------------------------------
# Headless Self-Test (Works With or Without python3-tk Installed)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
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

    check("7-level Inkling-2 effort map & 13-preset hardware table",
          len(EFFORT_OPTIONS) == 7 and EFFORT_OPTIONS[0][0] == "none" and EFFORT_OPTIONS[-1][0] == "max" and len(PRESET_OPTIONS) == 13)

    f_p6000 = compute_vram_fit(AdvancedSettings(model_size_gib=19.62, ncard=2, card_vram_mib=24576, max_ctx=262144, kv8=False))
    f_1080ti = compute_vram_fit(AdvancedSettings(model_size_gib=14.98, ncard=2, card_vram_mib=11264, max_ctx=65536, kv8=True))
    f_gp104 = compute_vram_fit(AdvancedSettings(model_size_gib=14.51, ncard=2, card_vram_mib=8192, max_ctx=32768, kv8=True, expert_ram_gib=2.5))
    check(
        "VRAM Fit Meter (2xP6000 / 2x1080Ti / 2x8GB GP104)",
        f_p6000["fits"] and f_1080ti["fits"] and f_gp104["fits"],
        f"2xP6000={f_p6000['total_used_mib']}M, 2x1080Ti={f_1080ti['total_used_mib']}M, 2x8G={f_gp104['total_used_mib']}M",
    )

    gtx2 = [{"index": 0, "name": "GeForce GTX 1080 Ti"}, {"index": 1, "name": "GeForce GTX 1080 Ti"}]
    q2 = [{"index": 0, "name": "Quadro P6000"}, {"index": 1, "name": "Quadro P6000"}]
    d590 = classify_pascal_driver(gtx2, "595.10", False, "12.8")
    dgtx = classify_pascal_driver(gtx2, "580.95", False, "12.8")
    dnvd = classify_pascal_driver(gtx2, "580.95", True, "12.8")
    dqdr = classify_pascal_driver(q2, "580.196.07", False, "12.8")
    check(
        "Pascal driver audit (590+ error / GTX 580 warn / nvdriver ok / Quadro 580 ok)",
        d590["status"] == "error" and dgtx["status"] == "warn" and dnvd["status"] == "ok" and dqdr["status"] == "ok",
    )

    src = AdvancedSettings(
        kv8=True, max_ctx=65536, ncard=4, ring_f32=True, answer_temperature=0.15,
        dyntemp_range=0.30, think_loop_window=4096, think_novelty_min=0.25, loop_passes=4, port=8098
    )
    dst = AdvancedSettings.from_serve_json(src.to_serve_json())
    check(
        "AdvancedSettings JSON serialization round-trip (incl. v1.3 DynTemp/LoopGuard/varloop)",
        dst.kv8 is True and dst.max_ctx == 65536 and dst.ncard == 4 and dst.ring_f32 is True
        and abs(dst.answer_temperature - 0.15) < 1e-6 and abs(dst.dyntemp_range - 0.30) < 1e-6
        and dst.think_loop_window == 4096 and abs(dst.think_novelty_min - 0.25) < 1e-6 and dst.loop_passes == 4,
    )

    ev = parse_sse_event_json(
        '{"choices":[{"delta":{"reasoning_content":"Step 1","content":"42",'
        '"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_gpu_temp","arguments":"{\\"gpu\\":0}"}}]}}],'
        '"timings":{"predicted_per_second":145.0,"dspark_acc":0.79,"prefix_reused":128,"think_loop_bursts":1}}'
    )
    check(
        "SSE chunk parser (reasoning + content + tool_calls + v1.3 timings)",
        ev["reasoning"] == "Step 1" and ev["content"] == "42" and len(ev["tool_calls"]) == 1
        and ev["timings"]["dspark_acc"] == 0.79 and ev["timings"]["prefix_reused"] == 128,
    )

    da = run_live_driver_audit()
    check("Live nvidia-smi & driver audit", bool(da["badge"]), da["badge"])

    print(f"inkling_studio.py self-test: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling 2 Pascal Studio (Cross-Platform Tkinter GUI)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--bus-file", default="")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return launch_tkinter_gui(args)


if __name__ == "__main__":
    raise SystemExit(main())
