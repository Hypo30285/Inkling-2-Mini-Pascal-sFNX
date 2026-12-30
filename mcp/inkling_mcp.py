#!/usr/bin/env python3
"""mcp/inkling_mcp.py — Stdlib-only stdio MCP server for Inkling-2-Mini-Pascal-sFNX (:8098).

Exposes four standard MCP tools to Antigravity IDE, OpenCode, Hermes Agent, or any MCP client:
  - inkling_ask         : Single-turn or persistent multi-turn dialogue against :8098
                          (supports reasoning_effort, DynTemp, Long-Loop Guard, session_id).
  - inkling_code_review : Focused code/file review for bugs, Pascal sm_61 & Ivy Bridge safety.
  - inkling_status      : Live :8098 /health, /api/driver-check, queue depth & GPU telemetry.
  - inkling_sessions    : List or inspect persistent multi-turn Inkling sessions.

Zero external dependencies (Python 3.8+ standard library only).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

BASE_URL = os.environ.get("INKLING_BASE_URL", "http://127.0.0.1:8098").rstrip("/")
API_KEY = os.environ.get("INKLING_API_KEY", "local")
DEFAULT_MODEL = os.environ.get("INKLING_MODEL", "auto")
SESSION_DIR = Path(
    os.environ.get(
        "INKLING_SESSION_DIR",
        str(Path.home() / ".local" / "share" / "inkling_pascal_sessions"),
    )
)
SERVER_INFO = {"name": "inkling-pascal", "version": "1.3.0"}
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
MAX_FILE_BYTES = 65536
MAX_SESSION_MESSAGES = 40
DEFAULT_SYSTEM = (
    "You are Inkling-2-Mini running locally on NVIDIA Pascal sm_61 GPUs via "
    "sfnx-inkling2-pascal (:8098). Be accurate, concise, and strictly factual."
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "inkling_ask",
        "description": (
            "Query local Inkling-2-Mini-Pascal-sFNX (:8098) with optional persistent session_id, "
            "reasoning_effort (none..max/auto), split think/answer temperature, DynTemp, and Long-Loop Guard."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User prompt to send to Inkling-2-Mini."},
                "system": {"type": "string", "description": "Optional system prompt (used on turn 1 or reset)."},
                "reasoning_effort": {
                    "type": "string",
                    "description": "none, minimal, low, medium, high, xhigh, max, or auto (default medium).",
                    "default": "medium",
                },
                "max_tokens": {"type": "integer", "default": 4096, "minimum": 1, "maximum": 65536},
                "think_temperature": {"type": "number", "default": 0.6},
                "answer_temperature": {"type": "number", "default": 0.0},
                "dyntemp_range": {"type": "number", "default": 0.0},
                "think_loop_boost": {"type": "number", "default": 0.25},
                "session_id": {"type": "string", "description": "Optional session ID ([A-Za-z0-9._-]{1,64})."},
                "reset_session": {"type": "boolean", "default": False},
                "include_thinking": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "inkling_code_review",
        "description": (
            "Review a local source file or code snippet with local Inkling-2-Mini (:8098) for bugs, "
            "edge cases, numerical precision, and Pascal sm_61 / Ivy Bridge ISA hygiene."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Optional path to source file to review (capped 64 KiB)."},
                "code": {"type": "string", "description": "Optional inline source snippet."},
                "focus": {"type": "string", "description": "Optional review focus (e.g. concurrency, CUDA sm_61, memory)."},
                "reasoning_effort": {"type": "string", "default": "medium"},
            },
        },
    },
    {
        "name": "inkling_status",
        "description": "Check live Inkling-2-Mini (:8098) /health, active model, queue depth, driver audit, and GPU VRAM/temps.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "inkling_sessions",
        "description": "List saved Inkling-2-Mini multi-turn sessions or inspect the last turns of a specific session_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Optional session ID to inspect."},
                "limit": {"type": "integer", "default": 10},
            },
        },
    },
]


def _http_json(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 300.0) -> Dict[str, Any]:
    url = f"{BASE_URL}{path}"
    headers = {"Accept": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Cannot reach Inkling-2 server at {url}: {exc}") from exc


def _sanitize_session_id(sid: str) -> str:
    sid = (sid or "").strip()
    if not sid or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", sid):
        raise ValueError("session_id must match [A-Za-z0-9._-]{1,64}")
    return sid


def _session_path(sid: str) -> Path:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    return SESSION_DIR / f"{_sanitize_session_id(sid)}.json"


def _load_session(sid: str) -> Dict[str, Any]:
    p = _session_path(sid)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"session_id": sid, "created_at": datetime.now(timezone.utc).isoformat(), "messages": []}


def _save_session(sid: str, data: Dict[str, Any]) -> None:
    p = _session_path(sid)
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    if len(data.get("messages", [])) > MAX_SESSION_MESSAGES:
        sys_msgs = [m for m in data["messages"][:1] if m.get("role") == "system"]
        tail = data["messages"][-(MAX_SESSION_MESSAGES - len(sys_msgs)):]
        data["messages"] = sys_msgs + tail
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def _handle_ask(args: Dict[str, Any]) -> str:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Missing required 'prompt'")
    sys_txt = str(args.get("system") or DEFAULT_SYSTEM)
    sid = str(args.get("session_id") or "").strip()
    reset = bool(args.get("reset_session", False))

    sess: Optional[Dict[str, Any]] = None
    if sid:
        sess = {"session_id": _sanitize_session_id(sid), "messages": []} if reset else _load_session(sid)
        msgs = list(sess.get("messages") or [])
        if not msgs:
            msgs = [{"role": "system", "content": sys_txt}]
        msgs.append({"role": "user", "content": prompt})
    else:
        msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": prompt}]

    payload: Dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "stream": False,
        "messages": msgs,
        "reasoning_effort": str(args.get("reasoning_effort") or "medium"),
        "max_tokens": int(args.get("max_tokens") or 4096),
        "think_temperature": float(args.get("think_temperature", 0.6)),
        "answer_temperature": float(args.get("answer_temperature", 0.0)),
        "dyntemp_range": float(args.get("dyntemp_range", 0.0)),
        "think_loop_boost": float(args.get("think_loop_boost", 0.25)),
    }
    if sid:
        payload["session_id"] = sid

    t0 = time.monotonic()
    resp = _http_json("POST", "/v1/chat/completions", payload)
    wall_s = round(time.monotonic() - t0, 2)
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    rc = str(msg.get("reasoning_content") or "")
    timings = resp.get("timings") or {}

    if sess is not None:
        msgs.append({"role": "assistant", "content": content})
        sess["messages"] = msgs
        _save_session(sid, sess)

    parts: List[str] = []
    if args.get("include_thinking") and rc:
        parts.append(f"<thinking>\n{rc}\n</thinking>\n")
    parts.append(content)
    tg = timings.get("predicted_per_second", 0.0)
    pp = timings.get("prompt_per_second", 0.0)
    acc = timings.get("dspark_acc", 0.0)
    pfx = timings.get("prefix_reused", 0)
    brst = timings.get("think_loop_bursts", 0)
    parts.append(
        f"\n---\n[Inkling-2 :8098 | wall={wall_s}s | tg={tg} tok/s | pp={pp} tok/s | "
        f"DSpark={acc*100:.0f}% | prefix=+{pfx} | loop_bursts={brst}]"
    )
    return "\n".join(parts)


def _handle_code_review(args: Dict[str, Any]) -> str:
    code = str(args.get("code") or "")
    fpath = str(args.get("file_path") or "").strip()
    if fpath and not code:
        p = Path(fpath).expanduser().resolve()
        if not p.is_file():
            raise ValueError(f"File not found: {fpath}")
        raw = p.read_bytes()[:MAX_FILE_BYTES]
        code = raw.decode("utf-8", errors="replace")
    if not code.strip():
        raise ValueError("Provide either 'file_path' or 'code'")
    focus = str(args.get("focus") or "bugs, edge cases, numerical accuracy, and Pascal sm_61 / Ivy Bridge ISA safety")
    prompt = (
        f"Perform a concise, factual code review focusing on: {focus}.\n"
        f"File: {fpath or '<inline>'}\n\n```\n{code}\n```\n"
        "List concrete findings with line references and minimal verified fixes."
    )
    return _handle_ask({
        "prompt": prompt,
        "reasoning_effort": str(args.get("reasoning_effort") or "medium"),
        "max_tokens": 4096,
    })


def _handle_status() -> str:
    health = _http_json("GET", "/health", timeout=5.0)
    return json.dumps(health, indent=2, ensure_ascii=False)


def _handle_sessions(args: Dict[str, Any]) -> str:
    sid = str(args.get("session_id") or "").strip()
    limit = max(1, min(40, int(args.get("limit") or 10)))
    if sid:
        data = _load_session(sid)
        data["messages"] = data.get("messages", [])[-limit:]
        return json.dumps(data, indent=2, ensure_ascii=False)
    if not SESSION_DIR.is_dir():
        return json.dumps({"sessions": []}, indent=2)
    items = []
    for p in sorted(SESSION_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            items.append({
                "session_id": p.stem,
                "turns": len(d.get("messages", [])),
                "updated_at": d.get("updated_at", ""),
            })
        except Exception:
            continue
    return json.dumps({"sessions": items}, indent=2)


def handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        proto = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        try:
            if name == "inkling_ask":
                txt = _handle_ask(args)
            elif name == "inkling_code_review":
                txt = _handle_code_review(args)
            elif name == "inkling_status":
                txt = _handle_status()
            elif name == "inkling_sessions":
                txt = _handle_sessions(args)
            else:
                raise ValueError(f"Unknown tool: {name!r}")
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": txt}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }
    if rid is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_self_test() -> int:
    r_init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
    r_list = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    r_sess = handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inkling_sessions", "arguments": {}}})
    ok_init = bool(r_init and r_init["result"]["serverInfo"]["name"] == "inkling-pascal")
    ok_list = bool(r_list and len(r_list["result"]["tools"]) == 4)
    ok_sess = bool(r_sess and r_sess["result"]["isError"] is False)
    print(f"[{'PASS' if ok_init else 'FAIL'}] MCP initialize ({SERVER_INFO['name']} v{SERVER_INFO['version']})")
    print(f"[{'PASS' if ok_list else 'FAIL'}] MCP tools/list ({len(TOOLS)} tools)")
    print(f"[{'PASS' if ok_sess else 'FAIL'}] MCP inkling_sessions")
    return 0 if (ok_init and ok_list and ok_sess) else 1


def main() -> int:
    if "--self-test" in sys.argv:
        return run_self_test()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
