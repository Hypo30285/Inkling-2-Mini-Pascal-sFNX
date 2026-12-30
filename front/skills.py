#!/usr/bin/env python3
"""front/skills.py — Safe, opt-in read-only local skills & OpenAI tool schemas
for Inkling-2-Mini-Pascal-sFNX (:8098).

Provides four strictly read-only, stdlib-only local skills:
  - get_gpu_telemetry     : Live nvidia-smi per-GPU VRAM, temp, watts & driver info.
  - list_workspace_files  : Bounded workspace directory listing (strict containment).
  - read_workspace_file   : Read-only line slice of a workspace file (capped 16 KiB).
  - python_ast_check      : Static Python syntax/AST validation (zero exec/eval).

Zero external dependencies; safe on Ivy Bridge Linux and Windows.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_READ_BYTES = 16384
MAX_LIST_ENTRIES = 200


def _resolve_contained(rel_path: str, root: Optional[str] = None) -> str:
    base = os.path.realpath(root or REPO_ROOT)
    candidate = os.path.realpath(os.path.join(base, rel_path or "."))
    if candidate != base and not candidate.startswith(base + os.sep):
        raise ValueError(f"Path escapes workspace root: {rel_path!r}")
    return candidate


def _skill_get_gpu_telemetry(args: Dict[str, Any]) -> Dict[str, Any]:
    want_gpu = args.get("gpu")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        return {"ok": False, "error": f"nvidia-smi unavailable: {exc}", "gpus": []}

    gpus: List[Dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx = int(parts[0]) if parts[0].isdigit() else len(gpus)
        if want_gpu is not None and int(want_gpu) != idx:
            continue
        used = int(float(parts[2])) if parts[2] not in ("", "N/A") else 0
        tot = int(float(parts[3])) if parts[3] not in ("", "N/A") else 0
        temp = int(float(parts[4])) if parts[4] not in ("", "N/A") else 0
        pwr = round(float(parts[5]), 1) if parts[5] not in ("", "N/A") else 0.0
        gpus.append({
            "index": idx,
            "name": parts[1],
            "used_mib": used,
            "free_mib": max(0, tot - used),
            "total_mib": tot,
            "temp_c": temp,
            "power_w": pwr,
            "driver": parts[6],
        })
    return {"ok": True, "gpus": gpus}


def _skill_list_workspace_files(args: Dict[str, Any], root: Optional[str] = None) -> Dict[str, Any]:
    sub = str(args.get("subdir") or ".")
    max_entries = max(1, min(MAX_LIST_ENTRIES, int(args.get("limit") or 80)))
    target = _resolve_contained(sub, root=root)
    if not os.path.isdir(target):
        return {"ok": False, "error": f"Not a directory: {sub}"}
    base = os.path.realpath(root or REPO_ROOT)
    items: List[str] = []
    for name in sorted(os.listdir(target)):
        if name.startswith(".git") or name == "__pycache__":
            continue
        full = os.path.join(target, name)
        rel = os.path.relpath(full, base)
        items.append(rel + ("/" if os.path.isdir(full) else ""))
        if len(items) >= max_entries:
            break
    return {"ok": True, "subdir": os.path.relpath(target, base), "entries": items, "count": len(items)}


def _skill_read_workspace_file(args: Dict[str, Any], root: Optional[str] = None) -> Dict[str, Any]:
    rel = str(args.get("path") or "").strip()
    if not rel:
        return {"ok": False, "error": "Missing required 'path'"}
    target = _resolve_contained(rel, root=root)
    if not os.path.isfile(target):
        return {"ok": False, "error": f"File not found: {rel}"}
    start_line = max(1, int(args.get("start_line") or 1))
    end_line = max(start_line, int(args.get("end_line") or (start_line + 120)))
    lines_out: List[str] = []
    total_bytes = 0
    truncated = False
    with open(target, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            if lineno < start_line:
                continue
            if lineno > end_line:
                truncated = True
                break
            b = len(line.encode("utf-8", errors="replace"))
            if total_bytes + b > MAX_READ_BYTES:
                truncated = True
                break
            lines_out.append(f"{lineno}: {line}")
            total_bytes += b
    return {
        "ok": True,
        "path": rel,
        "start_line": start_line,
        "lines_returned": len(lines_out),
        "truncated": truncated,
        "content": "".join(lines_out),
    }


def _skill_python_ast_check(args: Dict[str, Any]) -> Dict[str, Any]:
    code = str(args.get("code") or "")
    if not code.strip():
        return {"ok": False, "error": "Missing required 'code'"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "valid": False,
            "error": f"SyntaxError: {exc.msg}",
            "line": exc.lineno,
            "offset": exc.offset,
        }
    defs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    return {"ok": True, "valid": True, "definitions": defs[:40], "node_count": sum(1 for _ in ast.walk(tree))}


SKILL_REGISTRY: List[Dict[str, Any]] = [
    {
        "name": "get_gpu_telemetry",
        "read_only": True,
        "description": "Read live local NVIDIA Pascal GPU telemetry (VRAM used/free, temp C, power W, driver version).",
        "parameters": {
            "type": "object",
            "properties": {
                "gpu": {"type": "integer", "description": "Optional GPU index (omit for all GPUs)."},
            },
        },
    },
    {
        "name": "list_workspace_files",
        "read_only": True,
        "description": "List files and directories inside the current repository workspace (read-only, bounded).",
        "parameters": {
            "type": "object",
            "properties": {
                "subdir": {"type": "string", "description": "Relative subdirectory inside workspace (default '.')."},
                "limit": {"type": "integer", "description": "Maximum entries to return (1..200, default 80)."},
            },
        },
    },
    {
        "name": "read_workspace_file",
        "read_only": True,
        "description": "Read a line range from a text file inside the current workspace (capped at 16 KiB).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside the workspace."},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line+120)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "python_ast_check",
        "read_only": True,
        "description": "Statically parse and syntax-check a Python code snippet using ast.parse (no execution).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source code to syntax-check."},
            },
            "required": ["code"],
        },
    },
]


def get_openai_tool_schemas(names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    want = set(names) if names else None
    out: List[Dict[str, Any]] = []
    for sk in SKILL_REGISTRY:
        if want is not None and sk["name"] not in want:
            continue
        out.append({
            "type": "function",
            "function": {
                "name": sk["name"],
                "description": sk["description"],
                "parameters": sk["parameters"],
            },
        })
    return out


def execute_skill(name: str, arguments: Any, root: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
    elif isinstance(arguments, dict):
        args = arguments
    else:
        args = {}

    try:
        if name == "get_gpu_telemetry":
            return _skill_get_gpu_telemetry(args)
        if name == "list_workspace_files":
            return _skill_list_workspace_files(args, root=root)
        if name == "read_workspace_file":
            return _skill_read_workspace_file(args, root=root)
        if name == "python_ast_check":
            return _skill_python_ast_check(args)
        return {"ok": False, "error": f"Unknown skill: {name!r}"}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"Skill execution failed: {exc}"}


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

    schemas = get_openai_tool_schemas()
    check("Skill registry schema count", len(schemas) == 4, f"{len(schemas)} read-only skills")

    r_ast = execute_skill("python_ast_check", {"code": "def add(a, b):\n    return a + b\n"})
    r_bad = execute_skill("python_ast_check", {"code": "def broken(:\n    pass"})
    check("python_ast_check valid & syntax error", r_ast.get("valid") is True and r_bad.get("valid") is False)

    r_ls = execute_skill("list_workspace_files", {"subdir": "front", "limit": 20})
    check("list_workspace_files bounded listing", r_ls.get("ok") is True and "front/skills.py" in r_ls.get("entries", []))

    r_esc = execute_skill("read_workspace_file", {"path": "../../etc/passwd"})
    check("Path traversal containment guard", r_esc.get("ok") is False and "escapes workspace" in r_esc.get("error", ""))

    r_rd = execute_skill("read_workspace_file", {"path": "Makefile", "start_line": 1, "end_line": 5})
    check("read_workspace_file bounded slice", r_rd.get("ok") is True and r_rd.get("lines_returned") == 5)

    print(f"front.skills self-test: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(run_self_test())
    print(json.dumps({"skills": SKILL_REGISTRY}, indent=2))
