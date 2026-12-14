#!/usr/bin/env python3
"""Accuracy harness primitives for sfnx-inkling2-pascal: execution-verified <=2 repair loops."""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Callable, Optional

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def detect_model_id(base_url: str) -> str:
    """Return the first served model ID from an OpenAI-compatible `/v1/models` endpoint."""
    req = urllib.request.Request(f"{base_url.rstrip('/')}/models", method="GET")
    with _NO_PROXY_OPENER.open(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    return models[0]["id"] if models else "inkling-2-mini-pascal"


def chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    model: str,
    *,
    temperature: float = 0.0,
    think_temperature: Optional[float] = 0.6,
    top_p: float = 0.95,
    top_k: int = 0,
    presence_penalty: float = 0.0,
    penalty_last_n: int = 4096,
    reasoning_effort: str = "high",
    reasoning_budget_tokens: Optional[int] = 24576,
    max_tokens: int = 32768,
    seed: int = 42,
    timeout: int = 900,
) -> dict[str, Any]:
    """Call `/v1/chat/completions` bypassing loopback proxies and return parsed metrics."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": presence_penalty,
        "penalty_last_n": penalty_last_n,
        "reasoning_effort": reasoning_effort,
        "seed": seed,
        "stream": False,
    }
    if think_temperature is not None and think_temperature >= 0.0:
        body["think_temperature"] = think_temperature
    if reasoning_budget_tokens is not None and reasoning_budget_tokens > 0:
        body["reasoning_budget_tokens"] = reasoning_budget_tokens

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0

    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = raw.get("usage") or {}
    timings = raw.get("timings") or {}

    prompt_tok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    comp_tok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    reason_tok = int(usage.get("reasoning_tokens") or 0)
    pp_tps = float(timings.get("prompt_per_second") or 0.0)
    tg_tps = float(
        timings.get("predicted_per_second")
        or ((comp_tok / wall_s) if wall_s > 0 and comp_tok > 0 else 0.0)
    )

    return {
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "reasoning_tokens": reason_tok,
        "pp_tps": round(pp_tps, 1),
        "tg_tps": round(tg_tps, 1),
        "dspark_acc": float(timings.get("dspark_acc") or 0.0),
        "wall_s": round(wall_s, 3),
        "raw": raw,
    }


def run_verified_code_loop(
    base_url: str,
    model: str,
    initial_messages: list[dict[str, Any]],
    grade_fn: Callable[[str], tuple[bool, Any]],
    repair_messages_fn: Callable[[str, Any], list[dict[str, Any]]],
    *,
    max_retries: int = 2,
    base_seed: int = 42,
    retry_think_temperature: Optional[float] = None,
    completion_fn: Callable[..., dict[str, Any]] = chat_completion,
    **gen_kwargs: Any,
) -> dict[str, Any]:
    """Generate code, grade it locally, and run up to `max_retries` zero-hint repair turns."""
    attempts: list[dict[str, Any]] = []
    messages = initial_messages
    pass_flags: list[bool] = []
    passed = False
    last_content = ""
    last_meta: Any = None

    for attempt_idx in range(1 + max(0, max_retries)):
        seed = base_seed + attempt_idx
        kw = dict(gen_kwargs)
        if attempt_idx > 0 and retry_think_temperature is not None and retry_think_temperature >= 0.0:
            kw["think_temperature"] = retry_think_temperature
        res = completion_fn(base_url, messages, model, seed=seed, **kw)
        content = res.get("content") or ""
        ok, meta = grade_fn(content)
        attempts.append({
            "attempt": attempt_idx,
            "seed": seed,
            "passed": bool(ok),
            "meta": meta,
            "finish_reason": res.get("finish_reason", ""),
            "prompt_tokens": int(res.get("prompt_tokens") or 0),
            "completion_tokens": int(res.get("completion_tokens") or 0),
            "reasoning_tokens": int(res.get("reasoning_tokens") or 0),
            "pp_tps": float(res.get("pp_tps") or 0.0),
            "tg_tps": float(res.get("tg_tps") or 0.0),
            "dspark_acc": float(res.get("dspark_acc") or 0.0),
            "wall_s": float(res.get("wall_s") or 0.0),
        })
        pass_flags.append(bool(ok))
        last_content = content
        last_meta = meta
        if ok:
            passed = True
            break
        if attempt_idx < max(0, max_retries):
            messages = repair_messages_fn(last_content, last_meta)

    pass_at_1 = pass_flags[0] if pass_flags else False
    pass_after_repair_1 = pass_at_1 or (pass_flags[1] if len(pass_flags) > 1 else False)
    pass_after_repair_2 = pass_after_repair_1 or (pass_flags[2] if len(pass_flags) > 2 else False)

    return {
        "passed": passed,
        "pass_at_1": pass_at_1,
        "pass_after_repair_1": pass_after_repair_1,
        "pass_after_repair_2": pass_after_repair_2,
        "attempts_used": len(attempts),
        "attempts": attempts,
        "total_tokens": sum(a["completion_tokens"] for a in attempts),
        "total_wall_s": round(sum(a["wall_s"] for a in attempts), 3),
        "first_tg_tps": attempts[0]["tg_tps"] if attempts else 0.0,
    }
