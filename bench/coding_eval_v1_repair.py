#!/usr/bin/env python3
"""Execution-verified <=2 self-repair runner for bench/coding_eval_v1.py via bench/accuracy_harness.py.

Identical grading & zero-hint feedback protocol to Qwen4 Race:
grades each generated Python or C++17 solution by local execution, and on failure feeds
ONLY the real compiler diagnostic, Python traceback, or assertion mismatch back to the
model for up to `--max-retries` repair attempts (reporting pass@1, repair<=1, repair<=2).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import accuracy_harness as AH  # noqa: E402
import coding_eval_v1 as ce  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run coding_eval_v1 with an execution-verified <=2 self-repair loop."
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    ap.add_argument("--model-label", default="inkling-2-mini-pascal")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--think-temperature", type=float, default=0.6)
    ap.add_argument("--retry-think-temperature", type=float, default=-1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--penalty-last-n", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--thinking-budget", type=int, default=24576)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--only-pids", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    problems = ce.build_problems()
    if args.only_pids.strip():
        wanted = [p.strip() for p in args.only_pids.split(",") if p.strip()]
        wset = set(wanted)
        problems = [p for p in problems if p.pid in wset]

    model_id = AH.detect_model_id(args.base_url)
    hw_before = ce.query_hardware_telemetry()
    t0 = time.monotonic()
    results = []

    print(
        f"[{args.model_label}] Running {len(problems)} problems (max_retries={args.max_retries}, "
        f"T={args.temperature}, think_T={args.think_temperature}, effort={args.reasoning_effort}, "
        f"pen={args.presence_penalty}, budget={args.thinking_budget})",
        flush=True,
    )

    retry_tt = args.retry_think_temperature if args.retry_think_temperature >= 0.0 else None

    for idx, prob in enumerate(problems, 1):
        nonce = f"[Eval engine=sfnx-inkling problem={prob.pid} ts={time.time():.3f}]\n"
        init_msgs = [
            {"role": "system", "content": nonce + ce.SYSTEM_PROMPT},
            {"role": "user", "content": prob.prompt},
        ]

        def grade_fn(content: str):
            code = ce.extract_code_block(content, "", prob.lang)
            if code is None:
                return False, {"error_kind": "no_code_block", "error_detail": "No fenced code block extracted."}
            ok, kind, detail = ce.execute_solution(prob, code)
            return ok, {"error_kind": kind, "error_detail": detail}

        def repair_messages_fn(prev_content: str, meta: dict):
            kind = (meta or {}).get("error_kind", "error")
            detail = ((meta or {}).get("error_detail") or "")[:2500]
            repair_prompt = (
                f"Your previous implementation failed execution verification ({kind}):\n"
                f"```\n{detail}\n```\n"
                f"Diagnose the root cause concisely and return one complete corrected ```{prob.lang}``` "
                "implementation (with NO placeholders, NO ellipsis, and NO main() for C++)."
            )
            return [
                init_msgs[0],
                init_msgs[1],
                {"role": "assistant", "content": prev_content},
                {"role": "user", "content": repair_prompt},
            ]

        loop_res = AH.run_verified_code_loop(
            args.base_url,
            model_id,
            init_msgs,
            grade_fn,
            repair_messages_fn,
            max_retries=args.max_retries,
            base_seed=args.base_seed,
            retry_think_temperature=retry_tt,
            temperature=args.temperature,
            think_temperature=args.think_temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            penalty_last_n=args.penalty_last_n,
            reasoning_effort=args.reasoning_effort,
            reasoning_budget_tokens=args.thinking_budget,
            max_tokens=args.max_tokens,
        )
        loop_res["pid"] = prob.pid
        loop_res["track"] = prob.track
        results.append(loop_res)
        last_att = loop_res["attempts"][-1]
        status = (
            f"PASS(att={loop_res['attempts_used']})"
            if loop_res["passed"]
            else f"FAIL({(last_att.get('meta') or {}).get('error_kind', 'err')})"
        )
        print(
            f"  [{idx:02d}/{len(problems)}] {prob.pid:26s} {status:20s} "
            f"1st_tg={loop_res['first_tg_tps']:5.1f} tot_tok={loop_res['total_tokens']:5d} wall={loop_res['total_wall_s']:6.1f}s",
            flush=True,
        )

    hw_after = ce.query_hardware_telemetry()
    wall_total = round(time.monotonic() - t0, 2)
    n = len(results)
    p1 = sum(1 for r in results if r["pass_at_1"])
    pr1 = sum(1 for r in results if r["pass_after_repair_1"])
    pr2 = sum(1 for r in results if r["pass_after_repair_2"])
    first_tgs = [r["first_tg_tps"] for r in results if r["first_tg_tps"] > 0]
    med_tg = round(statistics.median(first_tgs), 2) if first_tgs else 0.0
    edac_delta = int(hw_after.get("edac_ce", 0)) - int(hw_before.get("edac_ce", 0))

    tracks = {}
    for tr in ("A_algo_py", "B_sys_py", "C_cpp17"):
        tr_rows = [r for r in results if r["track"] == tr]
        tracks[tr] = f"{sum(1 for r in tr_rows if r['passed'])}/{len(tr_rows)}"

    payload = {
        "model_label": args.model_label,
        "model_id": model_id,
        "temperature": args.temperature,
        "think_temperature": args.think_temperature,
        "retry_think_temperature": retry_tt,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "penalty_last_n": args.penalty_last_n,
        "reasoning_effort": args.reasoning_effort,
        "thinking_budget_tokens": args.thinking_budget,
        "max_tokens": args.max_tokens,
        "max_retries": args.max_retries,
        "total_problems": n,
        "pass_at_1": p1,
        "pass_after_repair_1": pr1,
        "pass_after_repair_2": pr2,
        "tracks_final": tracks,
        "median_first_tg_tps": med_tg,
        "total_tokens": sum(r["total_tokens"] for r in results),
        "total_wall_s": wall_total,
        "edac_ce_delta": edac_delta,
        "hw_before": hw_before,
        "hw_after": hw_after,
        "problems": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"==> pass@1={p1}/{n} ({100*p1/n:.1f}%) | repair<=1={pr1}/{n} ({100*pr1/n:.1f}%) | "
        f"repair<=2={pr2}/{n} ({100*pr2/n:.1f}%) | Tracks={tracks} | "
        f"med_1st_tg={med_tg} t/s | wall={wall_total}s | EDAC_delta={edac_delta}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
