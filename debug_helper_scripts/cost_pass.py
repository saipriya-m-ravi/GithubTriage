"""Cost and latency per LLM step, and per issue, from recorded eval data.

    uv run python debug_helper_scripts/cost_pass.py

No LLM calls: it reads the token counts and latencies the evals already
recorded. R1-R3 caches have exact input/output tokens and latency; R4 and R5
recorded total tokens only, so they are split with the input share measured
on R1-R3 (marked "est.").
"""

import json
import statistics
import sys
from pathlib import Path

PRICE_IN, PRICE_OUT = 0.15, 0.60  # $ per 1M tokens, gpt-oss-120b on Groq (Dec 2026)
PRED = Path(".githubtriage/eval/predictions")
EVALS = Path("evals/pydantic")
MODEL = "openai-gpt-oss-120b__low__"


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def cost(tin: float, tout: float) -> float:
    return (tin * PRICE_IN + tout * PRICE_OUT) / 1_000_000


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    steps = {}
    for name, file in (
        ("R1 classify", "classify-v1"),
        ("R2 duplicate verdict", "duplicates-v1"),
        ("R3 completeness", "completeness-v1"),
    ):
        data = [r for r in rows(PRED / f"{MODEL}{file}.jsonl") if r.get("input_tokens")]
        tin = statistics.mean(r["input_tokens"] for r in data)
        tout = statistics.mean(r["output_tokens"] for r in data)
        lat = [r["latency_s"] for r in data if r.get("latency_s")]
        steps[name] = {
            "n": len(data),
            "in": tin,
            "out": tout,
            "p50": pct(lat, 0.5),
            "p95": pct(lat, 0.95),
            "est": False,
        }

    share_in = sum(s["in"] for s in steps.values()) / sum(
        s["in"] + s["out"] for s in steps.values()
    )

    def from_totals(totals: list[int]) -> dict:
        t = statistics.mean(totals)
        return {
            "n": len(totals),
            "in": t * share_in,
            "out": t * (1 - share_in),
            "p50": None,
            "p95": None,
            "est": True,
        }

    answers = [
        r["tokens"]
        for split in ("dev", "test")
        for r in rows(EVALS / f"docs_answers_{split}.jsonl")
        if r.get("tokens")
    ]
    steps["R5 docs answer"] = from_totals(answers)
    repro = [
        r["result"]["attempt"]["tokens"]
        for split in ("dev", "test")
        for r in rows(EVALS / f"repro_agent_{split}.jsonl")
        if r.get("result") and r["result"].get("attempt")
    ]
    steps["R4 reproduction (agent)"] = from_totals(repro)

    print(f"Prices: ${PRICE_IN}/1M in, ${PRICE_OUT}/1M out (gpt-oss-120b, Groq)")
    print(f"Input share measured on R1-R3: {share_in:.0%}\n")
    print(
        f"{'step':26} {'n':>4} {'tokens in':>10} {'out':>7} {'$ per call':>11} "
        f"{'$ per 1k':>9} {'p50 s':>6} {'p95 s':>6}"
    )
    for name, s in steps.items():
        c = cost(s["in"], s["out"])
        mark = " est." if s["est"] else ""
        p50 = f"{s['p50']:.1f}" if s["p50"] is not None else "—"
        p95 = f"{s['p95']:.1f}" if s["p95"] is not None else "—"
        print(
            f"{name:26} {s['n']:4} {s['in']:10,.0f} {s['out']:7,.0f} "
            f"{c:11.6f} {c * 1000:9.2f} {p50:>6} {p95:>6}{mark}"
        )

    c = {k: cost(v["in"], v["out"]) for k, v in steps.items()}
    paths = {
        "feature / docs": c["R1 classify"] + c["R2 duplicate verdict"],
        "question": c["R1 classify"] + c["R2 duplicate verdict"] + c["R5 docs answer"],
        "bug": c["R1 classify"] + c["R2 duplicate verdict"] + c["R3 completeness"],
        "bug + reproduction": c["R1 classify"]
        + c["R2 duplicate verdict"]
        + c["R3 completeness"]
        + c["R4 reproduction (agent)"],
    }
    print("\nPer issue, by path (R1 ∥ R2 always; then R3, R5 or R4):")
    for name, v in paths.items():
        print(f"  {name:20} ${v:.5f} per issue  ≈ ${v * 1000:.2f} per 1,000 issues")

    freq = json.loads((EVALS / "frequencies.json").read_text("utf-8"))[
        "closed_issues_per_type"
    ]
    path_of = {"bug": "bug", "feature": "feature / docs", "docs": "feature / docs"}
    path_of["question"] = "question"
    total = sum(freq.values())
    blended = sum(paths[path_of[t]] * n for t, n in freq.items()) / total
    print(
        f"\nBlended over pydantic's real mix {freq} (reproduction off, its default):"
        f"\n  ${blended:.5f} per issue ≈ ${blended * 1000:.2f} per 1,000 issues"
    )
    r1, r2, r3 = (
        steps["R1 classify"],
        steps["R2 duplicate verdict"],
        steps["R3 completeness"],
    )
    print(
        "\nLLM latency, bug path (R1 ∥ R2, then R3): "
        f"p50 ≈ {max(r1['p50'], r2['p50']) + r3['p50']:.1f} s; "
        f"worst-case p95 ≈ {max(r1['p95'], r2['p95']) + r3['p95']:.1f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
