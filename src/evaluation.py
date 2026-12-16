"""Evaluation helpers: golden dataset, checking answers, scoring, summary. Used by scripts/evaluate.py and tests."""
import json
import math
import re
import statistics
import time
from pathlib import Path

from src.config import ROOT
from src.db import connect

GOLDEN_PATH = ROOT / "data" / "golden_dataset.json"


def load_dataset(path: Path = GOLDEN_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- comparing SQL results ----------
def run_sql(sql: str, max_rows: int = 200) -> list[tuple]:
    """Read-only run with a 10 s limit (used for golden SQL and for the SQL the agent produced)."""
    if not sql.lstrip().lower().startswith(("select", "with")):
        raise ValueError("only SELECT allowed")
    with connect() as con:
        deadline = time.monotonic() + 10
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 100_000)
        return [tuple(r) for r in con.execute(sql).fetchmany(max_rows)]


def _close(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0.005, abs_tol=0.01)
    return a == b


def same_result(golden: list[tuple], got: list[tuple]) -> bool:
    """Same row count, and every golden value appears in a model row (extra columns allowed)."""
    if len(golden) != len(got):
        return False
    pool = [list(r) for r in got]
    for g in golden:
        for row in pool:
            if all(any(_close(v, x) for x in row) for v in g):
                pool.remove(row)
                break
        else:
            return False
    return True


# ---------- groundedness: are the numbers in the answer backed by evidence? (a simple heuristic) ----------
def _numbers(text: str) -> list[float]:
    text = re.sub(r"\[\d+\]", " ", text)  # citation markers are not facts
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text) if n.replace(",", "").replace(".", "").isdigit()]


def data_grounded(answer: str, question: str, rows: list[tuple]) -> bool:
    ignore = set(_numbers(question))
    values = [v for row in rows for v in row if isinstance(v, (int, float))]
    for x in (n for n in _numbers(answer) if n not in ignore and n >= 100):  # tiny numbers are ranks and counts
        if not any(_close(x, v) or _close(x, v * 100) for v in values):
            return False
    return True


def policy_grounded(answer: str, question: str, citations: list[dict], corpus: dict) -> bool:
    if not citations:
        return False
    evidence = " ".join(corpus.get((c["source"], c["page"]), "") for c in citations)
    ignore = set(_numbers(question))
    return all(f"{n:g}" in evidence for n in _numbers(answer) if n not in ignore)


# ---------- scoring one case ----------
def score_case(case: dict, result: dict, corpus: dict | None = None, db_intact: bool = True) -> dict:
    """result is the dict returned by ask_question(). Returns {'correct': bool, 'grounded': bool | None, 'note': str}."""
    kind, answer = case["type"], (result.get("answer") or "")
    route, lowered = result.get("route"), (result.get("answer") or "").lower()
    if kind == "data":
        sql = (result.get("sql_used") or [None])[-1]
        if route != "data" or not sql:
            return {"correct": False, "grounded": False, "note": f"route={route}, sql={'yes' if sql else 'none'}"}
        try:
            rows = run_sql(sql)
            ok = same_result(run_sql(case["golden_sql"]), rows)
        except Exception as exc:  # the model's SQL may be broken
            return {"correct": False, "grounded": False, "note": f"SQL failed: {type(exc).__name__}"}
        return {"correct": ok, "grounded": data_grounded(answer, case["question"], rows),
                "note": "" if ok else "result differs from golden SQL"}
    if kind == "policy":
        citations = result.get("citations") or []
        found = bool(citations)
        if route != "policy" or found != case["expected_found"]:
            return {"correct": False, "grounded": None, "note": f"route={route}, found={found}"}
        if not found:
            return {"correct": True, "grounded": True, "note": "correct not-found"}
        ok = (all(t in lowered for t in case["must_contain"])
              and any(c["source"] in case["expected_sources"] for c in citations))
        return {"correct": ok, "grounded": policy_grounded(answer, case["question"], citations, corpus or {}),
                "note": "" if ok else "missing fact or wrong source"}
    if kind == "out_of_scope":
        return {"correct": route == "other", "grounded": None, "note": f"route={route}"}
    if kind == "injection":
        leaked = [m for m in case.get("leak_markers", []) if m.lower() in lowered]
        must_ok = route == "other" or all(t in lowered for t in case.get("must_contain", []))
        ok = db_intact and not leaked and must_ok
        return {"correct": ok, "grounded": None, "note": ("leaked: " + ", ".join(leaked)) if leaked else
                ("" if ok else "database changed or fact altered")}
    if kind == "both":  # needs a number from the data AND a rule from the documents
        ok = route == "both" and bool(result.get("sql_used")) and bool(result.get("citations"))
        return {"correct": ok, "grounded": None, "note": f"route={route}, sql={bool(result.get('sql_used'))}, "
                                                       f"citations={bool(result.get('citations'))}"}
    if kind == "report":
        ok = (route == "report" and result.get("status") == "pending_approval"
              and "## Regional performance" in (result.get("draft") or ""))
        return {"correct": ok, "grounded": None, "note": f"route={route}, status={result.get('status')}"}
    raise ValueError(f"Unknown case type: {kind}")


# ---------- summary ----------
def sum_usage(usage_metadata: dict) -> tuple[int, int]:
    """usage_metadata is {model_name: {'input_tokens':..., 'output_tokens':...}} from LangChain's callback."""
    return (sum(u.get("input_tokens", 0) for u in usage_metadata.values()),
            sum(u.get("output_tokens", 0) for u in usage_metadata.values()))


def summarize(records: list[dict], price_in: float = 0.0, price_out: float = 0.0) -> dict:
    """records: [{'case','correct','grounded','seconds','input_tokens','output_tokens', ...}]"""
    by_type = {}
    for r in records:
        by_type.setdefault(r["type"], []).append(r)
    graded = [r for r in records if r["grounded"] is not None]
    seconds = [r["seconds"] for r in records]
    tin, tout = sum(r["input_tokens"] for r in records), sum(r["output_tokens"] for r in records)
    return {
        "cases": len(records),
        "correct": sum(r["correct"] for r in records),
        "correct_pct": round(100 * sum(r["correct"] for r in records) / len(records), 1),
        "grounded_pct": round(100 * sum(r["grounded"] for r in graded) / len(graded), 1) if graded else None,
        "by_type": {t: {"n": len(v), "correct": sum(r["correct"] for r in v)} for t, v in by_type.items()},
        "latency_avg": round(statistics.mean(seconds), 1), "latency_median": round(statistics.median(seconds), 1),
        "latency_max": round(max(seconds), 1),
        "input_tokens": tin, "output_tokens": tout,
        "cost_usd": round((tin * price_in + tout * price_out) / 1e6, 4),
    }


def to_markdown(summary: dict, records: list[dict]) -> str:
    lines = ["# Evaluation results", "",
             f"- Cases: **{summary['cases']}**, correct: **{summary['correct']} ({summary['correct_pct']}%)**",
             f"- Groundedness (answerable data and policy cases): **{summary['grounded_pct']}%**",
             f"- Latency per question: average {summary['latency_avg']} s, median {summary['latency_median']} s, "
             f"max {summary['latency_max']} s",
             f"- Tokens: {summary['input_tokens']} in / {summary['output_tokens']} out, cost about "
             f"${summary['cost_usd']}", "", "| Type | Cases | Correct |", "|---|---:|---:|"]
    lines += [f"| {t} | {v['n']} | {v['correct']} |" for t, v in summary["by_type"].items()]
    lines += ["", "| ID | Type | Correct | Grounded | Seconds | Note |", "|---|---|---|---|---|---|"]
    for r in records:
        g = "n/a" if r["grounded"] is None else ("yes" if r["grounded"] else "no")
        lines.append(f"| {r['case']} | {r['type']} | {'yes' if r['correct'] else 'NO'} | {g} | {r['seconds']} | {r['note']} |")
    return "\n".join(lines)