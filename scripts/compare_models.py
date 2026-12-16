"""Run 10 NL-to-SQL questions on each model, check answers against golden SQL, write comparison.md.
Run from project root:  python -m scripts.compare_models"""
import math
import os
import time

from src import prompts
from src.db import connect
from src.llm import LLMClient, LLMError

YEAR = "strftime('%Y', o.order_date) = '2025'"
REV = "i.quantity * i.unit_price * (1 - i.discount)"
PROFIT = f"({REV} - i.quantity * i.unit_cost)"
BASE = "FROM order_items i JOIN orders o USING(order_id) JOIN products p USING(product_id) JOIN customers c USING(customer_id) JOIN regions r USING(region_id)"

QUESTIONS = [
    ("Total revenue in 2025", f"SELECT ROUND(SUM({REV}),2) {BASE} WHERE {YEAR}"),
    ("Top 5 products by profit in the North region",
     f"SELECT p.name, ROUND(SUM({PROFIT}),2) {BASE} WHERE r.name='North' GROUP BY p.product_id ORDER BY 2 DESC LIMIT 5"),
    ("How many orders did each region have in 2025?",
     f"SELECT r.name, COUNT(DISTINCT o.order_id) {BASE} WHERE {YEAR} GROUP BY r.name"),
    ("Which product category has the highest revenue?",
     f"SELECT p.category, ROUND(SUM({REV}),2) {BASE} GROUP BY p.category ORDER BY 2 DESC LIMIT 1"),
    ("What is the average discount given on order items?", "SELECT ROUND(AVG(discount),4) FROM order_items"),
    ("How many items were returned?", "SELECT COUNT(*) FROM returns"),
    ("Top 3 customers by revenue",
     f"SELECT c.name, ROUND(SUM({REV}),2) {BASE} GROUP BY c.customer_id ORDER BY 2 DESC LIMIT 3"),
    ("Monthly revenue for 2025",
     f"SELECT strftime('%Y-%m', o.order_date), ROUND(SUM({REV}),2) {BASE} WHERE {YEAR} GROUP BY 1 ORDER BY 1"),
    ("How many returns were there for each reason?", "SELECT reason, COUNT(*) FROM returns GROUP BY reason"),
    ("Total profit by customer segment",
     f"SELECT c.segment, ROUND(SUM({PROFIT}),2) {BASE} GROUP BY c.segment"),
]


def run_sql(sql: str, max_rows: int = 200) -> list[tuple]:
    """Read-only run with a 10 s limit. Phase 4 will harden this properly."""
    if not sql.lstrip().lower().startswith(("select", "with")):
        raise ValueError("only SELECT allowed")
    with connect() as con:
        deadline = time.monotonic() + 10
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 100_000)
        return [tuple(r) for r in con.execute(sql).fetchmany(max_rows)]


def _close(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0.005, abs_tol=0.01)  # small tolerance, not 1-decimal rounding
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


def evaluate(name: str, client: LLMClient, price_in: float, price_out: float, **chat_kw) -> dict:
    marks, seconds, tokens, cost = [], 0.0, 0, 0.0
    for question, golden_sql in QUESTIONS:
        try:
            r = client.chat(prompts.nl_to_sql(question), **chat_kw)
            seconds += r.seconds
            tokens += r.prompt_tokens + r.completion_tokens
            cost += (r.prompt_tokens * price_in + r.completion_tokens * price_out) / 1e6
            model_sql = prompts.extract_sql(r.text)
            want, got = run_sql(golden_sql), run_sql(model_sql)
            ok = same_result(want, got)
            if not ok:
                print(f"\n[{name}] WRONG: {question}\n  model SQL : {model_sql}"
                      f"\n  model rows: {got[:3]}\n  golden rows: {want[:3]}")
            marks.append("✅" if ok else "❌")
        except (LLMError, ValueError, Exception) as exc:  # one bad question must not stop the run
            marks.append("⚠️")
            print(f"[{name}] {question}: {type(exc).__name__}")
    return {"name": name, "marks": marks, "correct": marks.count("✅"),
            "avg_s": round(seconds / len(QUESTIONS), 1), "tokens": tokens, "cost": round(cost, 4)}


def main() -> None:
    results = [evaluate("Local Gemma (Colab)", LLMClient(), 0, 0)]
    if os.getenv("CLOUD_API_KEY") and os.getenv("CLOUD_MODEL"):
        cloud = LLMClient(base_url=os.getenv("CLOUD_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
                          model=os.environ["CLOUD_MODEL"], api_key=os.environ["CLOUD_API_KEY"], proxy_key="")
        results.append(evaluate(f"Cloud {cloud.model}", cloud,
                                float(os.getenv("CLOUD_PRICE_IN", 0)), float(os.getenv("CLOUD_PRICE_OUT", 0)),
                                temperature=None))
    lines = ["| Model | Correct | Avg sec/question | Tokens | Cost (USD) |", "|---|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['correct']}/10 | {r['avg_s']} | {r['tokens']} | {r['cost']} |" for r in results]
    lines += ["", "Per question:"] + [f"- {r['name']}: {' '.join(r['marks'])}" for r in results]
    lines += ["", "Questions:"] + [f"{n}. {q}" for n, (q, _) in enumerate(QUESTIONS, 1)]
    text = "\n".join(lines)
    print(text)
    open("comparison.md", "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()