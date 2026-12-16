"""Report generator as a LangGraph workflow.

START -> Data Analyst  \\
                        >-> Report Writer -> Human Approval -> END
START -> Researcher    /         ^                |
                                 +--- revise -----+
"""
from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src import prompts
from src.config import settings
from src.llm import LLMError
from src.tools import run_query

MAX_REVISIONS = 3
TARGET_QUESTIONS = ["regional revenue targets", "profit margin target",
                    "return rate target", "how revenue and profit are defined"]
WRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", prompts.REPORT_SYSTEM),
    ("human", "Year: {year}\nData up to: {period_end}\n\nData:\n{table}\n\n"
              "Policy excerpts:\n{excerpts}\n{feedback_block}"),
])


class ReportState(TypedDict, total=False):
    year: int
    rows: list[dict]
    totals: dict
    period_end: str
    evidence: list[dict]
    insights: str
    draft: str
    feedback: str
    revision: int
    status: str
    final: str
    # filled by the supervisor graph for question answering
    question: str
    route: str
    answer: str
    sql_used: list[str]
    citations: list[dict]
    # used when one question needs both data and policy
    data_question: str
    policy_question: str
    data_answer: str
    policy_answer: str


# ---------- helpers (plain Python: numbers are computed here, never by the model) ----------
def _rates(row: dict) -> dict:
    row["margin_pct"] = round(row["profit"] / row["revenue"] * 100, 1) if row["revenue"] else 0.0
    row["return_rate_pct"] = round(row["items_returned"] / row["items_sold"] * 100, 1) if row["items_sold"] else 0.0
    return row


def _markdown_table(rows: list[dict], totals: dict) -> str:
    lines = ["| Region | Orders | Revenue | Profit | Margin % | Return rate % |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows + [{**totals, "region": "**Total**"}]:
        lines.append(f"| {r['region']} | {r['orders']:,} | {r['revenue']:,.2f} | {r['profit']:,.2f} "
                     f"| {r['margin_pct']} | {r['return_rate_pct']} |")
    return "\n".join(lines)


def _excerpts(evidence: list[dict]) -> str:
    return "\n".join(f"[{i}] ({e['source']}, page {e['page']}) {e['text']}" for i, e in enumerate(evidence, 1)) \
        or "(no policy excerpts found)"


def _assemble(state: ReportState) -> str:
    year, rows = state["year"], state["rows"]
    parts = [f"# Sales Performance Report {year}", f"*Data up to {state['period_end']}. Draft revision {state['revision']}.*",
             "## Key insights", state["insights"]]
    if rows:
        parts += ["## Regional performance", _markdown_table(rows, state["totals"])]
    sources = [f"[{i}] {e['source']}, page {e['page']}" for i, e in enumerate(state["evidence"], 1)]
    parts += ["## Sources", "\n".join(["- Sales database (read-only SQL)"] + [f"- {s}" for s in sources])]
    return "\n\n".join(parts)


# ---------- graph ----------
def add_report_nodes(graph, llm, index, run_sql=run_query) -> None:
    """Adds analyst, researcher, writer and approval to a graph (shared by report-only and supervisor graphs)."""
    writer_chain = WRITER_PROMPT | llm | StrOutputParser()  # LCEL inside a graph node

    def data_analyst(state: ReportState) -> dict:
        year = int(state["year"])  # int() makes the year safe to put in SQL
        sql = f"""
            SELECT r.name AS region, COUNT(DISTINCT o.order_id) AS orders,
                   ROUND(SUM(i.quantity * i.unit_price * (1 - i.discount)), 2) AS revenue,
                   ROUND(SUM(i.quantity * (i.unit_price * (1 - i.discount) - i.unit_cost)), 2) AS profit,
                   COUNT(i.item_id) AS items_sold, COUNT(rt.return_id) AS items_returned
            FROM order_items i JOIN orders o USING (order_id) JOIN customers c USING (customer_id)
            JOIN regions r USING (region_id) LEFT JOIN returns rt ON rt.item_id = i.item_id
            WHERE strftime('%Y', o.order_date) = '{year}'
            GROUP BY r.name ORDER BY revenue DESC"""
        result = run_sql(sql)
        rows = [_rates(dict(zip(result.columns, row))) for row in result.rows]
        totals = _rates({"orders": sum(r["orders"] for r in rows), "revenue": round(sum(r["revenue"] for r in rows), 2),
                         "profit": round(sum(r["profit"] for r in rows), 2),
                         "items_sold": sum(r["items_sold"] for r in rows),
                         "items_returned": sum(r["items_returned"] for r in rows)})
        end = run_sql(f"SELECT MAX(order_date) FROM orders WHERE strftime('%Y', order_date) = '{year}'").rows
        return {"rows": rows, "totals": totals, "period_end": (end[0][0] if end and end[0][0] else "n/a")}

    def researcher(state: ReportState) -> dict:
        seen, evidence = set(), []
        for question in TARGET_QUESTIONS:
            for chunk in index.search(question, 2):
                if chunk.score >= settings.rag_min_score and chunk.text not in seen:
                    seen.add(chunk.text)
                    evidence.append({"source": chunk.source, "page": chunk.page, "text": chunk.text})
        return {"evidence": evidence}

    def writer(state: ReportState) -> dict:
        if not state["rows"]:
            insights = f"No sales were found for {state['year']}."
        else:
            feedback = state.get("feedback", "")
            try:
                insights = writer_chain.invoke({
                    "year": state["year"], "period_end": state["period_end"],
                    "table": _markdown_table(state["rows"], state["totals"]),
                    "excerpts": _excerpts(state["evidence"]),
                    "feedback_block": f"\nReviewer feedback to address: {feedback}" if feedback else ""}).strip()
            except Exception as exc:
                raise LLMError(f"Report writer failed: {type(exc).__name__}") from exc
        draft_state = {**state, "insights": insights}
        return {"insights": insights, "draft": _assemble(draft_state)}

    def approval(state: ReportState) -> dict:
        # The graph pauses here and its state is saved. It resumes when someone supplies a decision.
        decision = interrupt({"draft": state["draft"], "revision": state["revision"]})
        if decision.get("approved"):
            return {"status": "approved", "final": state["draft"]}
        if state["revision"] >= MAX_REVISIONS:
            return {"status": "rejected", "feedback": decision.get("feedback", "")}
        return {"status": "revising", "feedback": decision.get("feedback", ""), "revision": state["revision"] + 1}

    graph.add_node("data_analyst", data_analyst)
    graph.add_node("researcher", researcher)
    graph.add_node("writer", writer)
    graph.add_node("approval", approval)
    graph.add_edge(["data_analyst", "researcher"], "writer")  # writer waits for both
    graph.add_edge("writer", "approval")
    graph.add_conditional_edges("approval", lambda s: "writer" if s["status"] == "revising" else END,
                                {"writer": "writer", END: END})


def build_report_graph(llm, index, checkpointer, run_sql=run_query):
    graph = StateGraph(ReportState)
    add_report_nodes(graph, llm, index, run_sql)
    graph.add_edge(START, "data_analyst")  # these two run in parallel
    graph.add_edge(START, "researcher")
    return graph.compile(checkpointer=checkpointer)