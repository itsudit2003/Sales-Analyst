"""Service layer: ask a question, start a report, decide on it, look it up. The API only calls these."""
import sqlite3
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.chat_model import get_chat_model
from src.config import ROOT
from src.rag import PolicyIndex
from src.router import build_classifier, make_default_handlers
from src.supervisor import build_supervisor_graph

CHECKPOINT_DB = ROOT / "data" / "checkpoints.db"


class ReportNotFound(Exception):
    pass


class ReportNotPending(Exception):
    pass


def build_default_report_graph():
    """The full supervisor graph with real model, real documents and a saved-to-disk checkpointer."""
    llm, index = get_chat_model(), PolicyIndex()
    data, policy = make_default_handlers(llm, index)
    classify = build_classifier(llm)
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    return build_supervisor_graph(llm, index, SqliteSaver(conn), classify.invoke, data, policy)


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def get_report(graph, thread_id: str) -> dict | None:
    snapshot = graph.get_state(_config(thread_id))
    values = snapshot.values
    if not values:
        return None
    status = "pending_approval" if snapshot.next else values.get("status", "completed")
    return {"thread_id": thread_id, "route": values.get("route", "report"), "status": status,
            "revision": values.get("revision", 0), "draft": values.get("draft"), "report": values.get("final"),
            "answer": values.get("answer"), "sql_used": values.get("sql_used", []),
            "citations": values.get("citations", [])}


def ask_question(graph, question: str) -> dict:
    thread_id = uuid.uuid4().hex
    graph.invoke({"question": question, "revision": 0}, _config(thread_id))
    return get_report(graph, thread_id)


def start_report(graph, year: int) -> dict:
    thread_id = uuid.uuid4().hex
    graph.invoke({"year": year, "revision": 0, "status": "drafting", "route": "report"}, _config(thread_id))
    return get_report(graph, thread_id)


def decide(graph, thread_id: str, approved: bool, feedback: str = "") -> dict:
    current = get_report(graph, thread_id)
    if current is None:
        raise ReportNotFound(thread_id)
    if current["status"] != "pending_approval":
        raise ReportNotPending(current["status"])
    graph.invoke(Command(resume={"approved": approved, "feedback": feedback}), _config(thread_id))
    return get_report(graph, thread_id)