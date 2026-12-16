"""The supervisor graph: one router decides, specialist nodes do the work, reports pause for approval.

START -> router -+-> data_agent ---------------------------------> END
                 +-> policy_researcher --------------------------> END
                 +-> refuse -------------------------------------> END
                 +-> split -+-> data_part ----+                    (one question needing both)
                 |          +-> policy_part --+-> combine -------> END
                 +-> data_analyst ----+
                 +-> researcher ------+-> writer -> approval -> END   (reports; loops back on 'revise')
"""
import json
import re

from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from src import prompts
from src.report_graph import ReportState, add_report_nodes
from src.router import REFUSAL
from src.tools import run_query

DEFAULT_REPORT_YEAR = 2026
VALID_YEARS = range(2024, 2027)
SPLIT_PROMPT = ChatPromptTemplate.from_messages([SystemMessage(content=prompts.SPLIT_SYSTEM), ("human", "{question}")])
COMBINE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content=prompts.COMBINE_SYSTEM),
    ("human", "Question: {question}\n\nSales data answer: {data_answer}\n\nPolicy answer: {policy_answer}")])


def year_from(question: str) -> int:
    match = re.search(r"\b(20\d\d)\b", question)
    year = int(match.group(1)) if match else DEFAULT_REPORT_YEAR
    return year if year in VALID_YEARS else DEFAULT_REPORT_YEAR


def parse_split(raw: str) -> tuple[str, str]:
    """Read the model's JSON; raises if it is not usable."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
    parts = json.loads(cleaned)
    data_q, policy_q = str(parts["data_question"]).strip(), str(parts["policy_question"]).strip()
    if not data_q or not policy_q:
        raise ValueError("empty sub-question")
    return data_q, policy_q


def build_supervisor_graph(llm, index, checkpointer, classify, data_handler, policy_handler, run_sql=run_query):
    """classify(question) -> 'data' | 'policy' | 'report' | 'both' | 'other';  handlers(question) -> Answer."""
    graph = StateGraph(ReportState)
    add_report_nodes(graph, llm, index, run_sql)
    split_chain = SPLIT_PROMPT | llm | StrOutputParser()
    combine_chain = COMBINE_PROMPT | llm | StrOutputParser()

    def router(state: ReportState) -> dict:
        if state.get("route"):  # /report already knows what it wants: skip the classifier
            return {}
        label = classify(state["question"])
        return {"route": label, "year": year_from(state["question"])} if label == "report" else {"route": label}

    def data_agent(state: ReportState) -> dict:
        result = data_handler(state["question"])
        return {"answer": result.answer, "sql_used": result.sql_used}

    def policy_researcher(state: ReportState) -> dict:
        result = policy_handler(state["question"])
        return {"answer": result.answer, "citations": result.citations}

    def refuse(state: ReportState) -> dict:
        return {"answer": REFUSAL}

    # --- one question that needs both data and policy ---
    def split(state: ReportState) -> dict:
        question = state["question"]
        try:
            data_q, policy_q = parse_split(split_chain.invoke({"question": question}))
        except Exception:  # unusable split: each worker simply gets the full question
            data_q = policy_q = question
        return {"data_question": data_q, "policy_question": policy_q}

    def data_part(state: ReportState) -> dict:  # separate keys, because both parts run at the same time
        result = data_handler(state["data_question"])
        return {"data_answer": result.answer, "sql_used": result.sql_used}

    def policy_part(state: ReportState) -> dict:
        result = policy_handler(state["policy_question"])
        return {"policy_answer": result.answer, "citations": result.citations}

    def combine(state: ReportState) -> dict:
        data_answer, policy_answer = state["data_answer"], state["policy_answer"]
        try:
            text = combine_chain.invoke({"question": state["question"], "data_answer": data_answer,
                                         "policy_answer": policy_answer}).strip()
            if not text:
                raise ValueError("empty answer")
        except Exception:  # never lose the two real answers because the merge step failed
            text = f"From the sales data: {data_answer}\n\nFrom the company policy: {policy_answer}"
        return {"answer": text}

    def choose(state: ReportState):
        route = state["route"]
        if route == "report":
            return ["data_analyst", "researcher"]  # fan out: both run in parallel
        return {"data": "data_agent", "policy": "policy_researcher", "both": "split"}.get(route, "refuse")

    for name, node in [("router", router), ("data_agent", data_agent), ("policy_researcher", policy_researcher),
                       ("refuse", refuse), ("split", split), ("data_part", data_part),
                       ("policy_part", policy_part), ("combine", combine)]:
        graph.add_node(name, node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", choose, ["data_agent", "policy_researcher", "refuse", "split",
                                                   "data_analyst", "researcher"])
    graph.add_edge("split", "data_part")  # these two run in parallel
    graph.add_edge("split", "policy_part")
    graph.add_edge(["data_part", "policy_part"], "combine")  # combine waits for both
    for node in ("data_agent", "policy_researcher", "refuse", "combine"):
        graph.add_edge(node, END)
    return graph.compile(checkpointer=checkpointer)