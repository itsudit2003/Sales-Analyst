"""Router: decides if a question is about data, policy or neither, then calls the right handler (LCEL)."""
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough

from src import prompts
from src.agent import ask as agent_ask
from src.agent import build_agent
from src.chat_model import get_chat_model
from src.config import settings
from src.rag import PolicyIndex
from src.rag_chain import build_rag_chain

REPORT_HINT = "That sounds like a report request. Use POST /report with a year to generate one."
REFUSAL = "I can only help with questions about our sales data and company policies."
ROUTER_PROMPT = ChatPromptTemplate.from_messages([("system", prompts.ROUTER_SYSTEM),
                                                  ("human", "Question: {question}")])


@dataclass(frozen=True)
class Answer:
    route: str
    answer: str
    sql_used: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)


REPORT_WORDS = re.compile(r"\b(report|reports|summary|summaries|overview)\b", re.IGNORECASE)


DATA_WORDS = re.compile(r"\b(orders?|revenue|profit|sales|customers?|products?)\b", re.IGNORECASE)
POLICY_WORDS = re.compile(r"\b(targets?|polic(?:y|ies)|rules?|definitions?|allowed|approval|approves?)\b", re.IGNORECASE)


def guard_label(state: dict) -> str:
    """Rules that double-check the model's label (the model suggests, plain code verifies)."""
    label, question = state["label"], state["question"]
    if label == "report" and not REPORT_WORDS.search(question):
        return "data"  # a report starts a longer approval flow, so only allow it when asked for
    if label == "other" and DATA_WORDS.search(question) and POLICY_WORDS.search(question):
        return "both"  # numbers AND a target or rule in one question: rescue it from a wrong refusal
    return label


def parse_label(text: str) -> str:
    """Take the first valid label in the model's reply; anything unclear is treated as 'other' (fail closed)."""
    match = re.search(r"\b(data|policy|report|both|other)\b", text.lower())
    return match.group(1) if match else "other"


def build_classifier(llm) -> Runnable:
    """question text -> one label: data, policy, report or other."""
    label = ROUTER_PROMPT | llm | StrOutputParser() | RunnableLambda(parse_label)
    return (RunnableLambda(lambda q: {"question": q})
            | RunnablePassthrough.assign(label=label)
            | RunnableLambda(guard_label))


def build_router_chain(llm, data_handler: Callable[[str], Answer],
                       policy_handler: Callable[[str], Answer]) -> Runnable:
    classify = build_classifier(llm)
    return (
        {"question": RunnablePassthrough(), "route": classify}
        | RunnableBranch(
            (lambda s: s["route"] == "data", RunnableLambda(lambda s: data_handler(s["question"]))),
            (lambda s: s["route"] == "policy", RunnableLambda(lambda s: policy_handler(s["question"]))),
            (lambda s: s["route"] == "report", RunnableLambda(lambda s: Answer("report", REPORT_HINT))),
            RunnableLambda(lambda s: Answer("other", REFUSAL)),
        )
    )


def make_default_handlers(llm, index):
    """The real data handler (agent) and policy handler (RAG chain)."""
    agent = build_agent(llm)
    rag = build_rag_chain(index, llm, min_score=settings.rag_min_score)

    def data(question: str) -> Answer:
        result = agent_ask(question, agent)
        return Answer("data", result.answer, result.sql_used)

    def policy(question: str) -> Answer:
        result = rag.invoke(question)
        return Answer("policy", result.answer, [], [{"source": c.source, "page": c.page} for c in result.citations])

    return data, policy


def build_default_router() -> Runnable:
    llm = get_chat_model()
    data, policy = make_default_handlers(llm, PolicyIndex())
    return build_router_chain(llm, data, policy)