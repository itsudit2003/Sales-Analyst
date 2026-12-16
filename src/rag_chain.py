"""RAG chain written in LCEL (LangChain Expression Language), with 'not found' gates and citations."""
import re
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough

from src import prompts
from src.chat_model import get_chat_model
from src.config import settings
from src.rag import PolicyIndex

NOT_FOUND = "I could not find this in the company documents."

PROMPT = ChatPromptTemplate.from_messages([
    ("system", prompts.KPI_SYSTEM),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


@dataclass(frozen=True)
class Citation:
    source: str
    page: int


@dataclass(frozen=True)
class PolicyAnswer:
    answer: str
    found: bool
    citations: list[Citation]


def _format_context(chunks) -> str:
    return "\n\n".join(f"[{i}] ({c.source}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, 1))


def _finish(state: dict) -> PolicyAnswer:
    """Gate 2 and citations: runs after the model has answered."""
    answer, chunks = state["raw"].strip(), state["chunks"]
    if NOT_FOUND.rstrip(".").lower() in answer.lower():
        return PolicyAnswer(NOT_FOUND, False, [])
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    chosen = [chunks[n - 1] for n in cited if 1 <= n <= len(chunks)] or chunks
    return PolicyAnswer(answer, True, list(dict.fromkeys(Citation(c.source, c.page) for c in chosen)))


def build_rag_chain(index, llm, k: int = 4, min_score: float = 0.30) -> Runnable:
    # step 1: fetch chunks and keep only the close ones (gate 1)
    retrieve = RunnableLambda(lambda q: [c for c in index.search(q, k) if c.score >= min_score])
    nothing_found = RunnableLambda(lambda _: PolicyAnswer(NOT_FOUND, False, []))
    # step 2: build the context, call the model, then check the answer (gate 2)
    generate = (
        RunnablePassthrough.assign(context=lambda state: _format_context(state["chunks"]))
        | RunnablePassthrough.assign(raw=PROMPT | llm | StrOutputParser())
        | RunnableLambda(_finish)
    )
    return (
        {"question": RunnablePassthrough(), "chunks": retrieve}  # runs both on the same input
        | RunnableBranch((lambda state: not state["chunks"], nothing_found), generate)
    )


def answer_policy_question(question: str, index=None, llm=None, k: int = 4,
                           min_score: float | None = None) -> PolicyAnswer:
    chain = build_rag_chain(index or PolicyIndex(), llm or get_chat_model(), k,
                            settings.rag_min_score if min_score is None else min_score)
    return chain.invoke(question)