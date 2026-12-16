import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from src.rag import Chunk
from src.router import Answer
from src.supervisor import build_supervisor_graph


class FakeIndex:
    def search(self, question, k=4):
        return [Chunk("All regions must keep the return rate below 6 percent.", "regional_targets.pdf", 1, 0.6)]


@pytest.fixture
def make_graph():
    """Builds a supervisor graph with fake model, fake classifier and fake handlers."""
    def make(label="data", insight="- an insight", classify=None, data=None, policy=None, reply=None):
        data = data or (lambda q: Answer("data", "There are 55000 orders.", ["SELECT COUNT(*) FROM orders"]))
        policy = policy or (lambda q: Answer("policy", "Thirty days [1].", [],
                                             [{"source": "returns_policy.pdf", "page": 1}]))
        llm = RunnableLambda(lambda prompt: reply(prompt.to_string()) if reply else insight)
        return build_supervisor_graph(llm, FakeIndex(), InMemorySaver(), classify or (lambda q: label), data, policy)
    return make