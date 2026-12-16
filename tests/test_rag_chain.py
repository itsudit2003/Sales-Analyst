from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.rag import Chunk
from src.rag_chain import NOT_FOUND, answer_policy_question, build_rag_chain


class FakeIndex:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, question, k=4):
        return self.chunks


def llm(text):
    return FakeListChatModel(responses=[text])


GOOD = Chunk("Customers may return an item within 30 days.", "returns_policy.pdf", 1, 0.54)
OKAY = Chunk("Return rate is returned items divided by items sold.", "kpi_definitions.pdf", 1, 0.44)
WEAK = Chunk("Targets are reviewed each quarter.", "regional_targets.pdf", 1, 0.19)


def test_weak_matches_mean_not_found_and_no_model_call():
    model = llm("should not be used")
    result = answer_policy_question("CEO salary?", FakeIndex([WEAK]), model, min_score=0.30)
    assert (result.answer, result.found, result.citations) == (NOT_FOUND, False, [])
    assert model.i == 0  # the fake model was never asked


def test_answer_carries_only_cited_sources():
    result = answer_policy_question("Return window?", FakeIndex([GOOD, OKAY, WEAK]),
                                    llm("Returns are accepted within 30 days [1]."), min_score=0.30)
    assert result.found and [(c.source, c.page) for c in result.citations] == [("returns_policy.pdf", 1)]


def test_model_can_still_say_not_found():
    result = answer_policy_question("Odd", FakeIndex([GOOD]), llm(NOT_FOUND), min_score=0.30)
    assert not result.found and result.citations == []


def test_uncited_answer_falls_back_to_retrieved_sources():
    result = answer_policy_question("Return window?", FakeIndex([GOOD, OKAY]), llm("Thirty days."), min_score=0.30)
    assert len(result.citations) == 2


def test_chain_is_a_real_runnable():
    chain = build_rag_chain(FakeIndex([GOOD]), llm("30 days [1]."))
    assert chain.invoke("Return window?").found
    assert [r.found for r in chain.batch(["a"])] == [True]