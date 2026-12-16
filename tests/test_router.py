import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.router import REFUSAL, Answer, build_router_chain, parse_label


@pytest.mark.parametrize("text, label", [
    ("data", "data"), (" Policy. ", "policy"), ("other", "other"),
    ("The label is DATA", "data"), ("report", "report"), ("both", "both"), ("I think maybe...", "other"), ("", "other"),
])
def test_parse_label(text, label):
    assert parse_label(text) == label


def chain_for(label):
    calls = []
    data = lambda q: calls.append("data") or Answer("data", "d", ["SELECT 1"])
    policy = lambda q: calls.append("policy") or Answer("policy", "p")
    return build_router_chain(FakeListChatModel(responses=[label]), data, policy), calls


@pytest.mark.parametrize("label", ["data", "policy"])
def test_each_route_calls_only_its_handler(label):
    chain, calls = chain_for(label)
    assert chain.invoke("any question").route == label
    assert calls == [label]


def test_other_gets_a_polite_refusal_and_no_handler():
    chain, calls = chain_for("other")
    result = chain.invoke("Write me a poem")
    assert (result.route, result.answer) == ("other", REFUSAL) and calls == []


def test_confused_classifier_fails_closed():
    chain, calls = chain_for("hmm not sure")
    assert chain.invoke("???").route == "other" and calls == []


def test_report_label_gets_a_hint_not_a_report():
    chain, calls = chain_for("report")
    result = chain.invoke("report please")
    assert result.route == "report" and "POST /report" in result.answer and calls == []


def test_a_data_question_is_not_turned_into_a_report():
    chain, calls = chain_for("report")  # a small model over-using the 'report' label
    assert chain.invoke("Total revenue in 2025").route == "data" and calls == ["data"]


def test_real_report_words_keep_the_report_label():
    for question in ["Give me a performance report for 2025", "Quarterly summary please", "An overview of 2026"]:
        chain, calls = chain_for("report")
        assert chain.invoke(question).route == "report" and calls == []