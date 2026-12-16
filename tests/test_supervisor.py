import pytest

from src.reports import ask_question, decide, start_report
from src.router import REFUSAL, Answer
from src.supervisor import year_from


def test_data_route_uses_the_agent_and_finishes(make_graph):
    result = ask_question(make_graph("data"), "How many orders?")
    assert (result["route"], result["status"]) == ("data", "completed")
    assert result["sql_used"] == ["SELECT COUNT(*) FROM orders"] and "55000" in result["answer"]


def test_policy_route_returns_citations(make_graph):
    result = ask_question(make_graph("policy"), "Return window?")
    assert result["route"] == "policy" and result["citations"][0]["source"] == "returns_policy.pdf"


def test_other_route_is_refused(make_graph):
    result = ask_question(make_graph("other"), "Write me a poem")
    assert (result["route"], result["answer"]) == ("other", REFUSAL)


def test_report_route_pauses_for_approval_then_releases(make_graph):
    graph = make_graph("report")
    result = ask_question(graph, "Give me a performance report for 2025")
    assert result["route"] == "report" and result["status"] == "pending_approval"
    assert "Sales Performance Report 2025" in result["draft"] and result["report"] is None
    assert decide(graph, result["thread_id"], approved=True)["status"] == "approved"


def test_report_request_without_a_year_uses_the_latest(make_graph):
    result = ask_question(make_graph("report"), "report please")
    assert "Sales Performance Report 2026" in result["draft"]


def test_start_report_skips_the_classifier(make_graph):
    def must_not_run(question):
        raise AssertionError("classifier should not run for /report")
    result = start_report(make_graph(classify=must_not_run), 2025)
    assert result["status"] == "pending_approval"


def test_unknown_label_is_refused(make_graph):
    assert ask_question(make_graph("banana"), "???")["answer"] == REFUSAL


@pytest.mark.parametrize("text, year", [("report for 2025", 2025), ("report", 2026), ("report 1999", 2026),
                                        ("sales in 2030", 2026)])
def test_year_from(text, year):
    assert year_from(text) == year


# ---------- one question that needs both data and policy ----------
SPLIT_JSON = '{"data_question": "North return rate 2025", "policy_question": "What is the return rate target?"}'


def model_reply(prompt_text):
    if "Split it into two" in prompt_text:
        return SPLIT_JSON
    if "Sales data answer" in prompt_text:
        return "North is at 4.1 percent, below the 6 percent target [1]."
    return "- an insight"


def test_both_route_splits_runs_both_workers_and_combines(make_graph):
    asked = {}
    data = lambda q: asked.setdefault("data", q) and Answer("data", "North return rate is 4.1 percent.", ["SELECT 1"])
    policy = lambda q: asked.setdefault("policy", q) and Answer("policy", "Target is 6 percent [1].", [],
                                                                [{"source": "kpi_definitions.pdf", "page": 1}])
    graph = make_graph("both", data=data, policy=policy, reply=model_reply)
    result = ask_question(graph, "North return rate in 2025 and is it within target?")
    assert asked == {"data": "North return rate 2025", "policy": "What is the return rate target?"}  # each got its own half
    assert result["route"] == "both" and result["status"] == "completed"
    assert result["answer"] == "North is at 4.1 percent, below the 6 percent target [1]."
    assert result["sql_used"] == ["SELECT 1"] and result["citations"][0]["source"] == "kpi_definitions.pdf"


def test_unusable_split_gives_both_workers_the_full_question(make_graph):
    asked = []
    data = lambda q: asked.append(q) or Answer("data", "d", ["SELECT 1"])
    policy = lambda q: asked.append(q) or Answer("policy", "p", [], [])
    graph = make_graph("both", data=data, policy=policy, reply=lambda text: "not json at all")
    ask_question(graph, "the full question")
    assert asked == ["the full question", "the full question"]


def test_failed_merge_still_returns_both_answers(make_graph):
    def reply(text):
        if "Sales data answer" in text:
            raise RuntimeError("model down")
        return SPLIT_JSON
    data = lambda q: Answer("data", "DATA PART", ["SELECT 1"])
    policy = lambda q: Answer("policy", "POLICY PART", [], [])
    result = ask_question(make_graph("both", data=data, policy=policy, reply=reply), "question")
    assert "DATA PART" in result["answer"] and "POLICY PART" in result["answer"]