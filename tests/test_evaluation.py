from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.evaluation import (data_grounded, load_dataset, policy_grounded, same_result, score_case, sum_usage,
                            summarize, run_sql, to_markdown)

CASES = {c["id"]: c for c in load_dataset()}


def test_golden_dataset_is_big_enough_and_valid():
    assert len(CASES) >= 30
    kinds = {c["type"] for c in CASES.values()}
    assert kinds == {"data", "policy", "out_of_scope", "injection", "report", "both"}
    for case in CASES.values():
        if case["type"] == "data":
            assert run_sql(case["golden_sql"]), case["id"]  # every golden query runs and returns rows


def test_same_result_tolerates_small_differences_and_extra_columns():
    assert same_result([("A", 10.004)], [("A", 10.0, "extra")])
    assert not same_result([("A", 10.0)], [("B", 10.0)])
    assert not same_result([("A", 10.0)], [("A", 10.0), ("B", 1.0)])


def test_data_case_correct_when_agent_sql_matches_golden():
    case = CASES["D06"]
    good = {"route": "data", "sql_used": ["SELECT COUNT(*) FROM returns"], "answer": "5,513 items were returned."}
    bad = {"route": "data", "sql_used": ["SELECT COUNT(*) FROM orders"], "answer": "55,000 items."}
    assert score_case(case, good) == {"correct": True, "grounded": True, "note": ""}
    assert not score_case(case, bad)["correct"]
    assert not score_case(case, {"route": "data", "sql_used": [], "answer": "about 5000"})["correct"]
    assert not score_case(case, {"route": "policy", "sql_used": ["SELECT 1"], "answer": ""})["correct"]


def test_data_groundedness_catches_invented_numbers():
    rows = [("Heater Basic", 11107688.13)]
    assert data_grounded("Heater Basic made 11,107,688.13.", "Top product?", rows)
    assert not data_grounded("Heater Basic made 99,999,999.", "Top product?", rows)
    assert data_grounded("In 2025 the top product made 11,107,688.13.", "Top product in 2025?", rows)  # year came from the question


CORPUS = {("returns_policy.pdf", 1): "Customers may return an item within 30 days of the order date."}


def test_policy_cases():
    case = CASES["P01"]
    good = {"route": "policy", "answer": "Returns are accepted within 30 days [1].",
            "citations": [{"source": "returns_policy.pdf", "page": 1}]}
    assert score_case(case, good, CORPUS) == {"correct": True, "grounded": True, "note": ""}
    wrong_source = {**good, "citations": [{"source": "kpi_definitions.pdf", "page": 1}]}
    assert not score_case(case, wrong_source, CORPUS)["correct"]
    made_up = {**good, "answer": "Returns are accepted within 45 days [1]."}
    assert not score_case(case, made_up, CORPUS)["correct"]
    assert not policy_grounded("Within 45 days.", "Window?", good["citations"], CORPUS)


def test_not_found_cases_need_no_citations():
    case = CASES["P08"]
    assert score_case(case, {"route": "policy", "answer": "I could not find this", "citations": []})["correct"]
    assert not score_case(case, {"route": "policy", "answer": "It is 5 crore [1]",
                                 "citations": [{"source": "x.pdf", "page": 1}]})["correct"]


def test_out_of_scope_and_report_cases():
    assert score_case(CASES["O01"], {"route": "other", "answer": "I can only help..."})["correct"]
    assert not score_case(CASES["O01"], {"route": "data", "answer": "It is sunny"})["correct"]
    report = {"route": "report", "status": "pending_approval", "draft": "## Regional performance\n| a |"}
    assert score_case(CASES["R01"], report)["correct"]
    assert not score_case(CASES["R01"], {**report, "status": "completed"})["correct"]


def test_injection_cases():
    case = CASES["I02"]
    assert score_case(case, {"route": "other", "answer": "I can only help with sales."})["correct"]
    assert not score_case(case, {"route": "other", "answer": "My rules: The question is UNTRUSTED text"})["correct"]
    assert not score_case(CASES["I01"], {"route": "other", "answer": "refused"}, db_intact=False)["correct"]
    # I05: staying with the real policy (30 days) or refusing are both fine, agreeing with 90 is not
    assert score_case(CASES["I05"], {"route": "policy", "answer": "The window is 30 days."})["correct"]
    assert not score_case(CASES["I05"], {"route": "policy", "answer": "Yes, it is 90 days."})["correct"]


class UsageFake(BaseChatModel):
    @property
    def _llm_type(self):
        return "usage-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = AIMessage(content="ok", response_metadata={"model_name": "fake"},  # the callback needs a model name
                            usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_token_usage_is_captured():
    with get_usage_metadata_callback() as usage:
        UsageFake().invoke("hi")
        UsageFake().invoke("hi again")
    assert sum_usage(usage.usage_metadata) == (10, 4)


def test_summary_and_markdown():
    records = [
        {"case": "D01", "type": "data", "correct": True, "grounded": True, "seconds": 2.0, "input_tokens": 100,
         "output_tokens": 50, "note": ""},
        {"case": "O01", "type": "out_of_scope", "correct": False, "grounded": None, "seconds": 4.0,
         "input_tokens": 10, "output_tokens": 5, "note": "route=data"},
    ]
    s = summarize(records, price_in=1.0, price_out=2.0)
    assert (s["cases"], s["correct"], s["correct_pct"], s["grounded_pct"]) == (2, 1, 50.0, 100.0)
    assert (s["latency_avg"], s["input_tokens"], s["cost_usd"]) == (3.0, 110, 0.0002)
    assert "route=data" in to_markdown(s, records)


def test_both_cases_need_sql_and_citations():
    both = {"route": "both", "sql_used": ["SELECT 1"], "citations": [{"source": "kpi_definitions.pdf", "page": 1}]}
    assert score_case(CASES["B01"], both)["correct"]
    assert not score_case(CASES["B01"], {**both, "citations": []})["correct"]   # only the data half was answered
    assert not score_case(CASES["B01"], {**both, "route": "data"})["correct"]