from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from src import api
from src.db import DataAccessError

KEY = {"X-API-Key": "test-key"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "settings", replace(api.settings, api_key="test-key"))
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_bad_key_is_rejected(client, headers):
    assert client.get("/sales/summary", headers=headers).status_code == 401


def test_summary_has_all_regions(client):
    response = client.get("/sales/summary?year=2025", headers=KEY)
    assert response.status_code == 200
    assert len(response.json()) == 5


def test_invalid_year(client):
    assert client.get("/sales/summary?year=2030", headers=KEY).status_code == 422


def test_short_question(client):
    assert client.post("/ask", json={"question": "hi"}, headers=KEY).status_code == 422


def test_database_failure_gives_503(client, monkeypatch):
    def broken():
        raise DataAccessError("secret internal detail")

    monkeypatch.setattr(api, "connect", broken)
    response = client.get("/sales/summary", headers=KEY)
    assert response.status_code == 503
    assert "secret" not in response.text


def test_ask_data_question(client, make_graph, monkeypatch):
    monkeypatch.setattr(api, "get_report_graph", lambda: make_graph("data"))
    body = client.post("/ask", json={"question": "How many orders?"}, headers=KEY).json()
    assert body["route"] == "data" and body["sql_used"] == ["SELECT COUNT(*) FROM orders"]
    assert body["status"] == "completed" and body["thread_id"]


def test_ask_policy_question_has_citations(client, make_graph, monkeypatch):
    monkeypatch.setattr(api, "get_report_graph", lambda: make_graph("policy"))
    body = client.post("/ask", json={"question": "Return window?"}, headers=KEY).json()
    assert body["route"] == "policy" and body["citations"][0]["source"] == "returns_policy.pdf"


def test_ask_report_question_starts_an_approval_flow(client, make_graph, monkeypatch):
    graph = make_graph("report")
    monkeypatch.setattr(api, "get_report_graph", lambda: graph)
    body = client.post("/ask", json={"question": "report for 2025"}, headers=KEY).json()
    assert body["route"] == "report" and body["status"] == "pending_approval" and "decision" in body["answer"]
    url = f"/report/{body['thread_id']}/decision"
    assert client.post(url, json={"approved": True}, headers=KEY).json()["status"] == "approved"


def test_ask_mixed_question_returns_sql_and_citations(client, make_graph, monkeypatch):
    graph = make_graph("both", reply=lambda text: "Combined answer [1]." if "Sales data answer" in text else "not json")
    monkeypatch.setattr(api, "get_report_graph", lambda: graph)
    body = client.post("/ask", json={"question": "Return rate and its target?"}, headers=KEY).json()
    assert body["route"] == "both" and body["answer"] == "Combined answer [1]."
    assert body["sql_used"] and body["citations"][0]["source"] == "returns_policy.pdf"


def test_ask_requires_key(client):
    assert client.post("/ask", json={"question": "Return window?"}).status_code == 401


def test_model_failure_gives_503(client, monkeypatch):
    from src.llm import LLMError

    class Broken:
        def invoke(self, *a, **k):
            raise LLMError("secret detail")

        def get_state(self, *a, **k):
            raise LLMError("secret detail")

    monkeypatch.setattr(api, "get_report_graph", lambda: Broken())
    response = client.post("/ask", json={"question": "Return window?"}, headers=KEY)
    assert response.status_code == 503 and "secret" not in response.text


@pytest.fixture
def report_client(client, make_graph, monkeypatch):
    graph = make_graph("report")
    monkeypatch.setattr(api, "get_report_graph", lambda: graph)
    return client


def test_report_flow_start_then_approve(report_client):
    started = report_client.post("/report", json={"year": 2025}, headers=KEY).json()
    assert started["status"] == "pending_approval" and started["report"] is None
    url = f"/report/{started['thread_id']}"
    assert report_client.get(url, headers=KEY).json()["status"] == "pending_approval"
    done = report_client.post(url + "/decision", json={"approved": True}, headers=KEY).json()
    assert done["status"] == "approved" and done["report"]
    assert report_client.post(url + "/decision", json={"approved": True}, headers=KEY).status_code == 409


def test_report_errors(report_client):
    assert report_client.get("/report/" + "0" * 32, headers=KEY).status_code == 404
    assert report_client.get("/report/not-a-valid-id", headers=KEY).status_code == 422
    assert report_client.post("/report", json={"year": 2025}).status_code == 401
    assert report_client.post("/report", json={"year": 1999}, headers=KEY).status_code == 422