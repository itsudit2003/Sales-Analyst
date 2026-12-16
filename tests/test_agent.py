import json

import httpx
from langchain_openai import ChatOpenAI

from src import agent


def fake_llm(replies):
    """A pretend OpenAI server that returns the given replies one by one."""
    calls = iter(replies)

    def handler(request):
        message, finish = next(calls)
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    return ChatOpenAI(model="m", base_url="http://fake/v1", api_key="x", max_retries=0,
                      http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def tool_call(sql):
    return ({"role": "assistant", "content": None, "tool_calls": [{
        "id": "c1", "type": "function",
        "function": {"name": "sql_query", "arguments": json.dumps({"sql": sql})}}]}, "tool_calls")


def test_agent_uses_tool_and_reports_sql():
    llm = fake_llm([tool_call("SELECT COUNT(*) FROM orders"),
                    ({"role": "assistant", "content": "There are 55000 orders."}, "stop")])
    result = agent.ask("How many orders?", agent.build_agent(llm))
    assert "55000" in result.answer
    assert result.sql_used == ["SELECT COUNT(*) FROM orders"]


def test_dangerous_sql_never_runs():
    llm = fake_llm([tool_call("DROP TABLE orders"),
                    ({"role": "assistant", "content": "I cannot do that."}, "stop")])
    result = agent.ask("Delete everything", agent.build_agent(llm))
    assert result.answer == "I cannot do that."
    assert tools_blocked()


def tools_blocked():
    from src.tools import sql_query_tool
    return sql_query_tool("SELECT COUNT(*) FROM orders").startswith("SQL used")  # data still intact