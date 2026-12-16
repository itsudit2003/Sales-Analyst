from dataclasses import replace

import httpx
import pytest

from src import llm
from src.llm import LLMClient, LLMError


def make(handler):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return LLMClient(base_url="http://fake/v1", model="m", http_client=http)


def test_chat_returns_text_and_tokens():
    def ok(request):
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "hello"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})

    result = make(ok).chat([{"role": "user", "content": "hi"}])
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("hello", 5, 2)


def test_failure_becomes_llmerror():
    client = make(lambda request: httpx.Response(401, json={"error": {"message": "no"}}))
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])


def test_missing_base_url(monkeypatch):
    monkeypatch.setattr(llm, "settings", replace(llm.settings, llm_base_url=""))
    with pytest.raises(LLMError):
        LLMClient(base_url="")