"""One door to every model. Local Ollama or a cloud model: only .env changes."""
import time
from dataclasses import dataclass
import json
from datetime import datetime, timezone
from pathlib import Path

import openai
from openai import OpenAI

from src.config import settings
from src.logger import get_logger

log = get_logger(__name__)


class LLMError(Exception):
    """Raised when the model cannot be reached or fails."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int

def _append_usage(record: dict, path: Path = Path("logs/llm_usage.jsonl")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

class LLMClient:
    def __init__(self, base_url: str = "", model: str = "", api_key: str | None = None,
                 proxy_key: str | None = None, http_client=None):
        base_url = base_url or settings.llm_base_url
        if not base_url:
            raise LLMError("LLM_BASE_URL is not set")
        # The Colab proxy wants an x-key header; OpenAI itself does not
        proxy_key = settings.llm_proxy_key if proxy_key is None else proxy_key
        headers = {"x-key": proxy_key} if proxy_key else {}
        self.model = model or settings.llm_model
        self._client = OpenAI(
            base_url=base_url,
            api_key=settings.llm_api_key if api_key is None else api_key,
            default_headers=headers,
            timeout=120,
            max_retries=2,
            http_client=http_client,
        )

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float | None = 0.0) -> LLMResult:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        if temperature is not None:  # some cloud models only accept their default
            extra["temperature"] = temperature
        start = time.perf_counter()
        try:
            r = self._client.chat.completions.create(
                model=self.model, messages=messages, **extra
            )
        except openai.OpenAIError as exc:
            log.error("LLM call failed: %s", type(exc).__name__)
            raise LLMError(f"Model call failed: {type(exc).__name__}") from exc
        seconds = time.perf_counter() - start
        usage = r.usage
        result = LLMResult(
            text=r.choices[0].message.content or "",
            seconds=round(seconds, 2),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
        log.info("LLM %s | %.1fs | %s+%s tokens", self.model, result.seconds,
                 result.prompt_tokens, result.completion_tokens)
        _append_usage({
            "ts": datetime.now(timezone.utc).isoformat(),
            "model": self.model,
            "seconds": result.seconds,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        })
        return result