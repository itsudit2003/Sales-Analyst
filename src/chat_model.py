"""One place that builds the LangChain chat model from .env (agent, RAG chain and router all use it)."""
from langchain_openai import ChatOpenAI

from src.config import settings


def get_chat_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        default_headers={"x-key": settings.llm_proxy_key} if settings.llm_proxy_key else {},
        temperature=0,
        timeout=120,
        max_retries=2,
    )