"""The one OpenAI-compatible client (LiteLLM in front of vLLM and Bedrock)."""

from functools import lru_cache

from openai import OpenAI

from app.config import get_settings


@lru_cache
def client() -> OpenAI:
    s = get_settings()
    return OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key)
