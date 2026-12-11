"""LLM providers behind one tiny interface.

Every provider takes a prompt + a Pydantic model, and returns a raw JSON string.
Switching provider = changing LLM_PROVIDER in .env. Nothing else changes.
"""
import time
from typing import Protocol, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from app.config import settings


class LLMError(RuntimeError):
    pass


class LLMProvider(Protocol):
    name: str

    def generate_json(self, prompt: str, schema: type[BaseModel]) -> str: ...


GEMINI_MAX_ATTEMPTS = 4          # waits 2s, 4s, 8s between attempts
_TRANSIENT_CODES = {429, 500, 502, 503, 504}


def _is_transient(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    return code in _TRANSIENT_CODES or "UNAVAILABLE" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)


class GeminiProvider:
    """Google Gemini (free tier). Key from https://aistudio.google.com/apikey"""

    name = "gemini"

    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is missing. Put it in the .env file.")
        from google import genai

        self._client = genai.Client(api_key=settings.gemini_api_key)

    def generate_json(self, prompt: str, schema: type[BaseModel]) -> str:
        delay = 2.0
        for attempt in range(1, GEMINI_MAX_ATTEMPTS + 1):
            try:
                response = self._client.models.generate_content(
                    model=settings.gemini_model,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                        "temperature": 0.1,
                    },
                )
                return response.text
            except Exception as exc:
                # 503 "high demand" / 429 "rate limit" are temporary: wait and try again
                if _is_transient(exc) and attempt < GEMINI_MAX_ATTEMPTS:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError(f"Gemini request failed: {exc}") from exc
        raise LLMError("Gemini request failed")  # unreachable, keeps type checkers happy


class OllamaProvider:
    """Local model through Ollama (https://ollama.com). Fully offline, slower on CPU."""

    name = "ollama"

    def generate_json(self, prompt: str, schema: type[BaseModel]) -> str:
        try:
            resp = requests.post(
                f"{settings.ollama_url}/api/chat",
                json={
                    "model": settings.ollama_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "format": schema.model_json_schema(),
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=600,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed (is `ollama serve` running?): {exc}") from exc
        return resp.json()["message"]["content"]


def get_provider() -> LLMProvider:
    if settings.llm_provider == "ollama":
        return OllamaProvider()
    return GeminiProvider()


T = TypeVar("T", bound=BaseModel)


def generate_validated(provider: LLMProvider, prompt: str, schema: type[T], retries: int = 1) -> T:
    """Ask the LLM for JSON, validate it with Pydantic, retry if it comes back broken.

    Shared by the analyzer (Step 2) and the RAG chat (Step 3).
    """
    last_error: Exception | None = None
    for _ in range(retries + 1):
        raw = provider.generate_json(prompt, schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            last_error = exc
    raise LLMError(f"The LLM returned invalid data: {last_error}")
