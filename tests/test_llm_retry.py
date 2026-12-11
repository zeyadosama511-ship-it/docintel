from pydantic import BaseModel

from app.services import llm


class Out(BaseModel):
    x: int


class FakeResponse:
    text = '{"x": 1}'


class FlakyModels:
    def __init__(self, failures: int):
        self.calls = 0
        self.failures = failures

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return FakeResponse()


def make_provider(failures, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)   # don't really wait in tests
    provider = llm.GeminiProvider.__new__(llm.GeminiProvider)  # skip __init__ (needs an API key)
    models = FlakyModels(failures)
    provider._client = type("C", (), {"models": models})()
    return provider, models


def test_temporary_503_is_retried_and_then_succeeds(monkeypatch):
    provider, models = make_provider(2, monkeypatch)
    assert provider.generate_json("hi", Out) == '{"x": 1}'
    assert models.calls == 3


def test_gives_up_after_max_attempts(monkeypatch):
    provider, models = make_provider(99, monkeypatch)
    try:
        provider.generate_json("hi", Out)
        assert False, "should have raised"
    except llm.LLMError:
        pass
    assert models.calls == llm.GEMINI_MAX_ATTEMPTS
