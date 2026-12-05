"""Analyzer tests use a fake LLM, so they need no API key and no internet."""
import json

import pytest

from app.schemas import DocumentType
from app.services.analyzer import analyze_text
from app.services.llm import LLMError

GOOD_JSON = json.dumps({
    "document_type": "invoice",
    "language": "ar",
    "title": "فاتورة ضريبية",
    "summary": "فاتورة من شركة النور بمبلغ 500 جنيه.",
    "key_fields": [{"name": "total_amount", "value": "500 EGP"}],
    "confidence": 0.95,
})


class FakeLLM:
    name = "fake"

    def __init__(self, responses: list[str]):
        self.responses = responses
        self.calls = 0

    def generate_json(self, prompt, schema):
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def test_valid_response_is_parsed():
    result = analyze_text("فاتورة رقم 123 الإجمالي 500 جنيه", FakeLLM([GOOD_JSON]))
    assert result.document_type == DocumentType.INVOICE
    assert result.key_fields[0].value == "500 EGP"


def test_bad_json_is_retried_once():
    llm = FakeLLM(["not json at all", GOOD_JSON])
    result = analyze_text("some text", llm)
    assert llm.calls == 2
    assert result.confidence == 0.95


def test_always_bad_json_raises():
    with pytest.raises(LLMError):
        analyze_text("some text", FakeLLM(["{}"]))


def test_empty_text_raises_without_calling_llm():
    llm = FakeLLM([GOOD_JSON])
    with pytest.raises(LLMError):
        analyze_text("   ", llm)
    assert llm.calls == 0
