"""Step 2: classify the document and pull out its key data as validated JSON."""
from app.config import settings
from app.schemas import DocumentAnalysis
from app.services.llm import LLMError, LLMProvider, generate_validated

PROMPT_TEMPLATE = """You are a document analysis system. You handle Arabic and English documents.
The text below was extracted from a document (it may contain OCR mistakes — be tolerant of them).

Tasks:
1. Classify the document_type.
2. Detect the main language (ar, en, or mixed).
3. Write a short title and a 2-4 sentence summary in the document's main language.
4. Extract the most important key_fields (5-15 items). Use snake_case English names,
   and copy values exactly as they appear in the text. Never invent values.
5. Give a confidence between 0 and 1 for the document_type.

Document text:
\"\"\"
{text}
\"\"\"
"""


def analyze_text(text: str, provider: LLMProvider, retries: int = 1) -> DocumentAnalysis:
    if not text.strip():
        raise LLMError("The document has no readable text to analyze.")

    prompt = PROMPT_TEMPLATE.format(text=text[: settings.max_llm_chars])
    return generate_validated(provider, prompt, DocumentAnalysis, retries=retries)
