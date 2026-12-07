from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings. Override any of them in a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Upload / OCR ---
    max_file_size_mb: int = 20
    # If a PDF page has fewer characters than this, treat it as scanned and run OCR
    min_chars_for_native_text: int = 30
    # Resolution used when turning a scanned PDF page into an image for OCR
    ocr_dpi: int = 200
    ocr_languages: list[str] = ["ar", "en"]

    # --- LLM (Step 2) ---
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    # Long documents are cut to this many characters before going to the LLM
    max_llm_chars: int = 15000

    # --- RAG (Step 3) ---
    # Multilingual (Arabic + English), small enough for CPU. Downloaded once (~470 MB).
    embedding_model: str = "intfloat/multilingual-e5-small"
    index_dir: str = "data/index"
    chunk_size: int = 800       # characters per chunk
    chunk_overlap: int = 150    # characters shared between neighbouring chunks
    preload_models: bool = True  # load the embedding model at startup, not on the first request
    top_k: int = 4              # how many chunks go to the LLM as context


settings = Settings()

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
