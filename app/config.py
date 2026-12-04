from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings. Override any of them in a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    max_file_size_mb: int = 20
    # If a PDF page has fewer characters than this, treat it as scanned and run OCR
    min_chars_for_native_text: int = 30
    # Resolution used when turning a scanned PDF page into an image for OCR
    ocr_dpi: int = 200
    ocr_languages: list[str] = ["ar", "en"]


settings = Settings()

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
