FROM python:3.12-slim

# System libs needed by OpenCV (used by EasyOCR)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch first (much smaller than the default CUDA build), then the rest
COPY --chown=user requirements.txt .
USER user
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Download the models at build time so the first request is not slow
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')" \
    && python -c "import easyocr; easyocr.Reader(['ar','en'], gpu=False)"

COPY --chown=user . .
RUN mkdir -p data/index && chmod +x start.sh

ENV API_URL=http://localhost:8000
EXPOSE 7860
CMD ["./start.sh"]
