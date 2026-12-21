FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY eval ./eval
COPY sample_docs ./sample_docs

# Runtime data dirs (mount volumes here to persist the index/uploads)
RUN mkdir -p uploads chroma_db bm25_index

EXPOSE 8000

# GEMINI_API_KEY must be supplied at run time: docker run -e GEMINI_API_KEY=...
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
