FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[semantic,voice]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENV DOC_CHAT_DATA=/app/data DOC_CHAT_MODELS=/app/models DOC_CHAT_SEARCH=hybrid
WORKDIR /app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels \
    && useradd --create-home --uid 10001 app
# the embedding and Whisper models are downloaded at build time, so the container works without internet access
RUN python -c "from doc_chat.embeddings import LocalEmbedder; LocalEmbedder().embed(['test'])" \
    && python -c "from doc_chat.speech import Speaker, Transcriber; Transcriber()._load(); Speaker()._load()" \
    && chown -R app:app /app/models
RUN mkdir -p /app/data && chown app:app /app/data
VOLUME ["/app/data"]
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=2)"
CMD ["uvicorn", "doc_chat.app:app", "--host", "0.0.0.0", "--port", "8000"]
