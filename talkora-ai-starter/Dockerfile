FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 talkora
COPY --chown=talkora:talkora server ./server
COPY --chown=talkora:talkora prompts ./prompts
COPY --chown=talkora:talkora phase3 ./phase3
COPY --chown=talkora:talkora curriculum_sources ./curriculum_sources
USER talkora
EXPOSE 8002
CMD ["python","-m","server.launch","--host","0.0.0.0","--port","8002"]
