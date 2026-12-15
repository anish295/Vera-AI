FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py logging_utils.py storage.py grounding.py composer.py conversation_handlers.py bot.py ./

EXPOSE 8080

# Single worker so in-memory state + SQLite stay consistent without cross-process races
CMD ["sh", "-c", "uvicorn bot:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
