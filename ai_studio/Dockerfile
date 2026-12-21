FROM python:3.11-slim

WORKDIR /app
COPY runner/ /app/runner/
COPY ai_studio/ /app/ai_studio/

ENV JIRAFALES_RUNTIME=ai_studio \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

EXPOSE 8080
CMD ["python3", "ai_studio/app.py"]
