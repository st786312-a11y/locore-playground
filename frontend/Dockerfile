FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY frontend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY frontend/ ./frontend/
EXPOSE 7860
CMD ["python", "frontend/app.py"]
