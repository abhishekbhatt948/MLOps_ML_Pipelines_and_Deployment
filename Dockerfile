FROM python:3.11-slim

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ /app
COPY /models /models

CMD ["python", "app/main.py"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s CMD curl --fail http://localhost:8000/health || exit 1