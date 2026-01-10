FROM python:3.10-slim

# 1. Set working directory to project root
WORKDIR /app-root

# 2. Install dependencies
COPY app/requirements.txt /app-root/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 3. Copy application and model artifacts
COPY app /app-root/app
COPY models /app-root/models

# 4. Ensure Python can find the app package
ENV PYTHONPATH=/app-root

# 5. Expose port
EXPOSE 8000

# 6. Start FastAPI correctly
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
