# Use slim python image to reduce size/attack surface
FROM python:3.9-slim

WORKDIR /app

# Copy requirements first (Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
# Ensure models directory exists (or copy pre-trained model)
COPY models/ ./models/

# Expose port for FastAPI
EXPOSE 8000

# Run Uvicorn server
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]