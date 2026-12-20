# Slim Python base; CPU-only PyTorch comes from the extra index at the top of requirements.txt.
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the code, the saved models and the small data files the feature code reads (restaurants.csv, help_center.json).
COPY . .

# The language model and the Chroma store are not in the image: work offline so /support/ask refuses at once
# (refused: true) instead of trying to download a 1 GB model inside the container.
ENV HF_HUB_OFFLINE=1 ASSISTANT_STUB=1

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
