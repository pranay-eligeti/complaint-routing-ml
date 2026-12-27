# Serves the TF-IDF model from models/current. Not built on the author's machine (no Docker there).
# Build after training:  docker build -t complaint-routing .
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY models/current ./models/current
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "--factory", "complaints.serve:app_from_env", "--host", "0.0.0.0", "--port", "8000"]
