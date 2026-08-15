FROM python:3.12-slim

WORKDIR /app

# Install dependencies first for better layer caching.
COPY pyproject.toml README.md ./
COPY reposage ./reposage
RUN pip install --no-cache-dir -e .

EXPOSE 8000

# Launch the web UI. Mount your repo and pass ANTHROPIC_API_KEY at runtime:
#   docker run -e ANTHROPIC_API_KEY=sk-ant-... -p 8000:8000 -v /path/to/repo:/repo reposage
CMD ["uvicorn", "reposage.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
