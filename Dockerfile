FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-lock.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements-lock.txt
COPY . .
RUN useradd --create-home particle && mkdir -p data/raw data/processed models reports/metrics reports/figures && chown -R particle:particle /app
USER particle
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]
