FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY heat2d/ ./heat2d/
COPY examples/ ./examples/
RUN pip install --no-cache-dir --no-deps .

RUN useradd --create-home appuser \
    && mkdir -p /data/output /tmp/matplotlib \
    && chown -R appuser:appuser /data/output /tmp/matplotlib \
    && chmod 1777 /tmp/matplotlib

USER appuser

ENTRYPOINT ["python", "-m", "heat2d"]
CMD ["--input", "/app/examples/config.json", "--output", "/data/output"]
