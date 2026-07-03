# HW4 bonus — one-shot Evidently drift job (run via `docker compose run --rm evidently`).
FROM python:3.11-slim
WORKDIR /app/monitoring/evidently

COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY build_reference.py drift_report.py run.sh ./
RUN chmod +x run.sh

ENV API_URL=http://serve:8080 \
    LABELED_PATH=/labeled/labeled_v1.parquet \
    REF_PATH=/data/reference.parquet \
    PRED_LOG=/data/predictions.jsonl \
    REPORT_PATH=/reports/drift_report.html \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["./run.sh"]
