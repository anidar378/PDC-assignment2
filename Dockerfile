FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/model.pt \
    METRICS_PATH=/app/metrics.json

COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0 && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY app/ /app/app/
COPY model.pt /app/model.pt
COPY metrics.json /app/metrics.json

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
