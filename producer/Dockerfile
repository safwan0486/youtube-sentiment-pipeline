FROM python:3.11-slim
WORKDIR /app
COPY producer/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY producer/producer.py .
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "producer.py"]
CMD ["live", "--videos", "/config/videos.txt", "--state", "/data/producer_seen.json"]
