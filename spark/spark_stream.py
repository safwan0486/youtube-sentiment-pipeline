"""Spark Structured Streaming job: Kafka -> clean + classify -> Elasticsearch.

Runs as a driver against a standalone Spark cluster (1 master + N workers).
Classification uses mapInPandas, so it runs vectorised on the executors and
each executor's Python worker loads the model once (see ytsent.inference).
Per-batch throughput is also written to the `pipeline-metrics` index.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.streaming import StreamingQueryListener

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:29092")
TOPIC = os.getenv("KAFKA_TOPIC", "youtube-comments")
TRIGGER = os.getenv("TRIGGER", "1 second")
CHECKPOINT = os.getenv("CHECKPOINT_DIR", "/checkpoints/youtube-comments")
MAX_OFFSETS = os.getenv("MAX_OFFSETS_PER_TRIGGER", "20000")
ES_URL = os.getenv("ES_URL", "http://elasticsearch:9200")

SCHEMA = T.StructType([
    T.StructField("comment_id", T.StringType()),
    T.StructField("video_id", T.StringType()),
    T.StructField("video_title", T.StringType()),
    T.StructField("video_channel", T.StringType()),
    T.StructField("video_views", T.LongType()),
    T.StructField("video_likes", T.LongType()),
    T.StructField("video_published", T.StringType()),
    T.StructField("author", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("comment_likes", T.LongType()),
    T.StructField("comment_time", T.StringType()),
    T.StructField("produced_at", T.LongType()),
])


OUT_SCHEMA = T.StructType(SCHEMA.fields + [
    T.StructField("clean_text", T.StringType()),
    T.StructField("sentiment", T.StringType()),
    T.StructField("confidence", T.DoubleType()),
])


def classify_batches(batches):
    """mapInPandas: runs on executors, model is loaded once per Python worker."""
    from ytsent.inference import classify_texts
    for pdf in batches:
        if pdf.empty:
            continue
        pred = classify_texts(pdf["text"])
        out = pd.concat([pdf.reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
        yield out[out["sentiment"].notna()]


class MetricsListener(StreamingQueryListener):
    """Ships Spark's own progress numbers (rows/sec, batch duration) to ES."""

    def __init__(self):
        from elasticsearch import Elasticsearch
        self.es = Elasticsearch(ES_URL)

    def onQueryStarted(self, event):
        print(f"query started: {event.id}", flush=True)

    def onQueryProgress(self, event):
        p = json.loads(event.progress.json)
        if p.get("numInputRows", 0) == 0:
            return
        doc = {
            "timestamp": p["timestamp"], "batch_id": p["batchId"],
            "input_rows": p["numInputRows"],
            "input_rows_per_sec": p.get("inputRowsPerSecond"),
            "processed_rows_per_sec": p.get("processedRowsPerSecond"),
            "batch_duration_ms": p.get("durationMs", {}).get("triggerExecution"),
            "add_batch_ms": p.get("durationMs", {}).get("addBatch"),
        }
        print(f"batch {doc['batch_id']}: {doc['input_rows']} rows, "
              f"{doc['processed_rows_per_sec'] or 0:,.0f} rows/s, {doc['batch_duration_ms']} ms", flush=True)
        try:
            self.es.index(index="pipeline-metrics", document=doc)
        except Exception as exc:
            print(f"metrics write failed: {exc}", flush=True)

    def onQueryIdle(self, event):
        pass

    def onQueryTerminated(self, event):
        print(f"query terminated: {event.exception}", flush=True)


def write_batch(df, batch_id: int) -> None:
    from ytsent.es_sink import write_partition
    df.foreachPartition(write_partition)


def main() -> None:
    spark = (SparkSession.builder.appName("youtube-sentiment-stream")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "6"))
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    spark.streams.addListener(MetricsListener())

    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest")
           .option("maxOffsetsPerTrigger", MAX_OFFSETS)
           .option("failOnDataLoss", "false")
           .load())

    parsed = (raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("c"))
              .select("c.*")
              .where(F.col("comment_id").isNotNull() & F.col("text").isNotNull()))

    enriched = (parsed.mapInPandas(classify_batches, OUT_SCHEMA)
                .withColumn("processed_at", F.current_timestamp()))

    query = (enriched.writeStream
             .foreachBatch(write_batch)
             .option("checkpointLocation", CHECKPOINT)
             .trigger(processingTime=TRIGGER)
             .start())
    print(f"Streaming {TOPIC} -> Elasticsearch every {TRIGGER}", flush=True)
    query.awaitTermination()


if __name__ == "__main__":
    main()
