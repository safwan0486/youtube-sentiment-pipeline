"""Writes classified comments to Elasticsearch from Spark executors."""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

INDEX = os.getenv("ES_INDEX", "youtube-comments")
ES_URL = os.getenv("ES_URL", "http://elasticsearch:9200")


def _iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def write_partition(rows) -> None:
    """foreachPartition target: bulk-index one partition.

    The comment id is used as the document _id, so a replayed Kafka message
    overwrites instead of creating a duplicate.
    """
    from elasticsearch import Elasticsearch, helpers

    rows = list(rows)
    if not rows:
        return
    es = Elasticsearch(ES_URL, request_timeout=30)
    now_ms = int(time.time() * 1000)
    actions = []
    for r in rows:
        d = r.asDict()
        produced = d.get("produced_at")
        d["indexed_at"] = _iso(now_ms)
        d["e2e_latency_ms"] = (now_ms - produced) if produced else None
        d["produced_at"] = _iso(produced)
        d["processed_at"] = d["processed_at"].isoformat() if d.get("processed_at") else None
        actions.append({"_index": INDEX, "_id": d["comment_id"], "_source": d})
    helpers.bulk(es, actions, chunk_size=1000, request_timeout=60)
    es.close()
