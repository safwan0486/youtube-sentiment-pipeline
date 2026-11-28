"""One-shot setup: index templates in Elasticsearch, data views + dashboard in Kibana.

Explicit mappings instead of dynamic mapping, so `sentiment` is a keyword
and timestamps are real dates.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import urllib.request
import urllib.error

ES = os.getenv("ES_URL", "http://elasticsearch:9200")
KIBANA = os.getenv("KIBANA_URL", "http://kibana:5601")
HERE = Path(__file__).parent

COMMENTS_TEMPLATE = {
    "index_patterns": ["youtube-comments*"],
    "template": {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "1s"},
        "mappings": {"dynamic": "false", "properties": {
            "comment_id": {"type": "keyword"},
            "video_id": {"type": "keyword"},
            "video_title": {"type": "keyword", "fields": {"text": {"type": "text"}}},
            "video_channel": {"type": "keyword"},
            "video_views": {"type": "long"},
            "video_likes": {"type": "long"},
            "video_published": {"type": "date"},
            "author": {"type": "keyword"},
            "text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "clean_text": {"type": "text", "fielddata": True},
            "sentiment": {"type": "keyword"},
            "confidence": {"type": "float"},
            "comment_likes": {"type": "long"},
            "comment_time": {"type": "date"},
            "produced_at": {"type": "date"},
            "processed_at": {"type": "date"},
            "indexed_at": {"type": "date"},
            "e2e_latency_ms": {"type": "long"},
        }},
    },
}

METRICS_TEMPLATE = {
    "index_patterns": ["pipeline-metrics*"],
    "template": {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"properties": {
            "timestamp": {"type": "date"}, "batch_id": {"type": "long"},
            "input_rows": {"type": "long"}, "input_rows_per_sec": {"type": "float"},
            "processed_rows_per_sec": {"type": "float"}, "batch_duration_ms": {"type": "long"},
            "add_batch_ms": {"type": "long"},
        }},
    },
}


def req(method: str, url: str, body=None, headers=None, raw: bytes | None = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"Content-Type": "application/json", "kbn-xsrf": "true", **(headers or {})}
    r = urllib.request.Request(url, data=data, method=method, headers=h)
    with urllib.request.urlopen(r, timeout=30) as resp:
        return json.loads(resp.read() or b"{}")


def wait_for(url: str, name: str, ok=lambda j: True) -> None:
    for _ in range(120):
        try:
            if ok(req("GET", url)):
                print(f"{name} is up")
                return
        except Exception:
            pass
        time.sleep(3)
    sys.exit(f"{name} did not become ready")


def import_dashboard() -> None:
    path = HERE / "kibana_dashboard.ndjson"
    if not path.exists():
        print("no kibana_dashboard.ndjson yet; skipping dashboard import")
        return
    boundary = "----ytsent"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"d.ndjson\"\r\n"
            f"Content-Type: application/ndjson\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    res = req("POST", f"{KIBANA}/api/saved_objects/_import?overwrite=true", raw=body,
              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    print(f"dashboard import: success={res.get('success')} count={res.get('successCount')}")
    if not res.get("success"):
        print(json.dumps(res.get("errors"), indent=1)[:2000])


def main() -> None:
    wait_for(f"{ES}/_cluster/health", "Elasticsearch", lambda j: j.get("status") in ("green", "yellow"))
    req("PUT", f"{ES}/_index_template/youtube-comments", COMMENTS_TEMPLATE)
    req("PUT", f"{ES}/_index_template/pipeline-metrics", METRICS_TEMPLATE)
    for idx in ("youtube-comments", "pipeline-metrics"):
        try:
            req("PUT", f"{ES}/{idx}")
        except urllib.error.HTTPError as e:
            if e.code != 400:  # 400 = already exists
                raise
    print("index templates + indices ready")

    wait_for(f"{KIBANA}/api/status", "Kibana",
             lambda j: j.get("status", {}).get("overall", {}).get("level") == "available")
    for view_id, pattern, ts in (("youtube-comments", "youtube-comments*", "indexed_at"),
                                 ("pipeline-metrics", "pipeline-metrics*", "timestamp")):
        try:
            req("POST", f"{KIBANA}/api/data_views/data_view", {
                "data_view": {"id": view_id, "title": pattern, "name": view_id, "timeFieldName": ts},
                "override": True})
        except urllib.error.HTTPError as e:
            print(f"data view {view_id}: HTTP {e.code} {e.read()[:200]!r}")
    print("Kibana data views ready")
    import_dashboard()


if __name__ == "__main__":
    main()
