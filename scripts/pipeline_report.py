"""Print measured pipeline numbers from Elasticsearch: latency, throughput, sentiment mix.

    python scripts/pipeline_report.py               # everything indexed
    python scripts/pipeline_report.py --since 15m   # only the last 15 minutes
"""
from __future__ import annotations

import argparse
import json

from elasticsearch import Elasticsearch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--es", default="http://localhost:9200")
    ap.add_argument("--since", default=None, help="e.g. 15m, 2h")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    es = Elasticsearch(args.es)

    q = {"range": {"indexed_at": {"gte": f"now-{args.since}"}}} if args.since else {"match_all": {}}
    r = es.search(index="youtube-comments", size=0, query=q, track_total_hits=True, aggs={
        "lat": {"percentiles": {"field": "e2e_latency_ms", "percents": [50, 95, 99]}},
        "sent": {"terms": {"field": "sentiment"}},
        "first": {"min": {"field": "produced_at"}},
        "last": {"max": {"field": "indexed_at"}},
        "videos": {"cardinality": {"field": "video_id"}},
    })
    total = r["hits"]["total"]["value"]
    a = r["aggregations"]
    span_s = max((a["last"]["value"] or 0) - (a["first"]["value"] or 0), 1) / 1000
    m_q = {"range": {"timestamp": {"gte": f"now-{args.since}"}}} if args.since else {"match_all": {}}
    m = es.search(index="pipeline-metrics", size=0, query=m_q, aggs={
        "peak": {"max": {"field": "processed_rows_per_sec"}},
        "avg": {"avg": {"field": "processed_rows_per_sec"}},
        "batch_p50": {"percentiles": {"field": "batch_duration_ms", "percents": [50, 95]}},
        "batches": {"value_count": {"field": "batch_id"}},
    })["aggregations"]

    report = {
        "comments_indexed": total,
        "videos": a["videos"]["value"],
        "sentiment_share": {b["key"]: round(b["doc_count"] / max(total, 1), 4) for b in a["sent"]["buckets"]},
        "e2e_latency_ms": {k: round(v) if v else None for k, v in a["lat"]["values"].items()},
        "avg_end_to_end_throughput_per_sec": round(total / span_s, 1),
        "spark_batches": m["batches"]["value"],
        "spark_processed_rows_per_sec_avg": round(m["avg"]["value"] or 0, 1),
        "spark_processed_rows_per_sec_peak": round(m["peak"]["value"] or 0, 1),
        "spark_batch_duration_ms": {k: round(v) if v else None for k, v in m["batch_p50"]["values"].items()},
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return
    for k, v in report.items():
        print(f"{k:38} {v}")


if __name__ == "__main__":
    main()
