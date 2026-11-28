"""Kafka producer: streams YouTube comments into the `youtube-comments` topic.

Modes
  live    poll a list of videos for NEW comments (sorted by recent) forever
  replay  replay a CSV of collected comments at a fixed rate, for load tests

Every message carries `produced_at` (epoch ms) so the pipeline can measure
true end-to-end latency (producer -> Kafka -> Spark -> Elasticsearch).

    python producer/producer.py live --videos config/videos.txt
    python producer/producer.py replay --file data/comments_raw.csv --rate 200 --limit 20000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from kafka import KafkaProducer

TOPIC = os.getenv("KAFKA_TOPIC", "youtube-comments")
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
_running = True


def _stop(*_):
    global _running
    _running = False


def make_producer() -> KafkaProducer:
    for attempt in range(30):
        try:
            return KafkaProducer(
                bootstrap_servers=BOOTSTRAP,
                value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8"),
                acks="all", linger_ms=20, batch_size=64 * 1024, compression_type="gzip",
            )
        except Exception as exc:  # broker not ready yet
            print(f"Kafka not ready ({exc}); retry {attempt + 1}/30", flush=True)
            time.sleep(3)
    raise SystemExit("Could not connect to Kafka")


def now_ms() -> int:
    return int(time.time() * 1000)


def iso_from_epoch(sec) -> str | None:
    try:
        return datetime.fromtimestamp(float(sec), tz=timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


def parse_votes(v) -> int:
    s = str(v or "0").strip().upper().replace(",", "")
    mult = 1000 if s.endswith("K") else 1_000_000 if s.endswith("M") else 1
    try:
        return int(float(s.rstrip("KM")) * mult)
    except ValueError:
        return 0


# --------------------------------------------------------------------- live
def video_metadata(video_id: str) -> dict:
    import yt_dlp
    opts = {"quiet": True, "skip_download": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    up = info.get("upload_date")
    return {
        "video_id": video_id,
        "video_title": info.get("title"),
        "video_channel": info.get("channel"),
        "video_views": info.get("view_count"),
        "video_likes": info.get("like_count"),
        "video_published": f"{up[:4]}-{up[4:6]}-{up[6:]}" if up else None,
    }


def run_live(args, producer: KafkaProducer) -> None:
    from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader

    videos = [v.split("#")[0].strip() for v in Path(args.videos).read_text().splitlines()]
    videos = [v for v in videos if v]
    state_file = Path(args.state)
    seen: set[str] = set(json.loads(state_file.read_text())) if state_file.exists() else set()
    meta: dict[str, tuple[float, dict]] = {}
    dl = YoutubeCommentDownloader()
    first_pass = not seen

    while _running:
        sent_round = 0
        for vid in videos:
            if not _running:
                break
            if vid not in meta or time.time() - meta[vid][0] > args.meta_refresh:
                try:
                    meta[vid] = (time.time(), video_metadata(vid))
                except Exception as exc:
                    print(f"[meta failed] {vid}: {exc}", flush=True)
                    meta.setdefault(vid, (time.time(), {"video_id": vid}))
            m = meta[vid][1]
            sent, seen_streak = 0, 0
            limit = args.backfill if first_pass else args.max_per_poll
            try:
                for c in dl.get_comments_from_url(f"https://www.youtube.com/watch?v={vid}",
                                                  sort_by=SORT_BY_RECENT):
                    if c["cid"] in seen:
                        seen_streak += 1
                        if seen_streak >= 20:  # caught up with what we already sent
                            break
                        continue
                    seen_streak = 0
                    seen.add(c["cid"])
                    producer.send(TOPIC, key=vid, value={
                        **m, "comment_id": c["cid"], "author": c.get("author"),
                        "text": c.get("text"), "comment_likes": parse_votes(c.get("votes")),
                        "comment_time": iso_from_epoch(c.get("time_parsed")),
                        "produced_at": now_ms(),
                    })
                    sent += 1
                    if sent >= limit:
                        break
            except Exception as exc:
                print(f"[comments failed] {vid}: {exc}", flush=True)
            sent_round += sent
            print(f"{vid}: sent {sent} new comments", flush=True)
        producer.flush()
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(sorted(seen)))
        first_pass = False
        print(f"round done: {sent_round} new; sleeping {args.interval}s", flush=True)
        for _ in range(args.interval):
            if not _running:
                break
            time.sleep(1)


# ------------------------------------------------------------------- replay
def run_replay(args, producer: KafkaProducer) -> None:
    run_id = uuid.uuid4().hex[:6]
    with open(args.file, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]
    interval = 1.0 / args.rate if args.rate > 0 else 0
    start = time.perf_counter()
    for i, r in enumerate(rows):
        if not _running:
            break
        producer.send(TOPIC, key=r["video_id"], value={
            "video_id": r["video_id"], "video_title": r.get("video_title"),
            "comment_id": f"{r['comment_id']}-{run_id}", "author": r.get("author"),
            "text": r["text"], "comment_likes": parse_votes(r.get("votes")),
            "comment_time": iso_from_epoch(r.get("time_parsed")), "produced_at": now_ms(),
        })
        if interval:
            target = start + (i + 1) * interval
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        if (i + 1) % 1000 == 0:
            print(f"sent {i + 1}/{len(rows)} ({(i + 1) / (time.perf_counter() - start):,.0f} msg/s)", flush=True)
    producer.flush()
    took = time.perf_counter() - start
    print(f"replay {run_id}: {len(rows)} msgs in {took:.1f}s ({len(rows) / took:,.0f} msg/s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    live = sub.add_parser("live")
    live.add_argument("--videos", default="config/videos.txt")
    live.add_argument("--interval", type=int, default=60, help="seconds between polling rounds")
    live.add_argument("--backfill", type=int, default=300, help="comments per video on first run")
    live.add_argument("--max-per-poll", type=int, default=500)
    live.add_argument("--meta-refresh", type=int, default=900, help="seconds between metadata refreshes")
    live.add_argument("--state", default="data/producer_seen.json")
    rep = sub.add_parser("replay")
    rep.add_argument("--file", default="data/comments_raw.csv")
    rep.add_argument("--rate", type=float, default=100, help="messages/sec (0 = as fast as possible)")
    rep.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    producer = make_producer()
    try:
        (run_live if args.mode == "live" else run_replay)(args, producer)
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    sys.exit(main())
