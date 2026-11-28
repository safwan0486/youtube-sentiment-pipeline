"""Collect a batch training corpus of Malaysia-related YouTube comments.

No API key needed: yt-dlp searches each keyword for videos, and
youtube-comment-downloader fetches their comments. English comments are kept
(langdetect).

    python scripts/collect_comments.py --videos-per-keyword 15 --comments-per-video 400
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import yt_dlp
from langdetect import DetectorFactory, LangDetectException, detect
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader

DetectorFactory.seed = 0
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["comment_id", "video_id", "video_title", "keyword", "author", "text", "votes", "time_parsed"]


def search_videos(keyword: str, n: int) -> list[dict]:
    opts = {"quiet": True, "skip_download": True, "extract_flat": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{n}:{keyword}", download=False)
    return [e for e in info.get("entries", []) if e and e.get("id")]


def is_english(text: str) -> bool:
    try:
        return len(text) >= 3 and detect(text) == "en"
    except LangDetectException:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keywords", default=ROOT / "config" / "keywords.txt", type=Path)
    ap.add_argument("--out", default=ROOT / "data" / "comments_raw.csv", type=Path)
    ap.add_argument("--videos-per-keyword", type=int, default=15)
    ap.add_argument("--comments-per-video", type=int, default=400)
    ap.add_argument("--max-scan", type=int, default=1500,
                    help="give up on a video after scanning this many comments")
    ap.add_argument("--target", type=int, default=100_000, help="stop after this many comments")
    args = ap.parse_args()

    keywords = [k.strip() for k in args.keywords.read_text(encoding="utf-8").splitlines()
                if k.strip() and not k.startswith("#")]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    seen_comments: set[str] = set()
    seen_videos: set[str] = set()
    if args.out.exists():  # resume
        with args.out.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                seen_comments.add(row["comment_id"])
                seen_videos.add(row["video_id"])
    new_file = not args.out.exists()

    downloader = YoutubeCommentDownloader()
    with args.out.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for kw in keywords:
            if len(seen_comments) >= args.target:
                break
            try:
                videos = search_videos(kw, args.videos_per_keyword)
            except Exception as exc:  # network hiccups shouldn't kill a long run
                print(f"[search failed] {kw}: {exc}", file=sys.stderr)
                continue
            for v in videos:
                if v["id"] in seen_videos:
                    continue
                seen_videos.add(v["id"])
                kept = 0
                try:
                    comments = downloader.get_comments_from_url(
                        f"https://www.youtube.com/watch?v={v['id']}", sort_by=SORT_BY_POPULAR)
                    for scanned, c in enumerate(comments):
                        if kept >= args.comments_per_video or scanned >= args.max_scan:
                            break
                        if c["cid"] in seen_comments or not is_english(c["text"]):
                            continue
                        seen_comments.add(c["cid"])
                        writer.writerow({
                            "comment_id": c["cid"], "video_id": v["id"],
                            "video_title": v.get("title", ""), "keyword": kw,
                            "author": c.get("author", ""), "text": c["text"],
                            "votes": c.get("votes", "0"), "time_parsed": c.get("time_parsed", ""),
                        })
                        kept += 1
                except Exception as exc:
                    print(f"[comments failed] {v['id']}: {exc}", file=sys.stderr)
                f.flush()
                print(f"{kw!r:40} {v['id']}  +{kept:4d}  total={len(seen_comments)}")
                time.sleep(0.5)
    print(f"Done: {len(seen_comments)} comments -> {args.out}")


if __name__ == "__main__":
    main()
