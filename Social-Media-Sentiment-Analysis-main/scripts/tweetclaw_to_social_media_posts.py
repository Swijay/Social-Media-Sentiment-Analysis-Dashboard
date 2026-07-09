#!/usr/bin/env python3
"""Convert TweetClaw or Xquik exports into social_media_posts.csv shape."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

TEXT_FIELDS = ("text", "tweet_text", "full_text", "content", "body")
SENTIMENT_FIELDS = ("sentiment", "label", "predicted_sentiment", "prediction")
ID_FIELDS = ("id", "tweet_id", "conversation_id", "url")
DATE_FIELDS = ("date", "created_at", "timestamp")
VALID_SENTIMENTS = {"Positive", "Negative", "Neutral"}


def rows_from_json(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("data", "tweets", "results", "items"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [row for row in nested if isinstance(row, dict)]
    return []


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
        return rows
    return rows_from_json(json.loads(path.read_text(encoding="utf-8")))


def first_value(row: dict[str, Any], fields: tuple[str, ...]) -> str:
    for field in fields:
        value = row.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def normalize_sentiment(value: str) -> str:
    lowered = value.strip().lower()
    for sentiment in VALID_SENTIMENTS:
        if lowered == sentiment.lower():
            return sentiment
    return ""


def safe_int(value: Any) -> str:
    try:
        return str(max(0, int(float(str(value).strip()))))
    except (TypeError, ValueError):
        return "0"


def convert(rows: list[dict[str, Any]], default_sentiment: str) -> list[dict[str, str]]:
    converted: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        text = first_value(row, TEXT_FIELDS)
        if not text:
            continue
        sentiment = normalize_sentiment(first_value(row, SENTIMENT_FIELDS)) or default_sentiment
        if not sentiment:
            continue
        post_id = first_value(row, ID_FIELDS) or str(index)
        key = post_id or text.lower()
        if key in seen:
            continue
        seen.add(key)
        converted.append(
            {
                "post_id": post_id,
                "platform": first_value(row, ("platform", "source")) or "X",
                "brand": first_value(row, ("brand", "account", "username", "author")) or "Xquik",
                "text": text,
                "sentiment": sentiment,
                "likes": safe_int(row.get("likes") or row.get("like_count")),
                "shares": safe_int(row.get("shares") or row.get("retweet_count") or row.get("reposts")),
                "date": first_value(row, DATE_FIELDS),
            }
        )
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/tweetclaw_social_media_posts.csv"),
    )
    parser.add_argument(
        "--default-sentiment",
        choices=sorted(VALID_SENTIMENTS),
        default="",
        help="Use only when the export has no reviewed sentiment labels.",
    )
    args = parser.parse_args()

    converted = convert(read_rows(args.input), args.default_sentiment)
    if not converted:
        raise SystemExit("No rows with text and sentiment were found.")

    fieldnames = ["post_id", "platform", "brand", "text", "sentiment", "likes", "shares", "date"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(converted)
    print(f"Wrote {len(converted)} rows to {args.output}")


if __name__ == "__main__":
    main()
