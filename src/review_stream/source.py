"""Fetch a slice of Amazon Reviews 2023 (Electronics) into the bronze layer.

The full Electronics file is 22.6 GB of JSON lines on Hugging Face. We stream it over HTTP and
stop after ``limit`` lines, so nothing big is ever written to disk. If the connection drops, the
download resumes from the last byte read with an HTTP Range request instead of starting over.

Product names come from the matching metadata file, which is also streamed: we only parse the
lines whose parent_asin we need, and stop as soon as all of them are found.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

log = logging.getLogger("source")

BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
REVIEWS_URL = f"{BASE}/review_categories/Electronics.jsonl"
META_URL = f"{BASE}/meta_categories/meta_Electronics.jsonl"
# parent_asin sits near the *end* of each metadata line, after long descriptions and image lists
PARENT_RE = re.compile(rb'"parent_asin":\s*"([^"]+)"')
TEXT_LIMIT = 2000

REVIEW_SCHEMA = pa.schema([
    ("review_id", pa.string()), ("parent_asin", pa.string()), ("asin", pa.string()),
    ("user_hash", pa.string()), ("rating", pa.int8()), ("title", pa.string()), ("text", pa.string()),
    ("ts", pa.int64()), ("verified", pa.bool_()), ("helpful_votes", pa.int32()),
])


def stream_lines(url: str, session: requests.Session, retries: int = 5, chunk: int = 1 << 20) -> Iterator[bytes]:
    """Yield lines from a large remote file, resuming with a Range request after a dropped connection."""
    offset, attempt, buf = 0, 0, b""
    while True:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=60) as resp:
                if offset and resp.status_code != 206:
                    raise requests.HTTPError(f"server ignored Range (HTTP {resp.status_code})", response=resp)
                resp.raise_for_status()
                for part in resp.iter_content(chunk_size=chunk):
                    offset += len(part)
                    buf += part
                    *lines, buf = buf.split(b"\n")
                    yield from (line for line in lines if line)
            if buf:
                yield buf
            return
        except requests.RequestException as exc:
            attempt += 1
            if attempt > retries:
                raise
            log.warning("download interrupted at byte %s (%s), resuming", offset, exc)
            time.sleep(2 ** attempt)


def review_id(raw: dict) -> str:
    key = f"{raw.get('user_id')}|{raw.get('asin')}|{raw.get('timestamp')}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def parse_review(line: bytes) -> dict | None:
    try:
        raw = json.loads(line)
        rating = int(round(float(raw["rating"])))
        ts = int(raw["timestamp"])
    except (ValueError, KeyError, TypeError):
        return None
    return {
        "review_id": review_id(raw),
        "parent_asin": raw.get("parent_asin") or raw.get("asin"),
        "asin": raw.get("asin"),
        # reviewers stay anonymous: keep only a short hash, enough to count distinct people
        "user_hash": hashlib.sha1(str(raw.get("user_id")).encode()).hexdigest()[:12],
        "rating": rating,
        "title": (raw.get("title") or "")[:300],
        "text": (raw.get("text") or "")[:TEXT_LIMIT],
        "ts": ts,
        "verified": bool(raw.get("verified_purchase")),
        "helpful_votes": int(raw.get("helpful_vote") or 0),
    }


def fetch_reviews(out: Path, limit: int, session: requests.Session, url: str = REVIEWS_URL) -> dict:
    rows, seen = [], set()
    stats = Counter()
    for line in stream_lines(url, session):
        stats["lines"] += 1
        row = parse_review(line)
        if row is None:
            stats["malformed"] += 1
        elif row["review_id"] in seen:
            stats["duplicates"] += 1
        else:
            seen.add(row["review_id"])
            rows.append(row)
        if stats["lines"] >= limit:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=REVIEW_SCHEMA), out, compression="zstd")
    stats["kept"] = len(rows)
    log.info("reviews: %s", dict(stats))
    return dict(stats)


def parse_product(line: bytes) -> dict:
    raw = json.loads(line)
    price = raw.get("price")
    try:
        price = float(str(price).replace("$", "").replace(",", "")) if price not in (None, "None", "") else None
    except ValueError:
        price = None
    return {"parent_asin": raw["parent_asin"], "title": (raw.get("title") or "")[:200],
            "store": raw.get("store"), "main_category": raw.get("main_category"),
            "average_rating": raw.get("average_rating"), "rating_number": raw.get("rating_number"),
            "price": price}


def fetch_products(asins: set[str], out: Path, session: requests.Session, url: str = META_URL) -> dict:
    wanted, found = set(asins), []
    scanned = 0
    for line in stream_lines(url, session):
        scanned += 1
        m = PARENT_RE.search(line)
        asin = m.group(1).decode() if m else None
        if asin not in wanted:
            continue
        found.append(parse_product(line))
        wanted.discard(asin)
        if not wanted:
            break
    schema = pa.schema([("parent_asin", pa.string()), ("title", pa.string()), ("store", pa.string()),
                        ("main_category", pa.string()), ("average_rating", pa.float64()),
                        ("rating_number", pa.int64()), ("price", pa.float64())])
    pq.write_table(pa.Table.from_pylist(found, schema=schema), out)
    stats = {"wanted": len(asins), "found": len(found), "meta_lines_scanned": scanned}
    log.info("products: %s", stats)
    return stats


def top_products(reviews: Path, n: int) -> set[str]:
    col = pq.read_table(reviews, columns=["parent_asin"]).column("parent_asin").to_pylist()
    return {a for a, _ in Counter(col).most_common(n)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/bronze"))
    parser.add_argument("--limit", type=int, default=1_500_000)
    parser.add_argument("--products", type=int, default=400, help="name this many most-reviewed products")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    session = requests.Session()
    stats = {"reviews": fetch_reviews(args.out_dir / "reviews.parquet", args.limit, session)}
    stats["products"] = fetch_products(top_products(args.out_dir / "reviews.parquet", args.products),
                                       args.out_dir / "products.parquet", session)
    (args.out_dir / "fetch_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
