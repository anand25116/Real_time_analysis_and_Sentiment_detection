"""Replay bronze reviews onto the bus as if they were arriving live.

Reviews are sent in *arrival* order, not review-time order. Real feeds are late and out of
order (mobile clients offline, retries, batch uploads), so every review gets a deterministic
delivery delay: most arrive within a day or two, about 1% arrive weeks late. That is what
makes the consumer's watermark and late-data handling do real work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import pyarrow.parquet as pq

DAY_MS = 86_400_000


def delivery_delay_ms(review_id: str, mean_days: float = 1.0, straggler_rate: float = 0.01) -> int:
    h = hashlib.sha256(review_id.encode()).digest()
    u = int.from_bytes(h[:4], "big") / 2**32
    delay = -math.log(1 - u) * mean_days * DAY_MS
    if int.from_bytes(h[4:6], "big") / 2**16 < straggler_rate:
        delay += (20 + h[6] % 40) * DAY_MS       # stragglers: 20-60 days late
    return int(delay)


def replay(reviews: Path, bus, cutoff_ts: int | None = None, limit: int | None = None) -> dict:
    cols = ["review_id", "parent_asin", "rating", "title", "text", "ts", "verified", "helpful_votes"]
    rows = pq.read_table(reviews, columns=cols).to_pylist()
    if cutoff_ts is not None:      # the model trained on reviews up to the cutoff; stream what comes after
        rows = [r for r in rows if r["ts"] > cutoff_ts]
    for r in rows:
        r["arrival_ts"] = r["ts"] + delivery_delay_ms(r["review_id"])
    rows.sort(key=lambda r: (r["arrival_ts"], r["review_id"]))
    if limit:
        rows = rows[:limit]
    started = time.perf_counter()
    for seq, r in enumerate(rows):
        r["arrival_seq"] = seq
        bus.produce(r["parent_asin"], json.dumps(r, separators=(",", ":")).encode())
    bus.flush()
    seconds = time.perf_counter() - started
    return {"produced": len(rows), "produce_seconds": round(seconds, 2),
            "produce_rate": round(len(rows) / seconds) if seconds else None}


def main() -> None:
    from review_stream.bus import KafkaBus

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reviews", type=Path, default=Path("data/bronze/reviews.parquet"))
    parser.add_argument("--metrics", type=Path, default=Path("data/model/metrics.json"))
    parser.add_argument("--bootstrap", default="localhost:9092")
    parser.add_argument("--stats", type=Path, default=Path("data/producer_stats.json"))
    args = parser.parse_args()
    cutoff = json.loads(args.metrics.read_text())["train_cutoff_ts"]
    stats = replay(args.reviews, KafkaBus(args.bootstrap), cutoff_ts=cutoff)
    args.stats.write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    main()
