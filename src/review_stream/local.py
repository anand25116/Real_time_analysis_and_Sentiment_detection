"""Run the whole pipeline in one process with the in-memory bus (no Kafka needed).

    python -m review_stream.local --reviews data/bronze/reviews.parquet

Handy for development; CI and the scheduled run use Redpanda instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from review_stream import consumer, model, producer, quality
from review_stream.bus import MemoryBus


def run(bronze: Path, data: Path, partitions: int = 3, max_batch: int = 2000, **agg_kwargs) -> dict:
    data.mkdir(parents=True, exist_ok=True)
    metrics = model.train(bronze / "reviews.parquet", data / "model" / "sentiment.joblib",
                          data / "model" / "metrics.json")
    bus = MemoryBus(partitions)
    prod = producer.replay(bronze / "reviews.parquet", bus, cutoff_ts=metrics["train_cutoff_ts"])
    cons = consumer.run(bus, data / "warehouse.duckdb", data / "model" / "sentiment.joblib",
                        max_batch=max_batch, **agg_kwargs)
    (data / "producer_stats.json").write_text(json.dumps(prod))
    (data / "consumer_stats.json").write_text(json.dumps(cons))
    checks = quality.run(data / "warehouse.duckdb", prod["produced"], metrics)
    (data / "checks.json").write_text(json.dumps(checks, indent=2))
    return {"metrics": metrics, "producer": prod, "consumer": cons, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bronze", type=Path, default=Path("data/bronze"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    result = run(args.bronze, args.data_dir)
    for c in result["checks"]:
        print(f"{c['status']:>4}  {c['name']}")


if __name__ == "__main__":
    main()
