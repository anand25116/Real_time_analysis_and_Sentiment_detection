"""Same pipeline against a real Kafka-compatible broker. Runs in CI, where Redpanda is started;
skipped locally unless KAFKA_BOOTSTRAP is set."""

import os
import uuid

import duckdb
import pytest

from review_stream import consumer, model, producer, quality
from review_stream.bus import KafkaBus

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP")
pytestmark = pytest.mark.skipif(not BOOTSTRAP, reason="set KAFKA_BOOTSTRAP to run against a broker")


def test_end_to_end_on_kafka(bronze, tmp_path):
    metrics = model.train(bronze / "reviews.parquet", tmp_path / "m.joblib", tmp_path / "m.json")
    bus = KafkaBus(BOOTSTRAP, topic=f"reviews-test-{uuid.uuid4().hex[:8]}", partitions=3)
    prod = producer.replay(bronze / "reviews.parquet", bus, cutoff_ts=metrics["train_cutoff_ts"])
    db = tmp_path / "w.duckdb"
    consumer.run(bus, db, tmp_path / "m.joblib", max_batch=200, checkpoint_every=1)
    checks = {c["name"]: c["status"] for c in quality.run(db, prod["produced"], metrics)}
    assert all(s == "pass" for s in checks.values()), checks
    con = duckdb.connect(db.as_posix(), read_only=True)
    assert "P_SPIKE" in [r[0] for r in con.execute("select key from alerts").fetchall()]
