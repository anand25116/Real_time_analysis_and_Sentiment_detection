"""End to end on the in-memory bus: train -> replay -> consume -> checks -> export."""

import json

import duckdb
import pytest

from review_stream import consumer, export, local, model, producer
from review_stream.bus import MemoryBus


@pytest.fixture(scope="module")
def run(bronze, tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    result = local.run(bronze, data, max_batch=300)
    return {"data": data, **result}


def test_all_checks_pass(run):
    failed = [c["name"] for c in run["checks"] if c["status"] != "pass"]
    assert failed == []


def test_model_learns_and_streams_only_unseen_reviews(run):
    assert run["metrics"]["accuracy"] > 0.8
    con = duckdb.connect((run["data"] / "warehouse.duckdb").as_posix(), read_only=True)
    assert con.execute("select min(ts) from scored_reviews").fetchone()[0] > run["metrics"]["train_cutoff_ts"]


def test_spike_week_raises_alert(run):
    con = duckdb.connect((run["data"] / "warehouse.duckdb").as_posix(), read_only=True)
    keys = [r[0] for r in con.execute("select key from alerts").fetchall()]
    assert "P_SPIKE" in keys and "P_STEADY" not in keys


def test_late_and_out_of_order_events_are_handled(run):
    con = duckdb.connect((run["data"] / "warehouse.duckdb").as_posix(), read_only=True)
    assert con.execute("select sum(out_of_order) from windows where key = '__all__'").fetchone()[0] > 0
    assert run["producer"]["produced"] == con.execute("select count(*) from scored_reviews").fetchone()[0]


def test_crash_and_resume_gives_identical_results(bronze, run, tmp_path):
    model_path = run["data"] / "model" / "sentiment.joblib"
    cutoff = run["metrics"]["train_cutoff_ts"]
    bus = MemoryBus(3)
    producer.replay(bronze / "reviews.parquet", bus, cutoff_ts=cutoff)
    clean = tmp_path / "clean.duckdb"
    consumer.run(bus, clean, model_path, max_batch=100, checkpoint_every=2)
    db = tmp_path / "w.duckdb"
    partial = consumer.run(bus, db, model_path, max_batch=100, checkpoint_every=2, stop_after_batches=5)
    assert partial["stopped_after_batches"] == 5          # "crash": batch 5 written, checkpoint is at 4
    consumer.run(bus, db, model_path, max_batch=100, checkpoint_every=2)

    def snapshot(path):
        con = duckdb.connect(path.as_posix(), read_only=True)
        return [con.execute(f"select * from {t} order by all").fetchall()
                for t in ("windows", "alerts", "scored_reviews")]

    assert snapshot(db) == snapshot(clean)


def test_export(run, bronze):
    (run["data"] / "x").mkdir(exist_ok=True)
    out = run["data"] / "site.json"
    payload = export.export(run["data"] / "warehouse.duckdb", bronze, out, {"checks": run["checks"]})
    assert payload["meta"]["alerts"] >= 1
    titles = {r[1] for r in payload["products"]["rows"]}
    assert "Spiky Earbuds" in titles
    for key in ("monthly", "weekly", "alerts", "lateness", "aspects", "stream"):
        assert payload[key]["rows"], key
    assert json.loads(out.read_text())["meta"]["reviews_scored"] == run["producer"]["produced"]


def test_star_labels():
    assert [model.star_label(s) for s in range(1, 6)] == [0, 0, 1, 2, 2]
