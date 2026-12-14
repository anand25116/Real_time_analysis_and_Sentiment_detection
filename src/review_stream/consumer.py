"""Consume reviews from the bus, score them, window them, and write results to DuckDB.

Delivery guarantee: effectively exactly-once results with at-least-once delivery.
  * Every batch is written in one DuckDB transaction.
  * Consumer offsets and the window state are checkpointed *in the same database*, in the same
    transaction as the results they cover. After a crash the consumer restores the checkpoint,
    seeks to those offsets and replays; rows it writes again are deduplicated by primary key
    (scored reviews) or replaced with identical values (windows, alerts).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import duckdb
import joblib
import pyarrow as pa

from review_stream.model import doc, star_label
from review_stream.windows import Aggregator

DDL = """
create table if not exists scored_reviews (
    review_id varchar primary key, parent_asin varchar, ts bigint, arrival_ts bigint, arrival_seq bigint,
    partition integer, "offset" bigint, rating tinyint, star_label tinyint, pred_label tinyint,
    p_neg float, p_neu float, p_pos float, too_late boolean, watermark_ms bigint, snippet varchar
);
create table if not exists windows (
    key varchar, window_start bigint, n integer, pred_neg integer, pred_neu integer, pred_pos integer,
    star_neg integer, rating_sum integer, out_of_order integer, closed_by varchar,
    primary key (key, window_start)
);
create table if not exists alerts (
    key varchar, window_start bigint, n integer, neg_share double, baseline double, z double,
    primary key (key, window_start)
);
create table if not exists checkpoint (id integer primary key, offsets json, state blob, batches integer);
create table if not exists consumer_batches (
    batch integer primary key, messages integer, too_late integer, windows_closed integer,
    alerts integer, score_ms double, write_ms double, watermark_ms bigint
);
"""


def load_checkpoint(con, partitions: int, **agg_kwargs) -> tuple[Aggregator, dict[int, int], int]:
    row = con.execute("select offsets, state, batches from checkpoint where id = 1").fetchone()
    if row is None:
        return Aggregator(partitions=partitions, **agg_kwargs), {}, 0
    offsets = {int(k): v for k, v in json.loads(row[0]).items()}
    return pickle.loads(row[1]), offsets, row[2]


def run(bus, db_path: Path, model_path: Path, max_batch: int = 5000, checkpoint_every: int = 20,
        stop_after_batches: int | None = None, **agg_kwargs) -> dict:
    model = joblib.load(model_path)
    con = duckdb.connect(db_path.as_posix())
    con.execute(DDL)
    agg, offsets, batches = load_checkpoint(con, bus.partitions, **agg_kwargs)
    consumer = bus.consumer(start=offsets, max_batch=max_batch)
    end = bus.end_offsets()
    started, consumed, idle = time.perf_counter(), 0, 0
    try:
        while True:
            msgs = consumer.poll_batch()
            if not msgs:
                if all(offsets.get(p, 0) >= end[p] for p in end):
                    break
                idle += 1
                if idle > 24:
                    raise TimeoutError(f"no messages but not caught up: {offsets} vs {end}")
                continue
            idle = 0
            t0 = time.perf_counter()
            events = [json.loads(m.value) for m in msgs]
            proba = model.predict_proba([doc(e["title"], e["text"]) for e in events])
            pred = proba.argmax(axis=1)
            t1 = time.perf_counter()

            rows = []
            for m, e, pr, p in zip(msgs, events, pred, proba, strict=True):
                wm = agg.watermark
                on_time = agg.add(m.partition, e["parent_asin"], e["ts"], int(pr), e["rating"])
                rows.append({"review_id": e["review_id"], "parent_asin": e["parent_asin"], "ts": e["ts"],
                             "arrival_ts": e["arrival_ts"], "arrival_seq": e["arrival_seq"],
                             "partition": m.partition, "offset": m.offset, "rating": e["rating"],
                             "star_label": star_label(e["rating"]), "pred_label": int(pr),
                             "p_neg": float(p[0]), "p_neu": float(p[1]), "p_pos": float(p[2]),
                             "too_late": not on_time, "watermark_ms": wm,
                             "snippet": (e["title"] + " | " + e["text"])[:200]})
                offsets[m.partition] = m.offset + 1
            closed, alerts = agg.close_ready()
            batches += 1
            stats = [batches, len(rows), sum(r["too_late"] for r in rows), len(closed), len(alerts),
                     (t1 - t0) * 1000, None, agg.watermark]
            _write(con, rows, closed, alerts, "watermark", stats,
                   (offsets, agg, batches) if batches % checkpoint_every == 0 else None)
            consumed += len(msgs)
            if stop_after_batches and batches >= stop_after_batches:
                return {"stopped_after_batches": batches, "consumed": consumed}   # simulated crash

        closed, alerts = agg.close_ready(force=True)      # end of the replay: close what is still open
        _write(con, [], closed, alerts, "end_of_stream", None, (offsets, agg, batches))
    finally:
        consumer.close()
        con.close()
    seconds = time.perf_counter() - started
    return {"consumed": consumed, "batches": batches, "consume_seconds": round(seconds, 2),
            "consume_rate": round(consumed / seconds) if seconds else None}


def _write(con, rows, closed, alerts, closed_by, stats=None, checkpoint=None) -> None:
    """Results, batch stats and (every few batches) the checkpoint commit together or not at all."""
    t0 = time.perf_counter()
    con.execute("begin")
    try:
        if rows:
            batch = pa.Table.from_pylist(rows)  # noqa: F841  (read by DuckDB below)
            con.execute("insert or ignore into scored_reviews select * from batch")
        # Arrow tables, not executemany: row-by-row inserts were ~1 ms each and dominated the run.
        if closed:
            wins = pa.Table.from_pylist([  # noqa: F841
                {"key": w.key, "window_start": w.start, "n": w.n, "pred_neg": w.pred_neg, "pred_neu": w.pred_neu,
                 "pred_pos": w.pred_pos, "star_neg": w.star_neg, "rating_sum": w.rating_sum,
                 "out_of_order": w.out_of_order, "closed_by": closed_by} for w in closed])
            con.execute("insert or replace into windows select * from wins")
        if alerts:
            alts = pa.Table.from_pylist([a.__dict__ for a in alerts])  # noqa: F841
            con.execute("insert or replace into alerts select key, window_start, n, neg_share, baseline, z from alts")
        if checkpoint:
            offsets, agg, batches = checkpoint
            con.execute("insert or replace into checkpoint values (1, ?, ?, ?)",
                        [json.dumps(offsets), pickle.dumps(agg), batches])
        if stats:
            stats[6] = (time.perf_counter() - t0) * 1000
            con.execute("insert or replace into consumer_batches values (?, ?, ?, ?, ?, ?, ?, ?)", stats)
        con.execute("commit")
    except Exception:
        con.execute("rollback")
        raise


def main() -> None:
    from review_stream.bus import KafkaBus

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bootstrap", default="localhost:9092")
    parser.add_argument("--db", type=Path, default=Path("data/warehouse.duckdb"))
    parser.add_argument("--model", type=Path, default=Path("data/model/sentiment.joblib"))
    parser.add_argument("--stats", type=Path, default=Path("data/consumer_stats.json"))
    args = parser.parse_args()
    stats = run(KafkaBus(args.bootstrap), args.db, args.model)
    args.stats.write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    main()
