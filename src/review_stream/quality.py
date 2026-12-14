"""Data-quality checks on the finished run. Any failed "error" check fails the pipeline.

The most important one is stream_matches_batch: the windows the streaming consumer built one
event at a time must equal a plain SQL GROUP BY over the scored reviews.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

WEEK_MS = 7 * 86_400_000


def checks(produced: int, macro_f1: float, majority: float, accuracy: float) -> list[dict]:
    return [
        {"name": "every_message_scored_once", "severity": "error",
         "description": "Scored reviews equal messages produced, with no duplicates.",
         "sql": f"select (select count(*) from scored_reviews) <> {produced} "
                "or (select count(*) - count(distinct review_id) from scored_reviews) <> 0"},
        {"name": "offsets_cover_every_message", "severity": "error",
         "description": "Checkpointed offsets account for every message on the topic.",
         "sql": f"select (select sum(value::bigint) from checkpoint, json_each(offsets)) <> {produced}"},
        {"name": "valid_values", "severity": "error",
         "description": "Stars are 1-5, predictions 0-2, probabilities sum to 1.",
         "sql": "select count(*) > 0 from scored_reviews where rating not between 1 and 5 "
                "or pred_label not between 0 and 2 or abs(p_neg + p_neu + p_pos - 1) > 1e-3"},
        {"name": "stream_matches_batch", "severity": "error",
         "description": "Windows built by the stream equal a batch GROUP BY over on-time reviews.",
         "sql": f"""
            with batch as (
                select key, (ts - 345600000) // {WEEK_MS} * {WEEK_MS} + 345600000 as window_start,
                       count(*) n, count_if(pred_label = 0) neg
                from (select parent_asin as key, ts, pred_label from scored_reviews where not too_late
                      union all select '__all__', ts, pred_label from scored_reviews where not too_late)
                group by all)
            select count(*) > 0 from batch full join windows w using (key, window_start)
            where batch.n is distinct from w.n or batch.neg is distinct from w.pred_neg"""},
        {"name": "too_late_only_after_close", "severity": "error",
         "description": "A review is only marked too late if its window had closed when it arrived.",
         "sql": f"select count(*) > 0 from scored_reviews where too_late "
                f"and (ts - 345600000) // {WEEK_MS} * {WEEK_MS} + 345600000 + {WEEK_MS} > watermark_ms"},
        {"name": "alerts_have_enough_reviews", "severity": "error",
         "description": "Every alert points at a real window with at least 15 reviews.",
         "sql": "select count(*) > 0 from alerts a left join windows w using (key, window_start) "
                "where w.n is null or w.n < 15"},
        {"name": "late_share_reasonable", "severity": "warn",
         "description": "Fewer than 5% of reviews arrive too late to count.",
         "sql": "select avg(too_late::int) >= 0.05 from scored_reviews"},
        {"name": "model_beats_baseline", "severity": "warn",
         "description": "The model beats always guessing the most common class, with macro F1 of 0.55 or more.",
         "sql": f"select {accuracy} <= {majority} or {macro_f1} < 0.55"},
    ]


def run(db: Path, produced: int, metrics: dict) -> list[dict]:
    con = duckdb.connect(db.as_posix(), read_only=True)
    results = []
    try:
        for c in checks(produced, metrics["macro_f1"], metrics["majority_baseline"], metrics["accuracy"]):
            failed = bool(con.execute(c["sql"]).fetchone()[0])
            status = "pass" if not failed else ("fail" if c["severity"] == "error" else "warn")
            results.append({"name": c["name"], "severity": c["severity"], "status": status,
                            "description": c["description"]})
    finally:
        con.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("data/warehouse.duckdb"))
    parser.add_argument("--producer-stats", type=Path, default=Path("data/producer_stats.json"))
    parser.add_argument("--metrics", type=Path, default=Path("data/model/metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("data/checks.json"))
    args = parser.parse_args()
    produced = json.loads(args.producer_stats.read_text())["produced"]
    results = run(args.db, produced, json.loads(args.metrics.read_text()))
    args.out.write_text(json.dumps(results, indent=2))
    for r in results:
        print(f"{r['status']:>4}  {r['name']}")
    if any(r["status"] == "fail" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
