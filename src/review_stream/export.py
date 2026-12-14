"""Export the run as one compact JSON file for the portfolio project page."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import duckdb

ASPECTS = {
    "Battery": r"\bbatter(y|ies)\b",
    "Sound": r"\b(sound|audio|bass|volume|speaker)s?\b",
    "Charging": r"\bcharg(e|er|ers|ing)\b",
    "Cable / cord": r"\b(cable|cord|wire)s?\b",
    "Screen": r"\b(screen|display)s?\b",
    "Connection": r"\b(bluetooth|wifi|wi-fi|connect|connection|pair|pairing|signal)\b",
    "Price / value": r"\b(price|value|money|worth|cheap)\b",
    "Build quality": r"\b(quality|flimsy|plastic|sturdy|durable)\b",
    "Broke / stopped": r"\b(broke|broken|stopped working|died|dead|defective)\b",
    "Fit / size": r"\b(fit|fits|size|small|big)\b",
    "Returns / support": r"\b(return|returned|refund|warranty|customer service|support)\b",
    "Setup": r"\b(setup|set up|install|instructions|easy to use)\b",
}


def table(con, sql: str, params=None) -> dict:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    rows = [[round(v, 4) if isinstance(v, float) else v for v in r] for r in cur.fetchall()]
    return {"columns": cols, "rows": rows}


def export(db: Path, bronze: Path, out: Path, extra_meta: dict, top_n: int = 40) -> dict:
    con = duckdb.connect(db.as_posix(), read_only=True)
    products = (bronze / "products.parquet").as_posix()
    con.execute(f"create temp view products as select * from read_parquet('{products}')")
    con.execute(f"create temp view reviews as select review_id, lower(title || ' ' || text) as body "
                f"from read_parquet('{(bronze / 'reviews.parquet').as_posix()}')")
    try:
        cur = con.execute("""
            select count(*) as reviews_scored, count(distinct parent_asin) as products,
                   count_if(too_late) as too_late, min(ts) as first_ts, max(ts) as last_ts,
                   avg((pred_label = star_label)::int) as stream_agreement_with_stars
            from scored_reviews""")
        stats = dict(zip([d[0] for d in cur.description], cur.fetchone(), strict=True))
        stats["windows"] = con.execute("select count(*) from windows").fetchone()[0]
        stats["alerts"] = con.execute("select count(*) from alerts").fetchone()[0]
        stats["out_of_order"] = con.execute(
            "select coalesce(sum(out_of_order), 0) from windows where key = '__all__'").fetchone()[0]
        b = con.execute("select count(*), sum(messages), sum(score_ms), sum(write_ms), "
                        "quantile_cont(score_ms + write_ms, 0.95) from consumer_batches").fetchone()
        stats.update({"batches": b[0], "batch_p95_ms": round(b[4] or 0, 1),
                      "events_per_second_processing": round(b[1] / ((b[2] + b[3]) / 1000)) if b[0] else None})

        # products on the page: the most reviewed, plus every product that raised an alert
        top = [r[0] for r in con.execute(
            "select parent_asin from scored_reviews group by 1 order by count(*) desc, 1 limit ?", [top_n]).fetchall()]
        top += [r[0] for r in con.execute("select distinct key from alerts order by 1").fetchall() if r[0] not in top]
        payload = {
            "meta": {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     "source": "Amazon Reviews 2023, Electronics (McAuley Lab, UCSD)",
                     "source_url": "https://amazon-reviews-2023.github.io/", **stats, **extra_meta},
            "monthly": table(con, """
                select strftime(make_timestamp(ts * 1000), '%Y-%m') as month, count(*) n,
                       count_if(pred_label = 0) pred_neg, count_if(pred_label = 1) pred_neu,
                       count_if(pred_label = 2) pred_pos, count_if(star_label = 0) star_neg,
                       round(avg(rating), 3) avg_rating, count_if(too_late) too_late
                from scored_reviews group by 1 order by 1"""),
            "products": table(con, """
                select s.parent_asin, coalesce(nullif(p.title, ''), s.parent_asin) as title, p.store, p.price,
                       count(*) n, round(avg(rating), 3) avg_rating, avg((pred_label = 0)::int) pred_neg_share,
                       avg((star_label = 0)::int) star_neg_share, min(ts) first_ts, max(ts) last_ts,
                       (select count(*) from alerts a where a.key = s.parent_asin) alerts
                from scored_reviews s left join products p using (parent_asin)
                where s.parent_asin in (select unnest(?::varchar[]))
                group by all order by n desc""", [top]),
            "weekly": table(con, """
                select key, window_start // 86400000 as day, n, pred_neg, star_neg, rating_sum
                from windows where key in (select unnest(?::varchar[])) order by key, window_start""", [top]),
            "alerts": table(con, """
                select a.key as parent_asin, coalesce(nullif(p.title, ''), a.key) title,
                       a.window_start // 86400000 as day, a.n, a.neg_share, a.baseline, a.z
                from alerts a left join products p on p.parent_asin = a.key order by a.z desc limit 200"""),
            "lateness": table(con, """
                select case when d < 1 then '< 1 day' when d < 2 then '1-2 days' when d < 7 then '2-7 days'
                            when d < 14 then '1-2 weeks' when d < 30 then '2-4 weeks' else '30+ days' end bucket,
                       min(d) lo, count(*) n, count_if(too_late) too_late
                from (select (arrival_ts - ts) / 86400000.0 d, too_late from scored_reviews)
                group by 1 order by lo"""),
            "aspects": table(con, "select * from (" + " union all ".join(
                f"select '{name}' aspect, avg((pred_label = 0 and regexp_matches(body, '{rx}'))::int) "
                f"/ nullif(avg((pred_label = 0)::int), 0) neg_rate, "
                f"avg((pred_label = 2 and regexp_matches(body, '{rx}'))::int) "
                f"/ nullif(avg((pred_label = 2)::int), 0) pos_rate "
                "from scored_reviews join reviews using (review_id)" for name, rx in ASPECTS.items())
                + ") order by neg_rate / nullif(pos_rate, 0) desc"),
            "stream": table(con, """
                select arrival_seq, s.parent_asin, coalesce(nullif(p.title, ''), s.parent_asin) title, ts, arrival_ts,
                       rating, pred_label, p_neg, p_pos, too_late, snippet
                from scored_reviews s left join products p using (parent_asin)
                order by arrival_seq desc limit 400"""),
            "disagreements": table(con, """
                (select 'five_stars_reads_negative' kind, rating, pred_label, p_neg, p_pos, snippet
                 from scored_reviews where rating = 5 and pred_label = 0 and length(snippet) > 60
                 order by p_neg desc limit 6)
                union all
                (select 'one_star_reads_positive', rating, pred_label, p_neg, p_pos, snippet
                 from scored_reviews where rating = 1 and pred_label = 2 and length(snippet) > 60
                 order by p_pos desc limit 6)"""),
        }
    finally:
        con.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("data/warehouse.duckdb"))
    parser.add_argument("--bronze", type=Path, default=Path("data/bronze"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("site_data/review_stream.json"))
    args = parser.parse_args()
    d = args.data_dir
    extra = {
        "fetch": json.loads((args.bronze / "fetch_stats.json").read_text()),
        "producer": json.loads((d / "producer_stats.json").read_text()),
        "consumer": json.loads((d / "consumer_stats.json").read_text()),
        "model": json.loads((d / "model" / "metrics.json").read_text()),
        "checks": json.loads((d / "checks.json").read_text()),
    }
    payload = export(args.db, args.bronze, args.out, extra)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB), "
          f"{payload['meta']['reviews_scored']} reviews, {payload['meta']['alerts']} alerts")


if __name__ == "__main__":
    main()
