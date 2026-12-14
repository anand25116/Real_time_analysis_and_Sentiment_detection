"""Small synthetic review sets for tests. Words carry sentiment so a tiny model can learn them.

Product P_SPIKE has a steady ~15% negative share, then one week (week 12) where most reviews
are negative: the stream must raise exactly that alert.
"""

import datetime as dt
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from review_stream.source import REVIEW_SCHEMA

POS = ["great sound and battery lasts all day", "love it works perfectly", "excellent value easy setup",
       "amazing quality would buy again", "fantastic cable sturdy and fast charging"]
NEG = ["stopped working after a week terrible", "broken on arrival awful quality returned it",
       "battery died fast waste of money", "horrible connection keeps dropping refund", "cheap flimsy junk broke"]
NEU = ["it is okay average product", "fine nothing special decent", "works but mediocre sound"]
START = int(dt.datetime(2021, 1, 4, tzinfo=dt.timezone.utc).timestamp() * 1000)   # a Monday
WEEK = 7 * 86_400_000


def make_reviews(path, weeks=16, seed=3):
    rng = random.Random(seed)
    rows = []

    def add(asin, week, neg_share):
        r = rng.random()
        if r < neg_share:
            rating, text = rng.choice([1, 2]), rng.choice(NEG)
        elif r < neg_share + 0.1:
            rating, text = 3, rng.choice(NEU)
        else:
            rating, text = rng.choice([4, 5]), rng.choice(POS)
        ts = START + week * WEEK + rng.randrange(WEEK)
        rid = f"{asin}-{len(rows):05d}"
        rows.append({"review_id": rid, "parent_asin": asin, "asin": asin, "user_hash": f"u{len(rows)}",
                     "rating": rating, "title": text.split()[0], "text": text, "ts": ts, "verified": True,
                     "helpful_votes": 0})

    for week in range(weeks):
        for _ in range(40):
            add("P_SPIKE", week, 0.8 if week == 12 else 0.15)
        for _ in range(30):
            add("P_STEADY", week, 0.15)
        for _ in range(10):
            add(f"P_OTHER{rng.randrange(20)}", week, 0.3)
    pq.write_table(pa.Table.from_pylist(rows, schema=REVIEW_SCHEMA), path)
    return rows


@pytest.fixture(scope="session")
def bronze(tmp_path_factory):
    d = tmp_path_factory.mktemp("bronze")
    make_reviews(d / "reviews.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"parent_asin": "P_SPIKE", "title": "Spiky Earbuds", "store": "Acme", "main_category": "Electronics",
         "average_rating": 4.0, "rating_number": 100, "price": 19.99}]), d / "products.parquet")
    (d / "fetch_stats.json").write_text(json.dumps({"reviews": {"lines": 1}, "products": {"found": 1}}))
    return d
