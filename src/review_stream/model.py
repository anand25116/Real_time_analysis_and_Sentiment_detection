"""Train the sentiment model the stream uses: TF-IDF + logistic regression.

Labels come from stars (1-2 negative, 3 neutral, 4-5 positive). The split is by time, not
random: the model trains on the oldest reviews and is evaluated on later ones, which is how it
will be used on a stream (it never sees the future).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

LABELS = ["negative", "neutral", "positive"]
_HTML = re.compile(r"<[^>]+>")


def star_label(rating: int) -> int:
    return 0 if rating <= 2 else 1 if rating == 3 else 2


def preprocess(text: str) -> str:
    return _HTML.sub(" ", text).lower()


def doc(title: str, text: str) -> str:
    return f"{title}. {text}"


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=preprocess, max_features=60_000, ngram_range=(1, 2),
                                  min_df=3, sublinear_tf=True, dtype=np.float32)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train(reviews: Path, model_out: Path, metrics_out: Path, train_frac: float = 0.2,
          max_train: int = 300_000, max_eval: int = 100_000, seed: int = 7) -> dict:
    t = pq.read_table(reviews, columns=["title", "text", "rating", "ts"]).sort_by("ts")
    n = t.num_rows
    cut = max(1, int(n * train_frac))
    cutoff_ts = t.column("ts")[cut - 1].as_py()
    rng = np.random.default_rng(seed)
    train_idx = np.sort(rng.choice(cut, size=min(cut, max_train), replace=False))
    eval_idx = cut + np.sort(rng.choice(n - cut, size=min(n - cut, max_eval), replace=False))

    def xy(idx):
        sub = t.take(idx)
        x = [doc(a, b) for a, b in zip(sub.column("title").to_pylist(), sub.column("text").to_pylist(), strict=True)]
        return x, [star_label(r) for r in sub.column("rating").to_pylist()]

    x_train, y_train = xy(train_idx)
    x_eval, y_eval = xy(eval_idx)
    model = build().fit(x_train, y_train)
    pred = model.predict(x_eval)
    p, r, f, s = precision_recall_fscore_support(y_eval, pred, labels=[0, 1, 2], average=None, zero_division=0)
    metrics = {
        "train_rows": len(y_train), "eval_rows": len(y_eval), "train_cutoff_ts": cutoff_ts,
        "accuracy": round(float(accuracy_score(y_eval, pred)), 4),
        "macro_f1": round(float(f1_score(y_eval, pred, average="macro")), 4),
        "per_class": {LABELS[i]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                                  "f1": round(float(f[i]), 4), "support": int(s[i])} for i in range(3)},
        "confusion": confusion_matrix(y_eval, pred, labels=[0, 1, 2]).tolist(),
        "majority_baseline": round(max(np.bincount(y_eval, minlength=3)) / len(y_eval), 4),
        "top_terms": top_terms(model),
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)
    metrics_out.write_text(json.dumps(metrics, indent=2))
    return metrics


def top_terms(model: Pipeline, k: int = 15) -> dict:
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    coef = model.named_steps["clf"].coef_
    return {LABELS[i]: vocab[np.argsort(coef[i])[::-1][:k]].tolist() for i in range(3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reviews", type=Path, default=Path("data/bronze/reviews.parquet"))
    parser.add_argument("--model", type=Path, default=Path("data/model/sentiment.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("data/model/metrics.json"))
    args = parser.parse_args()
    # Import by package name so the pickled pipeline references review_stream.model.preprocess,
    # not __main__.preprocess (which the consumer could not load).
    from review_stream.model import train as train_
    m = train_(args.reviews, args.model, args.metrics)
    print(f"accuracy {m['accuracy']}, macro F1 {m['macro_f1']} on {m['eval_rows']} later reviews")


if __name__ == "__main__":
    main()
