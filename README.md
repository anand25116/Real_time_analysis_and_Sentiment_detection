# Real-time review sentiment: a streaming pipeline

Streams about 1.5 million real Amazon Electronics reviews through Kafka, scores each one with a
sentiment model as it arrives, rolls them into event-time windows, and raises an alert when a
product's negative reviews suddenly spike. Late and out-of-order events, crash recovery and data
quality are handled explicitly, and every run is tested.

**Project page with interactive results:** [anand25116.github.io/projects/review-stream](https://anand25116.github.io/projects/review-stream/)

## Architecture

```mermaid
flowchart LR
    A[Hugging Face<br/>Amazon Reviews 2023<br/>Electronics, 22.6 GB] -->|source.py<br/>streamed slice, resumable| B[(Bronze<br/>reviews.parquet<br/>products.parquet)]
    B -->|model.py<br/>time-based split| M[TF-IDF +<br/>logistic regression]
    B -->|producer.py<br/>arrival order, late events| K{{Kafka topic 'reviews'<br/>Redpanda, 6 partitions<br/>keyed by product}}
    K -->|consumer.py| C[Score → event-time windows<br/>watermark → spike alerts]
    M --> C
    C -->|one transaction per batch<br/>results + offsets + state| D[(DuckDB<br/>scored_reviews, windows,<br/>alerts, checkpoint)]
    D -->|quality.py| Q[8 data checks]
    D -->|export.py| J[site_data/review_stream.json] --> P[Portfolio page]
```

## What makes it a streaming pipeline, not a script

| Concern | How it is handled |
|---|---|
| **Big source, small machine** | The 22.6 GB file is streamed over HTTP and cut at 1.5M reviews. A dropped connection resumes with an HTTP `Range` request from the last byte. |
| **Event time vs arrival time** | Every review gets a deterministic delivery delay (mostly hours, ~1% weeks late), and is replayed in *arrival* order. Windows use the review's own timestamp. |
| **Watermarks** | The watermark is the slowest partition's latest event time minus 14 days of allowed lateness, so one fast partition can't close windows early. |
| **Late data** | Reviews for windows that have already closed are kept and counted as *too late*, but never silently change published numbers. |
| **Exactly-once results** | Results, consumer offsets and window state are committed in the same DuckDB transaction. After a crash the consumer restores the checkpoint and replays; duplicates are dropped by key. A test kills the consumer mid-run and checks the output is identical. |
| **Alerts** | When a product's weekly window closes, its negative share is compared with its previous 8 weeks (binomial z ≥ 3, +15 points, ≥ 15 reviews). |
| **No look-ahead** | The model trains on the oldest 20% of reviews and the stream starts after that, so it never scores a review it learned from. |
| **Privacy** | Reviewer IDs are replaced by short hashes at ingestion. |

## Data checks (`make check`)

| Check | Severity |
|---|---|
| Every produced message is scored exactly once | error |
| Checkpointed offsets account for every message | error |
| Stars 1–5, predictions 0–2, probabilities sum to 1 | error |
| **Streaming windows equal a batch `GROUP BY`** over the same reviews | error |
| A review is only "too late" if its window had closed when it arrived | error |
| Every alert points at a window with ≥ 15 reviews | error |
| Too-late share under 5% | warn |
| Model beats the majority-class baseline, macro F1 ≥ 0.55 | warn |

`pytest` covers windowing and watermark rules, resumable download, spike detection, crash
recovery, the export, and (in CI, against Redpanda) the same pipeline on a real broker.

## Run it

```bash
make install
make broker     # Redpanda in Docker, Kafka API on localhost:9092
make all        # fetch → train → produce → consume → check → export
# or, without Docker:
make fetch && make local
```

## Research

This started as a course project at Rutgers by **Anand Nareshkumar Patel**, **Anish Vishnu
Shirodkar** and **Santanu Agarwal**, comparing TF-IDF + logistic regression with fine-tuned
DistilBERT and RoBERTa on the same dataset. That work is in [`research/`](research/): the
training notebook and the original Streamlit review simulator.
[Video demo](https://drive.google.com/drive/folders/1pZVumiUZ8kDg64_L9Nos3egtc8w0X0O4).

The streaming pipeline uses the logistic regression model because it is fast on a CPU: the
consumer scores, windows and stores about 7,700 reviews per second end to end on a GitHub Actions
runner. The transformer models are more accurate but would need a GPU to keep up with the stream.

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (Hou et al., 2024, McAuley Lab,
UC San Diego), Electronics category. Only short snippets are shown on the project page.
