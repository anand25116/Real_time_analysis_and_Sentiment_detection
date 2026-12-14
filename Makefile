.PHONY: install broker fetch train produce consume check export all local test lint clean

install:
	pip install -e ".[dev]"

broker:            ## start a single-node Redpanda (Kafka API on localhost:9092)
	docker run -d --name redpanda -p 9092:9092 docker.redpanda.com/redpandadata/redpanda:v24.2.7 \
	  redpanda start --overprovisioned --smp 1 --memory 1G --reserve-memory 0M --node-id 0 --check=false \
	  --kafka-addr PLAINTEXT://0.0.0.0:9092 --advertise-kafka-addr PLAINTEXT://localhost:9092

fetch:             ## stream a slice of Amazon Electronics reviews from Hugging Face into data/bronze
	python -m review_stream.source

train:             ## TF-IDF + logistic regression, time-based split
	python -m review_stream.model

produce:           ## replay reviews onto the Kafka topic in arrival order
	python -m review_stream.producer

consume:           ## score, window, alert; results and checkpoints in data/warehouse.duckdb
	python -m review_stream.consumer

check:             ## data-quality checks (fails on any error-level check)
	python -m review_stream.quality

export:            ## write site_data/review_stream.json for the portfolio page
	python -m review_stream.export

all: fetch train produce consume check export

local:             ## everything in one process with the in-memory bus, no Kafka needed
	python -m review_stream.local

test:
	pytest -q

lint:
	ruff check src tests

clean:
	rm -rf data
