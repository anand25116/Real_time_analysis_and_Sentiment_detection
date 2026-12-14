"""Message bus: Kafka (Redpanda) in production, an in-memory log in tests.

Both expose the same small interface, so the producer and consumer code is identical in tests
and in the real run.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass


@dataclass
class Message:
    partition: int
    offset: int
    key: str
    value: bytes


def partition_for(key: str, partitions: int) -> int:
    return zlib.crc32(key.encode()) % partitions


class MemoryBus:
    """A partitioned, append-only log with consumer offsets, like a tiny Kafka topic."""

    def __init__(self, partitions: int = 3):
        self.partitions = partitions
        self.log: list[list[tuple[str, bytes]]] = [[] for _ in range(partitions)]

    # producer side
    def produce(self, key: str, value: bytes) -> None:
        self.log[partition_for(key, self.partitions)].append((key, value))

    def flush(self) -> None:
        pass

    def end_offsets(self) -> dict[int, int]:
        return {p: len(msgs) for p, msgs in enumerate(self.log)}

    # consumer side
    def consumer(self, start: dict[int, int] | None = None, max_batch: int = 1000) -> MemoryConsumer:
        return MemoryConsumer(self, start or {}, max_batch)


class MemoryConsumer:
    def __init__(self, bus: MemoryBus, start: dict[int, int], max_batch: int):
        self.bus, self.max_batch = bus, max_batch
        self.pos = {p: start.get(p, 0) for p in range(bus.partitions)}

    def poll_batch(self) -> list[Message]:
        """Round-robin across partitions in small slices, so partitions advance unevenly like real Kafka."""
        out: list[Message] = []
        slice_size = max(1, self.max_batch // (2 * self.bus.partitions))
        while len(out) < self.max_batch:
            progressed = False
            for p, msgs in enumerate(self.bus.log):
                take = msgs[self.pos[p]:self.pos[p] + slice_size * (p + 1)]
                for i, (k, v) in enumerate(take):
                    out.append(Message(p, self.pos[p] + i, k, v))
                if take:
                    self.pos[p] += len(take)
                    progressed = True
            if not progressed:
                break
        return out

    def close(self) -> None:
        pass


class KafkaBus:
    """Kafka-compatible broker (Redpanda in CI). Topic is created with N partitions, keyed by product."""

    def __init__(self, bootstrap: str, topic: str = "reviews", partitions: int = 6):
        from confluent_kafka import Producer
        from confluent_kafka.admin import AdminClient, NewTopic

        self.bootstrap, self.topic, self.partitions = bootstrap, topic, partitions
        admin = AdminClient({"bootstrap.servers": bootstrap})
        if topic not in admin.list_topics(timeout=30).topics:
            admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])[topic].result()
        self.producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 50, "compression.type": "zstd",
                                  "enable.idempotence": True, "batch.num.messages": 10000})

    def produce(self, key: str, value: bytes) -> None:
        while True:
            try:
                self.producer.produce(self.topic, key=key.encode(), value=value,
                                      partition=partition_for(key, self.partitions))
                return
            except BufferError:
                self.producer.poll(0.5)

    def flush(self) -> None:
        self.producer.flush(120)

    def end_offsets(self) -> dict[int, int]:
        from confluent_kafka import Consumer, TopicPartition

        c = Consumer({"bootstrap.servers": self.bootstrap, "group.id": "offsets-probe"})
        try:
            return {p: c.get_watermark_offsets(TopicPartition(self.topic, p), timeout=30)[1]
                    for p in range(self.partitions)}
        finally:
            c.close()

    def consumer(self, start: dict[int, int] | None = None, max_batch: int = 1000) -> KafkaConsumer:
        return KafkaConsumer(self, start or {}, max_batch)


class KafkaConsumer:
    """Offsets live in the warehouse next to the results (see consumer.py), not in Kafka, so the
    consumer assigns partitions explicitly and seeks to its own checkpoint."""

    def __init__(self, bus: KafkaBus, start: dict[int, int], max_batch: int):
        from confluent_kafka import Consumer, TopicPartition

        self.max_batch = max_batch
        self.c = Consumer({"bootstrap.servers": bus.bootstrap, "group.id": "review-stream",
                           "enable.auto.commit": False, "auto.offset.reset": "earliest"})
        self.c.assign([TopicPartition(bus.topic, p, start.get(p, 0)) for p in range(bus.partitions)])

    def poll_batch(self) -> list[Message]:
        msgs = self.c.consume(num_messages=self.max_batch, timeout=5)
        out = []
        for m in msgs:
            if m.error():
                raise RuntimeError(m.error())
            out.append(Message(m.partition(), m.offset(), m.key().decode(), m.value()))
        return out

    def close(self) -> None:
        self.c.close()
