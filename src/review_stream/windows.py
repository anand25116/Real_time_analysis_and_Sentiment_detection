"""Event-time tumbling windows with a watermark, and spike detection when a window closes.

Pure Python and deterministic, so it can be unit tested without a broker.

* Windows are 7 days, Monday to Monday (UTC), keyed by product, plus one overall key.
* The watermark is the *slowest* partition's latest event time minus the allowed lateness.
  Taking the minimum across partitions matters: one partition racing ahead must not close
  windows that another partition still has data for.
* A window closes once the watermark passes its end. A review for a closed window is "too
  late": it is kept in the warehouse and counted, but does not change published windows.
* When a product window closes, its negative share is compared with that product's previous
  8 windows. A binomial z-score of 3 or more, a jump of at least 15 points and at least 15
  reviews raises an alert.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
MONDAY_OFFSET_MS = 4 * DAY_MS          # 1970-01-01 was a Thursday
ALL = "__all__"


def window_start(ts: int) -> int:
    return (ts - MONDAY_OFFSET_MS) // WEEK_MS * WEEK_MS + MONDAY_OFFSET_MS


@dataclass
class Window:
    key: str
    start: int
    n: int = 0
    pred_neg: int = 0
    pred_neu: int = 0
    pred_pos: int = 0
    star_neg: int = 0
    rating_sum: int = 0
    out_of_order: int = 0

    def add(self, pred: int, rating: int, out_of_order: bool) -> None:
        self.n += 1
        if pred == 0:
            self.pred_neg += 1
        elif pred == 1:
            self.pred_neu += 1
        else:
            self.pred_pos += 1
        self.star_neg += rating <= 2
        self.rating_sum += rating
        self.out_of_order += out_of_order


@dataclass
class Alert:
    key: str
    window_start: int
    n: int
    neg_share: float
    baseline: float
    z: float


@dataclass
class Aggregator:
    partitions: int
    lateness_ms: int = 14 * DAY_MS
    history: int = 8
    min_n: int = 15
    z_threshold: float = 3.0
    min_jump: float = 0.15
    open: dict[tuple[str, int], Window] = field(default_factory=dict)
    partition_max: dict[int, int] = field(default_factory=dict)
    max_seen: int = -(2**62)
    past: dict[str, deque] = field(default_factory=dict)

    @property
    def watermark(self) -> int:
        if len(self.partition_max) < self.partitions:
            return -(2**62)
        return min(self.partition_max.values()) - self.lateness_ms

    def add(self, partition: int, key: str, ts: int, pred: int, rating: int) -> bool:
        """Add one scored review. Returns False if it was too late (its window had already closed)."""
        start = window_start(ts)
        if start + WEEK_MS <= self.watermark:
            return False
        out_of_order = ts < self.max_seen
        for k in (key, ALL):
            w = self.open.get((k, start))
            if w is None:
                w = self.open[(k, start)] = Window(k, start)
            w.add(pred, rating, out_of_order)
        self.max_seen = max(self.max_seen, ts)
        self.partition_max[partition] = max(self.partition_max.get(partition, ts), ts)
        return True

    def close_ready(self, force: bool = False) -> tuple[list[Window], list[Alert]]:
        wm = self.watermark
        ready = sorted((w for w in self.open.values() if force or w.start + WEEK_MS <= wm),
                       key=lambda w: (w.key, w.start))
        alerts = []
        for w in ready:
            del self.open[(w.key, w.start)]
            if w.key != ALL:
                a = self._check(w)
                if a:
                    alerts.append(a)
        return ready, alerts

    def _check(self, w: Window) -> Alert | None:
        hist = self.past.setdefault(w.key, deque(maxlen=self.history))
        alert = None
        base_n = sum(n for n, _ in hist)
        if w.n >= self.min_n and len(hist) >= 4 and base_n >= 60:
            p0 = min(max(sum(neg for _, neg in hist) / base_n, 0.02), 0.98)
            p = w.pred_neg / w.n
            z = (p - p0) / math.sqrt(p0 * (1 - p0) / w.n)
            if z >= self.z_threshold and p - p0 >= self.min_jump:
                alert = Alert(w.key, w.start, w.n, round(p, 4), round(p0, 4), round(z, 2))
        hist.append((w.n, w.pred_neg))
        return alert
