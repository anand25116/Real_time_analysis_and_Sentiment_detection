from review_stream.windows import ALL, DAY_MS, WEEK_MS, Aggregator, window_start
from tests.conftest import START


def test_windows_start_on_monday():
    assert window_start(START) == START
    assert window_start(START + WEEK_MS - 1) == START
    assert window_start(START - 1) == START - WEEK_MS


def test_watermark_waits_for_slowest_partition():
    agg = Aggregator(partitions=2, lateness_ms=DAY_MS)
    agg.add(0, "A", START + 30 * DAY_MS, 2, 5)
    assert agg.watermark < -(2**61)                       # partition 1 not seen yet: nothing can close
    agg.add(1, "B", START + 2 * DAY_MS, 2, 5)
    assert agg.watermark == START + DAY_MS                # slowest partition minus lateness
    closed, _ = agg.close_ready()
    assert closed == []                                   # week of START has not ended for partition 1


def test_late_event_is_rejected_after_window_closes():
    agg = Aggregator(partitions=1, lateness_ms=DAY_MS)
    assert agg.add(0, "A", START + DAY_MS, 0, 1)
    agg.add(0, "A", START + 3 * WEEK_MS, 2, 5)
    closed, _ = agg.close_ready()
    assert {(w.key, w.start) for w in closed} == {("A", START), (ALL, START)}
    assert agg.add(0, "A", START + 2 * DAY_MS, 0, 1) is False   # its week already closed
    assert agg.add(0, "A", START + 3 * WEEK_MS - DAY_MS, 0, 1) is True


def test_spike_alert():
    agg = Aggregator(partitions=1, lateness_ms=0)
    for week in range(10):
        neg_every = 2 if week == 9 else 8                 # 12% negative, then 50%
        for i in range(40):
            agg.add(0, "A", START + week * WEEK_MS + i * 1000, 0 if i % neg_every == 0 else 2, 4)
    agg.add(0, "A", START + 11 * WEEK_MS, 2, 5)
    _, alerts = agg.close_ready()
    assert [(a.key, a.window_start) for a in alerts] == [("A", START + 9 * WEEK_MS)]
    assert alerts[0].neg_share == 0.5 and alerts[0].z > 3
