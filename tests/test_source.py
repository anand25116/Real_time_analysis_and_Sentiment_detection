import json

import requests

from review_stream import source


class FlakyResponse:
    def __init__(self, body, status, fail_after=None):
        self.body, self.status_code, self.fail_after = body, status, fail_after

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for i in range(0, len(self.body), 7):
            if self.fail_after is not None and i >= self.fail_after:
                raise requests.ConnectionError("connection reset")
            yield self.body[i:i + 7]


class FlakySession:
    """Drops the first connection mid-file; honours Range on the retry."""

    def __init__(self, body):
        self.body, self.calls = body, []

    def get(self, url, headers=None, stream=None, timeout=None):
        self.calls.append(headers)
        if not headers:
            return FlakyResponse(self.body, 200, fail_after=len(self.body) // 2)
        start = int(headers["Range"].split("=")[1].rstrip("-"))
        return FlakyResponse(self.body[start:], 206)


def test_download_resumes_with_range(monkeypatch):
    monkeypatch.setattr(source.time, "sleep", lambda s: None)
    lines = [json.dumps({"n": i}).encode() for i in range(50)]
    session = FlakySession(b"\n".join(lines) + b"\n")
    assert list(source.stream_lines("u", session)) == lines
    assert session.calls[0] == {} and session.calls[1]["Range"].startswith("bytes=")


def test_parse_review_anonymises_and_rejects_bad_rows():
    row = source.parse_review(json.dumps({"rating": 4.0, "title": "Good", "text": "x" * 5000, "user_id": "AE123",
                                          "asin": "B1", "parent_asin": "B0", "timestamp": 1600000000000,
                                          "verified_purchase": True, "helpful_vote": 2}).encode())
    assert row["rating"] == 4 and row["parent_asin"] == "B0" and len(row["text"]) == source.TEXT_LIMIT
    assert "AE123" not in json.dumps(row)
    assert source.parse_review(b'{"rating": null}') is None
    assert source.parse_review(b"not json") is None
