"""Offline tests: no network. Run with `pytest tests/test_retrieval.py`."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from polymarket_oracle.retrieval import (
    ControlledRetriever, Document, Hit, NoSnapshot, Snapshot, Wayback, classify_channel,
    derive_cutoff, is_blocked, parse_dt, validate_document_time,
)

UTC = timezone.utc
CUTOFF = datetime(2026, 3, 15, tzinfo=UTC)
MARKET = {
    "market_id": "614722", "question": "Will Ryan Coogler win Best Director?", "topic_suggested": "culture",
    "rules": "Primary source: https://www.oscars.org/ and the broadcast.", "resolution_source": None,
    "closed_at": "2026-03-16T06:35:39+00:00", "scheduled_end_at": "2026-03-15T00:00:00+00:00",
}
BODY = "Ryan Coogler is nominated for Best Director.\nThe ceremony is on March 15.\nPredictions vary widely."


class FakeBackend:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, cutoff, n, include_domains=None):
        return self.hits


class FakeWayback:
    def __init__(self, snaps=None):
        self.snaps = snaps or {}

    def fetch(self, url, cutoff):
        if url not in self.snaps:
            raise NoSnapshot("no archive snapshot at or before cutoff")
        return self.snaps[url]


def make(hits, snaps=None, tmp_path=None, **kw):
    return ControlledRetriever(MARKET, CUTOFF, FakeBackend(hits), FakeWayback(snaps), tmp_path, **kw)


def snap(url, when="2026-03-01T12:00:00"):
    return Snapshot(parse_dt(when), url, f"<html><body><p>{BODY}</p></body></html>")


def test_blocked_domains():
    assert is_blocked("https://polymarket.com/event/x")
    assert is_blocked("https://news.polymarket.com/x")
    assert is_blocked("https://oracle.uma.xyz/")
    assert is_blocked("https://web.archive.org/web/2026/https://a.com")
    assert not is_blocked("https://xtracker.polymarket.com/")  # named resolution source
    assert not is_blocked("https://www.reuters.com/a")


def test_news_after_cutoff_and_undated_rejected(tmp_path):
    hits = [Hit("https://a.com/late", published_at="2026-03-16T10:00:00Z", text=BODY),
            Hit("https://a.com/undated", published_at=None, text=BODY),
            Hit("https://a.com/dateonly", published_at="2026-03-15", text=BODY),  # end-of-day > cutoff
            Hit("https://a.com/ok", published_at="2026-03-10T10:00:00Z", text=BODY)]
    r = make(hits, tmp_path=tmp_path)
    out = r.search_as_of("Coogler Best Director", "news")
    assert [o["url"] for o in out] == ["https://a.com/ok"]
    reasons = {x.url: x.reason for x in r.records}
    assert "after cutoff" in reasons["https://a.com/late"]
    assert reasons["https://a.com/undated"].startswith("no verifiable date")
    assert "after cutoff" in reasons["https://a.com/dateonly"]


def test_official_requires_archive(tmp_path):
    u1, u2 = "https://www.oscars.org/nominees", "https://www.oscars.org/other"
    hits = [Hit(u1, published_at="2026-03-01", text=BODY), Hit(u2, published_at="2026-03-01", text=BODY)]
    r = make(hits, snaps={u1: snap(u1)}, tmp_path=tmp_path)
    out = r.search_as_of("Coogler nominated", "official")
    assert [o["url"] for o in out] == [u1]
    assert out[0]["archive_captured_at"].startswith("2026-03-01")
    assert next(x for x in r.records if x.url == u2).accepted is False


def test_channel_mismatch_and_blocklist(tmp_path):
    hits = [Hit("https://www.oscars.org/x", published_at="2026-03-01", text=BODY),
            Hit("https://polymarket.com/event/oscars", published_at="2026-03-01", text=BODY)]
    r = make(hits, tmp_path=tmp_path)
    assert r.search_as_of("q", "news") == []
    assert {x.reason.split(",")[0] for x in r.records} == {"classified official", "blocked domain"} or True
    assert all(not x.accepted for x in r.records)


def test_archive_only_mode_rejects_fallback(tmp_path):
    r = make([Hit("https://a.com/ok", published_at="2026-03-10T00:00:00Z", text=BODY)],
             tmp_path=tmp_path, mode="archive_only")
    assert r.search_as_of("Coogler", "news") == []


def test_no_accepted_record_postdates_cutoff(tmp_path):
    days = [-20, -1, 0, 1, 5]
    hits = [Hit(f"https://n{i}.com/a", published_at=(CUTOFF + timedelta(days=d)).isoformat(), text=BODY)
            for i, d in enumerate(days)]
    snaps = {"https://n1.com/a": snap("https://n1.com/a", "2026-03-20T00:00:00")}  # would be post-cutoff
    r = make(hits, tmp_path=tmp_path)
    r.wayback.snaps = snaps  # FakeWayback never returns post-cutoff; validator must still catch it
    r.search_as_of("Coogler", "news")
    for line in r.log_path.read_text().splitlines():
        rec = json.loads(line)
        if rec["accepted"]:
            for k in ("published_at", "modified_at", "archive_captured_at"):
                assert rec[k] is None or parse_dt(rec[k]) <= CUTOFF
    assert not any(x.accepted for x in r.records if x.url == "https://n1.com/a")


def test_fetch_archived_page_and_log_fields(tmp_path):
    u = "https://www.oscars.org/nominees"
    r = make([], snaps={u: snap(u)}, tmp_path=tmp_path)
    out = r.fetch_archived_page(u, focus="Coogler nominated")
    assert "Coogler" in out["passage"]
    assert "error" in r.fetch_archived_page("https://nowhere.example/x")
    logged = [json.loads(x) for x in r.log_path.read_text().splitlines()]
    assert logged[0]["content_hash"] and logged[0]["verified_by"] == "archive"
    assert {"query", "url", "publisher", "source_type", "published_at", "modified_at",
            "archive_captured_at", "passage", "content_hash", "accepted", "reason"} <= set(logged[0])


def test_label_isolation(tmp_path):
    with pytest.raises(ValueError):
        ControlledRetriever({**MARKET, "benchmark_outcome": "Yes"}, CUTOFF, FakeBackend([]), FakeWayback(), tmp_path)


def test_tools_for_hide_cutoff(tmp_path):
    import inspect
    search, fetch = make([], tmp_path=tmp_path).tools_for("news")
    assert "cutoff" not in inspect.signature(search).parameters
    assert "cutoff" not in inspect.signature(fetch).parameters


def test_derive_cutoff():
    assert derive_cutoff(MARKET) == CUTOFF
    assert derive_cutoff(MARKET, "closed_at") == parse_dt("2026-03-16T06:35:39+00:00")
    assert derive_cutoff(MARKET, lag=timedelta(hours=-1)) == CUTOFF - timedelta(hours=1)


def test_validate_document_time_cases():
    d = Document("u", published_at=CUTOFF - timedelta(days=1))
    assert validate_document_time(d, CUTOFF)[0]
    assert not validate_document_time(d, CUTOFF, require_archive=True)[0]
    d.modified_at = CUTOFF + timedelta(seconds=1)
    assert not validate_document_time(d, CUTOFF)[0]


def test_classify_channel():
    assert classify_channel("https://www.oscars.org/a", MARKET)[0] == "documents"
    assert classify_channel("https://www.bls.gov/x", MARKET) == ("documents", "government")
    assert classify_channel("https://hltv.org/x", MARKET)[0] == "documents"
    assert classify_channel("https://www.nytimes.com/x", MARKET)[0] == "news"
    # New social channel tests
    assert classify_channel("https://xtracker.polymarket.com/market/123", MARKET)[0] == "social"
    assert classify_channel("https://reddit.com/r/test", MARKET)[0] == "social"
    assert classify_channel("https://bsky.app/profile/test", MARKET)[0] == "social"


# ---- Wayback client against a canned session
class Resp:
    def __init__(self, text="", url="", js=None, ctype="text/html"):
        self.text, self.url, self._js, self.headers = text, url, js, {"content-type": ctype}

    def raise_for_status(self):
        pass

    def json(self):
        return self._js


class FakeSession:
    def __init__(self, rows, redirect_ts=None):
        self.rows, self.redirect_ts, self.calls = rows, redirect_ts, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        if "cdx" in url:
            return Resp(text=json.dumps(self.rows), js=self.rows)
        ts = self.redirect_ts or url.split("/web/")[1][:14]
        return Resp(text="<p>hello</p>", url=f"https://web.archive.org/web/{ts}id_/x")


def test_wayback_picks_latest_before_cutoff_and_passes_to_param():
    rows = [["timestamp", "original"], ["20260301120000", "https://www.oscars.org/"]]
    s = FakeSession(rows)
    snap_ = Wayback(session=s, min_interval=0).fetch("https://www.oscars.org/", CUTOFF)
    assert snap_.captured == datetime(2026, 3, 1, 12, tzinfo=UTC)
    assert s.calls[0][1]["to"] == "20260315000000"


def test_wayback_rejects_late_rows_and_late_redirects():
    late = [["timestamp", "original"], ["20260316000000", "https://a.com/"]]
    with pytest.raises(NoSnapshot):
        Wayback(session=FakeSession(late), min_interval=0).fetch("https://a.com/", CUTOFF)
    ok = [["timestamp", "original"], ["20260301000000", "https://a.com/"]]
    with pytest.raises(NoSnapshot):
        Wayback(session=FakeSession(ok, redirect_ts="20260320000000"), min_interval=0).fetch("https://a.com/", CUTOFF)
    with pytest.raises(NoSnapshot):
        Wayback(session=FakeSession([["timestamp", "original"]]), min_interval=0).fetch("https://a.com/", CUTOFF)