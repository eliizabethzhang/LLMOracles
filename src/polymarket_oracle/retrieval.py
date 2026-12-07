"""Package entry point for the cutoff-enforced retrieval implementation.

The implementation originated as ``scripts/retrieval.py``.  Keeping it in the
package makes the retrieval policy importable by both the pipeline and tests.
"""

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import NamedTuple, Optional, Protocol
from urllib.parse import urlparse

import requests

UTC = timezone.utc
CHANNELS = ("news", "social", "documents")

BLOCKED_DOMAINS = {
    "polymarket.com", "uma.xyz", "umaproject.org", "kalshi.com", "manifold.markets",
    "metaculus.com", "predictit.org", "predictpedia.com"
    # archived/cached copies of unknown capture time: we do our own archive fetch
    "archive.org", "archive.ph", "archive.today", "archive.is",
}
# Named as resolution sources in some market rules (Elon tweet-count markets).
# Still subject to the snapshot-before-cutoff requirement.
ALLOWED_EXCEPTIONS = {"xtracker.polymarket.com"}

# Social media domains for the social channel
SOCIAL_DOMAINS = {
    "xtracker": ["xtracker.polymarket.com"],    # tweet-count markets (Elon, Trump, etc.)
    "reddit": ["reddit.com", "old.reddit.com"], # general discussion/sentiment
    "bluesky": ["bsky.app"],                    # crypto/tech sentiment
}

# Starting list; extend as you see which sources your markets actually use.
SPECIALIZED_DOMAINS = {
    "sports": ["hltv.org", "vlr.gg", "gol.gg", "flashscore.com", "sofascore.com", "atptour.com",
               "wtatennis.com", "itftennis.com", "mlb.com", "ufc.com", "fifa.com", "efl.com"],
    "crypto": ["coingecko.com", "coinmarketcap.com", "etherscan.io", "defillama.com", "tradingview.com"],
    "economics": ["fred.stlouisfed.org", "bls.gov", "bea.gov", "federalreserve.gov", "boj.or.jp"],
    "other": ["wunderground.com", "weather.gov.hk", "weather.gov", "pythdata.app", "companiesmarketcap.com"],
    "science_technology": ["lmarena.ai", "cdc.gov"],
    "politics": ["portwatch.imf.org"],
    "culture": ["oscars.org", "boxofficemojo.com"],
}

FORBIDDEN_MARKET_KEYS = {"benchmark_outcome", "label", "outcome_label", "winner", "resolved_outcome", "answer"}
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


# ----------------------------------------------------------------- time utils
def parse_dt(value) -> Optional[datetime]:
    """Parse ISO / RFC-2822 strings to aware UTC. Date-only values map to the END of
    that day (conservative: we cannot know when during the day it was published)."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt, date_only = value, False
    else:
        s = str(value).strip().replace("Z", "+00:00")
        date_only = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", s))
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            try:
                dt = parsedate_to_datetime(s)
            except (TypeError, ValueError):
                return None
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt + timedelta(days=1) - timedelta(seconds=1) if date_only else dt


def iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def derive_cutoff(market: dict, mode: str = "event", lag: timedelta = timedelta(0)) -> datetime:
    """Per-market evidence cutoff = event time + lag (lag=0 means no post-event window).

    mode="event"          min(scheduled_end_at, closed_at)   (default)
    mode="scheduled_end"  scheduled_end_at
    mode="closed_at"      closed_at
    CHECK THIS AGAINST YOUR DATA: the two fields diverge a lot (see notes)."""
    sched, closed = parse_dt(market.get("scheduled_end_at")), parse_dt(market.get("closed_at"))
    if mode == "closed_at":
        base = closed
    elif mode == "scheduled_end":
        base = sched
    elif mode == "event":
        base = min((d for d in (sched, closed) if d), default=None)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if base is None:
        raise ValueError(f"market {market.get('market_id')} has no usable time for mode {mode!r}")
    return base + lag


# ------------------------------------------------------------- domains/channels
def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def is_blocked(url: str) -> bool:
    host = domain_of(url)
    if host in ALLOWED_EXCEPTIONS:
        return False
    return any(_matches(host, d) for d in BLOCKED_DOMAINS)


def rule_urls(market: dict) -> list[str]:
    urls = URL_RE.findall(market.get("rules") or "") + URL_RE.findall(market.get("resolution_source") or "")
    return list(dict.fromkeys(u.rstrip(".,;:") for u in urls))


def official_domains(market: dict) -> set[str]:
    return {d for d in (domain_of(u) for u in rule_urls(market)) if d and not is_blocked("https://" + d)}


def classify_channel(url: str, market: dict) -> tuple[str, str]:
    """-> (channel, source_type). First match wins."""
    host = domain_of(url)
    # Check social first (xtracker, reddit, bluesky)
    if any(_matches(host, d) for ds in SOCIAL_DOMAINS.values() for d in ds):
        return "social", "social_media"
    # Official domains from market rules
    if any(_matches(host, d) for d in official_domains(market)):
        return "documents", "resolution_source"
    # Government domains
    if host.endswith((".gov", ".int", ".edu")) or ".gov." in host:
        return "documents", "government"
    # Specialized domains by topic
    if any(_matches(host, d) for ds in SPECIALIZED_DOMAINS.values() for d in ds):
        return "documents", "specialized_data"
    return "news", "independent_news"


# --------------------------------------------------------------- text helpers
def extract_text(html: str) -> str:
    try:
        import trafilatura  # optional, much better extraction
        out = trafilatura.extract(html)
        if out:
            return out
    except ImportError:
        pass
    html = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", html)
    return re.sub(r"\s+", " ", unescape(re.sub(r"(?s)<[^>]+>", " ", html))).strip()


def extract_passage(text: str, query: str, max_chars: int = 1500) -> str:
    if not text:
        return ""
    chunks = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    if len(chunks) < 3:
        chunks = [text[i:i + 700] for i in range(0, len(text), 700)]
    terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 3}
    order = sorted(range(len(chunks)), key=lambda i: -sum(t in chunks[i].lower() for t in terms))
    keep, used = [], 0
    for i in order:
        c = chunks[i][: max_chars - used]
        if not c:
            break
        keep.append((i, c))
        used += len(c)
    return "\n".join(c for _, c in sorted(keep))


# ---------------------------------------------------------------- validation
@dataclass
class Document:
    url: str
    title: str = ""
    text: str = ""
    published_at: Optional[datetime] = None
    modified_at: Optional[datetime] = None
    archive_captured_at: Optional[datetime] = None


def validate_document_time(doc: Document, cutoff: datetime, require_archive: bool = False):
    """-> (ok, reason, verified_by). Conservative: any known timestamp after the cutoff
    rejects; a doc needs either an archive capture or a publication date <= cutoff."""
    for name in ("published_at", "modified_at", "archive_captured_at"):
        ts = getattr(doc, name)
        if ts is not None and ts > cutoff:
            return False, f"{name} {ts.isoformat()} is after cutoff", None
    if doc.archive_captured_at is not None:
        return True, "archive capture at or before cutoff", "archive"
    if require_archive:
        return False, "no archive snapshot at or before cutoff", None
    if doc.published_at is None:
        return False, "no verifiable date", None
    return True, "published_at at or before cutoff (no archive capture)", "published_date"


# ------------------------------------------------------------------- Wayback
class NoSnapshot(Exception):
    pass


class Snapshot(NamedTuple):
    captured: datetime
    original: str
    html: str


class Wayback:
    CDX = "https://web.archive.org/cdx/search/cdx"

    def __init__(self, session=None, min_interval: float = 1.0, cache_dir=None, timeout: int = 30):
        self.session = session or requests.Session()
        self.min_interval, self.timeout, self._last = min_interval, timeout, 0.0
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get(self, url, **kw):
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        return self.session.get(url, timeout=self.timeout, **kw)

    def snapshot_at_or_before(self, url: str, cutoff: datetime) -> tuple[datetime, str]:
        params = {"url": url, "output": "json", "fl": "timestamp,original", "filter": "statuscode:200",
                  "to": cutoff.astimezone(UTC).strftime("%Y%m%d%H%M%S"), "limit": "-1"}
        r = self._get(self.CDX, params=params)
        r.raise_for_status()
        rows = r.json() if r.text.strip() else []
        if len(rows) < 2:  # row 0 is the header
            raise NoSnapshot("no archive snapshot at or before cutoff")
        ts, original = rows[-1]
        captured = datetime.strptime(ts, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        if captured > cutoff:  # never trust the server's filtering
            raise NoSnapshot("archive returned a snapshot after cutoff")
        return captured, original

    def fetch(self, url: str, cutoff: datetime) -> Snapshot:
        captured, original = self.snapshot_at_or_before(url, cutoff)
        ts = captured.strftime("%Y%m%d%H%M%S")
        cache = self.cache_dir / (hashlib.sha256(f"{ts}|{original}".encode()).hexdigest() + ".html") if self.cache_dir else None
        if cache and cache.exists():
            return Snapshot(captured, original, cache.read_text(encoding="utf-8"))
        r = self._get(f"https://web.archive.org/web/{ts}id_/{original}")  # id_ = raw, unrewritten
        r.raise_for_status()
        m = re.search(r"/web/(\d{14})", getattr(r, "url", "") or "")
        if m and datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=UTC) > cutoff:
            raise NoSnapshot("archive redirected to a snapshot after cutoff")
        ctype = (r.headers.get("content-type") or "").lower()
        if ctype and "html" not in ctype and "text" not in ctype:
            raise NoSnapshot(f"unsupported content type {ctype!r} (PDFs/JSON not handled yet)")
        if cache:
            cache.write_text(r.text, encoding="utf-8")
        return Snapshot(captured, original, r.text)


# -------------------------------------------------------------------- search
@dataclass
class Hit:
    url: str
    title: str = ""
    published_at: Optional[str] = None
    text: str = ""


class SearchBackend(Protocol):
    def search(self, query: str, cutoff: datetime, n: int,
               include_domains: Optional[list[str]] = None) -> list[Hit]: ...


class ExaBackend:
    """Exa search with a server-side date filter. We still re-verify every date.
    Check parameter names against current Exa docs; this was not run live."""
    URL = "https://api.exa.ai/search"

    def __init__(self, api_key: Optional[str] = None, session=None):
        self.api_key = api_key or os.environ["EXA_API_KEY"]
        self.session = session or requests.Session()

    def search(self, query, cutoff, n, include_domains=None):
        body = {"query": query, "numResults": n,
                "endPublishedDate": cutoff.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "contents": {"text": {"maxCharacters": 6000}}}
        if include_domains:
            body["includeDomains"] = include_domains
        else:
            body["excludeDomains"] = sorted(BLOCKED_DOMAINS)
        r = self.session.post(self.URL, headers={"x-api-key": self.api_key}, json=body, timeout=60)
        r.raise_for_status()
        return [Hit(url=x["url"], title=x.get("title") or "", published_at=x.get("publishedDate"),
                    text=x.get("text") or "") for x in r.json().get("results", [])]


class SearXNGBackend:
    """SearXNG search with date filtering. Free, self-hosted."""
    def __init__(self, instance_url: str = "http://localhost:8888", session=None):
        self.instance_url = instance_url.rstrip("/")
        self.session = session or requests.Session()

    def _cutoff_to_range(self, cutoff: datetime) -> str:
        """Convert cutoff datetime to SearXNG time_range parameter."""
        now = datetime.now(UTC)
        diff = now - cutoff
        if diff.days <= 1:
            return "day"
        elif diff.days <= 7:
            return "week"
        elif diff.days <= 31:
            return "month"
        elif diff.days <= 365:
            return "year"
        return "year"

    def search(self, query, cutoff, n, include_domains=None):
        # SearXNG's documented JSON API has no portable exact timestamp filter.
        # Ask the underlying engines for pre-cutoff material where supported;
        # ControlledRetriever still independently validates every result date.
        search_query = f"{query} before:{cutoff.astimezone(UTC).date().isoformat()}"
        if include_domains:
            site_filter = " OR ".join(f"site:{domain}" for domain in include_domains)
            search_query = f"{search_query} ({site_filter})"
        params = {
            "q": search_query,
            "categories": "news,general",
            "language": "en",
            "format": "json",
            "safesearch": "0",
        }
        r = self.session.get(f"{self.instance_url}/search", params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        results = data.get("results", [])
        hits = []
        for x in results[:n]:
            hits.append(Hit(
                url=x.get("url", ""),
                title=x.get("title", ""),
                published_at=x.get("publishedDate"),
                text=x.get("content", "")
            ))
        return hits


class WaybackOnlyBackend:
    """Zero-cost backend: only uses Wayback Machine, no live search."""
    def search(self, query, cutoff, n, include_domains=None):
        # No live search - returns empty, relying on fetch_archived_page for known URLs
        return []


# ------------------------------------------------------------------ evidence
@dataclass
class EvidenceRecord:
    market_id: str
    evidence_id: str
    query: str
    channel: str
    source_type: str
    url: str
    publisher: str
    title: str
    cutoff: str
    retrieved_at: str
    published_at: Optional[str]
    modified_at: Optional[str]
    archive_captured_at: Optional[str]
    verified_by: Optional[str]
    passage: str
    content_hash: str
    accepted: bool
    reason: str

    def public_view(self) -> dict:
        return {"evidence_id": self.evidence_id, "url": self.url, "publisher": self.publisher,
                "channel": self.channel, "published_at": self.published_at,
                "archive_captured_at": self.archive_captured_at, "passage": self.passage}


class ControlledRetriever:
    def __init__(self, market: dict, cutoff: datetime, backend: SearchBackend = None, wayback: Wayback = None,
                 evidence_dir = None, mode: str = "hybrid", results_per_search: int = 5, passage_chars: int = 1500,
                 exa_api_key: str = None, searxng_url: str = None):
        bad = FORBIDDEN_MARKET_KEYS & set(market)
        if bad:
            raise ValueError(f"market dict contains label-like keys: {sorted(bad)}")
        if mode not in ("hybrid", "archive_only"):
            raise ValueError("mode must be 'hybrid' or 'archive_only'")
        self.market, self.market_id = market, str(market["market_id"])
        self.cutoff = parse_dt(cutoff)

        # Initialize backend with priority: explicit backend > exa_api_key > searxng_url > WaybackOnly
        if backend is None:
            if exa_api_key:
                backend = ExaBackend(exa_api_key)
            elif searxng_url:
                backend = SearXNGBackend(searxng_url)
            else:
                backend = WaybackOnlyBackend()
        # A channel may have its own backend (for example Reddit/Bluesky for
        # social evidence) while sharing the same cutoff and admission policy.
        self.backends = backend if isinstance(backend, dict) else {c: backend for c in CHANNELS}
        if any(c not in self.backends for c in CHANNELS):
            raise ValueError(f"backend mapping must provide {CHANNELS}")
        self.wayback = wayback or Wayback()
        self.mode = mode
        self.n, self.passage_chars = results_per_search, passage_chars
        self.records: list[EvidenceRecord] = []
        self._seen: set[str] = set()
        d = Path(evidence_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.log_path = d / f"{self.market_id}.jsonl"

    # -- internals
    def _record(self, *, query, channel, source_type, doc: Document, full_text, passage,
                accepted, reason, verified_by) -> EvidenceRecord:
        rec = EvidenceRecord(
            market_id=self.market_id,
            evidence_id=hashlib.sha1(f"{self.market_id}|{doc.url}|{self.cutoff.isoformat()}".encode()).hexdigest()[:12],
            query=query, channel=channel, source_type=source_type, url=doc.url, publisher=domain_of(doc.url),
            title=doc.title, cutoff=self.cutoff.isoformat(),
            retrieved_at=datetime.now(UTC).isoformat(), published_at=iso(doc.published_at),
            modified_at=iso(doc.modified_at), archive_captured_at=iso(doc.archive_captured_at),
            verified_by=verified_by, passage=passage if accepted else "",
            content_hash=hashlib.sha256(full_text.encode("utf-8")).hexdigest() if full_text else "",
            accepted=accepted, reason=reason)
        self.records.append(rec)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def _try_archive(self, doc: Document) -> str:
        """Fill doc.text / archive_captured_at from a snapshot <= cutoff. Returns a note."""
        try:
            snap = self.wayback.fetch(doc.url, self.cutoff)
        except NoSnapshot as e:
            return str(e)
        except requests.RequestException as e:
            return f"wayback error: {type(e).__name__}"
        doc.archive_captured_at, doc.text = snap.captured, extract_text(snap.html)
        return ""

    def _include_domains(self, channel: str) -> Optional[list[str]]:
        if channel == "news":
            return None  # open web search
        if channel == "social":
            return sorted({d for ds in SOCIAL_DOMAINS.values() for d in ds})
        if channel == "documents":
            official = official_domains(self.market)
            topic = self.market.get("topic_suggested") or "other"
            specialized = set(SPECIALIZED_DOMAINS.get(topic) or [])
            return list(official | specialized)
        return None

    def _admit(self, query: str, requested: Optional[str], doc: Document) -> EvidenceRecord:
        channel, source_type = classify_channel(doc.url, self.market)
        blank = dict(query=query, channel=channel, source_type=source_type, doc=doc,
                     full_text="", passage="", verified_by=None, accepted=False)
        if is_blocked(doc.url):
            return self._record(**{**blank, "reason": "blocked domain"})
        if requested and channel != requested:
            return self._record(**{**blank, "reason": f"classified {channel}, requested {requested}"})
        live_text = doc.text
        note = self._try_archive(doc)
        require_archive = self.mode == "archive_only" or channel != "news" or requested is None
        ok, reason, verified_by = validate_document_time(doc, self.cutoff, require_archive)
        if note and not ok:
            reason += f"; archive: {note}"
        text = doc.text if doc.archive_captured_at else live_text
        passage = extract_passage(text, query, self.passage_chars) if ok else ""
        return self._record(query=query, channel=channel, source_type=source_type, doc=doc, full_text=text,
                            passage=passage, accepted=ok and bool(passage), verified_by=verified_by,
                            reason=reason if passage or not ok else "empty text")

    # -- model-facing tools (cutoff is NOT an argument on purpose)
    def search_as_of(self, query: str, channel: str = "news") -> list[dict]:
        """Search for evidence published before the market's event time.
        channel: 'news' (independent reporting), 'social' (social media), or
        'documents' (official/specialized sources). Returns accepted passages only."""
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}")
        hits = self.backends[channel].search(query, self.cutoff, self.n, self._include_domains(channel))
        out = []
        for h in hits:
            if h.url in self._seen:
                continue
            self._seen.add(h.url)
            doc = Document(url=h.url, title=h.title, text=h.text or "", published_at=parse_dt(h.published_at))
            rec = self._admit(query, channel, doc)
            if rec.accepted:
                out.append(rec.public_view())
        return out

    def fetch_archived_page(self, url: str, focus: str = "", channel: Optional[str] = None) -> dict:
        """Fetch the archived version of a page as it existed before the event time.
        focus: optional keywords to select the most relevant passage."""
        doc = Document(url=url)
        if url not in self._seen:
            self._seen.add(url)
            rec = self._admit(focus, channel, doc)
        else:
            rec = next((r for r in reversed(self.records) if r.url == url), None)
            if rec is not None and channel is not None and rec.channel != channel:
                return {"url": url, "error": f"source belongs to {rec.channel}, not {channel}"}
        if rec is None or not rec.accepted:
            return {"url": url, "error": "no usable archived copy from before the event time"}
        return rec.public_view()

    def tools_for(self, channel: str):
        """Two plain functions for one node (e.g. DSPy ReAct tools), channel pre-bound."""
        def search(query: str) -> list[dict]:
            """Search this node's source type for evidence dated before the event time."""
            return self.search_as_of(query, channel)

        def fetch_page(url: str, focus: str = "") -> dict:
            """Fetch an archived copy (from before the event time) of a specific URL."""
            return self.fetch_archived_page(url, focus, channel)

        search.__name__ = f"search_{channel}"
        return [search, fetch_page]
