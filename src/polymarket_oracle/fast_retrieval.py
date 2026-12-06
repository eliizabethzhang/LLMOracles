"""
fast_retrieval.py

Drop-in, lower-latency replacement for ControlledWebRetriever.

    from polymarket_oracle.fast_retrieval import FastControlledWebRetriever
    retriever = FastControlledWebRetriever(
        audit_db=..., search_provider=..., searxng_url=..., allow_live_fallback=True,
    )

What changes vs. ControlledWebRetriever.retrieve_as_of
-------------------------------------------------------
1. Candidate hits are fetched concurrently (bounded pool) and the pool is
   abandoned as soon as `top_k` documents are accepted.
2. Hits are ranked (the original _hit_priority was never called) and only the
   best `max_candidates` are fetched, instead of up to 40.
3. Wayback: ONE request to /web/<cutoff>id_/<url> (redirects to the nearest
   snapshot; the capture time is read from the final URL) instead of CDX + fetch.
   The CDX path is used only when the nearest snapshot is *after* the cutoff.
   A 404 means "never archived" and is not retried.
4. A shared rate limiter for archive.org (replaces the unused constants).
5. Pooled HTTP session, capped body size, hard per-query time budget.
6. HTML parsed once (lxml when installed) for metadata + text.
7. Per-run URL cache so a page hit by several queries is fetched/parsed once.
8. Audit writes are serialized behind a lock (safe if you also run queries
   in parallel from the oracle).
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from polymarket_oracle import controlled_retrieval as cr
from polymarket_oracle.controlled_retrieval import (
    ControlledWebRetriever,
    RetrievedDocument,
    SearchHit,
)

try:  # lxml is ~3-5x faster than html.parser
    import lxml  # noqa: F401

    _PARSER = "lxml"
except ImportError:  # pragma: no cover
    _PARSER = "html.parser"

MAX_BODY_BYTES = 1_500_000
_SNAPSHOT_RE = re.compile(r"/web/(\d{14})id_/")


# --------------------------------------------------------------------- helpers
class RateLimiter:
    """Global minimum interval between calls, safe across threads."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        if start > now:
            time.sleep(start - now)


def make_session(pool: int = 32) -> requests.Session:
    session = requests.Session()
    session.headers.update(cr.HEADERS)
    adapter = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _read_capped(response: requests.Response, limit: int = MAX_BODY_BYTES) -> str:
    chunks, size = [], 0
    for chunk in response.iter_content(65536):
        chunks.append(chunk)
        size += len(chunk)
        if size >= limit:
            break
    return b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")


def _extract_once(html: str) -> tuple[dict, str]:
    """Parse once: metadata first, then strip tags and pull body text."""
    soup = BeautifulSoup(html, _PARSER)

    og = soup.find("meta", attrs={"property": "og:title"})
    title = og["content"].strip() if og and og.get("content") else None
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)

    jsonld_pub, jsonld_mod = cr._jsonld_dates(soup)
    meta = {
        "title": title,
        "publication_time": cr._meta_value(soup, cr.PUBLISHED_META_KEYS) or jsonld_pub,
        "modification_time": cr._meta_value(soup, cr.MODIFIED_META_KEYS) or jsonld_mod,
        "description": cr._meta_value(soup, cr.DESCRIPTION_META_KEYS),
    }

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"]):
        tag.decompose()
    root = soup.find("article") or soup.body or soup
    lines = (re.sub(r"\s+", " ", ln).strip() for ln in root.get_text("\n", strip=True).splitlines())
    return meta, "\n".join(ln for ln in lines if ln)


@dataclass
class _Page:
    error: str | None = None
    meta: dict | None = None
    full_text: str = ""
    archive_url: str | None = None
    capture_time: str | None = None
    from_archive: bool = False


# ------------------------------------------------------------------- retriever
class FastControlledWebRetriever(ControlledWebRetriever):
    def __init__(
        self,
        *,
        max_candidates: int = 8,
        fetch_workers: int = 6,
        query_budget_s: float = 45.0,
        archive_min_interval: float = 0.4,
        passage_chars: int = 1200,
        enforce_cutoff: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        # False: no archive/publication/modification time rules. Pages are
        # fetched live (archive only as a fallback for dead/blocked pages).
        self.enforce_cutoff = enforce_cutoff
        self.max_candidates = max_candidates
        self.passage_chars = passage_chars
        self.fetch_workers = fetch_workers
        self.query_budget_s = query_budget_s
        self.session = make_session()
        self._archive_limiter = RateLimiter(archive_min_interval)
        self._pages: dict[tuple[str, str], _Page] = {}
        self._save_lock = threading.Lock()

        # Allow audit writes from worker threads; WAL makes commits cheap.
        self.audit_store.conn.close()
        self.audit_store.conn = sqlite3.connect(self.audit_store.path, check_same_thread=False)
        self.audit_store.conn.execute("PRAGMA journal_mode=WAL")
        self.audit_store.conn.execute("PRAGMA synchronous=NORMAL")

    # -- audit -------------------------------------------------------------
    def _save(self, doc: RetrievedDocument) -> None:
        with self._save_lock:
            self.audit_store.save(doc)

    # -- network -----------------------------------------------------------
    def _fetch_snapshot(self, url: str, cutoff_dt: datetime):
        """Return (html, archive_url, capture_iso) or (None, None, None)."""
        stamp = cutoff_dt.strftime("%Y%m%d%H%M%S")
        needs_cdx = False
        for candidate in dict.fromkeys([url, cr._clean_url(url)]):
            self._archive_limiter.wait()
            try:
                resp = self.session.get(
                    f"https://web.archive.org/web/{stamp}id_/{candidate}",
                    timeout=(5, cr.ARCHIVE_TIMEOUT),
                    stream=True,
                    allow_redirects=True,
                )
            except requests.RequestException:
                continue
            try:
                match = _SNAPSHOT_RE.search(resp.url)
                if resp.status_code != 200 or not match:
                    continue  # 404 = never archived; don't retry
                if "html" not in resp.headers.get("Content-Type", "").lower():
                    continue
                capture = datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
                if capture.replace(tzinfo=cutoff_dt.tzinfo) > cutoff_dt:
                    needs_cdx = True  # nearest snapshot is later; an earlier one may exist
                    continue
                return _read_capped(resp), resp.url, cr._wayback_timestamp_to_iso(match.group(1))
            finally:
                resp.close()

        if needs_cdx:
            return cr.fetch_archived_page(url, cutoff_dt)
        return None, None, None

    def _fetch_live(self, url: str) -> str:
        resp = self.session.get(url, timeout=(5, 12), stream=True)
        try:
            resp.raise_for_status()
            if "html" not in resp.headers.get("Content-Type", "").lower():
                raise ValueError("Not HTML")
            return _read_capped(resp)
        finally:
            resp.close()

    # -- per-hit work (runs in worker threads; never writes to the DB) -------
    def _load_page(self, hit: SearchHit, cutoff, cutoff_dt: datetime) -> _Page:
        key = (hit.url, str(cutoff) if self.enforce_cutoff else "live")
        cached = self._pages.get(key)
        if cached is not None:
            return cached

        page = _Page()
        html = None

        if not self.enforce_cutoff:
            # Live page first (one request, no archive.org rate limit); the
            # most recent Wayback snapshot only if the live fetch fails.
            try:
                html = self._fetch_live(hit.url)
            except Exception as exc:  # noqa: BLE001
                page.error = f"Live fetch failed: {exc}"
            if html is None:
                try:
                    html, page.archive_url, page.capture_time = self._fetch_snapshot(
                        hit.url, cutoff_dt
                    )
                except Exception as exc:  # noqa: BLE001
                    page.error = f"{page.error}; archive fallback failed: {exc}"
                if html is not None:
                    page.from_archive = True
                    page.error = None
        else:
            try:
                html, page.archive_url, page.capture_time = self._fetch_snapshot(hit.url, cutoff_dt)
            except Exception as exc:  # noqa: BLE001
                page.error = f"Archive fetch failed: {exc}"
            page.from_archive = html is not None

            if html is None:
                if not page.error:
                    page.error = "No archived HTML snapshot exists at or before cutoff."
                if self.allow_live_fallback:
                    try:
                        html = self._fetch_live(hit.url)
                        page.error = None
                    except Exception as exc:  # noqa: BLE001
                        page.error = f"Live fetch failed: {exc}"

        if html is not None:
            page.meta, page.full_text = _extract_once(html)
            if not page.full_text.strip() and not page.meta["description"]:
                page.error = "Page contains no usable text."

        self._pages[key] = page
        return page

    def _process_hit(self, hit: SearchHit, query: str, cutoff, cutoff_dt: datetime) -> RetrievedDocument:
        source_id = cr.make_source_id(hit.url)
        page = self._load_page(hit, cutoff, cutoff_dt)
        meta = page.meta or {}

        doc = RetrievedDocument(
            query=query, url=hit.url, publisher=hit.publisher, source_type=hit.source_type,
            publication_time=meta.get("publication_time"),
            modification_time=meta.get("modification_time"),
            archive_capture_time=page.capture_time,
            title=meta.get("title") or hit.title,
            extracted_passage=None,
            full_content_hash=(
                cr.content_hash(page.full_text or meta.get("description") or "") if page.meta else None
            ),
            accepted=False, acceptance_reason=None, rejection_reason=page.error,
            archive_url=page.archive_url, fetched_from_archive=page.from_archive,
            source_id=source_id, passage_id=None,
        )
        if page.error:
            return doc

        if self.enforce_cutoff:
            validation = (
                cr.validate_document_time(doc, cutoff) if page.from_archive
                else cr.validate_live_document_time(doc, cutoff)
            )
            doc.publication_time = validation.publication_time
            doc.modification_time = validation.modification_time
            doc.archive_capture_time = validation.archive_capture_time
            if not validation.accepted:
                doc.rejection_reason = validation.reason
                return doc
            acceptance_reason = validation.reason
        else:
            # Times stay on the record for the audit trail but never reject.
            acceptance_reason = "Source time not restricted (cutoff not enforced)."

        passage = cr.build_passage(
            page.full_text, query, title=meta.get("title"), description=meta.get("description"),
            max_chars=self.passage_chars,
        )
        if not passage.strip():
            doc.rejection_reason = "No query-relevant passage could be extracted."
            return doc

        doc.extracted_passage = passage
        doc.passage_id = cr.make_passage_id(source_id, passage)
        doc.accepted = True
        doc.acceptance_reason = acceptance_reason
        return doc

    # -- ranking -----------------------------------------------------------
    @staticmethod
    def _priority(hit: SearchHit, terms: set[str]) -> float:
        text = f"{hit.title} {hit.snippet or ''} {hit.url}".lower()
        overlap = sum(1 for t in terms if t in text)
        bonus = {"official_primary": 2.0, "specialized": 1.5, "independent_reporting": 1.0}.get(
            hit.source_type, 0.0
        )
        return overlap + bonus - 0.01 * hit.search_rank  # rank breaks ties

    # -- main entry --------------------------------------------------------
    def retrieve_as_of(self, *, query, cutoff, designated_source=None, top_k=cr.DEFAULT_SEARCH_K):
        if self.enforce_cutoff:
            cutoff_dt = cr._cutoff_dt(cutoff)
        else:
            # Only used to label archive fallbacks and the serper date operator.
            cutoff_dt = datetime.now(timezone.utc)
            cutoff = cutoff_dt.isoformat()
        terms = cr._query_terms(query)

        hits = cr.search_as_of(
            query, cutoff,
            k=min(max(top_k * 3, 12), 30),
            designated_source=designated_source,
            official_domains=self.official_domains,
            provider=self.search_provider,
            searxng_url=self.searxng_url,
        )

        candidates: list[SearchHit] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.url in seen:
                continue
            seen.add(hit.url)
            reason = None
            if cr.is_blocked_url(hit.url):
                reason = "Domain blocked by evidence policy."
            elif self.require_known_channel and hit.source_type == "unknown":
                reason = "Source does not map to an allowed evidence channel."
            if reason:
                self._save(RetrievedDocument(
                    query=query, url=hit.url, publisher=hit.publisher, source_type=hit.source_type,
                    publication_time=None, modification_time=None, archive_capture_time=None,
                    title=hit.title, extracted_passage=None, full_content_hash=None,
                    accepted=False, acceptance_reason=None, rejection_reason=reason,
                    archive_url=None, fetched_from_archive=False,
                    source_id=cr.make_source_id(hit.url), passage_id=None,
                ))
                continue
            candidates.append(hit)

        candidates.sort(key=lambda h: self._priority(h, terms), reverse=True)
        candidates = candidates[: self.max_candidates]
        order = {h.url: i for i, h in enumerate(candidates)}

        accepted: list[RetrievedDocument] = []
        pool = ThreadPoolExecutor(max_workers=self.fetch_workers)
        futures = [pool.submit(self._process_hit, h, query, cutoff, cutoff_dt) for h in candidates]
        try:
            for fut in as_completed(futures, timeout=self.query_budget_s):
                try:
                    doc = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[retrieval] worker error: {exc}")
                    continue
                self._save(doc)
                if doc.accepted:
                    accepted.append(doc)
                    if len(accepted) >= top_k:
                        break
        except FutureTimeout:
            print(f"[retrieval] budget of {self.query_budget_s}s hit for {query!r}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        accepted.sort(key=lambda d: order.get(d.url, 999))
        print(f"[retrieval] {len(hits)} hits -> {len(candidates)} fetched -> {len(accepted)} accepted: {query!r}")
        return accepted