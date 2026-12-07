"""
controlled_retrieval.py

Deterministic, cutoff-aware retrieval for the evidence-grounded oracle.

Core tools
----------
search_as_of(query, cutoff)
fetch_archived_page(url, cutoff)
validate_document_time(document, cutoff)

For every candidate document, store:
- query
- URL and publisher
- source type / retrieval channel
- publication time
- modification time
- archive capture time
- extracted passage
- full-content hash
- acceptance / rejection reason

Retrieval channels
------------------
1. official_primary
2. independent_reporting
3. specialized

Design goals
------------
- No unrestricted model browsing.
- Search is performed by code with an explicit time cutoff.
- Archived copies are preferred to live pages.
- Documents published/modified after the cutoff are rejected unless the
  archive capture itself proves the page existed by the cutoff and the content
  is not demonstrably post-cutoff.
- Every result is persisted for auditability.
- Downstream models receive only accepted stored passages.

Changes in this revision
------------------------
- HTTP retries with backoff (403/429/5xx, connection errors).
- Wayback CDX lookup: fixed duplicate "filter" key, empty-body handling,
  tracking-parameter-stripped URL variant.
- `before:` operator appended only for the Serper (Google) provider.
- SearXNG: multi-page results.
- retrieve_as_of searches wide and stops once `top_k` documents are ACCEPTED
  (previously only `top_k` search hits were examined in total).
- Passage building uses the archived title and meta description plus a
  boilerplate-filtered body window.
- Optional live-page fallback (off by default; weaker time guarantee; live
  documents are marked fetched_from_archive = 0 in the audit DB).

Dependencies
------------
pip install requests beautifulsoup4 python-dateutil

Search defaults to the no-key, Altra-compatible SearXNG/DuckDuckGo path.
SERPER_API_KEY is needed only when the legacy `serper` provider is selected.

The archive layer uses the Internet Archive Wayback CDX API and archived
snapshots from web.archive.org.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal, Optional
from urllib.parse import (
    parse_qs,
    parse_qsl,
    urlencode,
    urlparse,
    urlunparse,
)

import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser


# =====================================================================
# CONFIG
# =====================================================================

SERPER_API_KEY = os.getenv("SERPER_API_KEY")

SEARCH_ENDPOINT = "https://google.serper.dev/search"
WAYBACK_CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"

DEFAULT_DB = "retrieval_audit.sqlite3"

DEFAULT_TIMEOUT = 20
DEFAULT_SEARCH_K = 10
DEFAULT_PASSAGE_CHARS = 1800

ARCHIVE_TIMEOUT = 15          # seconds per archive HTTP request
ARCHIVE_RETRY_ATTEMPTS = 2    # attempts per archive HTTP request
ARCHIVE_MIN_INTERVAL = 0.7    # min seconds between archive requests (shared)
ARCHIVE_WORKERS = 3           # concurrent hit checks per query

USER_AGENT = (
    "LLMOracleResearch/1.0 "
    "(controlled retrieval for academic evaluation)"
)

HEADERS = {"User-Agent": USER_AGENT}

_POLICY_PATH = Path(__file__).resolve().parents[2] / "data/policy/domain_blocklist.json"
_POLICY = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
BLOCKED_DOMAINS = set(_POLICY["blocked_domains"])
BLOCKED_URL_SUBSTRINGS = tuple(_POLICY["blocked_url_substrings"])
ALLOWED_DOMAINS = set(_POLICY.get("allowed_domains", []))


# =====================================================================
# HTTP HELPERS
# =====================================================================

def _get_with_retry(
    url: str,
    *,
    attempts: int = 4,
    **kwargs,
) -> requests.Response:
    """GET with exponential backoff on throttling / transient failures."""
    for attempt in range(1, attempts + 1):
        try:
            # response = requests.Session()
            response = requests.get(url, **kwargs)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts:
                raise
        else:
            if response.status_code not in (403, 429, 500, 502, 503, 504):
                response.raise_for_status()
                return response
            if attempt == attempts:
                response.raise_for_status()

        time.sleep(min(30.0, 2 ** attempt) + random.random())

    raise RuntimeError("unreachable")  # pragma: no cover


_TRACKING_PARAMS = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|source$)", re.I)


def _clean_url(url: str) -> str:
    """Strip tracking parameters and fragments so archive lookups can match."""
    parts = urlparse(url)
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query)
        if not _TRACKING_PARAMS.match(key)
    ]
    return urlunparse(parts._replace(query=urlencode(query), fragment=""))


# =====================================================================
# TYPES
# =====================================================================

SourceType = Literal[
    "official_primary",
    "independent_reporting",
    "specialized",
    "unknown",
]


@dataclass
class SearchHit:
    query: str
    title: str
    url: str
    snippet: str | None
    publisher: str | None
    source_type: SourceType
    search_rank: int
    published_at: str | None = None


@dataclass
class RetrievedDocument:
    query: str
    url: str
    publisher: str | None
    source_type: SourceType

    publication_time: str | None
    modification_time: str | None
    archive_capture_time: str | None

    title: str | None
    extracted_passage: str | None
    full_content_hash: str | None

    accepted: bool
    acceptance_reason: str | None
    rejection_reason: str | None

    archive_url: str | None
    fetched_from_archive: bool

    source_id: str
    passage_id: str | None

    full_text: str | None = None


@dataclass
class TimeValidation:
    accepted: bool
    reason: str
    publication_time: str | None
    modification_time: str | None
    archive_capture_time: str | None


# =====================================================================
# TIME HELPERS
# =====================================================================

def _parse_time(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = dtparser.parse(value)
        except Exception:
            return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat()


def _cutoff_dt(cutoff: str | datetime) -> datetime:
    parsed = _parse_time(cutoff)
    if parsed is None:
        raise ValueError(f"Could not parse cutoff: {cutoff!r}")
    return parsed


# =====================================================================
# URL / SOURCE CLASSIFICATION
# =====================================================================

SPECIALIZED_DOMAINS = {
    # Sports
    "espn.com",
    "sports-reference.com",
    "basketball-reference.com",
    "baseball-reference.com",
    "pro-football-reference.com",
    "hockey-reference.com",
    "atptour.com",
    "wtatennis.com",
    "uefa.com",
    "fifa.com",
    "ncaa.com",
    "icc-cricket.com",
    "liquipedia.net",
    "hltv.org",
    "gol.gg",

    # National statistical agencies and central banks
    "insee.fr",
    "scb.se",
    "destatis.de",
    "bok.or.kr",

    # Finance / crypto / market data
    "sec.gov",
    "fred.stlouisfed.org",
    "finance.yahoo.com",
    "macrotrends.net",
    "companiesmarketcap.com",
    "coinmarketcap.com",
    "coingecko.com",
    "etherscan.io",
    "dune.com",
    "defillama.com",
    "glassnode.com",

    # Weather / scientific / specialized data
    "wunderground.com",
    "weather.gov",
    "noaa.gov",
    "nasa.gov",
}


INDEPENDENT_NEWS_DOMAINS = {
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "cnn.com",
    "nytimes.com",
    "washingtonpost.com",
    "theguardian.com",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "politico.com",
    "axios.com",
    "nbcnews.com",
    "cbsnews.com",
    "abcnews.go.com",
}


def _hostname(url: str) -> str:
    host = urlparse(url).hostname or ""
    host = host.lower()

    if host.startswith("www."):
        host = host[4:]

    return host


def _registered_match(host: str, domains: Iterable[str]) -> bool:
    return any(
        host == domain or host.endswith("." + domain)
        for domain in domains
    )


# Selected government suffixes adapted from the ICANN section of the Mozilla
# Public Suffix List (MPL-2.0): https://publicsuffix.org/list/public_suffix_list.dat
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, see
# https://mozilla.org/MPL/2.0/.
_FROM_PSL = """
gc.ca go.ci go.cr go.id go.jp go.ke go.kr go.th go.tj go.tz go.ug gob.ar
gob.bo gob.cl gob.cu gob.do gob.ec gob.es gob.gt gob.hn gob.mx gob.ni
gob.pa gob.pe gob.pk gob.sv gob.ve gouv.ci gouv.fr gouv.ht gouv.km
gouv.ml gouv.sn gov gov.ac gov.ae gov.af gov.al gov.ao gov.ar gov.as
gov.au gov.az gov.ba gov.bb gov.bd gov.bf gov.bh gov.bm gov.bn gov.br
gov.bs gov.bt gov.bw gov.by gov.bz gov.cd gov.cl gov.cm gov.cn gov.co
gov.cx gov.cy gov.cz gov.dm gov.do gov.dz gov.ec gov.ee gov.eg gov.et
gov.fj gov.gd gov.ge gov.gh gov.gi gov.gn gov.gr gov.gu gov.gy gov.hk
gov.ie gov.il gov.in gov.io gov.iq gov.ir gov.it gov.jo gov.kg gov.kh
gov.ki gov.km gov.kn gov.kp gov.kw gov.kz gov.la gov.lb gov.lc gov.lk
gov.lr gov.ls gov.lt gov.lv gov.ly gov.ma gov.me gov.mg gov.mk gov.ml
gov.mn gov.mo gov.mr gov.ms gov.mu gov.mv gov.mw gov.my gov.mz gov.na
gov.ng gov.nr gov.om gov.ph gov.pk gov.pl gov.pn gov.pr gov.ps gov.pt
gov.pw gov.py gov.qa gov.rs gov.rw gov.sa gov.sb gov.sc gov.sd gov.sg
gov.sh gov.sl gov.so gov.ss gov.sx gov.sy gov.tj gov.tl gov.tm gov.tn
gov.to gov.tr gov.tt gov.tw gov.ua gov.ug gov.uk gov.vc gov.ve gov.vn
gov.ws gov.ye gov.za gov.zm gov.zw govt.nz gub.uy gv.ao gv.at mil mil.ac
mil.ae mil.al mil.ar mil.az mil.ba mil.bd mil.bo mil.br mil.by mil.cl
mil.cn mil.co mil.cy mil.do mil.ec mil.eg mil.fj mil.gh mil.gt mil.hn
mil.id mil.in mil.io mil.iq mil.jo mil.kg mil.km mil.kr mil.kz mil.lv
mil.mg mil.mv mil.my mil.mz mil.ng mil.ni mil.no mil.nz mil.pe mil.ph
mil.pl mil.py mil.qa mil.rw mil.sh mil.st mil.sy mil.tj mil.tm mil.to
mil.tr mil.tt mil.tw mil.tz mil.ug mil.uy mil.vc mil.ve mil.ye mil.za
mil.zm mil.zw ממשל.ישראל צהל.ישראל ทหาร.ไทย รัฐบาล.ไทย 政府.hk 政府.香港
""".split()

# Additional government suffixes and domains not covered by the curated PSL
# subset. These entries are manually maintained and should be reviewed.
_MANUAL_SUFFIXES = """
fed.us fgov.be gouv.bj gouv.cg gouv.dj gouv.ga gouv.mc gouv.ne gouv.td
gouv.tg gov.am gov.bi gov.ck gov.cv gov.er gov.fk gov.fm gov.gm gov.hr
gov.jm gov.md gov.mm gov.mt gov.np gov.pg gov.ro gov.ru gov.scot gov.si
gov.sk gov.sm gov.sr gov.sz gov.uz gov.vu gov.wales
""".split()

_MANUAL_GOVERNMENT_DOMAINS = """
admin.ch bund.de canada.ca europa.eu government.bg government.se
kormany.hu llyw.cymru nic.in overheid.nl public.lu regeringen.dk
regeringen.se regjeringen.no rijksoverheid.nl valtioneuvosto.fi
""".split()

_US_STATES = """
al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms
mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy
""".split()


def _normalize_hostname(host: str) -> str:
    """Normalize a hostname, including internationalized domain names."""
    try:
        return host.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError:
        return ""


_GOVERNMENT_SUFFIXES = frozenset(
    _normalize_hostname(suffix)
    for suffix in (
        _FROM_PSL
        + _MANUAL_SUFFIXES
        + _MANUAL_GOVERNMENT_DOMAINS
        + [f"state.{code}.us" for code in _US_STATES]
    )
)


def _is_government_host(host: str) -> bool:
    """Return True for a host equal to or beneath a curated government suffix."""
    labels = _normalize_hostname(host).split(".")
    return any(
        ".".join(labels[index:]) in _GOVERNMENT_SUFFIXES
        for index in range(len(labels))
    )


def is_blocked_url(url: str) -> bool:
    host = _hostname(url)
    if _registered_match(host, ALLOWED_DOMAINS):
        return False
    return _registered_match(host, BLOCKED_DOMAINS) or any(
        token in url.lower() for token in BLOCKED_URL_SUBSTRINGS
    )


def classify_source(
    url: str,
    *,
    designated_source: str | None = None,
    official_domains: Iterable[str] | None = None,
) -> SourceType:
    """
    Deterministic channel classification.

    Curated government suffixes are official primary sources. Non-government
    specialist institutions are classified through the explicit registry.
    Explicit market-designated domains take precedence over these suffixes.

    The caller can supply official_domains for a market, e.g.
        ["strategy.com", "michael.com"]
    """
    host = _hostname(url)

    official = set(official_domains or [])

    if designated_source:
        designated_host = _hostname(designated_source)

        if designated_host:
            official.add(designated_host)

        # Also handle a plain domain/source string.
        text = designated_source.lower()
        for token in re.findall(r"[a-z0-9.-]+\.[a-z]{2,}", text):
            official.add(token.lower())

    if _registered_match(host, official):
        return "official_primary"

    if _is_government_host(host):
        return "official_primary"

    if _registered_match(host, SPECIALIZED_DOMAINS):
        return "specialized"

    if _registered_match(host, INDEPENDENT_NEWS_DOMAINS):
        return "independent_reporting"

    return "unknown"


# =====================================================================
# SEARCH-AS-OF
# =====================================================================

def search_as_of(
    query: str,
    cutoff: str | datetime,
    *,
    k: int = DEFAULT_SEARCH_K,
    designated_source: str | None = None,
    official_domains: Iterable[str] | None = None,
    provider: str = "altra_compatible",
    searxng_url: str | None = None,
    exa_api_key: str | None = None,
) -> list[SearchHit]:
    """
    Deterministic search constrained to documents indexed before cutoff.

    The default follows altra/web-search's documented backend strategy:
    SearXNG when configured, otherwise a no-key DuckDuckGo HTML search. Serper
    remains available as an explicit legacy provider.

    The `before:` operator is only appended for Serper (Google-backed). Other
    backends treat it as a literal keyword, which can hurt ranking. Exa also
    receives its endPublishedDate filter, but all results still pass the
    independent Wayback capture and metadata checks below.

    This search step is only candidate generation. A candidate is NOT
    accepted merely because it appeared in search. Every hit must still pass
    fetch_archived_page() and validate_document_time().
    """
    cutoff_dt = _cutoff_dt(cutoff)
    before_date = cutoff_dt.date().isoformat()
    controlled_query = (
        f"{query} before:{before_date}" if provider == "serper" else query
    )

    if provider == "serper":
        if not SERPER_API_KEY:
            raise RuntimeError("SERPER_API_KEY is required for provider='serper'")
        response = requests.post(
            SEARCH_ENDPOINT,
            headers={**HEADERS, "X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": controlled_query, "num": int(k)}, timeout=DEFAULT_TIMEOUT,
        )
        response.raise_for_status()
        raw_results = [
            {"url": item.get("link"), "title": item.get("title", ""), "snippet": item.get("snippet")}
            for item in response.json().get("organic", [])
        ]
    elif provider == "altra_compatible":
        raw_results = _altra_compatible_search(controlled_query, k=k, searxng_url=searxng_url)
    elif provider == "exa":
        api_key = exa_api_key or os.getenv("EXA_API_KEY")
        if not api_key:
            raise RuntimeError("EXA_API_KEY is required for provider='exa'")
        body = {
            "query": query,
            "numResults": int(k),
            "endPublishedDate": cutoff_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "excludeDomains": sorted(BLOCKED_DOMAINS),
        }
        include_domains: set[str] = set()
        if designated_source:
            designated_host = _hostname(designated_source)
            if designated_host:
                include_domains.add(designated_host)
            include_domains.update(
                token.lower()
                for token in re.findall(
                    r"[a-z0-9.-]+\.[a-z]{2,}", designated_source.lower()
                )
            )
        if include_domains:
            body["includeDomains"] = sorted(include_domains)
            body.pop("excludeDomains", None)
        response = requests.post(
            "https://api.exa.ai/search",
            headers={"x-api-key": api_key, "Content-Type": "application/json"},
            json=body,
            timeout=60,
        )
        response.raise_for_status()
        raw_results = [
            {
                "url": item.get("url"),
                "title": item.get("title", ""),
                "published_at": item.get("publishedDate"),
            }
            for item in response.json().get("results", [])
        ]
    else:
        raise ValueError(f"Unknown search provider: {provider}")

    hits: list[SearchHit] = []
    for rank, item in enumerate(raw_results[:k], start=1):
        url = item.get("url")

        if not url:
            continue

        publisher = _hostname(url) or None

        hits.append(
            SearchHit(
                query=query,
                title=item.get("title", ""),
                url=url,
                snippet=item.get("snippet"),
                publisher=publisher,
                source_type=classify_source(
                    url,
                    designated_source=designated_source,
                    official_domains=official_domains,
                ),
                search_rank=rank,
                published_at=item.get("published_at"),
            )
        )

    return hits


def _altra_compatible_search(query: str, *, k: int, searxng_url: str | None) -> list[dict]:
    """Use the backend order documented by altra/web-search.

    Altra is an LM Studio UI plugin and does not expose its tools through the
    OpenAI-compatible model endpoint. This adapter preserves its no-key search
    approach for programmatic DSPy runs: configured SearXNG first, then DDG.
    """
    if searxng_url:
        rows: list[dict] = []
        page = 1
        while len(rows) < k and page <= 2:
            if page > 1:
                time.sleep(0.1)
            response = _get_with_retry(
                f"{searxng_url.rstrip('/')}/search",
                params={
                    "q": query,
                    "format": "json",
                    "language": "en-US",
                    "pageno": page,
                },
                headers=HEADERS,
                timeout=DEFAULT_TIMEOUT,
            )
            results = response.json().get("results", [])
       
            if not results:
                if page == 1:
                    print(
                        f"[searxng] 0 results for {query!r}; "
                        f"unresponsive_engines={response.json().get('unresponsive_engines')}"
                    )
                    
                break
            rows.extend(
                {
                    "url": row.get("url"),
                    "title": row.get("title", ""),
                    "snippet": row.get("content"),
                }
                for row in results
            )
            page += 1
        return rows[:k]

    response = _get_with_retry(
        "https://html.duckduckgo.com/html/",
        params={"q": query}, headers=HEADERS, timeout=DEFAULT_TIMEOUT,
    )
    soup = BeautifulSoup(response.text, "html.parser")
    results: list[dict] = []
    for result in soup.select(".result"):
        anchor = result.select_one("a.result__a")
        if anchor is None:
            continue
        url = anchor.get("href", "")
        parsed = urlparse(url)
        if "duckduckgo.com" in (parsed.hostname or ""):
            url = parse_qs(parsed.query).get("uddg", [url])[0]
        snippet = result.select_one(".result__snippet")
        results.append({
            "url": url,
            "title": anchor.get_text(" ", strip=True),
            "snippet": snippet.get_text(" ", strip=True) if snippet else None,
        })
        if len(results) >= k:
            break
    return results


# =====================================================================
# WAYBACK ARCHIVE
# =====================================================================

def _wayback_timestamp_to_iso(timestamp: str) -> str:
    # YYYYMMDDhhmmss
    dt = datetime.strptime(timestamp, "%Y%m%d%H%M%S").replace(
        tzinfo=timezone.utc
    )
    return dt.isoformat()


def fetch_archived_page(
    url: str,
    cutoff: str | datetime,
) -> tuple[str | None, str | None, str | None]:
    """
    Fetch the latest Wayback snapshot at or before cutoff.

    Returns:
        (html, archive_url, capture_time_iso)

    If no archived snapshot exists by the cutoff:
        (None, None, None)

    Tries the URL as given, then a tracking-parameter-stripped variant.
    """
    cutoff_dt = _cutoff_dt(cutoff)
    to_timestamp = cutoff_dt.strftime("%Y%m%d%H%M%S")

    candidates = [url]
    cleaned = _clean_url(url)
    if cleaned != url:
        candidates.append(cleaned)

    for candidate in candidates:
        params = {
            "url": candidate,
            "output": "json",
            # A list is sent as repeated "filter" params; a dict with a
            # duplicated key would silently keep only the last one.
            "filter": ["statuscode:200", "mimetype:text/html"],
            "to": to_timestamp,
            "limit": "1",
            "fl": "timestamp,original,statuscode,mimetype,digest",
            "collapse": "digest",
            "sort": "reverse",
        }

        response = _get_with_retry(
            WAYBACK_CDX_ENDPOINT,
            params=params,
            headers=HEADERS,
            timeout=DEFAULT_TIMEOUT,
            attempts=2,
        )

        # No matches comes back as an empty body, not "[]".
        rows = response.json() if response.text.strip() else []

        if len(rows) <= 1:
            continue

        # Row 0 is header.
        timestamp = rows[1][0]
        original_url = rows[1][1]

        archive_url = (
            f"https://web.archive.org/web/{timestamp}id_/{original_url}"
        )

        page = _get_with_retry(
            archive_url,
            headers=HEADERS,
            timeout=DEFAULT_TIMEOUT,
            attempts=2,
        )

        return (
            page.text,
            archive_url,
            _wayback_timestamp_to_iso(timestamp),
        )

    return None, None, None


# =====================================================================
# LIVE-PAGE FALLBACK (OPTIONAL, WEAKER TIME GUARANTEE)
# =====================================================================

def fetch_live_page(url: str) -> str:
    response = _get_with_retry(url, headers=HEADERS, timeout=DEFAULT_TIMEOUT)
    content_type = response.headers.get("Content-Type", "")
    if "html" not in content_type.lower():
        raise ValueError(f"Not HTML: {content_type}")
    return response.text


# =====================================================================
# DOCUMENT PARSING
# =====================================================================

PUBLISHED_META_KEYS = [
    ("property", "article:published_time"),
    ("name", "article:published_time"),
    ("name", "date"),
    ("name", "datePublished"),
    ("itemprop", "datePublished"),
]

MODIFIED_META_KEYS = [
    ("property", "article:modified_time"),
    ("name", "article:modified_time"),
    ("name", "last-modified"),
    ("name", "dateModified"),
    ("itemprop", "dateModified"),
]

DESCRIPTION_META_KEYS = [
    ("property", "og:description"),
    ("name", "description"),
    ("name", "twitter:description"),
]


def _meta_value(
    soup: BeautifulSoup,
    candidates: list[tuple[str, str]],
) -> str | None:
    for attr, value in candidates:
        node = soup.find("meta", attrs={attr: value})

        if node:
            content = node.get("content")
            if content:
                return content.strip()

    return None


def _jsonld_dates(
    soup: BeautifulSoup,
) -> tuple[str | None, str | None]:
    publication = None
    modification = None

    for script in soup.find_all(
        "script",
        attrs={"type": "application/ld+json"},
    ):
        text = script.string or script.get_text()

        if not text.strip():
            continue

        try:
            payload = json.loads(text)
        except Exception:
            continue

        stack = payload if isinstance(payload, list) else [payload]

        while stack:
            obj = stack.pop()

            if isinstance(obj, list):
                stack.extend(obj)
                continue

            if not isinstance(obj, dict):
                continue

            publication = publication or obj.get("datePublished")
            modification = modification or obj.get("dateModified")

            graph = obj.get("@graph")
            if isinstance(graph, list):
                stack.extend(graph)

    return publication, modification


def extract_document_metadata(
    html: str,
) -> dict[str, str | None]:
    soup = BeautifulSoup(html, "html.parser")

    title = None

    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()

    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)

    publication = _meta_value(soup, PUBLISHED_META_KEYS)
    modification = _meta_value(soup, MODIFIED_META_KEYS)

    jsonld_pub, jsonld_mod = _jsonld_dates(soup)

    publication = publication or jsonld_pub
    modification = modification or jsonld_mod

    description = _meta_value(soup, DESCRIPTION_META_KEYS)

    return {
        "title": title,
        "publication_time": publication,
        "modification_time": modification,
        "description": description,
    }


def extract_full_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "svg",
            "nav",
            "footer",
            "header",
            "form",
            "aside",
        ]
    ):
        tag.decompose()

    article = soup.find("article")
    root = article if article else soup.body or soup

    text = root.get_text("\n", strip=True)

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
    ]

    lines = [line for line in lines if line]

    return "\n".join(lines)


def content_hash(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# =====================================================================
# TIME VALIDATION
# =====================================================================

def validate_document_time(
    document: RetrievedDocument,
    cutoff: str | datetime,
) -> TimeValidation:
    """
    Reject documents that cannot be shown to have existed by the cutoff.

    Deterministic rules:
    1. Archive capture MUST exist and be <= cutoff.
    2. If publication_time is parseable and > cutoff -> reject.
    3. If modification_time is parseable and > cutoff -> reject.
    4. Otherwise accept.

    Why require an archive capture?
    --------------------------------
    It provides an external timestamp proving the retrieved representation
    existed no later than the requested cutoff. This is stricter than relying
    only on HTML metadata.
    """
    cutoff_dt = _cutoff_dt(cutoff)

    pub_dt = _parse_time(document.publication_time)
    mod_dt = _parse_time(document.modification_time)
    capture_dt = _parse_time(document.archive_capture_time)

    if capture_dt is None:
        return TimeValidation(
            accepted=False,
            reason="No archive capture exists at or before cutoff.",
            publication_time=_iso(pub_dt),
            modification_time=_iso(mod_dt),
            archive_capture_time=None,
        )

    if capture_dt > cutoff_dt:
        return TimeValidation(
            accepted=False,
            reason="Archive capture occurs after cutoff.",
            publication_time=_iso(pub_dt),
            modification_time=_iso(mod_dt),
            archive_capture_time=_iso(capture_dt),
        )

    if pub_dt and pub_dt > cutoff_dt:
        return TimeValidation(
            accepted=False,
            reason="Publication time occurs after cutoff.",
            publication_time=_iso(pub_dt),
            modification_time=_iso(mod_dt),
            archive_capture_time=_iso(capture_dt),
        )

    if mod_dt and mod_dt > cutoff_dt:
        return TimeValidation(
            accepted=False,
            reason="Modification time occurs after cutoff.",
            publication_time=_iso(pub_dt),
            modification_time=_iso(mod_dt),
            archive_capture_time=_iso(capture_dt),
        )

    return TimeValidation(
        accepted=True,
        reason="Archived document existed at or before cutoff.",
        publication_time=_iso(pub_dt),
        modification_time=_iso(mod_dt),
        archive_capture_time=_iso(capture_dt),
    )


def validate_live_document_time(
    document: RetrievedDocument,
    cutoff: str | datetime,
) -> TimeValidation:
    """Weaker rule for pages with no archive snapshot.

    The page itself must state a publication date at or before the cutoff.
    A live page can carry post-cutoff edits that its metadata does not show,
    so results using this path should be reported separately.
    """
    cutoff_dt = _cutoff_dt(cutoff)
    pub_dt = _parse_time(document.publication_time)
    mod_dt = _parse_time(document.modification_time)

    def result(ok: bool, reason: str) -> TimeValidation:
        return TimeValidation(
            accepted=ok,
            reason=reason,
            publication_time=_iso(pub_dt),
            modification_time=_iso(mod_dt),
            archive_capture_time=None,
        )

    if pub_dt is None:
        return result(False, "Live page has no verifiable publication date.")
    if pub_dt > cutoff_dt:
        return result(False, "Publication time occurs after cutoff.")
    if mod_dt and mod_dt > cutoff_dt:
        return result(False, "Modification time occurs after cutoff.")
    return result(
        True,
        "Live page: stated publication date at or before cutoff "
        "(content not independently time-stamped).",
    )


# =====================================================================
# PASSAGE EXTRACTION
# =====================================================================

def _query_terms(query: str) -> set[str]:
    stop = {
        "the", "a", "an", "and", "or", "of", "in", "on", "for",
        "to", "at", "by", "with", "from", "is", "was", "will",
        "did", "does", "what", "who", "when", "where", "how",
    }

    return {
        token
        for token in re.findall(r"[a-z0-9]+", query.lower())
        if len(token) > 2 and token not in stop
    }


_BOILERPLATE = re.compile(
    r"skip to (main )?content|ad ?block|cookie|subscribe|sign (in|up)|"
    r"log ?in|enable javascript|^loading\b",
    re.I,
)


def extract_passage(
    full_text: str,
    query: str,
    *,
    max_chars: int = DEFAULT_PASSAGE_CHARS,
) -> str:
    """
    Deterministic lexical passage extraction.

    Scores paragraphs by overlap with query terms, ignoring short boilerplate
    fragments and penalizing very short lines, and returns the best local
    evidence window. This avoids asking an LLM to decide what to retrieve.
    Returns "" when no paragraph shares any query term.
    """
    paragraphs = [
        p.strip()
        for p in re.split(r"\n+", full_text)
        if p.strip() and not (len(p) < 200 and _BOILERPLATE.search(p))
    ]

    if not paragraphs:
        return ""

    terms = _query_terms(query)

    scored: list[tuple[float, int, str]] = []

    for index, paragraph in enumerate(paragraphs):
        lower = paragraph.lower()

        score = float(sum(1 for term in terms if term in lower))

        if len(paragraph) < 40:
            score -= 1.0  # nav labels, bylines, table fragments

        if score > 0 and re.search(r"\d", paragraph):
            score += 0.5  # scores, dates, prices

        scored.append((score, index, paragraph))

    scored.sort(
        key=lambda item: (item[0], len(item[2])),
        reverse=True,
    )

    best_score, best_index, _ = scored[0]

    if best_score <= 0:
        return ""

    # Build a small local window around the best paragraph.
    window = paragraphs[max(0, best_index - 1): best_index + 2]

    return "\n".join(window)[:max_chars].rstrip()


def build_passage(
    full_text: str,
    query: str,
    *,
    title: str | None,
    description: str | None,
    max_chars: int = DEFAULT_PASSAGE_CHARS,
) -> str:
    """Archived title + meta description + best body window (deduplicated).

    All three parts come from the archived (cutoff-validated) HTML, never from
    the search engine's live snippet.
    """
    parts: list[str] = []

    for piece in (
        title,
        description,
        extract_passage(full_text, query, max_chars=max_chars),
    ):
        piece = (piece or "").strip()
        if piece and not any(piece in existing for existing in parts):
            parts.append(piece)

    return "\n".join(parts)[: max_chars + 600]


# =====================================================================
# STABLE IDS
# =====================================================================

def make_source_id(url: str) -> str:
    digest = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:16]

    return f"src_{digest}"


def make_passage_id(
    source_id: str,
    passage: str,
) -> str:
    digest = hashlib.sha256(
        (source_id + "\n" + passage).encode("utf-8")
    ).hexdigest()[:16]

    return f"psg_{digest}"


# =====================================================================
# AUDIT STORE
# =====================================================================

class RetrievalAuditStore:
    def __init__(self, path: str = DEFAULT_DB) -> None:
        self.path = path
        self.conn = sqlite3.connect(path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS retrieval_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                url TEXT NOT NULL,
                publisher TEXT,
                source_type TEXT NOT NULL,
                publication_time TEXT,
                modification_time TEXT,
                archive_capture_time TEXT,
                archive_url TEXT,
                fetched_from_archive INTEGER NOT NULL,
                title TEXT,
                extracted_passage TEXT,
                full_content_hash TEXT,
                accepted INTEGER NOT NULL,
                acceptance_reason TEXT,
                rejection_reason TEXT,
                source_id TEXT NOT NULL,
                passage_id TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def save(self, document: RetrievedDocument) -> None:
        self.conn.execute(
            """
            INSERT INTO retrieval_documents (
                query,
                url,
                publisher,
                source_type,
                publication_time,
                modification_time,
                archive_capture_time,
                archive_url,
                fetched_from_archive,
                title,
                extracted_passage,
                full_content_hash,
                accepted,
                acceptance_reason,
                rejection_reason,
                source_id,
                passage_id,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document.query,
                document.url,
                document.publisher,
                document.source_type,
                document.publication_time,
                document.modification_time,
                document.archive_capture_time,
                document.archive_url,
                int(document.fetched_from_archive),
                document.title,
                document.extracted_passage,
                document.full_content_hash,
                int(document.accepted),
                document.acceptance_reason,
                document.rejection_reason,
                document.source_id,
                document.passage_id,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


# =====================================================================
# FULL CONTROLLED RETRIEVAL
# =====================================================================

class ControlledWebRetriever:
    """
    Complete deterministic retrieval adapter.

    Compatible with evidence_grounded_oracle.py:

        retriever.retrieve(
            query=...,
            designated_source=...,
            start_time=...,
            deadline=...,
            timezone=...,
            evidence_cutoff=...,
            top_k=...
        )

    The three evidence channels are enforced by deterministic source
    classification, not selected by an LLM.

    allow_live_fallback:
        When True, pages with no archive snapshot at or before the cutoff may
        still be accepted if the live page states a publication date at or
        before the cutoff. This is a weaker time guarantee than archive
        validation; such documents are stored with fetched_from_archive = 0.
        Off by default.
    """

    def __init__(
        self,
        *,
        audit_db: str = DEFAULT_DB,
        official_domains: Iterable[str] | None = None,
        require_known_channel: bool = False,
        search_provider: str = "altra_compatible",
        searxng_url: str | None = None,
        exa_api_key: str | None = None,
        allow_live_fallback: bool = False,
    ) -> None:
        self.audit_store = RetrievalAuditStore(audit_db)
        self.official_domains = list(official_domains or [])
        self.require_known_channel = require_known_channel
        self.search_provider = search_provider
        self.searxng_url = searxng_url
        self.exa_api_key = exa_api_key
        self.allow_live_fallback = allow_live_fallback

    def retrieve(
        self,
        *,
        query: str,
        designated_source: str | None,
        start_time: str | None,
        deadline: str | None,
        timezone: str | None,
        evidence_cutoff: str,
        top_k: int,
    ):
        """
        Return accepted RetrievedPassage objects.

        The caller supplies the frozen market evidence cutoff explicitly. An
        LLM-parsed rule deadline is never allowed to widen that boundary.
        """
        docs = self.retrieve_as_of(
            query=query,
            cutoff=evidence_cutoff,
            designated_source=designated_source,
            top_k=top_k,
        )

        # Local import prevents a hard dependency cycle.
        try:
            from polymarket_oracle.evidence_grounded_oracle import RetrievedPassage
        except ImportError:
            # Minimal compatible local fallback for standalone use.
            @dataclass(frozen=True)
            class RetrievedPassage:  # type: ignore
                source_id: str
                passage_id: str
                text: str
                title: str | None = None
                url: str | None = None
                published_at: str | None = None
                retrieved_at: str | None = None
                source_type: str | None = None
                archive_url: str | None = None

        return [
            RetrievedPassage(
                source_id=doc.source_id,
                passage_id=doc.passage_id,
                text=doc.extracted_passage or "",
                title=doc.title,
                # Keep publisher identity separate from the archived copy:
                # classifiers and multi-host checks must use the real host.
                url=doc.url,
                published_at=doc.publication_time,
                retrieved_at=doc.archive_capture_time,
                source_type=doc.source_type,
                archive_url=doc.archive_url,
            )
            for doc in docs
            if doc.accepted and doc.passage_id
        ]

    def _rejected(
        self,
        hit: SearchHit,
        query: str,
        source_id: str,
        reason: str,
        **fields,
    ) -> RetrievedDocument:
        """Persist a rejected candidate and return it."""
        doc = RetrievedDocument(
            query=query,
            url=hit.url,
            publisher=hit.publisher,
            source_type=hit.source_type,
            publication_time=None,
            modification_time=None,
            archive_capture_time=None,
            title=hit.title,
            extracted_passage=None,
            full_content_hash=None,
            accepted=False,
            acceptance_reason=None,
            rejection_reason=reason,
            archive_url=None,
            fetched_from_archive=False,
            source_id=source_id,
            passage_id=None,
            full_text=None,
        )
        for key, value in fields.items():
            setattr(doc, key, value)

        self.audit_store.save(doc)
        return doc

    def _hit_priority(hit: SearchHit, terms: set[str]) -> tuple[int, float]:
        text = f"{hit.title} {hit.snippet or ''} {hit.url}".lower()
        overlap = sum(1 for t in terms if t in text)
        bonus = {"official_primary": 2.0, "specialized": 1.5,
                "independent_reporting": 1.0}.get(hit.source_type, 0.0)
        return overlap, overlap + bonus

    def retrieve_as_of(
        self,
        *,
        query: str,
        cutoff: str | datetime,
        designated_source: str | None = None,
        top_k: int = DEFAULT_SEARCH_K,
    ) -> list[RetrievedDocument]:

        time.sleep(0.1)
        # Search wide, then stop once top_k documents are ACCEPTED. Examining
        # only top_k search hits starves queries whose top results have no
        # archive snapshot.

        terms = _query_terms(query)


        search_k = min(max(top_k * 4, 20), 40)

        hits = search_as_of(
            query,
            cutoff,
            k=search_k,
            designated_source=designated_source,
            official_domains=self.official_domains,
            provider=self.search_provider,
            searxng_url=self.searxng_url,
            exa_api_key=self.exa_api_key,
        )

        print(f"[Log]: {len(hits)} sources found")

        accepted: list[RetrievedDocument] = []
        seen_urls: set[str] = set()
        rejection_counts: Counter[str] = Counter()
        duplicate_urls = 0
        examined = 0

        def reject_candidate(hit, query, source_id, reason, **fields):
            document = self._rejected(hit, query, source_id, reason, **fields)
            rejection_counts[reason] += 1
            return document

        for hit in hits:
            if len(accepted) >= top_k:
                break
            examined += 1

            if hit.url in seen_urls:
                duplicate_urls += 1
                continue
            seen_urls.add(hit.url)

            source_id = make_source_id(hit.url)

            if is_blocked_url(hit.url):
                reject_candidate(
                    hit, query, source_id,
                    "Domain blocked by evidence policy.",
                )
                continue

            # Optional strict mode: only allow the three defined channels.
            if self.require_known_channel and hit.source_type == "unknown":
                reject_candidate(
                    hit, query, source_id,
                    "Source does not map to an allowed evidence channel.",
                )
                continue

            html = archive_url = capture_time = None

            try:
                html, archive_url, capture_time = fetch_archived_page(
                    hit.url,
                    cutoff,
                )
            except Exception as exc:
                if not self.allow_live_fallback:
                    reject_candidate(
                        hit, query, source_id,
                        f"Archive fetch failed: {exc}",
                    )
                    continue

            from_archive = html is not None

            if html is None:
                if not self.allow_live_fallback:
                    reject_candidate(
                        hit, query, source_id,
                        "No archived HTML snapshot exists at or before cutoff.",
                    )
                    continue

                try:
                    html = fetch_live_page(hit.url)
                except Exception as exc:
                    reject_candidate(
                        hit, query, source_id,
                        f"Live fetch failed: {exc}",
                    )
                    continue

            metadata = extract_document_metadata(html)
            full_text = extract_full_text(html)

            shared = dict(
                publication_time=metadata["publication_time"] or hit.published_at,
                modification_time=metadata["modification_time"],
                archive_capture_time=capture_time,
                title=metadata["title"] or hit.title,
                archive_url=archive_url,
                fetched_from_archive=from_archive,
            )

            # JS-rendered pages may have no body text but a useful description.
            if not full_text.strip() and not metadata["description"]:
                reject_candidate(
                    hit, query, source_id,
                    "Page contains no usable text.",
                    **shared,
                )
                continue

            doc = RetrievedDocument(
                query=query,
                url=hit.url,
                publisher=hit.publisher,
                source_type=hit.source_type,
                extracted_passage=None,
                full_content_hash=content_hash(
                    full_text or metadata["description"] or ""
                ),
                accepted=False,
                acceptance_reason=None,
                rejection_reason=None,
                source_id=source_id,
                passage_id=None,
                full_text=full_text,
                **shared,
            )

            validation = (
                validate_document_time(doc, cutoff)
                if from_archive
                else validate_live_document_time(doc, cutoff)
            )

            doc.publication_time = validation.publication_time
            doc.modification_time = validation.modification_time
            doc.archive_capture_time = validation.archive_capture_time

            if not validation.accepted:
                doc.rejection_reason = validation.reason
                self.audit_store.save(doc)
                rejection_counts[validation.reason] += 1
                continue

            passage = build_passage(
                full_text,
                query,
                title=metadata["title"],
                description=metadata["description"],
            )

            if not passage.strip():
                doc.rejection_reason = (
                    "No query-relevant passage could be extracted."
                )
                self.audit_store.save(doc)
                rejection_counts[doc.rejection_reason] += 1
                continue

            doc.extracted_passage = passage
            doc.passage_id = make_passage_id(
                source_id,
                passage,
            )
            doc.accepted = True
            doc.acceptance_reason = validation.reason

            self.audit_store.save(doc)
            accepted.append(doc)

        rejected_count = sum(rejection_counts.values())
        unexamined = max(0, len(hits) - examined)
        print(
            f"[retrieval] examined={examined}/{len(hits)} accepted={len(accepted)} "
            f"rejected={rejected_count} duplicate_urls={duplicate_urls} "
            f"not_examined={unexamined}",
            flush=True,
        )
        for reason, count in rejection_counts.most_common(6):
            print(f"[retrieval] discarded {count}: {reason[:180]}", flush=True)

        return accepted


# =====================================================================
# THREE-CHANNEL RETRIEVAL HELPER
# =====================================================================

def retrieve_three_channels(
    retriever: ControlledWebRetriever,
    *,
    query: str,
    cutoff: str | datetime,
    designated_source: str | None = None,
    per_channel: int = 3,
    search_k: int = 20,
) -> dict[str, list[RetrievedDocument]]:
    """
    Retrieve a balanced evidence set across:

        official_primary
        independent_reporting
        specialized

    Search itself is run once, then accepted documents are deterministically
    grouped by channel. Unknown sources are not returned here, though they
    remain logged in the audit database if processed by the retriever.
    """

    docs = retriever.retrieve_as_of(
        query=query,
        cutoff=cutoff,
        designated_source=designated_source,
        top_k=search_k,
    )

    grouped: dict[str, list[RetrievedDocument]] = {
        "official_primary": [],
        "independent_reporting": [],
        "specialized": [],
    }

    for doc in docs:
        if doc.source_type not in grouped:
            continue

        if len(grouped[doc.source_type]) >= per_channel:
            continue

        grouped[doc.source_type].append(doc)

    return grouped


# =====================================================================
# SIMPLE CLI DEMO
# =====================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run deterministic cutoff-aware retrieval."
    )

    parser.add_argument("query")
    parser.add_argument(
        "--cutoff",
        required=True,
        help="ISO timestamp/date defining the evidence cutoff.",
    )
    parser.add_argument(
        "--designated-source",
        default=None,
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB,
    )
    parser.add_argument(
        "--searxng-url",
        default=None,
    )
    parser.add_argument(
        "--allow-live-fallback",
        action="store_true",
        help="Accept un-archived pages with a stated pre-cutoff date.",
    )

    args = parser.parse_args()

    retriever = ControlledWebRetriever(
        audit_db=args.db,
        searxng_url=args.searxng_url,
        allow_live_fallback=args.allow_live_fallback,
    )

    result = retrieve_three_channels(
        retriever,
        query=args.query,
        cutoff=args.cutoff,
        designated_source=args.designated_source,
    )

    printable = {
        channel: [
            {
                "source_id": doc.source_id,
                "passage_id": doc.passage_id,
                "url": doc.url,
                "archive_url": doc.archive_url,
                "publisher": doc.publisher,
                "publication_time": doc.publication_time,
                "modification_time": doc.modification_time,
                "archive_capture_time": doc.archive_capture_time,
                "passage": doc.extracted_passage,
                "hash": doc.full_content_hash,
                "accepted": doc.accepted,
                "acceptance_reason": doc.acceptance_reason,
                "rejection_reason": doc.rejection_reason,
            }
            for doc in docs
        ]
        for channel, docs in result.items()
    }

    print(
        json.dumps(
            printable,
            indent=2,
            ensure_ascii=False,
        )
    )
