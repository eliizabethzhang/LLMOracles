#!/usr/bin/env python3
"""Stage-by-stage retrieval diagnosis for a single query.

Usage:
    python diagnose_retrieval.py "<query>" "<evidence cutoff, ISO date/time>"

Example:
    python diagnose_retrieval.py \
      "Old Dominion Louisiana basketball final score February 16 2025" \
      "2026-02-18"
"""

from __future__ import annotations

import collections
import sys

import requests

import polymarket_oracle.controlled_retrieval as cr
from polymarket_oracle.config import load_search_config


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)

    print(f"[args] argv={sys.argv!r}")
    query, cutoff = sys.argv[1], sys.argv[2]
    cfg = load_search_config()
    cr.SERPER_API_KEY = cfg.serper_api_key or None

    print(
        f"provider={cfg.provider!r} searxng_url={cfg.searxng_url!r} "
        f"serper_key_set={bool(cfg.serper_api_key)}"
    )

    # ------------------------------------------------------------------
    # Stage 1: raw SearXNG response (bypasses the retriever entirely)
    # ------------------------------------------------------------------
    if cfg.searxng_url:
        try:
            response = requests.get(
                f"{cfg.searxng_url}/search",
                params={"q": query, "format": "json"},
                headers=cr.HEADERS,
                timeout=30,
            )
            print(f"[searxng] HTTP {response.status_code}")
            if response.ok:
                data = response.json()
                print(f"[searxng] query echoed: {data.get('query')!r}")
                for r in data.get("results", [])[:10]:
                    print(f"          {r.get('engine')}: {r.get('title')!r}")
                print(f"[searxng] results={len(data.get('results', []))}")
                print(f"[searxng] unresponsive_engines={data.get('unresponsive_engines')}")
            else:
                print(f"[searxng] body starts: {response.text[:200]!r}")
        except Exception as exc:
            print(f"[searxng] request failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Stage 2: search_as_of (what the retriever actually receives)
    # ------------------------------------------------------------------
    try:
        hits = cr.search_as_of(
            query,
            cutoff,
            k=20,
            provider=cfg.provider,
            searxng_url=cfg.searxng_url or None,
        )
    except Exception as exc:
        raise SystemExit(f"[search_as_of] FAILED: {type(exc).__name__}: {exc}")

    print(f"[search_as_of] hits={len(hits)}")

    # ------------------------------------------------------------------
    # Stage 3: policy block + archive lookup per hit
    # ------------------------------------------------------------------
    tally: collections.Counter[str] = collections.Counter()

    for hit in hits:
        if cr.is_blocked_url(hit.url):
            tally["blocked_by_policy"] += 1
            print(f"BLOCKED     {hit.url}")
            continue

        try:
            html, _archive_url, captured = cr.fetch_archived_page(hit.url, cutoff)
        except Exception as exc:
            tally["archive_error"] += 1
            print(f"ERROR       {hit.url}  {type(exc).__name__}: {str(exc)[:120]}")
            continue

        if html is None:
            tally["no_snapshot"] += 1
            print(f"NO SNAPSHOT {hit.url}")
            continue

        meta = cr.extract_document_metadata(html)
        text = cr.extract_full_text(html)
        tally["archived"] += 1
        print(
            f"ARCHIVED    {hit.url}\n"
            f"            captured={captured} published={meta['publication_time']} "
            f"text_chars={len(text)} has_description={bool(meta['description'])}"
        )

    print("\nSUMMARY:", dict(tally))


if __name__ == "__main__":
    main()
