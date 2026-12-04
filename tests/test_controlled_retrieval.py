"""
test_controlled_retrieval.py

Tests for controlled_retrieval.py.

Test layers
-----------
1. Offline deterministic unit tests
   - no network/API keys required
   - source classification
   - time validation
   - hashing and stable IDs
   - passage extraction
   - SQLite audit logging

2. Optional Wayback smoke test
   - makes a real Internet Archive request

3. Optional live search + retrieval test
   - requires SERPER_API_KEY
   - checks search_as_of()
   - checks retrieve_as_of()
   - verifies accepted documents obey the cutoff
   - verifies all candidate documents are written to the audit DB

Examples
--------
# Run offline tests only:
python test_controlled_retrieval.py

# Also test the Internet Archive:
python test_controlled_retrieval.py --wayback

# Live controlled retrieval:
python test_controlled_retrieval.py \
    --live \
    --query "Old Dominion Louisiana Lafayette final score February 16 2026" \
    --cutoff "2026-02-17T02:16:49+00:00" \
    --designated-source "https://www.ncaa.com/"

# Run all:
python test_controlled_retrieval.py \
    --wayback \
    --live \
    --query "Old Dominion Louisiana Lafayette final score February 16 2026" \
    --cutoff "2026-02-17T02:16:49+00:00"
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from controlled_retrieval import (
    ControlledWebRetriever,
    RetrievedDocument,
    RetrievalAuditStore,
    classify_source,
    content_hash,
    extract_document_metadata,
    extract_full_text,
    extract_passage,
    fetch_archived_page,
    make_passage_id,
    make_source_id,
    search_as_of,
    validate_document_time,
)


# =====================================================================
# DISPLAY HELPERS
# =====================================================================

def pass_msg(message: str) -> None:
    print(f"[PASS] {message}")


def fail_msg(message: str) -> None:
    print(f"[FAIL] {message}")


def warn_msg(message: str) -> None:
    print(f"[WARN] {message}")


# =====================================================================
# FIXTURES
# =====================================================================

def dummy_document(
    *,
    publication_time=None,
    modification_time=None,
    archive_capture_time=None,
    accepted=False,
) -> RetrievedDocument:
    return RetrievedDocument(
        query="test query",
        url="https://example.com/article",
        publisher="example.com",
        source_type="unknown",
        publication_time=publication_time,
        modification_time=modification_time,
        archive_capture_time=archive_capture_time,
        title="Test article",
        extracted_passage="Example evidence.",
        full_content_hash="abc123",
        accepted=accepted,
        acceptance_reason=None,
        rejection_reason=None,
        archive_url="https://web.archive.org/example",
        fetched_from_archive=True,
        source_id="src_test",
        passage_id="psg_test",
        full_text="Full example evidence.",
    )


# =====================================================================
# OFFLINE UNIT TESTS
# =====================================================================

def test_source_classification() -> None:
    print("\n=== SOURCE CLASSIFICATION ===")

    assert classify_source(
        "https://www.reuters.com/world/test"
    ) == "independent_reporting"
    pass_msg("Reuters -> independent_reporting")

    assert classify_source(
        "https://www.hltv.org/matches/test"
    ) == "specialized"
    pass_msg("HLTV -> specialized")

    assert classify_source(
        "https://www.ncaa.com/game/test",
        designated_source="https://www.ncaa.com/",
    ) == "official_primary"
    pass_msg("Designated NCAA source -> official_primary")

    assert classify_source(
        "https://results.exampleleague.org/game/123",
        official_domains=["results.exampleleague.org"],
    ) == "official_primary"
    pass_msg("Caller-supplied official domain -> official_primary")

    assert classify_source(
        "https://random-example-site.test/article"
    ) == "unknown"
    pass_msg("Unrecognized domain -> unknown")


def test_time_validation() -> None:
    print("\n=== TEMPORAL VALIDATION ===")

    cutoff = "2026-02-17T02:16:49+00:00"

    doc = dummy_document(
        publication_time="2026-02-16T20:00:00+00:00",
        modification_time="2026-02-16T22:00:00+00:00",
        archive_capture_time="2026-02-17T01:00:00+00:00",
    )
    result = validate_document_time(doc, cutoff)
    assert result.accepted
    pass_msg("Pre-cutoff publication/modification/archive is accepted")

    doc = dummy_document(
        archive_capture_time=None,
    )
    result = validate_document_time(doc, cutoff)
    assert not result.accepted
    assert "No archive capture" in result.reason
    pass_msg("Missing archive capture is rejected")

    doc = dummy_document(
        archive_capture_time="2026-02-17T03:00:00+00:00",
    )
    result = validate_document_time(doc, cutoff)
    assert not result.accepted
    assert "after cutoff" in result.reason
    pass_msg("Post-cutoff archive capture is rejected")

    doc = dummy_document(
        publication_time="2026-02-17T03:00:00+00:00",
        archive_capture_time="2026-02-17T01:00:00+00:00",
    )
    result = validate_document_time(doc, cutoff)
    assert not result.accepted
    assert "Publication time occurs after cutoff" in result.reason
    pass_msg("Post-cutoff publication time is rejected")

    doc = dummy_document(
        publication_time="2026-02-16T20:00:00+00:00",
        modification_time="2026-02-17T04:00:00+00:00",
        archive_capture_time="2026-02-17T01:00:00+00:00",
    )
    result = validate_document_time(doc, cutoff)
    assert not result.accepted
    assert "Modification time occurs after cutoff" in result.reason
    pass_msg("Post-cutoff modification time is rejected")

    doc = dummy_document(
        publication_time=None,
        modification_time=None,
        archive_capture_time="2026-02-17T01:00:00+00:00",
    )
    result = validate_document_time(doc, cutoff)
    assert result.accepted
    pass_msg(
        "Missing page metadata is acceptable when archive proves "
        "pre-cutoff existence"
    )


def test_hashes_and_ids() -> None:
    print("\n=== HASHING AND IDS ===")

    text = "The final score was 81-73."

    h1 = content_hash(text)
    h2 = content_hash(text)
    h3 = content_hash(text + " ")

    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64
    pass_msg("SHA-256 content hash is deterministic and content-sensitive")

    url = "https://example.com/game/123"

    s1 = make_source_id(url)
    s2 = make_source_id(url)
    s3 = make_source_id(url + "?x=1")

    assert s1 == s2
    assert s1 != s3
    assert s1.startswith("src_")
    pass_msg("source_id is deterministic")

    p1 = make_passage_id(s1, text)
    p2 = make_passage_id(s1, text)
    p3 = make_passage_id(s1, "Different passage")

    assert p1 == p2
    assert p1 != p3
    assert p1.startswith("psg_")
    pass_msg("passage_id is deterministic")


def test_html_extraction() -> None:
    print("\n=== DOCUMENT EXTRACTION ===")

    html = """
    <html>
      <head>
        <title>Old Dominion beats Louisiana-Lafayette</title>
        <meta property="article:published_time"
              content="2026-02-16T23:00:00+00:00">
        <meta property="article:modified_time"
              content="2026-02-16T23:30:00+00:00">
      </head>
      <body>
        <nav>Navigation text</nav>
        <article>
          <h1>Old Dominion beats Louisiana-Lafayette</h1>
          <p>Old Dominion defeated Louisiana-Lafayette 81-73 on February 16.</p>
          <p>The game was completed in regulation.</p>
        </article>
        <script>do_not_include()</script>
      </body>
    </html>
    """

    metadata = extract_document_metadata(html)

    assert (
        metadata["publication_time"]
        == "2026-02-16T23:00:00+00:00"
    )
    assert (
        metadata["modification_time"]
        == "2026-02-16T23:30:00+00:00"
    )
    assert "Old Dominion" in metadata["title"]
    pass_msg("Publication/modification/title metadata extracted")

    text = extract_full_text(html)

    assert "Old Dominion defeated" in text
    assert "do_not_include" not in text
    assert "Navigation text" not in text
    pass_msg("Article text extracted while navigation/script are removed")


def test_passage_extraction() -> None:
    print("\n=== PASSAGE EXTRACTION ===")

    text = """
Background information about the basketball season.
The teams prepared for their February matchup.
Old Dominion defeated Louisiana-Lafayette 81-73 in the completed game.
The final score included all official scoring.
A completely unrelated paragraph about another event.
""".strip()

    passage = extract_passage(
        text,
        "Old Dominion Louisiana Lafayette final score",
    )

    assert "Old Dominion defeated Louisiana-Lafayette" in passage
    pass_msg("Relevant lexical evidence window selected")

    passage2 = extract_passage(
        text,
        "Old Dominion Louisiana Lafayette final score",
    )

    assert passage == passage2
    pass_msg("Passage extraction is deterministic")


def test_audit_store() -> None:
    print("\n=== AUDIT DATABASE ===")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "audit.sqlite3")

        store = RetrievalAuditStore(db_path)

        accepted_doc = dummy_document(
            publication_time="2026-02-16T20:00:00+00:00",
            archive_capture_time="2026-02-17T01:00:00+00:00",
            accepted=True,
        )
        accepted_doc.acceptance_reason = (
            "Archived document existed at or before cutoff."
        )

        rejected_doc = dummy_document(
            archive_capture_time=None,
            accepted=False,
        )
        rejected_doc.url = "https://example.com/rejected"
        rejected_doc.source_id = "src_rejected"
        rejected_doc.passage_id = None
        rejected_doc.rejection_reason = (
            "No archive capture exists at or before cutoff."
        )

        store.save(accepted_doc)
        store.save(rejected_doc)
        store.close()

        conn = sqlite3.connect(db_path)

        rows = conn.execute(
            """
            SELECT
                url,
                accepted,
                acceptance_reason,
                rejection_reason,
                full_content_hash
            FROM retrieval_documents
            ORDER BY id
            """
        ).fetchall()

        conn.close()

        assert len(rows) == 2
        assert rows[0][1] == 1
        assert rows[0][2] is not None
        assert rows[1][1] == 0
        assert rows[1][3] is not None
        assert rows[0][4] == "abc123"

        pass_msg("Accepted and rejected candidates are both persisted")
        pass_msg("Acceptance/rejection reasons and hash are persisted")


def run_offline_tests() -> None:
    print("======================================")
    print(" CONTROLLED RETRIEVAL OFFLINE TESTS")
    print("======================================")

    test_source_classification()
    test_time_validation()
    test_hashes_and_ids()
    test_html_extraction()
    test_passage_extraction()
    test_audit_store()

    print("\n[PASS] All offline deterministic tests passed.")


# =====================================================================
# WAYBACK SMOKE TEST
# =====================================================================

def run_wayback_test(
    url: str,
    cutoff: str,
) -> None:
    print("\n=== WAYBACK LIVE SMOKE TEST ===")
    print(f"URL: {url}")
    print(f"Cutoff: {cutoff}")

    html, archive_url, capture_time = fetch_archived_page(
        url,
        cutoff,
    )

    if html is None:
        warn_msg(
            "No archived page was found at/before this cutoff. "
            "The archive function completed correctly, but this URL/cutoff "
            "cannot exercise successful retrieval."
        )
        return

    assert archive_url is not None
    assert capture_time is not None
    assert len(html) > 0

    capture_dt = datetime.fromisoformat(capture_time)
    cutoff_dt = datetime.fromisoformat(
        cutoff.replace("Z", "+00:00")
    )

    assert capture_dt <= cutoff_dt

    pass_msg("Archived HTML retrieved")
    pass_msg(f"Capture time {capture_time} <= cutoff")
    print(f"Archive URL: {archive_url}")


# =====================================================================
# LIVE SEARCH / RETRIEVAL TEST
# =====================================================================

def inspect_audit_db(db_path: str) -> dict:
    conn = sqlite3.connect(db_path)

    total = conn.execute(
        "SELECT COUNT(*) FROM retrieval_documents"
    ).fetchone()[0]

    accepted = conn.execute(
        """
        SELECT COUNT(*)
        FROM retrieval_documents
        WHERE accepted = 1
        """
    ).fetchone()[0]

    rejected = conn.execute(
        """
        SELECT COUNT(*)
        FROM retrieval_documents
        WHERE accepted = 0
        """
    ).fetchone()[0]

    rows = conn.execute(
        """
        SELECT
            query,
            url,
            publisher,
            source_type,
            publication_time,
            modification_time,
            archive_capture_time,
            extracted_passage,
            full_content_hash,
            accepted,
            acceptance_reason,
            rejection_reason
        FROM retrieval_documents
        ORDER BY id
        """
    ).fetchall()

    conn.close()

    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "rows": rows,
    }


def run_live_retrieval(
    *,
    query: str,
    cutoff: str,
    designated_source: str | None,
    top_k: int,
) -> None:

    print("\n=== LIVE CONTROLLED RETRIEVAL TEST ===")

    if not os.getenv("SERPER_API_KEY"):
        raise RuntimeError(
            "SERPER_API_KEY is not set. "
            "Export it before using --live."
        )

    print(f"Query: {query}")
    print(f"Cutoff: {cutoff}")

    # -------------------------------------------------------------
    # Test search_as_of directly
    # -------------------------------------------------------------

    hits = search_as_of(
        query,
        cutoff,
        k=top_k,
        designated_source=designated_source,
    )

    assert isinstance(hits, list)

    pass_msg(f"search_as_of returned {len(hits)} candidates")

    for hit in hits:
        assert hit.query == query
        assert hit.url.startswith("http")
        assert hit.source_type in {
            "official_primary",
            "independent_reporting",
            "specialized",
            "unknown",
        }

    pass_msg("Search candidate objects satisfy expected schema")

    # -------------------------------------------------------------
    # Test full retrieve_as_of in an isolated audit DB
    # -------------------------------------------------------------

    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "live_audit.sqlite3")

        retriever = ControlledWebRetriever(
            audit_db=db_path,
        )

        documents = retriever.retrieve_as_of(
            query=query,
            cutoff=cutoff,
            designated_source=designated_source,
            top_k=top_k,
        )

        cutoff_dt = datetime.fromisoformat(
            cutoff.replace("Z", "+00:00")
        )

        if cutoff_dt.tzinfo is None:
            cutoff_dt = cutoff_dt.replace(tzinfo=timezone.utc)

        print(
            f"\nAccepted documents: {len(documents)}"
        )

        for doc in documents:

            assert doc.accepted is True
            assert doc.rejection_reason is None
            assert doc.acceptance_reason is not None
            assert doc.archive_capture_time is not None
            assert doc.full_content_hash is not None
            assert len(doc.full_content_hash) == 64
            assert doc.extracted_passage
            assert doc.source_id.startswith("src_")
            assert doc.passage_id is not None
            assert doc.passage_id.startswith("psg_")

            capture_dt = datetime.fromisoformat(
                doc.archive_capture_time.replace("Z", "+00:00")
            )

            assert capture_dt <= cutoff_dt

            if doc.publication_time:
                publication_dt = datetime.fromisoformat(
                    doc.publication_time.replace("Z", "+00:00")
                )
                assert publication_dt <= cutoff_dt

            if doc.modification_time:
                modification_dt = datetime.fromisoformat(
                    doc.modification_time.replace("Z", "+00:00")
                )
                assert modification_dt <= cutoff_dt

            print(
                f"\n  {doc.source_type}: {doc.publisher}"
            )
            print(f"  URL: {doc.url}")
            print(
                f"  Archive capture: {doc.archive_capture_time}"
            )
            print(
                "  Passage: "
                + (doc.extracted_passage or "")[:250]
                .replace("\n", " ")
                + "..."
            )

        if documents:
            pass_msg(
                "Every accepted document satisfies temporal cutoff "
                "and storage invariants"
            )
        else:
            warn_msg(
                "No documents were accepted. This can be legitimate if "
                "none of the search results had a qualifying archive capture."
            )

        # ---------------------------------------------------------
        # Verify audit database
        # ---------------------------------------------------------

        audit = inspect_audit_db(db_path)

        print("\nAudit DB:")
        print(f"  candidate rows: {audit['total']}")
        print(f"  accepted: {audit['accepted']}")
        print(f"  rejected: {audit['rejected']}")

        assert audit["accepted"] == len(documents)

        # Search can return URLs for which archive requests fail;
        # every URL actually processed by retrieve_as_of should still
        # result in an audit row.
        assert audit["total"] >= len(documents)

        for row in audit["rows"]:
            (
                stored_query,
                url,
                publisher,
                source_type,
                publication_time,
                modification_time,
                archive_capture_time,
                passage,
                hash_value,
                accepted_flag,
                acceptance_reason,
                rejection_reason,
            ) = row

            assert stored_query == query
            assert url
            assert source_type

            # Exactly one reason class should apply.
            if accepted_flag:
                assert acceptance_reason
                assert not rejection_reason
                assert passage
                assert hash_value
            else:
                assert rejection_reason

        pass_msg(
            "Audit DB stores accepted/rejected candidates with reasons"
        )

        # ---------------------------------------------------------
        # Reproducibility check for stable IDs / content identity
        # ---------------------------------------------------------

        for doc in documents:
            assert make_source_id(doc.url) == doc.source_id
            assert (
                make_passage_id(
                    doc.source_id,
                    doc.extracted_passage,
                )
                == doc.passage_id
            )

        if documents:
            pass_msg("Stored source/passages IDs reproduce deterministically")


# =====================================================================
# MAIN
# =====================================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Test controlled_retrieval.py."
    )

    parser.add_argument(
        "--wayback",
        action="store_true",
        help="Run a real Internet Archive smoke test.",
    )

    parser.add_argument(
        "--wayback-url",
        default="https://www.ncaa.com/",
        help="URL for the optional Wayback smoke test.",
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live Serper + archived retrieval tests.",
    )

    parser.add_argument(
        "--query",
        default=(
            "Old Dominion Louisiana Lafayette "
            "final score February 16 2026"
        ),
    )

    parser.add_argument(
        "--cutoff",
        default="2026-02-17T02:16:49+00:00",
    )

    parser.add_argument(
        "--designated-source",
        default="https://www.ncaa.com/",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    run_offline_tests()

    if args.wayback:
        run_wayback_test(
            args.wayback_url,
            args.cutoff,
        )

    if args.live:
        run_live_retrieval(
            query=args.query,
            cutoff=args.cutoff,
            designated_source=args.designated_source,
            top_k=args.top_k,
        )

    print("\n======================================")
    print(" TESTING COMPLETE")
    print("======================================")


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(f"\n[FAIL] TESTING FAILED: {exc}")
        sys.exit(1)
