"""Social media search backends for the social channel.

Implements SearchBackend protocol for Reddit, Bluesky, and xtracker.
xtracker is handled via Wayback (no API needed).
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from typing import Optional

import requests

from .retrieval import Hit, SearchBackend, UTC

try:
    import praw
except ImportError:
    praw = None

try:
    from atproto import Client
except ImportError:
    Client = None


class RedditBackend:
    """Reddit API search with date filtering. Free with Reddit API credentials."""

    def __init__(self, client_id: Optional[str] = None, client_secret: Optional[str] = None,
                 user_agent: Optional[str] = None, session=None):
        if praw is None:
            raise ImportError("praw required for RedditBackend. Install with: uv add praw")
        self.client_id = client_id or os.environ.get("REDDIT_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("REDDIT_CLIENT_SECRET")
        self.user_agent = user_agent or os.environ.get("REDDIT_USER_AGENT", "polymarket-oracle/0.1")
        self._reddit = None

    def _get_reddit(self):
        if self._reddit is None:
            self._reddit = praw.Reddit(
                client_id=self.client_id,
                client_secret=self.client_secret,
                user_agent=self.user_agent,
            )
        return self._reddit

    def search(self, query: str, cutoff: datetime, n: int,
               include_domains: Optional[list[str]] = None) -> list[Hit]:
        reddit = self._get_reddit()
        hits = []
        cutoff_ts = cutoff.timestamp()

        # Search relevant subreddits based on query
        subreddits = self._get_subreddits_for_query(query)

        for subreddit_name in subreddits:
            try:
                subreddit = reddit.subreddit(subreddit_name)
                for submission in subreddit.search(query, limit=n, sort="relevance", time_filter="year"):
                    if submission.created_utc > cutoff_ts:
                        continue
                    if len(hits) >= n:
                        break
                    hits.append(Hit(
                        url=f"https://reddit.com{submission.permalink}",
                        title=submission.title,
                        published_at=datetime.fromtimestamp(submission.created_utc, UTC).isoformat(),
                        text=submission.selftext[:6000] if submission.selftext else ""
                    ))
            except Exception:
                continue  # Skip subreddits that error

        return hits[:n]

    def _get_subreddits_for_query(self, query: str) -> list[str]:
        """Map query topics to relevant subreddits."""
        query_lower = query.lower()
        subreddits = set()

        # General discussion subreddits
        subreddits.update(["news", "worldnews", "politics", "technology"])

        # Topic-specific subreddits
        if any(kw in query_lower for kw in ["crypto", "bitcoin", "ethereum", "defi", "token"]):
            subreddits.update(["cryptocurrency", "bitcoin", "ethereum", "defi", "CryptoMarkets"])
        if any(kw in query_lower for kw in ["stock", "market", "trading", "economy", "fed", "inflation"]):
            subreddits.update(["stocks", "wallstreetbets", "investing", "economics"])
        if any(kw in query_lower for kw in ["sports", "football", "basketball", "baseball", "soccer"]):
            subreddits.update(["nfl", "nba", "mlb", "soccer", "cfb"])
        if any(kw in query_lower for kw in ["election", "vote", "president", "congress", "senate"]):
            subreddits.update(["politics", "uspolitics", "politicaldiscussion"])
        if any(kw in query_lower for kw in ["science", "research", "study", "climate", "weather"]):
            subreddits.update(["science", "climate", "weather"])

        return list(subreddits)[:10]  # Limit subreddits to search


class BlueskyBackend:
    """ATProto (Bluesky) search. Free via ATProto API."""

    def __init__(self, session=None):
        if Client is None:
            raise ImportError("atproto required for BlueskyBackend. Install with: uv add atproto")
        self._client = Client()
        self._authenticated = False
        # Try anonymous access
        try:
            self._client.login("", "")
            self._authenticated = True
        except Exception:
            pass  # Will work with anonymous access for some endpoints

    def search(self, query: str, cutoff: datetime, n: int,
               include_domains: Optional[list[str]] = None) -> list[Hit]:
        hits = []
        try:
            # Use app.bsky.feed.searchPosts via ATProto
            # This requires the client to be authenticated (even anonymously)
            cursor = None
            while len(hits) < n:
                response = self._client.app.bsky.feed.search_posts(
                    params={"q": query, "limit": min(100, n - len(hits)), "cursor": cursor}
                )
                for post in response.posts:
                    # Check if post is before cutoff
                    post_time = datetime.fromisoformat(post.record.created_at.replace("Z", "+00:00"))
                    if post_time > cutoff:
                        continue

                    hits.append(Hit(
                        url=f"https://bsky.app/profile/{post.author.handle}/post/{post.uri.split('/')[-1]}",
                        title=f"Post by @{post.author.handle}",
                        published_at=post.record.created_at,
                        text=post.record.text[:6000] if hasattr(post.record, "text") else ""
                    ))
                    if len(hits) >= n:
                        break

                cursor = response.cursor
                if not cursor:
                    break
        except Exception:
            pass  # Return whatever we got

        return hits[:n]


class XTrackerBackend:
    """xtracker.polymarket.com - tweet count data for specific markets.

    This doesn't need a live API - the data is fetched via Wayback Machine
    from the xtracker.polymarket.com domain. The social channel's
    _include_domains already includes xtracker.polymarket.com.
    """
    # This class exists for documentation purposes - xtracker is handled
    # via the existing Wayback infrastructure in ControlledRetriever.
    # No live API call needed.
    pass


# Backend factory for easy instantiation
def create_social_backend(backend_type: str = "auto", **kwargs):
    """Create a social media search backend.

    Args:
        backend_type: "reddit", "bluesky", "xtracker", or "auto"
        **kwargs: Additional arguments for the backend
    """
    if backend_type == "reddit":
        return RedditBackend(**kwargs)
    elif backend_type == "bluesky":
        return BlueskyBackend(**kwargs)
    elif backend_type == "xtracker":
        return XTrackerBackend()
    elif backend_type == "auto":
        # Try to create available backends based on installed packages
        backends = []
        if praw is not None:
            try:
                backends.append(RedditBackend(**kwargs))
            except Exception as e:
                print(f"Warning: Failed to initialize RedditBackend: {e}")
        if Client is not None:
            try:
                backends.append(BlueskyBackend(**kwargs))
            except Exception as e:
                print(f"Warning: Failed to initialize BlueskyBackend: {e}")
        if not backends:
            raise ImportError("No social media backends available. Install praw and/or atproto.")
        return CompositeSocialBackend(backends)
    else:
        raise ValueError(f"Unknown backend type: {backend_type}")


class CompositeSocialBackend:
    """Combine multiple social backends into one."""

    def __init__(self, backends: list):
        self.backends = backends

    def search(self, query: str, cutoff: datetime, n: int,
               include_domains: Optional[list[str]] = None) -> list[Hit]:
        all_hits = []
        per_backend = max(1, n // len(self.backends))

        for backend in self.backends:
            try:
                hits = backend.search(query, cutoff, per_backend, include_domains)
                all_hits.extend(hits)
            except Exception:
                continue

        # Sort by published_at descending (newest first)
        all_hits.sort(key=lambda h: h.published_at or "", reverse=True)
        return all_hits[:n]