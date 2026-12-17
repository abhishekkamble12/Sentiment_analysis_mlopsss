"""DuckDuckGo internet search source for the agent's live web lookup.

Uses `ddgs` / `duckduckgo_search` when installed (full multi-site web search across the internet), and always
queries DuckDuckGo's Instant Answer JSON API over HTTPS (standard library + certifi) so factual topic overviews
and related links work even in lightweight environments without extra packages.
"""
import hashlib
import logging
import ssl
import urllib.request
from typing import List
from urllib.parse import quote

from tweet_sentiment_classifier.app.sources.rss import RawPost

try:
    import certifi
except ImportError:  # minimal environments without certifi fall back to system CAs
    certifi = None

logger = logging.getLogger("api")
USER_AGENT = "tweet-sentiment-monitor/1.0"
DDG_API_URL = "https://api.duckduckgo.com/?q={query}&format=json&no_html=1&skip_disambig=1"
MAX_BYTES = 1_000_000


def _fetch_json(url: str, timeout: float = 8.0) -> dict:
    import json
    context = ssl.create_default_context(cafile=certifi.where()) if certifi is not None else None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=context) as r:
        raw = r.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("DuckDuckGo API response exceeded 1 MB")
    return json.loads(raw.decode("utf-8", errors="replace"))


def _ddgs_class():
    for mod_name in ("ddgs", "duckduckgo_search"):
        try:
            mod = __import__(mod_name, fromlist=["DDGS"])
            cls = getattr(mod, "DDGS", None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    return None


def _instant_topics(items: list, out: List[RawPost], limit: int) -> None:
    for entry in items or []:
        if len(out) >= limit:
            return
        if not isinstance(entry, dict):
            continue
        if "Topics" in entry and isinstance(entry["Topics"], list):
            _instant_topics(entry["Topics"], out, limit)
            continue
        text = (entry.get("Text") or "").strip()
        url = (entry.get("FirstURL") or "").strip()
        if text and "/c/" not in url and len(text) >= 25:
            ident = url or hashlib.sha1(text.encode()).hexdigest()
            out.append(RawPost("duckduckgo", ident, url, text, None))


class DuckDuckGoWebSearch:
    name = "duckduckgo"

    def fetch(self, query: str, max_results: int = 6) -> List[RawPost]:
        posts: List[RawPost] = []
        seen_urls = set()

        def add(post: RawPost) -> None:
            key = post.url or post.external_id
            if key in seen_urls or not post.text.strip():
                return
            seen_urls.add(key)
            posts.append(post)

        # 1. Full internet web search when ddgs / duckduckgo_search is installed
        ddgs_cls = _ddgs_class()
        if ddgs_cls is not None:
            try:
                with ddgs_cls() as ddgs:
                    for row in ddgs.text(query, max_results=max_results) or []:
                        title = (row.get("title") or "").strip()
                        body = (row.get("body") or row.get("snippet") or "").strip()
                        url = (row.get("href") or row.get("url") or "").strip()
                        text = f"{title}. {body}" if (title and body) else (title or body)
                        if text:
                            add(RawPost(self.name, url or hashlib.sha1(text.encode()).hexdigest(), url, text, None))
                        if len(posts) >= max_results:
                            return posts
            except Exception as e:
                logger.warning(f"DuckDuckGo DDGS text search failed: {e}")

        # 2. Official DuckDuckGo Instant Answer JSON API (always available via stdlib)
        try:
            data = _fetch_json(DDG_API_URL.format(query=quote(query)))
            abstract = (data.get("AbstractText") or data.get("Abstract") or "").strip()
            abstract_url = (data.get("AbstractURL") or "").strip()
            heading = (data.get("Heading") or "").strip()
            if abstract:
                text = f"{heading}: {abstract}" if heading and not abstract.startswith(heading) else abstract
                add(RawPost(self.name, abstract_url or hashlib.sha1(text.encode()).hexdigest(),
                            abstract_url, text, None))
            related: List[RawPost] = []
            _instant_topics(data.get("RelatedTopics") or [], related, max_results)
            for item in related:
                if len(posts) >= max_results:
                    break
                add(item)
        except Exception as e:
            logger.warning(f"DuckDuckGo Instant Answer lookup failed: {e}")

        return posts[:max_results]
