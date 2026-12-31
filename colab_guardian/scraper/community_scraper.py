"""Public community issue scraper for real Google Colab netizen pain points.

Uses ONLY documented, public, non-authenticated/optional-token APIs:
  1. GitHub REST API: googlecolab/colabtools & googlecolab/colab-vscode issues
  2. StackExchange REST API: questions tagged `google-colaboratory`
  3. Reddit public JSON feed: r/GoogleColab (with polite User-Agent & graceful fallback)

Never attempts to solve or bypass CAPTCHAs, anti-bot walls, or access controls.
"""

from __future__ import annotations

import gzip
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .taxonomy import classify_text


@dataclass
class ScrapedIssue:
    """Normalized record of a community-reported Google Colab issue/comment."""

    source: str  # github | stackoverflow | reddit
    source_detail: str  # repo / subreddit / tag
    external_id: str
    title: str
    body_snippet: str
    url: str
    created_at: str
    score: int = 0
    comments_count: int = 0
    state: str = ""
    labels: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScrapeSourceStatus:
    """Execution status for a single scraped source."""

    source: str
    ok: bool
    fetched_count: int
    error: Optional[str] = None


class CommunityIssueScraper:
    """Collects and normalizes real Google Colab issues from public developer communities."""

    USER_AGENT = "ColabGuardian-ResearchScraper/1.0 (+https://github.com/andikaprasetyaaa/colab-config)"

    def __init__(
        self,
        timeout_sec: int = 20,
        github_token: Optional[str] = None,
        delay_sec: float = 0.4,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.github_token = github_token or os.environ.get("GITHUB_TOKEN")
        self.delay_sec = delay_sec

    def _http_get_json(self, url: str, extra_headers: Optional[Dict[str, str]] = None) -> Any:
        headers = {
            "User-Agent": self.USER_AGENT,
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
        }
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8", errors="replace"))

    def scrape_github_repo(
        self,
        repo: str = "googlecolab/colabtools",
        max_items: int = 60,
        state: str = "all",
    ) -> tuple[List[ScrapedIssue], ScrapeSourceStatus]:
        """Scrape public issues (excluding PRs) from a GitHub repository via REST API."""
        issues: List[ScrapedIssue] = []
        headers: Dict[str, str] = {"Accept": "application/vnd.github+json"}
        if self.github_token:
            headers["Authorization"] = f"Bearer {self.github_token}"

        per_page = min(100, max(10, max_items))
        page = 1
        try:
            while len(issues) < max_items and page <= 3:
                params = urllib.parse.urlencode(
                    {
                        "state": state,
                        "sort": "comments",
                        "direction": "desc",
                        "per_page": per_page,
                        "page": page,
                    }
                )
                url = f"https://api.github.com/repos/{repo}/issues?{params}"
                payload = self._http_get_json(url, extra_headers=headers)
                if not isinstance(payload, list) or not payload:
                    break

                for item in payload:
                    if "pull_request" in item:
                        continue
                    title = str(item.get("title") or "").strip()
                    body = str(item.get("body") or "").strip()
                    snippet = " ".join(body.split())[:420]
                    labels = [
                        str(lbl.get("name", ""))
                        for lbl in (item.get("labels") or [])
                        if isinstance(lbl, dict)
                    ]
                    reactions = item.get("reactions") or {}
                    score = int(reactions.get("total_count", 0)) if isinstance(reactions, dict) else 0
                    categories = classify_text(f"{title}\n{snippet}\n{' '.join(labels)}")
                    issues.append(
                        ScrapedIssue(
                            source="github",
                            source_detail=repo,
                            external_id=f"{repo}#{item.get('number')}",
                            title=title,
                            body_snippet=snippet,
                            url=str(item.get("html_url") or ""),
                            created_at=str(item.get("created_at") or ""),
                            score=score,
                            comments_count=int(item.get("comments") or 0),
                            state=str(item.get("state") or ""),
                            labels=labels,
                            categories=categories,
                        )
                    )
                    if len(issues) >= max_items:
                        break
                page += 1
                time.sleep(self.delay_sec)

            return issues, ScrapeSourceStatus(
                source=f"github:{repo}", ok=True, fetched_count=len(issues)
            )
        except Exception as exc:
            return issues, ScrapeSourceStatus(
                source=f"github:{repo}",
                ok=bool(issues),
                fetched_count=len(issues),
                error=f"{type(exc).__name__}: {exc}",
            )

    def scrape_stackoverflow(
        self,
        tag: str = "google-colaboratory",
        max_items: int = 60,
        sort: str = "votes",
    ) -> tuple[List[ScrapedIssue], ScrapeSourceStatus]:
        """Scrape public StackOverflow questions tagged with google-colaboratory."""
        issues: List[ScrapedIssue] = []
        pagesize = min(100, max(10, max_items))
        try:
            params = urllib.parse.urlencode(
                {
                    "order": "desc",
                    "sort": sort,
                    "tagged": tag,
                    "site": "stackoverflow",
                    "pagesize": pagesize,
                    "filter": "withbody",
                }
            )
            url = f"https://api.stackexchange.com/2.3/questions?{params}"
            payload = self._http_get_json(url)
            items = payload.get("items") or []
            for item in items[:max_items]:
                title = str(item.get("title") or "").strip()
                raw_body = str(item.get("body") or "")
                # Lightweight HTML tag stripping without external deps
                clean_body = self._strip_html(raw_body)[:420]
                tags = [str(t) for t in (item.get("tags") or [])]
                ts = item.get("creation_date")
                created_iso = (
                    datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
                    if isinstance(ts, (int, float))
                    else ""
                )
                categories = classify_text(f"{title}\n{clean_body}\n{' '.join(tags)}")
                issues.append(
                    ScrapedIssue(
                        source="stackoverflow",
                        source_detail=f"tag:{tag}",
                        external_id=f"so#{item.get('question_id')}",
                        title=title,
                        body_snippet=clean_body,
                        url=str(item.get("link") or ""),
                        created_at=created_iso,
                        score=int(item.get("score") or 0),
                        comments_count=int(item.get("answer_count") or 0),
                        state="answered" if item.get("is_answered") else "open",
                        labels=tags,
                        categories=categories,
                    )
                )
            return issues, ScrapeSourceStatus(
                source=f"stackoverflow:{tag}:{sort}", ok=True, fetched_count=len(issues)
            )
        except Exception as exc:
            return issues, ScrapeSourceStatus(
                source=f"stackoverflow:{tag}:{sort}",
                ok=bool(issues),
                fetched_count=len(issues),
                error=f"{type(exc).__name__}: {exc}",
            )

    def scrape_reddit(
        self,
        subreddit: str = "GoogleColab",
        max_items: int = 50,
        listing: str = "top",
        timeframe: str = "year",
    ) -> tuple[List[ScrapedIssue], ScrapeSourceStatus]:
        """Fetch public Reddit JSON posts from r/GoogleColab.

        Gracefully stops and reports if Reddit rate-limits or blocks unauthenticated JSON.
        """
        issues: List[ScrapedIssue] = []
        try:
            params = urllib.parse.urlencode({"limit": min(100, max_items), "t": timeframe})
            url = f"https://www.reddit.com/r/{subreddit}/{listing}.json?{params}"
            payload = self._http_get_json(url)
            children = (payload.get("data") or {}).get("children") or []
            for child in children[:max_items]:
                data = child.get("data") or {}
                title = str(data.get("title") or "").strip()
                body = " ".join(str(data.get("selftext") or "").split())[:420]
                flair = str(data.get("link_flair_text") or "")
                ts = data.get("created_utc")
                created_iso = (
                    datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
                    if isinstance(ts, (int, float))
                    else ""
                )
                permalink = str(data.get("permalink") or "")
                full_url = f"https://www.reddit.com{permalink}" if permalink else ""
                categories = classify_text(f"{title}\n{body}\n{flair}")
                issues.append(
                    ScrapedIssue(
                        source="reddit",
                        source_detail=f"r/{subreddit}",
                        external_id=f"reddit#{data.get('id')}",
                        title=title,
                        body_snippet=body,
                        url=full_url,
                        created_at=created_iso,
                        score=int(data.get("score") or 0),
                        comments_count=int(data.get("num_comments") or 0),
                        state=flair or "discussion",
                        labels=[flair] if flair else [],
                        categories=categories,
                    )
                )
            return issues, ScrapeSourceStatus(
                source=f"reddit:r/{subreddit}", ok=True, fetched_count=len(issues)
            )
        except Exception as exc:
            return issues, ScrapeSourceStatus(
                source=f"reddit:r/{subreddit}",
                ok=False,
                fetched_count=len(issues),
                error=f"{type(exc).__name__}: {exc}",
            )

    def scrape_all(
        self,
        github_limit: int = 50,
        so_limit: int = 50,
        reddit_limit: int = 40,
    ) -> Dict[str, Any]:
        """Run all public community scrapers and return a unified dataset."""
        all_issues: List[ScrapedIssue] = []
        statuses: List[ScrapeSourceStatus] = []

        for repo in ("googlecolab/colabtools", "googlecolab/colab-vscode"):
            items, status = self.scrape_github_repo(repo=repo, max_items=github_limit)
            all_issues.extend(items)
            statuses.append(status)
            time.sleep(self.delay_sec)

        for sort_mode in ("votes", "activity"):
            items, status = self.scrape_stackoverflow(max_items=so_limit, sort=sort_mode)
            all_issues.extend(items)
            statuses.append(status)
            time.sleep(self.delay_sec)

        reddit_items, reddit_status = self.scrape_reddit(max_items=reddit_limit)
        all_issues.extend(reddit_items)
        statuses.append(reddit_status)

        # Deduplicate by external_id while preserving order
        seen: set[str] = set()
        deduped: List[ScrapedIssue] = []
        for item in all_issues:
            if item.external_id not in seen:
                seen.add(item.external_id)
                deduped.append(item)

        return {
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "total_unique_issues": len(deduped),
            "sources": [asdict(s) for s in statuses],
            "issues": [i.to_dict() for i in deduped],
        }

    @staticmethod
    def _strip_html(raw: str) -> str:
        out: List[str] = []
        in_tag = False
        for ch in raw:
            if ch == "<":
                in_tag = True
                out.append(" ")
            elif ch == ">":
                in_tag = False
            elif not in_tag:
                out.append(ch)
        return " ".join("".join(out).split())
