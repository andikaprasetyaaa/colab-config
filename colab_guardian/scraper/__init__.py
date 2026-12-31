"""Community scraping and problem taxonomy subpackage."""

from .analyzer import IssueAnalyzer
from .community_scraper import CommunityIssueScraper, ScrapedIssue, ScrapeSourceStatus
from .taxonomy import PROBLEM_TAXONOMY, ProblemCategory, classify_text, get_taxonomy_by_id

__all__ = [
    "CommunityIssueScraper",
    "IssueAnalyzer",
    "PROBLEM_TAXONOMY",
    "ProblemCategory",
    "ScrapedIssue",
    "ScrapeSourceStatus",
    "classify_text",
    "get_taxonomy_by_id",
]
