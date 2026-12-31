"""Run the public Google Colab community scraper and update research artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_guardian.scraper import CommunityIssueScraper, IssueAnalyzer


def main() -> int:
    scraper = CommunityIssueScraper(timeout_sec=20, delay_sec=0.35)
    print("[ColabGuardian] Starting public community scrape (GitHub, StackOverflow, Reddit)...")
    dataset = scraper.scrape_all(github_limit=60, so_limit=60, reddit_limit=50)
    analyzer = IssueAnalyzer(dataset)

    out_json = ROOT / "research" / "scraped_colab_issues.json"
    out_md = ROOT / "research" / "community_insights_summary.md"
    analyzer.save_reports(out_json, out_md)

    summary = analyzer.summarize()
    print(f"[ColabGuardian] Collected {summary['total_unique_issues']} unique real issues.")
    print(f"[ColabGuardian] Sources: {summary['by_source']}")
    for st in summary["source_statuses"]:
        print(
            f"  - {st['source']}: ok={st['ok']} count={st['fetched_count']} "
            f"error={st.get('error')}"
        )
    print(f"[ColabGuardian] Saved JSON -> {out_json}")
    print(f"[ColabGuardian] Saved Markdown -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
