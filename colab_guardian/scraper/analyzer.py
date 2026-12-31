"""Analytics & Markdown report generator for scraped Colab community issues."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from .taxonomy import PROBLEM_TAXONOMY, get_taxonomy_by_id


class IssueAnalyzer:
    """Aggregates scraped issues into category rankings, top complaints, and Markdown reports."""

    def __init__(self, dataset: Dict[str, Any]) -> None:
        self.dataset = dataset
        self.issues: List[Dict[str, Any]] = list(dataset.get("issues") or [])
        self.taxonomy_map = get_taxonomy_by_id()

    @classmethod
    def from_json_file(cls, path: str | Path) -> "IssueAnalyzer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def summarize(self) -> Dict[str, Any]:
        cat_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        top_by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for issue in self.issues:
            source_counts[str(issue.get("source", "unknown"))] += 1
            for cat in issue.get("categories") or ["uncategorized_general"]:
                cat_counts[cat] += 1
                top_by_category[cat].append(issue)

        ranked_categories: List[Dict[str, Any]] = []
        for cat_id, count in cat_counts.most_common():
            meta = self.taxonomy_map.get(cat_id)
            samples = sorted(
                top_by_category[cat_id],
                key=lambda x: (int(x.get("comments_count", 0)) + int(x.get("score", 0))),
                reverse=True,
            )[:5]
            ranked_categories.append(
                {
                    "id": cat_id,
                    "title": meta.title if meta else "General / Other",
                    "severity": meta.severity if meta else "low",
                    "count": count,
                    "guardian_module": meta.guardian_module if meta else "colab_guardian.runtime.session",
                    "solution_summary": meta.solution_summary if meta else "Use general ColabGuardian diagnostics.",
                    "top_examples": [
                        {
                            "external_id": s.get("external_id"),
                            "source": s.get("source"),
                            "title": s.get("title"),
                            "url": s.get("url"),
                            "score": s.get("score", 0),
                            "comments_count": s.get("comments_count", 0),
                        }
                        for s in samples
                    ],
                }
            )

        return {
            "scraped_at": self.dataset.get("scraped_at"),
            "total_unique_issues": len(self.issues),
            "by_source": dict(source_counts),
            "source_statuses": self.dataset.get("sources") or [],
            "ranked_categories": ranked_categories,
        }

    def render_markdown_report(self) -> str:
        summary = self.summarize()
        lines: List[str] = [
            "# Google Colab Community Issue Scraping & Analysis Report",
            "",
            f"- **Scraped At (UTC):** `{summary.get('scraped_at', 'N/A')}`",
            f"- **Total Unique Real Issues Collected:** **{summary['total_unique_issues']}**",
            f"- **Source Breakdown:** `{summary['by_source']}`",
            "",
            "## Public Data Source Status",
            "",
            "| Source | Status | Issues Fetched | Notes |",
            "|---|---|---:|---|",
        ]
        for st in summary["source_statuses"]:
            ok_badge = "OK" if st.get("ok") else "SKIPPED/RATE-LIMITED"
            err = (st.get("error") or "-").replace("|", "/")
            lines.append(
                f"| `{st.get('source')}` | {ok_badge} | {st.get('fetched_count', 0)} | {err} |"
            )

        lines.extend(
            [
                "",
                "## Top Community Problem Categories",
                "",
                "| # | Problem Category | Severity | Reports | ColabGuardian Solution Module |",
                "|---:|---|---|---:|---|",
            ]
        )
        for idx, cat in enumerate(summary["ranked_categories"], start=1):
            lines.append(
                f"| {idx} | **{cat['title']}** (`{cat['id']}`) | `{cat['severity']}` | "
                f"{cat['count']} | `{cat['guardian_module']}` |"
            )

        lines.extend(["", "## Real Community Evidence & Engineered Solutions", ""])
        for cat in summary["ranked_categories"]:
            if cat["id"] == "uncategorized_general":
                continue
            lines.append(f"### {cat['title']} ({cat['count']} reports)")
            lines.append(f"- **Solution Module:** `{cat['guardian_module']}`")
            lines.append(f"- **Implemented Solution:** {cat['solution_summary']}")
            if cat["top_examples"]:
                lines.append("- **Top Community Issues:**")
                for ex in cat["top_examples"]:
                    title_clean = str(ex["title"]).replace("\n", " ").strip()
                    lines.append(
                        f"  - [{ex['external_id']}] [{title_clean}]({ex['url']}) "
                        f"*(score: {ex['score']}, comments/answers: {ex['comments_count']})*"
                    )
            lines.append("")

        lines.extend(
            [
                "## Complete 12-Class Problem Taxonomy & Built-In Fixes",
                "",
            ]
        )
        for p in PROBLEM_TAXONOMY:
            lines.append(f"- **`{p.id}` — {p.title}** (`{p.severity}`): {p.solution_summary}")
        lines.append("")
        return "\n".join(lines)

    def save_reports(self, json_path: str | Path, md_path: str | Path) -> None:
        json_p = Path(json_path)
        md_p = Path(md_path)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        json_p.write_text(
            json.dumps(self.dataset, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md_p.write_text(self.render_markdown_report(), encoding="utf-8")
