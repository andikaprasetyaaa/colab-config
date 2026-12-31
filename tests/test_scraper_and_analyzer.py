"""Tests for community problem taxonomy, IssueAnalyzer & real scraped research artifact."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from colab_guardian.scraper import IssueAnalyzer, PROBLEM_TAXONOMY, classify_text


class TestScraperAndAnalyzer(unittest.TestCase):
    def test_taxonomy_classifies_all_major_colab_complaints(self) -> None:
        cases = {
            "Runtime disconnected after 90 minutes idle timeout": "runtime_disconnect_timeout",
            "RuntimeError: CUDA out of memory try expandable_segments": "vram_oom_fragmentation",
            "Your session crashed after using all available RAM 12.7 GB": "system_ram_crash",
            "OSError: [Errno 107] Transport endpoint is not connected drive.mount": "drive_mount_fuse_io",
            "OSError: [Errno 28] No space left on device disk full": "disk_space_exhaustion",
            "pip install dependency conflict numpy version mismatch": "pip_dependency_conflicts",
            "Chrome Memory Saver tab freeze cell output lag": "browser_freeze_output_flood",
            "DataLoader worker Bus error /dev/shm full": "dev_shm_dataloader",
            "colab-vscode extension orphaned server files.upload hang": "vscode_colab_integration",
            "Unexpected EOF corrupted checkpoint pickle file": "checkpoint_corruption_sync",
        }
        self.assertGreaterEqual(len(PROBLEM_TAXONOMY), 12)
        for text, expected_cat in cases.items():
            cats = classify_text(text)
            self.assertIn(expected_cat, cats, msg=f"Failed classifying: {text} -> {cats}")

    def test_real_scraped_dataset_exists_and_renders_markdown(self) -> None:
        root = Path(__file__).resolve().parent.parent
        json_path = root / "research" / "scraped_colab_issues.json"
        md_path = root / "research" / "community_insights_summary.md"
        self.assertTrue(json_path.is_file(), "Live scraped JSON dataset should exist")
        self.assertTrue(md_path.is_file(), "Generated Markdown summary should exist")

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(data["total_unique_issues"], 100)

        analyzer = IssueAnalyzer(data)
        summary = analyzer.summarize()
        self.assertGreaterEqual(len(summary["ranked_categories"]), 5)
        md = analyzer.render_markdown_report()
        self.assertIn("Google Colab Community Issue Scraping & Analysis Report", md)
        self.assertIn("github:googlecolab/colabtools", md)


if __name__ == "__main__":
    unittest.main()
