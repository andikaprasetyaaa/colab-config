"""Command-line interface for ColabGuardian (`colab-guardian`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .config import GuardianConfig
from .kernel.notebook_meta import KERNEL_PROFILES, NotebookMetadataManager
from .kernel.selector import KernelSelector
from .runtime.session import ColabGuardian
from .scraper.analyzer import IssueAnalyzer
from .scraper.community_scraper import CommunityIssueScraper
from .scraper.taxonomy import PROBLEM_TAXONOMY


def _cmd_doctor(args: argparse.Namespace) -> int:
    guardian = ColabGuardian.quick_start(
        project_name=args.project,
        persistent_dir=args.persistent_dir,
        enable_watchdog=False,
    )
    try:
        report = guardian.doctor_report()
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            env = report["environment"]
            hp = report["hardware_plan"]
            hw = hp["hardware"]
            vram = report["vram"]
            ram = report["ram"]
            disk = report["disk"]
            shm = report["shm"]
            print("=== ColabGuardian Runtime Doctor ===")
            print(f"Environment   : {env['kind']} ({env['os']} | Python {env['python']})")
            print(f"Hardware      : {hw['accelerator_type']} | {hw['device_name']} (tier={hw['tier_tag']})")
            print(
                f"Adapted Plan  : device={hp['device_str']} precision={hp['precision']} "
                f"micro_bs={hp['micro_batch_size']} grad_accum={hp['grad_accum_steps']} "
                f"workers={hp['recommended_num_workers']}"
            )
            print(
                f"VRAM          : {vram['status']} ({vram['allocated_gb']}/{vram['total_gb']} GB, "
                f"util={vram['utilization_ratio']*100:.1f}%)"
            )
            print(
                f"System RAM    : {ram['status']} ({ram['used_gb']}/{ram['total_gb']} GB, "
                f"util={ram['utilization_ratio']*100:.1f}%, cgroup={ram['cgroup_aware']})"
            )
            print(
                f"Disk          : {disk['status']} ({disk['free_gb']} GB free / {disk['total_gb']} GB total)"
            )
            print(
                f"/dev/shm      : {shm['status']} (free={shm['free_mb']} MB, "
                f"safe_workers={shm['recommended_num_workers']})"
            )
            print(f"Drive Healthy : {report['drive_healthy']}")
            dep_warns = report["dependency_audit"].get("warnings") or []
            if dep_warns:
                print("Dependency Warnings:")
                for w in dep_warns:
                    print(f"  - {w}")
            if hp.get("advisory_notes"):
                print("Advisory Notes:")
                for note in hp["advisory_notes"]:
                    print(f"  - {note}")
        return 0
    finally:
        guardian.close()


def _cmd_kernel(args: argparse.Namespace) -> int:
    selector = KernelSelector()
    if args.kernel_action == "audit":
        res = NotebookMetadataManager.audit_metadata(args.notebook)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["healthy"] else 1
    if args.kernel_action == "set":
        res = selector.switch_notebook_kernel_profile(
            args.notebook, args.profile, output_path=args.output
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.kernel_action == "fallback":
        res = selector.fallback_notebook_kernel(
            args.notebook, args.from_profile, output_path=args.output
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.kernel_action == "repair-vscode":
        res = selector.repair_notebook_for_vscode(args.notebook)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    return 2


def _cmd_scrape(args: argparse.Namespace) -> int:
    scraper = CommunityIssueScraper(timeout_sec=args.timeout)
    dataset = scraper.scrape_all(
        github_limit=args.github_limit,
        so_limit=args.so_limit,
        reddit_limit=args.reddit_limit,
    )
    analyzer = IssueAnalyzer(dataset)
    analyzer.save_reports(args.out_json, args.out_md)
    summary = analyzer.summarize()
    print(
        f"Scraped {summary['total_unique_issues']} unique Colab issues -> "
        f"{args.out_json} & {args.out_md}"
    )
    print(f"Sources: {summary['by_source']}")
    return 0


def _cmd_catalog(_args: argparse.Namespace) -> int:
    print("=== ColabGuardian Netizen Problem & Solution Catalog ===")
    for idx, cat in enumerate(PROBLEM_TAXONOMY, start=1):
        print(f"{idx:2d}. [{cat.severity.upper():8s}] {cat.id}: {cat.title}")
        print(f"    Module   : {cat.guardian_module}")
        print(f"    Solution : {cat.solution_summary}\n")
    return 0


def _cmd_init_config(args: argparse.Namespace) -> int:
    cfg = GuardianConfig.from_env(project_name=args.project)
    out = cfg.save(args.output)
    print(f"Saved ColabGuardian config -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-guardian",
        description="ColabGuardian CLI: kernel automation, runtime health doctor, and community issue scraper.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Audit hardware, VRAM, RAM, Disk, SHM, Drive & dependencies.")
    p_doc.add_argument("--project", default="colab_doctor", help="Project name for workspace check.")
    p_doc.add_argument("--persistent-dir", default=None, help="Override persistent storage directory.")
    p_doc.add_argument("--json", action="store_true", help="Output full diagnostic report as JSON.")
    p_doc.set_defaults(func=_cmd_doctor)

    # kernel
    p_kern = sub.add_parser("kernel", help="Audit, set, repair, or fallback `.ipynb` kernel metadata.")
    ksub = p_kern.add_subparsers(dest="kernel_action", required=True)

    p_ka = ksub.add_parser("audit", help="Audit `.ipynb` for stale/conflicting GPU/kernel metadata.")
    p_ka.add_argument("notebook", help="Path to `.ipynb` file.")

    p_ks = ksub.add_parser("set", help="Apply a clean kernel/accelerator profile to `.ipynb`.")
    p_ks.add_argument("notebook", help="Path to `.ipynb` file.")
    p_ks.add_argument("--profile", required=True, choices=sorted(KERNEL_PROFILES))
    p_ks.add_argument("-o", "--output", default=None, help="Optional output `.ipynb` path.")

    p_kf = ksub.add_parser("fallback", help="Step down notebook accelerator to next fallback tier.")
    p_kf.add_argument("notebook", help="Path to `.ipynb` file.")
    p_kf.add_argument("--from-profile", required=True, choices=sorted(KERNEL_PROFILES))
    p_kf.add_argument("-o", "--output", default=None, help="Optional output `.ipynb` path.")

    p_kv = ksub.add_parser("repair-vscode", help="Strip conflicting GPU pins for VS Code Colab extension.")
    p_kv.add_argument("notebook", help="Path to `.ipynb` file.")
    p_kern.set_defaults(func=_cmd_kernel)

    # scrape
    p_scr = sub.add_parser("scrape", help="Scrape public Colab issues from GitHub, StackOverflow & Reddit.")
    p_scr.add_argument("--out-json", default="research/scraped_colab_issues.json")
    p_scr.add_argument("--out-md", default="research/community_insights_summary.md")
    p_scr.add_argument("--github-limit", type=int, default=60)
    p_scr.add_argument("--so-limit", type=int, default=60)
    p_scr.add_argument("--reddit-limit", type=int, default=50)
    p_scr.add_argument("--timeout", type=int, default=20)
    p_scr.set_defaults(func=_cmd_scrape)

    # catalog
    p_cat = sub.add_parser("catalog", help="List all 12 netizen Colab problem classes and built-in fixes.")
    p_cat.set_defaults(func=_cmd_catalog)

    # init-config
    p_init = sub.add_parser("init-config", help="Generate a starter JSON config file.")
    p_init.add_argument("output", nargs="?", default="colab_guardian_config.json")
    p_init.add_argument("--project", default="my_colab_project")
    p_init.set_defaults(func=_cmd_init_config)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
