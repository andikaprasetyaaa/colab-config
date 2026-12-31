"""Tests for CLI entrypoints, SecretVault redaction, DependencyManager & notebook validity."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from colab_guardian.cli import main as cli_main
from colab_guardian.env import DependencyManager, SecretVault


class TestCliAndIntegration(unittest.TestCase):
    def test_cli_doctor_catalog_and_kernel_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "persist"

            # 1. doctor --json
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["doctor", "--project", "cli_test", "--persistent-dir", str(pdir), "--json"])
            self.assertEqual(rc, 0)
            doc = json.loads(buf.getvalue())
            self.assertIn("hardware_plan", doc)
            self.assertIn("vram", doc)
            self.assertIn("ram", doc)

            # 2. catalog
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["catalog"])
            self.assertEqual(rc2, 0)
            self.assertIn("runtime_disconnect_timeout", buf2.getvalue())

            # 3. kernel set & audit
            nb_path = Path(tmp) / "sample.ipynb"
            nb_path.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}), encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["kernel", "set", str(nb_path), "--profile", "t4_standard"])
            self.assertEqual(rc3, 0)
            res3 = json.loads(buf3.getvalue())
            self.assertEqual(res3["gpuType"], "T4")
            self.assertTrue(res3["healthy"])

            # 4. init-config
            cfg_path = Path(tmp) / "cg.json"
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                rc4 = cli_main(["init-config", str(cfg_path), "--project", "demo_cfg"])
            self.assertEqual(rc4, 0)
            self.assertTrue(cfg_path.is_file())

    def test_secret_vault_redaction_and_dependency_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("MY_SECRET_TOKEN=super_secret_token_987654\n", encoding="utf-8")
            vault = SecretVault(dotenv_paths=[env_file])
            val = vault.get("MY_SECRET_TOKEN")
            self.assertEqual(val, "super_secret_token_987654")
            cleaned = vault.redact("Webhook failed with token super_secret_token_987654!")
            self.assertNotIn("super_secret_token_987654", cleaned)
            self.assertIn("***REDACTED***", cleaned)

            deps = DependencyManager(wheelhouse_dir=Path(tmp) / "wheels")
            cfile = deps.write_constraint_file(preserve_core=True)
            self.assertTrue(cfile.is_file())
            dry = deps.ensure_packages(["nonexistent-dummy-pkg-xyz"], dry_run=True)
            self.assertEqual(dry["status"], "dry_run")
            self.assertIn("-q", dry["command"])

    def test_shipped_notebooks_are_valid_nbformat_json(self) -> None:
        root = Path(__file__).resolve().parent.parent
        for nb_file in (root / "notebooks").glob("*.ipynb"):
            nb = json.loads(nb_file.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 2)


if __name__ == "__main__":
    unittest.main()
