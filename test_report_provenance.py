#!/usr/bin/env python3
"""Regression tests for report-provenance snapshot creation and verification."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from report_provenance import finalize_report, verify_manifest


class ReportProvenanceTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path]:
        (root / "results_demo").mkdir()
        (root / "analysis_v9").mkdir()
        (root / "exp_lib.py").write_text("# source fingerprint\n", encoding="utf-8")
        (root / "v9_supp.py").write_text("# report builder fingerprint\n", encoding="utf-8")
        summary = root / "results_demo" / "summary.json"
        summary.write_text(json.dumps({"seed0": {"ppl": 42.0}}), encoding="utf-8")
        stats = root / "analysis_v9" / "stats.json"
        stats.write_text(json.dumps({"n": 1, "status": "exploratory"}), encoding="utf-8")
        report = root / "REPORT_v9.md"
        report.write_text("# Test report\n\nPPL = 42.0\n", encoding="utf-8")
        return summary, stats, report

    def test_finalize_and_verify_clean_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _summary, stats, report = self._fixture(root)
            sidecar = finalize_report(
                report, study="v9", stats_path=stats, repo_root=root
            )
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(payload["tool"], "dyn-csa-report-provenance")
            self.assertEqual(payload["study"], "v9")
            self.assertGreaterEqual(payload["input_count"], 4)
            self.assertIn("Report provenance snapshot", report.read_text(encoding="utf-8"))
            self.assertEqual(verify_manifest(sidecar)["status"], "ok")

    def test_detects_modified_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary, stats, report = self._fixture(root)
            sidecar = finalize_report(
                report, study="v9", stats_path=stats, repo_root=root
            )
            summary.write_text('{"seed0":{"ppl":1.0}}', encoding="utf-8")
            result = verify_manifest(sidecar)
            self.assertEqual(result["status"], "fail")
            self.assertTrue(any("SHA-256 mismatch" in item for item in result["errors"]))

    def test_detects_modified_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _summary, stats, report = self._fixture(root)
            sidecar = finalize_report(
                report, study="v9", stats_path=stats, repo_root=root
            )
            report.write_text(report.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
            result = verify_manifest(sidecar)
            self.assertEqual(result["status"], "fail")
            self.assertTrue(any("report SHA-256 mismatch" in item for item in result["errors"]))

    def test_refuses_stats_outside_repository(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _summary, stats, report = self._fixture(root)
            outside = Path(tmp) / "outside.json"
            outside.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                finalize_report(report, study="v9", stats_path=outside, repo_root=root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
