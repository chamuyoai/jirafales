"""Tests for non-blocking evolving-model-freedom restriction awareness."""
from __future__ import annotations

import pathlib

from jirafales.checks import audit_restrictions, lint_chamuyo

CHAMUYO_ROOT = pathlib.Path(__file__).resolve().parents[3] / "chamuyo"


def test_freedom_contract_and_phase_present_and_advisory():
    audit = audit_restrictions(CHAMUYO_ROOT)
    assert audit["advisory_only"] is True
    assert audit["freedom_contract_present"] is True
    assert audit["freedom_phase_present"] is True
    assert audit["shelf_life_mentions"] >= 20
    assert audit["untagged_hard_cap_count"] == 0, audit["untagged_hard_caps"]


def test_lint_exposes_restriction_audit_non_blocking(tmp_path: pathlib.Path):
    sample = tmp_path / "note.md"
    sample.write_text("Never exceed 2 things here.", encoding="utf-8")
    audit = audit_restrictions(tmp_path)
    assert audit["advisory_only"] is True
    assert audit["untagged_hard_cap_count"] == 1

    full = lint_chamuyo(CHAMUYO_ROOT)
    assert full["ok"] is True
    assert full["phases_checked"] >= 40
    assert (CHAMUYO_ROOT / "shared" / "phases" / "nightly-quota-fill.md").exists()
    assert full["restriction_audit"]["advisory_only"] is True
