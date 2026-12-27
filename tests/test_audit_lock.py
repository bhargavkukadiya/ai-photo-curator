"""The dependency audit must fail on anything it did not positively clear."""

from __future__ import annotations

import datetime
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_lock.py"
_spec = importlib.util.spec_from_file_location("audit_lock", _SCRIPT)
assert _spec and _spec.loader
audit_lock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit_lock)

REGISTRY = 'source = { registry = "https://pypi.org/simple" }'
PACKAGE = f'[[package]]\nname = "demo"\nversion = "1.0"\n{REGISTRY}\n'
TODAY = datetime.date(2026, 12, 26)
CLEAN = [{"name": "demo", "version": "1.0", "vulns": []}]


def finding(identifier="GHSA-1", aliases=()):
    vuln = {"id": identifier, "aliases": list(aliases), "fix_versions": []}
    return [{"name": "demo", "version": "1.0", "vulns": [vuln]}]


@pytest.fixture
def audit(tmp_path, monkeypatch):
    def run(dependencies=CLEAN, *, lock=PACKAGE, returncode=0, accepted=None, today=TODAY):
        path = tmp_path / "uv.lock"
        path.write_text(lock)

        def pip_audit(command, check):
            if dependencies is not None:
                report = Path(command[command.index("-o") + 1])
                report.write_text(json.dumps({"dependencies": dependencies}))
            return subprocess.CompletedProcess(command, returncode)

        monkeypatch.setattr(audit_lock.subprocess, "run", pip_audit)
        monkeypatch.setattr(audit_lock, "ACCEPTED_ADVISORIES", accepted or {})
        return audit_lock.main(path, today=today)

    return run


def test_clean_lock_passes(audit):
    assert audit() == 0


def test_advisory_fails(audit):
    assert audit(finding(), returncode=1) == 1


@pytest.mark.parametrize("aliases", [(), ("CVE-9",)])
def test_accepted_advisory_passes_until_its_review_date(audit, aliases):
    name = aliases[0] if aliases else "GHSA-1"
    accepted = {("demo", name): (TODAY, "not reachable")}
    vulnerable = finding(aliases=aliases)
    assert audit(vulnerable, returncode=1, accepted=accepted) == 0
    later = TODAY + datetime.timedelta(days=1)
    assert audit(vulnerable, returncode=1, accepted=accepted, today=later) == 1


def test_acceptance_is_limited_to_one_package(audit):
    accepted = {("other", "GHSA-1"): (TODAY, "not reachable")}
    assert audit(finding(), returncode=1, accepted=accepted) == 1


def test_skipped_dependency_fails(audit):
    assert audit([{"name": "demo", "skip_reason": "not found"}]) == 1


@pytest.mark.parametrize("dependencies", [None, []], ids=["no-report", "incomplete"])
def test_missing_results_fail(audit, dependencies):
    assert audit(dependencies) == 1


@pytest.mark.parametrize("returncode", [1, 2, -9])
def test_auditor_failure_without_findings_fails(audit, returncode):
    assert audit(returncode=returncode) == 1


def test_package_from_outside_the_registry_fails(audit):
    git = '[[package]]\nname = "fork"\nversion = "1.0"\nsource = { git = "https://x/y" }\n'
    assert audit(lock=PACKAGE + git) == 1


def test_the_project_itself_needs_no_audit(audit):
    project = '[[package]]\nname = "app"\nversion = "1.0"\nsource = { editable = "." }\n'
    assert audit(lock=PACKAGE + project) == 0


def test_every_locked_version_of_a_package_is_audited(audit):
    two = PACKAGE + PACKAGE.replace("1.0", "2.0")
    assert audit(lock=two) == 1  # The stub only ever reports version 1.0.
