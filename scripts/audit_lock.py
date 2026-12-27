"""Audit every distinct registry version in uv.lock, across all branches/extras.

Exits non-zero unless every locked package was checked and is either free of
known advisories or covered by an unexpired entry in ACCEPTED_ADVISORIES.
"""

from __future__ import annotations

import datetime
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "uv.lock"

# Advisories without a usable fix that do not affect this project, as
# (package, advisory ID or alias): (last day accepted, reason).
# Remove an entry once a fixed release exists; review it when it expires.
ACCEPTED_ADVISORIES: dict[tuple[str, str], tuple[datetime.date, str]] = {
    ("pillow", "CVE-2026-137940"): (
        datetime.date(2027, 3, 31),
        "ImageMath integer overflow; Photo Curator never uses ImageMath. "
        "No fixed Pillow release exists as of 2026-12-26.",
    ),
}


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _acceptance(package: str, vuln: dict, today: datetime.date) -> str | None:
    """Return why an advisory is accepted, or None if it must fail the audit."""
    for identifier in (vuln["id"], *vuln.get("aliases", ())):
        entry = ACCEPTED_ADVISORIES.get((_normalize(package), identifier))
        if entry is not None and today <= entry[0]:
            return f"{identifier} until {entry[0]}: {entry[1]}"
    return None


def _check_report(
    report: Path, pins: set[tuple[str, str]], today: datetime.date
) -> tuple[bool, bool]:
    """Return (passed, any advisory reported) for one pip-audit report."""
    if not report.exists():
        print("pip-audit wrote no report.")
        return False, False
    passed, reported, covered = True, False, set()
    for dependency in json.loads(report.read_text(encoding="utf-8"))["dependencies"]:
        name = dependency["name"]
        if dependency.get("skip_reason"):
            print(f"Not audited: {json.dumps(dependency)}")
            passed = False
            continue
        covered.add((_normalize(name), dependency["version"]))
        for vuln in dependency.get("vulns", ()):
            reported = True
            reason = _acceptance(name, vuln, today)
            if reason is not None:
                print(f"Accepted for {name}: {reason}")
            else:
                print(f"{name} {dependency['version']}: {json.dumps(vuln)}")
                passed = False
    for name, version in sorted(pins - covered):
        print(f"Missing from the audit report: {name}=={version}")
        passed = False
    return passed, reported


def main(lock: Path = LOCK, *, today: datetime.date | None = None) -> int:
    today = today or datetime.date.today()
    versions: dict[str, set[str]] = defaultdict(set)
    passed = True
    for package in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]:
        source = package["source"]
        if "registry" in source:
            versions[_normalize(package["name"])].add(package["version"])
        elif source.get("editable") != ".":
            print(f"Cannot audit {package['name']} from {source}.")
            passed = False
    with tempfile.TemporaryDirectory(prefix="curator_audit_") as directory:
        for index in range(max(map(len, versions.values()), default=0)):
            pins = {
                (name, sorted(values)[index])
                for name, values in versions.items()
                if len(values) > index
            }
            requirements = Path(directory) / f"requirements-{index}.txt"
            report = Path(directory) / f"report-{index}.json"
            requirements.write_text(
                "".join(f"{name}=={version}\n" for name, version in sorted(pins)),
                encoding="utf-8",
            )
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip_audit",
                    "--disable-pip",
                    "--no-deps",
                    "--progress-spinner",
                    "off",
                    "--format",
                    "json",
                    "-r",
                    str(requirements),
                    "-o",
                    str(report),
                ],
                check=False,
            )
            clean, reported = _check_report(report, pins, today)
            passed = passed and clean
            # pip-audit exits 1 for advisories, which were judged above. Any
            # other failure means the audit itself did not finish.
            if run.returncode not in ((0, 1) if reported else (0,)):
                print(f"pip-audit failed with exit code {run.returncode}.")
                passed = False
            print(f"Checked {len(pins)} locked package versions in bucket {index}.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
