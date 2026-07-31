#!/usr/bin/env python3
"""Audit a public package tree or ZIP without printing matched values."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retina_vessel_density.release import audit_archive, audit_tree


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    findings = (
        audit_archive(target)
        if target.suffix.casefold() == ".zip"
        else audit_tree(target, ignore_repository_metadata=True)
    )
    if findings:
        for finding in findings:
            print(finding)
        print(f"Audit failed: {len(findings)} finding(s).")
        return 1
    print("Audit passed: 0 findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
