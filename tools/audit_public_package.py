#!/usr/bin/env python3
"""Audit a public package tree or ZIP without printing matched values."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retina_vessel_density.release import audit_archive, audit_tree

# ib4mask is a vendored, self-contained subproject with its own release
# boundary scanner (ib4mask/scripts/check_public_release.py); it is excluded
# from this package's audit rather than duplicated here.
VENDORED_SUBPROJECTS = frozenset({"ib4mask"})

# GitHub Actions only triggers workflows placed under the repo-root
# .github/workflows/ directory, so ib4mask's CI config lives there (prefixed
# ib4mask-*) instead of inside ib4mask/. Treat those two files as part of the
# vendored subproject for audit purposes.
VENDORED_PATHS = frozenset(
    {
        ".github/workflows/ib4mask-test.yml",
        ".github/workflows/ib4mask-release-check.yml",
    }
)


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    findings = (
        audit_archive(target)
        if target.suffix.casefold() == ".zip"
        else audit_tree(
            target,
            ignore_repository_metadata=True,
            ignore_dirs=VENDORED_SUBPROJECTS,
            ignore_paths=VENDORED_PATHS,
        )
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
