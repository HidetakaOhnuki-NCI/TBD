#!/usr/bin/env python3
"""Build an audited deterministic ZIP from the public package tree."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retina_vessel_density.release import build_public_archive

# ib4mask is a vendored, self-contained subproject with its own release
# boundary scanner and archive process; it is excluded from this package's
# public archive rather than duplicated here.
VENDORED_SUBPROJECTS = frozenset({"ib4mask"})

# GitHub Actions only triggers workflows placed under the repo-root
# .github/workflows/ directory, so ib4mask's CI config lives there (prefixed
# ib4mask-*) instead of inside ib4mask/. Treat those two files as part of the
# vendored subproject for archive purposes.
VENDORED_PATHS = frozenset(
    {
        ".github/workflows/ib4mask-test.yml",
        ".github/workflows/ib4mask-release-check.yml",
    }
)


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: build_public_archive.py PUBLIC_ROOT OUTPUT_ZIP")
        return 2
    output = build_public_archive(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        ignore_dirs=VENDORED_SUBPROJECTS,
        ignore_paths=VENDORED_PATHS,
    )
    print(f"Built audited archive: {output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
