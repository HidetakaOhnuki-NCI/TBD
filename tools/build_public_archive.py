#!/usr/bin/env python3
"""Build an audited deterministic ZIP from the public package tree."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retina_vessel_density.release import build_public_archive


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: build_public_archive.py PUBLIC_ROOT OUTPUT_ZIP")
        return 2
    output = build_public_archive(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Built audited archive: {output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
