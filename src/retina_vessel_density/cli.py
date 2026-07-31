"""Command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .dataset import analyze_dataset, validate_pairs
from .plotting import plot_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retina-vessel-density")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "analyze"):
        command = subparsers.add_parser(name)
        command.add_argument("--images", required=True, type=Path)
        command.add_argument("--annotations", required=True, type=Path)
        if name == "analyze":
            command.add_argument("--output", required=True, type=Path)
    plot = subparsers.add_parser("plot")
    plot.add_argument("--input", required=True, type=Path)
    plot.add_argument("--output", required=True, type=Path)
    plot.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        pairs = validate_pairs(args.images, args.annotations)
        suffix = "" if len(pairs) == 1 else "s"
        print(f"Validated {len(pairs)} image-annotation pair{suffix}.")
        return 0
    if args.command == "analyze":
        frame = analyze_dataset(args.images, args.annotations, args.output)
        print(f"Wrote {len(frame)} rows to {args.output.name}.")
        return 0
    frame = pd.read_csv(args.input)
    plot_results(frame, args.output, seed=args.seed)
    print(f"Wrote plot to {args.output.name}.")
    return 0


def entrypoint() -> None:
    raise SystemExit(main())
