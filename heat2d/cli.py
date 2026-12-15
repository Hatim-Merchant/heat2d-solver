"""Command-line interface for heat2d-solver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from heat2d.config import load_config
from heat2d.io_utils import write_outputs
from heat2d.solver import solve_heat_2d


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the heat2d CLI."""
    parser = argparse.ArgumentParser(
        prog="heat2d",
        description="Solve the 2D heat equation on a rectangular domain.",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="Path to the input JSON configuration file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Directory where output files will be written.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the final_temperature.png heatmap.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint; returns an integer exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.input)
        result = solve_heat_2d(config)
        written = write_outputs(
            result,
            config,
            args.output,
            write_plot=not args.no_plot,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"Error: Invalid JSON in configuration file '{args.input}': {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Simulation finished in {result.num_steps} steps "
        f"(t_final={result.t_final:.6g}, dt={result.dt:.6e}, "
        f"stability_ratio={result.stability_ratio:.3f})."
    )
    for key, path in written.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
