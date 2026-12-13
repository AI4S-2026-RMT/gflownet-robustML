"""Run the TFBind study from a pinned Parquet file."""

import argparse
from pathlib import Path

from .data import FILES
from .study import save, training


def main():
    parser = argparse.ArgumentParser(prog="python -m gflownet_robustml.tfbind", description=__doc__)
    parser.add_argument("--length", type=int, choices=[8, 10], default=10)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--quick", action="store_true", help="Split 0, radius 2, low budget")
    parser.add_argument(
        "--workers", type=int, default=1, choices=range(1, 6), help="Parallel splits"
    )
    parser.add_argument("--output", type=Path, help="CSV destination under outputs/ by default")
    args = parser.parse_args()
    args.data = args.data or Path("outputs") / FILES[args.length]
    output = args.output or Path(f"outputs/tfbind{args.length}") / (
        "quick.csv" if args.quick else "runs.csv"
    )
    if not args.data.is_file():
        parser.error(f"Missing {args.data}. See results/tfbind/README.md for setup.")
    if output.exists():
        parser.error(f"{output} already exists. Choose a fresh --output file.")
    rows = training(args.data, args.length, args.quick, args.workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    save(rows, output)
    print(f"Saved {len(rows)} runs to {output}")


if __name__ == "__main__":
    main()
