"""Package an existing, verified TS_1 CPU preparation for wedge job import."""

import argparse
import json
from pathlib import Path

from wedgetomo.ts1 import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="Original 10491_TIFF acquisition directory",
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        required=True,
        help="Direct preparation with input, corrected and fit directories",
    )
    parser.add_argument(
        "--controls",
        type=Path,
        required=True,
        help="Original directory containing published.json and published.csv",
    )
    parser.add_argument(
        "destination",
        type=Path,
        help="New directory on a disk with at least 1 GiB free",
    )
    args = parser.parse_args()
    try:
        result = prepare(args.raw, args.prepared, args.controls, args.destination)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
