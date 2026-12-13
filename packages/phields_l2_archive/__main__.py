"""Run a local archive comparison. No per-stock values are printed."""

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

from . import review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory of the six fixed Parquet files")
    parser.add_argument("calendar", type=Path, help="fixed ticker_calendar.parquet")
    parser.add_argument("--delivery", type=Path, help="optional same-method CSV or CSV.gz in yuan")
    args = parser.parse_args()
    try:
        result = review(args.directory, args.calendar, args.delivery)
    except (ValueError, OSError, EOFError, ImportError, OverflowError, csv.Error, zlib.error) as exc:
        print(f"Archive comparison failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(any((result["mismatches"] or {}).values()))


if __name__ == "__main__":
    raise SystemExit(main())
