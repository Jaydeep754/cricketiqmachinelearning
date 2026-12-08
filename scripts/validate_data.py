"""
scripts/validate_data.py
Prints the data integrity report and exits with an error if any check fails.

Usage: python scripts/validate_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import load_data
from src.data_validation import validate_data


def main() -> int:
    matches, deliveries = load_data(BASE_DIR)
    print(f"{len(matches):,} matches · {len(deliveries):,} balls\n")
    results = validate_data(matches, deliveries)
    for row in results:
        print(f"{'PASS' if row['passed'] else 'FAIL'}  {row['check']}  ({row['detail']})")
    failed = sum(not row["passed"] for row in results)
    print(f"\n{len(results) - failed} of {len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
