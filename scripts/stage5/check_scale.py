"""Compare branch_scale.py JSONL with the Stage 5 workstation limits."""

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Budget:
    listing_ms: int
    lookup_ms: int
    selection_s: float
    rss_mib: int


BUDGETS = {
    5: Budget(50, 12, 0.6, 160),
    30: Budget(210, 12, 1.5, 180),
    100: Budget(650, 16, 4, 230),
}


def check(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if sorted(r["series"] for r in rows) != sorted(BUDGETS):
        raise ValueError("expected one measurement each at 5, 30 and 100 series")
    return [check_row(row) for row in rows]


def check_row(row: dict[str, Any]) -> dict[str, Any]:
    count = row["series"]
    budget = BUDGETS[count]
    violations = []
    samples = {}

    def measure(name: str, value: float, limit: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid measurement: {name}")
        samples[name] = value
        if value > limit:
            violations.append(name)

    if row["native_jobs"] != 0:
        raise ValueError("run metadata-only fixtures")
    for key, limit in (
        ("list", budget.listing_ms),
        ("one_series", budget.lookup_ms),
    ):
        times = row["seconds"][key]
        if len(times) != 5 or not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError(f"expected first read and four repeats for {key}")
        measure(key + "_first_ms", times[0] * 1000, limit)
        measure(key + "_warm_ms", statistics.median(times[1:]) * 1000, limit)
    selections = row["seconds"]["publish_selection"]
    if len(selections) != 2:
        raise ValueError("expected both selection times")
    for i, seconds in enumerate(selections):
        measure(f"selection_{i}_s", seconds, budget.selection_s)
    measure("rss_MiB", row["peak_process_KiB"] / 1024, budget.rss_mib)
    blocks = row["loaded_blocks"]
    if blocks["one"] != {"total": 3, "distinct": 3} or blocks["full"] != count + 2:
        violations.append("selection blocks")
    measure("list_blocks", blocks["list"]["total"], 4 * count + 8)
    if "audit" in blocks:
        if blocks["list"] != {"total": 0, "distinct": 0}:
            violations.append("listing coverage")
        audit = blocks["audit"]
        samples["audit_blocks"] = audit["total"]
        samples["distinct_audit_blocks"] = audit["distinct"]
        if audit != {"total": 4 * count + 8, "distinct": 2 * count + 2}:
            violations.append("audit coverage")
    elif (
        # Historical 0.4.0 samples included the audit in the list.
        blocks["list"]["distinct"] != 2 * count + 2
        or blocks["list"]["total"] < blocks["list"]["distinct"]
    ):
        violations.append("listing coverage")
    return dict(series=count, observations=samples, violations=violations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    rows = check(
        [
            json.loads(line)
            for line in parser.parse_args().input.read_text().splitlines()
        ]
    )
    print(json.dumps(rows, indent=2, allow_nan=False))
    if any(r["violations"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
