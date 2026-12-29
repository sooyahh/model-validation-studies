"""Recompute paired error differences from public counts. Standard library only."""

import argparse
import csv
from collections import defaultdict
from itertools import accumulate
from pathlib import Path


def distribution(counts):
    """Bootstrap the sum of n paired differences, each in {-2, -1, 0, 1, 2}.

    Index k encodes a sum of k - 2*n. Convolution avoids both Monte Carlo
    variation and a dependency on the private ordering of calls.
    """
    n = sum(counts)
    steps = [(k, count / n) for k, count in enumerate(counts) if count]
    pmf = [1.0]
    for _ in range(n):
        updated = [0.0] * (len(pmf) + 4)
        for shift, probability in steps:
            for k, weight in enumerate(pmf):
                updated[k + shift] += probability * weight
        pmf = updated
    return pmf


def summarize(path):
    tables = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["reference"], row["alternative"]
            i = int(row["ref_errors"])
            values = [int(row[f"alt_{j}"]) for j in range(3)]
            if i in tables[key] or min(values) < 0:
                raise ValueError("Duplicate row or negative frequency")
            tables[key][i] = values

    margins, results = {}, []
    for (ref, alt), table in tables.items():
        if set(table) != {0, 1, 2}:
            raise ValueError("Expected three reference error counts")
        counts = [0] * 5
        for i, row in table.items():
            for j, count in enumerate(row):
                counts[j - i + 2] += count
        calls = sum(counts)
        if calls != 400:
            raise ValueError("Expected 400 calls in each paired table")
        ordered = [table[i] for i in range(3)]
        for name, rows in ((ref, ordered), (alt, zip(*ordered))):
            by_error = tuple(sum(row) for row in rows)
            if margins.setdefault(name, by_error) != by_error:
                raise ValueError(f"Inconsistent counts for {name}")

        base = margins[ref][1] + 2 * margins[ref][2]
        other = margins[alt][1] + 2 * margins[alt][2]
        cdf = list(accumulate(distribution(counts)))
        roles = calls * 2
        low, high = [next(k for k, p in enumerate(cdf) if p >= q) - roles
                     for q in (0.025, 0.975)]
        results.append({
            "reference": ref, "alternative": alt, "calls": calls, "roles": roles,
            "ref_wrong": base, "alt_wrong": other,
            "ref_error_pct": 100 * base / roles, "alt_error_pct": 100 * other / roles,
            "delta_pp": 100 * (other - base) / roles,
            "lower_pp": 100 * low / roles, "upper_pp": 100 * high / roles,
        })
    if not results:
        raise ValueError("No comparisons found")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent / "results")
    parser.add_argument("--write", action="store_true", help="Also write comparisons.csv")
    args = parser.parse_args()
    rows = summarize(args.folder / "paired_counts.csv")
    for row in rows:
        print("{reference} -> {alternative}   {ref_wrong}/{roles} -> {alt_wrong}/{roles}"
              "   {delta_pp:+.3f} pp   95% [{lower_pp:+.3f}, {upper_pp:+.3f}]".format(**row))
    if args.write:
        with (args.folder / "comparisons.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
