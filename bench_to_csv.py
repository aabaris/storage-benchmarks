#!/usr/bin/env python3
"""
bench_to_csv.py - Flatten bench_agent.py JSON output into a CSV.

Reads one JSON document produced by bench_agent.py and writes a flat CSV,
one row per record. The full clat percentile array in the JSON is reduced to
four key columns (p50, p99, p99.9, p99.99); the JSON keeps the complete array
if you ever need the rest.

Measurement and presentation are kept separate: the agent only produces JSON,
this tool only consumes it. Neither knows about the other beyond the schema.

Usage:
    ./bench_to_csv.py results.json                 # CSV to stdout
    ./bench_to_csv.py results.json > out.csv        # redirect to a file
    ./bench_to_csv.py results.json -o out.csv       # write to a file explicitly
    cat results.json | ./bench_to_csv.py -          # read from stdin

Requirements: python3.7+ (stdlib only)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional


# The percentile keys as fio/bench_agent store them (strings), mapped to
# friendly column names. Edit here to surface different percentiles.
PERCENTILES = {
    "50.000000":  "p50_us",
    "99.000000":  "p99_us",
    "99.900000":  "p99_9_us",
    "99.990000":  "p99_99_us",
}

# Column order for the CSV. Metadata first (for grouping/filtering),
# then test identity, then environment, then metrics.
COLUMNS = [
    # -- Metadata (from top-level metadata block + per-record fields)
    "run_id", "hostname", "layer", "appliance_id", "config_version", "timestamp",
    # -- Test identity
    "profile", "rw", "block_size", "durability", "numjobs", "iodepth",
    "direction", "run_number",
    # -- Environment
    "fio_version", "engine", "direct", "runtime_s", "ramp_time_s", "file_size",
    "mem_total_gb", "file_exceeds_ram", "caches_dropped",
    # -- Metrics
    "ok", "bw_mbs", "iops", "lat_mean_us",
    "p50_us", "p99_us", "p99_9_us", "p99_99_us",
    "error",
]


def load_doc(source: str) -> dict:
    """Load the JSON document from a path or stdin ('-')."""
    if source == "-":
        text = sys.stdin.read()
    else:
        path = Path(source)
        if not path.exists():
            sys.exit(f"[error] file not found: {source}")
        text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        sys.exit(f"[error] not valid JSON: {e}")


def flatten_record(rec: dict, doc_metadata: dict) -> dict:
    """
    Turn one JSON record into a flat {column: value} dict.

    Metadata precedence: a non-empty value on the record wins; otherwise fall
    back to the document-level metadata block. This lets a wrapper stamp
    metadata either per-record or once at the top level.
    """
    row = {}

    # Metadata: prefer record-level, fall back to document-level block
    for key in ("layer", "appliance_id", "config_version"):
        row[key] = rec.get(key) or doc_metadata.get(key, "")

    # Straight passthrough fields (record-level)
    passthrough = [
        "run_id", "hostname", "timestamp",
        "profile", "rw", "block_size", "durability", "numjobs", "iodepth",
        "direction", "run_number",
        "fio_version", "engine", "direct", "runtime_s", "ramp_time_s", "file_size",
        "mem_total_gb", "file_exceeds_ram", "caches_dropped",
        "ok", "bw_mbs", "iops", "lat_mean_us", "error",
    ]
    for key in passthrough:
        row[key] = rec.get(key, "")

    # Percentiles: pull the four key stops out of the nested array
    clat = rec.get("clat_pct_us", {}) or {}
    for pct_key, col_name in PERCENTILES.items():
        row[col_name] = clat.get(pct_key, "")

    return row


def convert(doc: dict) -> list:
    """Return a list of flat row dicts from the JSON document."""
    metadata = doc.get("metadata", {}) or {}
    records  = doc.get("records", [])
    if not records:
        sys.exit("[error] no records found in JSON - wrong file?")
    return [flatten_record(rec, metadata) for rec in records]


def write_csv(rows: list, out) -> None:
    """Write rows to an open file handle in fixed column order."""
    writer = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Flatten bench_agent.py JSON into CSV (one row per record).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ./bench_to_csv.py results.json                # CSV to stdout
  ./bench_to_csv.py results.json > out.csv      # redirect to a file
  ./bench_to_csv.py results.json -o out.csv     # write to a file explicitly
  cat results.json | ./bench_to_csv.py -        # read from stdin

Percentile columns: p50_us, p99_us, p99_9_us, p99_99_us
(the full percentile array stays in the JSON).
        """)
    p.add_argument("input", help="JSON file from bench_agent.py, or '-' for stdin")
    p.add_argument("-o", "--output", default=None,
                   help="Write CSV to this file (default: stdout)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    doc  = load_doc(args.input)
    rows = convert(doc)

    # Default: CSV to stdout. Write a file only when -o is given explicitly.
    if args.output:
        with Path(args.output).open("w", newline="") as f:
            write_csv(rows, f)
        print(f"[ok] wrote {len(rows)} rows -> {args.output}", file=sys.stderr)
    else:
        write_csv(rows, sys.stdout)


if __name__ == "__main__":
    main()
