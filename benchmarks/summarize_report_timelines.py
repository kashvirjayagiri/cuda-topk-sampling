#!/usr/bin/env python3
"""Export observed kernel launches/resources from counter-free Systems SQLite traces."""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

KERNEL_COLUMNS = ["start", "end", "deviceId", "contextId", "streamId", "correlationId",
                  "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ",
                  "registersPerThread", "staticSharedMemory", "dynamicSharedMemory",
                  "localMemoryPerThread"]


def kernel_records(path):
    # Schema/columns vary across Systems versions; preserve missing values as blanks.
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        table = "CUPTI_ACTIVITY_KIND_KERNEL"
        if table not in tables:
            raise ValueError(f"{path.name}: no kernel activity table; check trace capture")
        columns = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
        if not {"start", "end"} <= columns:
            raise ValueError(f"{path.name}: no kernel timestamps")
        strings = dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
        records = []
        for row in db.execute(f'SELECT * FROM "{table}" ORDER BY start'):
            name = next((row[key] for key in ("demangledName", "shortName", "mangledName")
                         if key in columns and row[key] is not None), None)
            records.append(dict(trace=path.stem, kernel=str(strings.get(name, name if name is not None else "")),
                duration_us=(row["end"]-row["start"])/1000.,
                **{key: row[key] if key in columns and row[key] is not None else "" for key in KERNEL_COLUMNS}))
        if not records:
            raise ValueError(f"{path.name}: no observed kernel launches")
        return records, sorted(set(KERNEL_COLUMNS)-columns)


def summarize(root):
    rows, coverage, errors = [], [], []
    for path in sorted(root.glob("nsys-*.sqlite")):
        try:
            records, missing = kernel_records(path)
            rows.extend(records)
            coverage.append(dict(trace=path.stem, kernel_launches=len(records), missing_columns=missing))
        except (ValueError, sqlite3.Error) as exc:
            errors.append(str(exc))
    if not coverage and not errors:
        errors.append("No Systems SQLite exports found")
    with (root/"kernel_timeline.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["trace", "kernel", "duration_us", *KERNEL_COLUMNS])
        writer.writeheader()
        writer.writerows(rows)
    info = dict(traces=coverage, errors=errors,
        notes=["start/end are nanoseconds; duration_us is instrumented kernel time. Do not replace unprofiled latency measurements.",
               "Resources describe observed launches, not achieved occupancy or memory traffic. Missing fields are blank, not zero.",
               "Inspect .nsys-rep/.sqlite and stats files for CUDA API launch gaps, synchronization and copies. Kernel-only gaps do not identify a stall cause.",
               "Each trace repeats the same warmed selection 20 times; these are diagnostic events, not independent experiment runs."])
    (root/"timeline_coverage.json").write_text(json.dumps(info, indent=2)+"\n")
    print(f"Exported {len(rows)} kernel launches from {len(coverage)} traces", flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
