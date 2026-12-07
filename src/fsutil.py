"""Filesystem and plan-text helpers for Exp 3 (no Spark imports, so they are unit-testable anywhere).

A "layout" is a directory of Parquet files, optionally partitioned Hive-style
(`pickup_date=2024-01-15/part-....parquet`). These helpers count what a query *should* touch so we
can compare it to what Spark reports.
"""
from __future__ import annotations

import os
import re


def _visible(name: str) -> bool:
    return not name.startswith((".", "_"))  # skips .crc files, _SUCCESS, _temporary


def _partition_values(path: str, root: str) -> dict:
    """{'pu_id': '12', 'pickup_date': '2024-01-15'} parsed from a directory below root."""
    rel = os.path.relpath(path, root)
    out = {}
    if rel == ".":
        return out
    for part in rel.split(os.sep):
        if "=" in part:
            k, _, v = part.partition("=")
            out[k] = v
    return out


def _data_dirs(root: str):
    """Yield (dir, [file sizes]) for every directory that directly holds data files."""
    for d, _subdirs, files in os.walk(root):
        sizes = [os.path.getsize(os.path.join(d, f)) for f in files if _visible(f)]
        if sizes:
            yield d, sizes


def layout_stats(root: str) -> dict:
    """Total files, data directories (= partitions), bytes on disk."""
    files = dirs = size = 0
    for _d, sizes in _data_dirs(root):
        dirs += 1
        files += len(sizes)
        size += sum(sizes)
    return {"files": files, "dirs": dirs, "bytes": size,
            "avg_file_kb": round(size / files / 1024, 1) if files else 0.0}


def expected_scan(root: str, lo: str | None = None, hi: str | None = None, col: str = "pickup_date") -> dict:
    """What a perfect partition-pruning engine reads for `col BETWEEN lo AND hi` (ISO dates, inclusive).
    If the layout has no `col=` directories (a flat layout) nothing can be pruned, so everything counts."""
    parts = files = size = 0
    for d, sizes in _data_dirs(root):
        v = _partition_values(d, root).get(col)
        if v is not None and ((lo is not None and v < lo) or (hi is not None and v > hi)):
            continue
        parts += 1
        files += len(sizes)
        size += sum(sizes)
    return {"partitions": parts, "files": files, "bytes": size}


def parse_partition_filters(plan_text: str) -> dict:
    """Pull the PartitionFilters / PushedFilters lines out of `explain(mode='formatted')` text."""
    out = {}
    for key in ("PartitionFilters", "PushedFilters"):
        m = re.search(rf"{key}: \[(.*)\]", plan_text)
        out[key] = m.group(1) if m else ""
    return out


_UNITS_MIB = {"B": 1 / 2**20, "KIB": 1 / 1024, "KB": 1 / 1024, "MIB": 1.0, "MB": 1.0,
              "GIB": 1024.0, "GB": 1024.0, "TIB": 1024.0**2, "TB": 1024.0**2}


def parse_size_mb(value) -> float | None:
    """First size in a Spark metric string ('256.0 MiB', '1,024.5 KiB', 'total (min, med, max)\\n12.5 MiB (...)') in MiB."""
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(KiB|MiB|GiB|TiB|KB|MB|GB|TB|B)\b", str(value), re.I)
    return float(m.group(1).replace(",", "")) * _UNITS_MIB[m.group(2).upper()] if m else None


def parse_metric_int(value) -> int | None:
    """Spark REST metric values look like '1,234'. Returns None if there is no integer in it."""
    m = re.search(r"\d[\d,]*", str(value))
    return int(m.group(0).replace(",", "")) if m else None
