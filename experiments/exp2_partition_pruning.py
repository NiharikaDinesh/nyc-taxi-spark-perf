"""Exp 2 (P1): partitioning by date -> partition pruning, and where partitioning hurts.

What it does, for every scale in --scales:
  1. Builds 3 physical layouts of the SAME rows from the ladder (data/ladder/scale_XXm):
       flat           unpartitioned, files in the ladder's natural (roughly time) order
       flat_shuffled  unpartitioned, same file count, rows randomly spread over files
       by_date        partitionBy("pickup_date")  -> ~1 folder per day
     and, for scales in --hurt-scales (default 1 month), the "partitioning hurts" layout:
       by_date_zone   partitionBy("pickup_date", "pu_id") -> ~8,000 tiny files per month.
                      Only --hurt-queries (default: day, all) run on it, because every
                      read re-lists every file (that listing cost IS the finding).
     Write time, file count, folder count and size are measured once per layout.
  2. Runs the same queries on every layout through the shared harness
     (1 warm-up + 3 timed runs, median, noop write, MLflow logging):
       day      one day            (pickup_date = D)
       week     7 days             (D .. D+6)
       month    first month        (first day of data .. +1 month)
       all      no filter          (full scan)
       nonpart  filter on a NON-partition column (trip_distance > 30)
  3. Pulls the scan-node metrics of the last run from the Spark REST API
     (files read, partitions read, size of files read) and parses the physical plan
     (PartitionFilters vs PushedFilters). Plans are saved to results/exp2_plans/.
  4. Runs correctness checks (test cases) and writes:
       results/exp2_layouts.csv           one row per (scale, layout)
       results/exp2_partition_pruning.csv one row per (scale, layout, query)
       results/exp2_checks.csv            PASS/FAIL per test case
       results/exp2_report.md             results table + "what's happening" column

Run (from the repo root, venv active, JAVA_HOME set):
  # dry run first: 0 warm-up, 1 timed run, small scale
  python -m experiments.exp2_partition_pruning --scales 1 --hurt-scales 1 \
      --set harness.warmup_runs=0 --set harness.timed_runs=1
  # real run (needs data/ladder/scale_01m, 03m, 12m: python scripts/build_data.py --scales 1 3 12)
  nohup python -m experiments.exp2_partition_pruning --scales 1 3 12 --hurt-scales 1 > exp2.log 2>&1 &

Options:
  --rebuild       rewrite the layouts even if they already exist (they are reused otherwise)
  --drop-caches   drop the Linux page cache before every run (cold disk reads; needs
                  passwordless sudo, otherwise a warning is printed and runs stay warm)
  --checks-only   only build layouts + run the correctness checks (no timing)

Evidence for the "why" paragraph: Spark UI (http://localhost:4040) -> SQL tab -> click the
query -> "Scan parquet" box shows "number of files read", "number of partitions read",
"size of files read" (whole files opened; the harness's input_bytes column is the bytes
actually read after column pruning and row-group skipping). The saved plans show PartitionFilters (folders skipped at planning
time) vs PushedFilters (row groups skipped inside files using Parquet min/max statistics).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.request
from datetime import date, timedelta

from pyspark.sql import functions as F
from pyspark.sql.types import (DateType, DoubleType, IntegerType, StructField, StructType,
                               TimestampType)

from src.common import get_spark, load_config
from src.harness import explain_formatted, run_benchmark
from src.schema import CLEAN_SCHEMA
from src.stages.ingest_clean import ladder_path

LAYOUTS = ("flat", "flat_shuffled", "by_date", "by_date_zone")
PARTITION_COLS = {"flat": [], "flat_shuffled": [], "by_date": ["pickup_date"],
                  "by_date_zone": ["pickup_date", "pu_id"]}
QUERIES = ("day", "week", "month", "all", "nonpart")
NONPART_MIN_DISTANCE = 30.0

_TYPES = {"timestamp": TimestampType(), "date": DateType(), "int": IntegerType(),
          "double": DoubleType()}
# Explicit schema: no schema inference, and partition columns get a fixed type
# (pickup_date = date, pu_id = int) in every layout.
SCHEMA = StructType([StructField(n, _TYPES[t], True) for n, t in CLEAN_SCHEMA])


# ============================================================ paths and file statistics
def layout_dir(cfg, scale, layout):
    return os.path.join(os.path.dirname(cfg["paths"]["ladder_dir"]), "exp2",
                        f"scale_{scale:02d}m", layout)


def dir_stats(path):
    """Data files, bytes and leaf partition folders of a parquet dataset on local disk."""
    n_files, n_bytes, leaf_dirs = 0, 0, set()
    for root, _dirs, files in os.walk(path):
        data = [f for f in files if f.endswith(".parquet")]
        if data:
            leaf_dirs.add(os.path.relpath(root, path))
        for f in data:
            n_files += 1
            n_bytes += os.path.getsize(os.path.join(root, f))
    return {"n_files": n_files, "total_bytes": n_bytes, "leaf_dirs": sorted(leaf_dirs)}


def leaf_partition_values(leaf_dir):
    """'pickup_date=2024-01-15/pu_id=132' -> {'pickup_date': '2024-01-15', 'pu_id': '132'}"""
    out = {}
    for part in leaf_dir.split(os.sep):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


# ============================================================ building the layouts
def build_layouts(spark, cfg, scale, layouts, rebuild):
    """Write each layout once; reuse (with its saved write stats) unless --rebuild."""
    src = ladder_path(cfg, scale)
    if not os.path.isdir(src):
        print(f"[exp2] SKIP scale {scale}: {src} not found "
              f"(build it with: python scripts/build_data.py --scales {scale})")
        return None
    base = spark.read.schema(SCHEMA).parquet(src)
    base_parts = base.rdd.getNumPartitions()
    stats = {}
    for layout in layouts:
        out = layout_dir(cfg, scale, layout)
        meta_path = out + "_meta.json"
        if not rebuild and os.path.exists(os.path.join(out, "_SUCCESS")) and os.path.exists(meta_path):
            with open(meta_path) as f:
                stats[layout] = json.load(f)
            print(f"[exp2] reuse  s={scale:<3d} {layout:14s} {stats[layout]['n_files']} files")
            continue
        if os.path.exists(out):
            shutil.rmtree(out)

        def write(_s, layout=layout, out=out):
            if layout == "flat":
                df = base                                   # natural (time) order kept
            elif layout == "flat_shuffled":
                df = base.repartition(base_parts)           # round-robin: every file gets every date
            else:
                # one task per partition value -> one file per folder (no extra tiny files)
                df = base.repartition(*PARTITION_COLS[layout])
            w = df.write.mode("overwrite")
            if PARTITION_COLS[layout]:
                w = w.partitionBy(*PARTITION_COLS[layout])
            w.parquet(out)

        spark.conf.set("spark.sql.adaptive.enabled", "false")
        res = run_benchmark(f"exp2/write/s{scale}/{layout}", spark, cfg, action=write,
                            warmup=0, repeats=1,
                            params={"experiment": "exp2", "phase": "write", "layout": layout,
                                    "scale_months": scale})
        ds = dir_stats(out)
        st = {"scale_months": scale, "layout": layout,
              "partition_cols": "+".join(PARTITION_COLS[layout]) or "-",
              "write_s": round(res["median_s"], 3), "n_files": ds["n_files"],
              "n_partition_dirs": len(ds["leaf_dirs"]) if PARTITION_COLS[layout] else 0,
              "total_mb": round(ds["total_bytes"] / 2**20, 2),
              "avg_file_kb": round(ds["total_bytes"] / max(ds["n_files"], 1) / 2**10, 1)}
        with open(meta_path, "w") as f:
            json.dump(st, f)
        stats[layout] = st
        print(f"[exp2] write  s={scale:<3d} {layout:14s} {st['write_s']:7.2f}s  "
              f"{st['n_files']} files  {st['n_partition_dirs']} dirs  {st['total_mb']} MB")
    return stats


# ============================================================ queries
def date_window(cfg, query):
    """[lo, hi) pickup_date range for each query, derived from the first configured month."""
    start = date.fromisoformat(cfg["data"]["months"][0] + "-01")
    day = start + timedelta(days=14)
    nxt = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
    return {"day": (day, day + timedelta(days=1)),
            "week": (day, day + timedelta(days=7)),
            "month": (start, nxt)}.get(query)


def make_query(spark, path, cfg, query):
    df = spark.read.schema(SCHEMA).parquet(path)
    win = date_window(cfg, query)
    if win:
        lo, hi = win
        df = df.filter((F.col("pickup_date") >= F.lit(lo)) & (F.col("pickup_date") < F.lit(hi)))
    elif query == "nonpart":
        df = df.filter(F.col("trip_distance") > NONPART_MIN_DISTANCE)
    return df.agg(F.count(F.lit(1)).alias("n_trips"),
                  F.sum("duration_min").alias("sum_duration"),
                  F.avg("trip_distance").alias("avg_distance"))


def expected_partitions(leaf_dirs, cfg, query):
    """How many partition folders SHOULD be read if pruning works (test oracle)."""
    win = date_window(cfg, query)
    if not win:
        return len(leaf_dirs)                    # 'all' and 'nonpart' cannot prune
    lo, hi = win
    n = 0
    for d in leaf_dirs:
        v = leaf_partition_values(d).get("pickup_date")
        if v and lo <= date.fromisoformat(v) < hi:
            n += 1
    return n


# ============================================================ evidence: plan + REST metrics
def plan_filters(plan: str):
    pf = re.search(r"PartitionFilters: \[(.*?)\]\n", plan)
    pu = re.search(r"PushedFilters: \[(.*?)\]\n", plan)
    return (pf.group(1).strip() if pf else ""), (pu.group(1).strip() if pu else "")


def _get_json(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=20) as r:
        return json.load(r)


_UNITS = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40}


def _parse_metric(value: str):
    """'31' -> 31; '12.3 MiB' -> bytes; 'total (min, med, max)\\n12.3 MiB (...)' -> total."""
    if value is None:
        return None
    lines = [ln for ln in str(value).splitlines() if ln.strip()]
    if not lines:
        return None
    line = lines[1] if lines[0].startswith("total") and len(lines) > 1 else lines[0]
    m = re.match(r"\s*([\d.,]+)\s*(B|KiB|MiB|GiB|TiB)?", line)
    if not m:
        return None
    num = float(m.group(1).replace(",", ""))
    return num * _UNITS.get(m.group(2) or "", 1)


def last_scan_metrics(spark) -> dict:
    """Scan-node SQL metrics of the most recent SQL execution (the harness's last timed run)."""
    sc = spark.sparkContext
    base = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/sql"
    try:
        execs = _get_json(f"{base}?details=false&offset=0&length=1000000")
        eid = max(e["id"] for e in execs)
        ex = _get_json(f"{base}/{eid}?details=true&planDescription=false")
    except Exception as e:  # UI disabled / REST not reachable: keep going, mark missing
        print(f"[exp2] WARN could not read SQL metrics: {e}")
        return {}
    for node in ex.get("nodes", []):
        if node.get("nodeName", "").startswith("Scan"):
            m = {x["name"]: x["value"] for x in node.get("metrics", [])}
            return {"files_read": _parse_metric(m.get("number of files read")),
                    "partitions_read": _parse_metric(m.get("number of partitions read")),
                    "size_files_read_bytes": _parse_metric(m.get("size of files read")),
                    "rows_out_of_scan": _parse_metric(m.get("number of output rows"))}
    return {}


def drop_os_cache(_spark):
    r = subprocess.run("sync && sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'",
                       shell=True, capture_output=True, text=True)
    if r.returncode != 0 and not getattr(drop_os_cache, "_warned", False):
        print("[exp2] WARN --drop-caches needs passwordless sudo; runs stay warm-cache")
        drop_os_cache._warned = True


def plan_and_planning_time(spark, path, cfg, query, repeats=3):
    """Physical plan text + median seconds to list files and build the plan (no data is
    read). This is where the tiny-files layout pays: every spark.read re-lists every
    folder and file."""
    ts, plan = [], ""
    for _ in range(repeats):
        t0 = time.perf_counter()
        plan = explain_formatted(make_query(spark, path, cfg, query))
        ts.append(time.perf_counter() - t0)
    return plan, sorted(ts)[len(ts) // 2]


# ============================================================ "what's happening" text
def explain_row(r, lay, flat_row):
    q, layout = r["query"], r["layout"]
    files, files_tot = r["files_read"], lay["n_files"]
    pr, pt = r["partitions_read"], lay["n_partition_dirs"]
    # input_bytes = bytes Spark actually read (after column pruning + row-group skipping);
    # "size of files read" only counts whole files that were opened.
    frac = (r["input_bytes"] or 0) / max(lay["total_mb"] * 2**20, 1)
    speed = ""
    if flat_row and layout != "flat" and r["median_s"]:
        ratio = flat_row["median_s"] / r["median_s"]
        speed = (f" {ratio:.1f}x faster than flat." if ratio >= 1
                 else f" {1 / ratio:.1f}x slower than flat.")
        if max(flat_row["median_s"], r["median_s"]) < 0.3:
            speed += " (Both under 0.3 s: difference is within noise.)"
    if layout == "flat":
        if q in ("all", "nonpart"):
            return (f"Full scan of all {files_tot} files; only ~{frac:.0%} of the bytes are read "
                    f"because Parquet is columnar and the query needs 3 columns.")
        return (f"No folders to skip: all {fmt_int(files)} files are opened. Only ~{frac:.0%} of the "
                f"bytes are read: the date filter is pushed into Parquet (PushedFilters) and min/max "
                f"statistics skip row groups, which works because rows are roughly time-ordered.")
    if layout == "flat_shuffled":
        if q in ("all", "nonpart"):
            return f"Full scan, same as flat.{speed}"
        return (f"Every file holds every date, so min/max statistics cannot rule out any row group: "
                f"~{frac:.0%} of the bytes are read even for a short date range (compare flat).{speed}")
    if q == "nonpart":
        return (f"Filter is on trip_distance, not the partition column: PartitionFilters is empty, "
                f"all {fmt_int(pr)}/{pt} folders are read. Partitioning gives no benefit here.{speed}")
    if q == "all":
        extra = (f" {files_tot} files of avg {lay['avg_file_kb']} KB: per-file open/listing "
                 f"overhead (planning {r['plan_s']:.2f}s).")
        return f"No filter, nothing to prune: {fmt_int(pr)}/{pt} folders read.{extra}{speed}"
    if pr is not None and pt and int(pr) >= pt:
        base = (f"The date range covers every folder ({fmt_int(pr)}/{pt}), so there is nothing to "
                f"prune; the layout only adds per-file overhead.{speed}")
    else:
        base = (f"Partition pruning: {fmt_int(pr)}/{pt} folders read; the rest were skipped at "
                f"planning time (PartitionFilters) without opening any file.{speed}")
    if layout == "by_date" and r["median_s"] and r["plan_s"] > 0.5 * r["median_s"]:
        base += (f" Most of the time is listing + planning ({r['plan_s']:.2f}s): with more than 32 "
                 f"folders Spark lists them with a separate parallel job "
                 f"(spark.sql.sources.parallelPartitionDiscovery.threshold), a fixed cost that "
                 f"only pays off once the scan it avoids is bigger.")
    if layout == "by_date_zone":
        base += (f" But {files_tot} tiny files (avg {lay['avg_file_kb']} KB): listing them all "
                 f"costs {r['plan_s']:.2f}s of planning on every read.")
    return base


def fmt_int(x):
    return "?" if x is None else str(int(x))


def fmt_mb(b):
    return "?" if b is None else f"{b / 2**20:.1f}"


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 3, 12])
    ap.add_argument("--hurt-scales", type=int, nargs="*", default=[1],
                    help="scales that also get the by_date_zone (tiny files) layout")
    ap.add_argument("--hurt-queries", nargs="+", default=["day", "all"], choices=QUERIES,
                    help="queries run on by_date_zone (every read re-lists ~10k+ files, so "
                         "this layout is slow by design; keep the list short)")
    ap.add_argument("--queries", nargs="+", default=list(QUERIES), choices=QUERIES)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--drop-caches", action="store_true")
    ap.add_argument("--checks-only", action="store_true")
    a = ap.parse_args()

    def queries_for(layout):
        return [q for q in a.queries if layout != "by_date_zone" or q in a.hurt_queries]

    cfg = load_config(a.config, a.set)
    spark = get_spark(cfg, "exp2-partition-pruning")
    spark.conf.set("spark.sql.adaptive.enabled", "false")              # set explicitly
    spark.conf.set("spark.sql.parquet.filterPushdown", "true")         # default, stated
    res_dir = cfg["paths"]["results_dir"]
    plan_dir = os.path.join(res_dir, "exp2_plans")
    os.makedirs(plan_dir, exist_ok=True)

    layout_rows, rows, checks = [], [], []

    def check(name, ok, detail=""):
        checks.append({"test": name, "result": "PASS" if ok else "FAIL", "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    for scale in a.scales:
        layouts = [l for l in LAYOUTS if l != "by_date_zone" or scale in (a.hurt_scales or [])]
        lstats = build_layouts(spark, cfg, scale, layouts, a.rebuild)
        if lstats is None:
            continue
        layout_rows += [lstats[l] for l in layouts]
        leaf = {l: dir_stats(layout_dir(cfg, scale, l))["leaf_dirs"] for l in layouts}

        # ---------------- correctness test cases (cheap, run once per scale)
        print(f"\n[exp2] correctness checks, scale {scale}")
        ladder_n = spark.read.parquet(ladder_path(cfg, scale)).count()
        for l in layouts:
            n = spark.read.schema(SCHEMA).parquet(layout_dir(cfg, scale, l)).count()
            check(f"T1 row count preserved s={scale} {l}", n == ladder_n, f"{n} vs ladder {ladder_n}")
        for q in a.queries:
            results = {}
            for l in [l for l in layouts if q in queries_for(l)]:
                r = make_query(spark, layout_dir(cfg, scale, l), cfg, q).collect()[0]
                results[l] = (r["n_trips"], r["sum_duration"] or 0.0)
            ref = results["flat"]
            same = all(v[0] == ref[0] and math.isclose(v[1], ref[1], rel_tol=1e-9, abs_tol=1e-6)
                       for v in results.values())
            check(f"T2 same answer on every layout s={scale} q={q}", same,
                  "; ".join(f"{l}={v[0]}" for l, v in results.items()))
        for l in layouts:
            if not PARTITION_COLS[l]:
                continue
            for q in queries_for(l):
                pf, _ = plan_filters(explain_formatted(make_query(spark, layout_dir(cfg, scale, l), cfg, q)))
                if date_window(cfg, q):
                    check(f"T3 PartitionFilters present s={scale} {l} q={q}", "pickup_date" in pf, pf[:80])
                else:
                    check(f"T4 no date PartitionFilters s={scale} {l} q={q}", "pickup_date" not in pf, pf[:80] or "[]")
        if a.checks_only:
            continue

        # ---------------- timed queries
        print(f"\n[exp2] timed queries, scale {scale}")
        for l in layouts:
            path = layout_dir(cfg, scale, l)
            for q in queries_for(l):
                plan, p_s = plan_and_planning_time(spark, path, cfg, q,
                                                   repeats=1 if l == "by_date_zone" else 3)
                with open(os.path.join(plan_dir, f"s{scale}_{l}_{q}.txt"), "w") as f:
                    f.write(plan)
                pf, pushed = plan_filters(plan)
                res = run_benchmark(
                    f"exp2/{q}/s{scale}/{l}", spark, cfg,
                    build=lambda s, p=path, qq=q: make_query(s, p, cfg, qq),
                    before_each=drop_os_cache if a.drop_caches else None,
                    params={"experiment": "exp2", "phase": "query", "layout": l, "query": q,
                            "scale_months": scale, "cold_cache": a.drop_caches})
                m = last_scan_metrics(spark)
                row = {"scale_months": scale, "layout": l, "query": q,
                       "median_s": round(res["median_s"], 3), "min_s": round(res["min_s"], 3),
                       "max_s": round(res["max_s"], 3), "plan_s": round(p_s, 3),
                       "files_read": m.get("files_read"), "files_total": lstats[l]["n_files"],
                       "partitions_read": m.get("partitions_read"),
                       "partitions_total": lstats[l]["n_partition_dirs"],
                       "size_files_read_bytes": m.get("size_files_read_bytes"),
                       "input_bytes": res.get("input_bytes"),
                       "dataset_bytes": int(lstats[l]["total_mb"] * 2**20),
                       "partition_filters": pf, "pushed_filters": pushed}
                rows.append(row)
                print(f"  {l:14s} {q:8s} median={row['median_s']:7.3f}s plan={row['plan_s']:.3f}s "
                      f"files={fmt_int(row['files_read'])}/{row['files_total']} "
                      f"parts={fmt_int(row['partitions_read'])}/{row['partitions_total']} "
                      f"opened={fmt_mb(row['size_files_read_bytes'])} MB read={fmt_mb(row['input_bytes'])} MB")
                if PARTITION_COLS[l] and row["partitions_read"] is not None:
                    exp_p = expected_partitions(leaf[l], cfg, q)
                    check(f"T5 partitions read == expected s={scale} {l} q={q}",
                          int(row["partitions_read"]) == exp_p,
                          f"{fmt_int(row['partitions_read'])} vs {exp_p}")

    # ---------------- write outputs
    def write_csv(name, data, fields):
        out = os.path.join(res_dir, name)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
        return out

    write_csv("exp2_layouts.csv", layout_rows,
              ["scale_months", "layout", "partition_cols", "write_s", "n_files",
               "n_partition_dirs", "total_mb", "avg_file_kb"])
    write_csv("exp2_checks.csv", checks, ["test", "result", "detail"])
    if rows:
        write_csv("exp2_partition_pruning.csv", rows, list(rows[0].keys()))
        write_report(os.path.join(res_dir, "exp2_report.md"), layout_rows, rows, checks)

    n_fail = sum(c["result"] == "FAIL" for c in checks)
    print(f"\n[exp2] checks: {len(checks) - n_fail} passed, {n_fail} failed")
    print(f"[exp2] results in {res_dir}: exp2_layouts.csv, exp2_partition_pruning.csv, "
          f"exp2_checks.csv, exp2_report.md, exp2_plans/")
    print("[exp2] copy them now (next run overwrites): "
          "cp results/exp2_partition_pruning.csv results/exp2_partition_pruning_$(date +%m%d).csv")
    spark.stop()


def write_report(path, layout_rows, rows, checks):
    lay = {(r["scale_months"], r["layout"]): r for r in layout_rows}
    lines = ["# Exp 2: partitioning by date (pruning) and where it hurts", "",
             "## Layouts", "",
             "| Scale (months) | Layout | Partition cols | Write (s) | Files | Folders | Size (MB) | Avg file (KB) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in layout_rows:
        lines.append(f"| {r['scale_months']} | {r['layout']} | {r['partition_cols']} | {r['write_s']} | "
                     f"{r['n_files']} | {r['n_partition_dirs']} | {r['total_mb']} | {r['avg_file_kb']} |")
    for scale in sorted({r["scale_months"] for r in rows}):
        lines += ["", f"## Queries, scale {scale} months (median of timed runs)", "",
                  "| Query | Layout | Folders read / total | Files read / total | MB in files opened "
                  "| MB actually read | Runtime (s) | Planning (s) | What's happening |",
                  "|---|---|---|---|---|---|---|---|---|"]
        srows = [r for r in rows if r["scale_months"] == scale]
        for q in QUERIES:
            flat_row = next((r for r in srows if r["query"] == q and r["layout"] == "flat"), None)
            for r in [r for r in srows if r["query"] == q]:
                L = lay[(scale, r["layout"])]
                folders = (f"{fmt_int(r['partitions_read'])}/{r['partitions_total']}"
                           if r["partitions_total"] else "-")
                lines.append(f"| {q} | {r['layout']} | {folders} | {fmt_int(r['files_read'])}/{r['files_total']} | "
                             f"{fmt_mb(r['size_files_read_bytes'])} | {fmt_mb(r['input_bytes'])} | {r['median_s']} | {r['plan_s']} | "
                             f"{explain_row(r, L, flat_row)} |")
    n_fail = sum(c["result"] == "FAIL" for c in checks)
    lines += ["", f"## Test cases: {len(checks) - n_fail} passed, {n_fail} failed", "",
              "| Test | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c['test']} | {c['result']} | {c['detail'].replace('|', '/')} |" for c in checks]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
