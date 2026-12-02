"""Exp 2 (P1): partition pruning. Does partitionBy(date) let queries skip data, and when does partitioning hurt?

Layouts (all written from the same ladder data, all Parquet+snappy):
  flat         8 files, rows shuffled across files (no date locality)         -> cannot skip anything
  date         partitionBy(pickup_date), one file per day                      -> the good case
  bad          partitionBy(pu_id, pickup_date), one file per (zone, day)      -> high cardinality: many tiny files
  flat_sorted  8 files range-partitioned + sorted by date (opt-in: --layouts) -> parquet min/max stats can skip row groups

Queries (3 columns: pickup_date, pu_id, duration_min), all filter on pickup_date:
  day / week / month / all  -> groupBy(pu_id).agg(count, avg(duration_min))

Evidence per (layout, query): runtime (median of timed runs), bytes read (Spark stage inputBytes), files read and
partitions read (Spark's own scan metrics, via the REST API), the expected files/partitions from the filesystem, and
the PartitionFilters line of the plan.

  python -m experiments.exp2_partition_pruning --scale 3
  python -m experiments.exp2_partition_pruning --scale 3 --skip-write            # reuse layouts already on disk
  python -m experiments.exp2_partition_pruning --scale 1 --set harness.warmup_runs=0 --set harness.timed_runs=1   # dry run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.request

from pyspark.sql import functions as F

from src.common import get_spark, load_config
from src.fsutil import expected_scan, layout_stats, parse_metric_int, parse_partition_filters
from src.harness import explain_formatted, noop_write, run_benchmark
from src.stages.ingest_clean import ladder_path

# Dates live inside January 2024 so every scale >= 1 contains them. (lo, hi) inclusive; None = no filter.
QUERIES = {
    "day": ("2024-01-15", "2024-01-15"),
    "week": ("2024-01-15", "2024-01-21"),
    "month": ("2024-01-01", "2024-01-31"),
    "all": (None, None),
}
DEFAULT_LAYOUTS = ["flat", "date", "bad"]


# ------------------------------------------------------------------ layouts
def layout_path(cfg: dict, layout: str, scale: int) -> str:
    base = os.path.join(os.path.dirname(cfg["paths"]["ladder_dir"]), "exp2")
    return os.path.join(base, f"{layout}_s{scale:02d}")


def write_layout(spark, cfg, layout: str, scale: int, n_flat: int) -> float:
    """Write one layout from the ladder data. Returns write seconds (single run, includes the shuffle)."""
    df = spark.read.parquet(ladder_path(cfg, scale))
    out = layout_path(cfg, layout, scale)
    t0 = time.perf_counter()
    if layout == "flat":
        df.repartition(n_flat).write.mode("overwrite").parquet(out)
    elif layout == "flat_sorted":
        (df.repartitionByRange(n_flat, "pickup_date", "pickup_ts")
           .sortWithinPartitions("pickup_date", "pickup_ts")
           .write.mode("overwrite").parquet(out))
    elif layout == "date":
        # repartition on the partition column first: exactly one file per day (the best case for partitioning)
        df.repartition("pickup_date").write.mode("overwrite").partitionBy("pickup_date").parquet(out)
    elif layout == "bad":
        # ~260 zones x ~90 days = tens of thousands of directories/files, each a few KB
        df.repartition("pu_id", "pickup_date").write.mode("overwrite").partitionBy("pu_id", "pickup_date").parquet(out)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    return time.perf_counter() - t0


def make_query(spark, path: str, qname: str):
    """Built fresh on every run, so each run pays file listing / partition discovery like a real job."""
    lo, hi = QUERIES[qname]
    df = spark.read.parquet(path)
    if lo is not None:
        df = df.filter(F.col("pickup_date").between(F.to_date(F.lit(lo)), F.to_date(F.lit(hi))))
    return df.groupBy("pu_id").agg(F.count("*").alias("n"), F.avg("duration_min").alias("avg_dur"))


# ------------------------------------------------------------------ Spark-reported scan metrics
def _api(sc, path: str):
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}"
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=30) as r:
        return json.load(r)


def probe_scan(spark, df) -> dict:
    """Run the query once and read the Parquet scan node's metrics from the SQL REST endpoint."""
    sc = spark.sparkContext
    empty = {"spark_files_read": None, "spark_partitions_read": None}
    try:
        before = max([e["id"] for e in _api(sc, "sql?length=100000")] or [-1])
        noop_write(df)
        found = {}
        for e in _api(sc, "sql?details=true&planDescription=false&length=100000"):
            if e["id"] <= before:
                continue
            for node in e.get("nodes", []):
                if node["nodeName"].startswith("Scan parquet"):
                    for m in node.get("metrics", []):
                        found[m["name"]] = parse_metric_int(m["value"])
        return {"spark_files_read": found.get("number of files read"),
                "spark_partitions_read": found.get("number of partitions read")}
    except Exception as e:  # keep going: the benchmark itself does not depend on this
        print(f"  [warn] could not read scan metrics from the REST API: {e}")
        return empty


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scale", type=int, default=3, help="ladder rung (months) to start from")
    ap.add_argument("--layouts", nargs="+", default=DEFAULT_LAYOUTS, choices=DEFAULT_LAYOUTS + ["flat_sorted"])
    ap.add_argument("--queries", nargs="+", default=list(QUERIES), choices=list(QUERIES))
    ap.add_argument("--n-flat", type=int, default=8, help="number of files in the flat layouts")
    ap.add_argument("--skip-write", action="store_true", help="reuse layouts already on disk")
    ap.add_argument("--no-verify", action="store_true", help="skip the cross-layout result check")
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    if not os.path.isdir(ladder_path(cfg, a.scale)):
        raise SystemExit(f"{ladder_path(cfg, a.scale)} not found. Run: python scripts/build_data.py --scales {a.scale}")
    spark = get_spark(cfg, "exp2-partition-pruning")
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)

    # 1) write layouts + layout stats
    layout_rows = []
    for layout in a.layouts:
        path = layout_path(cfg, layout, a.scale)
        write_s = None
        if not a.skip_write:
            print(f"[write] {layout} -> {path}")
            write_s = write_layout(spark, cfg, layout, a.scale, a.n_flat)
        st = layout_stats(path)
        row = {"layout": layout, "scale_months": a.scale, "write_s": None if write_s is None else round(write_s, 2),
               "files": st["files"], "partitions": st["dirs"], "size_mb": round(st["bytes"] / 2**20, 1),
               "avg_file_kb": st["avg_file_kb"]}
        layout_rows.append(row)
        print(f"        {row}")

    # 2) correctness: every layout must return identical results for every query
    if not a.no_verify:
        for q in a.queries:
            counts = {}
            for layout in a.layouts:
                r = make_query(spark, layout_path(cfg, layout, a.scale), q).agg(
                    F.sum("n").alias("rows"), F.round(F.sum(F.col("avg_dur") * F.col("n")), 3).alias("dur_sum")).first()
                counts[layout] = (r["rows"], r["dur_sum"])
            ok = len({v[0] for v in counts.values()}) == 1
            print(f"[verify] {q:5s} {'OK' if ok else 'MISMATCH'} {counts}")
            if not ok:
                raise SystemExit("Layouts return different row counts: stopping, the comparison would be meaningless.")

    # 3) benchmark
    rows = []
    for layout in a.layouts:
        path = layout_path(cfg, layout, a.scale)
        for q in a.queries:
            lo, hi = QUERIES[q]
            exp = expected_scan(path, lo, hi)
            build = lambda s, p=path, qq=q: make_query(s, p, qq)
            probe = probe_scan(spark, build(spark))
            filters = parse_partition_filters(explain_formatted(build(spark)))
            if probe["spark_partitions_read"] is not None and layout in ("date", "bad") \
                    and probe["spark_partitions_read"] != exp["partitions"]:
                print(f"  [warn] {layout}/{q}: Spark read {probe['spark_partitions_read']} partitions, "
                      f"filesystem says {exp['partitions']} should match")
            res = run_benchmark(
                f"exp2/{layout}/{q}/s{a.scale}", spark, cfg, build=build,
                params={"experiment": "exp2", "layout": layout, "query": q, "scale_months": a.scale,
                        "expected_partitions": exp["partitions"], "expected_files": exp["files"],
                        "expected_mb": round(exp["bytes"] / 2**20, 1), **probe,
                        "partition_filters": filters["PartitionFilters"][:250]},
            )
            rows.append(res)
            print(f"{layout:11s} {q:5s} median={res['median_s']:6.2f}s read={((res.get('input_bytes') or 0) / 2**20):8.1f}MB "
                  f"files={probe['spark_files_read']} partitions={probe['spark_partitions_read']} "
                  f"(expected {exp['files']} files / {exp['partitions']} partitions)")

    # 4) save + summary
    out = os.path.join(cfg["paths"]["results_dir"], "exp2_partition_pruning.csv")
    fields = ["layout", "query", "scale_months", "median_s", "min_s", "max_s", "input_bytes", "executor_run_time_ms",
              "spark_files_read", "spark_partitions_read", "expected_files", "expected_partitions", "expected_mb",
              "partition_filters"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lay_out = os.path.join(cfg["paths"]["results_dir"], "exp2_layouts.csv")
    with open(lay_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layout_rows[0]))
        w.writeheader()
        w.writerows(layout_rows)

    base = {r["query"]: r for r in rows if r["layout"] == a.layouts[0]}
    print(f"\nSpeedup vs '{a.layouts[0]}' (median runtime) and data read:")
    for q in a.queries:
        for r in (x for x in rows if x["query"] == q):
            sp = base[q]["median_s"] / r["median_s"]
            print(f"  {q:5s} {r['layout']:11s} {r['median_s']:6.2f}s  {sp:4.2f}x  read {((r.get('input_bytes') or 0) / 2**20):8.1f} MB")
    print(f"\nResults: {out}\n         {lay_out}")
    spark.stop()


if __name__ == "__main__":
    main()
