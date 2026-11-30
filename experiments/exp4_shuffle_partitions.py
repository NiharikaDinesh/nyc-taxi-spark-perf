"""Exp 4 (P2, run FIRST): sweep spark.sql.shuffle.partitions on join / groupBy / window,
at two data sizes, AQE off and on. The best value becomes the shared default in config.yaml.

  python -m experiments.exp4_shuffle_partitions --scales 1 3
  python -m experiments.exp4_shuffle_partitions --scales 1 --partitions 8 32 200 --set spark.master=local[4]

Notes for the "why" paragraph:
  * The join query forces a sort-merge join (threshold -1): the 265-row zone table would
    otherwise be broadcast and there would be no shuffle to tune.
  * With AQE on, Spark starts with N partitions and coalesces small ones at runtime, so
    results flatten out. That itself is a finding: compare against AQE off.
  * Look at Exchange nodes / task counts in the Spark UI (SQL tab) for the evidence.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
from collections import defaultdict

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common import get_spark, load_config
from src.harness import run_benchmark
from src.pipeline import load_scale
from src.stages.joins import add_zones

QUERIES = ("join", "groupby", "window")


def make_query(spark, cfg, scale, query):
    base = load_scale(spark, cfg, scale)
    if query == "join":
        c = copy.deepcopy(cfg)
        c["join"]["strategy"] = "sortmerge"
        return add_zones(spark, base, c).select("pu_borough", "do_borough", "duration_min")
    if query == "groupby":
        return base.groupBy("pu_id", F.hour("pickup_ts").alias("hour")).agg(
            F.count("*").alias("n"), F.avg("duration_min").alias("avg_dur"))
    if query == "window":
        w = Window.partitionBy("pu_id").orderBy("pickup_ts").rowsBetween(-50, 0)
        return base.withColumn("rolling_avg_dur", F.avg("duration_min").over(w))
    raise ValueError(query)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--partitions", type=int, nargs="+", default=[8, 16, 32, 64, 100, 200, 400])
    ap.add_argument("--aqe", nargs="+", default=["false", "true"])
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    spark = get_spark(cfg, "exp4-shuffle-partitions")
    default_thr = cfg["spark"]["auto_broadcast_threshold"]

    rows = []
    for scale in a.scales:
        for aqe in a.aqe:
            for query in QUERIES:
                for p in a.partitions:
                    spark.conf.set("spark.sql.shuffle.partitions", str(p))
                    spark.conf.set("spark.sql.adaptive.enabled", aqe)
                    spark.conf.set("spark.sql.autoBroadcastJoinThreshold",
                                   "-1" if query == "join" else str(default_thr))
                    res = run_benchmark(
                        f"exp4/{query}/s{scale}/aqe={aqe}/p={p}", spark, cfg,
                        build=lambda s, q=query, sc=scale: make_query(s, cfg, sc, q),
                        params={"experiment": "exp4", "query": query, "scale_months": scale,
                                "aqe": aqe, "shuffle_partitions": p},
                    )
                    rows.append(res)
                    print(f"{query:8s} s={scale:<3d} aqe={aqe:5s} p={p:<4d} median={res['median_s']:.2f}s")

    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    out = os.path.join(cfg["paths"]["results_dir"], "exp4_shuffle_partitions.csv")
    fields = ["query", "scale_months", "aqe", "shuffle_partitions", "median_s", "min_s", "max_s",
              "shuffle_read_bytes", "shuffle_write_bytes", "memory_spilled_bytes", "disk_spilled_bytes"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    best = defaultdict(list)
    for r in rows:
        best[(r["query"], r["scale_months"], r["aqe"])].append(r)
    print("\nBest shuffle_partitions per (query, scale, aqe):")
    for k, rs in sorted(best.items()):
        b = min(rs, key=lambda r: r["median_s"])
        d200 = next((r for r in rs if r["shuffle_partitions"] == 200), None)
        extra = f"  (200 -> {d200['median_s']:.2f}s)" if d200 else ""
        print(f"  {k}: p={b['shuffle_partitions']} {b['median_s']:.2f}s{extra}")
    print(f"\nResults: {out}\nNext: put the recommended value into config.yaml -> spark.shuffle_partitions")
    spark.stop()


if __name__ == "__main__":
    main()
