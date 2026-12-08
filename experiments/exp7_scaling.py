"""Exp 7 : Scaling with data size and number of cores

In this experiment we want to see how the pipeline's runtime changes when we add more data and more cores:
- Data size: 1, 3, 6 and 12 months of NYC taxi trips
- Cores: 1, 2 and 4 (local[1], local[2], local[4])

For every combination, the script trains the full pipeline (Linear Regression)
using the team's benchmark harness (1 warm-up run + 3 timed runs, median kept).

Since Spark fixes the number of cores when the session starts, the script has to be run once per core count:
  python -m experiments.exp7_scaling --set spark.master=local[1]
  python -m experiments.exp7_scaling --set spark.master=local[2]
  python -m experiments.exp7_scaling --set spark.master=local[4]

Output: The output is saved in results/exp7_cores<N>.csv, one row per data size.
Speedup and efficiency are calculated afterwards in scripts/analyze_exp7.py.
"""
from __future__ import annotations

import argparse
import csv
import os

from src.common import cores_from_master, get_spark, load_config
from src.harness import run_benchmark
from src.pipeline import run_once

# format of the results csv
FIELDS = ["scale_months", "cores", "median_s", "min_s", "max_s",
          "ret_prep_s", "ret_train_s", "ret_rmse",
          "input_bytes", "shuffle_read_bytes", "memory_spilled_bytes",
          "disk_spilled_bytes", "executor_run_time_ms"]


def main():
    # read the options from the command line
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 3, 6, 12])
    ap.add_argument("--model", choices=["lr", "gbt"], default="lr")
    a = ap.parse_args()

    # start Spark with the team's shared settings and check how many cores it is using
    cfg = load_config(a.config, a.set)
    spark = get_spark(cfg, "exp7-scaling")
    cores = cores_from_master(spark.sparkContext.master)

    # run the full pipeline on each data size
    rows = []
    for scale in a.scales:
        res = run_benchmark(
            f"exp7/{a.model}/s{scale}/cores={cores}", spark, cfg,
            action=lambda s, sc=scale: run_once(s, cfg, sc, a.model),
            params={"experiment": "exp7", "scale_months": scale, "cores": cores, "model": a.model},
        )
        rows.append(res)
        print(f"cores={cores} scale={scale:<3d} median={res['median_s']:.2f}s "
              f"train={res.get('ret_train_s', 0):.2f}s rmse={res.get('ret_rmse', 0):.3f}")

    # save one row per data size
    # made the file names include the number of cores so the runs don't overwrite each other.
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    out = os.path.join(cfg["paths"]["results_dir"], f"exp7_cores{cores}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nResults: {out}")
    spark.stop()


if __name__ == "__main__":
    main()
