"""Exp 8 : Spark vs pandas. 

In this experiment we want to answer 2 questions : 
1. At what data size does Spark become faster than pandas?
2. At what data size does pandas run out of memory?

pandas runs the same pipeline as Spark (src/pandas_baseline.py: load the data, join the zones,
make the features, train Linear Regression), but only on one core.

How to run the script : 
  python -m experiments.exp8_spark_vs_pandas -> this runs pandas at 1, 3, 6, 12 months + Spark startup
  python -m experiments.exp8_spark_vs_pandas --scales 1 3

Each data size runs in its own process, so if pandas runs out of memory on one size, only that
size fails. It gets saved as "oom" and the bigger sizes are skipped.

For Spark, we reuse the times from Exp 7 (results/exp7_cores1.csv and exp7_cores4.csv), so Exp 7
has to be run first. Those times don't include starting Spark, so we also measure the startup time
here and report Spark's time both with and without it.

Output:
- results/exp8_spark_vs_pandas.csv : time, memory and status for pandas, Spark 1 core and Spark 4 cores
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

from src.common import load_config

# format of the results csv
FIELDS = ["scale_months", "engine", "cores", "status", "median_s", "with_startup_s", "peak_rss_mb", "rmse"]


# helper functions : each one runs in its own process

# runs the pandas pipeline on one data size and prints the result
def worker_pandas(cfg: dict, scale: int) -> None:
    from src.harness import run_python_benchmark
    from src.pandas_baseline import run_once

    res = run_python_benchmark(
        f"exp8/pandas/lr/s{scale}", cfg, lambda: run_once(cfg, scale, "lr"),
        params={"experiment": "exp8", "engine": "pandas", "scale_months": scale, "model": "lr"},
    )
    print("RESULT " + json.dumps(res, default=str))

# measures how long it takes to start Spark from scratch
def worker_startup(cfg: dict) -> None:
    t0 = time.perf_counter()
    from src.common import get_spark

    spark = get_spark(cfg, "exp8-startup")
    spark.range(1).count()  # first job, so the session is fully ready
    secs = time.perf_counter() - t0
    spark.stop()
    print("RESULT " + json.dumps({"startup_s": secs}))

# Runs this same script in a new process and reads back its result. 
# This function returns the exit code, the result (None if it failed) and the end of its output.
def run_child(extra_args: list[str]):
    cmd = [sys.executable, "-m", "experiments.exp8_spark_vs_pandas"] + extra_args
    p = subprocess.run(cmd, capture_output=True, text=True)
    res = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[len("RESULT "):])
    return p.returncode, res, (p.stdout + p.stderr)[-2000:]


def main():
    # read the options from the command line
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 3, 6, 12])
    ap.add_argument("--startup-runs", type=int, default=3)
    ap.add_argument("--worker", choices=["pandas", "startup"], help=argparse.SUPPRESS)
    ap.add_argument("--scale", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)

    # if this is a helper process, just do that one job and stop
    if a.worker == "pandas":
        return worker_pandas(cfg, a.scale)
    if a.worker == "startup":
        return worker_startup(cfg)

    passthru = (["--config", a.config] if a.config else []) + [x for s in a.set for x in ("--set", s)]
    results_dir = cfg["paths"]["results_dir"]

    # Step 1: measure Spark's startup time. We do this 3 times and we keep the median.
    starts = []
    for i in range(a.startup_runs):
        rc, res, tail = run_child(["--worker", "startup"] + passthru)
        if rc == 0 and res:
            starts.append(res["startup_s"])
            print(f"spark startup run {i + 1}: {res['startup_s']:.2f}s")
        else:
            print(f"spark startup run {i + 1} failed (exit {rc}):\n{tail}")
    startup = statistics.median(starts) if starts else None

    # Step 2: load Spark's pipeline times from Exp 7 (1 core and 4 cores)
    rows = []
    for cores in (1, 4):
        path = os.path.join(results_dir, f"exp7_cores{cores}.csv")
        if not os.path.exists(path):
            sys.exit(f"Missing {path}: run Exp 7 first.")
        with open(path) as f:
            for r in csv.DictReader(f):
                scale = int(r["scale_months"])
                if scale not in a.scales:
                    continue
                med = float(r["median_s"])
                rows.append({"scale_months": scale, "engine": f"spark_{cores}core", "cores": cores, "status": "ok",
                             "median_s": med, "with_startup_s": med + startup if startup else "",
                             "peak_rss_mb": "", "rmse": r.get("ret_rmse", "")})

    # Step 3: run pandas from the smallest data size up, each size in its own process
    failed = False
    for scale in sorted(a.scales):
        row = {"scale_months": scale, "engine": "pandas", "cores": 1}
        if failed:
            rows.append({**row, "status": "skipped"})
            print(f"pandas scale={scale}: skipped (a smaller size already failed)")
            continue
        t0 = time.perf_counter()
        rc, res, tail = run_child(["--worker", "pandas", "--scale", str(scale)] + passthru)
        if rc == 0 and res:
            rows.append({**row, "status": "ok", "median_s": res["median_s"], "with_startup_s": res["median_s"],
                         "peak_rss_mb": res.get("ret_peak_rss_mb", ""), "rmse": res.get("ret_rmse", "")})
            print(f"pandas scale={scale:<3d} median={res['median_s']:.2f}s "
                  f"peak_mem={res.get('ret_peak_rss_mb', 0):.0f}MB rmse={res.get('ret_rmse', 0):.3f}")
        else:
            # if we see exit code -9, it means Ubuntu killed the process because it ran out of memory
            status = "oom" if rc == -9 or "MemoryError" in tail else f"error({rc})"
            rows.append({**row, "status": status})
            print(f"pandas scale={scale}: FAILED ({status}) after {time.perf_counter() - t0:.0f}s. End of its output:\n"
                  f"{tail[-800:]}")
            failed = True

    # save everything into one csv
    os.makedirs(results_dir, exist_ok=True)
    out = os.path.join(results_dir, "exp8_spark_vs_pandas.csv")
    rows.sort(key=lambda r: (r["scale_months"], r["engine"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nSpark cold startup (median of {len(starts)}): {startup:.2f}s" if startup else "\nSpark startup not measured")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
