"""Exp 3 (P2): where does broadcasting a dimension table stop making sense?

The real zone table has 265 rows, so broadcast always wins on it. Here we join the trips (fact) to a synthetic
dimension table whose row count we grow (thousands -> millions), with payload columns. Every fact row matches exactly one
dimension row (join key = hash(trip) mod N), so the join output is the same size at every N and only the dimension size changes.

Strategies:  broadcast   forced broadcast hint
             sortmerge   autoBroadcastJoinThreshold=-1 (the plan's "force sort-merge")
             auto        Spark's default 10 MB threshold decides (shows where it flips; it estimates from on-disk Parquet size)
Each (size, strategy, AQE off/on) cell runs in its OWN process, so a broadcast that runs out of memory is recorded as a
result ("oom") instead of killing the sweep, and every cell starts from a fresh JVM (fair memory state).

Metrics per cell: runtime (median of timed runs), join strategy actually used (from the final plan), broadcast data size,
shuffle read/write bytes, spill, number of hash-partitioning Exchanges, peak process-tree RSS (memory pressure), dimension
size on disk.

  python -m experiments.exp3_broadcast_vs_sortmerge --scale 1 --sizes 10000 1000000 \\
         --set harness.warmup_runs=0 --set harness.timed_runs=1            # dry run
  python -m experiments.exp3_broadcast_vs_sortmerge --scale 1               # full sweep (all sizes, AQE off and on)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
from collections import defaultdict

from src.common import ROOT, get_spark, load_config
from src.fsutil import layout_stats, parse_size_mb
from src.harness import explain_formatted, noop_write, run_benchmark

RESULT_PREFIX = "EXP3_RESULT "
DEFAULT_SIZES = [10_000, 100_000, 250_000, 500_000, 1_000_000, 3_000_000, 10_000_000]
STRATEGIES = ["broadcast", "sortmerge", "auto"]


def ladder_path(cfg: dict, scale: int) -> str:
    from src.stages.ingest_clean import ladder_path as _ladder_path   # lazy: keeps this module importable without pyspark
    return _ladder_path(cfg, scale)


# ===================================================================== worker side (one cell = one process)
def dim_path(cfg: dict, n: int) -> str:
    return os.path.join(os.path.dirname(cfg["paths"]["ladder_dir"]), "exp3", f"dim_{n}")


def ensure_dim(spark, cfg: dict, n: int) -> str:
    """Synthetic dimension table with payload columns, written once to Parquet and reused. The hash column is
    high-entropy on purpose so Parquet cannot compress it to nothing (on-disk size ~ what Spark's planner sees)."""
    from pyspark.sql import functions as F

    path = dim_path(cfg, n)
    if os.path.isdir(path) and layout_stats(path)["files"] > 0:
        return path
    df = spark.range(n).select(
        F.col("id").alias("dim_key"),
        F.concat(F.lit("zone_"), F.col("id").cast("string")).alias("dim_name"),
        F.sha2(F.col("id").cast("string"), 256).alias("dim_hash"),
        F.sin(F.col("id") * 0.001).alias("dim_metric"),
        ((F.col("id") * 7919) % 1000003).alias("dim_code"),
    )
    df.coalesce(max(1, math.ceil(n / 2_000_000))).write.mode("overwrite").parquet(path)
    return path


def join_df(spark, cfg: dict, scale: int, n: int, strategy: str):
    from pyspark.sql import functions as F

    fact = (spark.read.parquet(ladder_path(cfg, scale))
            .select("pickup_ts", "pu_id", "do_id", "trip_distance", "duration_min")
            .withColumn("join_key", F.pmod(F.xxhash64("pickup_ts", "pu_id", "do_id", "trip_distance"), F.lit(n))))
    dim = spark.read.parquet(dim_path(cfg, n))
    if strategy == "broadcast":
        dim = F.broadcast(dim)
    # plain join + noop write: every payload column is an output column, so none is pruned out of the broadcast
    return fact.join(dim, fact["join_key"] == dim["dim_key"], "inner")


def _api(sc, path: str):
    import urllib.request

    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}"
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=60) as r:
        return json.load(r)


def summarize_plan(text: str) -> dict:
    """Which join the final plan uses and how many hash-partitioning shuffles it has. Works on both the 'formatted'
    plan (where the Exchange arguments are on a separate 'Arguments:' line) and the simple plan string."""
    join = ("BHJ" if "BroadcastHashJoin" in text else "SMJ" if "SortMergeJoin" in text else
            "SHJ" if "ShuffledHashJoin" in text else None)
    return {"join_plan": join, "n_exchanges": len(re.findall(r"hashpartitioning\(", text))}


def probe_join(spark, df) -> dict:
    """Run once, then read the FINAL plan (after AQE) and the broadcast node's metrics from the SQL REST endpoint."""
    sc = spark.sparkContext
    out = {"join_plan": None, "broadcast_mb": None, "n_exchanges": None}
    try:
        before = max([e["id"] for e in _api(sc, "sql?length=100000")] or [-1])
        noop_write(df)
        plan, node_names = "", []
        for e in _api(sc, "sql?details=true&planDescription=true&length=100000"):
            if e["id"] <= before:
                continue
            text = e.get("planDescription") or ""
            if any(k in text for k in ("BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin")):
                plan = text
            for node in e.get("nodes", []):
                node_names.append(node["nodeName"])
                if "broadcast" in node["nodeName"].lower() and "exchange" in node["nodeName"].lower():
                    for m in node.get("metrics", []):
                        if "data size" in m["name"].lower():
                            out["broadcast_mb"] = parse_size_mb(m["value"])
        if plan:
            out.update(summarize_plan(plan))
        if out["join_plan"] == "BHJ" and out["broadcast_mb"] is None:
            out["rest_debug"] = ("no readable 'data size' metric; REST nodes seen: " + ", ".join(node_names))[:400]
    except Exception as e:
        print(f"[warn] could not read plan/metrics from REST: {e}", file=sys.stderr)
    return out


class PeakRSS(threading.Thread):
    """Samples the resident memory of this process and its children (the Spark JVM) every 0.2 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self._stop_evt = threading.Event()

    def run(self):
        try:
            import psutil
        except ImportError:
            return
        me = psutil.Process()
        while not self._stop_evt.is_set():
            try:
                self.peak = max(self.peak, me.memory_info().rss +
                                sum(c.memory_info().rss for c in me.children(recursive=True)))
            except Exception:
                pass
            self._stop_evt.wait(0.2)

    def stop(self) -> float:
        self._stop_evt.set()
        self.join(timeout=2)
        return round(self.peak / 2**20, 1)


def classify_error(msg: str) -> str:
    low = msg.lower()
    if "outofmemory" in low or "not enough memory" in low or "java heap space" in low or "gc overhead" in low:
        return "oom"
    if "could not execute broadcast" in low or ("broadcast" in low and ("timeout" in low or "timed out" in low)):
        return "broadcast_timeout"
    return "error"


def run_worker(a) -> None:
    n, strategy, aqe = a.sizes[0], a.strategies[0], a.aqe[0]
    over = list(a.set) + [f"spark.aqe={aqe}"]
    if strategy == "sortmerge":
        over.append("spark.auto_broadcast_threshold=-1")
    cfg = load_config(a.config, over)
    spark = get_spark(cfg, f"exp3-{strategy}-{n}")
    sampler = PeakRSS()
    sampler.start()
    out = {"dim_rows": n, "strategy": strategy, "aqe": aqe, "status": "ok"}
    try:
        path = ensure_dim(spark, cfg, n)
        out["dim_disk_mb"] = round(layout_stats(path)["bytes"] / 2**20, 2)
        build = lambda s: join_df(s, cfg, a.scale, n, strategy)  # noqa: E731
        plan0 = explain_formatted(build(spark))
        probe = probe_join(spark, build(spark))
        res = run_benchmark(
            f"exp3/{strategy}/n={n}/aqe={aqe}/s{a.scale}", spark, cfg, build=build,
            params={"experiment": "exp3", "strategy": strategy, "dim_rows": n, "aqe": aqe,
                    "scale_months": a.scale, **{k: v for k, v in probe.items() if v is not None}},
        )
        out.update(probe)
        out["initial_plan_has_bhj"] = "BroadcastHashJoin" in plan0
        for k in ("median_s", "min_s", "max_s", "shuffle_read_bytes", "shuffle_write_bytes",
                  "memory_spilled_bytes", "disk_spilled_bytes", "input_bytes"):
            out[k] = res.get(k)
    except Exception as e:  # an OOM in a broadcast is a RESULT, not a crash of the sweep
        out["status"] = classify_error(str(e))
        out["error"] = re.sub(r"\s+", " ", str(e))[:300]
    finally:
        out["peak_rss_mb"] = sampler.stop()
        print(RESULT_PREFIX + json.dumps(out, default=str), flush=True)
        try:
            spark.stop()
        except Exception:
            pass


# ===================================================================== parent side (sweep + summary)
def run_cell(a, n: int, strategy: str, aqe: str) -> dict:
    cmd = [sys.executable, "-m", "experiments.exp3_broadcast_vs_sortmerge", "--worker",
           "--scale", str(a.scale), "--sizes", str(n), "--strategies", strategy, "--aqe", aqe]
    for s in a.set:
        cmd += ["--set", s]
    if a.config:
        cmd += ["--config", a.config]
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    timed_out = False
    try:
        text, _ = p.communicate(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(p.pid, signal.SIGKILL)
        text, _ = p.communicate()
    for line in reversed(text.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    tail = " | ".join(text.strip().splitlines()[-4:])[:300]
    status = "timeout" if timed_out else ("killed" if p.returncode == -9 else "crashed")
    return {"dim_rows": n, "strategy": strategy, "aqe": aqe, "status": status,
            "error": f"exit={p.returncode} {tail}"}


def fmt_cell(r: dict | None) -> str:
    if r is None:
        return "-"
    if r["status"] != "ok":
        return r["status"].upper()
    return f"{r['median_s']:.1f}s {r.get('join_plan') or '?'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scale", type=int, default=1, help="ladder rung for the fact table (months)")
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES, help="dimension table row counts")
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    ap.add_argument("--aqe", nargs="+", default=["false", "true"])
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per cell before it is killed")
    ap.add_argument("--no-skip", action="store_true", help="keep running larger sizes after a strategy has failed")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        run_worker(a)
        return

    cfg = load_config(a.config, a.set)
    if not os.path.isdir(ladder_path(cfg, a.scale)):
        raise SystemExit(f"{ladder_path(cfg, a.scale)} not found. Run: python scripts/build_data.py --scales {a.scale}")

    rows, failed = [], set()
    for aqe in a.aqe:
        for n in sorted(a.sizes):
            for strategy in a.strategies:
                if (strategy, aqe) in failed and not a.no_skip:
                    rows.append({"dim_rows": n, "strategy": strategy, "aqe": aqe, "status": "skipped"})
                    print(f"aqe={aqe:5s} n={n:>10,d} {strategy:9s} skipped (smaller size already failed)")
                    continue
                r = run_cell(a, n, strategy, aqe)
                rows.append(r)
                if r["status"] != "ok":
                    failed.add((strategy, aqe))
                print(f"aqe={aqe:5s} n={n:>10,d} {strategy:9s} {fmt_cell(r):14s} "
                      f"dim_disk={r.get('dim_disk_mb', '?')}MB bcast={r.get('broadcast_mb')} "
                      f"shuffle_w={((r.get('shuffle_write_bytes') or 0) / 2**20):.0f}MB peak_rss={r.get('peak_rss_mb')}MB"
                      + (f"  [{r.get('error', '')[:120]}]" if r["status"] != "ok" else ""), flush=True)

    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    out = os.path.join(cfg["paths"]["results_dir"], "exp3_broadcast_vs_sortmerge.csv")
    fields = ["dim_rows", "strategy", "aqe", "status", "median_s", "min_s", "max_s", "join_plan", "initial_plan_has_bhj",
              "broadcast_mb", "dim_disk_mb", "shuffle_read_bytes", "shuffle_write_bytes", "memory_spilled_bytes",
              "disk_spilled_bytes", "n_exchanges", "peak_rss_mb", "error"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    for aqe in a.aqe:
        print(f"\n=== AQE {aqe}: median runtime and join actually used (BHJ=broadcast, SMJ=sort-merge) ===")
        print(f"{'dim rows':>12s} {'disk MB':>8s} " + " ".join(f"{s:>16s}" for s in a.strategies))
        by = {(r["dim_rows"], r["strategy"]): r for r in rows if r["aqe"] == aqe}
        for n in sorted(a.sizes):
            disk = next((r.get("dim_disk_mb") for s in a.strategies if (r := by.get((n, s))) and r.get("dim_disk_mb")), "?")
            print(f"{n:>12,d} {disk!s:>8s} " + " ".join(f"{fmt_cell(by.get((n, s))):>16s}" for s in a.strategies))
        if "broadcast" in a.strategies and "sortmerge" in a.strategies:
            cross = None
            for n in sorted(a.sizes):
                b, s = by.get((n, "broadcast")), by.get((n, "sortmerge"))
                if b and s and s["status"] == "ok" and (b["status"] not in ("ok", "skipped") or
                                                        (b["status"] == "ok" and b["median_s"] > s["median_s"])):
                    cross = n
                    break
            print(f"  -> forced broadcast first loses to (or fails against) sort-merge at: "
                  f"{f'{cross:,d} rows' if cross else 'no crossover in the tested range'}")
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()
