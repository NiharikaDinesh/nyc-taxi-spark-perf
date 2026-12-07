"""Exp 6 (P3): caching the feature DataFrame before training.

Question: when does caching (persist) the training DataFrame speed up the pipeline, what does it cost
(time to build the cache, memory, disk), and what happens when it does not fit in memory?

For every scale in --scales and every workload in --workloads it compares cache levels
(--levels, default: none, MEMORY_ONLY, MEMORY_AND_DISK, DISK_ONLY):

  workloads
    lr        fit ONE Linear Regression
    gbt       fit ONE Gradient-Boosted Trees model (20 trees, depth 5 from config.yaml)
    lr_sweep  fit FIVE Linear Regressions (regParam 0, 0.01, 0.1, 0.5, 1.0): the same DataFrame is
              reused by 5 separate training jobs, like hyperparameter tuning

  one run = clear cache -> [persist + count() to build the cache] -> train workload -> RMSE on test
  The harness does 1 warm-up + 3 timed runs (median) and logs everything to MLflow.

What is recorded per (scale, workload, level):
  cache_s           time to build the cache (persist + count). 0 for none.
  train_s           time to train the workload (the thing caching is supposed to speed up)
  total_s           cache_s + train_s (the honest comparison: is the cache worth building?)
  cache_mem_mb      memory used by the cached DataFrame (Spark UI Storage tab, via REST)
  cache_disk_mb     disk used by the cached DataFrame
  cached_fraction   cached partitions / all partitions (below 1.0 = did not fit)
  train_stages      Spark stages run during training (more stages = more passes over the data)
  train_task_s      total task time during training (CPU work across all cores)
  train_spill_mb    memory + disk spill during training
  rmse              must be identical for every cache level (caching must not change results)
  storage_mem_mb    total storage memory Spark has (context for "did it fit?")

Outputs (copy them after each run, the next run overwrites them):
  results/exp6_caching.csv, results/exp6_checks.csv, results/exp6_report.md, results/exp6_plans/

Run from the repo root (venv active):
  # dry run: 0 warm-up, 1 timed run, LR only
  python -m experiments.exp6_caching --scales 1 --workloads lr lr_sweep --set harness.warmup_runs=0 --set harness.timed_runs=1
  # real run (GBT is the slow part: ~1-3 min per fit at 1 month)
  nohup python -u -m experiments.exp6_caching --scales 1 > exp6_1m.log 2>&1 &

Evidence for the "why" paragraph: Spark UI (http://localhost:4040) -> Storage tab while a cached run
trains (size in memory / on disk, fraction cached); SQL tab -> the plan shows InMemoryTableScan when
the DataFrame is cached. During a GBT run with level "none" the Storage tab still shows RDDs named
"binned tree points": MLlib's GBT persists its own copy of the input.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import urllib.request

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

from src.common import get_spark, load_config
from src.harness import explain_formatted, rest_totals, run_benchmark
from src.pipeline import build_feature_df
from src.stages.features import build_ml_stages
from src.stages.models import make_estimator, split

LEVELS = {
    "none": None,
    "MEMORY_ONLY": StorageLevel.MEMORY_ONLY,
    "MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
    "DISK_ONLY": StorageLevel.DISK_ONLY,
}
WORKLOADS = ("lr", "gbt", "lr_sweep")
SWEEP_REG = (0.0, 0.01, 0.1, 0.5, 1.0)


# ============================================================ Spark REST helpers
def _rest(spark, path):
    sc = spark.sparkContext
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=20) as r:
        return json.load(r)


def n_stages(spark):
    try:
        return len(_rest(spark, "stages?status=complete"))
    except Exception:
        return None


def storage_snapshot(spark, rdd_name_hint="InMemoryTableScan"):
    """Memory/disk used by cached DataFrames (they appear as RDDs in the Storage tab)."""
    try:
        rdds = _rest(spark, "storage/rdd")
    except Exception as e:
        print(f"[exp6] WARN storage REST failed: {e}")
        return {}
    if not rdds:
        return {"cache_mem_mb": 0.0, "cache_disk_mb": 0.0, "cached_parts": 0, "total_parts": 0}
    return {"cache_mem_mb": sum(r.get("memoryUsed", 0) for r in rdds) / 2**20,
            "cache_disk_mb": sum(r.get("diskUsed", 0) for r in rdds) / 2**20,
            "cached_parts": sum(r.get("numCachedPartitions", 0) for r in rdds),
            "total_parts": sum(r.get("numPartitions", 0) for r in rdds)}


def storage_memory_mb(spark):
    try:
        ex = _rest(spark, "executors")
        return sum(e.get("maxMemory", 0) for e in ex) / 2**20
    except Exception:
        return None


# ============================================================ workloads
def train_workload(workload, train_f, cfg):
    """Returns the model whose RMSE we report (for the sweep: the regParam=0 model)."""
    label = cfg["ml"]["label_col"]
    if workload in ("lr", "gbt"):
        return make_estimator(workload, cfg).fit(train_f)
    if workload == "lr_sweep":
        first = None
        for reg in SWEEP_REG:
            m = LinearRegression(featuresCol="features", labelCol=label,
                                 maxIter=cfg["ml"]["lr"]["max_iter"], regParam=reg).fit(train_f)
            first = first or m
        return first
    raise ValueError(workload)


# ============================================================ "what's happening" text
def explain_row(r, none_row, storage_mb):
    lvl, wl = r["level"], r["workload"]
    parts = []
    if lvl == "none":
        parts.append(f"No cache: every pass over the training data re-runs the whole lineage "
                     f"(read Parquet -> zone join -> time features -> one-hot -> assemble). "
                     f"{fmt(r['train_stages'], 0)} stages ran during training.")
        if wl == "gbt":
            parts.append("GBT copes anyway: MLlib persists its own binned copy of the input "
                         "(Storage tab: 'binned tree points', MEMORY_AND_DISK), so the lineage runs about once.")
        elif wl == "lr":
            parts.append("LR with few features is solved from the normal equations, which needs only a few "
                         "passes over the data; each pass still pays for the full lineage.")
        else:
            parts.append(f"{len(SWEEP_REG)} separate fits each recompute the lineage from the Parquet files.")
        return " ".join(parts)

    frac = r.get("cached_fraction")
    parts.append(f"Cache built in {fmt(r['cache_s'], 2)}s: {fmt(r['cache_mem_mb'], 0)} MB in memory, "
                 f"{fmt(r['cache_disk_mb'], 0)} MB on disk, {fmt_pct(frac)} of partitions cached.")
    if lvl == "MEMORY_ONLY" and frac is not None and frac < 0.999:
        parts.append(f"It did not fit in storage memory (~{fmt(storage_mb, 0)} MB): the missing partitions "
                     f"are recomputed from the lineage on every pass.")
    if lvl == "DISK_ONLY":
        parts.append("Blocks are read back from local disk and deserialized on every pass: slower than "
                     "memory, but the lineage is not recomputed.")
    if lvl == "MEMORY_AND_DISK" and r.get("cache_disk_mb", 0) > 0:
        parts.append("Partitions that did not fit in memory were written to disk instead of being dropped.")
    if none_row and none_row.get("train_s") and r.get("train_s"):
        sp = none_row["train_s"] / r["train_s"]
        parts.append(f"Training {sp:.2f}x {'faster' if sp >= 1 else 'slower'} than no cache"
                     + (" (within noise)." if abs(sp - 1) < 0.1 else "."))
        tot, tot0 = r["total_s"], none_row["total_s"]
        parts.append(f"Including the time to build the cache ({tot:.2f}s vs {tot0:.2f}s), caching "
                     f"{'pays off' if tot < tot0 * 0.95 else 'does not pay off' if tot > tot0 * 1.05 else 'breaks even'} "
                     f"for this workload.")
    return " ".join(parts)


def fmt(x, nd=2):
    return "?" if x is None else f"{x:.{nd}f}"


def fmt_pct(x):
    return "?" if x is None else f"{x:.0%}"


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scales", type=int, nargs="+", default=[1])
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS), choices=WORKLOADS)
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    spark = get_spark(cfg, "exp6-caching")
    spark.conf.set("spark.sql.adaptive.enabled", "false")      # set explicitly, as in every experiment
    label = cfg["ml"]["label_col"]
    res_dir = cfg["paths"]["results_dir"]
    plan_dir = os.path.join(res_dir, "exp6_plans")
    os.makedirs(plan_dir, exist_ok=True)
    storage_mb = storage_memory_mb(spark)
    print(f"[exp6] Spark storage memory available: {fmt(storage_mb, 0)} MB "
          f"(driver memory {cfg['spark']['driver_memory']})")

    rows, checks = [], []

    def check(name, ok, detail=""):
        checks.append({"test": name, "result": "PASS" if ok else "FAIL", "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    evaluator = RegressionEvaluator(labelCol=label, predictionCol="prediction", metricName="rmse")

    for scale in a.scales:
        feats = build_feature_df(spark, cfg, scale)
        train, test = split(feats, cfg)
        # Feature pipeline (StringIndexer/OneHot/Assembler) is fitted once per scale, outside the timing:
        # the experiment isolates what happens AFTER the training DataFrame is defined.
        prep = Pipeline(stages=build_ml_stages(cfg)).fit(train)
        train_f = prep.transform(train).select("features", label)
        test_f = prep.transform(test).select("features", label)
        label_std = test.agg(F.stddev(label)).first()[0]
        n_train = train.count()
        print(f"\n[exp6] scale {scale}: {n_train} training rows, test label std {label_std:.3f}")

        # plans: cached vs not (evidence: InMemoryTableScan)
        for lvl, sl in LEVELS.items():
            if lvl not in a.levels:
                continue
            spark.catalog.clearCache()
            if sl is not None:
                train_f.persist(sl)
            # a NEW DataFrame on top of train_f: Spark looks up the cache when a plan is first analysed,
            # so explaining train_f itself would reuse a plan built before persist()
            plan = explain_formatted(train_f.select(*train_f.columns))
            with open(os.path.join(plan_dir, f"s{scale}_{lvl}.txt"), "w") as fh:
                fh.write(plan)
            cached_in_plan = "InMemoryTableScan" in plan or "InMemoryRelation" in plan
            check(f"T2 plan {'uses' if sl else 'has no'} cache s={scale} {lvl}",
                  cached_in_plan == (sl is not None), "InMemoryTableScan" if cached_in_plan else "plain scan")
            train_f.unpersist(blocking=True)

        for wl in a.workloads:
            for lvl in a.levels:
                sl = LEVELS[lvl]

                def one(_spark, sl=sl, wl=wl):
                    _spark.catalog.clearCache()
                    out = {}
                    t0 = time.perf_counter()
                    if sl is not None:
                        train_f.persist(sl)
                        train_f.count()                       # build the cache now, not during training
                    out["cache_s"] = time.perf_counter() - t0
                    snap = storage_snapshot(_spark)
                    out.update({k: v for k, v in snap.items()})
                    st0, m0 = n_stages(_spark), rest_totals(_spark)
                    t1 = time.perf_counter()
                    model = train_workload(wl, train_f, cfg)
                    out["train_s"] = time.perf_counter() - t1
                    st1, m1 = n_stages(_spark), rest_totals(_spark)
                    if st0 is not None and st1 is not None:
                        out["train_stages"] = st1 - st0
                    if "_error" not in m0 and "_error" not in m1:
                        out["train_task_s"] = (m1["executor_run_time_ms"] - m0["executor_run_time_ms"]) / 1000
                        out["train_spill_mb"] = ((m1["memory_spilled_bytes"] - m0["memory_spilled_bytes"])
                                                 + (m1["disk_spilled_bytes"] - m0["disk_spilled_bytes"])) / 2**20
                    out["total_s"] = out["cache_s"] + out["train_s"]
                    out["rmse"] = evaluator.evaluate(model.transform(test_f))
                    train_f.unpersist(blocking=True)
                    return out

                res = run_benchmark(f"exp6/{wl}/s{scale}/{lvl}", spark, cfg, action=one,
                                    params={"experiment": "exp6", "workload": wl, "cache_level": lvl,
                                            "scale_months": scale})
                g = lambda k: res.get(f"ret_{k}")
                row = {"scale_months": scale, "workload": wl, "level": lvl,
                       "cache_s": g("cache_s"), "train_s": g("train_s"), "total_s": g("total_s"),
                       "run_median_s": res["median_s"],
                       "cache_mem_mb": g("cache_mem_mb"), "cache_disk_mb": g("cache_disk_mb"),
                       "cached_fraction": (g("cached_parts") / g("total_parts"))
                       if g("total_parts") else (None if sl else 0.0),
                       "train_stages": g("train_stages"), "train_task_s": g("train_task_s"),
                       "train_spill_mb": g("train_spill_mb"), "rmse": g("rmse"),
                       "storage_mem_mb": storage_mb, "train_rows": n_train}
                rows.append(row)
                print(f"  {wl:8s} {lvl:16s} cache={fmt(row['cache_s'])}s train={fmt(row['train_s'])}s "
                      f"total={fmt(row['total_s'])}s mem={fmt(row['cache_mem_mb'], 0)}MB "
                      f"disk={fmt(row['cache_disk_mb'], 0)}MB cached={fmt_pct(row['cached_fraction'])} "
                      f"stages={fmt(row['train_stages'], 0)} rmse={fmt(row['rmse'], 4)}")

                # T3: the cache holds what the level promises
                if lvl == "none":
                    check(f"T3 nothing cached s={scale} {wl} none", (row["cached_fraction"] or 0) == 0)
                elif lvl == "MEMORY_AND_DISK":
                    check(f"T3 all partitions cached s={scale} {wl} {lvl}",
                          row["cached_fraction"] is not None and row["cached_fraction"] > 0.999,
                          fmt_pct(row["cached_fraction"]))
                elif lvl == "DISK_ONLY":
                    check(f"T3 disk only s={scale} {wl} {lvl}",
                          (row["cache_mem_mb"] or 0) < 1 and (row["cache_disk_mb"] or 0) > 0,
                          f"mem={fmt(row['cache_mem_mb'], 1)}MB disk={fmt(row['cache_disk_mb'], 1)}MB")
                elif lvl == "MEMORY_ONLY":
                    check(f"T3 something cached in memory s={scale} {wl} {lvl}",
                          (row["cache_mem_mb"] or 0) > 0, f"{fmt_pct(row['cached_fraction'])} cached")

            # T1: same RMSE whatever the cache level; T4: model beats predicting the mean
            rm = {r["level"]: r["rmse"] for r in rows if r["scale_months"] == scale and r["workload"] == wl}
            vals = [v for v in rm.values() if v is not None]
            if vals:
                same = all(math.isclose(v, vals[0], rel_tol=1e-6) for v in vals)
                check(f"T1 same RMSE for every cache level s={scale} {wl}", same,
                      "; ".join(f"{k}={v:.6f}" for k, v in rm.items() if v is not None))
                check(f"T4 model beats predicting the mean s={scale} {wl}", vals[0] < label_std,
                      f"rmse {vals[0]:.3f} < std {label_std:.3f}")

    # ---------------- outputs
    def write_csv(name, data, fields):
        with open(os.path.join(res_dir, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)

    if rows:
        write_csv("exp6_caching.csv", rows, list(rows[0].keys()))
    write_csv("exp6_checks.csv", checks, ["test", "result", "detail"])
    write_report(os.path.join(res_dir, "exp6_report.md"), rows, checks, storage_mb, cfg)
    n_fail = sum(c["result"] == "FAIL" for c in checks)
    print(f"\n[exp6] checks: {len(checks) - n_fail} passed, {n_fail} failed")
    print(f"[exp6] results in {res_dir}: exp6_caching.csv, exp6_checks.csv, exp6_report.md, exp6_plans/")
    print("[exp6] copy them now (next run overwrites): mkdir -p results/exp6_1m && cp -r results/exp6_* results/exp6_1m/")
    spark.stop()


def write_report(path, rows, checks, storage_mb, cfg):
    lines = ["# Exp 6: caching the feature DataFrame before training", "",
             f"Spark storage memory: ~{fmt(storage_mb, 0)} MB (driver memory {cfg['spark']['driver_memory']}). "
             "Times are medians of the timed runs. total = cache build + training.", ""]
    for scale in sorted({r["scale_months"] for r in rows}):
        for wl in [w for w in WORKLOADS if any(r["workload"] == w and r["scale_months"] == scale for r in rows)]:
            sub = [r for r in rows if r["scale_months"] == scale and r["workload"] == wl]
            none_row = next((r for r in sub if r["level"] == "none"), None)
            n = sub[0]["train_rows"]
            title = {"lr": "one Linear Regression", "gbt": "one GBT model",
                     "lr_sweep": f"{len(SWEEP_REG)} Linear Regressions (reuse)"}[wl]
            lines += [f"## {scale} month(s), {title} ({n:,} training rows)", "",
                      "| Cache level | Build cache (s) | Train (s) | Total (s) | Train speedup vs none | "
                      "Memory (MB) | Disk (MB) | Cached | Stages in training | Spill (MB) | RMSE | What's happening |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in sub:
                sp = (f"{none_row['train_s'] / r['train_s']:.2f}x" if none_row and r["train_s"] and r["level"] != "none"
                      else "1.00x" if r["level"] == "none" else "?")
                lines.append(f"| {r['level']} | {fmt(r['cache_s'])} | {fmt(r['train_s'])} | {fmt(r['total_s'])} | {sp} | "
                             f"{fmt(r['cache_mem_mb'], 0)} | {fmt(r['cache_disk_mb'], 0)} | {fmt_pct(r['cached_fraction'])} | "
                             f"{fmt(r['train_stages'], 0)} | {fmt(r['train_spill_mb'], 0)} | {fmt(r['rmse'], 4)} | "
                             f"{explain_row(r, none_row, storage_mb)} |")
            lines.append("")
    n_fail = sum(c["result"] == "FAIL" for c in checks)
    lines += [f"## Test cases: {len(checks) - n_fail} passed, {n_fail} failed", "",
              "| Test | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c['test']} | {c['result']} | {c['detail'].replace('|', '/')} |" for c in checks]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
