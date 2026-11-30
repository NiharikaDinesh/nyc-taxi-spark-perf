"""P4: benchmark harness. Every experiment runs through run_benchmark().

For each benchmark it:
  * does `warmup_runs` untimed runs, then `timed_runs` timed runs, and reports the MEDIAN
  * times DataFrame queries with a noop write (no file I/O cost)
  * logs Spark conf, cores, data scale, hardware, explain(formatted) and shuffle/IO/spill
    bytes (REST API deltas per run) to MLflow, and appends a row to results/runs.jsonl

Usage:
    # DataFrame query: harness executes it with a noop write
    run_benchmark("exp4/groupby", spark, cfg, build=lambda s: df.groupBy("pu_id").count(),
                  params={"scale_months": 1})
    # Arbitrary action (e.g. model training): harness times the callable
    run_benchmark("pipeline/gbt", spark, cfg, action=lambda s: train_and_eval(...))
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

from src.common import cores_from_master

try:  # MLflow is optional so the harness also works while it is being set up
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None

_REST_KEYS = {
    "input_bytes": "inputBytes",
    "output_bytes": "outputBytes",
    "shuffle_read_bytes": "shuffleReadBytes",
    "shuffle_write_bytes": "shuffleWriteBytes",
    "memory_spilled_bytes": "memoryBytesSpilled",
    "disk_spilled_bytes": "diskBytesSpilled",
    "executor_run_time_ms": "executorRunTime",
}
_CONF_KEYS = [
    "spark.sql.shuffle.partitions",
    "spark.sql.adaptive.enabled",
    "spark.sql.autoBroadcastJoinThreshold",
    "spark.driver.memory",
    "spark.sql.files.maxPartitionBytes",
    "spark.default.parallelism",
]


# ---------------------------------------------------------------- hardware / conf
def _cmd(c: str) -> str:
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def hardware_info() -> dict:
    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "logical_cores": os.cpu_count(),
        "cpu_model": _cmd("lscpu | sed -n 's/^Model name:[ ]*//p'") or platform.processor(),
    }
    cps = _cmd("lscpu | sed -n 's/^Core(s) per socket:[ ]*//p'")
    sock = _cmd("lscpu | sed -n 's/^Socket(s):[ ]*//p'")
    if cps.isdigit() and sock.isdigit():
        info["physical_cores"] = int(cps) * int(sock)  # P4: confirm this is 4
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    return info


def spark_conf_snapshot(spark) -> dict:
    conf = {"spark.master": spark.sparkContext.master}
    for k in _CONF_KEYS:
        try:
            conf[k] = spark.conf.get(k)
        except Exception:
            conf[k] = None
    return conf


# ---------------------------------------------------------------- Spark REST metrics
def rest_totals(spark) -> dict:
    """Cumulative stage metrics from the Spark UI REST API (no proxy for localhost)."""
    sc = spark.sparkContext
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages?status=complete"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=10) as r:
            stages = json.load(r)
    except Exception as e:  # UI disabled / port issue: keep benchmarking, mark as missing
        return {"_error": str(e)}
    return {name: sum(s.get(k, 0) for s in stages) for name, k in _REST_KEYS.items()}


def _delta(after: dict, before: dict) -> dict:
    if "_error" in after or "_error" in before:
        return {}
    return {k: after[k] - before[k] for k in _REST_KEYS}


def explain_formatted(df) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode="formatted")
    return buf.getvalue()


def noop_write(df) -> None:
    df.write.format("noop").mode("overwrite").save()


# ---------------------------------------------------------------- core
def _median_of(runs: list[dict], key: str):
    vals = [r[key] for r in runs if key in r]
    return statistics.median(vals) if vals else None


def run_benchmark(
    name: str,
    spark,
    cfg: dict,
    build=None,
    action=None,
    params: dict | None = None,
    warmup: int | None = None,
    repeats: int | None = None,
    before_each=None,
) -> dict:
    """Run one benchmark. Provide exactly one of `build` or `action` (see module docstring).
    `before_each(spark)` runs before every run (e.g. clear cache for a cold-cache test)."""
    assert (build is None) != (action is None), "give exactly one of build= or action="
    warmup = cfg["harness"]["warmup_runs"] if warmup is None else warmup
    repeats = cfg["harness"]["timed_runs"] if repeats is None else repeats
    params = dict(params or {})

    plan = ""
    if build is not None:
        plan = explain_formatted(build(spark))

    def one_run() -> dict:
        if before_each:
            before_each(spark)
        before = rest_totals(spark)
        t0 = time.perf_counter()
        extra = {}
        if build is not None:
            noop_write(build(spark))
        else:
            res = action(spark)
            extra = {f"ret_{k}": v for k, v in res.items() if isinstance(v, (int, float))} if isinstance(res, dict) else {}
        secs = time.perf_counter() - t0
        return {"seconds": secs, **_delta(rest_totals(spark), before), **extra}

    for _ in range(warmup):
        one_run()
    runs = [one_run() for _ in range(repeats)]

    summary = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cores": cores_from_master(spark.sparkContext.master),
        "warmup_runs": warmup,
        "timed_runs": repeats,
        "median_s": statistics.median(r["seconds"] for r in runs),
        "min_s": min(r["seconds"] for r in runs),
        "max_s": max(r["seconds"] for r in runs),
        "all_s": [round(r["seconds"], 4) for r in runs],
        **{k: _median_of(runs, k) for k in list(_REST_KEYS) + sorted({k for r in runs for k in r if k.startswith("ret_")})},
        **params,
    }
    conf, hw = spark_conf_snapshot(spark), hardware_info()
    _log(name, summary, conf, hw, plan, cfg)
    return summary


def run_python_benchmark(name, cfg, fn, params: dict | None = None, warmup=None, repeats=None) -> dict:
    """Same protocol for non-Spark code (pandas baseline). fn() may return a dict of numbers."""
    warmup = cfg["harness"]["warmup_runs"] if warmup is None else warmup
    repeats = cfg["harness"]["timed_runs"] if repeats is None else repeats
    for _ in range(warmup):
        fn()
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        runs.append({"seconds": time.perf_counter() - t0,
                     **({f"ret_{k}": v for k, v in res.items() if isinstance(v, (int, float))} if isinstance(res, dict) else {})})
    summary = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "median_s": statistics.median(r["seconds"] for r in runs),
        "min_s": min(r["seconds"] for r in runs),
        "max_s": max(r["seconds"] for r in runs),
        "all_s": [round(r["seconds"], 4) for r in runs],
        **{k: _median_of(runs, k) for k in sorted({k for r in runs for k in r if k.startswith("ret_")})},
        **(params or {}),
    }
    _log(name, summary, {}, hardware_info(), "", cfg)
    return summary


def _log(name, summary, conf, hw, plan, cfg) -> None:
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    with open(os.path.join(cfg["paths"]["results_dir"], "runs.jsonl"), "a") as f:
        f.write(json.dumps({**summary, "conf": conf, "hardware": hw}, default=str) + "\n")
    if mlflow is None:
        print("[harness] mlflow not installed: logged to results/runs.jsonl only")
        return
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=name):
        scalar = {k: v for k, v in summary.items() if k != "all_s"}
        mlflow.log_params({k: v for k, v in scalar.items() if not isinstance(v, (int, float)) or k in ("cores", "scale_months")})
        mlflow.log_params({k.replace("spark.", "conf."): v for k, v in conf.items()})
        mlflow.log_params({f"hw.{k}": v for k, v in hw.items()})
        mlflow.log_metrics({k: float(v) for k, v in scalar.items()
                            if isinstance(v, (int, float)) and v is not None and not isinstance(v, bool)})
        mlflow.log_text(json.dumps(summary["all_s"]), "timed_runs_seconds.json")
        if plan:
            mlflow.log_text(plan, "plan_formatted.txt")
