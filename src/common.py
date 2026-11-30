"""Shared helpers: config loading with CLI overrides, SparkSession factory."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None, overrides=None) -> dict:
    """Load config.yaml. `overrides` is a list like ["spark.master=local[2]"]."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(raw)
    for k, v in cfg["paths"].items():
        if not os.path.isabs(v):
            cfg["paths"][k] = str(ROOT / v)
    return cfg


def cores_from_master(master: str) -> int:
    m = re.match(r"local\[(\d+|\*)\]", master or "")
    if not m:
        return 1 if master == "local" else (os.cpu_count() or 1)
    return (os.cpu_count() or 1) if m.group(1) == "*" else int(m.group(1))


def get_spark(cfg: dict, app_name: str = "nyc-taxi-spark-perf"):
    """Create the SparkSession. AQE and shuffle partitions are always set explicitly."""
    from pyspark.sql import SparkSession

    s = cfg["spark"]
    os.makedirs(s["local_dir"], exist_ok=True)
    builder = (
        SparkSession.builder.master(s["master"])
        .appName(app_name)
        .config("spark.driver.memory", s["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(s["shuffle_partitions"]))
        .config("spark.sql.adaptive.enabled", str(s["aqe"]).lower())
        .config("spark.sql.autoBroadcastJoinThreshold", str(s["auto_broadcast_threshold"]))
        .config("spark.ui.port", str(s["ui_port"]))
        .config("spark.ui.showConsoleProgress", "false")
        # keep every stage so the harness can diff REST API totals between runs
        .config("spark.ui.retainedStages", "100000")
        .config("spark.ui.retainedJobs", "100000")
        .config("spark.sql.ui.retainedExecutions", "10000")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.local.dir", s["local_dir"])
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
