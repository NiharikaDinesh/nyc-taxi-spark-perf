"""P1: ingest, clean, define target, build the scale ladder.

Stage contract: stage(spark, df, cfg) -> df
"""
from __future__ import annotations

import os
from functools import reduce

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def raw_path(cfg: dict, month: str) -> str:
    return os.path.join(cfg["paths"]["raw_dir"], f"{cfg['data']['taxi_type']}_tripdata_{month}.parquet")


def clean_path(cfg: dict, month: str) -> str:
    return os.path.join(cfg["paths"]["clean_dir"], f"{cfg['data']['taxi_type']}_{month}")


def ladder_path(cfg: dict, n_months: int) -> str:
    return os.path.join(cfg["paths"]["ladder_dir"], f"scale_{n_months:02d}m")


def read_month(spark: SparkSession, cfg: dict, month: str) -> DataFrame:
    """Read one raw month and normalise names/types. Done per file because column types
    drift between months (int vs long, double vs int) which breaks multi-file reads."""
    raw = spark.read.parquet(raw_path(cfg, month))
    return raw.select(
        F.col("tpep_pickup_datetime").cast("timestamp").alias("pickup_ts"),
        F.col("tpep_dropoff_datetime").cast("timestamp").alias("dropoff_ts"),
        F.col("PULocationID").cast("int").alias("pu_id"),
        F.col("DOLocationID").cast("int").alias("do_id"),
        F.col("passenger_count").cast("int").alias("passenger_count"),
        F.col("trip_distance").cast("double").alias("trip_distance"),
        F.col("fare_amount").cast("double").alias("fare_amount"),
    )


def clean(spark: SparkSession, df: DataFrame, cfg: dict) -> DataFrame:
    """Stage: drop bad rows, derive the target, drop dropoff time (leakage guard)."""
    c = cfg["clean"]
    df = df.withColumn(
        "duration_min", (F.col("dropoff_ts").cast("long") - F.col("pickup_ts").cast("long")) / 60.0
    )
    df = df.filter(
        (F.col("duration_min") > 0)
        & (F.col("duration_min") <= c["max_duration_min"])
        & (F.col("trip_distance") > 0)
        & (F.col("trip_distance") <= c["max_distance_miles"])
        & (F.col("fare_amount") >= 0)
        & F.col("pu_id").isNotNull()
        & F.col("do_id").isNotNull()
        & (F.col("pickup_ts") >= F.lit(c["min_pickup_date"]).cast("timestamp"))
        & (F.col("pickup_ts") < F.lit(c["max_pickup_date"]).cast("timestamp"))
    )
    df = (
        df.withColumn("passenger_count", F.coalesce(F.col("passenger_count"), F.lit(1)))
        .filter((F.col("passenger_count") >= 0) & (F.col("passenger_count") <= 9))
        .withColumn("pickup_date", F.to_date("pickup_ts"))
        # deterministic split key, independent of partitioning (randomSplit is not)
        .withColumn(
            "split_bucket",
            F.pmod(F.hash("pickup_ts", "pu_id", "do_id", "trip_distance"), F.lit(100)).cast("int"),
        )
    )
    return df.select(
        "pickup_ts", "pickup_date", "pu_id", "do_id", "passenger_count",
        "trip_distance", "fare_amount", "duration_min", "split_bucket",
    )


def build_clean_months(spark: SparkSession, cfg: dict, months=None) -> None:
    for m in months or cfg["data"]["months"]:
        out = clean_path(cfg, m)
        df = clean(spark, read_month(spark, cfg, m), cfg)
        df.write.mode("overwrite").parquet(out)
        print(f"[clean] {m} -> {out}")


def build_ladder(spark: SparkSession, cfg: dict, scales=None) -> None:
    """Scale ladder: first N months; beyond the real months we replicate them with pickup
    times shifted by 364 days (52 weeks keeps day-of-week). split_bucket is kept from the
    original row so replicas never straddle the train/test split."""
    months = cfg["data"]["months"]
    for n in scales or cfg["data"]["scale_ladder"]:
        parts = []
        for i in range(n):
            m, cycle = months[i % len(months)], i // len(months)
            d = spark.read.parquet(clean_path(cfg, m))
            if cycle:
                d = d.withColumn(
                    "pickup_ts", F.col("pickup_ts") + F.expr(f"INTERVAL {364 * cycle} DAYS")
                ).withColumn("pickup_date", F.to_date("pickup_ts"))
            parts.append(d)
        df = reduce(DataFrame.unionByName, parts)
        out = ladder_path(cfg, n)
        df.write.mode("overwrite").parquet(out)
        print(f"[ladder] {n} months -> {out}")
