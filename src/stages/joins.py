"""P2: join trips to the zone lookup twice (pickup and dropoff).

Stage contract: stage(spark, df, cfg) -> df
cfg["join"]["strategy"]: auto (Spark decides) | broadcast (forced) | sortmerge (forced hint).
For a *real* sort-merge join also set spark.auto_broadcast_threshold=-1.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

ZONE_SCHEMA = "LocationID INT, Borough STRING, Zone STRING, service_zone STRING"


def read_zones(spark: SparkSession, cfg: dict) -> DataFrame:
    return spark.read.csv(cfg["paths"]["zone_csv"], header=True, schema=ZONE_SCHEMA)


def _apply_strategy(dim: DataFrame, strategy: str) -> DataFrame:
    if strategy == "broadcast":
        return F.broadcast(dim)
    if strategy == "sortmerge":
        return dim.hint("merge")
    return dim


def add_zones(spark: SparkSession, df: DataFrame, cfg: dict, zones: DataFrame | None = None) -> DataFrame:
    zones = zones if zones is not None else read_zones(spark, cfg)
    strategy = cfg["join"]["strategy"]
    pu = _apply_strategy(
        zones.select(
            F.col("LocationID").alias("pu_id"),
            F.col("Borough").alias("pu_borough"),
            F.col("Zone").alias("pu_zone"),
        ),
        strategy,
    )
    do = _apply_strategy(
        zones.select(
            F.col("LocationID").alias("do_id"),
            F.col("Borough").alias("do_borough"),
            F.col("Zone").alias("do_zone"),
        ),
        strategy,
    )
    out = df.join(pu, "pu_id", "left").join(do, "do_id", "left")
    return out.fillna("Unknown", subset=["pu_borough", "pu_zone", "do_borough", "do_zone"])
