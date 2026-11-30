"""P3: time features (DataFrame stage) and the MLlib feature stages.

Stage contract: stage(spark, df, cfg) -> df
"""
from __future__ import annotations

from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def add_time_features(spark: SparkSession, df: DataFrame, cfg: dict) -> DataFrame:
    """hour, dow (Spark: 1=Sunday..7=Saturday), month, is_weekend. Only pickup time is used."""
    return (
        df.withColumn("hour", F.hour("pickup_ts"))
        .withColumn("dow", F.dayofweek("pickup_ts"))
        .withColumn("month", F.month("pickup_ts"))
        .withColumn("is_weekend", F.when(F.col("dow").isin(1, 7), 1.0).otherwise(0.0))
    )


def categorical_cols(cfg: dict) -> list[str]:
    cols = list(CATEGORICAL_FEATURES)
    if cfg["ml"].get("use_zone_ohe"):
        cols += ["pu_zone", "do_zone"]
    return cols


def build_ml_stages(cfg: dict) -> list:
    """Index + one-hot categoricals, assemble one `features` vector.
    Put into one Pipeline so train and test see identical transformations."""
    cats = categorical_cols(cfg)
    idx_cols = [f"{c}_idx" for c in cats]
    ohe_cols = [f"{c}_ohe" for c in cats]
    return [
        StringIndexer(inputCols=cats, outputCols=idx_cols, handleInvalid="keep"),
        OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep"),
        VectorAssembler(inputCols=NUMERIC_FEATURES + ohe_cols, outputCol="features", handleInvalid="skip"),
    ]
