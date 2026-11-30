"""P3: Linear Regression + GBT on a deterministic train/test split. RMSE is only a sanity check."""
from __future__ import annotations

import time

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.stages.features import build_ml_stages

_LEVELS = {
    "MEMORY_ONLY": StorageLevel.MEMORY_ONLY,
    "MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
}


def split(df: DataFrame, cfg: dict):
    cut = int(cfg["ml"]["train_bucket_lt"])
    return df.filter(F.col("split_bucket") < cut), df.filter(F.col("split_bucket") >= cut)


def make_estimator(name: str, cfg: dict):
    label = cfg["ml"]["label_col"]
    if name == "lr":
        p = cfg["ml"]["lr"]
        return LinearRegression(featuresCol="features", labelCol=label,
                                maxIter=p["max_iter"], regParam=p["reg_param"])
    if name == "gbt":
        p = cfg["ml"]["gbt"]
        return GBTRegressor(featuresCol="features", labelCol=label, maxIter=p["max_iter"],
                            maxDepth=p["max_depth"], seed=cfg["project"]["seed"])
    raise ValueError(f"unknown model {name!r} (use 'lr' or 'gbt')")


def train_and_eval(df: DataFrame, cfg: dict, model_name: str = "lr") -> dict:
    """df must already have zone + time feature columns. Returns metrics and phase timings.
    Feature stages are fit first, the assembled DataFrame is (optionally) cached, then
    the estimator is fit on it, so the caching experiment isolates the training stage."""
    label = cfg["ml"]["label_col"]
    train, test = split(df, cfg)

    t0 = time.perf_counter()
    prep = Pipeline(stages=build_ml_stages(cfg)).fit(train)
    train_f = prep.transform(train).select("features", label)
    t_prep = time.perf_counter() - t0

    level = cfg["ml"].get("cache", "none")
    t_cache = 0.0
    if level in _LEVELS:
        t1 = time.perf_counter()
        train_f.persist(_LEVELS[level])
        train_f.count()  # materialise so training time excludes the caching cost
        t_cache = time.perf_counter() - t1

    t2 = time.perf_counter()
    model = make_estimator(model_name, cfg).fit(train_f)
    t_train = time.perf_counter() - t2

    pred = model.transform(prep.transform(test).select("features", label))
    rmse = RegressionEvaluator(labelCol=label, predictionCol="prediction", metricName="rmse").evaluate(pred)

    if level in _LEVELS:
        train_f.unpersist(blocking=True)
    return {"rmse": rmse, "prep_s": t_prep, "cache_s": t_cache, "train_s": t_train, "model": model_name}
