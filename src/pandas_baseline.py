"""P4: pandas + scikit-learn baseline with the SAME logic as the Spark pipeline.

Reads the same cleaned ladder parquet, joins zones, builds the same features, uses the same
deterministic split (`split_bucket`), trains LR and a gradient-boosted model.

  python -m src.pandas_baseline --scale 1 --model gbt --bench
"""
from __future__ import annotations

import argparse
import os
import resource

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.common import load_config
from src.schema import CATEGORICAL_FEATURES, LABEL, NUMERIC_FEATURES


def load_trips(cfg: dict, scale: int) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(cfg["paths"]["ladder_dir"], f"scale_{scale:02d}m"))


def load_zones(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(cfg["paths"]["zone_csv"])


def join_zones(trips: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    pu = zones.rename(columns={"LocationID": "pu_id", "Borough": "pu_borough", "Zone": "pu_zone"})[
        ["pu_id", "pu_borough", "pu_zone"]]
    do = zones.rename(columns={"LocationID": "do_id", "Borough": "do_borough", "Zone": "do_zone"})[
        ["do_id", "do_borough", "do_zone"]]
    out = trips.merge(pu, on="pu_id", how="left").merge(do, on="do_id", how="left")
    return out.fillna({c: "Unknown" for c in ["pu_borough", "pu_zone", "do_borough", "do_zone"]})


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["pickup_ts"])
    df = df.copy()
    df["hour"] = ts.dt.hour
    df["dow"] = (ts.dt.day_of_week + 1) % 7 + 1   # match Spark: 1=Sunday..7=Saturday
    df["month"] = ts.dt.month
    df["is_weekend"] = df["dow"].isin([1, 7]).astype(float)
    return df


def train_eval(df: pd.DataFrame, cfg: dict, model: str = "lr", seed: int | None = None) -> dict:
    seed = cfg["project"]["seed"] if seed is None else seed
    cut = cfg["ml"]["train_bucket_lt"]
    train, test = df[df["split_bucket"] < cut], df[df["split_bucket"] >= cut]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
        remainder="passthrough",
    )
    if model == "lr":
        est = LinearRegression()
    elif model == "gbt":
        g = cfg["ml"]["gbt"]
        est = HistGradientBoostingRegressor(max_iter=g["max_iter"], max_depth=g["max_depth"], random_state=seed)
    else:
        raise ValueError(model)
    pipe = Pipeline([("pre", pre), ("est", est)])
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe.fit(train[cols], train[LABEL])
    pred = pipe.predict(test[cols])
    return {"rmse": float(np.sqrt(mean_squared_error(test[LABEL], pred))), "n_train": len(train), "n_test": len(test)}


def run_once(cfg: dict, scale: int, model: str) -> dict:
    df = make_features(join_zones(load_trips(cfg, scale), load_zones(cfg)))
    res = train_eval(df, cfg, model)
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB on Linux
    return res


def main():
    from src.harness import run_python_benchmark

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--model", choices=["lr", "gbt"], default="lr")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.bench:
        print(run_python_benchmark(f"pandas/{a.model}/s{a.scale}", cfg, lambda: run_once(cfg, a.scale, a.model),
                                   params={"scale_months": a.scale, "model": a.model, "engine": "pandas"}))
    else:
        print(run_once(cfg, a.scale, a.model))


if __name__ == "__main__":
    main()
