"""Runs without Spark or the real data."""
import numpy as np
import pandas as pd

from src.common import load_config
from src.pandas_baseline import join_zones, make_features, train_eval


def synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 30 * 24 * 3600, n), unit="s")
    dist = rng.gamma(2.0, 1.5, n) + 0.1
    return pd.DataFrame({
        "pickup_ts": ts, "pickup_date": ts.normalize(),
        "pu_id": rng.integers(1, 6, n), "do_id": rng.integers(1, 6, n),
        "passenger_count": rng.integers(1, 5, n), "trip_distance": dist,
        "fare_amount": dist * 3, "duration_min": dist * 4 + rng.normal(0, 1, n).clip(-3, 3) + 3,
        "split_bucket": rng.integers(0, 100, n),
    })


ZONES = pd.DataFrame({
    "LocationID": [1, 2, 3, 4, 5], "Borough": ["Manhattan", "Queens", "Bronx", "Brooklyn", "Manhattan"],
    "Zone": list("abcde"), "service_zone": ["Yellow Zone"] * 5,
})


def test_features_match_spark_conventions():
    df = make_features(join_zones(synthetic(50), ZONES))
    assert set(["hour", "dow", "month", "is_weekend", "pu_borough", "do_borough"]) <= set(df.columns)
    sunday = make_features(pd.DataFrame({"pickup_ts": [pd.Timestamp("2024-01-07 10:00")]}))
    assert sunday["dow"].iloc[0] == 1 and sunday["is_weekend"].iloc[0] == 1.0   # Spark: Sunday=1
    saturday = make_features(pd.DataFrame({"pickup_ts": [pd.Timestamp("2024-01-06 10:00")]}))
    assert saturday["dow"].iloc[0] == 7
    monday = make_features(pd.DataFrame({"pickup_ts": [pd.Timestamp("2024-01-08 10:00")]}))
    assert monday["dow"].iloc[0] == 2 and monday["is_weekend"].iloc[0] == 0.0


def test_models_beat_naive_baseline():
    cfg = load_config()
    df = make_features(join_zones(synthetic(), ZONES))
    test = df[df["split_bucket"] >= cfg["ml"]["train_bucket_lt"]]
    naive = float(np.sqrt(((test["duration_min"] - df[df["split_bucket"] < 80]["duration_min"].mean()) ** 2).mean()))
    for m in ("lr", "gbt"):
        res = train_eval(df, cfg, m)
        assert np.isfinite(res["rmse"]) and res["rmse"] < naive * 0.5, (m, res, naive)
