"""Spark stage tests on tiny in-memory data. Skipped automatically if pyspark is missing."""
from datetime import datetime

import pytest

pyspark = pytest.importorskip("pyspark")

from src.common import get_spark, load_config  # noqa: E402
from src.stages.features import add_time_features  # noqa: E402
from src.stages.ingest_clean import clean  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    cfg = load_config(overrides=["spark.master=local[1]", "spark.driver_memory=1g", "spark.ui_port=4050"])
    s = get_spark(cfg, "tests")
    yield s
    s.stop()


def raw_rows():
    t = datetime
    #        pickup                 dropoff                 pu  do  pax  dist  fare
    return [
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 8, 20), 1, 2, 1, 3.0, 12.0),    # good
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 8, 0),  1, 2, 1, 3.0, 12.0),    # zero duration
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 7, 0),  1, 2, 1, 3.0, 12.0),    # negative duration
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 12, 0), 1, 2, 1, 3.0, 12.0),    # 4h > 3h cap
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 8, 20), 1, 2, 1, 0.0, 12.0),    # zero distance
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 8, 20), 1, 2, 1, 3.0, -5.0),    # negative fare
        (t(2024, 1, 5, 8, 0),  t(2024, 1, 5, 8, 20), 1, 2, None, 3.0, 12.0),  # null pax -> 1
    ]


def test_clean_rules(spark):
    cfg = load_config()
    df = spark.createDataFrame(
        raw_rows(),
        "pickup_ts timestamp, dropoff_ts timestamp, pu_id int, do_id int, passenger_count int, trip_distance double, fare_amount double",
    )
    out = clean(spark, df, cfg)
    rows = out.collect()
    assert len(rows) == 2
    assert all(abs(r["duration_min"] - 20.0) < 1e-9 for r in rows)
    assert sorted(r["passenger_count"] for r in rows) == [1, 1]
    assert "dropoff_ts" not in out.columns          # leakage guard
    assert all(0 <= r["split_bucket"] < 100 for r in rows)


def test_time_features(spark):
    cfg = load_config()
    df = spark.sql("SELECT TIMESTAMP'2024-01-07 10:00:00' AS pickup_ts")  # a Sunday, tz-independent
    r = add_time_features(spark, df, cfg).collect()[0]
    assert (r["hour"], r["dow"], r["month"], r["is_weekend"]) == (10, 1, 1, 1.0)
