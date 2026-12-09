import pytest

pytest.importorskip("pyspark")

from pyspark.storagelevel import StorageLevel

import experiments.exp5_repartition_coalesce as exp5
from src.common import get_spark, load_config


@pytest.fixture(scope="module")
def spark():
    cfg = load_config(overrides=[
        "spark.master=local[2]",
        "spark.driver_memory=1g",
        "spark.ui_port=4054",
        "spark.aqe=false",
    ])
    session = get_spark(cfg, "test-exp5")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def base(spark):
    data = spark.range(4096).repartition(exp5.BASE_PARTITIONS)
    data.persist(StorageLevel.MEMORY_AND_DISK)
    assert data.count() == 4096
    yield data
    data.unpersist(blocking=True)


@pytest.mark.parametrize("method", ["repartition", "coalesce"])
@pytest.mark.parametrize("partitions", [8, 32, 128, 512])
def test_partition_change_uses_requested_count(base, method, partitions):
    result = exp5.change_partition_count(base, method, partitions)

    assert result.rdd.getNumPartitions() == partitions


@pytest.mark.parametrize("method", ["repartition", "coalesce"])
def test_partition_change_preserves_all_rows(base, method):
    from pyspark.sql import functions as F

    result = exp5.change_partition_count(base, method, 8)
    stats = result.agg(F.count("*").alias("n"), F.sum("id").alias("total")).first()

    assert stats["n"] == 4096
    assert stats["total"] == sum(range(4096))


@pytest.mark.parametrize("method", ["repartition", "coalesce"])
def test_output_file_count_matches_target(spark, base, tmp_path, method):
    file_count, output_bytes = exp5.count_output_files(
        spark, base, method, 8, tmp_path / method
    )

    assert file_count == 8
    assert output_bytes > 0


def test_task_metrics_are_collected_from_spark(spark, base):
    metrics = exp5.collect_task_metrics(spark, base, "coalesce", 8)

    assert metrics["task_count"] > 0
    assert metrics["task_p50_ms"] > 0
    assert metrics["task_p95_ms"] >= metrics["task_p50_ms"]
    assert metrics["task_skew_p95_p50"] >= 1.0


def test_unknown_partition_method_raises(base):
    with pytest.raises(ValueError, match="Unknown partitioning method"):
        exp5.change_partition_count(base, "unknown", 8)
