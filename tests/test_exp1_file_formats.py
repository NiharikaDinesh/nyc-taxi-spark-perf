import pytest

pytest.importorskip("pyspark")

import experiments.exp1_file_formats as exp1
from src.common import get_spark, load_config


@pytest.fixture(scope="module")
def spark():
    cfg = load_config(overrides=[
        "spark.master=local[2]",
        "spark.driver_memory=1g",
        "spark.ui_port=4053",
        "spark.aqe=false",
    ])
    session = get_spark(cfg, "test-exp1")
    yield session
    session.stop()


def tiny_source(spark):
    return spark.sql("""
        SELECT
            TIMESTAMP'2024-01-14 08:00:00' AS pickup_ts,
            CAST('2024-01-14' AS DATE) AS pickup_date,
            CAST(2.5 AS DOUBLE) AS trip_distance,
            CAST(20.0 AS DOUBLE) AS duration_min
        UNION ALL
        SELECT
            TIMESTAMP'2024-01-15 08:00:00',
            CAST('2024-01-15' AS DATE),
            CAST(4.0 AS DOUBLE),
            CAST(30.0 AS DOUBLE)
    """)


def test_formats_include_csv_and_all_parquet_codecs():
    assert exp1.FORMATS == {
        "csv": None,
        "parquet_uncompressed": "uncompressed",
        "parquet_snappy": "snappy",
        "parquet_zstd": "zstd",
        "parquet_gzip": "gzip",
    }


@pytest.mark.parametrize("format_name", tuple(exp1.FORMATS))
def test_format_round_trip_and_narrow_query(spark, tmp_path, format_name):
    source = tiny_source(spark)
    output = tmp_path / format_name

    exp1.write_variant(source, format_name, str(output))
    loaded = exp1.read_variant(spark, format_name, str(output), source.schema)

    assert loaded.count() == 2

    narrow = exp1.build_read_query(
        spark, format_name, str(output), source.schema, "narrow_filter"
    )
    assert narrow.columns == ["pickup_ts", "trip_distance", "duration_min"]

    rows = narrow.collect()
    assert len(rows) == 1
    assert rows[0]["duration_min"] == 30.0


def test_directory_size_includes_nested_files(tmp_path):
    output = tmp_path / "output"
    nested = output / "nested"
    nested.mkdir(parents=True)
    (output / "part-a").write_bytes(b"abc")
    (nested / "part-b").write_bytes(b"1234")

    assert exp1.directory_size_bytes(str(output)) == 7
