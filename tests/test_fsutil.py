"""Tests for the Exp 2/3 helpers. No Spark needed."""
import os

from src.fsutil import expected_scan, layout_stats, parse_metric_int, parse_partition_filters, parse_size_mb


def touch(path, nbytes=100):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * nbytes)


def make_date_layout(root, days=10):
    for d in range(1, days + 1):
        touch(f"{root}/pickup_date=2024-01-{d:02d}/part-0.parquet", 1000)
        touch(f"{root}/pickup_date=2024-01-{d:02d}/.part-0.parquet.crc", 8)   # must be ignored
    touch(f"{root}/_SUCCESS", 0)                                              # must be ignored


def test_layout_stats_ignores_hidden_and_marker_files(tmp_path):
    root = str(tmp_path / "date")
    make_date_layout(root, 10)
    s = layout_stats(root)
    assert (s["files"], s["dirs"], s["bytes"]) == (10, 10, 10_000)


def test_expected_scan_prunes_by_date(tmp_path):
    root = str(tmp_path / "date")
    make_date_layout(root, 10)
    assert expected_scan(root, "2024-01-03", "2024-01-03")["partitions"] == 1          # one day
    week = expected_scan(root, "2024-01-03", "2024-01-09")
    assert (week["partitions"], week["files"], week["bytes"]) == (7, 7, 7000)           # inclusive range
    assert expected_scan(root)["partitions"] == 10                                      # no filter = all
    assert expected_scan(root, "2025-01-01", "2025-01-02")["partitions"] == 0           # outside the data


def test_expected_scan_flat_layout_cannot_prune(tmp_path):
    root = str(tmp_path / "flat")
    for i in range(8):
        touch(f"{root}/part-{i}.parquet", 500)
    r = expected_scan(root, "2024-01-03", "2024-01-03")
    assert (r["partitions"], r["files"]) == (1, 8)


def test_expected_scan_two_level_partitioning(tmp_path):
    root = str(tmp_path / "bad")
    for zone in range(1, 6):
        for d in range(1, 4):
            touch(f"{root}/pu_id={zone}/pickup_date=2024-01-0{d}/part-0.parquet", 50)
    one_day = expected_scan(root, "2024-01-02", "2024-01-02")
    assert (one_day["partitions"], one_day["files"]) == (5, 5)    # one dir per zone for that day
    assert expected_scan(root)["files"] == 15


def test_parse_partition_filters():
    plan = ("Batched: true\n"
            "PartitionFilters: [isnotnull(pickup_date#1), (pickup_date#1 >= 2024-01-15)]\n"
            "PushedFilters: [IsNotNull(pu_id)]\nReadSchema: struct<a:int>")
    f = parse_partition_filters(plan)
    assert "pickup_date#1 >= 2024-01-15" in f["PartitionFilters"]
    assert f["PushedFilters"] == "IsNotNull(pu_id)"
    assert parse_partition_filters("nothing here") == {"PartitionFilters": "", "PushedFilters": ""}


def test_parse_metric_int():
    assert parse_metric_int("1,234") == 1234
    assert parse_metric_int("90") == 90
    assert parse_metric_int("n/a") is None


def test_parse_size_mb():
    assert parse_size_mb("256.0 MiB") == 256.0
    assert abs(parse_size_mb("1,024.5 KiB") - 1.0005) < 1e-3
    assert parse_size_mb("total (min, med, max)\n12.5 MiB (1.0 MiB, 2.0 MiB, 3.0 MiB)") == 12.5
    assert parse_size_mb("2 GiB") == 2048.0
    assert parse_size_mb("n/a") is None
