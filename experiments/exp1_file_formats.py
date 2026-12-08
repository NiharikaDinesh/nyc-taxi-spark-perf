from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import functions as F

from src.common import get_spark, load_config
from src.harness import run_benchmark
from src.pipeline import load_scale


# Test these five formats so we can compare both file type and compression.
# CSV has no Parquet compression codec, so its value is None.
FORMATS = {
    "csv": None,
    "parquet_uncompressed": "uncompressed",
    "parquet_snappy": "snappy",
    "parquet_zstd": "zstd",
    "parquet_gzip": "gzip",
}

# Keep these fields so each experiment's measurements fit into one results table.
RESULT_FIELDS = [
    "name",
    "experiment",
    "format",
    "operation",
    "scale_months",
    "median_s",
    "min_s",
    "max_s",
    "input_bytes",
    "output_bytes",
    "size_bytes",
    "shuffle_read_bytes",
    "shuffle_write_bytes",
    "memory_spilled_bytes",
    "disk_spilled_bytes",
]


def variant_path(cfg: dict, scale: int, format_name: str) -> str:
    # Give every format and data size its own folder so their files stay separate.
    data_dir = Path(cfg["paths"]["ladder_dir"]).parent
    output_dir = data_dir / "format_bench" / f"scale_{scale:02d}m" / format_name
    return str(output_dir)


def write_variant(df, format_name: str, path: str) -> None:
    # Replace only this experiment's old output so reruns use fresh files.
    writer = df.write.mode("overwrite")

    if format_name == "csv":
        # Add column names to CSV so its files are easier to inspect.
        writer.option("header", "true").csv(path)
    else:
        # Apply the requested codec so we can compare Parquet compression choices.
        writer.option("compression", FORMATS[format_name]).parquet(path)


def read_variant(spark, format_name: str, path: str, schema):
    if format_name == "csv":
        # CSV does not store column types, so use the source schema for correct reads.
        return spark.read.schema(schema).option("header", "true").csv(path)

    # Parquet stores its schema, so Spark can read the types from the files.
    return spark.read.parquet(path)


def build_read_query(spark, format_name: str, path: str, schema, operation: str):
    # Read the saved format so every read test uses the files written by this run.
    df = read_variant(spark, format_name, path, schema)

    if operation == "full_scan":
        # Read all rows and columns to measure a complete scan.
        return df

    if operation == "narrow_filter":
        # Read only later January trips and three columns to test whether Spark can
        # skip unneeded rows and columns.
        return (
            df.where(
                F.col("pickup_date")
                >= F.lit("2024-01-15").cast("date")
            )
            .select("pickup_ts", "trip_distance", "duration_min")
        )

    # Raise an error for an unknown test instead of silently running the wrong query.
    raise ValueError(f"Unknown read operation: {operation}")


def directory_size_bytes(path: str) -> int:
    # Add every file's size so the result represents the full output directory.
    return sum(
        file.stat().st_size
        for file in Path(path).rglob("*")
        if file.is_file()
    )


def save_results(rows: list[dict], output_path: str) -> None:
    # Create the results folder if needed so saving works on a fresh setup.
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Write a header and one row per test so results can be compared in a spreadsheet.
    with open(output_path, "w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=RESULT_FIELDS,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def result_row(result: dict, size_bytes: int) -> dict:
    # Keep only report fields and add the stored size for this format.
    row = {field: result.get(field) for field in RESULT_FIELDS}
    row["size_bytes"] = size_bytes
    return row


def main() -> None:
    # Read options so the same script can test different scales and run settings.
    parser = argparse.ArgumentParser(
        description="Compare CSV and compressed Parquet formats."
    )
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override a setting, such as harness.timed_runs=1.",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[1, 3],
        help="Data sizes in months; the default tests 1 and 3 months.",
    )
    args = parser.parse_args()

    # Load shared project settings so the experiment uses the team's configuration.
    cfg = load_config(args.config, args.set)
    spark = get_spark(cfg, "exp1-file-formats")

    # Keep AQE off so Spark does not change the query plan between format tests.
    spark.conf.set("spark.sql.adaptive.enabled", "false")

    rows = []
    summary_path = os.path.join(
        cfg["paths"]["results_dir"],
        "exp1_file_formats.csv",
    )

    try:
        # Repeat the same tests at each requested data size.
        for scale in args.scales:
            print(f"\nPreparing {scale}-month source data...")
            source = load_scale(spark, cfg, scale)

            # Cache the source so each write test does not reread the original files.
            # MEMORY_AND_DISK allows Spark to use disk if the cache does not fit in RAM.
            source.persist(StorageLevel.MEMORY_AND_DISK)

            try:
                # count() makes Spark load the data now, outside the timed write tests.
                source.count()
                source_schema = source.schema

                for format_name in FORMATS:
                    path = variant_path(cfg, scale, format_name)

                    # Create the parent folder so Spark can write into it.
                    os.makedirs(os.path.dirname(path), exist_ok=True)

                    # Save these loop values so the timed run writes the intended format.
                    def write_action(
                        _spark,
                        data=source,
                        fmt=format_name,
                        output=path,
                    ):
                        write_variant(data, fmt, output)

                    # Use a real write because this test measures file-writing time.
                    write_result = run_benchmark(
                        f"exp1/write/{format_name}/s{scale}",
                        spark,
                        cfg,
                        action=write_action,
                        params={
                            "experiment": "exp1",
                            "format": format_name,
                            "operation": "write",
                            "scale_months": scale,
                        },
                    )

                    # Measure the files after writing so storage use is recorded too.
                    size_bytes = directory_size_bytes(path)
                    rows.append(result_row(write_result, size_bytes))

                    print(
                        f"{format_name}: "
                        f"write median={write_result['median_s']:.2f}s, "
                        f"size={size_bytes / 1024**2:.1f}MiB"
                    )

                    for operation in ("full_scan", "narrow_filter"):
                        # Save this loop's values so each read test uses its own format.
                        def build_query(
                            session,
                            fmt=format_name,
                            output=path,
                            schema=source_schema,
                            query=operation,
                        ):
                            return build_read_query(
                                session,
                                fmt,
                                output,
                                schema,
                                query,
                            )

                        # Use the harness's no-op output so this timing measures reading,
                        # not writing another result file.
                        read_result = run_benchmark(
                            f"exp1/{operation}/{format_name}/s{scale}",
                            spark,
                            cfg,
                            build=build_query,
                            params={
                                "experiment": "exp1",
                                "format": format_name,
                                "operation": operation,
                                "scale_months": scale,
                            },
                        )
                        rows.append(result_row(read_result, size_bytes))

                        print(
                            f"  {operation}: "
                            f"median={read_result['median_s']:.2f}s, "
                            f"bytes read={read_result.get('input_bytes')}"
                        )

            finally:
                # Free the cached source so the next scale has enough memory.
                source.unpersist(blocking=True)

            # Save after each scale so completed measurements remain available on failure.
            save_results(rows, summary_path)
            print(f"Summary saved to {summary_path}")

    finally:
        # Stop Spark even if a benchmark fails, so the VM resources are released.
        spark.stop()


if __name__ == "__main__":
    # Run the experiment when this file is started as a Python module.
    main()
