from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from pyspark.storagelevel import StorageLevel

from src.common import get_spark, load_config
from src.harness import run_benchmark
from src.pipeline import load_scale


BASE_PARTITIONS = 512
PARTITION_COUNTS = (8, 32, 128, 512)
TASK_CHECK_REPEATS = 3


def change_partition_count(base, method: str, count: int):
    # Both methods use the same materialized input so only their partitioning behavior differs.
    if method == "repartition":
        return base.repartition(count)
    if method == "coalesce":
        return base.coalesce(count)
    raise ValueError(f"Unknown partitioning method: {method}")


def spark_rest_json(spark, path: str):
    # Read Spark's local REST API directly so proxy settings cannot redirect localhost requests.
    sc = spark.sparkContext
    if not sc.uiWebUrl:
        raise RuntimeError("Spark UI is unavailable, so task-time skew cannot be measured.")

    url = (
        f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}{path}"
    )
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(url, timeout=10) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Spark REST HTTP {exc.code} for {url}") from exc


def task_metrics_for_group(spark, group_id: str) -> dict:
    # The job group identifies only the diagnostic write whose task times are being measured.
    tracker = spark.sparkContext.statusTracker()
    stage_ids = set()

    for job_id in tracker.getJobIdsForGroup(group_id):
        job_info = tracker.getJobInfo(job_id)
        if job_info is not None:
            stage_ids.update(int(stage_id) for stage_id in job_info.stageIds)

    if not stage_ids:
        raise RuntimeError(
            f"No Spark stages were found for job group {group_id}. "
            "Check that the Spark UI is running."
        )

    stage_results = []
    total_tasks = 0

    completed_stages = {
        int(stage["stageId"]): stage
        for stage in spark_rest_json(spark, "/stages?status=complete")
    }

    for stage_id in sorted(stage_ids):
        stage = completed_stages.get(stage_id)
        if stage is None or int(stage.get("numTasks", 0)) == 0:
            continue

        attempt_id = int(stage["attemptId"])
        summary = spark_rest_json(
            spark,
            f"/stages/{stage_id}/{attempt_id}/taskSummary?quantiles=0.5,0.95,1.0",
        )

        quantiles = [float(value) for value in summary["quantiles"]]
        durations = summary["duration"]
        p50_ms = float(durations[quantiles.index(0.5)])
        p95_ms = float(durations[quantiles.index(0.95)])

        total_tasks += int(stage.get("numTasks", 0))
        if p50_ms > 0:
            stage_results.append(
                {
                    "p50_ms": p50_ms,
                    "p95_ms": p95_ms,
                    "skew": p95_ms / p50_ms,
                }
            )

    if total_tasks == 0:
        raise RuntimeError(f"No completed tasks were found for job group {group_id}.")

    # The worst stage highlights the stage with the largest gap between typical and slow tasks.
    worst_stage = max(stage_results, key=lambda item: item["skew"]) if stage_results else None
    return {
        "task_count": total_tasks,
        "task_p50_ms": worst_stage["p50_ms"] if worst_stage else None,
        "task_p95_ms": worst_stage["p95_ms"] if worst_stage else None,
        "task_skew_p95_p50": worst_stage["skew"] if worst_stage else None,
    }


def collect_task_metrics(spark, base, method: str, count: int) -> dict:
    # These separate runs provide task timings without adding REST-call time to benchmark timings.
    samples = []

    for repeat in range(TASK_CHECK_REPEATS):
        group_id = f"exp5-{method}-p{count}-{repeat}-{time.time_ns()}"
        spark.sparkContext.setJobGroup(
            group_id,
            f"Experiment 5 task-skew check: {method}, {count} partitions",
        )
        try:
            change_partition_count(base, method, count).write.format("noop").mode(
                "overwrite"
            ).save()
        finally:
            sc = spark.sparkContext
            sc.setLocalProperty("spark.jobGroup.id", None)
            sc.setLocalProperty("spark.job.description", None)
            sc.setLocalProperty("spark.job.interruptOnCancel", None)

        samples.append(task_metrics_for_group(spark, group_id))

    def median_of(key: str):
        values = [sample[key] for sample in samples if sample[key] is not None]
        return statistics.median(values) if values else None

    return {
        "task_count": median_of("task_count"),
        "task_p50_ms": median_of("task_p50_ms"),
        "task_p95_ms": median_of("task_p95_ms"),
        "task_skew_p95_p50": median_of("task_skew_p95_p50"),
    }


def count_output_files(spark, base, method: str, count: int, output_dir: Path):
    # Real writes are separate from timed runs so disk I/O does not affect the processing comparison.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    change_partition_count(base, method, count).write.mode("overwrite").parquet(
        str(output_dir)
    )

    part_files = list(output_dir.glob("part-*.parquet"))
    if not part_files:
        raise RuntimeError(f"No Parquet output files were created in {output_dir}.")

    return len(part_files), sum(path.stat().st_size for path in part_files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", action="append", default=[])
    # The 3-month scale is large enough to show partition effects while keeping the run manageable.
    parser.add_argument("--scales", type=int, nargs="+", default=[3])
    parser.add_argument(
        "--partitions",
        type=int,
        nargs="+",
        default=list(PARTITION_COUNTS),
    )
    args = parser.parse_args()

    if any(scale < 1 for scale in args.scales):
        parser.error("Scale values must be positive.")
    if any(count not in PARTITION_COUNTS for count in args.partitions):
        parser.error("Use the specified partition counts: 8, 32, 128, and 512.")

    cfg = load_config(args.config, args.set)
    spark = get_spark(cfg, "exp5-repartition-coalesce")
    rows = []

    try:
        # AQE is disabled so Spark does not silently change the requested partition counts.
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        spark.conf.set("spark.sql.shuffle.partitions", str(BASE_PARTITIONS))

        for scale in args.scales:
            # Cache one shared 512-partition input so each comparison starts from the same data.
            base = load_scale(spark, cfg, scale).repartition(BASE_PARTITIONS)
            base = base.persist(StorageLevel.MEMORY_AND_DISK)
            row_count = base.count()

            if base.rdd.getNumPartitions() != BASE_PARTITIONS:
                raise RuntimeError("The benchmark input did not have exactly 512 partitions.")

            print(
                f"Prepared scale {scale}: {row_count:,} rows, "
                f"{base.rdd.getNumPartitions()} partitions"
            )

            try:
                for method in ("repartition", "coalesce"):
                    for count in args.partitions:
                        result = run_benchmark(
                            f"exp5/{method}/s{scale}/p{count}",
                            spark,
                            cfg,
                            build=lambda s, m=method, n=count: change_partition_count(
                                base, m, n
                            ),
                            params={
                                "experiment": "exp5",
                                "scale_months": scale,
                                "method": method,
                                "partitions": count,
                                "base_partitions": BASE_PARTITIONS,
                            },
                        )

                        task_metrics = collect_task_metrics(
                            spark, base, method, count
                        )
                        output_dir = (
                            Path(cfg["paths"]["results_dir"])
                            / "exp5_outputs"
                            / f"scale_{scale:02d}m"
                            / f"{method}_p{count}"
                        )
                        file_count, output_bytes = count_output_files(
                            spark, base, method, count, output_dir
                        )

                        row = {
                            "scale_months": scale,
                            "method": method,
                            "partitions": count,
                            "median_s": result["median_s"],
                            "min_s": result["min_s"],
                            "max_s": result["max_s"],
                            "shuffle_read_bytes": result.get("shuffle_read_bytes"),
                            "shuffle_write_bytes": result.get("shuffle_write_bytes"),
                            **task_metrics,
                            "output_files": file_count,
                            "output_bytes": output_bytes,
                        }
                        rows.append(row)

                        skew = row["task_skew_p95_p50"]
                        skew_text = f"{skew:.2f}" if skew is not None else "N/A"
                        print(
                            f"{method:10s} s={scale} p={count:<3d} "
                            f"median={row['median_s']:.2f}s "
                            f"shuffle_write={row['shuffle_write_bytes']} "
                            f"task_skew_p95/p50={skew_text} "
                            f"files={file_count}"
                        )
            finally:
                # Release the shared cache before loading another scale.
                base.unpersist()

        results_path = Path(cfg["paths"]["results_dir"]) / "exp5_repartition_coalesce.csv"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "scale_months",
            "method",
            "partitions",
            "median_s",
            "min_s",
            "max_s",
            "shuffle_read_bytes",
            "shuffle_write_bytes",
            "task_count",
            "task_p50_ms",
            "task_p95_ms",
            "task_skew_p95_p50",
            "output_files",
            "output_bytes",
        ]
        with results_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nResults saved to {results_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
