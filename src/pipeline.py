"""End-to-end Spark pipeline: ladder parquet -> zone joins -> features -> train -> RMSE.

  python -m src.pipeline --scale 1 --model lr
  python -m src.pipeline --scale 3 --model gbt --set spark.master=local[2] --set ml.cache=MEMORY_ONLY
"""
from __future__ import annotations

import argparse

from src.common import get_spark, load_config
from src.harness import run_benchmark
from src.stages.features import add_time_features
from src.stages.ingest_clean import ladder_path
from src.stages.joins import add_zones
from src.stages.models import train_and_eval


def load_scale(spark, cfg, scale: int):
    return spark.read.parquet(ladder_path(cfg, scale))


def build_feature_df(spark, cfg, scale: int):
    df = load_scale(spark, cfg, scale)
    df = add_zones(spark, df, cfg)
    return add_time_features(spark, df, cfg)


def run_once(spark, cfg, scale: int, model: str) -> dict:
    return train_and_eval(build_feature_df(spark, cfg, scale), cfg, model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. spark.master=local[2]")
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--model", choices=["lr", "gbt"], default="lr")
    ap.add_argument("--bench", action="store_true", help="wrap in warm-up + timed runs + MLflow")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    spark = get_spark(cfg)
    if args.bench:
        res = run_benchmark(
            f"pipeline/{args.model}/s{args.scale}", spark, cfg,
            action=lambda s: run_once(s, cfg, args.scale, args.model),
            params={"scale_months": args.scale, "model": args.model, "cache": cfg["ml"]["cache"]},
        )
        print(res)
    else:
        print(run_once(spark, cfg, args.scale, args.model))
    spark.stop()


if __name__ == "__main__":
    main()
