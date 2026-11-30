"""P1: clean the raw months and publish the scale ladder as Parquet.

  python scripts/build_data.py --scales 1            # tiny sample first so P2/P3 can start
  python scripts/build_data.py                       # full ladder 1,3,6,12,24
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import get_spark, load_config  # noqa: E402
from src.stages.ingest_clean import build_clean_months, build_ladder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--scales", type=int, nargs="+", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    scales = a.scales or cfg["data"]["scale_ladder"]
    need = min(max(scales), len(cfg["data"]["months"]))
    spark = get_spark(cfg, "build-data")
    build_clean_months(spark, cfg, cfg["data"]["months"][:need])
    build_ladder(spark, cfg, scales)
    spark.stop()


if __name__ == "__main__":
    main()
