"""Download the raw NYC TLC files listed in config.yaml (months) + the zone lookup CSV.

  python scripts/download_data.py              # all configured months
  python scripts/download_data.py --months 1   # just the first month (fast start / sample)
"""
import argparse
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import load_config  # noqa: E402

BASE = "https://d37ci6vzurychx.cloudfront.net"


def fetch(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[skip] {dest}")
        return
    print(f"[get ] {url}")
    urllib.request.urlretrieve(url, dest + ".part")
    os.replace(dest + ".part", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--months", type=int, default=None, help="only the first N configured months")
    a = ap.parse_args()
    cfg = load_config(a.config)
    os.makedirs(cfg["paths"]["raw_dir"], exist_ok=True)
    fetch(f"{BASE}/misc/taxi_zone_lookup.csv", cfg["paths"]["zone_csv"])
    months = cfg["data"]["months"][: a.months] if a.months else cfg["data"]["months"]
    t = cfg["data"]["taxi_type"]
    for m in months:
        fetch(f"{BASE}/trip-data/{t}_tripdata_{m}.parquet", os.path.join(cfg["paths"]["raw_dir"], f"{t}_tripdata_{m}.parquet"))


if __name__ == "__main__":
    main()
