# Distributed ML Pipeline Performance Study (Spark, NYC Taxi)

Spark pipeline: raw NYC taxi trips -> clean -> zone joins -> features -> Linear Regression / GBT
(target: trip duration in minutes). The deliverable is the **performance study**: we vary file
format, partitioning, caching, join type, shuffle settings, cores and data size, and explain the
results from Spark's query plans and metrics. RMSE only confirms the pipeline works.

## Setup (Ubuntu 24.04)

```bash
sudo apt install -y openjdk-17-jre-headless python3-venv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py --months 1     # tiny start; drop the flag for all 12 months
python scripts/build_data.py --scales 1        # cleaned 1-month sample -> data/ladder/scale_01m
python -m src.pipeline --scale 1 --model lr    # end-to-end smoke test
pytest -q                                      # unit tests (Spark ones skip if pyspark is missing)
```

Browse runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Spark UI: http://localhost:4040 while a job runs.

## Layout

| Path | Owner | What |
|---|---|---|
| `config.yaml` | all | single shared config; override with `--set a.b=value` |
| `src/schema.py` | all | column names/types contract, target, leaky columns |
| `src/stages/ingest_clean.py` | P1 | read, clean, target, scale ladder |
| `src/stages/joins.py` | P2 | pickup + dropoff zone joins (`join.strategy`) |
| `src/stages/features.py`, `models.py` | P3 | time features, MLlib stages, LR + GBT, caching |
| `src/harness.py` | P4 | MLflow wrapper: warm-up, timed runs, median, noop write, REST metrics |
| `src/pandas_baseline.py` | P4 | same logic in pandas + scikit-learn |
| `src/pipeline.py` | all | end-to-end run (`--bench` wraps it in the harness) |
| `experiments/exp4_shuffle_partitions.py` | P2 | **run first**: sets the shared shuffle default |
| `scripts/` | P1 | download + build data |

## Contracts

* Stage functions: `stage(spark, df, cfg) -> df`.
* Cleaned columns: `pickup_ts, pickup_date, pu_id, do_id, passenger_count, trip_distance, fare_amount, duration_min, split_bucket`.
* **Leakage:** dropoff time is dropped in `clean()`; `fare_amount` is kept but never used as a feature (it is computed from the trip duration).
* **Split:** `split_bucket` is a deterministic hash stored in the data (<80 train), so Spark and pandas use the identical split regardless of partitioning (`randomSplit` is not stable across partitionings).
* **Ladder:** 1/3/6/12/24 months; months beyond the real ones are replicated with pickup time shifted by 364 days (keeps day-of-week); replicas keep the original `split_bucket`, so no train/test leakage.

## Benchmark rules

One benchmark at a time per machine; AQE set explicitly; noop write for timing; 1 warm-up + 3 timed runs, report the median; log plan + metrics for every run (the harness does this); write a "why" paragraph per result. Rerun anything measured with the default 200 shuffle partitions after Exp 4.

## Status

- [x] Scaffold, config, contracts, harness, ingest/clean/ladder, joins, features, LR+GBT, pandas baseline, Exp 4 runner
- [ ] Exp 1 formats, Exp 2 partition pruning (P1)
- [ ] Exp 3 broadcast vs sort-merge with synthetic dimension (P2)
- [ ] Exp 5 repartition vs coalesce, Exp 6 caching (P3; `ml.cache` hook is already in `models.py`)
- [ ] Exp 7 scaling, Exp 8 Spark vs pandas (P4; pandas side is in `pandas_baseline.py`)
- [ ] Results, slides, video
