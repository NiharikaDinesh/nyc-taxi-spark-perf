# Distributed ML Pipeline Performance Study (Spark, NYC Taxi)

## What this project is (30-second version)

We built a Spark ML pipeline on NYC taxi data: **raw trips -> clean -> join to zone table -> features -> train Linear
Regression / GBT to predict trip duration (minutes)**. The model is not the point (RMSE only proves the pipeline works).
The point is a **performance study**: we change one system choice at a time (file format, partitioning, shuffle
settings, join type, caching, cores, data size, Spark vs pandas), measure it, and **explain why** using Spark's query
plans and metrics. The "why" paragraph for each experiment is the main deliverable.

Eight experiments, split across four people (details in section 8 and `config.yaml`):

| # | Experiment | Owner |
|---|---|---|
| 1 | File formats: CSV / Parquet / snappy / zstd / gzip | P1 |
| 2 | Partitioning by date (pruning) and where it hurts | P1 |
| 3 | Broadcast vs sort-merge join, where broadcast stops paying off | P2 |
| 4 | Shuffle partitions (sets the team default) | P2 - **DONE** |
| 5 | Partition count: repartition vs coalesce (8/32/128/512) | P3 |
| 6 | Caching: none / MEMORY_ONLY / MEMORY_AND_DISK | P3 |
| 7 | Scaling: data size and 1/2/4 cores, speedup + efficiency | P4 |
| 8 | Spark vs pandas: crossover size | P4 |
 
---

## 1. Where we are

| Item | Owner | Status |
|---|---|---|
| Scaffold, config, stage contract, schema | all | done |
| Ingest + clean + scale ladder | P1 | done; scales 1 and 3 months built. 6, 12, 24 still to build |
| Zone joins | P2 | done |
| Features + LR + GBT + RMSE | P3 | done; LR verified on scale 1 (RMSE ~6.96 min). GBT not yet run |
| MLflow harness | P4 | done and verified |
| pandas baseline | P4 | written + unit-tested on synthetic data; not yet run on real data |
| **Exp 4 shuffle partitions** | P2 | **DONE. Shared default = 100** (see section 5) |
| Exp 1 formats | P1 | not written |
| **Exp 2 partition pruning** | P1 | **DONE at 3 months (section 5b); optional: rerun at 12 months** |
| **Exp 3 broadcast vs sort-merge** | P2 | **DONE at scale 1 (section 5c)** |
| Exp 5, 6 | P3 | not written (`ml.cache` hook already in `models.py`) |
| Exp 7, 8 | P4 | not written |
| Cross-review, report, slides, video | all | not started |

**Next steps**
1. Everyone: set up (section 2), pull the new `config.yaml` (`spark.shuffle_partitions: 100`), run the smoke test.
2. Each owner writes their experiment as `experiments/expN_*.py`, modelled on `experiments/exp4_shuffle_partitions.py`
   (shows how to use `run_benchmark`). Use `scripts/analyze_exp4.py` as a model for summarising results.
3. **Rerun any measurement made with the old default of 200.**

---

## 2. Setup

**Tested environment:** Ubuntu ARM64 VM in UTM, 4 vCPU, **11 GB RAM**, **Python 3.12**, **Java 17**, PySpark 3.5.

Why these versions (we hit every one of these):
* **Java 17 (or 21).** Java 23+ crashes Spark 3.5 (`getSubject is not supported`).
* **Python 3.12.** On 3.14, PySpark 3.5 fails (`No module named 'distutils'`, pickling `RecursionError`).
* The venv is a **uv** venv (no pip inside): use `uv pip install ...`, not `pip install ...`.
* **>= 10 GB RAM for the VM.** With 7 GB the Linux OOM killer terminated Spark mid-experiment.

```bash
sudo apt install -y openjdk-17-jre-headless curl
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
 
cd nyc-taxi-spark-perf
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt "setuptools<81"
 
# every new terminal:
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64      # ...-amd64 on x86
export PATH=$JAVA_HOME/bin:$PATH
 
python -m pytest -q                            # expect 4 passed
python scripts/download_data.py --months 1
python scripts/build_data.py --scales 1
python -m src.pipeline --scale 1 --model lr    # prints rmse + timings
```

Keep the project on the VM's own disk (not a UTM shared folder). Put the two `export` lines in `~/.bashrc`.

**Data for Exp 7 and Exp 8 (6 and 12 months).** The datasets are not in the repo (too big).
The 1- and 3-month data is enough for most experiments; Exp 7 and Exp 8 also need the
6- and 12-month data. To build it (~2 min):

```bash
python scripts/download_data.py               # downloads all 12 months of 2024 (skips files already there)
python scripts/build_data.py --scales 6 12    # creates data/ladder/scale_06m (257 MB) and scale_12m (518 MB)
```

Browse runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, open the **Model training** tab (not GenAI) ->
Runs -> Columns -> add `median_s`, `shuffle_read_bytes`, `shuffle_partitions`. Open a run -> Artifacts ->
`plan_formatted.txt` for the query plan. Spark UI while a job runs: http://localhost:4040.
 
---

## 3. Benchmark hygiene (important: bad conditions silently ruin results)

* **Close the IDE (IntelliJ/PyCharm) inside the VM** and the MLflow UI before timed runs. The IDE used ~3 GB RAM and ~50% CPU
  (indexing) and caused the OOM kill. Run from a plain terminal, or SSH into the VM from the Mac
  (`sudo apt install openssh-server`, `ssh user@192.168.64.x`).
* **Keep the Mac awake** during sweeps: in a Mac terminal run `caffeinate -dimsu` (plug in, lid open). A sleeping Mac freezes the VM
  and leaves its clock hours behind.
* One benchmark at a time per machine. Check `free -h` shows >= 5 GB available first.
* AQE set explicitly; time with a noop write; 1 warm-up + 3 timed runs, report the median; log plan + metrics each run
  (the harness does this); write a "why" paragraph per result.
* Keep `spark.driver_memory` fixed (4g) across all runs. Record machine spec (the harness logs it).
* A wrong VM clock does **not** change measured durations (monotonic timers) but makes log/MLflow timestamps wrong.
  Fix after the run (section 7).
* Report caveat: the VM's 4 vCPUs are not necessarily 4 physical cores.
* The per-experiment CSV in `results/` is **overwritten** each run: copy it right after (`cp ... results/expN_scaleX.csv`).
  Sweeps have **no resume**: if one dies, rerun it. `results/runs.jsonl` and `mlflow.db` keep every run.

---

## 4. Layout

| Path | Owner | What |
|---|---|---|
| `config.yaml` | all | single shared config; override with `--set a.b=value` |
| `src/schema.py` | all | column contract, target, leaky columns |
| `src/common.py` | all | config loader, `get_spark()` (AQE/shuffle/threshold set explicitly) |
| `src/stages/ingest_clean.py` | P1 | read, clean, target, scale ladder |
| `src/stages/joins.py` | P2 | zone joins (`join.strategy`: auto/broadcast/sortmerge) |
| `src/stages/features.py`, `models.py` | P3 | features, MLlib stages, LR + GBT, caching |
| `src/harness.py` | P4 | warm-up + timed runs, median, noop write, REST metrics, MLflow |
| `src/pandas_baseline.py` | P4 | same logic in pandas + scikit-learn |
| `src/pipeline.py` | all | end-to-end run (`--bench` wraps it in the harness) |
| `experiments/` | each | one script per experiment |
| `src/fsutil.py` | P1/P2 | filesystem and plan-text helpers for Exp 2 and Exp 3 (expected files/partitions, metric parsing; no Spark needed) |
| `scripts/` | P1 | `download_data.py`, `build_data.py`, `analyze_exp4.py`, `stage_stats.py` |

Contracts and decisions:
* Stage functions: `stage(spark, df, cfg) -> df`.
* Cleaned columns: `pickup_ts, pickup_date, pu_id, do_id, passenger_count, trip_distance, fare_amount, duration_min, split_bucket`.
* **Leakage:** dropoff time dropped in `clean()`; `fare_amount` kept but never a feature (computed from duration).
* **Split:** `split_bucket` is a deterministic hash stored in the data (<80 train), so Spark and pandas use the identical split
  regardless of partitioning (`randomSplit` is not stable across partition counts).
* **Ladder:** 1/3/6/12/24 months. Beyond 12 real months, months are replicated with pickup time shifted 364 days
  (keeps day-of-week) and keep their original `split_bucket`.
* **Timezone:** Spark session pinned to UTC; TLC timestamps are wall-clock, so hours stay correct. In tests build timestamps with
  `spark.sql("SELECT TIMESTAMP'...'")`, not Python `datetime`.

---

## 5. Exp 4 result: shuffle partitions (done)

Sweep: `spark.sql.shuffle.partitions` in {8,16,32,64,100,200,400} x {join (forced sort-merge), groupBy, window} x AQE {off,on},
at 1 and 3 months (12 groups). Data: `results/exp4_scale1.csv`, `results/exp4_scale3.csv`.
Each configuration: 1 warm-up + 3 timed runs, median reported.

Mean slowdown vs the best setting in each group (`python3 scripts/analyze_exp4.py`):

| p | mean slowdown | worst case |
|---|---|---|
| 8 | 1.40x | 2.21x |
| 16 | 1.23x | 2.72x |
| 32 | 1.39x | 2.97x |
| 64 | 1.35x | 2.34x |
| **100** | **1.11x** | **1.26x** |
| 200 (Spark default) | 1.41x | 2.42x |
| 400 | 1.62x | 2.89x |

**Decision: `spark.shuffle_partitions: 100`** is the team default (best mean and best worst case; ~27% faster on average than 200;
200 was the best setting in none of the 12 groups). Highlights: window, 3 months, AQE off: 9.45 s at 200 vs 7.60 s at 100;
join, 3 months, AQE off: 6.30 s at 200 vs 3.24 s at 32.

### Why (window query, 3 months, AQE off, p=200 vs p=100)

*Plan.* The two physical plans are identical (`Scan parquet -> Exchange -> Sort -> Window`) except for
`Exchange hashpartitioning(pu_id, 200)` vs `(pu_id, 100)`, and neither has an `AdaptiveSparkPlan` node (AQE was off). The partition
count is the only variable.

*Per-stage breakdown* (`python scripts/stage_stats.py 3`, single run):

| | map stage | post-shuffle stage | task time in post-shuffle | shuffle size |
|---|---|---|---|---|
| p=200 | 2.17 s (5 tasks) | 6.46 s (200 tasks) | 24.4 s | 278.9 MB |
| p=100 | 1.68 s (5 tasks) | 5.85 s (100 tasks) | 22.2 s | 281.3 MB |

*Mechanism.* The shuffle moves the same data either way (279 vs 281 MB), so 200 is slower because of **overhead, not extra data**.
The post-shuffle stage is bound by total work across the 4 cores (wall 6.46 s vs 24.4 s of task time / 4 = 6.1 s), not by a straggler
(slowest task 1.5 s). At 200 partitions it runs twice as many tasks on the same data; half of them are nearly empty (median 0.02 s) but each
still pays launch, deserialization and shuffle-fetch costs, adding ~2.3 s of task time (24.4 vs 22.2 s, ~23 ms per extra task). The map side is
also slower (2.17 vs 1.68 s) because each of the 5 map tasks writes 200 shuffle partitions instead of 100: 1,000 shuffle blocks instead of 500.
Because the stage is throughput-bound, the extra overhead appears directly in wall-clock time. Spill was 0 in every run, so memory pressure
is not a factor.

*Skew is present but is not the bottleneck.* Because the window is `partitionBy(pu_id)` (at most ~265 zones), task durations are very uneven
(median 0.02 s, p95 0.7-1.1 s, max 1.5-1.8 s), but the slowest task is only about a quarter of the stage's wall time, and it is about the same at
100 and 200. (An earlier hypothesis that 100 balances load better was **not supported** by the measurements.)

*Too few partitions.* Fewer partitions are not better: 8 and 16 had worse worst cases (2.2x and 2.7x), e.g. window with AQE on: 13.4 s at p=8
vs 8.3 s at p=16 on 3 months. AQE can merge small shuffle partitions but cannot split large ones. We have not yet measured the per-task
mechanism at p=8 (try `for p in (8, 100, 200)` in `scripts/stage_stats.py`).

*AQE.* With AQE on, differences shrink (join at 1 month: 2.42 s at p=16 vs 2.49 s at p=200) because AQE coalesces small shuffle partitions at
runtime.

*Limits.* Only 1 and 3 months were tested, so the best value may rise with more data (recheck at 12/24 months in Exp 7). The middle settings
(8-64) are noisy and the groupBy runs last only 0.2-1 s, so differences there are within noise. The stage breakdown is a single run; the sweep
medians (3 runs each) are the primary result. The conclusion we are confident in: 100 is the most consistent choice on this 4-core machine, and
200 and 400 are worse.

Commands (a full sweep takes ~15 min per scale on our VM):

```bash
nohup python -m experiments.exp4_shuffle_partitions --scales 3 > exp4_s3.log 2>&1 &
pgrep -af exp4_shuffle                  # still running? (empty = finished or died)
wc -l results/runs.jsonl                # +1 per finished configuration (stdout is buffered, log lags)
tail -30 exp4_s3.log                    # ends with "Best shuffle_partitions per (query, scale, aqe)"
cp results/exp4_shuffle_partitions.csv results/exp4_scale3.csv
python3 scripts/analyze_exp4.py         # pick the value
python scripts/stage_stats.py 3         # per-stage evidence (tasks, task time, shuffle bytes)
```
 
---

## 5b. Exp 2: partition pruning (done, 3 months)

**Question:** does `partitionBy(date)` let queries skip data, and when does partitioning hurt?

Layouts (written from the same 3-month ladder data, 9.2M rows, Parquet + snappy):
* `flat`: 8 files, rows spread across files (every file holds every date), so nothing can be skipped.
* `flat_sorted`: 8 files, range-partitioned and sorted by date, so each file covers a narrow date range.
* `date`: `partitionBy(pickup_date)`, one file per day (92 files).
* `bad`: `partitionBy(pu_id, pickup_date)`, one file per (zone, day): 20,356 files of ~10 KB. The "partitioning hurts" case.

Queries: one day / week / month / everything, each `groupBy(pu_id)` over 3 columns, filtered on `pickup_date`. Evidence per (layout, query):
median runtime (1 warm-up + 3 timed runs), **bytes read** (Spark `inputBytes`), **files read** and **partitions read** (Spark scan metrics),
the *expected* files/partitions counted from the filesystem (they matched in every `date` and `bad` row), and the plan's `PartitionFilters`.
All layouts return identical results for every query (checked before timing). Files: `results/exp2_scale3.csv`, `results/exp2_layouts_scale3.csv`.

### Results (run with all four layouts; median runtime, data read)

| Query | flat | flat_sorted | date | bad |
|---|---|---|---|---|
| day | 0.31 s, 21.0 MB, 8 files | **0.18 s, 0.6 MB**, 8 files | 0.37 s, **0.3 MB, 1 file** | 2.52 s, 1.2 MB, 209 files |
| week | 0.30 s, 21.0 MB | 0.27 s, 2.1 MB | 0.43 s, 2.2 MB, 7 files | 4.45 s, 9.3 MB, 1,540 files |
| month | 0.30 s, 21.0 MB | 0.26 s, 7.9 MB | 0.43 s, 10.0 MB, 31 files | 5.27 s, 41.3 MB, 6,841 files |
| all | 0.26 s, 23.8 MB | 0.27 s, 24.1 MB | 0.52 s, 31.0 MB, 92 files | 8.54 s, 126.3 MB, 20,356 files |

Layout cost (write time, one run): `flat` 11.7 s, `date` 10.9 s, `bad` 97.1 s (20,356 files, 204.6 MB on disk vs 117.1 MB for `date`).

**Takeaways.** (1) Partitioning and date-sorting both cut data read by ~35-70x for a one-day query. (2) Runtime did **not** improve proportionally:
the whole dataset is ~150 MB and sits in the OS cache, so `flat` already takes ~0.3 s; `date` was no faster (0.37-0.52 s). Runtime differences under
~2x are within run-to-run variation (`date`/all took 0.91 s in an earlier identical run and 0.52 s here), so rely on bytes read. (3) `bad` was
6-25x slower than `flat` in both runs (day 2.3-2.5 s, full scan 7.6-8.5 s).

### Why

*Mechanism.* In the `flat` layout every file holds all dates (checked with pyarrow: one row group per file, `pickup_date` min/max = Jan 1 to Mar 31), so
Parquet min/max statistics can never exclude a file or row group and every query reads every file. `partitionBy(date)` writes one directory per day;
the scan's `PartitionFilters` restricts it to the matching directories, so the others are never listed or opened (1 file for a day, 7 for a week,
exactly the filesystem counts). Sorting by date gives the same effect at row-group granularity: each file covers a narrow date range, Spark opens
every footer (so "files read" stays 8) but Parquet skips the row groups whose date range cannot match, so only 0.6 MB of data is read for a day.
The `bad` layout prunes correctly (209 files for a day) but pays two costs: Spark must discover and list ~20,000 directories even for a one-day query
(~2.2 s fixed cost), and every file adds open and footer overhead (~0.26 ms per file by a rough fit of four points), which also inflates bytes read
to 126 MB for a 24 MB column set.

*Limits.* Runtimes come from a warm OS cache on a small dataset, so the I/O saved by skipping is understated; bytes/files/partitions read are the
reliable evidence. Sorted files only help for the sort column and rely on Parquet statistics; partitioning is explicit, skips whole files without opening
them, and supports day-level management; we did not test larger data, where footer reads for `flat_sorted` would grow with file count. Unexplained:
filtered `flat` queries read 21.0 MB, about 12% less than the two columns needed for the unfiltered scan (23.8 MB); we did not resolve why.

Commands (a full run takes ~5 minutes at 3 months; needs `python scripts/build_data.py --scales 3`; close the IDE and MLflow UI, keep the Mac awake):

```bash
python -m experiments.exp2_partition_pruning --scale 3 --set harness.warmup_runs=0 --set harness.timed_runs=1   # dry run
python -m experiments.exp2_partition_pruning --scale 3 --layouts flat flat_sorted date bad                       # real run
cp results/exp2_partition_pruning.csv results/exp2_scale3.csv; cp results/exp2_layouts.csv results/exp2_layouts_scale3.csv
python - <<'EOF'      # per-file Parquet row groups, column sizes and min/max (why flat cannot skip)
import glob, pyarrow.parquet as pq
f = sorted(glob.glob("data/exp2/flat_s03/*.parquet"))[0]; m = pq.ParquetFile(f).metadata
print("row groups:", m.num_row_groups, "rows:", m.num_rows); rg = m.row_group(0)
for i in range(rg.num_columns):
    c = rg.column(i); s = c.statistics
    print(c.path_in_schema, c.total_compressed_size, (s.min, s.max) if s and s.has_min_max else None)
EOF
```

Notes: writing `bad` creates ~20k small files (~100 s, ~200 MB; check `df -h`). Each run re-lists the directory, so listing cost counts, like a real job. The script
overwrites `results/exp2_*.csv` on each run, so copy them after every run (a second full run is a useful variance check).
 
---

## 5c. Exp 3: broadcast vs sort-merge join (done, scale 1)

**Question:** when does forcing a broadcast join stop paying off as the small side grows?

Setup: the 1-month fact table (scale 1) joined to a synthetic dimension table of N rows with payload columns (name, a sha2 hash, a double, a code),
N = 10k, 100k, 250k, 500k, 1M, 3M, 10M (0.85 MB to 839 MB on disk). The fact table's join key is `pmod(xxhash64(trip columns), N)`, so every fact row matches
exactly one dimension row and the join output has the same size for every N. Three strategies: `broadcast` (hint), `sortmerge` (`autoBroadcastJoinThreshold=-1`),
and `auto` (default 10 MB threshold). Each cell runs in its own Spark process (so an OOM is just a result), with 1 warm-up + 3 timed runs (median), once
with AQE off and once with AQE on. Evidence per cell: median runtime, the join Spark actually used (read from the executed plan), broadcast size,
shuffle bytes written, peak process memory. Files: `results/exp3_scale1.csv`, log `exp3_s1.log`.

### Results (median runtime, join actually used; AQE off is the clean table)

| dim rows | disk MB | broadcast | sortmerge | auto |
|---|---|---|---|---|
| 10,000 | 0.85 | **0.6 s** BHJ | 1.5 s SMJ | 0.6 s BHJ |
| 100,000 | 8.41 | **0.7 s** BHJ | 1.5 s SMJ | 0.7 s BHJ |
| 250,000 | 21.03 | **1.2 s** BHJ | 2.0 s SMJ | 2.0 s SMJ |
| 500,000 | 42.06 | 2.0 s BHJ | **1.6 s** SMJ | 1.7 s SMJ |
| 1,000,000 | 84.03 | 4.2 s BHJ | **2.1 s** SMJ | 2.0 s SMJ |
| 3,000,000 | 252.06 | 7.8 s BHJ | **3.3 s** SMJ | 3.2 s SMJ |
| 10,000,000 | 839.25 | **OOM** | 9.6 s SMJ | 8.8 s SMJ |

Crossover (AQE off): forced broadcast is faster up to 250k rows and loses from 500k rows; at 10M rows it fails with an out-of-memory error.
AQE on gave the same join choices and the same failure at 10M. Its table is noisier: `sortmerge` and `auto` run the identical plan from 250k rows up, yet differ
by 2.5x at 3M rows (6.9 s vs 2.7 s), so the 1M-row crossover that table reports is not reliable. We use the AQE-off table as the evidence and did not
investigate how AQE changes these joins.

Other columns, as printed in `exp3_s1.log` (check them against the final log before quoting): the broadcast held in memory was 263.6 MB for the 84 MB table (1M rows)
and 534.9 MB for the 252 MB table (3M rows), i.e. 2-3x the Parquet size; peak process memory for `broadcast` rose from ~1.0 GB (10k) to ~4.5 GB (3M), while
`sortmerge` stayed at ~2 GB; `sortmerge` wrote 73 MB of shuffle at 10k rows, 164 MB at 1M and 336 MB at 3M, `broadcast` wrote none.

### Why

*Mechanism.* A sort-merge join shuffles both sides by the join key and sorts them, so its cost is mostly I/O on the fact table plus the dimension table, which is why
it writes 73-336 MB of shuffle files. A broadcast join skips the shuffle entirely (0 MB written, no sort), which is why it is about twice as fast while the dimension is tiny.
But Spark must first collect the dimension to the driver and build an in-memory hash table from it, and the cost of that work grows with the dimension: the in-memory
table is 2-3x its Parquet size, building it takes memory and CPU before the join can start, and the fact scan cannot hide that cost. So broadcast time grows steeply
with N (0.6 s to 7.8 s) while sort-merge, whose fact-side shuffle is constant, grows slowly (1.5 s to 3.3 s). The curves cross between 250k and 500k rows (21-42 MB on disk, roughly 50-100 MB in memory).
At 10M rows the table is about 839 MB on disk and needs more memory than the driver has, so the forced broadcast fails, while sort-merge keeps working because
it streams through bounded sort buffers and can spill to disk.

*The default threshold.* With `autoBroadcastJoinThreshold` = 10 MB, `auto` chose BHJ at 100k rows (8.4 MB on disk) and SMJ from 250k rows (21 MB), exactly where the cutoff falls. It never picked
a plan that failed, but on this machine it was slightly conservative: at 250k rows broadcast was still faster (1.2 s vs 2.0 s). Because the estimate uses on-disk size
and the broadcast is 2-3x bigger in memory, a larger threshold is only safe if the dimension is known to be small.

*Limits.* Local mode flatters sort-merge less than a cluster would: shuffle files go to local disk (no network), and one JVM holds the broadcast (no copy per executor),
so on a real cluster the crossover would probably come at a smaller dimension size. The memory and mechanism statements come from the memory/shuffle columns and plan
inspection, not from a breakdown of Spark's `BroadcastExchange` timings (collect / build / broadcast), which we did not record. Single machine, 4 vCPUs, one fact size (1 month).

Commands (needs `python scripts/build_data.py --scales 1`; close the IDE, keep the Mac awake; **start the sweep once**, then check `pgrep -af exp3_broadcast` shows one parent and one worker):

```bash
python -m experiments.exp3_broadcast_vs_sortmerge --scale 1 --sizes 10000 1000000 --aqe false --set harness.warmup_runs=0 --set harness.timed_runs=1   # dry run
nohup python -m experiments.exp3_broadcast_vs_sortmerge --scale 1 > exp3_s1.log 2>&1 &                                                              # full sweep
grep -n -A12 "=== AQE" exp3_s1.log                       # both summary tables
cp results/exp3_broadcast_vs_sortmerge.csv results/exp3_scale1.csv
python -m pytest tests/test_exp3.py -q                   # needs Java 17; Spark tests skip without pyspark
```

Notes: the dimension tables are written once to `data/exp3/dim_N` and reused. An earlier sweep was ruined because two copies ran at the same time (timings 1.5-2x worse,
interleaved log, overwritten CSV); the numbers above are from a single clean run. A failed cell makes the sweep skip larger sizes for that strategy (`--no-skip` overrides).
 
---

## 6. How to write your experiment

1. Copy `experiments/exp4_shuffle_partitions.py`. Build the query/DataFrame in a function; call
   `run_benchmark(name, spark, cfg, build=lambda s: <df>, params={...})` for DataFrame queries (timed with a noop write), or
   `action=lambda s: <callable>` for things like model training. Set AQE/shuffle conf explicitly per run.
2. Pass identifying `params` (experiment, scale_months, the knob you vary): they become MLflow params and CSV columns.
3. Write a summary CSV to `results/` and **copy it after each run**.
4. Dry-run first with `--set harness.warmup_runs=0 --set harness.timed_runs=1`, then the real run.

---

## 7. Troubleshooting (all hit during setup/runs)

| Symptom | Fix |
|---|---|
| `getSubject is not supported` | Java too new: install 17, export `JAVA_HOME` |
| `java -version` still 25 after `export` | `hash -r; which java`; `sudo update-alternatives --config java` |
| Works in terminal, not in the IDE | IDE ignores shell exports: set `JAVA_HOME` in its run configuration |
| `No module named 'distutils'` | Python 3.12 venv + `uv pip install "setuptools<81"`; never `pip install distutils` |
| `PicklingError ... RecursionError` | Python 3.14: rebuild venv with 3.12 |
| `externally-managed-environment` | system pip was called: use `uv pip install ...` |
| `No module named 'src'` in pytest | `python -m pytest -q` or create `pytest.ini` (`pythonpath = .`) |
| Spark test: hour 15 instead of 10 | timezone: build test timestamps with `spark.sql`, not Python `datetime` |
| Sweep died; log has no error | `sudo dmesg \| grep -i "out of memory"`: OOM killer. Close IDE, give VM >= 10 GB |
| Sweep "stopped" after VM slept | Mac slept: use `caffeinate -dimsu`; rerun (no resume) |
| Terminal shows prompt right after `nohup ... &` | normal, it runs in background: `pgrep -af <name>`, `jobs` |
| `tail -f` shows nothing for a long time | Python buffers redirected stdout: use `wc -l results/runs.jsonl` |
| VM clock hours behind | after the run: `sudo timedatectl set-ntp true; sudo systemctl restart systemd-timesyncd; timedatectl` |

```bash
# Java
java -version; ls /usr/lib/jvm/; echo $JAVA_HOME
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64; export PATH=$JAVA_HOME/bin:$PATH; hash -r
sudo apt install --reinstall openjdk-17-jre-headless
 
# Python env
python --version                                   # must be 3.12.x
python -c "import pyspark.ml; print('pyspark ml ok')"
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt "setuptools<81"
 
# Machine state before benchmarking
nproc; free -h | head -2                           # 4 cores, >= 5 GB available
ps aux --sort=-%mem | head -8                      # what is using memory?
pgrep -af "mlflow|pyspark|spark" || echo clean
pkill -f mlflow                                    # stop MLflow UI (do NOT pkill a running sweep)
 
# Results
wc -l results/runs.jsonl results/exp4_scale*.csv   # 43 lines per full sweep CSV
column -s, -t results/exp4_scale3.csv | cut -c1-200
```
 
---

## 8. Experiment spec reference

* **Exp 1 (P1):** CSV (explicit schema, not inferSchema) vs Parquet vs snappy/zstd/gzip: size on disk, write time, full-scan time,
  2-3 column query (runtime + bytes read); `explain()` to show column pruning/pushdown.
* **Exp 2 (P1):** `partitionBy(date)` vs unpartitioned; queries: one day / week / month / all; partitions scanned, files + bytes read,
  runtime; include a case where partitioning hurts (high-cardinality column -> many tiny files).
* **Exp 3 (P2):** synthetic dimension table growing from thousands to hundreds of millions of rows (with payload columns): forced broadcast
  vs `autoBroadcastJoinThreshold=-1` (sort-merge); runtime, shuffle bytes from Exchange nodes, memory pressure; compare to the 10 MB default
  threshold; repeat once with AQE on.
* **Exp 5 (P3):** 8/32/128/512 partitions, repartition vs coalesce (start from base 512; coalesce can only reduce); runtime, shuffle bytes,
  task-time skew, output file count.
* **Exp 6 (P3):** cache the feature DataFrame before training: none / MEMORY_ONLY / MEMORY_AND_DISK; training time, cache size, spill. GBT shows
  the biggest effect.
* **Exp 7 (P4):** data growth at fixed cores (ladder 1/3/6/12/24); cores local[1]/[2]/[4] at fixed size; speedup T1/Tn and efficiency;
  explain drops with plans and Spark UI metrics; confirm 4 (v)CPUs; fixed memory.
* **Exp 8 (P4):** same pipeline in Spark and pandas across the ladder; crossover size; where pandas runs out of memory; Spark with and
  without startup time.
* **Cross-review:** P1 reviews P2, P2 reviews P3, P3 reviews P4, P4 reviews P1 (fairness of the experiment).

## 9. Remaining deliverables

README results + test cases, slides (required template) with a pipeline + Spark UI demo, final video, cross-review, final report assembled by P1.
 
