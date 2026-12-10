# Distributed ML Pipeline Performance Study (Spark, NYC Taxi)

A Spark ML pipeline on NYC yellow-taxi data, used as a testbed for a **performance study**. The pipeline is:

**raw trips -> clean -> join to zone table -> features -> train Linear Regression / GBT to predict trip duration (minutes)**

The model itself is not the focus (RMSE is used to check that the pipeline works correctly). Instead, we change
**one system choice at a time** (file format, partitioning, shuffle settings, join type, caching, cores, data size,
Spark vs pandas), measure it, and **explain why** using Spark query plans and metrics.
 
---

## 1. Results at a glance

All numbers: median of 3 timed runs after 1 warm-up, on 4-vCPU VMs (11 GB RAM for Exp 1–6, 9.7 GiB for Exp 7–8), Spark local mode (details in section 3).

| # | Experiment | Headline result |
|---|---|---|
| 1 | File formats | Parquet is 3.7-6.6x smaller than CSV; Snappy Parquet full scans are **11-14x** faster than CSV at 1 and 3 months. Zstd is the smallest; gzip is the slowest Parquet codec to write. |
| 2 | Partition pruning | `partitionBy(date)` cuts bytes read for a one-day query ~**5x** at 3 months vs `flat` (0.28 MB vs 1.3 MB) and ~**50x** vs `flat_shuffled`. It did **not** make queries faster at this size, and `partitionBy(date, zone)` (6,844 files at 1 month) was ~**100x slower** (27.5 s vs 0.28 s). |
| 3 | Broadcast vs sort-merge | Forced broadcast wins up to 250k dimension rows (21 MB on disk), loses from 500k rows, and **runs out of memory at 10M rows** (839 MB). Spark's default 10 MB threshold picked a safe plan every time. |
| 4 | Shuffle partitions | **`spark.sql.shuffle.partitions = 100`** was the most consistent setting (mean 1.11x off best vs 1.41x for Spark's default of 200). It is now the project default. |
| 5 | repartition vs coalesce | `coalesce` is **6.4x** faster than `repartition` at 8 partitions (0.50 s vs 3.21 s) because it needs no shuffle; `repartition` gets slower as the partition count grows (3.2 s -> 6.4 s for 8 -> 512). |
| 6 | Caching | Caching the feature DataFrame cut Linear Regression **training** time 5.4x (14.3 s -> 2.7 s) and a 5-model LR sweep total 2.7x (52.2 s -> 19.3 s) at 1 month. Everything fit in memory, so the spill case was not exercised. |
| 7 | Scaling | Runtime grows ~linearly with data on 1 core (~6 s per month). 4 cores gave **1.9-3.1x** speedup (efficiency 0.48-0.76): best at 6 months (3.06x, 4 partitions on 4 cores), worse at 12 months (2.48x) because 6 partitions on 4 cores leave 2 cores idle in the second round. |
| 8 | Spark vs pandas | pandas is **faster than Spark at every size it can finish** (1 and 3 months), but runs **out of memory at 6 months** on our 9.7 GiB VM. Spark finished all sizes up to 12 months. |
 
---

## 2. The pipeline in brief

* **Data:** NYC TLC yellow-taxi trips, Jan-Dec 2024, plus the TLC zone lookup table. Cleaned and published as a "scale ladder"
  of 1 / 3 / 6 / 12 (/ 24) months of data (about 2.9 M rows for 1 month, 9.2 M for 3 months).
* **Cleaning:** keep trips with duration in (0, 180] min, distance in (0, 200] miles, non-negative fare, known pickup/dropoff zones,
  pickup date within 2024, and 0-9 passengers (missing passenger count defaults to 1).
* **Target:** `duration_min`. **Features:** pickup hour, day of week, month, is-weekend, trip distance, passenger count, and
  one-hot pickup/dropoff borough (from the zone join).
* **Leakage:** dropoff time is dropped in `clean()`; `fare_amount` is kept for cleaning but never used as a feature.
* **Split:** `split_bucket` is a deterministic hash stored in the data (`< 80` = train), so Spark and pandas use the identical
  split regardless of partitioning.
* **Models:** Linear Regression (50 iterations) and GBT (20 trees, depth 5), both via Spark MLlib; scikit-learn equivalents in
  `src/pandas_baseline.py`. LR RMSE is ~6.96 min at 1 month and ~7.27 min at 3 months.
* **Ladder beyond 12 months:** months are replicated with pickup time shifted 364 days (keeps day-of-week) and keep their
  original `split_bucket`. Experiments 7 and 8 only go up to 12 months.
* **Timezone:** Spark session is pinned to UTC; TLC timestamps are wall-clock, so hours stay correct.

---

## 3. Methodology

* **Harness (`src/harness.py`):** every timed query runs through `run_benchmark`: 1 warm-up + 3 timed runs, **median** reported.
  DataFrame queries are timed with a **noop write** (forces full execution without disk I/O). It also pulls Spark metrics from
  the REST API (input bytes, shuffle read/write, spill, executor run time), saves the formatted query plan, and logs to MLflow.
* **AQE (adaptive query execution)** is always set explicitly per run (default off in `config.yaml`).
* **`spark.driver_memory` fixed at 4g** and `local[4]` unless the experiment varies cores.
* **Hardware (as logged by the harness):** Ubuntu ARM64 VM in UTM, 4 logical cores, 11.1 GB RAM, Python 3.12, Java 17, PySpark 3.5.
  Exp 7 and Exp 8 ran on a second VM with the same setup but 9.7 GiB RAM.
  The VMs' 4 vCPUs are not necessarily 4 physical cores. Data sits on the VM's own disk and is small enough to live in the OS page cache.
* **VM memory changed during the project.** `results/runs.jsonl` (Exp 3 and Exp 4 records) shows the Exp 4 1-month sweep ran with 7.2 GB RAM,
  and the first Exp 4 3-month sweep on that VM was killed by the Linux OOM killer (partial results kept in `results/backup_partial_s3/`,
  **not** used). The 3-month sweep was rerun with 11.1 GB, as was Exp 3. Exp 7 and Exp 8 ran on the 9.7 GiB VM; hardware is not
  recorded for the other experiments.
* **Units.** Memory sizes reported by Linux and Spark are binary (1 GiB = 1024³ bytes, and Spark's `4g` means 4 GiB).
* **Reading the results.** Sub-second runtimes vary run to run (see `min_s` / `max_s` in the CSVs), so for those we rely on bytes/files read and plan evidence rather than small runtime differences.

---

## 4. Experiments

### Exp 1. File formats (CSV / Parquet / snappy / zstd / gzip)

**Question:** how do format and compression affect size on disk, write time, and read time?
**Setup:** 1 and 3 months, written in 5 formats (CSV with explicit schema, Parquet uncompressed/snappy/zstd/gzip). Operations:
`write`, `full_scan`, and `narrow_filter` (`pickup_date >= 2024-01-15`; three selected columns). 

Data: [exp1_file_formats.csv](results/exp1_file_formats.csv).

3-month results (1-month results are in the CSV; file-size ordering is the same):

| format | size on disk | vs CSV | write | full scan | narrow filter | bytes read (narrow) |
|---|---|---|---|---|---|---|
| csv | 669 MB | 1.0x | 6.50 s | 10.81 s | 10.39 s | 669 MB |
| parquet, uncompressed | 182 MB | 3.7x smaller | **2.86 s** | **0.64 s** | 0.51 s | 124 MB |
| parquet, snappy | 126 MB | 5.3x | 3.32 s | 0.78 s | **0.47 s** | 75 MB |
| parquet, zstd | **102 MB** | **6.6x** | 3.23 s | 0.69 s | 0.48 s | 60 MB |
| parquet, gzip | 105 MB | 6.4x | 4.71 s | 0.93 s | 0.53 s | 62 MB |

![Exp 1 file-format results](docs/img/exp1_file_formats.jpeg)

**Takeaways.**
* Compared with Snappy Parquet, CSV is 14x slower to full-scan and 22x slower on the narrow query at 3 months (11x / 17x at 1 month), and **reads the whole file even when the query selects 3 columns and filters on `pickup_date`** (669 MB).
  Parquet reads only the columns needed for the output and filter (e.g. 60-75 MB); the bytes-read column shows the reduction.
* Compression reduces file size but can increase write time: zstd gives the smallest files at nearly Snappy's write cost; gzip compresses about as well as zstd but writes ~45% slower than zstd at 3 months (4.71 s vs 3.23 s).
* Scan-time differences among the Parquet codecs are small (0.64-0.93 s at 3 months, 0.23-0.30 s at 1 month). The runs used warm-cache data and did not separately measure CPU utilization, so we would not read much into the ordering.

**Limits:** two sizes only; warm cache; the mechanism (column pruning + row-group statistics) is inferred from bytes-read, not from a per-format plan comparison.
 
---

### Exp 2. Partitioning by date: pruning, and where it hurts

**Question:** does `partitionBy(date)` let queries skip data, and when does partitioning hurt?
**Layouts** (same rows, Parquet + snappy):

| layout | description |
|---|---|
| `flat` | unpartitioned; files keep the ladder's natural (roughly time-ordered) row order |
| `flat_shuffled` | unpartitioned, same file count, rows randomly spread over files (no date locality) |
| `by_date` | `partitionBy(pickup_date)`; one folder per day (32 at 1 month, 92 at 3) |
| `by_date_zone` | `partitionBy(pickup_date, pu_id)`; the "partitioning hurts" case (6,844 tiny files at 1 month; run at 1 month only, queries `day` and `all` only) |

**Queries:** `day`, `week`, `month`, `all` (full scan), and `nonpart` (filter on a non-partition column, `trip_distance > 30`).
Evidence per cell: median runtime, bytes read (`input_bytes`), files and partitions read (Spark scan metrics), planning time, and
the plan's `PartitionFilters` vs `PushedFilters`. Data: `results/exp2_partition_pruning_1_month.csv`, `..._3_months.csv`.

**Results, 3 months** (median runtime / bytes actually read):

| query | flat | flat_shuffled | by_date |
|---|---|---|---|
| day | 0.14 s / 1.3 MB | 0.19 s / 13.5 MB | 0.66 s / **0.28 MB** (1 of 92 files) |
| week | 0.15 s / 3.3 MB | 0.23 s / 13.5 MB | 0.53 s / 2.7 MB (7 files) |
| month | 0.17 s / 10.0 MB | 0.17 s / 14.9 MB | 0.69 s / 12.0 MB (31 files) |
| all | 0.25 s / 29.8 MB | 0.22 s / 29.8 MB | 0.65 s / 37.9 MB (92 files) |

**Results, 1 month, partitioning-hurts case** (`by_date_zone`, 6,844 files, 67.6 MB on disk vs 38.7 MB for `by_date`):

| query | by_date | by_date_zone |
|---|---|---|
| day | 0.28 s, 1 file | **27.5 s**, 209 files |
| all | 0.24 s, 32 files | **31.1 s**, 6,844 files, 54.8 MB read vs 12.0 MB |

![Exp 2 result 1](docs/img/exp2_1.jpeg)
![Exp 2 result 2](docs/img/exp2_2.jpeg)

**Takeaways and why.**
* **Pruning works as designed.** For `by_date`, `PartitionFilters` restricts the scan to the matching folders: files read were exactly 1 / 7 / 31 for day / week / month, so unneeded folders are never opened.
* **Row order matters as much as partitioning.** `flat` already reads only 1.3 MB for a day because the data is roughly in time order, so each Parquet row group covers a narrow date range and min/max statistics (`PushedFilters`) let Spark skip row groups. In `flat_shuffled` every row group spans all dates, nothing can be skipped, and a day query reads ~10x more (13.5 MB).
* **Runtime did not improve.** The data is tiny (about 125 MB at 3 months) and cached by the OS, so every layout is already sub-second. At 3 months `by_date` was 2.6-4.7x **slower** than `flat`: 0.37-0.51 s of its 0.53-0.69 s is file listing and planning across 92 folders (`plan_s` in the CSV). At 1 month the layouts are indistinguishable. Pruning saves I/O, which is understated here.
* **Over-partitioning is expensive.** `by_date_zone` prunes correctly (209 files for a day) but Spark must discover ~6,800 directories on every query, so even a one-day query takes ~27 s, and each tiny file adds open/footer overhead (the full scan reads 54.8 MB for ~12 MB of useful column data).

**Limits:** only 1 and 3 months were run (the script defaults also include 12; not run). Warm OS cache understates I/O savings; rely on bytes/files/partitions read. Writing `by_date_zone` creates thousands of small files; check `df -h`.
 
---

### Exp 3. Broadcast vs sort-merge join

**Question:** when does forcing a broadcast join stop paying off as the small side grows?
**Setup:** the 1-month fact table joined to a synthetic dimension table of N rows with payload columns (name, sha2 hash, double, code),
N = 10k ... 10M (0.85 MB to 839 MB on disk). The join key is `pmod(xxhash64(trip columns), N)`, so every fact row matches exactly one dimension row and the output size is the same for every N. Strategies: `broadcast` (hint), `sortmerge` (`autoBroadcastJoinThreshold=-1`), `auto` (default 10 MB threshold). Each (size, strategy, AQE) cell runs in its **own Spark process**, so an OOM is a recorded result, not a crashed sweep. Evidence: median runtime, the join Spark actually used (read from the executed plan), broadcast size, shuffle bytes, peak process memory.
Data: `results/exp3_broadcast_vs_sortmerge.csv`, log `exp3_s1.log`.

**Results (AQE off, median runtime and join actually used):**

| dim rows | disk MB | broadcast | sortmerge | auto |
|---|---|---|---|---|
| 10,000 | 0.85 | **0.6 s** BHJ | 1.5 s SMJ | 0.6 s BHJ |
| 100,000 | 8.41 | **0.7 s** BHJ | 1.5 s SMJ | 0.7 s BHJ |
| 250,000 | 21.03 | **1.2 s** BHJ | 2.0 s SMJ | 2.0 s SMJ |
| 500,000 | 42.06 | 2.0 s BHJ | **1.6 s** SMJ | 1.7 s SMJ |
| 1,000,000 | 84.03 | 4.2 s BHJ | **2.1 s** SMJ | 2.0 s SMJ |
| 3,000,000 | 252.06 | 7.8 s BHJ | **3.3 s** SMJ | 3.2 s SMJ |
| 10,000,000 | 839.25 | **OOM** | 9.6 s SMJ | 8.8 s SMJ |

![Exp 3: join time vs dimension table size](docs/img/exp3_join_time.png)
*Chart from `results/exp3_broadcast_vs_sortmerge.csv` (AQE off).*

![MLflow query plan artifact (broadcast vs sort-merge)](docs/img/exp3_broadcastplan.png)

![MLflow query plan artifact (broadcast vs sort-merge)](docs/img/exp3_sortmergeplan.png)

Console output of the final sweep (`exp3_s1.log`), both AQE tables (BHJ = broadcast hash join, SMJ = sort-merge join, OOM = out of memory):

![Exp 3: terminal output with AQE off and AQE on tables](docs/img/exp3_terminal_aqe_tables.png)

**Takeaways and why.**
* **Crossover:** forced broadcast is faster up to 250k rows, loses from 500k rows, and fails at 10M. AQE on gave the same join choices and the same failure; its table is noisier (e.g. `sortmerge` and `auto` ran the identical plan at 3M rows yet differ 6.9 s vs 2.7 s), so the AQE-off table is the evidence.
* **Mechanism:** sort-merge shuffles and sorts both sides (73-336 MB of shuffle files from 10k to 3M rows) but its fact-side cost is constant, so it grows slowly (1.5 s -> 3.3 s). Broadcast skips the shuffle (0 MB written) but must collect the dimension to the driver and build an in-memory hash table whose size is 2-3x its Parquet size (264 MB for the 84 MB table, 535 MB for the 252 MB table). Peak process memory for `broadcast` rose from ~1.6 GB (10k) to ~4.9 GB (3M) while `sortmerge` stayed around 1.6-2.5 GB. So broadcast time grows steeply (0.6 s -> 7.8 s) and eventually fails on a 4 GiB driver; sort-merge streams through bounded sort buffers.
* **The default threshold:** `auto` chose BHJ at 100k rows (8.4 MB) and SMJ from 250k rows (21 MB), exactly where the 10 MB cutoff falls. It never picked a failing plan, though at 250k rows broadcast was still faster (1.2 s vs 2.0 s). Because Spark estimates from on-disk size and the in-memory broadcast is 2-3x larger, raising the threshold is only safe if the dimension is known to be small.

**Limits:** local mode flatters broadcast (no network, one JVM holds the table), so on a real cluster the crossover would probably come at a smaller size. We did not record `BroadcastExchange` timing breakdowns. Single machine, one fact size.
**Note:** an earlier sweep was ruined because two copies ran at the same time (timings 1.5-2x worse). That run is kept as `results/exp3_scale1_contaminated.csv` / `exp3_s1_contaminated.log` for reference and is **not** used.
 
---

### Exp 4. Shuffle partitions (sets the team default)

**Question:** what value of `spark.sql.shuffle.partitions` should the whole project use?
**Setup:** p in {8, 16, 32, 64, 100, 200, 400} x {join (forced sort-merge), groupBy, window} x AQE {off, on}, at 1 and 3 months (12 groups).
Data: `results/exp4_scale1.csv`, `results/exp4_scale3.csv`.

Mean slowdown vs the best setting in each group (`python scripts/analyze_exp4.py`):

| p | mean slowdown | worst case |
|---|---|---|
| 8 | 1.40x | 2.21x |
| 16 | 1.23x | 2.72x |
| 32 | 1.39x | 2.97x |
| 64 | 1.35x | 2.34x |
| **100** | **1.11x** | **1.26x** |
| 200 (Spark default) | 1.41x | 2.42x |
| 400 | 1.62x | 2.89x |

![Exp 4: mean slowdown by shuffle partition count](docs/img/exp4_slowdown.png)
*Mean slowdown vs the best setting in each of the 12 groups (the table above).*

Output of `scripts/analyze_exp4.py` and the best setting per group (200 = Spark default):

![Exp 4: analyze_exp4 output](docs/img/exp4_terminal_slowdown_table.png)

![Exp 4: best partition count per group, 1 month](docs/img/exp4_terminal_best_per_group_1m.png)

![Exp 4: best partition count per group, 3 months](docs/img/exp4_terminal_best_per_group_3m.png)

![MLflow runs table for Exp 4](docs/img/exp4_mlrun.png)

**Decision: `spark.shuffle_partitions: 100`** in `config.yaml` (best mean and best worst case; ~27% faster on average than 200; 200 was the best setting in **none** of the 12 groups). Examples: window, 3 months, AQE off: 9.45 s at 200 vs 7.60 s at 100; join, 3 months, AQE off: 6.30 s at 200 vs 3.24 s at 32.

**Why (window query, 3 months, AQE off, p=200 vs p=100; from `scripts/stage_stats.py`).**
* The two physical plans are identical except for `Exchange hashpartitioning(pu_id, 200)` vs `(pu_id, 100)`; the partition count is the only variable.
* The shuffle moves the same data either way (279 vs 281 MB), so 200 is slower because of **per-task overhead, not extra data**: the post-shuffle stage ran 6.46 s vs 5.85 s, with ~2.3 s more total task time (24.4 s vs 22.2 s), because half of the 200 tasks are nearly empty (median 0.02 s) but each still pays launch, deserialization and shuffle-fetch costs. The map side is also slower (2.17 s vs 1.68 s) because each map task writes 200 blocks instead of 100.
* Skew exists (the window is `partitionBy(pu_id)`, at most ~265 zones) but is not the bottleneck: the slowest task is ~a quarter of the stage time at both settings. An earlier hypothesis that 100 balances load better was **not** supported.
* Too few partitions is not better: p=8 and p=16 have the worst worst-cases (2.2x, 2.7x); AQE can merge small shuffle partitions but cannot split large ones. With AQE on, differences shrink because AQE coalesces small partitions at runtime.

**Limits:** only 1 and 3 months tested; the best value may rise with more data. The middle settings (8-64) are noisy and groupBy runs last only 0.2-1 s, so differences there are within noise. The stage breakdown is a single run; the 3-run sweep medians are the primary result.
 
---

### Exp 5. Partition count: repartition vs coalesce

**Question:** what does changing the partition count cost, and how do `repartition` (full shuffle) and `coalesce` (narrow, can only reduce) compare?
**Setup:** 3 months, starting from a cached 512-partition input (so both methods start from identical data); target 8 / 32 / 128 / 512 partitions; AQE off; timed with a noop write. Separate untimed runs collect task-time skew (Spark REST API) and write real Parquet to count output files. 

Data: [exp5_repartition_coalesce.csv](results/exp5_repartition_coalesce.csv).

| partitions | repartition | coalesce | repartition shuffle write | worst-stage task p50 (rep / coal) | worst-stage skew p95/p50 (rep / coal) | output files, size (rep) |
|---|---|---|---|---|---|---|
| 8 | 3.21 s | **0.50 s** | 327 MB | 17 ms / 160 ms | 1.76 / 1.02 | 8, 161 MB |
| 32 | 3.39 s | **0.48 s** | 335 MB | 18 ms / 51 ms | 1.72 / 1.39 | 32, 164 MB |
| 128 | 4.39 s | **0.53 s** | 365 MB | 26 ms / 13 ms | 1.60 / 1.70 | 128, 179 MB |
| 512 | 6.41 s | 0.72 s | 432 MB | 26 ms / 4 ms | 2.08 / 1.75 | 512, 186 MB |

![Exp 5 repartition vs. coalesce results](docs/img/exp5_repartition_coalesce.jpeg)

**Takeaways and why.**
* `coalesce` is 6.4x (8 partitions) to 8.9x (512) faster in this setup: it avoids a shuffle and, when reducing the count, combines adjacent partitions without redistributing records (0 bytes shuffled). `repartition` writes 327-432 MB of shuffle data and runs a second stage of tasks (1,024 tasks at 512 vs 512 for coalesce).
* `repartition` cost rises with the target count (3.2 s -> 6.4 s), and shuffle bytes rise too (327 -> 432 MB), consistent with more, smaller shuffle blocks.
* With coalesce, per-task time falls as partitions increase (160 ms -> 4 ms) while total time rises slightly (0.50 -> 0.72 s), consistent with scheduling overhead contributing more as tasks get smaller.
* Output files equal the partition count; the repartition output at 512 files was about 16% larger than at 8 files (186 MB vs 161 MB). Task-time skew stayed low everywhere (p95/p50 <= 2.1).
* Use `coalesce` to reduce partitions cheaply (e.g. before writing); use `repartition` when you need to increase partitions, rebalance, or partition by a column. Skew was low in the measured task metrics; `coalesce` can produce uneven partitions when the source is not evenly distributed.

**Limits:** one data size; measured from a cached input with a noop write, so the cost of reading and computing the input is excluded; `coalesce(512)` of a 512-partition input is a no-op (its 0.72 s is the baseline cost of scanning the cached data).
 
---

### Exp 6. Caching the training DataFrame

**Question:** when does `persist()` on the feature DataFrame speed up training, what does it cost, and what happens when it does not fit?
**Setup:** levels `none`, `MEMORY_ONLY`, `MEMORY_AND_DISK`, `DISK_ONLY` x workloads `lr` (one Linear Regression), `gbt` (one GBT), `lr_sweep` (five LRs, `regParam` 0 / 0.01 / 0.1 / 0.5 / 1.0, like hyperparameter tuning). One run = clear cache -> build cache (`persist` + `count`) -> train -> RMSE on test. Reported: `cache_s`, `train_s`, `total_s = cache_s + train_s` (the honest comparison), cache size, cached fraction, stages, spill. Data: `results/exp6_caching_1_month.csv`, `results/exp6_caching_3_months.csv`.

**1 month** (`total_s`, with `train_s` in parentheses):

| workload | none | MEMORY_ONLY | MEMORY_AND_DISK | DISK_ONLY |
|---|---|---|---|---|
| lr | 14.3 s (14.3) | 9.6 s (2.7) | 9.4 s (3.1) | 9.7 s (2.7) |
| gbt | 152.6 s (152.6) | 105.6 s (95.1) | 112.4 s (105.7) | **81.7 s** (75.3) |
| lr_sweep (5 fits) | 52.2 s (52.2) | 19.3 s (13.5) | 19.4 s (13.6) | 19.1 s (13.2) |

**3 months** (LR workloads only): `lr` 20.6 s -> 16.2 s (cached, any level); `lr_sweep` 109.6 s -> 51.1 s (MEMORY_ONLY) / 49.3 s (MEMORY_AND_DISK) / **41.3 s** (DISK_ONLY).

![Exp 6 results](docs/img/exp6.jpeg)

**Takeaways and why.**
* **Caching helps when the data is reused.** Without a cache every pass re-runs the whole lineage (read Parquet -> zone join -> time features -> one-hot -> assemble). Cached LR training dropped from 5 stages to 2 and from 14.3 s to ~2.7 s at 1 month; the 5-fit sweep shows the biggest total gain (2.7x at 1 month, 2.1-2.7x at 3 months), since the cost of building the cache is paid once and amortized.
* **Cache cost is not free:** building it took 6-8 s at 1 month and 11-16 s at 3 months, because the first pass still runs the full lineage. For a single LR fit the net gain is smaller (1.5x at 1 month, 1.3x at 3 months).
* **GBT** also gets faster with caching (152.6 s -> 82-112 s), though the gain is smaller than for LR. Even with level `none`, MLlib's GBT persists its own binned copy of the input (visible as "binned tree points" in the Spark UI Storage tab), so the lineage is not recomputed on every one of its ~200 stages. Only 1 month was run for GBT.
* **Correctness:** RMSE is identical across all cache levels (1 month: LR 6.960, GBT 5.762).
* **Everything fit in memory.** The cache was 35 MB (1 month) / 113 MB (3 months) against 720 MB of storage memory (`cached_fraction = 1.0`, zero spill), so the "does not fit" behaviour of `MEMORY_ONLY` vs `MEMORY_AND_DISK` was **not** exercised, and the differences between the three cache levels are small. `DISK_ONLY` was fastest for GBT and the 3-month sweep, which we did not investigate and treat as unexplained (possibly noise or lower memory pressure on a 4 GiB driver); each is a single configuration.

**Limits:** GBT only at 1 month; LR workloads at 1 and 3 months; no case where the cache exceeds memory.
 
---

### Exp 7. Scaling with data size and cores

**Question:** how does runtime change with more data and more cores?
**Setup:** full pipeline with Linear Regression at 1 / 3 / 6 / 12 months and `local[1]`, `local[2]`, `local[4]`. Spark fixes its core count at session start, so the script is run once per core count. Speedup = T(1 core) / T(N cores), efficiency = speedup / N, `avg_busy_cores` = executor run time / wall time. Data: `results/exp7_cores{1,2,4}.csv`, `results/exp7_summary.csv`.

Runtime (s) and speedup / efficiency:

| months | 1 core | 2 cores | 4 cores | speedup (2 / 4) | efficiency (2 / 4) | avg busy cores at 4 |
|---|---|---|---|---|---|---|
| 1 | 5.97 | 4.64 | 3.11 | 1.29x / 1.92x | 0.64 / 0.48 | 2.4 |
| 3 | 17.86 | 10.22 | 7.60 | 1.75x / 2.35x | 0.87 / 0.59 | 3.0 |
| 6 | 37.22 | 24.20 | 12.18 | 1.54x / **3.06x** | 0.77 / **0.76** | 3.7 |
| 12 | 74.60 | 40.98 | 30.13 | 1.82x / 2.48x | 0.91 / 0.62 | 2.8 |

![Exp 7: runtime vs data size](results/exp7_time_vs_size.png)
![Exp 7: speedup vs cores](results/exp7_speedup.png)

**Takeaways.**
* **Data size:** on 1 core, runtime is ~linear in data (5.97 / 17.9 / 37.2 / 74.6 s for 1 / 3 / 6 / 12 months, i.e. ~6 s per month). About 80% of the time is model training; feature prep is 4-6%.
* **Cores:** more cores help but fall well short of linear. The smallest job (1 month) scales worst (1.92x at 4 cores); fixed per-job costs (planning, task scheduling) are likely a large share of a 3-second run, but we did not measure that. 2 cores is the most efficient (0.64-0.91); the 4-core runs keep only 2.4-3.7 of 4 cores busy on average (the 1-core runs keep ~0.93-0.99 busy), so cores sit idle part of the time.
* **Why 12 months scales worse than 6:** we checked the partition counts with `getNumPartitions()`. At 6 months the data splits into 4 partitions, one per core, so 3.7 cores stay busy (3.06x). At 12 months it splits into 6 partitions: on 4 cores that is one full round of 4 tasks, then a second round of 2 tasks while 2 cores sit idle (2.8 busy, 2.48x, and only 1.36x faster than 2 cores). On 2 cores the same 6 partitions split evenly (3 rounds of 2), which is why 12 months has the best 2-core efficiency (0.91). The spread between timed runs is small (29.4-30.6 s at 12 months), so this is not run-to-run noise. Spill was zero in every run.
* The 4 vCPUs are not necessarily 4 physical cores, which could also lower 4-core efficiency.

**Limits:** one machine; local mode (no network or multi-executor effects); 24 months not run. A fix to try is repartitioning to a multiple of the core count so no cores sit idle.
 
---

### Exp 8. Spark vs pandas

**Question:** at what size does Spark beat pandas, and at what size does pandas run out of memory?
**Setup:** the same pipeline (load, zone join, features, Linear Regression) in pandas + scikit-learn (1 core) and in Spark (reusing the Exp 7 timings for 1 and 4 cores). Each pandas size runs in its **own process**; once one size fails, larger sizes are skipped. Spark's cold start (measured separately, median of 3: **~2.4 s**) is reported on top of the Spark time as `with_startup_s`. Data: `results/exp8_spark_vs_pandas.csv`.

| months | pandas | Spark, 1 core | Spark, 4 cores | Spark, 4 cores + startup | pandas peak memory |
|---|---|---|---|---|---|
| 1 | **1.43 s** | 5.97 s | 3.11 s | 5.50 s | 2.7 GiB |
| 3 | **4.53 s** | 17.86 s | 7.60 s | 9.99 s | 6.7 GiB |
| 6 | **OOM** (killed) | 37.22 s | 12.18 s | 14.57 s | - |
| 12 | skipped | 74.60 s | 30.13 s | 32.52 s | - |

![Exp 8: Spark vs pandas runtime](results/exp8_time_vs_size.png)
![Exp 8: pandas memory](results/exp8_pandas_memory.png)

**Takeaways.**
* **There is no speed crossover on this machine.** Wherever pandas finishes, it is 1.7-2.2x faster than Spark on 4 cores (1.43 vs 3.11 s; 4.53 vs 7.60 s), and 2.2-3.8x faster once Spark's ~2.4 s startup is added. The same data fits in one process, so pandas pays none of Spark's task-scheduling, serialization or JVM overhead.
* **The crossover is feasibility, not speed.** pandas used 2.7 GiB at 1 month and 6.7 GiB at 3 months, and was killed at 6 months on the 9.7 GiB VM; at roughly 2 GiB per month it would need about 13 GiB. Spark finished every size because it processes partitions in bounded memory (4 GiB driver).
* **RMSE agreement:** Spark and pandas agree to ~0.02 min (6.960 vs 6.983 at 1 month; 7.273 vs 7.296 at 3 months). Spark logged a "Cholesky solver failed" warning and fell back to its iterative L-BFGS solver, while scikit-learn solves directly, which likely explains the small difference (category handling could also contribute).

**Limits:** pandas is single-core by design; the Spark numbers come from Exp 7 runs (same code, different session); only the sizes 1, 3, 6, 12 were tried, so the exact memory limit lies between 3 and 6 months. Peak memory is the process's resident memory (`peak_rss_mb` in the CSV, which is in MiB).
 
---

## 5. How to reproduce

### 5.1 Environment

**Tested:** Ubuntu ARM64 VM (UTM), 4 vCPU, **>= 10 GB RAM**, **Python 3.12**, **Java 17**, PySpark 3.5.

Why these versions (we hit each of these):
* **Java 17 (or 21).** Java 23+ crashes Spark 3.5 (`getSubject is not supported`).
* **Python 3.12.** On 3.14, PySpark 3.5 fails (`No module named 'distutils'`, pickling `RecursionError`).
* **>= 10 GB RAM.** With 7 GB the Linux OOM killer terminated Spark mid-experiment.
* The venv is a **uv** venv (no pip inside): use `uv pip install`.

```bash
sudo apt install -y openjdk-17-jre-headless curl
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
 
cd nyc-taxi-spark-perf
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt "setuptools<81"
 
# every new terminal (put these two lines in ~/.bashrc):
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64      # ...-amd64 on x86
export PATH=$JAVA_HOME/bin:$PATH
 
python -m pytest -q          # unit tests; the Spark tests need Java 17 and skip if pyspark is missing
```

Keep the project on the VM's own disk (not a UTM shared folder).

### 5.2 Data

The data is not in the repo (`data/` is git-ignored). All settings live in `config.yaml` and can be overridden with `--set a.b=value`.

```bash
python scripts/download_data.py                 # 12 months of 2024 + zone lookup (skips files already present)
python scripts/build_data.py --scales 1 3 6 12  # builds data/ladder/scale_01m, 03m, 06m, 12m
python -m src.pipeline --scale 1 --model lr     # smoke test: prints RMSE (~6.96) and timings
```

(`--months 1` on `download_data.py` and `--scales 1` on `build_data.py` give a quick 1-month sample.)

### 5.3 Before any timed run (important)

* Close IDEs (PyCharm/IntelliJ used ~3 GB RAM and caused the OOM kill) and the MLflow UI. Run from a plain terminal or over SSH.
* Keep the host awake (`caffeinate -dimsu` on a Mac), plugged in. A sleeping host freezes the VM.
* **One benchmark at a time.** Check `free -h` shows >= 5 GB available, and `pgrep -af "pyspark|spark"` is empty. Two concurrent sweeps ruined an earlier Exp 3 run.
* The per-experiment CSV in `results/` is **overwritten** by the next run of that experiment: copy it right after (names below). Sweeps have no resume.
* Do a dry run first: `--set harness.warmup_runs=0 --set harness.timed_runs=1`.

### 5.4 Run each experiment

Run from the repo root with the venv active and `JAVA_HOME` set. Long sweeps are best started with `nohup ... > log 2>&1 &`
(check progress with `pgrep -af exp` and `wc -l results/runs.jsonl`; stdout is buffered).

| Exp | Needs | Command | Output (copy as) |
|---|---|---|---|
| 1 | scales 1, 3 | `python -m experiments.exp1_file_formats --scales 1 3` | `results/exp1_file_formats.csv` |
| 2 | scales 1, 3 | `python -m experiments.exp2_partition_pruning --scales 1 --hurt-scales 1`, then `... --scales 3 --hurt-scales` (no hurt scale at 3 months) | `results/exp2_partition_pruning.csv` -> `exp2_partition_pruning_1_month.csv`, `exp2_partition_pruning_3_months.csv` (also `exp2_layouts.csv`, `exp2_checks.csv`, `exp2_report.md`, `exp2_plans/`). Writing the `by_date_zone` layout creates thousands of small files (check `df -h`). |
| 3 | scale 1 | `python -m experiments.exp3_broadcast_vs_sortmerge --scale 1` | `results/exp3_broadcast_vs_sortmerge.csv` (log it: `> exp3_s1.log`) |
| 4 | scales 1, 3 | `python -m experiments.exp4_shuffle_partitions --scales 1` then `--scales 3` | `results/exp4_shuffle_partitions.csv` -> `exp4_scale1.csv`, `exp4_scale3.csv` (~15 min per scale on our VM) |
| 5 | scale 3 | `python -m experiments.exp5_repartition_coalesce --scales 3` | `results/exp5_repartition_coalesce.csv` |
| 6 | scales 1, 3 | `python -m experiments.exp6_caching --scales 1` (all workloads, GBT is slow) and `python -m experiments.exp6_caching --scales 3 --workloads lr lr_sweep` | `results/exp6_caching.csv` -> `exp6_caching_1_month.csv`, `exp6_caching_3_months.csv` (also `exp6_checks.csv`, `exp6_report.md`, `exp6_plans/`) |
| 7 | scales 1, 3, 6, 12 | `python -m experiments.exp7_scaling --set "spark.master=local[1]"`, then `local[2]`, then `local[4]` (quote the setting: some shells treat `[ ]` as a filename pattern). About 15 min for all three. | `results/exp7_cores{1,2,4}.csv` |
| 8 | **Exp 7 first** (`cores1` and `cores4` CSVs) | `python -m experiments.exp8_spark_vs_pandas` | `results/exp8_spark_vs_pandas.csv` (where pandas runs out of memory depends on RAM: 6 months on our 9.7 GiB VM) |

Quick dry-run examples:

```bash
python -m experiments.exp2_partition_pruning --scales 1 --hurt-scales 1 --set harness.warmup_runs=0 --set harness.timed_runs=1
python -m experiments.exp3_broadcast_vs_sortmerge --scale 1 --sizes 10000 1000000 --aqe false --set harness.warmup_runs=0 --set harness.timed_runs=1
python -m experiments.exp6_caching --scales 1 --workloads lr lr_sweep --set harness.warmup_runs=0 --set harness.timed_runs=1
```

### 5.5 Analysis and plots

```bash
python scripts/analyze_exp4.py              # slowdown table that picked shuffle_partitions=100
python scripts/stage_stats.py 3             # per-stage evidence for Exp 4 (tasks, task time, shuffle bytes)
python scripts/analyze_exp7.py              # exp7_summary.csv, exp7_time_vs_size.png, exp7_speedup.png
python scripts/analyze_exp8.py              # exp8_time_vs_size.png, exp8_pandas_memory.png
```

### 5.6 Browse runs in MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open the **Model training** tab -> Runs -> Columns -> add `median_s`, `shuffle_read_bytes`, `shuffle_partitions`. Open a run -> Artifacts -> `plan_formatted.txt` for the query plan.
Spark UI while a job runs: http://localhost:4040. `results/runs.jsonl` holds one record per benchmarked run (in this snapshot: Exp 3 and Exp 4); `mlruns/` holds the saved plans and per-run timings (`mlflow.db` itself is git-ignored).
 
---

## 6. Repository layout

| Path | What |
|---|---|
| `config.yaml` | single shared config (override with `--set a.b=value`) |
| `src/schema.py`, `src/common.py` | column contract; config loader and `get_spark()` (AQE, shuffle, broadcast threshold set explicitly) |
| `src/stages/` | `ingest_clean.py` (read, clean, scale ladder), `joins.py` (zone joins, `join.strategy`), `features.py`, `models.py` (LR + GBT, caching) |
| `src/pipeline.py` | end-to-end run (`--bench` wraps it in the harness) |
| `src/harness.py` | warm-up + timed runs, median, noop write, REST metrics, MLflow |
| `src/pandas_baseline.py` | same logic in pandas + scikit-learn |
| `src/fsutil.py` | filesystem / plan-text helpers for Exp 2 and Exp 3 |
| `experiments/exp1_*.py` ... `exp8_*.py` | one script per experiment |
| `scripts/` | `download_data.py`, `build_data.py`, `analyze_exp4.py`, `analyze_exp7.py`, `analyze_exp8.py`, `stage_stats.py` |
| `tests/` | unit tests (pandas baseline, Spark stages, `fsutil`, Exp 1, 3, 5, 7, 8 helpers) |
| `results/` | all result CSVs and plots; `backup_partial_s3/` = killed Exp 4 run (not used) |
| `exp3_s1.log`, `exp4_s1.log`, `exp4_s3.log` | console logs of the final sweeps |

Design contracts: stage functions are `stage(spark, df, cfg) -> df`; cleaned columns are
`pickup_ts, pickup_date, pu_id, do_id, passenger_count, trip_distance, fare_amount, duration_min, split_bucket`.
 
---

## 7. Troubleshooting (all hit during setup and runs)

| Symptom | Fix |
|---|---|
| `getSubject is not supported` | Java too new: install 17 and export `JAVA_HOME` |
| `java -version` still shows the wrong version | `hash -r; which java`; `sudo update-alternatives --config java` |
| Works in terminal, not in the IDE | the IDE ignores shell exports: set `JAVA_HOME` in its run configuration |
| `No module named 'distutils'` | Python 3.12 venv + `uv pip install "setuptools<81"` |
| `PicklingError ... RecursionError` | Python 3.14: rebuild the venv with 3.12 |
| `externally-managed-environment` | system pip was called: use `uv pip install ...` |
| `No module named 'src'` in pytest | use `python -m pytest -q` |
| Spark test: hour 15 instead of 10 | timezone: build test timestamps with `spark.sql("SELECT TIMESTAMP'...'")`, not Python `datetime` |
| Sweep died with no error in the log | `sudo dmesg \| grep -i "out of memory"`: OOM killer. Close the IDE, give the VM >= 10 GB |
| Sweep "stopped" after the VM slept | host slept: use `caffeinate -dimsu` and rerun (no resume) |
| `tail -f` shows nothing for a long time | Python buffers redirected stdout: use `wc -l results/runs.jsonl` |
| VM clock hours behind | `sudo timedatectl set-ntp true; sudo systemctl restart systemd-timesyncd` (durations are unaffected, only timestamps) |
 
---

## 8. Caveats (read before quoting numbers)

* **Single machine.** Each experiment ran on one 4-vCPU VM in Spark local mode (Exp 1–6 on an 11 GB VM, Exp 7–8 on a 9.7 GiB VM): no network shuffle, one JVM, so conclusions about distributed clusters are inferences (e.g. the broadcast crossover would likely come earlier on a cluster).
* **Small data, warm cache.** The largest dataset used is 12 months (~1.5 GB of input). Page-cached data understates I/O savings (Exp 1, Exp 2), so we rely on bytes/files/partitions read.
* **Noise.** Medians of 3 runs; sub-second runtime differences and anything under ~2x are within run-to-run variation.
* **Coverage gaps:** Exp 2 not run at 12 months; Exp 4 only at 1 and 3 months; GBT only at 1 month (Exp 6); no cache-exceeds-memory case (Exp 6); the 24-month rung is built-in but unused.
* **Open questions:** why `DISK_ONLY` was fastest for GBT / the 3-month sweep (Exp 6); the small Spark-vs-pandas RMSE difference (Exp 8) is likely due to Spark falling back to an iterative solver, but we did not confirm it.

---

## 9. Testing

How we know the code works:

* **Unit tests** (`python -m pytest -q`, in `tests/`):
  * pandas baseline: pandas builds the same features as Spark, and the models beat a naive baseline
  * Spark stages: cleaning, joins and features produce the expected columns and values
  * `fsutil`: expected file and partition counts for Exp 2 match what is on disk
  * Exp 3 helpers: the synthetic dimension table and join key behave as designed
  * Exp 7 and 8: core count from `spark.master`, the speedup/efficiency/busy-cores math, and Exp 8's out-of-memory handling and analysis (`tests/test_exp7_exp8.py`)

* **Sanity checks:**
  * RMSE is identical across every setting within an experiment (e.g. 6.960143 at 1 month and 7.272809 at 3 months
    for every cache level and core count), so settings change speed, not the answer.
  * Spark and pandas run the same pipeline and agree on RMSE to ~0.02 min (6.960 vs 6.983 at 1 month,
    7.273 vs 7.296 at 3 months), a cross-check that both implementations are correct (Exp 8).
  * All Exp 2 layouts return identical query results (checked before timing).
  * In Exp 2 and Exp 3, the files/partitions read and the join Spark actually used were checked against the
    filesystem and the executed plan.
* **Trends:** on 1 core, runtime grows roughly linearly with data (5.97 s at 1 month to 74.6 s at 12 months).
* **Timing hygiene:** 1 warm-up + 3 timed runs (median), one benchmark at a time. A run with two overlapping
  sweeps was 1.5-2x slower, so it was discarded (kept as `results/exp3_scale1_contaminated.csv`) and rerun.

## 10. Use of AI
We used AI assistants (Claude) as a support tool during this project, mainly for understanding Spark concepts, debugging setup and code errors, checking helper code and unit tests, and reviewing the combined repository for gaps. All experiments were run by us on our own VMs, and every number in this README comes from our own result files and logs, not from the AI.
