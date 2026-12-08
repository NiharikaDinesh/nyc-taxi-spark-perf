"""Exp 7 : Analysis of the scaling results

In this script we take the results from the three Exp 7 runs (results/exp7_cores1.csv,
exp7_cores2.csv and exp7_cores4.csv), calculate the speedup and efficiency, and make two charts.

- Speedup = time on 1 core / time on N cores
- Efficiency = speedup / N (1.0 means perfect scaling)

Output: 
- results/exp7_summary.csv : this file saves the time, speedup and efficiency for every data size and core count
- results/exp7_time_vs_size.png : this shows the plot of runtime vs data size with one line per core count
- results/exp7_speedup.png : this shows the plot of speedup vs cores with one line per data size, plus the ideal line
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = "results"

# load the three results files and combine them into one table
files = sorted(glob.glob(os.path.join(RESULTS, "exp7_cores*.csv")))
if not files:
    raise SystemExit("No results/exp7_cores*.csv found. Run experiments/exp7_scaling.py first.")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.sort_values(["scale_months", "cores"])

# compare every run to the 1 core run with the same data size
base = df[df["cores"] == 1].set_index("scale_months")["median_s"]
df["speedup"] = df["scale_months"].map(base) / df["median_s"]
df["efficiency"] = df["speedup"] / df["cores"]
# how many cores were actually busy on average (total CPU time / wall-clock time)
# if this is much lower than the number of cores, some cores were sitting idle
df["avg_busy_cores"] = (df["executor_run_time_ms"] / 1000) / df["median_s"]

# save the summary table and print it
cols = ["scale_months", "cores", "median_s", "ret_train_s", "speedup", "efficiency", "avg_busy_cores",
        "shuffle_read_bytes", "disk_spilled_bytes", "ret_rmse"]
df[cols].to_csv(os.path.join(RESULTS, "exp7_summary.csv"), index=False)
pd.set_option("display.width", 160)
print(df[cols].round(3).to_string(index=False))

# chart 1: runtime vs data size
fig, ax = plt.subplots(figsize=(7, 4.5))
for c, g in df.groupby("cores"):
    ax.plot(g["scale_months"], g["median_s"], marker="o", label=f"{c} core{'s' if c > 1 else ''}")
ax.set_xlabel("Data size (months of taxi trips)")
ax.set_ylabel("Pipeline runtime, median of 3 runs (s)")
ax.set_title("Exp 7: runtime vs data size")
ax.set_xticks(sorted(df["scale_months"].unique()))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "exp7_time_vs_size.png"), dpi=150)

# chart 2: speedup vs cores
fig, ax = plt.subplots(figsize=(7, 4.5))
cores = sorted(df["cores"].unique())
ax.plot(cores, cores, linestyle="--", color="gray", label="ideal (linear)")
for s, g in df.groupby("scale_months"):
    ax.plot(g["cores"], g["speedup"], marker="o", label=f"{s} month{'s' if s > 1 else ''}")
ax.set_xlabel("Cores (local[N])")
ax.set_ylabel("Speedup vs 1 core")
ax.set_title("Exp 7: speedup vs cores")
ax.set_xticks(cores)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "exp7_speedup.png"), dpi=150)

print(f"\nSaved {RESULTS}/exp7_summary.csv, exp7_time_vs_size.png, exp7_speedup.png")
