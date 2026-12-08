"""Exp 8 : Analysis of the Spark vs pandas results

In this script we take the results from Exp 8 (results/exp8_spark_vs_pandas.csv), print the table,
check at which data sizes Spark is faster than pandas, and make two charts.


How to run the script :
  python scripts/analyze_exp8.py

Output:
- results/exp8_time_vs_size.png : plot of runtime vs data size for pandas, Spark 1 core and Spark 4 cores
  (with and without Spark's startup time), with a red X where pandas didn't finish
- results/exp8_pandas_memory.png : plot of how much memory pandas used vs the VM's total RAM
"""
import os

import matplotlib
matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import psutil

RESULTS = "results"

# load the results and keep only the runs that finished
df = pd.read_csv(os.path.join(RESULTS, "exp8_spark_vs_pandas.csv"))
ok = df[df["status"] == "ok"]
pd.set_option("display.width", 160)
print(df.round(3).to_string(index=False))

# check at which data sizes Spark (4 cores, including startup) is faster than pandas
spark4 = ok[ok["engine"] == "spark_4core"].set_index("scale_months")
sp = spark4["with_startup_s"].fillna(spark4["median_s"])  # fall back if startup was not measured
pa = ok[ok["engine"] == "pandas"].set_index("scale_months")["median_s"]
both = sorted(set(sp.index) & set(pa.index))
faster = [s for s in both if sp[s] < pa[s]]
print("\nSpark (4 cores, incl. startup) faster than pandas at:",
      ", ".join(f"{x} months" for x in faster) if faster else "none of the sizes pandas finished")
# find the data sizes where pandas didn't finish (out of memory or skipped)
failed = df[(df["engine"] == "pandas") & (df["status"] != "ok")]
if len(failed):
    print("pandas did not finish at:", ", ".join(f"{s} months ({st})" for s, st in zip(failed["scale_months"], failed["status"])))

# chart 1: runtime vs data size
fig, ax = plt.subplots(figsize=(7, 4.5))
lines = [("pandas", "median_s", "pandas (1 core)", "-"),
         ("spark_1core", "median_s", "Spark, 1 core", "-"),
         ("spark_4core", "median_s", "Spark, 4 cores", "-"),
         ("spark_4core", "with_startup_s", "Spark, 4 cores + startup", "--")]
for engine, col, label, style in lines:
    g = ok[ok["engine"] == engine].sort_values("scale_months")
    if len(g) and g[col].notna().any():
        ax.plot(g["scale_months"], g[col], marker="o", linestyle=style, label=label)
# mark the sizes where pandas didn't finish with a red X
ymax = ax.get_ylim()[1]
labels = {"oom": "pandas out of\nmemory", "skipped": "pandas skipped"}
for s, st in zip(failed["scale_months"], failed["status"]):
    ax.plot(s, ymax * 0.95, marker="x", color="red", markersize=10)
    ax.annotate(labels.get(st, "pandas failed"), (s, ymax * 0.95), textcoords="offset points", xytext=(0, -28),
                ha="center", fontsize=8, color="red")
ax.set_xlabel("Data size (months of taxi trips)")
ax.set_ylabel("Pipeline runtime (s)")
ax.set_title("Exp 8: Spark vs pandas")
ax.set_xticks(sorted(df["scale_months"].unique()))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "exp8_time_vs_size.png"), dpi=150)

# chart 2: pandas memory vs data size
mem = ok[ok["engine"] == "pandas"].sort_values("scale_months")
if len(mem):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(mem["scale_months"], mem["peak_rss_mb"] / 1024, marker="o", label="pandas peak memory")
    ram = psutil.virtual_memory().total / 2**30
    ax.axhline(ram, color="red", linestyle="--", label=f"VM total RAM ({ram:.1f} GB)")
    ax.set_xlabel("Data size (months of taxi trips)")
    ax.set_ylabel("Peak memory (GB)")
    ax.set_title("Exp 8: pandas memory use")
    ax.set_xticks(sorted(df["scale_months"].unique()))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "exp8_pandas_memory.png"), dpi=150)

print(f"\nSaved {RESULTS}/exp8_time_vs_size.png, exp8_pandas_memory.png")
