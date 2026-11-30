import csv, collections, sys
files = sys.argv[1:] or ["results/exp4_scale1.csv", "results/exp4_scale3.csv"]
groups = collections.defaultdict(dict)
for f in files:
    for r in csv.DictReader(open(f)):
        groups[(r["query"], r["scale_months"], r["aqe"])][int(r["shuffle_partitions"])] = float(r["median_s"])
print(f"{len(groups)} groups (query x scale x aqe)")
print("p      mean_slowdown   worst_case")
for p in sorted({p for g in groups.values() for p in g}):
    sl = [g[p] / min(g.values()) for g in groups.values() if p in g]
    print(f"{p:<6} {sum(sl)/len(sl):>9.2f}x {max(sl):>12.2f}x")
