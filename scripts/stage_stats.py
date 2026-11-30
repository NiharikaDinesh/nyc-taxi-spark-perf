"""Print task count + task duration median/max for the post-shuffle stage of the window query."""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pyspark.sql import Window, functions as F
from src.common import get_spark, load_config
from src.pipeline import load_scale

SCALE = int(sys.argv[1]) if len(sys.argv) > 1 else 3
cfg = load_config()                                   # AQE off by default
spark = get_spark(cfg, "stage-stats")
sc = spark.sparkContext
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def get(path):
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}"
    with opener.open(url, timeout=10) as r:
        return json.load(r)

def window_query():
    w = Window.partitionBy("pu_id").orderBy("pickup_ts").rowsBetween(-50, 0)
    return load_scale(spark, cfg, SCALE).withColumn("rolling_avg_dur", F.avg("duration_min").over(w))

for p in (200, 100):
    spark.conf.set("spark.sql.shuffle.partitions", str(p))
    window_query().write.format("noop").mode("overwrite").save()      # warm-up
    seen = {s["stageId"] for s in get("stages")}
    window_query().write.format("noop").mode("overwrite").save()      # measured
    from datetime import datetime
    def t(x): return datetime.strptime(x.replace("GMT", "+0000"), "%Y-%m-%dT%H:%M:%S.%f%z")
    for s in sorted(get("stages?status=complete"), key=lambda s: s["stageId"]):
        if s["stageId"] in seen:
            continue
        wall = (t(s["completionTime"]) - t(s["submissionTime"])).total_seconds()
        print(f"p={p}: stage {s['stageId']:>3} tasks={s['numTasks']:>4} wall={wall:6.2f}s "
              f"sum_task_time={s['executorRunTime']/1000:6.2f}s "
              f"shuffle_write={s['shuffleWriteBytes']/1e6:7.1f}MB shuffle_read={s['shuffleReadBytes']/1e6:7.1f}MB")
        if s["numTasks"] == p:
            q = get(f"stages/{s['stageId']}/{s['attemptId']}/taskSummary?quantiles=0.5,0.95,1.0")["duration"]
            print(f"        post-shuffle task duration: median={q[0]/1000:.2f}s p95={q[1]/1000:.2f}s max={q[2]/1000:.2f}s")
spark.stop()
