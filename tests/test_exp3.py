"""Tests for Exp 3 (broadcast vs sort-merge).

Part 1 needs no Spark: the error classifier, the per-cell subprocess runner (with a fake worker) and the sweep logic
(skip-after-failure, crossover detection, CSV output).
Part 2 uses real Spark on tiny data (skipped automatically if pyspark is missing): the synthetic dimension table, join
correctness for every strategy, which join Spark picks, and one end-to-end worker run that exercises the REST-API parsing.
"""
import csv
import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest
import yaml

import experiments.exp3_broadcast_vs_sortmerge as m
from src.common import load_config

REAL_POPEN = subprocess.Popen


# ===================================================================== part 1: no Spark needed
@pytest.mark.parametrize("msg,expected", [
    ("java.lang.OutOfMemoryError: Java heap space", "oom"),
    ("org.apache.spark.memory.SparkOutOfMemoryError: Not enough memory to build and broadcast the table", "oom"),
    ("java.lang.OutOfMemoryError: GC overhead limit exceeded", "oom"),
    ("Could not execute broadcast in 300 secs. You can increase the timeout for broadcasts", "broadcast_timeout"),
    ("Could not execute broadcast in 300 secs.", "broadcast_timeout"),
    ("AnalysisException: cannot resolve 'x'", "error"),
    ("", "error"),
])
def test_classify_error(msg, expected):
    assert m.classify_error(msg) == expected


def test_default_sizes_are_ascending_and_cross_the_10mb_threshold():
    assert m.DEFAULT_SIZES == sorted(m.DEFAULT_SIZES)
    assert min(m.DEFAULT_SIZES) <= 10_000        # small enough that Spark's default would broadcast it
    assert max(m.DEFAULT_SIZES) >= 1_000_000     # large enough that it would not
    assert set(m.STRATEGIES) == {"broadcast", "sortmerge", "auto"}


def test_dim_path_lives_next_to_ladder_and_encodes_size():
    cfg = {"paths": {"ladder_dir": "/x/data/ladder"}}
    assert m.dim_path(cfg, 250000) == "/x/data/exp3/dim_250000"


FORMATTED_SMJ = """== Physical Plan ==
* Project (9)
+- * SortMergeJoin Inner (8)
   :- * Sort (4)
   :  +- Exchange (3)
   :     +- * Project (2)
   :        +- Scan parquet (1)
   +- * Sort (7)
      +- Exchange (6)
         +- Scan parquet (5)

(3) Exchange
Input [5]: [pickup_ts#1, join_key#2]
Arguments: hashpartitioning(join_key#2, 8), ENSURE_REQUIREMENTS, [plan_id=11]

(6) Exchange
Input [5]: [dim_key#3]
Arguments: hashpartitioning(dim_key#3, 8), ENSURE_REQUIREMENTS, [plan_id=12]
"""

SIMPLE_SMJ = """SortMergeJoin [join_key#2], [dim_key#3], Inner
:- Sort [join_key#2 ASC NULLS FIRST], false, 0
:  +- Exchange hashpartitioning(join_key#2, 8), ENSURE_REQUIREMENTS, [plan_id=11]
+- Sort [dim_key#3 ASC NULLS FIRST], false, 0
   +- Exchange hashpartitioning(dim_key#3, 8), ENSURE_REQUIREMENTS, [plan_id=12]
"""

FORMATTED_BHJ = """== Physical Plan ==
* BroadcastHashJoin Inner BuildRight (5)
:- * Scan parquet (1)
+- BroadcastExchange (4)
   +- Scan parquet (3)

(4) BroadcastExchange
Arguments: HashedRelationBroadcastMode(List(input[0, bigint, false]),false), [plan_id=7]
"""


def test_summarize_plan_counts_shuffles_in_both_plan_styles():
    assert m.summarize_plan(FORMATTED_SMJ) == {"join_plan": "SMJ", "n_exchanges": 2}
    assert m.summarize_plan(SIMPLE_SMJ) == {"join_plan": "SMJ", "n_exchanges": 2}


def test_summarize_plan_broadcast_join_has_no_hash_shuffle():
    assert m.summarize_plan(FORMATTED_BHJ) == {"join_plan": "BHJ", "n_exchanges": 0}
    assert m.summarize_plan("no join here") == {"join_plan": None, "n_exchanges": 0}


def test_fmt_cell():
    assert m.fmt_cell(None) == "-"
    assert m.fmt_cell({"status": "oom"}) == "OOM"
    assert m.fmt_cell({"status": "ok", "median_s": 1.234, "join_plan": "BHJ"}) == "1.2s BHJ"
    assert m.fmt_cell({"status": "ok", "median_s": 9.0}) == "9.0s ?"


STUB = textwrap.dedent('''
    import json, os, signal, sys, time
    n = int(sys.argv[sys.argv.index("--sizes") + 1]); s = sys.argv[sys.argv.index("--strategies") + 1]
    a = sys.argv[sys.argv.index("--aqe") + 1]
    if n == 1:
        print("WARN some spark noise"); print("EXP3_RESULT " + json.dumps(
            {"dim_rows": n, "strategy": s, "aqe": a, "status": "ok", "median_s": 1.5, "join_plan": "BHJ"})); print("trailing noise")
    elif n == 2:
        print("EXP3_RESULT " + json.dumps({"dim_rows": n, "strategy": s, "aqe": a, "status": "oom", "error": "heap"}))
    elif n == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    elif n == 4:
        print("Traceback (most recent call last):"); print("ValueError: boom"); sys.exit(1)
    elif n == 5:
        time.sleep(60)
''')


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    stub = tmp_path / "stub_worker.py"
    stub.write_text(STUB)
    seen = []

    def fake_popen(cmd, **kw):
        seen.append(cmd)
        return REAL_POPEN([sys.executable, str(stub)] + cmd[3:], **kw)    # drop "python -m <module>"

    monkeypatch.setattr(m.subprocess, "Popen", fake_popen)
    return seen


class Args:
    scale = 1
    set = []
    config = None
    timeout = 20


def test_run_cell_parses_result_among_noise(fake_worker):
    r = m.run_cell(Args, 1, "broadcast", "false")
    assert (r["status"], r["median_s"], r["join_plan"]) == ("ok", 1.5, "BHJ")


def test_run_cell_reports_oom_as_a_result(fake_worker):
    assert m.run_cell(Args, 2, "broadcast", "true")["status"] == "oom"


def test_run_cell_detects_a_killed_process(fake_worker):
    r = m.run_cell(Args, 3, "broadcast", "false")
    assert r["status"] == "killed" and "exit=-9" in r["error"]


def test_run_cell_reports_crash_with_log_tail(fake_worker):
    r = m.run_cell(Args, 4, "sortmerge", "false")
    assert r["status"] == "crashed" and "ValueError: boom" in r["error"]


def test_run_cell_kills_a_hung_cell(fake_worker):
    class Slow(Args):
        timeout = 2
    t0 = time.time()
    r = m.run_cell(Slow, 5, "broadcast", "false")
    assert r["status"] == "timeout" and time.time() - t0 < 30


def test_run_cell_passes_arguments_to_the_worker(monkeypatch):
    captured = {}

    class FakeProc:
        pid, returncode = 1, 0

        def communicate(self, timeout=None):
            return 'EXP3_RESULT {"dim_rows": 7, "strategy": "auto", "aqe": "true", "status": "ok", "median_s": 1.0}\n', None

    def fake_popen(cmd, **kw):
        captured["cmd"], captured["kw"] = cmd, kw
        return FakeProc()

    monkeypatch.setattr(m.subprocess, "Popen", fake_popen)

    class A(Args):
        set = ["harness.timed_runs=1", "spark.master=local[2]"]
        config = "/tmp/c.yaml"
        scale = 3

    m.run_cell(A, 7, "auto", "true")
    cmd = captured["cmd"]
    assert "--worker" in cmd
    assert cmd[cmd.index("--sizes") + 1] == "7" and cmd[cmd.index("--strategies") + 1] == "auto"
    assert cmd[cmd.index("--aqe") + 1] == "true" and cmd[cmd.index("--scale") + 1] == "3"
    assert cmd.count("--set") == 2 and "harness.timed_runs=1" in cmd and cmd[cmd.index("--config") + 1] == "/tmp/c.yaml"
    assert captured["kw"].get("start_new_session") is True            # lets a timeout kill the whole process group


# ----- sweep logic (run_cell replaced by a fake)
@pytest.fixture
def sweep(tmp_path, monkeypatch):
    real_load = m.load_config
    ladder = tmp_path / "data" / "ladder"
    (ladder / "scale_01m").mkdir(parents=True)

    def fake_load(config=None, overrides=None):
        cfg = real_load(config, overrides)
        cfg["paths"]["ladder_dir"] = str(ladder)
        cfg["paths"]["results_dir"] = str(tmp_path / "results")
        return cfg

    monkeypatch.setattr(m, "load_config", fake_load)
    monkeypatch.setattr(m, "ladder_path", lambda cfg, scale: str(ladder / f"scale_{scale:02d}m"))
    calls = []

    def run(behaviour, argv):
        def fake_run_cell(a, n, strategy, aqe):
            calls.append((n, strategy, aqe))
            return behaviour(n, strategy, aqe)
        monkeypatch.setattr(m, "run_cell", fake_run_cell)
        monkeypatch.setattr(sys, "argv", ["exp3"] + argv)
        m.main()
        with open(tmp_path / "results" / "exp3_broadcast_vs_sortmerge.csv") as f:
            return list(csv.DictReader(f))

    return run, calls


def ok(n, strategy, aqe, t, plan):
    return {"dim_rows": n, "strategy": strategy, "aqe": aqe, "status": "ok", "median_s": t, "join_plan": plan}


def test_sweep_finds_crossover_where_broadcast_becomes_slower(sweep, capsys):
    run, calls = sweep
    times = {100: 0.5, 1000: 3.0, 10000: 9.0}

    def behaviour(n, s, aqe):
        return ok(n, s, aqe, times[n] if s == "broadcast" else 1.0, "BHJ" if s == "broadcast" else "SMJ")

    rows = run(behaviour, ["--sizes", "10000", "100", "1000", "--strategies", "broadcast", "sortmerge", "--aqe", "false"])
    assert len(rows) == 6 and all(r["status"] == "ok" for r in rows)
    assert [c[0] for c in calls if c[1] == "broadcast"] == [100, 1000, 10000]      # sizes run in ascending order
    assert "1,000 rows" in capsys.readouterr().out


def test_sweep_skips_larger_sizes_after_a_failure_and_reports_it_as_the_crossover(sweep, capsys):
    run, calls = sweep

    def behaviour(n, s, aqe):
        if s == "broadcast" and n >= 1000:
            return {"dim_rows": n, "strategy": s, "aqe": aqe, "status": "oom", "error": "heap"}
        return ok(n, s, aqe, 0.5 if s == "broadcast" else 1.0, "BHJ" if s == "broadcast" else "SMJ")

    rows = run(behaviour, ["--sizes", "100", "1000", "10000", "--strategies", "broadcast", "sortmerge", "--aqe", "false"])
    status = {(int(r["dim_rows"]), r["strategy"]): r["status"] for r in rows}
    assert status[(100, "broadcast")] == "ok"
    assert status[(1000, "broadcast")] == "oom"
    assert status[(10000, "broadcast")] == "skipped"
    assert (10000, "broadcast", "false") not in calls                # never launched
    assert status[(10000, "sortmerge")] == "ok"                      # the other strategy keeps going
    assert "1,000 rows" in capsys.readouterr().out


def test_no_skip_keeps_running_after_a_failure(sweep):
    run, calls = sweep

    def behaviour(n, s, aqe):
        return {"dim_rows": n, "strategy": s, "aqe": aqe, "status": "oom"} if n == 100 else ok(n, s, aqe, 1.0, "SMJ")

    rows = run(behaviour, ["--sizes", "100", "1000", "--strategies", "broadcast", "--aqe", "false", "--no-skip"])
    assert (1000, "broadcast", "false") in calls and [r["status"] for r in rows] == ["oom", "ok"]


def test_sweep_runs_every_aqe_setting_and_writes_csv_columns(sweep):
    run, calls = sweep
    rows = run(lambda n, s, a: ok(n, s, a, 1.0, "SMJ"),
               ["--sizes", "100", "--strategies", "auto", "sortmerge", "--aqe", "false", "true"])
    assert {(r["aqe"], r["strategy"]) for r in rows} == {("false", "auto"), ("false", "sortmerge"),
                                                          ("true", "auto"), ("true", "sortmerge")}
    for col in ("dim_rows", "strategy", "aqe", "status", "median_s", "join_plan", "broadcast_mb",
                "shuffle_write_bytes", "peak_rss_mb", "dim_disk_mb"):
        assert col in rows[0]


def test_sweep_refuses_to_run_without_the_fact_data(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ladder_path", lambda cfg, scale: str(tmp_path / "missing"))
    monkeypatch.setattr(sys, "argv", ["exp3", "--sizes", "100"])
    with pytest.raises(SystemExit) as e:
        m.main()
    assert "build_data.py" in str(e.value)


# ===================================================================== part 2: real Spark on tiny data
N_FACT = 5000


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    pytest.importorskip("pyspark")
    from pyspark.sql import functions as F
    from src.common import get_spark

    root = tmp_path_factory.mktemp("exp3")
    cfg = load_config(overrides=["spark.master=local[2]", "spark.driver_memory=1g", "spark.ui_port=4052",
                                 "spark.shuffle_partitions=8", "harness.warmup_runs=0", "harness.timed_runs=1"])
    cfg["paths"]["ladder_dir"] = str(root / "data" / "ladder")
    cfg["paths"]["results_dir"] = str(root / "results")
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{root}/mlflow.db"
    spark = get_spark(cfg, "test-exp3")
    fact = spark.range(N_FACT).select(
        F.timestamp_seconds(F.lit(1704067200) + F.col("id") * 60).alias("pickup_ts"),
        (F.col("id") % 50 + 1).cast("int").alias("pu_id"),
        (F.col("id") % 30 + 1).cast("int").alias("do_id"),
        (F.col("id") % 17 + 1.0).alias("trip_distance"),
        (F.col("id") % 40 + 1.0).alias("duration_min"))
    fact.write.parquet(m.ladder_path(cfg, 1))
    yield spark, cfg, root
    spark.stop()


@pytest.fixture
def threshold(env):
    spark, cfg, _ = env
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10485760")
    yield lambda value: spark.conf.set("spark.sql.autoBroadcastJoinThreshold", str(value))
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10485760")


def test_ensure_dim_builds_the_expected_table_once(env):
    spark, cfg, _ = env
    path = m.ensure_dim(spark, cfg, 1000)
    df = spark.read.parquet(path)
    assert df.count() == 1000 and df.select("dim_key").distinct().count() == 1000
    assert set(df.columns) == {"dim_key", "dim_name", "dim_hash", "dim_metric", "dim_code"}
    before = {f: os.path.getmtime(os.path.join(path, f)) for f in os.listdir(path)}
    assert m.ensure_dim(spark, cfg, 1000) == path
    assert {f: os.path.getmtime(os.path.join(path, f)) for f in os.listdir(path)} == before     # not rewritten


@pytest.mark.parametrize("strategy", ["broadcast", "sortmerge", "auto"])
def test_join_matches_every_fact_row_exactly_once(env, threshold, strategy):
    from pyspark.sql import functions as F
    spark, cfg, _ = env
    m.ensure_dim(spark, cfg, 1000)
    threshold(-1 if strategy == "sortmerge" else 10485760)
    df = m.join_df(spark, cfg, 1, 1000, strategy)
    assert df.count() == N_FACT
    r = df.agg(F.min("join_key"), F.max("join_key")).first()
    assert r[0] >= 0 and r[1] < 1000


def test_strategies_return_identical_results(env, threshold):
    from pyspark.sql import functions as F
    spark, cfg, _ = env
    m.ensure_dim(spark, cfg, 1000)
    sums = {}
    for strategy, thr in (("broadcast", 10485760), ("sortmerge", -1)):
        threshold(thr)
        r = m.join_df(spark, cfg, 1, 1000, strategy).agg(
            F.count("*"), F.sum("dim_code"), F.round(F.sum("duration_min"), 3), F.sum("pu_id")).first()
        sums[strategy] = tuple(r)
    assert sums["broadcast"] == sums["sortmerge"]


def test_each_strategy_gets_the_intended_join_type(env, threshold):
    spark, cfg, _ = env
    m.ensure_dim(spark, cfg, 1000)
    threshold(10485760)
    assert "BroadcastHashJoin" in m.explain_formatted(m.join_df(spark, cfg, 1, 1000, "broadcast"))
    assert "BroadcastHashJoin" in m.explain_formatted(m.join_df(spark, cfg, 1, 1000, "auto"))    # tiny table: under 10 MB
    threshold(-1)
    plan = m.explain_formatted(m.join_df(spark, cfg, 1, 1000, "sortmerge"))
    assert "SortMergeJoin" in plan and "BroadcastHashJoin" not in plan


@pytest.fixture(scope="module")
def worker_results(env, tmp_path_factory):
    """Two real worker processes (fresh JVMs): one forced broadcast, one sort-merge."""
    spark, cfg, root = env
    conf = tmp_path_factory.mktemp("conf") / "config.yaml"
    conf.write_text(yaml.safe_dump(cfg))

    class A:
        scale = 1
        set = ["spark.master=local[2]", "spark.driver_memory=1g", "spark.ui_port=4061", "spark.shuffle_partitions=8",
               "harness.warmup_runs=0", "harness.timed_runs=1"]
        config = str(conf)
        timeout = 300

    return {s: m.run_cell(A, 1000, s, "false") for s in ("broadcast", "sortmerge")}


def test_worker_reports_the_join_that_spark_actually_used(worker_results):
    b, s = worker_results["broadcast"], worker_results["sortmerge"]
    assert b["status"] == "ok", b
    assert s["status"] == "ok", s
    assert b["join_plan"] == "BHJ" and s["join_plan"] == "SMJ"
    assert b["median_s"] > 0 and b["peak_rss_mb"] > 0 and b["dim_disk_mb"] > 0


def test_worker_shows_shuffle_only_for_sort_merge(worker_results):
    b, s = worker_results["broadcast"], worker_results["sortmerge"]
    assert s["shuffle_write_bytes"] is not None and b["shuffle_write_bytes"] is not None, \
        "Spark REST metrics were not collected (see the harness's rest_totals)"
    assert s["shuffle_write_bytes"] > 0                                   # both sides are shuffled
    assert s["n_exchanges"] >= 2
    assert b["shuffle_write_bytes"] <= s["shuffle_write_bytes"] * 0.1     # broadcast: (almost) no shuffle


def test_worker_reports_the_broadcast_size(worker_results):
    # separate test so a change in Spark's metric format fails here and nowhere else
    b = worker_results["broadcast"]
    assert b["broadcast_mb"] is not None and b["broadcast_mb"] > 0, b.get("rest_debug")
    assert worker_results["sortmerge"]["broadcast_mb"] is None
