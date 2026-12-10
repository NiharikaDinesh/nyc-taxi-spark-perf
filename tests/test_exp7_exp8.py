"""Tests for Exp 7 (scaling) and Exp 8 (Spark vs pandas)

In this file we test the parts of Exp 7 and Exp 8 that have their own logic. 
These tests don't need Spark or the real data, so they run in a few seconds.

Exp 7:
- check that the number of cores is read correctly from spark.master
- check that speedup, efficiency and busy cores are calculated correctly (using made-up times)

Exp 8:
- check that the result from each helper process is read back correctly
- check that if pandas runs out of memory, it gets saved as "oom" and the bigger sizes are skipped
- check that the analysis script finds where Spark is (or is not) faster than pandas

How to run:
  python -m pytest -q tests/test_exp7_exp8.py
"""
import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.common import cores_from_master

ROOT = Path(__file__).resolve().parents[1]


# helper function that writes a list of dicts to a csv file
def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# helper function that runs one of the analysis scripts inside a temporary folder (they read and write ./results)
def run_script(name, cwd):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=cwd, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


# Exp 7

def test_cores_from_master():
    # Exp 7 names its output file after this number (exp7_cores<N>.csv), so it has to be right
    assert cores_from_master("local[1]") == 1
    assert cores_from_master("local[2]") == 2
    assert cores_from_master("local[4]") == 4
    assert cores_from_master("local") == 1


def test_exp7_csv_has_every_column_the_analysis_needs():
    pytest.importorskip("pyspark")  # exp7_scaling imports the Spark pipeline
    from experiments.exp7_scaling import FIELDS
    needed = {"scale_months", "cores", "median_s", "ret_train_s", "ret_rmse",
              "shuffle_read_bytes", "disk_spilled_bytes", "executor_run_time_ms"}
    assert needed <= set(FIELDS)


def test_analyze_exp7_speedup_efficiency_and_busy_cores(tmp_path):
    # made-up times: 1 month takes 10 s on 1 core, 5 s on 2 cores, 4 s on 4 cores
    results = tmp_path / "results"
    results.mkdir()
    for cores, secs, busy_ms in [(1, 10.0, 10000), (2, 5.0, 10000), (4, 4.0, 12000)]:
        write_csv(results / f"exp7_cores{cores}.csv", [{
            "scale_months": 1, "cores": cores, "median_s": secs, "ret_train_s": secs * 0.8, "ret_rmse": 6.96,
            "shuffle_read_bytes": 0, "disk_spilled_bytes": 0, "executor_run_time_ms": busy_ms}])

    run_script("analyze_exp7.py", tmp_path)

    s = pd.read_csv(results / "exp7_summary.csv").set_index("cores")
    assert s.loc[1, "speedup"] == pytest.approx(1.0)
    assert s.loc[2, "speedup"] == pytest.approx(2.0)      # 10 / 5
    assert s.loc[4, "speedup"] == pytest.approx(2.5)      # 10 / 4
    assert s.loc[2, "efficiency"] == pytest.approx(1.0)   # 2.0 / 2
    assert s.loc[4, "efficiency"] == pytest.approx(0.625) # 2.5 / 4
    assert s.loc[4, "avg_busy_cores"] == pytest.approx(3.0)  # 12 s of CPU time in 4 s of wall time
    assert (results / "exp7_time_vs_size.png").exists()
    assert (results / "exp7_speedup.png").exists()


# Exp 8

def test_run_child_reads_the_result_line(monkeypatch):
    import experiments.exp8_spark_vs_pandas as exp8

    def fake_run(cmd, capture_output, text):
        out = "some log line\nRESULT {\"median_s\": 1.5, \"ret_rmse\": 6.98}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(exp8.subprocess, "run", fake_run)
    rc, res, tail = exp8.run_child(["--worker", "pandas", "--scale", "1"])
    assert rc == 0
    assert res == {"median_s": 1.5, "ret_rmse": 6.98}


def test_exp8_marks_out_of_memory_and_skips_bigger_sizes(tmp_path, monkeypatch):
    import experiments.exp8_spark_vs_pandas as exp8

    # Exp 8 reuses the Spark times from Exp 7
    for cores, secs in [(1, [6.0, 18.0, 37.0]), (4, [3.0, 7.5, 12.0])]:
        write_csv(tmp_path / f"exp7_cores{cores}.csv",
                  [{"scale_months": s, "median_s": t, "ret_rmse": 7.0} for s, t in zip([1, 3, 6], secs)])

    # fake helper processes: Spark starts in 1, 2 and 3 s (median 2); pandas works at 1 month,
    # is killed by the OS at 3 months (exit code -9), and must not be run at 6 months
    startups = iter([1.0, 2.0, 3.0])
    pandas_calls = []

    def fake_run_child(args):
        if args[:2] == ["--worker", "startup"]:
            return 0, {"startup_s": next(startups)}, ""
        scale = int(args[args.index("--scale") + 1])
        pandas_calls.append(scale)
        if scale == 1:
            return 0, {"median_s": 1.4, "ret_peak_rss_mb": 2800, "ret_rmse": 6.98}, ""
        return -9, None, "Killed"

    monkeypatch.setattr(exp8, "run_child", fake_run_child)
    monkeypatch.setattr(sys, "argv", ["exp8", "--scales", "1", "3", "6",
                                      "--set", f"paths.results_dir={tmp_path}"])
    exp8.main()

    df = pd.read_csv(tmp_path / "exp8_spark_vs_pandas.csv")
    pandas_rows = df[df["engine"] == "pandas"].set_index("scale_months")["status"]
    assert pandas_rows.to_dict() == {1: "ok", 3: "oom", 6: "skipped"}
    assert pandas_calls == [1, 3]  # 6 months was never started
    spark4 = df[df["engine"] == "spark_4core"].set_index("scale_months")
    assert spark4.loc[1, "with_startup_s"] == pytest.approx(3.0 + 2.0)  # Exp 7 time + median startup


def test_analyze_exp8_finds_no_crossover_and_reports_oom(tmp_path):
    pytest.importorskip("psutil")  # analyze_exp8 uses it to read the VM's RAM
    results = tmp_path / "results"
    results.mkdir()
    rows = [
        {"scale_months": 1, "engine": "pandas", "cores": 1, "status": "ok", "median_s": 1.4,
         "with_startup_s": 1.4, "peak_rss_mb": 2800, "rmse": 6.98},
        {"scale_months": 1, "engine": "spark_4core", "cores": 4, "status": "ok", "median_s": 3.1,
         "with_startup_s": 5.5, "peak_rss_mb": "", "rmse": 6.96},
        {"scale_months": 6, "engine": "pandas", "cores": 1, "status": "oom", "median_s": "",
         "with_startup_s": "", "peak_rss_mb": "", "rmse": ""},
        {"scale_months": 6, "engine": "spark_4core", "cores": 4, "status": "ok", "median_s": 12.2,
         "with_startup_s": 14.6, "peak_rss_mb": "", "rmse": 7.78},
    ]
    write_csv(results / "exp8_spark_vs_pandas.csv", rows)

    out = run_script("analyze_exp8.py", tmp_path)

    assert "none of the sizes pandas finished" in out   # pandas was faster wherever it finished
    assert "6 months (oom)" in out
    assert (results / "exp8_time_vs_size.png").exists()
    assert (results / "exp8_pandas_memory.png").exists()