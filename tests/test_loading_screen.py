import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import loading_screen as ls  # noqa: E402

LOG = """\
[      0 s] Step 1  Data preprocessing (III.C)
[      1 s]     laps 6 -> 4, drivers 3 -> 2 (|z| > 3 removed 1)
[      1 s]     split by driver: train {'drivers': 1, 'laps': 3, 'rows': 57}, test {'drivers': 1, 'laps': 1, 'rows': 19}
[      1 s] Step 2  Performance stratification (III.D)
[      1 s] Step 3  Feature selection (III.E), training laps only
[      5 s] Step 4  Surrogate model (III.F)
[     35 s]     grid 1/2 done (29 s)
[     63 s]     grid 2/2 done (58 s)
[     66 s]     lap rollout on test laps: lap-time MAE = epsilon = 2.013 s, R2 0.828
[     66 s] Step 5  Encoding, Fast reference and fitness functions (III.G)
[     66 s] Step 6  2 seeds x 2 fitness functions (III.H)
[     70 s]     run 1/4: coupled     seed   1  best fitness 86.046  chained lap time 85.446 s
[     71 s]     run 2/4: independent seed   1  best fitness 88.435  chained lap time 87.077 s
""".splitlines(keepends=True)
CSVS = {
    "step1_laps_and_split.csv": "lap_id,lap_time,subset\na,85.1,train\nb,90.2,train\nc,99.3,train\nd,101.4,test\n",
    "step2_tiers.csv": "tier,laps,lap_time_min,lap_time_max\nFast,2,85.1,90.2\nSlow,2,99.3,101.4\n",
    "step3_pearson_filter.csv": "kpi,passes\nthrottle_mean,True\nbrake_mean,True\nsteer_rate,False\n",
    "step3_kpi_ranking.csv": "rank,kpi,overall_importance,selected\n1,throttle_mean,0.6,True\n2,brake_mean,0.4,False\n",
    "step3_importance_per_microsector.csv": "ms,ms_name,throttle_mean,brake_mean\n1,Turn 1,0.5,0.1\n2,Turn 2,0.25,0.2\n",
}


def folder(tmp_path, skip=()):
    for name, text in CSVS.items():
        if name not in skip:
            (tmp_path / name).write_text(text)
    return str(tmp_path)


def fed(until):
    run = ls.new("fixture")
    for line in LOG[:next(i for i, line in enumerate(LOG) if until in line) + 1]:
        assert ls.feed(run, line)
    return run


def test_step_csvs_wait_for_the_next_step(tmp_path):
    out = folder(tmp_path)
    run = fed("split by driver")
    data = ls.payload(run, out)
    assert data["step"] == 1 and "laps" not in data
    assert data["facts"]["laps"] == {"before": 6, "after": 4, "z": 1}
    assert data["facts"]["split"] == {"train_drivers": 1, "train_laps": 3, "test_drivers": 1, "test_laps": 1}
    ls.feed(run, LOG[3])
    data = ls.payload(run, out)
    assert data["laps"] == {"time": [85.1, 90.2, 99.3, 101.4], "train": [1, 1, 1, 0]}
    assert "tiers" not in data and "kpis" not in data


def test_mid_ga_payload(tmp_path):
    out = folder(tmp_path)
    run = fed("run 2/4")
    assert not ls.feed(run, "UserWarning: not a log line\n")
    data = ls.payload(run, out)
    assert data["step"] == 6 and data["elapsed"] == 71
    assert data["tiers"] == [{"tier": "Fast", "laps": 2, "min": 85.1, "max": 90.2},
                             {"tier": "Slow", "laps": 2, "min": 99.3, "max": 101.4}]
    assert data["kpis"] == {
        "rows": [{"kpi": "throttle_mean", "importance": 0.6, "selected": True},
                 {"kpi": "brake_mean", "importance": 0.4, "selected": False},
                 {"kpi": "steer_rate", "importance": None, "selected": False}],
        "candidates": 3, "passed": 2, "ms": [1, 2], "importance": [[0.5, 0.25]]}
    assert data["facts"]["grid"] == {"done": 2, "total": 2, "seconds": 58}
    assert data["grid"] == [29, 58]
    assert data["facts"]["epsilon"] == {"s": 2.013}
    assert data["ga"] == [{"seed": 1, "variant": "coupled", "time": 85.446},
                          {"seed": 1, "variant": "independent", "time": 87.077}]
    assert data["ga_total"] == 4
    assert ls.payload(run, out)["tick"] == data["tick"] + 1


def test_failed_csv_read_gives_none(tmp_path):
    out = folder(tmp_path, skip={"step2_tiers.csv"})
    (tmp_path / "step3_kpi_ranking.csv").write_text("")
    data = ls.payload(fed("Step 4"), out)
    assert data["laps"]["time"] == [85.1, 90.2, 99.3, 101.4]
    assert data["tiers"] is None and data["kpis"] is None
