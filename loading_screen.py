import os
import re

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = {part: open(os.path.join(HERE, "loading", f"loading.{part}"), encoding="utf-8").read()
         for part in ("html", "css", "js")}
COMPONENT = st.components.v2.component("loading_screen", isolate_styles=False, **PARTS)
HEIGHT = 448
LOG = re.compile(r"^\[\s*(\d+) s\] (.*)")
STEP = re.compile(r"^Step (\d)")
GA_RUN = re.compile(r"run (\d+)/(\d+): (\w+)\s+seed\s+(\d+)\s+best fitness \S+\s+chained lap time (\S+) s")
FACTS = {
    "laps": re.compile(r"laps (?P<before>\d+) -> (?P<after>\d+), drivers \d+ -> \d+ "
                       r"\(\|z\| > 3 removed (?P<z>\d+)\)"),
    "split": re.compile(r"split by driver: train \{'drivers': (?P<train_drivers>\d+), 'laps': (?P<train_laps>\d+)"
                        r".*test \{'drivers': (?P<test_drivers>\d+), 'laps': (?P<test_laps>\d+)"),
    "grid": re.compile(r"grid (?P<done>\d+)/(?P<total>\d+) done \((?P<seconds>\d+) s\)"),
    "epsilon": re.compile(r"epsilon = (?P<s>[\d.]+) s"),
}


def new(run):
    return {"run": run, "tick": 0, "step": 0, "elapsed": 0, "status": "", "ga": [], "ga_total": 0,
            "grid": [], "facts": {}, "tables": {}}


def feed(state, line):
    found = LOG.match(line)
    if not found:
        return False
    state["elapsed"], message = int(found.group(1)), found.group(2).strip()
    state["status"] = message
    step = STEP.match(message)
    if step:
        state["step"] = max(state["step"], int(step.group(1)))
    run = GA_RUN.search(message)
    if run:
        state["ga_total"] = int(run.group(2))
        state["ga"].append({"seed": int(run.group(4)), "variant": run.group(3), "time": float(run.group(5))})
    for name, pattern in FACTS.items():
        fact = pattern.search(message)
        if fact:
            state["facts"][name] = {k: float(v) for k, v in fact.groupdict().items()}
            if name == "grid":
                state["grid"].append(int(fact["seconds"]))
    return True


def _laps(folder):
    laps = pd.read_csv(os.path.join(folder, "step1_laps_and_split.csv"))
    return {"time": laps["lap_time"].round(3).tolist(), "train": (laps["subset"] == "train").astype(int).tolist()}


def _tiers(folder):
    tiers = pd.read_csv(os.path.join(folder, "step2_tiers.csv"))
    return [{"tier": t.tier, "laps": int(t.laps), "min": float(t.lap_time_min), "max": float(t.lap_time_max)}
            for t in tiers.itertuples()]


def _kpis(folder):
    pearson = pd.read_csv(os.path.join(folder, "step3_pearson_filter.csv"))
    ranking = pd.read_csv(os.path.join(folder, "step3_kpi_ranking.csv"))
    per_ms = pd.read_csv(os.path.join(folder, "step3_importance_per_microsector.csv"))
    selected = ranking.loc[ranking["selected"], "kpi"].tolist()
    rows = [{"kpi": r.kpi, "importance": round(float(r.overall_importance), 4), "selected": bool(r.selected)}
            for r in ranking.itertuples()]
    rows += [{"kpi": kpi, "importance": None, "selected": False}
             for kpi in pearson.loc[~pearson["passes"].astype(bool), "kpi"]]
    return {"rows": rows, "candidates": len(pearson), "passed": int(pearson["passes"].astype(bool).sum()),
            "ms": per_ms["ms"].astype(int).tolist(),
            "importance": per_ms[selected].round(4).T.values.tolist()}


def payload(state, folder):
    """JSON data for the loading screen. A step's CSVs are read once, after main.py logs the next step."""
    for step, name, read in ((1, "laps", _laps), (2, "tiers", _tiers), (3, "kpis", _kpis)):
        if state["step"] > step and name not in state["tables"]:
            try:
                state["tables"][name] = read(folder)
            except (OSError, KeyError, ValueError, pd.errors.EmptyDataError):
                state["tables"][name] = None
    state["tick"] += 1
    return {k: state[k] for k in ("run", "tick", "step", "elapsed", "status", "ga", "ga_total", "grid", "facts")} | state["tables"]


def show(state, folder):
    COMPONENT(data=payload(state, folder))
