import hashlib
import io
import os
import re
import signal
import subprocess
import sys
import time

import altair as alt
import pandas as pd
import streamlit as st

import coach_runs
import config as cfg
import track_charts as tc
import track_map as tm
from workspace import reference_rows, render_workspace

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(HERE, "results", "prototype_bundle.pkl")

st.title("Coach")

if not os.path.exists(BUNDLE):
    st.caption("No trained model found at results/prototype_bundle.pkl. Run this first:\n\n"
               "`python main.py --data \"segment level data behaviour.csv\" --out results`")
    st.stop()


def run_coach(data: bytes, file_name: str, driver_id: str) -> None:
    """Run coaching_algorithm.py with a live GA chart; store the result (saved on disk)."""
    out = coach_runs.prepare(data, file_name, driver_id)
    bar = st.progress(0.0, text="Starting (a few minutes in all)...")
    chart = st.empty()
    log, best, plan, last = [], {}, None, 0.0

    def draw():
        curves = pd.DataFrame(best)
        done = curves.notna().sum().sum()
        finished = (curves.notna().sum() == plan[1] + 1).sum()
        bar.progress(done / (plan[0] * (plan[1] + 1)),
                     text=f"Runs finished: {finished} of {plan[0]}")
        runs = (curves.rename_axis("Generation").reset_index()
                .melt("Generation", var_name="Seed", value_name="Best fitness").dropna())
        y = alt.Y("Best fitness:Q", scale=alt.Scale(zero=False))
        layers = alt.Chart(runs).mark_line(opacity=0.35, strokeWidth=1).encode(
            x="Generation:Q", y=y, detail="Seed:N")
        if finished == plan[0]:
            median = curves.median(axis=1).rename("Best fitness").rename_axis("Generation")
            layers += alt.Chart(median.reset_index()).mark_line(
                color="#18181B", strokeWidth=3).encode(x="Generation:Q", y=y)
        chart.altair_chart(layers)

    proc = subprocess.Popen([sys.executable, "-u", "coaching_algorithm.py",
                             "--driver", os.path.join(out, "laps.csv"), "--driver-id", driver_id,
                             "--model", BUNDLE, "--out", out],
                            cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    try:
        for line in proc.stdout:
            if not line.startswith("GEN "):
                log.append(line)
                found = re.search(r"GA: (\d+) seeds x (\d+) generations", line)
                if found:
                    plan = tuple(map(int, found.groups()))
                continue
            _, seed, generation, value = line.split()
            best.setdefault(int(seed), {})[int(generation)] = float(value)
            if time.monotonic() - last > 2:
                last = time.monotonic()
                draw()
    except BaseException:
        os.killpg(proc.pid, signal.SIGTERM)
        raise
    if proc.wait() != 0:
        st.session_state.pop("result", None)
        st.toast("The coach failed.")
        st.code("".join(log))
        st.stop()
    draw()
    st.caption("Thin lines: best fitness of each seed. Dark line: median across seeds.")
    st.session_state["result"] = coach_runs.load(out)



ga_slot = st.container()          # always present, so the workspace below keeps its position
controls = st.container(border=True)
c_up, c_drv, c_run, c_cap = controls.columns([3, 1.6, 1.1, 4], vertical_alignment="bottom")
upload = c_up.file_uploader("Driver laps (segment-level CSV)", type="csv")
last = coach_runs.current() if upload is None else None
if upload is None:
    # The uploader resets on page switches and refreshes: show the last saved run instead.
    if last is None:
        c_cap.caption("Upload a segment-level CSV with the same columns as the main dataset.")
        st.stop()
    drivers, file_hash = [last["driver"]], last["file_hash"]
else:
    data = upload.getvalue()
    file_hash = hashlib.sha1(data).hexdigest()
    try:
        drivers = sorted(pd.read_csv(io.BytesIO(data), usecols=[cfg.COL_DRIVER])[cfg.COL_DRIVER]
                         .astype(str).str.strip().unique())
    except ValueError as exc:
        st.caption(f"This CSV cannot be read: {exc}")
        st.stop()
driver_id = c_drv.selectbox("Driver", drivers, disabled=len(drivers) < 2)
if c_run.button("Run coach", type="primary", disabled=upload is None):
    with ga_slot, st.expander("GA progress", expanded=True):
        run_coach(data, upload.name, driver_id)

result = coach_runs.current()
if result is None or (result["driver"], result["file_hash"]) != (driver_id, file_hash):
    c_cap.caption("No coach run for this file and driver yet: press Run coach (a few minutes).")
    st.stop()
s, micro = result["summary"], result["micro"]
shown = "Showing the last coach run: " if upload is None else "Coach run: "
c_cap.caption(f"{shown}driver **{result['driver']}**, file `{result['file_name']}`, reference lap "
              f"**{s['reference_lap_id']}**." + (" Upload a CSV to coach a driver again."
                                                  if upload is None else ""))

c1, c2, c3, c4 = st.columns(4)  # each metric is a bordered card
c1.metric("Your lap (predicted)", f"{s['reference_chained_lap_time_s']:.3f} s", border=True)
c2.metric("Optimized lap (predicted)", f"{s['optimized_chained_lap_time_s']:.3f} s",
          border=True)
c3.metric("Predicted gain", f"{s['predicted_total_gain_s']:.3f} s", border=True)
c4.metric("Model lap-time error \u03b5", f"{s['epsilon_s']:.3f} s",
          border=True,
          help="Typical error of the surrogate model on one lap. A gain below this is not "
               "reliable.")
if s["out_of_range_share"] > 0:
    st.caption(f"{s['out_of_range_share']:.0%} of your microsector rows have at least one input "
               "outside the range of the training laps. Predictions there are less reliable.")
if s["total_gain_within_model_error"]:
    st.caption(f"The total gain is smaller than the model's lap-time error "
               f"(epsilon = {s['epsilon_s']:.3f} s).")
if not s["optimized_lap_feasible"]:
    st.caption("The optimized lap does not satisfy the feasibility constraints (G.6).")

render_workspace(result)

with st.expander("Full text report"):
    st.text(result["report"])
    st.download_button("Download report", result["report"],
                       file_name=f"coach_report_{driver_id}.txt")

with st.expander("All telemetry channels (reference lap)"):
    ref = reference_rows(result["raw"], s)
    stats = r"_(Min|Max|Avg|Start|End|Change|Std Dev)$"
    cols = set(ref.columns)
    chans = sorted({re.sub(stats, "", c) for c in cols if re.search(stats, c)
                    if {f"{re.sub(stats, '', c)}_{x}" for x in ("Min", "Avg", "Max")} <= cols})
    ch = st.selectbox("Channel", chans)
    st.altair_chart(tc.channel_chart(
        pd.DataFrame({"ms": range(1, len(ref) + 1), "d0": tm.MS_BOUNDS[:-1],
                      "d1": tm.MS_BOUNDS[1:], "lo": ref[f"{ch}_Min"], "avg": ref[f"{ch}_Avg"],
                      "hi": ref[f"{ch}_Max"]}), ch))
    st.dataframe(ref, hide_index=True)

st.caption(tm.TRACK_SOURCE)
st.caption("Car positions and brake zones inside a microsector are estimates: the data hold one "
           "row per microsector. Targets are judged by the surrogate model only and have not "
           "been driven in ACC.")
