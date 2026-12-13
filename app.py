import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

import altair as alt
import pandas as pd
import streamlit as st

import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(HERE, "results", "prototype_bundle.pkl")

st.set_page_config(page_title="Sim racing coach", layout="wide")
st.title("Sim racing coach")
st.caption("Prototype (Chapter III, Section G.8): coaching from one driver's own laps.")

if not os.path.exists(BUNDLE):
    st.error("No trained model found at results/prototype_bundle.pkl. Run this first:\n\n"
             "`python main.py --data \"segment level data behaviour.csv\" --out results`")
    st.stop()

upload = st.file_uploader("Driver laps (segment-level CSV, same columns as the main dataset)",
                          type="csv")
if upload is None:
    st.session_state.pop("result", None)
    st.stop()

data = upload.getvalue()
try:
    drivers = sorted(pd.read_csv(io.BytesIO(data), usecols=[cfg.COL_DRIVER])[cfg.COL_DRIVER]
                     .astype(str).str.strip().unique())
except ValueError as exc:
    st.error(f"This CSV cannot be read: {exc}")
    st.stop()

driver_id = st.selectbox("Driver", drivers) if len(drivers) > 1 else drivers[0]
if len(drivers) == 1:
    st.write(f"Driver: **{driver_id}**")

if st.button("Run coach", type="primary"):
    with tempfile.TemporaryDirectory() as tmp:
        laps = os.path.join(tmp, "laps.csv")
        out = os.path.join(tmp, "out")
        with open(laps, "wb") as fh:
            fh.write(data)
        st.subheader("Running the GA")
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
                    color="red", strokeWidth=3).encode(x="Generation:Q", y=y)
            chart.altair_chart(layers)

        proc = subprocess.Popen([sys.executable, "-u", "coaching_algorithm.py", "--driver", laps,
                                 "--driver-id", driver_id, "--model", BUNDLE, "--out", out],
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
            st.error("The coach failed.")
            st.code("".join(log))
            st.stop()
        draw()
        st.caption("Thin lines: best fitness of each seed. Red line: median across seeds.")
        with open(os.path.join(out, "coach_report.txt"), encoding="utf-8") as fh:
            report = fh.read()
        with open(os.path.join(out, "coach_summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
        st.session_state["result"] = {
            "driver": driver_id, "report": report, "summary": summary,
            "micro": pd.read_csv(os.path.join(out, "coach_microsectors.csv")),
            "targets": pd.read_csv(os.path.join(out, "coach_targets.csv")).fillna({"unit": ""}),
        }

result = st.session_state.get("result")
if result is None or result["driver"] != driver_id:
    st.stop()

s, micro, targets = result["summary"], result["micro"], result["targets"]

c1, c2, c3 = st.columns(3)
c1.metric("Your reference lap (predicted)", f"{s['reference_chained_lap_time_s']:.3f} s")
c2.metric("Optimized lap (predicted)", f"{s['optimized_chained_lap_time_s']:.3f} s")
c3.metric("Predicted gain", f"{s['predicted_total_gain_s']:.3f} s")

if s["out_of_range_share"] > 0:
    st.warning(f"{s['out_of_range_share']:.0%} of your microsector rows have at least one input "
               "outside the range of the training laps. Predictions there are less reliable.")
if s["total_gain_within_model_error"]:
    st.info(f"The total gain is smaller than the model's lap-time error "
            f"(epsilon = {s['epsilon_s']:.3f} s).")
if not s["optimized_lap_feasible"]:
    st.warning("The optimized lap does not satisfy the feasibility constraints (G.6).")

st.subheader("Where to gain time")
chart = micro.assign(microsector=micro["ms"].map("{:02d}".format) + " " + micro["ms_name"])
st.bar_chart(chart, x="microsector", y="predicted_gain_s", y_label="Predicted gain (s)")
st.dataframe(micro[["ms", "ms_name", "predicted_gain_s", "test_mae_dt_s",
                    "gain_within_model_error", "reference_chained_dt", "optimized_chained_dt"]],
             hide_index=True)

st.subheader("What to change")
ms = st.selectbox("Microsector", micro["ms"],
                  format_func=lambda n: f"{n} {cfg.MICROSECTOR_ORDER[n - 1]}")
st.dataframe(targets[targets["ms"] == ms][["kpi", "unit", "your_reference_lap", "optimized",
                                           "difference", "instruction"]],
             hide_index=True)

with st.expander("Full text report"):
    st.text(result["report"])
st.download_button("Download report", result["report"], file_name=f"coach_report_{driver_id}.txt")
st.caption("These targets are judged by the surrogate model only and have not been tested "
           "by driving them in ACC.")
