import datetime
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

import pandas as pd
import streamlit as st

import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "prototype_bundle.pkl")
PARAMS = os.path.join(HERE, "results", "best_params.json")

st.title("Sim racing coach")
st.caption("Prototype for Chapter III: microsector-chained surrogate model and coupled fitness.")
st.markdown(
    "1. **Train model** (this page): runs `main.py`, which trains the surrogate model and "
    "saves `results/prototype_bundle.pkl`.\n"
    "2. **Coach**: upload one driver's laps and get a coaching report from the trained model."
)

if os.path.exists(BUNDLE):
    saved = datetime.datetime.fromtimestamp(os.path.getmtime(BUNDLE)).strftime("%Y-%m-%d %H:%M")
    st.success(f"Trained model found: results/prototype_bundle.pkl (saved {saved}).")
else:
    st.warning("No trained model yet. Train it first (see below).")

st.subheader("Train model")
upload = st.file_uploader("Data (segment-level CSV). Leave empty to use "
                          "\"segment level data behaviour.csv\".", type="csv")
quick = st.checkbox("Quick test run", help="One grid setting, at most 3 seeds and 20 generations. "
                    "Writes to results_quick/, so the trained model in results/ is kept.")
reuse = os.path.exists(PARAMS) and st.checkbox(
    "Reuse saved hyperparameters (skip grid search)", help="Uses results/best_params.json.")
c1, c2 = st.columns(2)
seeds = c1.number_input("Seeds", min_value=1, value=cfg.N_SEEDS)
generations = c2.number_input("Generations", min_value=1, value=cfg.GA_GENERATIONS)
out = "results_quick" if quick else "results"
st.caption(f"Output folder: {out}/" + ("" if quick else
           ". A full run takes about 10 minutes and replaces the trained model."))

if st.button("Run", type="primary"):
    with tempfile.TemporaryDirectory() as tmp:
        data = "segment level data behaviour.csv"
        if upload is not None:
            data = os.path.join(tmp, "data.csv")
            with open(data, "wb") as fh:
                fh.write(upload.getvalue())
        cmd = [sys.executable, "-u", "main.py", "--data", data, "--out", out,
               "--seeds", str(seeds), "--generations", str(generations)]
        if quick:
            cmd.append("--quick")
        if reuse:
            cmd += ["--params", PARAMS]
        bar = st.progress(0.0, text="Starting...")
        box = st.empty()
        log, step, last = [], 0, 0.0

        def draw():
            bar.progress(max(step - 1, 0) / 6, text=f"Step {step} of 6")
            box.code("".join(log[-20:]), language=None)

        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        try:
            for line in proc.stdout:
                log.append(line)
                found = re.search(r"\] Step (\d)", line)
                if found:
                    step = max(step, int(found.group(1)))
                if time.monotonic() - last > 1:
                    last = time.monotonic()
                    draw()
        except BaseException:
            os.killpg(proc.pid, signal.SIGTERM)
            raise
        if proc.wait() != 0:
            draw()
            st.error("main.py failed.")
            st.code("".join(log), language=None)
            st.stop()
        draw()
        bar.progress(1.0, text="Done")

folder = os.path.join(HERE, out)
if not os.path.exists(os.path.join(folder, "summary.json")):
    st.stop()
with open(os.path.join(folder, "summary.json"), encoding="utf-8") as fh:
    s = json.load(fh)
c = s["comparison"]

st.subheader(f"Results ({out}/)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Median lap time, coupled", f"{c['median_chained_lap_time_coupled']:.3f} s")
c2.metric("Median lap time, independent", f"{c['median_chained_lap_time_independent']:.3f} s")
c3.metric("Difference (independent - coupled)", f"{c['median_difference_ind_minus_coup_s']:.3f} s")
c4.metric("Model error (epsilon)", f"{s['surrogate']['epsilon_s']:.3f} s")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Wilcoxon p", f"{c['wilcoxon_p']:.3g}")
c2.metric("Rank-biserial", f"{c['rank_biserial']:.3f}")
c3.metric("Meaningful", "Yes" if c["meaningful"] else "No")
if "robust" in c:
    c4.metric("Robust", "Yes" if c["robust"] else "No")
st.write(f"Clusters: {s['clusters']['k']}. Coaching targets changed: {s['targets_changed']}. "
         f"Selected KPIs: {', '.join(s['selected_kpis'])}.")

for name, caption in [("fig_step2_k_selection.png", "Step 2: choice of k"),
                      ("fig_step3_importance.png", "Step 3: KPI importance"),
                      ("fig_step6_convergence.png", "Step 6: GA convergence"),
                      ("fig_step6_target_heatmap.png", "Step 6: changed targets")]:
    if os.path.exists(os.path.join(folder, name)):
        st.image(os.path.join(folder, name), caption=caption, alt=caption)

for name in ["step4_test_metrics.csv", "step4_rollout_summary.csv", "step6_lap_time_pairs.csv",
             "step6_target_comparison.csv", "step6_plausibility_summary.csv",
             "step6_coaching_targets.csv"]:
    if os.path.exists(os.path.join(folder, name)):
        with st.expander(name):
            st.dataframe(pd.read_csv(os.path.join(folder, name)), hide_index=True)
