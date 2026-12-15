import contextlib
import datetime
import glob
import json
import os
import re
import shlex
import shutil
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
BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "prototype_bundle.pkl")
PARAMS = os.path.join(HERE, "results", "best_params.json")
GA_RUN = re.compile(r"run (\d+)/(\d+): (\w+)\s+seed\s+(\d+)\s+best fitness \S+\s+chained lap time (\S+) s")


def label(name):
    return "results/ (current Coach model)" if name == "results" else f"{name}/"


def stop_run():
    st.session_state.stopped = True
    with contextlib.suppress(KeyError, ProcessLookupError):
        os.killpg(st.session_state.pop("pid"), signal.SIGTERM)


def load(name):
    with open(os.path.join(HERE, name, "summary.json"), encoding="utf-8") as fh:
        return json.load(fh)


st.title("Train model")
left, right = st.columns([1, 2])

with left.container(border=True):
    st.markdown("**Setup**")
    upload = st.file_uploader("Data (segment-level CSV). Leave empty to use "
                              "\"segment level data behaviour.csv\".", type="csv")
    external = st.file_uploader("External test set (optional, same columns)", type="csv",
                                help="Segment-level CSV of the external test set, exported with the "
                                     "same MoTeC workspace (same columns as the data).")
    quick = st.checkbox("Quick test run", help="One grid setting, at most 3 seeds and 20 generations.")
    reuse = os.path.exists(PARAMS) and st.checkbox(
        "Reuse saved hyperparameters (skip grid search)", help="Uses results/best_params.json.")
    c1, c2 = st.columns(2)
    seeds = c1.number_input("Seeds", min_value=1, value=cfg.N_SEEDS)
    generations = c2.number_input("Generations", min_value=1, value=cfg.GA_GENERATIONS)
    with st.expander("Thesis settings (advanced)"):
        k_rule = st.selectbox("Number of clusters (--k)",
                              ["default (config)", "combined", "elbow", "silhouette", "fixed number"],
                              help="Rule for the number of clusters: 'combined', 'elbow', 'silhouette' "
                                   "or an integer (default: K_SELECTION in config.py).")
        if k_rule == "fixed number":
            k_rule = str(st.number_input("k", min_value=2, value=3))
        as_written = st.checkbox("Run Chapter III as first written (--as-written)",
                                 help="Time target in seconds, no support guard, uniform random "
                                      "initial population.")
        support = st.number_input("Support percentile (--support-percentile)", min_value=0.0,
                                  max_value=100.0, value=None,
                                  placeholder=f"default ({cfg.SUPPORT_PERCENTILE})",
                                  help="Tolerance of the support guard as a percentile of the training "
                                       "nearest-neighbour distances (default: SUPPORT_PERCENTILE in "
                                       "config.py); used for the sensitivity runs.")
    st.caption("Each run is saved in its own folder runs/<date_time>/. A full run takes about 10 "
               "minutes. The Coach model in results/ changes only when you pick a run.")
    if os.path.exists(BUNDLE):
        saved = datetime.datetime.fromtimestamp(os.path.getmtime(BUNDLE)).strftime("%Y-%m-%d %H:%M")
        st.caption(f"Trained model found: results/prototype_bundle.pkl (saved {saved}).")
    else:
        st.caption("No trained model yet.")
    start = st.button("Run", type="primary")

if st.session_state.pop("stopped", False):
    st.toast("Run stopped.")

if start:
    with right.container(border=True), tempfile.TemporaryDirectory() as tmp:
        st.markdown("**Live run**")
        data = "segment level data behaviour.csv"
        if upload is not None:
            data = os.path.join(tmp, "data.csv")
            with open(data, "wb") as fh:
                fh.write(upload.getvalue())
        out = os.path.join("runs", datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
                           + ("_quick" if quick else ""))
        cmd = [sys.executable, "-u", "main.py", "--data", data, "--out", out,
               "--seeds", str(seeds), "--generations", str(generations)]
        if external is not None:
            cmd += ["--external", os.path.join(tmp, "external.csv")]
            with open(cmd[-1], "wb") as fh:
                fh.write(external.getvalue())
        if quick:
            cmd.append("--quick")
        if reuse:
            cmd += ["--params", PARAMS]
        if k_rule != "default (config)":
            cmd += ["--k", k_rule]
        if as_written:
            cmd.append("--as-written")
        if support is not None:
            cmd += ["--support-percentile", str(support)]
        bar = st.progress(0.0, text="Starting...")
        stop = st.empty()
        stop.button("Stop", on_click=stop_run)
        chart, box = st.empty(), st.empty()
        log, ga, step, done, total, last = [], [], 0, 0, 0, 0.0

        def draw():
            ga_text = f", GA run {done} of {total}" if step == 6 and total else ""
            bar.progress((max(step - 1, 0) + (done / total if step == 6 and total else 0)) / 6,
                         text=f"Step {step} of 6{ga_text}")
            if ga:
                chart.altair_chart(alt.Chart(pd.DataFrame(ga)).mark_line(point=True).encode(
                    x="Seed:O", y=alt.Y("Chained lap time (s):Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("Variant:N", scale=alt.Scale(
                        domain=["coupled", "independent"], range=["#1C6FD8", "#71717A"]))
                ).configure_axis(gridColor="#E4E4E7", domainColor="#E4E4E7", tickColor="#E4E4E7",
                                 labelColor="#71717A", titleColor="#71717A"))
            box.code("".join(log[-20:]), language=None, height=300)

        folder = os.path.join(HERE, out)
        proc = None
        os.makedirs(folder)
        try:
            with open(os.path.join(folder, "ui_settings.json"), "w", encoding="utf-8") as fh:
                json.dump({"args": cmd[3:],
                           "data_file": upload.name if upload is not None else data,
                           "external_file": external.name if external is not None else None},
                          fh, indent=2)
            proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, start_new_session=True)
            st.session_state.pid = proc.pid
            for line in proc.stdout:
                log.append(line)
                found = re.search(r"\] Step (\d)", line)
                if found:
                    step = max(step, int(found.group(1)))
                found = GA_RUN.search(line)
                if found:
                    done, total = int(found.group(1)), int(found.group(2))
                    ga.append({"Seed": int(found.group(4)), "Variant": found.group(3),
                               "Chained lap time (s)": float(found.group(5))})
                if time.monotonic() - last > 1:
                    last = time.monotonic()
                    draw()
            st.session_state.pop("pid", None)
            stop.empty()
        except BaseException:
            if proc is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if proc.wait() != 0:
            shutil.rmtree(folder, ignore_errors=True)
            draw()
            box.code("".join(log), language=None, height=300)
            st.caption("main.py failed. The run folder was deleted.")
            st.toast("main.py failed.")
            st.stop()
        draw()
        bar.progress(1.0, text="Done")
        st.session_state.run = out
        st.toast(f"Run finished: {out}/")

runs = os.path.join(HERE, "runs")
options = sorted((os.path.join("runs", d) for d in (os.listdir(runs) if os.path.isdir(runs) else [])
                  if os.path.exists(os.path.join(runs, d, "summary.json"))), reverse=True)
if os.path.exists(os.path.join(HERE, "results", "summary.json")):
    options.append("results")
if not options:
    right.caption("No runs yet.")
    st.stop()

with left.container(border=True):
    st.markdown("**Run history**")
    if st.session_state.get("run") not in options:
        st.session_state.pop("run", None)
    sel = st.selectbox("Run shown", options, format_func=label, key="run")
    picked = st.multiselect("Compare runs", options, format_func=label)
rows = []
for name in picked:
    s = load(name)
    c, g = s["comparison"], s["ga"]
    rows.append({
        "Run": label(name), "Quick": s["quick_mode"], "Seeds": g["seeds"],
        "Generations": g["generations"], "k rule": s["clusters"]["rule"],
        "k": s["clusters"]["k"],
        "As written": (g["time_target"] == "absolute" and not g["support_guard"]
                       and g["initialization"] == "random"),
        "Support percentile": g["support_percentile"], "External given": "external" in s,
        "Median lap time, coupled (s)": c["median_chained_lap_time_coupled"],
        "Median lap time, independent (s)": c["median_chained_lap_time_independent"],
        "Difference (s)": c["median_difference_ind_minus_coup_s"],
        "Epsilon (s)": s["surrogate"]["epsilon_s"], "Wilcoxon p": c["wilcoxon_p"],
        "Rank-biserial": c["rank_biserial"], "Meaningful": c["meaningful"],
        "Robust": c.get("robust"), "Targets changed": s["targets_changed"],
        "Selected KPIs": ", ".join(s["selected_kpis"])})

folder = os.path.join(HERE, sel)
s = load(sel)
c = s["comparison"]

with right:
    with st.container(border=True):
        st.markdown(f"**Results: {label(sel)}**")
        if os.path.exists(os.path.join(folder, "ui_settings.json")):
            with open(os.path.join(folder, "ui_settings.json"), encoding="utf-8") as fh:
                settings = json.load(fh)
            st.code(shlex.join(["python", "main.py"] + settings["args"]), language=None)
        if sel != "results" and not s["quick_mode"] and os.path.exists(os.path.join(folder, "prototype_bundle.pkl")):
            if st.button("Use this run's model for the Coach"):
                shutil.rmtree(os.path.join(HERE, "results"), ignore_errors=True)
                shutil.copytree(folder, os.path.join(HERE, "results"),
                                ignore=shutil.ignore_patterns("ui_settings.json"))
                st.toast(f"Copied {sel}/ to results/. The Coach page now uses this run's model.")

    if rows:
        with st.container(border=True):
            st.markdown("**Compare runs**")
            st.dataframe(pd.DataFrame(rows), hide_index=True)

    cards = [("Median lap time, coupled", f"{c['median_chained_lap_time_coupled']:.3f} s", None),
             ("Median lap time, independent", f"{c['median_chained_lap_time_independent']:.3f} s", None),
             ("Difference", f"{c['median_difference_ind_minus_coup_s']:.3f} s",
              "Median lap time, independent minus coupled."),
             ("Model error ε", f"{s['surrogate']['epsilon_s']:.3f} s",
              "A gain below this is not reliable."),
             ("Wilcoxon p", f"{c['wilcoxon_p']:.3g}", None),
             ("Rank-biserial", f"{c['rank_biserial']:.3f}", None),
             ("Meaningful", "Yes" if c["meaningful"] else "No", None)]
    if "robust" in c:
        cards.append(("Robust", "Yes" if c["robust"] else "No", None))
    cards += [("Clusters", s["clusters"]["k"], None),
              ("Coaching targets changed", s["targets_changed"], None)]
    if "external" in s:
        ext = s["external"]["rollout"][0]
        cards += [("External test set: rollout lap-time MAE", f"{ext['lap_time_mae']:.3f} s", None),
                  ("External test set: out-of-range share", f"{ext['out_of_range_share']:.1%}", None)]
    for i, (name, value, note) in enumerate(cards):
        if i % 4 == 0:
            cols = st.columns(4)
        cols[i % 4].metric(name, value, border=True, help=note)
    st.caption(f"Selected KPIs: {', '.join(s['selected_kpis'])}.")

    figures = [(name, caption) for name, caption in [
        ("fig_step2_k_selection.png", "Step 2: choice of k"),
        ("fig_step3_importance.png", "Step 3: KPI importance"),
        ("fig_step6_convergence.png", "Step 6: GA convergence"),
        ("fig_step6_target_heatmap.png", "Step 6: changed targets")]
        if os.path.exists(os.path.join(folder, name))]
    for i, (name, caption) in enumerate(figures):
        if i % 2 == 0:
            cols = st.columns(2)
        with cols[i % 2].container(border=True):
            st.markdown(f"**{caption}**")
            st.image(os.path.join(folder, name), alt=caption)

    tables = {"step4_test_metrics.csv": "Test metrics", "step4_rollout_summary.csv": "Rollout summary",
              "step6_lap_time_pairs.csv": "Lap-time pairs",
              "step6_target_comparison.csv": "Target comparison",
              "step6_plausibility_summary.csv": "Plausibility",
              "step6_coaching_targets.csv": "Coaching targets"}
    if "external" in s:
        tables |= {os.path.basename(p): "External: " + os.path.basename(p)[15:-4].replace("_", " ")
                   for p in sorted(glob.glob(os.path.join(folder, "step4_external_*.csv")))}
    tables = {name: title for name, title in tables.items() if os.path.exists(os.path.join(folder, name))}
    if tables:
        with st.container(border=True):
            st.markdown("**Tables**")
            for tab, name in zip(st.tabs(list(tables.values())), tables):
                tab.dataframe(pd.read_csv(os.path.join(folder, name)), hide_index=True)
