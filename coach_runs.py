"""
Coach runs saved on disk, so a result survives page switches, browser refreshes and
server restarts (Streamlit's session state does not).

Each run lives in coach_runs/<driver>_<file hash>/: the uploaded laps (laps.csv),
meta.json, and the outputs of coaching_algorithm.py. A run counts as finished once
coach_summary.json exists.
"""

import hashlib
import json
import os
import re

import pandas as pd
import streamlit as st

import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "coach_runs")
BUNDLE = os.path.join(HERE, "results", "prototype_bundle.pkl")
FINISHED = "coach_summary.json"


def model_id() -> str:
    """Identifies the Coach model in results/, so runs made with another model are not shown."""
    # ponytail: mtime + size, not a content hash of the 16 MB bundle; the Train page copies
    # runs with copytree (mtimes kept), so each trained model stays distinct. Hash if not.
    info = os.stat(BUNDLE)
    return f"{info.st_mtime_ns}-{info.st_size}"


def _meta(path: str) -> dict:
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as fh:
        return json.load(fh)


def prepare(data: bytes, file_name: str, driver: str) -> str:
    """Create (or reset) the folder for this file and driver, save the laps; return the path."""
    file_hash = hashlib.sha1(data).hexdigest()
    path = os.path.join(RUNS_DIR, f"{re.sub(r'[^\w.-]', '_', driver)}_{file_hash[:12]}")
    os.makedirs(path, exist_ok=True)
    if os.path.exists(os.path.join(path, FINISHED)):
        os.remove(os.path.join(path, FINISHED))       # an unfinished rerun must not load
    with open(os.path.join(path, "laps.csv"), "wb") as fh:
        fh.write(data)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"driver": driver, "file_name": file_name, "file_hash": file_hash,
                   "model_id": model_id()}, fh)
    return path


def load(path: str) -> dict:
    """The result dict the Coach page uses, read from a finished run folder."""
    def read(name: str) -> str:
        with open(os.path.join(path, name), encoding="utf-8") as fh:
            return fh.read()

    meta = _meta(path)
    raw = pd.read_csv(os.path.join(path, "laps.csv"))
    return {
        "driver": meta["driver"], "file_name": meta["file_name"], "file_hash": meta["file_hash"],
        "model_id": meta["model_id"], "report": read("coach_report.txt"),
        "summary": json.loads(read(FINISHED)),
        "micro": pd.read_csv(os.path.join(path, "coach_microsectors.csv")),
        "targets": pd.read_csv(os.path.join(path, "coach_targets.csv")).fillna({"unit": ""}),
        "raw": raw[raw[cfg.COL_DRIVER].astype(str).str.strip() == meta["driver"]],
        "path": path,
    }


def latest() -> str | None:
    """Folder of the most recent run finished with the current model, or None."""
    if not os.path.isdir(RUNS_DIR):
        return None
    current_model = model_id()
    done = [os.path.join(RUNS_DIR, d) for d in os.listdir(RUNS_DIR)
            if os.path.exists(os.path.join(RUNS_DIR, d, FINISHED))
            and _meta(os.path.join(RUNS_DIR, d)).get("model_id") == current_model]
    return max(done, key=lambda p: os.path.getmtime(os.path.join(p, FINISHED)), default=None)


def current() -> dict | None:
    """This session's result; after a refresh, restart or model change, the latest finished run.

    Runs made with an older Coach model (or before runs recorded their model) are not shown.
    """
    result = st.session_state.get("result")
    if result is None or result.get("model_id") != model_id():  # older sessions lack the key
        path = latest()
        if path is None:
            st.session_state.pop("result", None)
            return None
        st.session_state["result"] = load(path)
    return st.session_state["result"]
