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

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coach_runs")
FINISHED = "coach_summary.json"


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
        json.dump({"driver": driver, "file_name": file_name, "file_hash": file_hash}, fh)
    return path


def load(path: str) -> dict:
    """The result dict the Coach and Track pages use, read from a finished run folder."""
    def read(name: str) -> str:
        with open(os.path.join(path, name), encoding="utf-8") as fh:
            return fh.read()

    meta = json.loads(read("meta.json"))
    raw = pd.read_csv(os.path.join(path, "laps.csv"))
    return {
        "driver": meta["driver"], "file_name": meta["file_name"], "file_hash": meta["file_hash"],
        "report": read("coach_report.txt"), "summary": json.loads(read(FINISHED)),
        "micro": pd.read_csv(os.path.join(path, "coach_microsectors.csv")),
        "targets": pd.read_csv(os.path.join(path, "coach_targets.csv")).fillna({"unit": ""}),
        "raw": raw[raw[cfg.COL_DRIVER].astype(str).str.strip() == meta["driver"]],
        "path": path,
    }


def latest() -> str | None:
    """Folder of the most recently finished run, or None if there is none."""
    if not os.path.isdir(RUNS_DIR):
        return None
    done = [os.path.join(RUNS_DIR, d) for d in os.listdir(RUNS_DIR)
            if os.path.exists(os.path.join(RUNS_DIR, d, FINISHED))]
    return max(done, key=lambda p: os.path.getmtime(os.path.join(p, FINISHED)), default=None)


def current() -> dict | None:
    """This session's result; after a refresh or restart, the latest finished run."""
    if "result" not in st.session_state:
        path = latest()
        if path is None:
            return None
        st.session_state["result"] = load(path)
    return st.session_state["result"]
