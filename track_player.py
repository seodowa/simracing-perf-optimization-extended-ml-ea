"""Client-side animated track player: payload builder and Streamlit renderer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colormaps, colors

import config as cfg
import track_map as tm

YOU, OPT = "#D55E00", "#0072B2"
TEMPLATE = Path(__file__).with_name("track_player.html")


def _r(a, nd: int = 1) -> list[float]:
    """Round an array to a JSON-safe list."""
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def _lane(line: pd.DataFrame, zones: pd.DataFrame, metres: float) -> list[dict]:
    """One polyline per brake zone, shifted sideways by metres (+ = left)."""
    out = []
    for z in zones.itertuples():
        p = tm.offset_path(tm.path_between(line, z.d0, z.d1), metres)
        out.append({"ms": int(z.ms), "x": _r(p[:, 0]), "y": _r(p[:, 1])})
    return out


def build_payload(line: pd.DataFrame, micro: pd.DataFrame, summary: dict,
                  your_zone: pd.DataFrame, sug_zone: pd.DataFrame, selected: int) -> dict:
    """
    JSON-safe payload for track_player.html. micro must be sorted by ms (1..19);
    your_zone / sug_zone are tm.brake_zones() frames (ms, d0, d1).
    """
    left, right = tm.track_edges(line)
    gain = micro["predicted_gain_s"].to_numpy()
    cmap = colormaps["Purples"]
    shade = np.clip(gain / gain.max(), 0.0, 1.0) * 0.7 + 0.3  # same [0.3, 1] range as before
    sectors = []
    for i, ms in enumerate(micro["ms"]):
        p = tm.path_between(line, tm.MS_BOUNDS[i], tm.MS_BOUNDS[i + 1])
        mid = p[len(p) // 2]
        sectors.append({
            "ms": int(ms), "name": cfg.MICROSECTOR_ORDER[int(ms) - 1],
            "d0": round(float(tm.MS_BOUNDS[i]), 3), "d1": round(float(tm.MS_BOUNDS[i + 1]), 3),
            "gain": round(float(gain[i]), 3),
            "within_error": bool(micro["gain_within_model_error"].iloc[i]),
            "color": colors.to_hex(cmap(shade[i])),
            "x": _r(p[:, 0]), "y": _r(p[:, 1]), "label": _r(mid)})
    v = {k: np.r_[summary["start_speed_kmh"], micro[f"{k}_chained_v_exit"]]
         for k in ("reference", "optimized")}
    laps = {}
    for key, k in (("you", "reference"), ("opt", "optimized")):
        t, d = tm.lap_distance_samples(micro[f"{k}_chained_dt"].to_numpy(), v[k])
        laps[key] = {"t": _r(t, 3), "d": _r(d, 3), "time": round(float(t[-1]), 3)}
    return {
        "track": {"x": _r(line.x), "y": _r(line.y), "d": _r(line.d, 3),
                  "lx": _r(left[:, 0]), "ly": _r(left[:, 1]),
                  "rx": _r(right[:, 0]), "ry": _r(right[:, 1]), "length": tm.LAP_LENGTH_M},
        "sectors": sectors,
        "your_lanes": _lane(line, your_zone, float(line.w_left.max() + 3)),
        "sug_lanes": _lane(line, sug_zone, -float(line.w_right.max() + 3)),
        "laps": laps, "colors": {"you": YOU, "opt": OPT},
        "selected": int(selected), "max_gain": round(float(gain.max()), 3)}


def render_player(payload: dict, height: int = 760) -> None:
    """
    Show the player in an iframe. Uses st.iframe: components.v1.html is deprecated
    in Streamlit 1.68 in favour of it.
    """
    html = TEMPLATE.read_text(encoding="utf-8").replace("__PAYLOAD__", json.dumps(payload))
    st.iframe(html, height=height)
