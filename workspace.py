"""
MoTeC-style coach workspace: payload builder and Streamlit renderer.

One client-side component (an iframe) shows the track map, the stacked traces, the
"Where to gain time" bars and the "What to change" panel, with one shared cursor and
one selected microsector. Everything is computed here once per run: the payload
depends only on the finished coach run (never on a widget), so the HTML string is
byte-identical across reruns and the player keeps its state.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colors

import config as cfg
import track_lines as tl
import track_map as tm

HERE = Path(__file__).parent
YOU, OPT = "#E8590C", "#1C6FD8"
GAIN_RAMP = ["#A291E8", "#8470DF", "#6A4CE2", "#4B2FB8", "#33208A"]  # light = small gain
HEIGHT = 1360
PARTS = ("workspace.html", "ws_map.js", "ws_traces.js", "ws_corner.js", "ws_panels.js")


def _r(a, nd: int = 1) -> list[float]:
    """Round an array to a JSON-safe list."""
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def reference_rows(raw: pd.DataFrame, summary: dict) -> pd.DataFrame:
    """Raw rows of the reference lap, one per microsector, sorted by ms (1..19)."""
    def strip(c: str) -> pd.Series:
        return raw[c].astype(str).str.strip()

    lap_id = strip(cfg.COL_DRIVER) + "|" + strip(cfg.COL_LAP)
    rows = raw[lap_id == summary["reference_lap_id"]].copy()
    names = rows[cfg.COL_MICROSECTOR].astype(str).str.strip().replace(cfg.MICROSECTOR_ALIASES)
    rows = rows.assign(ms=names.map(lambda x: cfg.MICROSECTOR_ORDER.index(x) + 1))
    rows = rows.sort_values("ms").reset_index(drop=True)
    n = len(tm.MS_BOUNDS) - 1
    if list(rows["ms"]) != list(range(1, n + 1)):
        raise ValueError(f"Reference lap {summary['reference_lap_id']} has microsectors "
                         f"{list(rows['ms'])}, expected 1..{n}")
    return rows


def _lane(line: pd.DataFrame, zones: pd.DataFrame, metres: float) -> list[dict]:
    """One polyline per brake zone, shifted sideways by metres (+ = left)."""
    out = []
    for z in zones.itertuples():
        p = tm.offset_path(tm.path_between(line, z.d0, z.d1), metres)
        out.append({"ms": int(z.ms), "x": _r(p[:, 0]), "y": _r(p[:, 1])})
    return out


def _inputs(targets: pd.DataFrame, ms: int) -> list[dict]:
    """The 10 inputs of one microsector as table rows (instruction without its prefix)."""
    rows = []
    for t in targets[targets["ms"] == ms].itertuples():
        _, sep, tail = t.instruction.partition(f"{t.kpi} ")
        if not sep:
            raise ValueError(f"Unexpected instruction text: {t.instruction!r}")
        rows.append({
            "kpi": t.kpi, "unit": "≈ m (inferred)" if t.kpi == "brake_length" else t.unit,
            "you": round(float(t.your_reference_lap), 3), "opt": round(float(t.optimized), 3),
            "fast": round(float(t.fast_median), 3), "diff": round(float(t.difference), 3),
            "text": tail})
    return rows


def _traces(ref: pd.DataFrame, micro: pd.DataFrame, targets: pd.DataFrame, s: dict) -> dict:
    """Per-microsector arrays (19) and boundary arrays (20) for the stacked traces."""
    def target(kpi: str, col: str) -> list[float]:
        return _r(targets[targets["kpi"] == kpi].sort_values("ms")[col], 3)

    def panel(col: str, kpi: str) -> dict:
        return {"lo": _r(ref[f"{col}_Min"], 3), "hi": _r(ref[f"{col}_Max"], 3),
                "rec": _r(ref[f"{col}_Avg"], 3), "opt": target(kpi, "optimized"),
                "fast": target(kpi, "fast_median")}

    start = s["start_speed_kmh"]
    gain = np.r_[0.0, np.cumsum(micro["reference_chained_dt"] - micro["optimized_chained_dt"])]
    return {
        "speed": {"you": _r(np.r_[start, micro["reference_chained_v_exit"]], 2),
                  "opt": _r(np.r_[start, micro["optimized_chained_v_exit"]], 2),
                  "rec_start": _r(ref["SPEED kmh_Start"], 2),
                  "rec_end": _r(ref["SPEED kmh_End"], 2),
                  "lo": _r(ref["SPEED kmh_Min"], 2), "hi": _r(ref["SPEED kmh_Max"], 2)},
        "brake": panel("BRAKE ", "brake_mean"), "throttle": panel("THROTTLE ", "throttle_mean"),
        "steer": panel("abs Steerangle", "abs_steer_mean"), "gain": _r(gain, 4)}


def build_payload(result: dict) -> dict:
    """JSON-safe payload for the workspace, from one finished coach run only."""
    s, targets = result["summary"], result["targets"]
    micro = result["micro"].sort_values("ms").reset_index(drop=True)
    ref = reference_rows(result["raw"], s)
    line = tm.load_centerline()
    left, right = tm.track_edges(line)
    race = tm.raceline_by_distance(line)
    lines, line_info, offsets = tl.workspace_lines(line, ref)
    on_start, on_end = (ref["BRAKE _Start"] > 0).to_numpy(), (ref["BRAKE _End"] > 0).to_numpy()
    sug_len = targets[targets["kpi"] == "brake_length"].sort_values("ms")["optimized"].to_numpy()
    your_len = ref["Brake_length_Avg"].to_numpy()
    your_zone = tm.brake_zones(your_len, on_start, on_end)
    sug_zone = tm.brake_zones(sug_len, on_start, on_end)

    def zlen(z: pd.DataFrame, n: int) -> float:
        return round(float(z.loc[z["ms"] == n, "length"].sum()), 1)

    gain = micro["predicted_gain_s"].to_numpy()
    cmap = colors.LinearSegmentedColormap.from_list("gain", GAIN_RAMP)
    shade = np.clip(gain / gain.max(), 0.0, 1.0)
    sectors = []
    for i, ms in enumerate(micro["ms"]):
        p = tm.path_between(line, tm.MS_BOUNDS[i], tm.MS_BOUNDS[i + 1])
        sectors.append({
            "ms": int(ms), "name": cfg.MICROSECTOR_ORDER[int(ms) - 1],
            "d0": round(float(tm.MS_BOUNDS[i]), 3), "d1": round(float(tm.MS_BOUNDS[i + 1]), 3),
            "gain": round(float(gain[i]), 3),
            "within_error": bool(micro["gain_within_model_error"].iloc[i]),
            "color": colors.to_hex(cmap(shade[i])),
            "x": _r(p[:, 0]), "y": _r(p[:, 1]), "label": _r(p[len(p) // 2]),
            "brake": {"you": zlen(your_zone, i + 1), "sug": zlen(sug_zone, i + 1),
                      "on_end": bool(on_end[i])},
            "line": line_info.get(int(ms)), "inputs": _inputs(targets, int(ms))})
    v = {k: np.r_[s["start_speed_kmh"], micro[f"{k}_chained_v_exit"]]
         for k in ("reference", "optimized")}
    laps = {}
    for key, k in (("you", "reference"), ("opt", "optimized")):
        t, d = tm.lap_distance_samples(micro[f"{k}_chained_dt"].to_numpy(), v[k])
        laps[key] = {"t": _r(t, 3), "d": _r(d, 3), "time": round(float(t[-1]), 3)}
    key = hashlib.sha1(f"{result['file_hash']}|{result['driver']}".encode()).hexdigest()[:16]
    return {
        "store_key": key, "colors": {"you": YOU, "opt": OPT}, "laps": laps,
        "track": {"x": _r(line.x), "y": _r(line.y), "d": _r(line.d, 3),
                  "lx": _r(left[:, 0]), "ly": _r(left[:, 1]),
                  "rx": _r(right[:, 0]), "ry": _r(right[:, 1]), "length": tm.LAP_LENGTH_M},
        "raceline": {"x": _r(race.x), "y": _r(race.y), "d": _r(race.d, 3)}, "lines": lines,
        "offsets": offsets, "bounds": _r(tm.MS_BOUNDS, 3), "sectors": sectors,
        "traces": _traces(ref, micro, targets, s),
        "your_lanes": _lane(line, your_zone, float(line.w_left.max() + 3)),
        "sug_lanes": _lane(line, sug_zone, -float(line.w_right.max() + 3)),
        "default_ms": int(micro.loc[micro["predicted_gain_s"].idxmax(), "ms"]),
        "max_gain": round(float(gain.max()), 3), "epsilon": round(float(s["epsilon_s"]), 3)}


def build_html(result: dict) -> str:
    """The component's single HTML string (CSS and JS inlined, payload last)."""
    html, *scripts = [(HERE / "workspace" / name).read_text(encoding="utf-8") for name in PARTS]
    html = html.replace("__SCRIPT__", "\n".join(scripts))
    # "<" escaped so no string in the payload can close the script element
    data = json.dumps(build_payload(result), allow_nan=False).replace("<", "\\u003c")
    return html.replace("__PAYLOAD__", data)


def render_workspace(result: dict) -> None:
    """Show the workspace. Uses st.iframe (components.v1.html is deprecated in 1.68)."""
    st.iframe(build_html(result), height=HEIGHT)
