"""
Estimated racing lines for the coach map.

The data have no position channel, so a driver's line is unknown. What the summary columns
do give is how tight each corner was taken. Per Turn microsector the apex radius is
estimated two independent ways and averaged:

  R_g   = v^2 / (a_lat * 9.81), v = SPEED kmh_Min / 3.6, a_lat = max(|G_LAT ms_Max|,
          |G_LAT ms_Min|)  (G_LAT ms is in g)
  R_yaw = v / radians(abs ROTY _Max)

The estimated line then lies between the centre line (radius R_centre, f = 0) and the
theoretical minimum-curvature line (radius R_ideal, f = 1): f = clip((R - R_centre) /
(R_ideal - R_centre), 0, 1) at each corner, interpolated over the straights. It is an
estimate of how wide or tight the corner was, not a measured path.

    python track_lines.py      self-check on the main dataset, prints the radii table
"""

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

import config as cfg
import track_map as tm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "segment level data behaviour.csv")
SUMMARY_JSON = os.path.join(HERE, "results", "summary.json")
G = 9.81
SAME_LINE_M = 3.0          # |R_ideal - R_centre| below this: the two lines coincide
TOL = 0.10                 # advice threshold, relative to the fast drivers' radius
SMOOTH_M = 41              # moving average (m) that rounds the kinks of w(d)
APEX_COLS = ["SPEED kmh_Min", "G_LAT ms_Max", "G_LAT ms_Min", "abs ROTY _Max"]
TURNS = {i + 1: n for i, n in enumerate(cfg.MICROSECTOR_ORDER) if n.startswith("Turn")}


def apex_radius(rows: pd.DataFrame) -> pd.Series:
    """Apex radius (m) per row: the mean of the lateral-g and the yaw-rate estimates."""
    missing = [c for c in APEX_COLS if c not in rows.columns]
    if missing:
        raise KeyError(f"apex_radius needs columns {missing}")
    v = rows["SPEED kmh_Min"] / 3.6
    a_lat = np.maximum(rows["G_LAT ms_Max"].abs(), rows["G_LAT ms_Min"].abs()) * G
    r_g, r_yaw = v**2 / a_lat, v / np.radians(rows["abs ROTY _Max"])
    return (r_g + r_yaw) / 2


def _min_radius(xy: np.ndarray, d: np.ndarray, d0: float, d1: float,
                win: int = 15) -> tuple[float, float]:
    """(smallest radius in m, its lap distance in m) of a path inside [d0, d1]: 1 m resample,
    heading smoothed over 15 m."""
    s = np.arange(d0, d1, 1.0)
    p = np.c_[np.interp(s, d, xy[:, 0], period=tm.LAP_LENGTH_M),
              np.interp(s, d, xy[:, 1], period=tm.LAP_LENGTH_M)]
    step = np.hypot(*np.diff(p, axis=0).T)
    heading = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    heading = np.convolve(heading, np.ones(win) / win, mode="valid")
    kappa = np.abs(np.diff(heading)) / np.convolve(step, np.ones(win) / win, mode="valid")[1:]
    return float(1.0 / kappa.max()), float(s[0] + int(kappa.argmax()) + win // 2 + 1.0)


def corner_radii(line: pd.DataFrame) -> pd.DataFrame:
    """Per Turn microsector (ms, name): minimum radius of the centre line and ideal line, and
    the lap distance `apex_d` of the ideal line's minimum radius."""
    dense = np.arange(0.0, tm.LAP_LENGTH_M, 1.0)
    centre = tm.position(line, dense)
    race = tm.raceline_by_distance(line)
    ideal, ideal_d = race[["x", "y"]].to_numpy(), race["d"].to_numpy()
    rows = []
    for ms, name in TURNS.items():
        d0, d1 = tm.MS_BOUNDS[ms - 1], tm.MS_BOUNDS[ms]
        r_ideal, apex_d = _min_radius(ideal, ideal_d, d0, d1)
        rows.append({"ms": ms, "name": name, "r_ideal": r_ideal, "apex_d": apex_d,
                     "r_centre": _min_radius(centre, dense, d0, d1)[0]})
    return pd.DataFrame(rows).set_index("ms", drop=False)


@lru_cache(maxsize=1)
def _fast_turn_rows() -> pd.DataFrame:
    """Apex columns and `ms` of the Turn rows of the fast laps (LapTime <= Fast tier max)."""
    with open(SUMMARY_JSON, encoding="utf-8") as fh:
        tiers = json.load(fh)["clusters"]["tiers"]
    limit = next(t["lap_time_max"] for t in tiers if t["tier"] == "Fast")
    raw = pd.read_csv(DATA_CSV, usecols=["LapTime", "Sector", *APEX_COLS])
    raw = raw[raw["LapTime"] <= limit].copy()
    names = raw["Sector"].astype(str).str.strip().replace(cfg.MICROSECTOR_ALIASES)
    raw["ms"] = names.map({n: i + 1 for i, n in enumerate(cfg.MICROSECTOR_ORDER)})
    return raw[raw["ms"].isin(TURNS)]


def fast_radii() -> pd.Series:
    """Median apex radius (m) per Turn ms over the fast laps."""
    raw = _fast_turn_rows()
    return apex_radius(raw).groupby(raw["ms"]).median()


def fast_speeds() -> pd.Series:
    """Median apex speed (SPEED kmh_Min, km/h) per Turn ms over the fast laps."""
    raw = _fast_turn_rows()
    return raw.groupby("ms")["SPEED kmh_Min"].median()


def line_fraction(r: float, r_centre: float, r_ideal: float) -> float:
    """Share (0..1) of the way from the centre line to the ideal line for apex radius r."""
    if abs(r_ideal - r_centre) < SAME_LINE_M:
        return 1.0
    return float(np.clip((r - r_centre) / (r_ideal - r_centre), 0.0, 1.0))


def _frames(line: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense (1 m) lap distance, centre points and left unit normals."""
    dense = np.arange(0.0, tm.LAP_LENGTH_M, 1.0)
    pts = tm.position(line, dense)
    tangent = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return dense, pts, np.column_stack([-tangent[:, 1], tangent[:, 0]])


def ideal_offset(line: pd.DataFrame) -> np.ndarray:
    """Signed lateral offset (m, + = left) of the theoretical line from the centre line, at
    each dense 1 m lap distance (race line points projected onto the centre line)."""
    dense, pts, normal = _frames(line)
    race = tm.raceline_by_distance(line)
    rxy, rd = race[["x", "y"]].to_numpy(), race["d"].to_numpy()
    at = np.searchsorted(dense, rd).clip(0, len(dense) - 1)
    off = ((rxy - pts[at]) * normal[at]).sum(axis=1)
    return np.interp(dense, rd, off, period=tm.LAP_LENGTH_M)


def weights(corners: pd.DataFrame, radii_by_ms: dict | pd.Series) -> np.ndarray:
    """Smooth w(d) at 1 m: f at each Turn midpoint, interpolated periodically over d."""
    mid = np.array([(tm.MS_BOUNDS[m - 1] + tm.MS_BOUNDS[m]) / 2 for m in corners["ms"]])
    f = np.array([line_fraction(float(radii_by_ms[c.ms]), c.r_centre, c.r_ideal)
                  for c in corners.itertuples()])
    w = np.interp(np.arange(0.0, tm.LAP_LENGTH_M, 1.0), mid, f, period=tm.LAP_LENGTH_M)
    pad = SMOOTH_M // 2
    wide = np.r_[w[-pad:], w, w[:pad]]
    return np.convolve(wide, np.ones(SMOOTH_M) / SMOOTH_M, mode="valid")


def estimated_offset(line: pd.DataFrame, radii_by_ms: dict | pd.Series) -> np.ndarray:
    """Signed lateral offset (m, + = left) of the estimated line, at dense 1 m distances."""
    return weights(corner_radii(line), radii_by_ms) * ideal_offset(line)


def estimated_line(line: pd.DataFrame, radii_by_ms: dict | pd.Series) -> pd.DataFrame:
    """Estimated driver line (x, y, d), sorted by d: centre + w(d) * n_ideal(d) * normal."""
    dense, pts, normal = _frames(line)
    xy = pts + estimated_offset(line, radii_by_ms)[:, None] * normal
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "d": dense}).sort_values("d")


def line_advice(r_you: float, r_fast: float, r_ideal: float, r_centre: float,
                name: str) -> str:
    """One sentence comparing the estimated apex radius with the fast drivers' (metres)."""
    radii = (f"estimated apex radius {r_you:.0f} m vs fast drivers {r_fast:.0f} m "
             f"(theoretical line {r_ideal:.0f} m, centre line {r_centre:.0f} m)")
    if r_you < r_fast * (1 - TOL):
        return (f"{name}: your line is tighter than fast drivers: use more track width "
                f"(turn in wider, later apex) - {radii}.")
    if r_you > r_fast * (1 + TOL):
        return f"{name}: your line is wider than fast drivers - {radii}."
    return f"{name}: your line is similar to fast drivers - {radii}."


def lateral_offsets(line: pd.DataFrame, you: dict | pd.Series, fast: pd.Series) -> dict:
    """Global lateral-offset arrays every 2 m: d, you / fast / ideal (signed m from the centre
    line, + = left in driving direction) and wl / wr (track half-widths to the left / right)."""
    d = np.arange(0.0, tm.LAP_LENGTH_M, 2.0)
    arrays = {"you": estimated_offset(line, you)[::2], "fast": estimated_offset(line, fast)[::2],
              "ideal": ideal_offset(line)[::2],
              "wl": np.interp(d, line["d"], line["w_left"]),
              "wr": np.interp(d, line["d"], line["w_right"])}
    return {"d": d.tolist(), **{k: np.round(v, 2).tolist() for k, v in arrays.items()}}


def workspace_lines(line: pd.DataFrame, ref: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Payload pieces: ({'you': {x, y, d}, 'opt': {...}}, {ms: sector line dict}, offsets).
    `ref` is the reference lap's raw rows with an `ms` column."""
    corners, fast, v_fast = corner_radii(line), fast_radii(), fast_speeds()
    mine = apex_radius(ref).groupby(ref["ms"].to_numpy()).first()
    v_mine = ref["SPEED kmh_Min"].groupby(ref["ms"].to_numpy()).first()
    turn = tm._heading_change_per_microsector(line)
    you = {m: mine[m] for m in corners["ms"]}
    out = {}
    for key, radii in (("you", you), ("opt", fast)):
        e = estimated_line(line, radii)
        out[key] = {k: np.round(e[k].to_numpy(), 1 if k != "d" else 0).tolist() for k in "xyd"}
    per_ms = {}
    for c in corners.itertuples():
        r = [round(float(v), 1) for v in (you[c.ms], fast[c.ms], c.r_ideal, c.r_centre)]
        per_ms[c.ms] = {"you": r[0], "fast": r[1], "ideal": r[2], "centre": r[3],
                        "dir": "right" if turn[c.ms - 1] < 0 else "left",
                        "apex_d": round(float(c.apex_d), 1),
                        "v_you": round(float(v_mine[c.ms]), 1),
                        "v_fast": round(float(v_fast[c.ms]), 1),
                        "advice": line_advice(*r, c.name)}
    return out, per_ms, lateral_offsets(line, you, fast)


def _check_payload(line: pd.DataFrame) -> None:
    """Check the offsets stay on the track and print the turn directions."""
    corners, fast = corner_radii(line), fast_radii()
    off = lateral_offsets(line, fast, fast)
    wl, wr = np.array(off["wl"]), np.array(off["wr"])
    for k in ("you", "fast", "ideal"):
        v = np.array(off[k])
        assert ((v >= -wr - 1e-6) & (v <= wl + 1e-6)).all(), (k, (v + wr).min(), (wl - v).min())
    assert len(off["d"]) == len(off["you"]) == len(off["wr"])
    turn = tm._heading_change_per_microsector(line)
    dirs = {m: "right" if turn[m - 1] < 0 else "left" for m in corners["ms"]}
    print("turn directions:", ", ".join(f"{m} {corners.name[m]} {dirs[m]} "
          f"({turn[m - 1]:+.0f} deg, apex {corners.apex_d[m]:.0f} m)" for m in dirs))
    assert dirs[next(m for m, n in TURNS.items() if n == "Turn 1")] == "right"
    assert dirs[next(m for m, n in TURNS.items() if n == "Turn 2")] == "right"
    n_right = sum(v == "right" for v in dirs.values())
    assert n_right > len(dirs) / 2, n_right
    for m in dirs:
        assert tm.MS_BOUNDS[m - 1] < corners.apex_d[m] < tm.MS_BOUNDS[m], m


def _self_check() -> None:
    """Check the radius estimators on the main dataset and the geometry of the lines."""
    raw = pd.read_csv(DATA_CSV, usecols=["Sector", *APEX_COLS])
    raw = raw[raw["Sector"].astype(str).str.strip().isin(TURNS.values())]
    ratio = (raw["SPEED kmh_Min"] / 3.6) ** 2 / (
        np.maximum(raw["G_LAT ms_Max"].abs(), raw["G_LAT ms_Min"].abs()) * G)
    ratio = (ratio / ((raw["SPEED kmh_Min"] / 3.6) / np.radians(raw["abs ROTY _Max"]))).median()
    print(f"median R_g / R_yaw on Turn rows: {ratio:.2f}")
    assert 0.8 <= ratio <= 1.25, ratio

    line, fast = tm.load_centerline(), fast_radii()
    corners = corner_radii(line)
    w = weights(corners, fast)
    assert ((w >= 0) & (w <= 1)).all(), (w.min(), w.max())
    est = estimated_line(line, fast)
    dense, pts, normal = _frames(line)
    off = ((est[["x", "y"]].to_numpy() - pts) * normal).sum(axis=1)
    half = np.interp(dense, line["d"], np.maximum(line["w_left"], line["w_right"]))
    assert (np.abs(off) <= half + 0.5).all(), np.abs(off - half).max()
    assert est["d"].is_monotonic_increasing and est["d"].is_unique

    table = corners.copy()
    table["fast"] = fast
    table["f_fast"] = [line_fraction(table.fast[m], table.r_centre[m], table.r_ideal[m])
                       for m in table.index]
    print(table[["name", "r_centre", "r_ideal", "fast", "f_fast"]].round(1).to_string(index=False))
    print(line_advice(60, 77, 95, 37, "Turn 7"))
    _check_payload(line)
    print("track_lines self-check passed")


if __name__ == "__main__":
    _self_check()
