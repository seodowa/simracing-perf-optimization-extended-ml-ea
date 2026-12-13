"""
Brands Hatch GP track geometry for the coach UI (map, car position, brake zones).

Centre line: TUMFTM racetrack-database, tracks/BrandsHatch.csv (LGPL-3.0),
https://github.com/TUMFTM/racetrack-database, saved as track/BrandsHatch.csv.
Theoretical line: the same database's racelines/BrandsHatch.csv (minimum summed curvature,
same coordinates), saved as track/BrandsHatch_raceline.csv. It is computed, not driven.
It is aligned to the lap distance of the segment-level data (0 = start/finish
line, microsectors in the order of config.MICROSECTOR_ORDER):

  - length: centre line 3904.5 m, data 3911.0 m (sum of the median Sector_Length
    of each microsector), so file distances are scaled by 3911.0 / 3904.5;
  - start/finish: 11 m along the file, found by matching the heading change of
    each microsector on the centre line with the recorded one (ROTY s_Avg x
    SectorTime, median over the valid laps): RMSE 5.9 deg over the 19
    microsectors (65.7 deg with the file reversed).

The data hold one row per microsector, not a time series, so positions inside a
microsector (car position, brake zones) are estimates. The data have no position
channel, so the driver's line is unknown; the UI draws cars on the theoretical line
(an assumption for display, see raceline_by_distance).

    python track_map.py      repeats the alignment check on the main dataset
"""

import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK_CSV = os.path.join(HERE, "track", "BrandsHatch.csv")
RACELINE_CSV = os.path.join(HERE, "track", "BrandsHatch_raceline.csv")
TRACK_SOURCE = ("Track outline and theoretical line: TUMFTM racetrack-database (BrandsHatch.csv, "
                "LGPL-3.0), aligned to the lap distance of the telemetry. The theoretical line is "
                "their minimum-curvature race line, computed for the track, not driven by anyone.")

START_OFFSET_M = 11.0          # start/finish line, metres along the file
LAP_LENGTH_M = 3911.0          # sum of median Sector_Length (data lap distance)

# Lap distance (m) at the start of each microsector, plus the lap end: medians of
# Sector_Length over the valid laps of the main dataset (turns are 160 m windows).
MS_BOUNDS = np.array([0.0, 211.16, 371.16, 554.95, 714.95, 803.09, 963.09, 1190.31,
                      1350.31, 1963.04, 2123.04, 2294.46, 2454.46, 2680.59, 2840.59,
                      2923.66, 3083.66, 3373.37, 3533.37, 3911.0])


def load_centerline(path: str = TRACK_CSV) -> pd.DataFrame:
    """
    Centre line points sorted by data lap distance d (m, from 0), with the track
    half-widths to the right and left of the driving direction (w_right, w_left, m).
    """
    pts = np.loadtxt(path, delimiter=",", comments="#")
    xy = pts[:, :2]
    step = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    file_s = np.concatenate([[0.0], np.cumsum(step)[:-1]])
    file_length = step.sum()
    d = (file_s - START_OFFSET_M) % file_length * (LAP_LENGTH_M / file_length)
    return (pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "d": d,
                          "w_right": pts[:, 2], "w_left": pts[:, 3]})
            .sort_values("d").reset_index(drop=True))


def load_raceline(path: str = RACELINE_CSV) -> np.ndarray:
    """Theoretical (minimum-curvature) race line as (n, 2) x/y points, centre line's frame."""
    return np.loadtxt(path, delimiter=",", comments="#")[:, :2]


def raceline_by_distance(line: pd.DataFrame, path: str = RACELINE_CSV) -> pd.DataFrame:
    """
    Race line points with the lap distance d of the centre line point they sit beside
    (projection onto the centre line), sorted by d. Indexing by the telemetry's d, not by the
    race line's own (shorter) length, keeps cars in step with microsectors and brake zones.
    """
    race = load_raceline(path)
    dense_d = np.arange(0.0, LAP_LENGTH_M, 0.5)
    _, near = cKDTree(position(line, dense_d)).query(race)
    d = dense_d[near]
    back = np.diff(np.r_[d, d[0]]) < 0              # file order must run forwards, wrapping once
    if back.sum() != 1:
        raise ValueError(f"race line projection is not monotone ({back.sum()} backward steps)")
    return (pd.DataFrame({"x": race[:, 0], "y": race[:, 1], "d": d})
            .sort_values("d").reset_index(drop=True))


def track_edges(line: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Left and right track edges (n, 2) of the closed centre line, in driving direction."""
    xy = line[["x", "y"]].to_numpy()
    tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    left = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return (xy + left * line[["w_left"]].to_numpy(),
            xy - left * line[["w_right"]].to_numpy())


def position(line: pd.DataFrame, d: np.ndarray) -> np.ndarray:
    """(x, y) of lap distance d (m, any value; wraps around the lap). Shape (len(d), 2)."""
    d = np.mod(np.atleast_1d(np.asarray(d, dtype=float)), LAP_LENGTH_M)
    ring_d = np.r_[line["d"], line["d"].iloc[0] + LAP_LENGTH_M]
    ring_x = np.r_[line["x"], line["x"].iloc[0]]
    ring_y = np.r_[line["y"], line["y"].iloc[0]]
    d = np.where(d < ring_d[0], d + LAP_LENGTH_M, d)
    return np.column_stack([np.interp(d, ring_d, ring_x), np.interp(d, ring_d, ring_y)])


def path_between(line: pd.DataFrame, d0: float, d1: float) -> np.ndarray:
    """Points along the centre line from lap distance d0 to d1 (d1 > d0), ends included."""
    inner = line["d"].to_numpy()
    inner = inner[(inner > d0) & (inner < d1)]
    return position(line, np.r_[d0, inner, d1])


def offset_path(pts: np.ndarray, metres: float) -> np.ndarray:
    """Shift a polyline (n >= 2 points) sideways; positive = left of the driving direction."""
    tangent = np.gradient(pts, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return pts + metres * np.column_stack([-tangent[:, 1], tangent[:, 0]])


def microsector_paths(line: pd.DataFrame) -> pd.DataFrame:
    """Centre line split into the 19 microsectors: columns ms, order, x, y, d."""
    parts = []
    for n in range(len(MS_BOUNDS) - 1):
        d0, d1 = MS_BOUNDS[n], MS_BOUNDS[n + 1]
        pts = path_between(line, d0, d1)
        parts.append(pd.DataFrame({"ms": n + 1, "order": np.arange(len(pts)),
                                   "x": pts[:, 0], "y": pts[:, 1],
                                   "d": np.linspace(d0, d1, len(pts))}))
    return pd.concat(parts, ignore_index=True)


def lap_distance_samples(dt: np.ndarray, v_bounds_kmh: np.ndarray,
                         hz: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Time samples t (s) and lap distance d (m) of a lap with microsector times dt (19,)
    and speeds at the 20 microsector boundaries (km/h). Inside each microsector the
    distance follows a cubic Hermite curve that meets the boundary speeds, so the
    car's speed is continuous; where that curve would run backwards, distance is
    linear in time. An estimate: the data hold one row per microsector.
    """
    dt, v = np.asarray(dt, dtype=float), np.asarray(v_bounds_kmh, dtype=float) / 3.6
    starts = np.r_[0.0, np.cumsum(dt)]
    t = np.arange(0.0, starts[-1], 1.0 / hz)
    t = np.r_[t, starts[-1]]
    n = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(dt) - 1)
    tau = (t - starts[n]) / dt[n]
    length = np.diff(MS_BOUNDS)[n]
    m0, m1 = v[n] * dt[n], v[n + 1] * dt[n]
    hermite = ((tau**3 - 2 * tau**2 + tau) * m0 + (-2 * tau**3 + 3 * tau**2) * length
               + (tau**3 - tau**2) * m1)
    grid = np.linspace(0.0, 1.0, 101)[:, None]
    seg_len, seg_m0, seg_m1 = np.diff(MS_BOUNDS), v[:-1] * dt, v[1:] * dt
    slope = ((3 * grid**2 - 4 * grid + 1) * seg_m0 + (-6 * grid**2 + 6 * grid) * seg_len
             + (3 * grid**2 - 2 * grid) * seg_m1)
    forward = (slope >= 0).all(axis=0)[n]
    return t, MS_BOUNDS[n] + np.where(forward, hermite, tau * length)


def brake_zones(brake_length: np.ndarray, brake_at_start: np.ndarray,
                brake_at_end: np.ndarray) -> pd.DataFrame:
    """
    Estimated brake zone (lap distance d0..d1) in each microsector.

    The data give only the length of braking in a microsector (Brake_length,
    unit not documented; it matches braking time x speed, i.e. about metres)
    and whether the brake is on at its start or end (BRAKE _Start, _End > 0).
    The zone is anchored at the end when the brake is on at the end (braking
    into the next microsector), else at the start, else centred.
    """
    rows = []
    for n, length in enumerate(np.asarray(brake_length, dtype=float)):
        start, end = MS_BOUNDS[n], MS_BOUNDS[n + 1]
        length = min(max(length, 0.0), end - start)
        if length <= 0:
            continue
        if brake_at_end[n]:
            d0, d1 = end - length, end
        elif brake_at_start[n]:
            d0, d1 = start, start + length
        else:
            mid = (start + end) / 2
            d0, d1 = mid - length / 2, mid + length / 2
        rows.append({"ms": n + 1, "d0": d0, "d1": d1, "length": length})
    return pd.DataFrame(rows, columns=["ms", "d0", "d1", "length"])


def _heading_change_per_microsector(line: pd.DataFrame) -> np.ndarray:
    """Heading change (deg) of the centre line over each microsector, clockwise < 0."""
    dense = np.arange(0.0, LAP_LENGTH_M + 1.0, 1.0)
    xy = position(line, dense)
    heading = np.degrees(np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1])))
    at = np.interp(MS_BOUNDS, dense[:-1] + 0.5, heading)
    return np.diff(at)


def _self_check() -> None:
    """Re-derive the alignment from the main dataset and check the helpers."""
    import config as cfg
    import step1_preprocessing as s1

    data = os.path.join(HERE, "segment level data behaviour.csv")
    rows, _ = s1.filter_laps(s1.load_segment_table(data))
    raw = pd.read_csv(data, usecols=["PID", "Lap", "Sector", "SectorTime",
                                     "ROTY s_Avg", "Sector_Length"])
    raw["lap_id"] = raw["PID"].astype(str).str.strip() + "|" + raw["Lap"].astype(str).str.strip()
    raw["ms"] = (raw["Sector"].astype(str).str.strip().replace(cfg.MICROSECTOR_ALIASES)
                 .map({name: i + 1 for i, name in enumerate(cfg.MICROSECTOR_ORDER)}))
    raw = raw[raw["lap_id"].isin(set(rows["lap_id"]))]
    raw["turn"] = raw["ROTY s_Avg"] * raw["SectorTime"]
    per_ms = raw.groupby("ms").agg(length=("Sector_Length", "median"), turn=("turn", "median"))

    bounds = np.r_[0.0, per_ms["length"].cumsum()]
    assert np.allclose(bounds, MS_BOUNDS, atol=0.02), (bounds, MS_BOUNDS)

    line = load_centerline()
    rmse = np.sqrt(np.mean((_heading_change_per_microsector(line) - per_ms["turn"]) ** 2))
    print(f"heading change per microsector, centre line vs telemetry: RMSE {rmse:.1f} deg")
    assert rmse < 8.0, rmse

    assert np.allclose(position(line, [LAP_LENGTH_M + 5.0]), position(line, [5.0]))
    assert np.allclose(offset_path(np.array([[0.0, 0.0], [10.0, 0.0]]), 3.0), [[0, 3], [10, 3]])
    seg = np.diff(MS_BOUNDS)
    t, d = lap_distance_samples(np.ones(19), np.r_[seg[0], seg] * 3.6)  # entry = exit speeds
    assert np.isclose(d[0], 0.0) and np.isclose(d[-1], LAP_LENGTH_M) and (np.diff(d) >= 0).all()
    assert np.allclose(np.interp(np.arange(20.0), t, d), MS_BOUNDS, atol=1e-6)
    left, right = track_edges(line)
    width = np.hypot(*(left - right).T)
    assert np.allclose(width, line["w_left"] + line["w_right"], rtol=1e-6)
    dense_d = np.arange(0.0, LAP_LENGTH_M, 0.5)                 # race line stays on the track
    dense = position(line, dense_d)
    half = np.interp(dense_d, line["d"], np.maximum(line["w_left"], line["w_right"]))
    race = load_raceline()
    near = np.argmin(((race[:, None, :] - dense[None, :, :]) ** 2).sum(-1), axis=1)
    off = np.hypot(*(race - dense[near]).T)
    print(f"theoretical line: max offset from centre line {off.max():.1f} m "
          f"(half-width there {half[near][off.argmax()]:.1f} m)")
    assert (off <= half[near] + 0.5).all()
    by_d = raceline_by_distance(line)                          # raises if not monotone
    assert len(by_d) == len(race) and by_d["d"].is_monotonic_increasing
    zones = brake_zones(np.r_[50.0, 30.0, 400.0, np.zeros(16)],
                        np.r_[False, True, False, np.zeros(16, bool)],
                        np.r_[True, False, False, np.zeros(16, bool)])
    assert np.allclose(zones[["d0", "d1"]].to_numpy(),
                       [[MS_BOUNDS[1] - 50, MS_BOUNDS[1]], [MS_BOUNDS[1], MS_BOUNDS[1] + 30],
                        [MS_BOUNDS[2], MS_BOUNDS[3]]])
    print("track_map self-check passed")


if __name__ == "__main__":
    _self_check()
