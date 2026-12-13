import re

import numpy as np
import pandas as pd
import streamlit as st

import coach_runs
import config as cfg
import track_charts as tc
import track_map as tm
from track_player import build_payload, render_player

st.title("Track")
st.caption("Brands Hatch: where the optimized lap gains time, with estimated brake zones.")

result = coach_runs.current()
if result is None:
    st.info("Run the coach first on the Coach page.")
    st.stop()

s, micro, targets, raw = result["summary"], result["micro"], result["targets"], result["raw"]
st.caption(f"Last coach run: driver **{result['driver']}**, reference lap "
           f"**{s['reference_lap_id']}**, file `{result['file_name']}`.")
micro = micro.sort_values("ms").reset_index(drop=True)
n = len(tm.MS_BOUNDS) - 1
D0, D1 = tm.MS_BOUNDS[:-1], tm.MS_BOUNDS[1:]

c1, c2, c3 = st.columns(3)
c1.metric("Your reference lap (predicted)", f"{s['reference_chained_lap_time_s']:.3f} s")
c2.metric("Optimized lap (predicted)", f"{s['optimized_chained_lap_time_s']:.3f} s")
c3.metric("Predicted gain", f"{s['predicted_total_gain_s']:.3f} s")


def reference_rows() -> pd.DataFrame:
    """Raw rows of the reference lap, one per microsector, sorted by ms."""
    strip = lambda c: raw[c].astype(str).str.strip()
    lap_id = strip(cfg.COL_DRIVER) + "|" + strip(cfg.COL_LAP)
    rows = raw[lap_id == s["reference_lap_id"]].copy()
    names = rows[cfg.COL_MICROSECTOR].astype(str).str.strip().replace(cfg.MICROSECTOR_ALIASES)
    rows["ms"] = names.map(lambda x: cfg.MICROSECTOR_ORDER.index(x) + 1)
    rows = rows.sort_values("ms").reset_index(drop=True)
    if list(rows["ms"]) != list(range(1, n + 1)):
        raise ValueError(f"Reference lap {s['reference_lap_id']} has microsectors "
                         f"{list(rows['ms'])}, expected 1..{n}")
    return rows


ref = reference_rows()
line = tm.load_centerline()
ref_dt = micro["reference_chained_dt"].to_numpy()
opt_dt = micro["optimized_chained_dt"].to_numpy()
gain = micro.set_index("ms")

# --- brake zones (estimated)
brake_on_start = (ref["BRAKE _Start"] > 0).to_numpy()
brake_on_end = (ref["BRAKE _End"] > 0).to_numpy()
opt_len = targets[targets["kpi"] == "brake_length"].sort_values("ms")["optimized"].to_numpy()
your_zone = tm.brake_zones(ref["Brake_length_Avg"].to_numpy(), brake_on_start, brake_on_end)
sug_zone = tm.brake_zones(opt_len, brake_on_start, brake_on_end)

# --- microsector choice and the animated player
best = int(micro.loc[micro["predicted_gain_s"].idxmax(), "ms"])
selected = st.selectbox(
    "Microsector", list(range(1, n + 1)), index=best - 1,
    format_func=lambda m: f"{m} {cfg.MICROSECTOR_ORDER[m - 1]} "
                          f"({gain.loc[m, 'predicted_gain_s']:+.2f} s)")
sel = (float(D0[selected - 1]), float(D1[selected - 1]))
st.caption("Animated in your browser: play, slow down, step and zoom. Colour = predicted gain. "
           "Lanes beside the track: your estimated brake zone (orange, left) and the suggested "
           "one (blue, right). Cars ride the track centre line, so positions are estimates and "
           "your actual racing line is not shown.")
render_player(build_payload(line, micro, s, your_zone, sug_zone, selected))

# --- selected microsector
m = gain.loc[selected]
st.subheader(f"{selected} {cfg.MICROSECTOR_ORDER[selected - 1]}")
flag = " (within model error)" if m["gain_within_model_error"] else ""
st.write(f"Predicted gain: **{m['predicted_gain_s']:.2f} s**{flag}")


def length_in(zdf: pd.DataFrame) -> float:
    """Zone length in this microsector (0 when there is no braking)."""
    hit = zdf[zdf["ms"] == selected]
    return float(hit["length"].iloc[0]) if len(hit) else 0.0


x_len, y_len = length_in(your_zone), length_in(sug_zone)
note = "estimated; brake length unit inferred ≈ m"
if brake_on_end[selected - 1] and x_len != y_len:
    when = "later" if y_len < x_len else "earlier"
    st.write(f"Brake zone: yours ≈ {x_len:.0f} m, suggested ≈ {y_len:.0f} m: start braking "
             f"≈ {abs(x_len - y_len):.0f} m {when} ({note}).")
else:
    st.write(f"Brake zone: yours ≈ {x_len:.0f} m, suggested ≈ {y_len:.0f} m ({note}).")
tbl = targets[targets["ms"] == selected][["kpi", "unit", "your_reference_lap", "optimized",
                                          "fast_median", "difference", "instruction"]].copy()
tbl.loc[tbl["kpi"] == "brake_length", "unit"] = "≈ m (inferred)"
st.dataframe(tbl, hide_index=True)

# --- telemetry along the lap
bands = lambda col: pd.DataFrame({"d0": D0, "d1": D1, "ms": range(1, n + 1),
                                  "lo": ref[f"{col}_Min"], "hi": ref[f"{col}_Max"]})
ref_v = np.r_[s["start_speed_kmh"], micro["reference_chained_v_exit"]]
opt_v = np.r_[s["start_speed_kmh"], micro["optimized_chained_v_exit"]]
pred = pd.concat([pd.DataFrame({"series": name, "d": tm.MS_BOUNDS, "v": v})
                  for name, v in (("You (predicted)", ref_v), ("Optimized (predicted)", opt_v))])
rec = pd.DataFrame({"d": np.r_[D0, D1], "v": np.r_[ref["SPEED kmh_Start"], ref["SPEED kmh_End"]],
                    "o": np.r_[2 * np.arange(n), 2 * np.arange(n) + 1],
                    "series": "You (recorded)"})
panels = [tc.speed_panel(pred, rec, bands("SPEED kmh"), sel)]
for title, col, kpi in (("Brake (%)", "BRAKE ", "brake_mean"),
                        ("Throttle (%)", "THROTTLE ", "throttle_mean"),
                        ("Steering, absolute (deg)", "abs Steerangle", "abs_steer_mean")):
    k = targets[targets["kpi"] == kpi].sort_values("ms")
    ticks = pd.concat([
        pd.DataFrame({"d0": D0, "d1": D1, "value": ref[f"{col}_Avg"], "series": "You (recorded)"}),
        pd.DataFrame({"d0": D0, "d1": D1, "value": k["optimized"].to_numpy(),
                      "series": "Optimized (target)"}),
        pd.DataFrame({"d0": D0, "d1": D1, "value": k["fast_median"].to_numpy(),
                      "series": "Fast median"})])
    panels.append(tc.tick_panel(bands(col), ticks, title, sel))
cum = np.r_[0.0, np.cumsum(ref_dt - opt_dt)]
panels.append(tc.gain_panel(pd.DataFrame({"d": tm.MS_BOUNDS, "gain": cum}), sel))
st.subheader("Telemetry along the lap")
st.caption("Predicted lines use the same model for both laps. Recorded values are your reference "
           "lap only; the optimized lap has just the 10 inputs, so only those are drawn for it. "
           "Yellow = selected microsector.")
st.altair_chart(tc.telemetry_chart(panels))

# --- all channels
with st.expander("All telemetry channels (reference lap)"):
    stats = r"_(Min|Max|Avg|Start|End|Change|Std Dev)$"
    cols = set(ref.columns)
    chans = sorted({re.sub(stats, "", c) for c in cols if re.search(stats, c)
                    if {f"{re.sub(stats, '', c)}_{x}" for x in ("Min", "Avg", "Max")} <= cols})
    ch = st.selectbox("Channel", chans)
    st.altair_chart(tc.channel_chart(
        pd.DataFrame({"ms": range(1, n + 1), "d0": D0, "d1": D1, "lo": ref[f"{ch}_Min"],
                      "avg": ref[f"{ch}_Avg"], "hi": ref[f"{ch}_Max"]}), ch, sel))
    st.dataframe(ref, hide_index=True)

st.caption(tm.TRACK_SOURCE)
st.caption("Car positions and brake zones inside a microsector are estimates: the data hold one "
           "row per microsector. Targets are judged by the surrogate model only and have not "
           "been driven in ACC.")
