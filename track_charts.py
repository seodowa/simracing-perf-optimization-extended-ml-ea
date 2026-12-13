"""Altair chart for the "All telemetry channels" expander (pure function, no Streamlit)."""
import altair as alt
import pandas as pd

import track_map

YOU, BAND = "#D55E00", "#BDBDBD"
X_AXIS = alt.Axis(title="Lap distance (m)", grid=False)


def _x(col: str) -> alt.X:
    return alt.X(f"{col}:Q", scale=alt.Scale(domain=[0, track_map.LAP_LENGTH_M], nice=False),
                 axis=X_AXIS)


def channel_chart(df: pd.DataFrame, name: str) -> alt.LayerChart:
    """Reference-lap min/avg/max of one raw channel per microsector (ms,d0,d1,lo,avg,hi)."""
    bounds = alt.Chart(pd.DataFrame({"d": track_map.MS_BOUNDS})).mark_rule(
        color="#DDDDDD", strokeWidth=1).encode(x=_x("d"))
    band = alt.Chart(df).mark_rect(color=BAND, opacity=0.6).encode(
        x=_x("d0"), x2="d1:Q", y=alt.Y("lo:Q", title=name, scale=alt.Scale(zero=False)), y2="hi:Q")
    avg = alt.Chart(df).mark_rule(strokeWidth=3, color=YOU).encode(
        x=_x("d0"), x2="d1:Q", y="avg:Q", tooltip=["ms:N", "lo:Q", "avg:Q", "hi:Q"])
    return alt.layer(bounds, band, avg).properties(
        height=200, title=f"{name}: recorded min / avg (orange) / max per microsector")
