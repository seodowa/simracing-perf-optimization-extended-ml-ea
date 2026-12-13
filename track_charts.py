"""Altair chart builders for the Track page (pure functions, no Streamlit)."""
import altair as alt
import pandas as pd

import track_map

YOU, OPT, GREY, BAND = "#D55E00", "#0072B2", "#7F7F7F", "#BDBDBD"  # Okabe-Ito pair + greys
SERIES = {
    "You (predicted)": YOU, "You (recorded)": YOU,
    "Optimized (predicted)": OPT, "Optimized (target)": OPT,
    "Fast median": GREY, "Recorded min-max": BAND,
}
SERIES_SCALE = alt.Scale(domain=list(SERIES), range=list(SERIES.values()))
MAP_W = 650
X_AXIS = alt.Axis(title="Lap distance (m)", grid=False)


def _frame(sel: tuple[float, float], height: int, y_title: str,
           *layers: alt.Chart) -> alt.LayerChart:
    """Shared telemetry panel: bound rules, selected-microsector shade, then the layers."""
    bounds = alt.Chart(pd.DataFrame({"d": track_map.MS_BOUNDS})).mark_rule(
        color="#DDDDDD", strokeWidth=1).encode(x=alt.X("d:Q", axis=X_AXIS))
    shade = alt.Chart(pd.DataFrame({"a": [sel[0]], "b": [sel[1]]})).mark_rect(
        color="#FFD54F", opacity=0.3).encode(x=alt.X("a:Q", axis=X_AXIS), x2="b:Q")
    return alt.layer(shade, bounds, *layers).properties(width=MAP_W, height=height,
                                                        title=y_title)


def _x(col: str = "d") -> alt.X:
    return alt.X(f"{col}:Q", scale=alt.Scale(domain=[0, track_map.LAP_LENGTH_M], nice=False),
                 axis=X_AXIS)


def _color(legend: bool = True) -> alt.Color:
    return alt.Color("series:N", scale=SERIES_SCALE, title=None,
                     legend=alt.Legend(orient="top") if legend else None)


def tick_panel(bands: pd.DataFrame, ticks: pd.DataFrame, title: str,
               sel: tuple[float, float], legend: bool = False) -> alt.LayerChart:
    """Recorded min-max bands (d0,d1,lo,hi) plus horizontal ticks (d0,d1,value,series)."""
    y = alt.Y("lo:Q", title=title)
    band = alt.Chart(bands.assign(series="Recorded min-max")).mark_rect().encode(
        x=_x("d0"), x2="d1:Q", y=y, y2="hi:Q", color=_color(legend), opacity=alt.value(0.5))
    tick = alt.Chart(ticks).mark_rule(strokeWidth=3).encode(
        x=_x("d0"), x2="d1:Q", y=alt.Y("value:Q", title=title), color=_color(legend))
    return _frame(sel, 110, title, band, tick)


def speed_panel(pred: pd.DataFrame, rec: pd.DataFrame, bands: pd.DataFrame,
                sel: tuple[float, float]) -> alt.LayerChart:
    """Predicted lines (series, d, v) vs recorded dashed line and min-max bands."""
    y = alt.Y("v:Q", title="Speed (km/h)", scale=alt.Scale(zero=False))
    band = alt.Chart(bands.assign(series="Recorded min-max")).mark_rect(opacity=0.5).encode(
        x=_x("d0"), x2="d1:Q", y=alt.Y("lo:Q", title="Speed (km/h)", scale=alt.Scale(zero=False)),
        y2="hi:Q", color=_color())
    pl = alt.Chart(pred).mark_line(strokeWidth=2.5).encode(
        x=_x(), y=y, color=_color(), tooltip=["series:N", alt.Tooltip("v:Q", format=".0f")])
    rl = alt.Chart(rec).mark_line(strokeWidth=2, strokeDash=[5, 4]).encode(
        x=_x(), y=y, order="o:Q", color=_color())
    return _frame(sel, 200, "Speed: predicted (solid) vs recorded (dashed)", band, pl, rl)


def gain_panel(gain: pd.DataFrame, sel: tuple[float, float]) -> alt.LayerChart:
    """Cumulative predicted time gained (s) at the microsector boundaries."""
    line = alt.Chart(gain).mark_area(line={"color": "#333", "strokeWidth": 2}, color="#333",
                                     opacity=0.12).encode(
        x=_x(), y=alt.Y("gain:Q", title="Time gained (s)"))
    return _frame(sel, 110, "Cumulative predicted time gained (s)", line)


def telemetry_chart(panels: list[alt.LayerChart]) -> alt.VConcatChart:
    """Stack the panels with a shared lap-distance axis."""
    return alt.vconcat(*panels).resolve_scale(color="shared").configure_view(stroke=None)


def channel_chart(df: pd.DataFrame, name: str, sel: tuple[float, float]) -> alt.LayerChart:
    """Reference-lap min/avg/max of one raw channel per microsector (d0,d1,lo,avg,hi)."""
    band = alt.Chart(df).mark_rect(color=BAND, opacity=0.6).encode(
        x=_x("d0"), x2="d1:Q", y=alt.Y("lo:Q", title=name, scale=alt.Scale(zero=False)), y2="hi:Q")
    avg = alt.Chart(df).mark_rule(strokeWidth=3, color=YOU).encode(
        x=_x("d0"), x2="d1:Q", y="avg:Q",
        tooltip=["ms:N", "lo:Q", "avg:Q", "hi:Q"])
    return _frame(sel, 200, f"{name}: recorded min / avg (orange) / max per microsector",
                  band, avg)
