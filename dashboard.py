"""Business dashboard. Run: streamlit run dashboard.py"""

from datetime import datetime, timedelta
from html import escape
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from counter import analytics, config, status, storage

ACCENT = "#2563eb"
ACCENT_SOFT = "rgba(37, 99, 235, 0.35)"
GREY = "rgba(128, 128, 128, 0.55)"

st.set_page_config(page_title="Store Traffic", page_icon="🛍️", layout="wide")

# Colors use semi-transparent greys so the cards work in light and dark theme
st.markdown(
    """
<style>
.block-container { padding-top: 2rem; }
.day { font-size: 1.45rem; font-weight: 600; margin-top: -6px; }
.meta { font-size: 1rem; opacity: .65; margin-bottom: 14px; }
.kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
           gap: 14px; margin-bottom: 14px; }
.kpi { border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: 14px 16px;
       background: rgba(128,128,128,.06); height: 100%; }
.kpi.alert { border-color: #dc2626; background: rgba(220,38,38,.08); }
.kpi .label { font-size: .9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; opacity: .7; text-transform: uppercase; letter-spacing: .04em; }
.kpi .value { font-size: clamp(1.7rem, 2.8vw, 2.4rem); white-space: nowrap; font-weight: 700; line-height: 1.2; margin-top: 6px; }
.kpi .sub { font-size: 1rem; margin-top: 4px; opacity: .75; min-height: 1.3em; }
.kpi .up { color: #16a34a; } .kpi .down { color: #dc2626; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .85rem;
         font-weight: 600; margin-left: 8px; vertical-align: middle; }
.badge.live { background: rgba(22,163,74,.15); color: #16a34a; }
.badge.offline { background: rgba(220,38,38,.12); color: #dc2626; }
.cameras { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: -8px 0 14px; }
.camera::before { content: "●"; margin-right: 6px; color: #dc2626; }
.camera.ok::before { color: #16a34a; }
.badge.demo { background: rgba(234,179,8,.18); color: #b45309; }
.insight { border-left: 3px solid #2563eb; padding: 10px 14px; font-size: 1.05rem; margin-bottom: 8px; height: 100%;
           background: rgba(37,99,235,.06); border-radius: 0 8px 8px 0; }
</style>
""",
    unsafe_allow_html=True,
)


def kpi(label, value, sub="", alert=False):
    cls = "kpi alert" if alert else "kpi"
    return f'<div class="{cls}"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def change_text(current, previous, label):
    change = analytics.percent_change(current, previous)
    if change is None:
        return ""  # nothing to compare against yet
    arrow, cls = ("▲", "up") if change >= 0 else ("▼", "down")
    return f'<span class="{cls}">{arrow} {abs(change):.0f}%</span> vs {label}'


def style(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(size=14),
        hoverlabel=dict(font_size=14),
        legend=dict(orientation="h", y=1.1, x=0, font=dict(size=14)),
        hovermode="x unified",
        bargap=0.25,
    )
    return fig


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def count_axis(max_value) -> dict[str, Any]:
    # customers are whole people: integer ticks only, and at least 0-5 so a
    # quiet day does not zoom in to 0.2, 0.4 ... steps
    top = max(5, max_value * 1.15)  # headroom for numbers written above bars
    return dict(
        range=[0, top],
        tickformat="d",
        tickfont=dict(size=13),
        dtick=1 if top <= 10 else None,
        rangemode="tozero",
        fixedrange=True,
        title=None,
    )


def hour_axis(labels) -> dict[str, Any]:
    # fixed category axis: every hour labelled, so zooming the page does not change ticks
    return dict(
        type="category",
        tickmode="array",
        tickvals=labels,
        ticks="outside",
        ticklen=4,
        tickcolor="rgba(128,128,128,0.6)",
        # no tickangle: Plotly tilts labels only when crowded
        tickfont=dict(size=13),
        fixedrange=True,
    )


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
source = st.sidebar.radio("Data source", ["Live", "Demo"], horizontal=True)
db_path = config.DB_PATH if source == "Live" else config.DEMO_DB_PATH
selected_day = st.sidebar.date_input("Day", datetime.now().date())
capacity = st.sidebar.number_input("Store capacity", min_value=1, value=40)
refresh = st.sidebar.slider("Auto refresh (seconds)", 5, 60, 10)


@st.fragment(run_every=refresh)
def render():
    df = storage.load_events(db_path)
    now = datetime.now()
    cameras = storage.load_statuses(db_path) if source == "Live" else []
    states = [
        (camera, *status.describe(running_at, picture_at, now))
        for camera, running_at, picture_at in cameras
    ]
    if source == "Demo":
        badge = '<span class="badge demo">DEMO DATA</span>'
    elif any(state == "ok" for _, state, _ in states):
        badge = '<span class="badge live">LIVE</span>'
    else:
        badge = '<span class="badge offline">OFFLINE</span>'
    st.markdown(f"## 🛍️ Store Traffic {badge}", unsafe_allow_html=True)
    st.markdown(
        f'<div class="day">{selected_day:%A, %d %B %Y}</div>'
        f'<div class="meta">open {config.OPEN_HOUR}:00-{config.CLOSE_HOUR}:00 · '
        f"updated {now:%H:%M:%S}</div>",
        unsafe_allow_html=True,
    )
    if states:
        lines = "".join(
            f'<span class="camera {state}">{escape(camera)}: {text}</span>'
            for camera, state, text in states
        )
        st.markdown(f'<div class="cameras">{lines}</div>', unsafe_allow_html=True)

    if df.empty:
        st.info(
            "No data yet. Run `python run_camera.py`, or switch to **Demo** after `python seed_demo_data.py`."
        )
        return

    entries = df[df["direction"] == "in"]
    exits = df[df["direction"] == "out"]
    previous_day = selected_day - timedelta(days=1)

    hourly = analytics.hourly_counts(entries, selected_day)
    hours = list(analytics.visible_hours(entries))
    hour_labels = [analytics.hour_label(h) for h in hours]
    hour_ranges = [analytics.hour_range(h) for h in hours]
    average = analytics.average_hourly(entries, selected_day)
    day_total = int(hourly.sum())
    prev_total = len(analytics.on_day(entries, previous_day))

    # ---------------- KPI cards ----------------
    last_hour = len(entries[entries["ts"] >= now - timedelta(hours=1)])
    peak_hour = int(hourly.idxmax()) if day_total else None
    day_exits = len(analytics.on_day(exits, selected_day))
    inside = max(day_total - day_exits, 0)
    has_exit_camera = not exits.empty and selected_day == now.date()

    day_label = (
        "Customers today" if selected_day == now.date() else f"Customers · {selected_day:%d %b}"
    )
    cards = [
        kpi(day_label, f"{day_total:,}", change_text(day_total, prev_total, "previous day")),
        kpi("Last hour", f"{last_hour:,}"),
        kpi(
            "Peak hour",
            analytics.hour_label(peak_hour) if peak_hour is not None else "—",
            plural(hourly.max(), "customer") if peak_hour is not None else "no visits",
        ),
        kpi(
            "Inside now",
            f"{inside}" if has_exit_camera else "—",
            f"capacity {capacity}" if has_exit_camera else "needs an exit camera",
            alert=has_exit_camera and inside > capacity,
        ),
    ]
    # one CSS grid keeps all cards the same height and wraps to 2x2 when narrow
    st.markdown(f'<div class="kpi-row">{"".join(cards)}</div>', unsafe_allow_html=True)

    st.write("")

    # ---------------- Insights ----------------
    # shown only once there is enough history (2+ days); no placeholder otherwise
    found = analytics.insights(entries)
    for col, text in zip(st.columns(len(found)) if found else [], found, strict=True):
        col.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)

    # ---------------- Hourly (full width) ----------------
    st.markdown("#### Customers per hour")
    fig = go.Figure()
    fig.add_bar(
        x=hour_labels,
        y=hourly[hours].values,
        customdata=hour_ranges,
        name=f"{selected_day:%d %b}",
        marker_color=ACCENT,
        hovertemplate="%{customdata} · %{y} customers",
    )
    fig.add_scatter(
        x=hour_labels,
        y=average[hours].round(1).values,
        name="7-day average",
        mode="lines",
        line=dict(color=GREY, width=2, dash="dot", shape="spline"),
        hovertemplate="%{y} avg",
    )
    fig.update_xaxes(**hour_axis(hour_labels))
    fig.update_yaxes(**count_axis(max(hourly[hours].max(), average[hours].max())))
    st.plotly_chart(style(fig), width="stretch", config={"displayModeBar": False})

    # ---------------- Heatmap (full width) ----------------
    st.markdown("#### When is the store busy? (average customers)")
    matrix = analytics.heatmap_matrix(entries)[hours]
    # a quiet store should not look busy
    heat_max = max(5, matrix.values.max())
    # the number is written in each cell, so no colour legend is needed;
    # averages are rounded to whole customers and empty hours stay blank
    cell_text = [[f"{v:.0f}" if round(v) else "" for v in row] for row in matrix.values]
    heat = go.Figure(
        go.Heatmap(
            z=matrix.round(1).values,
            x=hour_labels,
            y=matrix.index,
            zmin=0,
            zmax=heat_max,
            text=cell_text,
            texttemplate="%{text}",
            textfont=dict(size=14),
            customdata=[hour_ranges] * len(matrix.index),
            showscale=False,
            colorscale=[[0, "rgba(37,99,235,0.04)"], [1, ACCENT]],
            xgap=2,
            ygap=2,
            hovertemplate="%{y} %{customdata} · %{z} customers on average<extra></extra>",
        )
    )
    heat.update_xaxes(**hour_axis(hour_labels))
    heat.update_yaxes(autorange="reversed", fixedrange=True, tickfont=dict(size=13))
    st.plotly_chart(style(heat, 300), width="stretch", config={"displayModeBar": False})

    # ---------------- Daily ----------------
    st.markdown("#### Customers per day")
    daily = analytics.daily_counts(entries).tail(14)
    colors = [ACCENT if d.weekday() < 5 else ACCENT_SOFT for d in daily.index]
    bars = go.Figure(
        go.Bar(
            x=[d.strftime("%a %d") for d in daily.index],
            y=daily.values,
            marker_color=colors,
            hovertemplate="%{x}: %{y} customers<extra></extra>",
            # exact number on top of each bar, no guessing from the axis
            text=daily.values,
            textposition="outside",
            textfont=dict(size=14),
            cliponaxis=False,
        )
    )
    bars.update_xaxes(type="category", tickangle=0, fixedrange=True, tickfont=dict(size=13))
    bars.update_yaxes(**count_axis(daily.max() if len(daily) else 0))
    st.plotly_chart(style(bars, 260), width="stretch", config={"displayModeBar": False})
    st.caption("Lighter bars are weekends.")

    st.download_button(
        "⬇ Download events (CSV)",
        df.to_csv(index=False).encode(),
        file_name=f"store_traffic_{now:%Y%m%d}.csv",
        mime="text/csv",
    )


render()
