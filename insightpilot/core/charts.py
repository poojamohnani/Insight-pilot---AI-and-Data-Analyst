"""Plotly figure builders with one consistent visual style."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899", "#14B8A6"]
FONT = "Inter, Segoe UI, system-ui, sans-serif"
GRID = "rgba(148, 163, 184, 0.18)"
TEXT = "#1F2430"


def _style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0, xanchor="left"),
        template="plotly_white",
        height=340,
        margin=dict(l=10, r=10, t=48, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TEXT),
        colorway=PALETTE,
        showlegend=False,
        hoverlabel=dict(font=dict(family=FONT, size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def missing_chart(profile: dict[str, Any]) -> go.Figure:
    cols = sorted((c for c in profile["columns"] if c["missing"] > 0), key=lambda c: c["missing_pct"], reverse=True)
    plot_df = pd.DataFrame({"column": [c["name"] for c in cols], "missing_pct": [c["missing_pct"] for c in cols]})
    fig = px.bar(plot_df, x="missing_pct", y="column", orientation="h", text="missing_pct")
    fig.update_traces(
        marker_color=PALETTE[4], texttemplate="%{text}%", textposition="outside", cliponaxis=False, width=0.6
    )
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_xaxes(range=[0, max(plot_df["missing_pct"].max() * 1.25, 5)])
    return _style(fig, "Missing values by column (%)")


def histogram(df: pd.DataFrame, col: str, nbins: int = 30) -> go.Figure:
    fig = px.histogram(df, x=col, nbins=nbins)
    fig.update_traces(marker_color=PALETTE[0], marker_line_width=1, marker_line_color="white")
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if not series.empty:
        mean_val = float(series.mean())
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color=PALETTE[4],
            annotation_text=f"mean {mean_val:.2f}",
            annotation_position="top",
            annotation_font_size=11,
        )
    return _style(fig, f"Distribution of {col}")


def category_bar(df: pd.DataFrame, col: str, top_n: int = 10) -> go.Figure:
    counts = df[col].dropna().astype(str).value_counts().head(top_n)[::-1]
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker_color=PALETTE[1],
            text=counts.values,
            textposition="outside",
            cliponaxis=False,
            width=0.6,
        )
    )
    fig.update_xaxes(range=[0, max(float(counts.max()) * 1.18, 1)])
    return _style(fig, f"Top {len(counts)} values of {col}")


def correlation_heatmap(profile: dict[str, Any]) -> go.Figure:
    num_cols = list(profile["numeric_summary"].keys())
    matrix = profile.get("corr_matrix") or {}
    z = []
    for a in num_cols:
        row = []
        for b in num_cols:
            value = matrix.get(a, {}).get(b)
            row.append(float(value) if value is not None else 0.0)
        z.append(row)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=num_cols,
            y=num_cols,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
            colorbar=dict(thickness=12, outlinewidth=0),
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-25)
    return _style(fig, "Correlation heatmap")


def scatter_plot(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = px.scatter(df, x=x, y=y, opacity=0.7)
    fig.update_traces(marker=dict(color=PALETTE[0], size=7, line=dict(width=0.5, color="white")))
    clean = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean) >= 3 and clean[x].nunique() > 1:
        slope, intercept = np.polyfit(clean[x].astype(float), clean[y].astype(float), 1)
        xs = np.array([float(clean[x].min()), float(clean[x].max())])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=slope * xs + intercept,
                mode="lines",
                line=dict(color=PALETTE[4], width=2, dash="dash"),
                hoverinfo="skip",
            )
        )
    return _style(fig, f"{y} vs {x}")


def box_by_category(df: pd.DataFrame, cat: str, num: str) -> go.Figure:
    fig = px.box(df, x=cat, y=num, color=cat, color_discrete_sequence=PALETTE, points="outliers")
    fig.update_layout(showlegend=False)
    return _style(fig, f"{num} by {cat}")


def line_over_time(
    dates: pd.Series, values: pd.Series, num_col: str, freq: str = "ME", agg: str = "mean"
) -> go.Figure | None:
    tmp = pd.DataFrame(
        {"d": pd.to_datetime(dates, errors="coerce", format="mixed"), "v": pd.to_numeric(values, errors="coerce")}
    ).dropna()
    if tmp.empty:
        return None
    agg_fn = "sum" if agg == "sum" else "mean"
    series = tmp.set_index("d").resample(freq)["v"].agg(agg_fn).dropna()
    if series.empty:
        return None
    fig = go.Figure(
        go.Scatter(
            x=series.index,
            y=series.values,
            mode="lines+markers",
            line=dict(color=PALETTE[0], width=2.5),
            marker=dict(size=5),
            fill="tozeroy",
            fillcolor="rgba(79, 70, 229, 0.08)",
        )
    )
    label = "sum per month" if agg_fn == "sum" else "monthly average"
    return _style(fig, f"{num_col} over time ({label})")


def auto_charts(df: pd.DataFrame, profile: dict[str, Any]) -> list[tuple[str, go.Figure]]:
    """Pick a small gallery of charts that suit the columns in the dataset."""
    figs: list[tuple[str, go.Figure]] = []
    nums = list(profile["numeric_summary"].keys())
    cats = list(profile["categorical_summary"].keys())

    if any(c["missing"] > 0 for c in profile["columns"]):
        figs.append(("Missing values", missing_chart(profile)))

    trend = profile.get("time_trend")
    if trend:
        fig = line_over_time(df[trend["date_col"]], df[trend["metric"]], trend["metric"])
        if fig is not None:
            figs.append((f"{trend['metric']} over time", fig))

    if cats:
        figs.append((f"Top {cats[0]}", category_bar(df, cats[0])))

    if nums:
        figs.append((f"Distribution of {nums[0]}", histogram(df, nums[0])))

    if len(nums) >= 2:
        pairs = [p for p in profile["correlations"] if abs(p["r"]) < 0.999] or profile["correlations"]
        if pairs:
            pair = pairs[0]
            figs.append((f"{pair['b']} vs {pair['a']}", scatter_plot(df, pair["a"], pair["b"])))
        figs.append(("Correlation", correlation_heatmap(profile)))
        figs.append((f"Distribution of {nums[1]}", histogram(df, nums[1])))

    if len(nums) >= 2 and cats:
        figs.append((f"{nums[0]} by {cats[0]}", box_by_category(df, cats[0], nums[0])))

    return figs
