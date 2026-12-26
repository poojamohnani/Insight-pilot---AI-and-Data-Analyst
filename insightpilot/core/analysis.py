"""Data profiling, rule-based insights and a no-API fallback Q&A for tabular data.

Everything here is deterministic and works without any external service, so the
app (and the interviewer demo) still works when no API key is configured.
"""
from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

TOP_CATEGORIES = 8
SAMPLE_ROWS = 5
MAX_CATEGORICAL_UNIQUE = 50  # above this a text column is treated as free text
DATE_HINTS = ("date", "time", "day", "month", "year", "created", "updated", "timestamp")
METRIC_HINTS = ("revenue", "sales", "amount", "total", "profit", "score", "price", "spend")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_csv(source: Any) -> pd.DataFrame:
    """Load a CSV from raw bytes, a file-like object, or a path.

    Tries a few common encodings so exported files with accents or a BOM load
    cleanly instead of crashing the app.
    """
    encodings = ("utf-8-sig", "utf-8", "latin-1")

    if isinstance(source, (bytes, bytearray)):
        last_error: Exception | None = None
        for enc in encodings:
            try:
                return pd.read_csv(io.BytesIO(source), encoding=enc)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise ValueError("Could not decode the CSV file with UTF-8 or Latin-1.") from last_error

    if hasattr(source, "read"):
        return pd.read_csv(source)

    last_error = None
    for enc in encodings:
        try:
            return pd.read_csv(source, encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError("Could not decode the CSV file with UTF-8 or Latin-1.") from last_error


# --------------------------------------------------------------------------- #
# Type helpers
# --------------------------------------------------------------------------- #
def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series)) and not bool(pd.api.types.is_bool_dtype(series))


def _try_parse_dates(name: str, series: pd.Series) -> pd.Series | None:
    """Return a datetime Series when the column clearly holds dates, else None."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    if _is_numeric(series) or pd.api.types.is_bool_dtype(series):
        return None
    lname = str(name).lower()
    if not any(hint in lname for hint in DATE_HINTS):
        return None
    non_null = int(series.notna().sum())
    if non_null == 0:
        return None
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if int(parsed.notna().sum()) / non_null >= 0.9:
        return parsed
    return None


def _pick_metric(numeric_cols: list[str]) -> str:
    """Pick the column most likely to be the headline metric for trend analysis."""
    for hint in METRIC_HINTS:
        for col in numeric_cols:
            if hint in col.lower():
                return col
    return numeric_cols[0]


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a JSON-serializable profile of the dataset.

    Includes schema, missing values, duplicates, numeric/categorical/datetime
    summaries, outlier counts (1.5 x IQR), Pearson correlations, a simple
    quality score and a time-trend summary when a date + metric exists.
    """
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    total_cells = max(1, n_rows * n_cols)
    n_missing = int(df.isna().sum().sum())
    n_duplicates = int(df.duplicated().sum())

    columns: list[dict[str, Any]] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    parsed_dates: dict[str, pd.Series] = {}

    numeric_summary: dict[str, dict[str, float | int]] = {}
    categorical_summary: dict[str, dict[str, Any]] = {}
    datetime_summary: dict[str, dict[str, Any]] = {}
    outliers: dict[str, dict[str, float | int]] = {}

    for col in df.columns:
        name = str(col)
        series = df[col]
        missing = int(series.isna().sum())
        parsed = _try_parse_dates(name, series)

        if _is_numeric(series):
            kind = "numeric"
            numeric_cols.append(name)
        elif parsed is not None:
            kind = "datetime"
            datetime_cols.append(name)
            parsed_dates[name] = parsed
        elif pd.api.types.is_bool_dtype(series):
            kind = "boolean"
        else:
            unique_count = int(series.nunique(dropna=True))
            non_null_count = int(series.notna().sum())
            # Near-unique text columns are identifiers (IDs, names), not categories.
            looks_like_id = non_null_count > 0 and unique_count / non_null_count >= 0.9
            kind = "categorical" if unique_count <= MAX_CATEGORICAL_UNIQUE and not looks_like_id else "text"
            if kind == "categorical":
                categorical_cols.append(name)

        columns.append(
            {
                "name": name,
                "dtype": str(series.dtype),
                "kind": kind,
                "missing": missing,
                "missing_pct": round(100.0 * missing / n_rows, 2) if n_rows else 0.0,
                "unique": int(series.nunique(dropna=True)),
            }
        )

        if kind == "numeric":
            clean = pd.to_numeric(series, errors="coerce").dropna().astype(float)
            if len(clean):
                q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                out_count = int(((clean < lower) | (clean > upper)).sum()) if iqr > 0 else 0
                outliers[name] = {"count": out_count, "lower": round(lower, 3), "upper": round(upper, 3)}
                skew = float(clean.skew()) if len(clean) > 2 else 0.0
                numeric_summary[name] = {
                    "count": int(len(clean)),
                    "mean": round(float(clean.mean()), 3),
                    "median": round(float(clean.median()), 3),
                    "std": round(float(clean.std()) if len(clean) > 1 else 0.0, 3),
                    "min": round(float(clean.min()), 3),
                    "q1": round(q1, 3),
                    "q3": round(q3, 3),
                    "max": round(float(clean.max()), 3),
                    "skew": round(skew if np.isfinite(skew) else 0.0, 3),
                }

        elif kind == "categorical":
            counts = series.dropna().astype(str).value_counts().head(TOP_CATEGORIES)
            total = max(1, int(series.notna().sum()))
            categorical_summary[name] = {
                "top": [
                    {"value": str(value), "count": int(count), "pct": round(100.0 * int(count) / total, 1)}
                    for value, count in counts.items()
                ]
            }

        elif kind == "datetime":
            parsed_clean = parsed_dates[name].dropna()
            if len(parsed_clean):
                datetime_summary[name] = {
                    "min": parsed_clean.min().strftime("%Y-%m-%d"),
                    "max": parsed_clean.max().strftime("%Y-%m-%d"),
                    "span_days": int((parsed_clean.max() - parsed_clean.min()).days),
                }

    # Correlations between numeric columns.
    corr_matrix: dict[str, dict[str, float | None]] = {}
    corr_pairs: list[dict[str, Any]] = []
    if len(numeric_cols) >= 2:
        numeric_frame = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        corr_df = numeric_frame.corr()
        for a in numeric_cols:
            corr_matrix[a] = {
                b: (round(float(corr_df.loc[a, b]), 3) if pd.notna(corr_df.loc[a, b]) else None) for b in numeric_cols
            }
        for i, a in enumerate(numeric_cols):
            for b in numeric_cols[i + 1 :]:
                r = corr_df.loc[a, b]
                if pd.notna(r):
                    corr_pairs.append({"a": a, "b": b, "r": round(float(r), 3)})
        corr_pairs.sort(key=lambda pair: abs(pair["r"]), reverse=True)

    # Data-quality score (explainable, starts at 100).
    missing_pct = round(100.0 * n_missing / total_cells, 2)
    duplicate_pct = round(100.0 * n_duplicates / max(1, n_rows), 2)
    numeric_cells = sum(int(stats["count"]) for stats in numeric_summary.values())
    outlier_cells = sum(int(info["count"]) for info in outliers.values())
    outlier_pct = round(100.0 * outlier_cells / numeric_cells, 2) if numeric_cells else 0.0
    score = 100.0 - min(50.0, missing_pct * 2.0) - min(25.0, duplicate_pct * 2.5) - min(15.0, outlier_pct * 1.5)
    quality_score = int(max(0, min(100, round(score))))

    # Simple first-half vs second-half trend on the most likely metric.
    time_trend: dict[str, Any] | None = None
    if datetime_cols and numeric_summary:
        dcol = datetime_cols[0]
        mcol = _pick_metric(list(numeric_summary.keys()))
        tmp = pd.DataFrame({"d": parsed_dates[dcol], "v": pd.to_numeric(df[mcol], errors="coerce")}).dropna()
        if len(tmp) >= 10:
            tmp = tmp.sort_values("d")
            midpoint = tmp["d"].quantile(0.5)
            first = tmp.loc[tmp["d"] <= midpoint, "v"].mean()
            second = tmp.loc[tmp["d"] > midpoint, "v"].mean()
            if pd.notna(first) and pd.notna(second) and float(first) != 0.0:
                time_trend = {
                    "date_col": dcol,
                    "metric": mcol,
                    "first_half_mean": round(float(first), 2),
                    "second_half_mean": round(float(second), 2),
                    "change_pct": round(100.0 * (float(second) - float(first)) / abs(float(first)), 1),
                }

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_missing": n_missing,
        "missing_pct": missing_pct,
        "n_duplicates": n_duplicates,
        "duplicate_pct": duplicate_pct,
        "quality_score": quality_score,
        "columns": columns,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "datetime_summary": datetime_summary,
        "outliers": outliers,
        "correlations": corr_pairs[:10],
        "corr_matrix": corr_matrix,
        "time_trend": time_trend,
    }


# --------------------------------------------------------------------------- #
# Rule-based insights (local mode)
# --------------------------------------------------------------------------- #
def rule_based_insights(profile: dict[str, Any], limit: int = 6) -> list[dict[str, str]]:
    """Deterministic findings computed from the profile, no AI required."""
    out: list[dict[str, str]] = []
    columns = profile["columns"]

    missing_cols = sorted((c for c in columns if c["missing"] > 0), key=lambda c: c["missing_pct"], reverse=True)
    if missing_cols:
        worst = missing_cols[0]
        out.append(
            {
                "title": "Missing values to review",
                "detail": (
                    f"{len(missing_cols)} column(s) contain gaps; '{worst['name']}' is worst with "
                    f"{worst['missing_pct']}% missing ({worst['missing']} rows). Impute or drop before modelling."
                ),
                "severity": "high" if worst["missing_pct"] >= 20 else "medium",
            }
        )

    if profile["n_duplicates"] > 0:
        out.append(
            {
                "title": "Duplicate rows detected",
                "detail": (
                    f"{profile['n_duplicates']} duplicate row(s) ({profile['duplicate_pct']}% of rows). "
                    "Deduplicate so counts and averages are not inflated."
                ),
                "severity": "high" if profile["duplicate_pct"] > 5 else "medium",
            }
        )

    strong = [pair for pair in profile["correlations"] if abs(pair["r"]) >= 0.5]
    if strong:
        top = strong[0]
        direction = "positive" if top["r"] > 0 else "negative"
        strength = "Strong" if abs(top["r"]) >= 0.7 else "Moderate"
        out.append(
            {
                "title": f"{strength} {direction} relationship",
                "detail": (
                    f"'{top['a']}' and '{top['b']}' move together (r = {top['r']}). "
                    "Useful for feature selection; remember correlation is not causation."
                ),
                "severity": "good",
            }
        )

    outlier_cols = sorted(
        ((name, info) for name, info in profile["outliers"].items() if info["count"] > 0),
        key=lambda kv: kv[1]["count"],
        reverse=True,
    )
    if outlier_cols:
        name, info = outlier_cols[0]
        out.append(
            {
                "title": "Outliers found",
                "detail": (
                    f"'{name}' has {info['count']} outlier(s) outside [{info['lower']:.2f}, {info['upper']:.2f}] "
                    "(1.5 x IQR rule). Check whether they are real events or data-entry errors."
                ),
                "severity": "medium",
            }
        )

    skews = sorted(
        ((name, stats["skew"]) for name, stats in profile["numeric_summary"].items() if abs(stats["skew"]) >= 1.0),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    if skews:
        name, skew = skews[0]
        stats = profile["numeric_summary"][name]
        tail = "right" if skew > 0 else "left"
        out.append(
            {
                "title": f"'{name}' is {tail}-skewed",
                "detail": (
                    f"Skew {skew:.2f}: mean ({stats['mean']:.2f}) sits away from median ({stats['median']:.2f}). "
                    "Median or a log transform may describe typical values better."
                ),
                "severity": "low",
            }
        )

    dominant = []
    for name, summary in profile["categorical_summary"].items():
        if summary["top"] and summary["top"][0]["pct"] >= 50:
            dominant.append((name, summary["top"][0]))
    if dominant:
        dominant.sort(key=lambda kv: kv[1]["pct"], reverse=True)
        name, top_cat = dominant[0]
        out.append(
            {
                "title": "Dominant category",
                "detail": (
                    f"'{top_cat['value']}' makes up {top_cat['pct']}% of '{name}' ({top_cat['count']} rows). "
                    "Skewed groups like this can bias comparisons."
                ),
                "severity": "low",
            }
        )

    trend = profile.get("time_trend")
    if trend:
        direction = "up" if trend["change_pct"] > 0 else "down"
        out.append(
            {
                "title": f"'{trend['metric']}' trending {direction}",
                "detail": (
                    f"Average '{trend['metric']}' moved {trend['change_pct']:+.1f}% from the first to the second half "
                    f"of '{trend['date_col']}' ({trend['first_half_mean']} -> {trend['second_half_mean']})."
                ),
                "severity": "good" if trend["change_pct"] > 0 else "low",
            }
        )

    if not out:
        out.append(
            {
                "title": "Dataset looks clean",
                "detail": "No missing values, duplicates, outliers or strong skew were detected. Ready for analysis or modelling.",
                "severity": "good",
            }
        )

    order = {"high": 0, "medium": 1, "good": 2, "low": 3}
    out.sort(key=lambda item: order[item["severity"]])
    return out[:limit]


# --------------------------------------------------------------------------- #
# Question suggestions
# --------------------------------------------------------------------------- #
def suggested_questions(profile: dict[str, Any]) -> list[str]:
    """Starter questions tailored to the columns actually present."""
    questions: list[str] = []
    nums = list(profile["numeric_summary"].keys())
    cats = list(profile["categorical_summary"].keys())

    if nums and cats:
        questions.append(f"Which {cats[0]} has the highest average {nums[0]}?")
    if len(nums) >= 2 and profile["correlations"]:
        pair = profile["correlations"][0]
        questions.append(f"Is there a relationship between {pair['a']} and {pair['b']}?")
    missing = [c["name"] for c in profile["columns"] if c["missing"] > 0]
    if missing:
        questions.append(f"How should I handle the missing values in {missing[0]}?")
    trend = profile.get("time_trend")
    if trend:
        questions.append(f"What could explain the {trend['change_pct']:+.1f}% change in {trend['metric']} over time?")
    questions.append("Summarise the key findings for a non-technical stakeholder.")
    return questions[:5]


# --------------------------------------------------------------------------- #
# Compact context for the LLM
# --------------------------------------------------------------------------- #
def compact_context(df: pd.DataFrame, profile: dict[str, Any], max_chars: int = 7000) -> str:
    """A short text profile sent to DeepSeek instead of the raw dataset.

    Keeps token cost low and avoids sending the full file to an external API.
    """
    lines: list[str] = ["DATASET PROFILE"]
    lines.append(
        f"Rows: {profile['n_rows']} | Columns: {profile['n_cols']} | Missing cells: {profile['missing_pct']}% | "
        f"Duplicate rows: {profile['n_duplicates']} | Quality score: {profile['quality_score']}/100"
    )
    lines.append(
        "Columns: "
        + ", ".join(
            f"{c['name']} ({c['kind']}, {c['missing_pct']}% missing, {c['unique']} unique)" for c in profile["columns"]
        )
    )

    if profile["numeric_summary"]:
        lines.append("Numeric summary:")
        for name, stats in profile["numeric_summary"].items():
            lines.append(
                f"  - {name}: mean {stats['mean']:.2f}, median {stats['median']:.2f}, std {stats['std']:.2f}, "
                f"min {stats['min']:.2f}, max {stats['max']:.2f}, skew {stats['skew']:.2f}"
            )

    if profile["categorical_summary"]:
        lines.append("Top categories:")
        for name, summary in profile["categorical_summary"].items():
            tops = ", ".join(f"{t['value']} {t['pct']}%" for t in summary["top"][:5])
            lines.append(f"  - {name}: {tops}")

    if profile["correlations"]:
        lines.append(
            "Top correlations (Pearson r): "
            + "; ".join(f"{p['a']}~{p['b']}={p['r']}" for p in profile["correlations"][:5])
        )

    if profile["datetime_summary"]:
        for name, summary in profile["datetime_summary"].items():
            lines.append(f"Dates in {name}: {summary['min']} to {summary['max']} ({summary['span_days']} days)")

    trend = profile.get("time_trend")
    if trend:
        lines.append(
            f"Time trend: {trend['metric']} by {trend['date_col']} changed {trend['change_pct']}% "
            f"(first half mean {trend['first_half_mean']} -> second half {trend['second_half_mean']})"
        )

    outlier_bits = [f"{name}: {info['count']}" for name, info in profile["outliers"].items() if info["count"]]
    if outlier_bits:
        lines.append("Outliers (1.5 x IQR): " + ", ".join(outlier_bits))

    lines.append("")
    lines.append(f"Sample rows (first {SAMPLE_ROWS}):")
    lines.append(df.head(SAMPLE_ROWS).to_csv(index=False).strip())

    context = "\n".join(lines)
    if len(context) > max_chars:
        context = context[:max_chars] + "\n... (truncated)"
    return context


# --------------------------------------------------------------------------- #
# Local Q&A fallback (no API key)
# --------------------------------------------------------------------------- #
def local_answer(df: pd.DataFrame, profile: dict[str, Any], question: str) -> str:
    """Answer common questions deterministically when no DeepSeek key is set."""
    q = question.lower()
    nums = list(profile["numeric_summary"].keys())
    cats = list(profile["categorical_summary"].keys())
    mentioned_num = [c for c in nums if c.lower() in q]
    mentioned_cat = [c for c in cats if c.lower() in q]

    if any(word in q for word in ("column", "field", "schema", "variables")):
        return (
            f"This dataset has {profile['n_cols']} columns: "
            + ", ".join(f"{c['name']} ({c['kind']})" for c in profile["columns"])
            + "."
        )

    if "missing" in q or "null" in q:
        gaps = [c for c in profile["columns"] if c["missing"] > 0]
        if not gaps:
            return "No missing values found - every cell is populated."
        parts = [f"{c['name']}: {c['missing']} rows ({c['missing_pct']}%)" for c in gaps]
        return (
            "Columns with missing values - "
            + "; ".join(parts)
            + ". Numeric gaps can be filled with the median; categorical gaps with the mode or an 'Unknown' label."
        )

    if "duplicate" in q:
        n = profile["n_duplicates"]
        return f"{n} duplicate row(s) found." + (
            " Dropping them keeps counts and averages honest." if n else " No duplicates - good."
        )

    if any(word in q for word in ("correlat", "relationship", "relate", "related")):
        pairs = profile["correlations"][:3]
        if not pairs:
            return "Need at least two numeric columns to measure correlation."
        return "Strongest correlations (Pearson r, -1 to 1): " + "; ".join(
            f"{p['a']} and {p['b']}: r = {p['r']}" for p in pairs
        ) + "."

    if "outlier" in q:
        hits = [(name, info) for name, info in profile["outliers"].items() if info["count"] > 0]
        if not hits:
            return "No outliers detected with the 1.5 x IQR rule."
        return "Outliers by 1.5 x IQR rule - " + "; ".join(
            f"{name}: {info['count']} (outside {info['lower']:.2f} to {info['upper']:.2f})" for name, info in hits
        ) + "."

    trend = profile.get("time_trend")
    if "trend" in q or "over time" in q:
        if not trend:
            return "No date column paired with a numeric metric was found, so a trend cannot be computed."
        direction = "up" if trend["change_pct"] > 0 else "down"
        return (
            f"{trend['metric']} trended {direction} by {trend['change_pct']:+.1f}% over {trend['date_col']} "
            f"(first-half mean {trend['first_half_mean']} -> second-half mean {trend['second_half_mean']})."
        )

    if mentioned_num:
        name = mentioned_num[0]
        stats = profile["numeric_summary"][name]
        return (
            f"{name}: mean {stats['mean']:.2f}, median {stats['median']:.2f}, min {stats['min']:.2f}, "
            f"max {stats['max']:.2f}, std {stats['std']:.2f} (from {stats['count']} non-missing values)."
        )

    if mentioned_cat:
        name = mentioned_cat[0]
        tops = profile["categorical_summary"][name]["top"]
        return f"Top values of {name}: " + ", ".join(f"{t['value']} ({t['pct']}%)" for t in tops[:5]) + "."

    return (
        "Local mode could not match that question to a computed statistic. It handles: column list, missing values, "
        "duplicates, correlations, outliers, trends and stats for a named numeric or categorical column. "
        "Add a DeepSeek API key in the sidebar for free-form AI answers."
    )
