"""InsightPilot - AI-powered data profiling, charts and DeepSeek insights.

Run with:  python -m streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from core import analysis, charts, llm

ROOT = Path(__file__).resolve().parent
DEMO_DATASETS = {
    "E-commerce sales (demo)": ROOT / "data" / "ecommerce_sales.csv",
    "Student performance (demo)": ROOT / "data" / "student_performance.csv",
}
UPLOAD_OPTION = "Upload your own CSV"
SEVERITY_META = {
    "high": ("Needs attention", "#DC2626", "#FEF2F2"),
    "medium": ("Worth a look", "#D97706", "#FFFBEB"),
    "low": ("Minor note", "#2563EB", "#EFF6FF"),
    "good": ("Good sign", "#059669", "#ECFDF5"),
}

st.set_page_config(
    page_title="InsightPilot · AI Data Analyst",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

llm.load_dotenv(str(ROOT / ".env"))

CUSTOM_CSS = """
<style>
.hero {
  padding: 1.4rem 1.6rem 1.3rem;
  border-radius: 18px;
  background: linear-gradient(120deg, #1E1B4B 0%, #4338CA 52%, #0EA5E9 100%);
  color: #fff;
  margin: 0.2rem 0 1.1rem;
  box-shadow: 0 10px 30px rgba(67, 56, 202, 0.22);
}
.hero-badge {
  display: inline-block; font-size: 0.68rem; letter-spacing: 0.14em; font-weight: 700;
  padding: 0.22rem 0.6rem; border-radius: 999px; background: rgba(255,255,255,0.16); margin-bottom: 0.55rem;
}
.hero h1 { margin: 0 0 0.35rem; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; color: #fff; }
.hero p { margin: 0; max-width: 780px; opacity: 0.92; font-size: 1rem; }
.insight-card {
  border-left: 4px solid #2563EB; border-radius: 12px; padding: 0.8rem 1rem; margin-bottom: 0.65rem;
  border-top: 1px solid rgba(15,23,42,0.05); border-right: 1px solid rgba(15,23,42,0.05);
  border-bottom: 1px solid rgba(15,23,42,0.05);
}
.insight-head { display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.3rem; flex-wrap: wrap; }
.insight-tag {
  font-size: 0.66rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
  border: 1px solid; border-radius: 999px; padding: 0.08rem 0.5rem; white-space: nowrap;
}
.insight-title { font-weight: 700; font-size: 0.98rem; color: #111827; }
.insight-detail { color: #374151; font-size: 0.92rem; line-height: 1.5; }
div[data-testid="stMetric"] {
  background: #fff; border: 1px solid #E5E7EB; border-radius: 14px; padding: 0.8rem 1rem;
  box-shadow: 0 1px 2px rgba(15,23,42,0.04);
}
div[data-testid="stMetricValue"] { font-weight: 800; color: #1E1B4B; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached data helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_demo(path_str: str) -> pd.DataFrame:
    return analysis.load_csv(path_str)


@st.cache_data(show_spinner=False)
def read_upload(data: bytes, digest: str) -> pd.DataFrame:
    return analysis.load_csv(data)


@st.cache_data(show_spinner="Profiling dataset…")
def analyze(df: pd.DataFrame) -> dict:
    return analysis.profile_dataframe(df)


def render_insight_cards(items: list[dict]) -> None:
    for item in items:
        label, color, background = SEVERITY_META.get(str(item.get("severity", "low")), SEVERITY_META["low"])
        title = html.escape(str(item.get("title", "")))
        detail = html.escape(str(item.get("detail", "")))
        st.markdown(
            f'<div class="insight-card" style="border-left-color:{color};background:{background}">'
            f'<div class="insight-head"><span class="insight-tag" style="color:{color};border-color:{color}">'
            f'{label}</span><span class="insight-title">{title}</span></div>'
            f'<div class="insight-detail">{detail}</div></div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Sidebar: dataset + DeepSeek settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### InsightPilot")
    st.caption("Data profiling, charts and an AI analyst in one dashboard.")
    source = st.radio("Dataset", [*DEMO_DATASETS.keys(), UPLOAD_OPTION], index=0)
    uploaded = None
    if source == UPLOAD_OPTION:
        uploaded = st.file_uploader("CSV file", type=["csv"], help="UTF-8 or Latin-1 encoded .csv, up to 50 MB.")

    st.divider()
    st.markdown("### DeepSeek AI")
    env_key = os.environ.get("DEEPSEEK_API_KEY", "")
    api_key = st.text_input(
        "API key (optional)",
        value=env_key,
        type="password",
        placeholder="sk-…",
        help="Sent only to the DeepSeek API as a Bearer token. Create one at platform.deepseek.com → API keys.",
    )
    env_model = os.environ.get("DEEPSEEK_MODEL", llm.DEFAULT_MODEL)
    model_index = llm.AVAILABLE_MODELS.index(env_model) if env_model in llm.AVAILABLE_MODELS else 0
    model = st.selectbox(
        "Model",
        llm.AVAILABLE_MODELS,
        index=model_index,
        help="deepseek-flash is fast and inexpensive; deepseek-v4-pro is stronger on hard reasoning.",
    )
    base_url = os.environ.get("DEEPSEEK_BASE_URL", llm.DEEPSEEK_BASE_URL)
    if api_key.strip():
        st.success("AI mode on - DeepSeek will analyse and answer questions.")
    else:
        st.info("Local mode - profile, charts and rule-based insights work without a key. Add a key for AI insights and chat.")
    with st.expander("How is my key handled?"):
        st.write(
            "The key lives only in this session, is sent only to the DeepSeek API as a Bearer token, and is never "
            "written to disk or displayed. For convenience, put it in a local `.env` file (see `.env.example`) "
            "instead of typing it every time."
        )

client = llm.DeepSeekClient(api_key=api_key, model=model, base_url=base_url)


# --------------------------------------------------------------------------- #
# Load the selected dataset
# --------------------------------------------------------------------------- #
df: pd.DataFrame | None = None
dataset_key: str | None = None
load_error: str | None = None

if source == UPLOAD_OPTION:
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        dataset_key = hashlib.md5(raw_bytes).hexdigest()
        try:
            df = read_upload(raw_bytes, dataset_key)
        except Exception as exc:  # noqa: BLE001 - surface any parse error to the user
            load_error = f"Could not read that CSV: {exc}"
else:
    path = DEMO_DATASETS[source]
    dataset_key = path.name
    try:
        df = read_demo(str(path))
    except Exception as exc:  # noqa: BLE001
        load_error = f"Demo data missing or unreadable: {exc}"

if df is not None and (df.empty or df.shape[1] == 0):
    load_error = "That CSV has no rows or no columns to analyse."
    df = None


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="hero">
  <div class="hero-badge">DATA · ANALYTICS · AI</div>
  <h1>InsightPilot</h1>
  <p>Drop in any CSV and get an instant profile, interactive charts and an AI analyst powered by DeepSeek - all in one dashboard.</p>
</div>
""",
    unsafe_allow_html=True,
)

if load_error:
    st.error(load_error)

if df is None:
    st.markdown("#### Get started in 3 steps")
    step1, step2, step3 = st.columns(3)
    step1.markdown("**1 · Pick a dataset**\n\nChoose one of the two built-in demos, or upload your own CSV, from the sidebar.")
    step2.markdown("**2 · Explore the profile**\n\nOverview and Charts update automatically: schema, missing values, correlations and trends.")
    step3.markdown("**3 · Bring in DeepSeek**\n\nAdd a DeepSeek API key to generate AI insights and ask questions in plain English.")
    st.stop()


# --------------------------------------------------------------------------- #
# Profile + per-dataset session state
# --------------------------------------------------------------------------- #
profile = analyze(df)
context = analysis.compact_context(df, profile)

if st.session_state.get("active_dataset") != dataset_key:
    st.session_state.active_dataset = dataset_key
    st.session_state.ai_results = {}
    st.session_state.ai_error = None
    st.session_state.chat_history = []
st.session_state.setdefault("ai_results", {})
st.session_state.setdefault("chat_history", [])


# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Rows", f"{profile['n_rows']:,}")
k2.metric("Columns", f"{profile['n_cols']}")
k3.metric("Missing cells", f"{profile['missing_pct']}%")
k4.metric("Duplicate rows", f"{profile['n_duplicates']}")
k5.metric("Quality score", f"{profile['quality_score']}/100")

tab_overview, tab_charts, tab_ai, tab_chat, tab_data = st.tabs(
    ["Overview", "Charts", "AI Insights", "Ask your data", "Data preview"]
)


# --------------------------------------------------------------------------- #
# Tab 1: Overview
# --------------------------------------------------------------------------- #
with tab_overview:
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Schema")
        schema_df = pd.DataFrame(
            [
                {
                    "Column": c["name"],
                    "Type": c["kind"],
                    "Missing": c["missing"],
                    "Missing %": c["missing_pct"],
                    "Unique": c["unique"],
                }
                for c in profile["columns"]
            ]
        )
        st.dataframe(schema_df, hide_index=True, width="stretch", height=min(420, 42 + 35 * len(schema_df)))
    with right:
        st.markdown("#### Numeric summary")
        if profile["numeric_summary"]:
            stats_df = pd.DataFrame(
                {
                    name: {
                        "Mean": round(s["mean"], 2),
                        "Median": round(s["median"], 2),
                        "Std": round(s["std"], 2),
                        "Min": round(s["min"], 2),
                        "Max": round(s["max"], 2),
                        "Skew": round(s["skew"], 2),
                    }
                    for name, s in profile["numeric_summary"].items()
                }
            ).T
            stats_df.index.name = "Column"
            st.dataframe(stats_df, width="stretch", height=min(420, 42 + 35 * (len(stats_df) + 1)))
        else:
            st.caption("No numeric columns in this dataset.")

    if profile["categorical_summary"]:
        st.markdown("#### Top categories")
        cat_rows = []
        for col_name, summary in profile["categorical_summary"].items():
            for top in summary["top"][:5]:
                cat_rows.append(
                    {"Column": col_name, "Value": top["value"], "Rows": top["count"], "Share %": top["pct"]}
                )
        st.dataframe(pd.DataFrame(cat_rows), hide_index=True, width="stretch")

    if any(c["missing"] > 0 for c in profile["columns"]):
        st.plotly_chart(
            charts.missing_chart(profile),
            width="stretch",
            config={"displayModeBar": False},
            key="overview_missing_chart",
        )
    else:
        st.success("No missing values in this dataset.")


# --------------------------------------------------------------------------- #
# Tab 2: Charts
# --------------------------------------------------------------------------- #
with tab_charts:
    st.markdown("#### Auto-generated charts")
    gallery = charts.auto_charts(df, profile)
    for start in range(0, len(gallery), 2):
        gallery_cols = st.columns(2)
        for offset, (col_slot, (_, figure)) in enumerate(zip(gallery_cols, gallery[start : start + 2])):
            col_slot.plotly_chart(
                figure, width="stretch", config={"displayModeBar": False}, key=f"auto_chart_{start + offset}"
            )

    st.markdown("#### Build your own chart")
    chart_type = st.selectbox(
        "Chart type",
        ["Histogram", "Bar chart (counts)", "Scatter plot", "Box plot by category", "Line over time"],
        key="custom_type",
    )
    nums = list(profile["numeric_summary"].keys())
    cats = list(profile["categorical_summary"].keys())
    date_cols = list(profile["datetime_summary"].keys())
    custom_fig = None

    if chart_type == "Histogram":
        if nums:
            custom_col = st.selectbox("Column", nums, key="hist_col")
            custom_fig = charts.histogram(df, custom_col)
        else:
            st.caption("Needs a numeric column.")
    elif chart_type == "Bar chart (counts)":
        if cats:
            custom_col = st.selectbox("Category column", cats, key="bar_col")
            custom_fig = charts.category_bar(df, custom_col)
        else:
            st.caption("Needs a categorical column.")
    elif chart_type == "Scatter plot":
        if len(nums) >= 2:
            sc_x_col, sc_y_col = st.columns(2)
            x_col = sc_x_col.selectbox("X axis", nums, key="sc_x")
            y_col = sc_y_col.selectbox("Y axis", nums, index=1, key="sc_y")
            if x_col == y_col:
                st.warning("Pick two different columns to compare.")
            else:
                custom_fig = charts.scatter_plot(df, x_col, y_col)
        else:
            st.caption("Needs at least two numeric columns.")
    elif chart_type == "Box plot by category":
        if nums and cats:
            box_c1, box_c2 = st.columns(2)
            num_col = box_c1.selectbox("Numeric column", nums, key="box_num")
            cat_col = box_c2.selectbox("Category", cats, key="box_cat")
            custom_fig = charts.box_by_category(df, cat_col, num_col)
        else:
            st.caption("Needs one numeric and one categorical column.")
    elif chart_type == "Line over time":
        if date_cols and nums:
            line_c1, line_c2 = st.columns(2)
            date_col = line_c1.selectbox("Date column", date_cols, key="line_date")
            metric_col = line_c2.selectbox("Metric", nums, key="line_num")
            agg_label = st.radio("Aggregate per month", ["Mean", "Sum"], horizontal=True, key="line_agg")
            custom_fig = charts.line_over_time(df[date_col], df[metric_col], metric_col, agg=agg_label.lower())
            if custom_fig is None:
                st.caption("Could not parse dates in that column.")
        else:
            st.caption("Needs a date column and a numeric column.")

    if custom_fig is not None:
        st.plotly_chart(custom_fig, width="stretch", config={"displayModeBar": False}, key="custom_chart")


# --------------------------------------------------------------------------- #
# Tab 3: AI insights
# --------------------------------------------------------------------------- #
with tab_ai:
    cache_key = f"{dataset_key}:{model}"
    results = st.session_state.ai_results

    head_left, head_right = st.columns([3, 1])
    head_left.markdown("#### AI insights")
    head_left.caption(
        "DeepSeek reads the compact dataset profile (not the raw file) and returns a summary, findings and next steps."
    )
    generate_clicked = head_right.button(
        "Generate with DeepSeek", type="primary", width="stretch", disabled=not client.configured
    )
    if not client.configured:
        st.info(
            "Running in local mode. Paste a DeepSeek API key in the sidebar to unlock AI insights - "
            "the rule-based highlights below already work."
        )
    if generate_clicked:
        with st.spinner(f"Asking {model}…"):
            try:
                results[cache_key] = llm.generate_insights(client, context)
                st.session_state.ai_error = None
            except llm.LLMError as exc:
                st.session_state.ai_error = str(exc)

    ai_result = results.get(cache_key)
    if st.session_state.get("ai_error") and ai_result is None:
        st.error(st.session_state.ai_error)

    if ai_result:
        render_insight_cards([{"title": "Executive summary", "detail": ai_result["summary"], "severity": "good"}])
        render_insight_cards(ai_result["insights"])
        if ai_result["next_steps"]:
            st.markdown("**Recommended next steps**")
            for step in ai_result["next_steps"]:
                st.markdown(f"- {step}")

    with st.expander("Rule-based highlights (computed locally, no AI needed)", expanded=ai_result is None):
        render_insight_cards(analysis.rule_based_insights(profile))


# --------------------------------------------------------------------------- #
# Tab 4: Ask your data
# --------------------------------------------------------------------------- #
with tab_chat:
    st.markdown("#### Ask your data")
    st.caption(
        "With a DeepSeek key, answers are free-form AI grounded in the dataset profile. Without one, InsightPilot "
        "answers common questions locally."
    )
    history = st.session_state.chat_history
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    if not history:
        st.markdown("**Try one of these:**")
        starters = analysis.suggested_questions(profile)[:4]
        starter_cols = st.columns(2)
        for index, question in enumerate(starters):
            starter_cols[index % 2].caption(f"• {question}")

    prompt = st.chat_input("Ask a question about this dataset…")
    if prompt and prompt.strip():
        question = prompt.strip()
        history.append({"role": "user", "content": question})
        prior_turns = history[:-1]
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                if client.configured:
                    try:
                        answer = llm.answer_question(client, context, prior_turns, question)
                    except llm.LLMError as exc:
                        answer = f"AI request failed: {exc}\n\nLocal answer: {analysis.local_answer(df, profile, question)}"
                else:
                    answer = analysis.local_answer(df, profile, question)
            st.markdown(answer)
        history.append({"role": "assistant", "content": answer})


# --------------------------------------------------------------------------- #
# Tab 5: Data preview
# --------------------------------------------------------------------------- #
with tab_data:
    st.markdown("#### Data preview")
    st.caption(f"Showing the first {min(len(df), 200):,} of {len(df):,} rows.")
    st.dataframe(df.head(200), width="stretch", height=420)
    st.download_button(
        "Download preview as CSV",
        data=df.head(200).to_csv(index=False).encode("utf-8"),
        file_name="insightpilot_preview.csv",
        mime="text/csv",
    )
