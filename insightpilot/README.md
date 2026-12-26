# InsightPilot — AI Data Analyst Dashboard

Upload any CSV and get an instant, interview-ready analysis: a full data profile, interactive
charts, rule-based highlights, and an AI analyst powered by **DeepSeek** that writes an executive
summary, findings and next steps — and answers follow-up questions about the data in plain English.

Built for a Data / AI-ML interview project: small enough to explain in 5 minutes, real enough to
show engineering judgment (graceful fallbacks, error handling, tests, cost-aware LLM design).

---

## Features

| Area | What it does |
| --- | --- |
| **Automatic profiling** | Schema + inferred column kinds (numeric, categorical, datetime, ID/text), missing values, duplicates, numeric summary (mean, median, std, quartiles, skew), top categories, outliers (1.5 × IQR), Pearson correlations, first-half vs second-half time trend, and an explainable 0–100 quality score. |
| **Auto charts** | A gallery of Plotly charts picked for the dataset: missing-values bar, trend line, category bar, histograms, scatter with a fitted trend line, correlation heatmap, box plot. Plus a "build your own chart" picker. |
| **AI insights (DeepSeek)** | Sends a compact text profile (≈2k tokens, not the raw file) to DeepSeek and asks for structured JSON: summary, 3–6 findings with severity, 3 next steps. |
| **Ask your data** | Chat about the dataset. With a DeepSeek key: grounded, free-form answers. Without a key: a deterministic local answerer for common questions (missing values, duplicates, correlations, outliers, trends, column stats). |
| **Local-first fallback** | Every core feature (profile, charts, rule-based highlights, basic Q&A) runs without any API key or network. AI is additive, never a single point of failure — the demo works even if the interview Wi-Fi does not. |
| **Two demo datasets** | `data/ecommerce_sales.csv` and `data/student_performance.csv`, generated with deliberate messiness (missing values, duplicates, outliers, strong correlation, trend). |

---

## Quickstart (Windows)

1. **Install** (only once):

   ```bat
   python -m pip install -r requirements.txt
   ```

2. **Run** — double-click `run.bat`, or:

   ```bat
   python -m streamlit run app.py
   ```

   The app opens at `http://localhost:8501`.

3. **Optional — turn on AI:** create a DeepSeek API key at
   [platform.deepseek.com](https://platform.deepseek.com) → **API keys**, then either paste it in
   the sidebar each session or save it once:

   ```bat
   copy .env.example .env
   ```

   and edit `.env` to set `DEEPSEEK_API_KEY=sk-...`. Never commit `.env` (it is in `.gitignore`).

Run the tests:

```bat
python -m unittest discover -s tests -t . -v
```

---

## Using the DeepSeek model (what the app does)

DeepSeek exposes an **OpenAI-compatible REST API**, so no vendor SDK is needed — the app talks to
it with plain `requests` (`core/llm.py`):

```python
import requests

response = requests.post(
    "https://api.deepseek.com/chat/completions",
    headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
    json={
        "model": "deepseek-flash",                    # or "deepseek-v4-pro"
        "messages": [
            {"role": "system", "content": "You are a senior data analyst..."},
            {"role": "user", "content": compact_profile},
        ],
        "response_format": {"type": "json_object"},   # structured insights
        "temperature": 0.2,
        "max_tokens": 1600,
        "stream": False,
    },
    timeout=90,
)
content = response.json()["choices"][0]["message"]["content"]
```

Two model choices are offered in the sidebar:

- **`deepseek-flash`** (default) — fast and inexpensive, great for summaries and Q&A.
- **`deepseek-v4-pro`** — stronger reasoning for harder analytical questions.

**Cost control:** the app never sends the raw CSV. It sends a compact profile (schema, stats, top
categories, correlations, 5 sample rows, hard cap 7,000 characters) — roughly 1–2k input tokens.
At DeepSeek's published rates (December 2026: `deepseek-flash` $0.15–$0.30 per 1M cache-miss input
tokens and $0.60–$1.20 per 1M output tokens, peak/off-peak; check
[api-docs.deepseek.com](https://api-docs.deepseek.com/quick_start/pricing) for current prices),
one insight generation costs well under a tenth of a cent.

**Key safety:** the pasted key lives only in Streamlit session state, is sent only to
`https://api.deepseek.com` as a Bearer token, is never written to disk, logged, or rendered. In
the chat tab, if an API call fails the app falls back to the local answerer. Model output is
treated as untrusted text: HTML is escaped before rendering and JSON parsing is strict and
lenient at once (tolerates code fences and stray prose, then normalises the schema).

---

## Architecture

```mermaid
flowchart LR
    A[CSV upload / demo data] --> B[core.analysis.load_csv]
    B --> C[profile_dataframe]
    C --> D[Rule-based insights]
    C --> E[compact_context]
    C --> F[core.charts auto_charts]
    E --> G[core.llm DeepSeekClient]
    G --> H[(api.deepseek.com<br/>chat/completions)]
    H --> I[extract_json + normalise]
    C --> J[local_answer fallback]
    D --> K[Streamlit UI app.py]
    F --> K
    I --> K
    J --> K
```

**Request flow:** `app.py` → `core.analysis` (pure pandas/numpy, no Streamlit imports, unit-tested)
→ `core.charts` (Plotly figure builders) → `core.llm` (transport, prompts, JSON normalisation).
Streamlit glue stays in `app.py`; everything testable is plain Python modules.

```
insightpilot/
├── app.py                     # Streamlit UI (tabs: Overview, Charts, AI Insights, Ask your data, Preview)
├── core/
│   ├── analysis.py            # load_csv, profile_dataframe, rule_based_insights, local_answer, compact_context
│   ├── charts.py              # Plotly figure builders + auto chart gallery
│   └── llm.py                 # DeepSeekClient (requests), prompts, extract_json, generate_insights, answer_question
├── data/
│   ├── ecommerce_sales.csv    # demo dataset 1 (generated, deliberately messy)
│   └── student_performance.csv# demo dataset 2
├── scripts/generate_sample_data.py   # deterministic synthetic data generator (seeded)
├── tests/                     # 37 unittest tests: analysis, charts, llm (mocked transport), app smoke (AppTest)
├── .env.example               # copy to .env and add DEEPSEEK_API_KEY
├── requirements.txt
├── run.bat                    # one-click Windows launcher
└── README.md
```

---

## Design decisions and trade-offs (good interview talking points)

1. **No key, no problem — local mode first.** Rule-based insights and a deterministic Q&A fallback
   mean the product degrades gracefully instead of showing an error screen. The AI button is
   disabled (not hidden) without a key, so users understand what they are missing.
2. **Send a profile, not the file.** Cheaper tokens, smaller privacy surface, less truncation risk,
   and better answers (the model sees aggregates rather than noise).
3. **Structured output with lenient parsing.** `response_format: json_object` plus a regex/brace
   fallback (`extract_json`) and schema normalisation (`_normalize_insights`) so a slightly
   misbehaving model cannot crash the UI.
4. **Errors are a feature.** `LLMError` maps HTTP 401/402/429/5xx, timeouts and connection
   failures to readable, actionable messages (tested with a fake session — no network in tests).
5. **Plain `requests` over a vendor SDK.** One less dependency, and the exact HTTP contract is
   visible in the code — easy to explain and to swap to any OpenAI-compatible provider.
6. **Pure functions in `core/`.** `analysis.py` and `charts.py` import no Streamlit, so they are
   unit-tested directly; `app.py` is verified headlessly with `streamlit.testing.v1.AppTest`.
7. **Explainable quality score.** Starts at 100 and subtracts capped penalties for missing cells
   (2×, cap 50), duplicate rows (2.5×, cap 25) and outlier share of numeric cells (1.5×, cap 15).
   Simple on purpose — anyone can verify it by hand.
8. **Identifier detection.** A text column is "categorical" only if it has ≤ 50 distinct values
   and is not ≥ 90% unique; near-unique text (IDs, names) is labelled "text" and kept out of
   category charts.

**Known limitations / next steps:** CSV only (Excel needs `openpyxl`); the LLM sees aggregates
and 5 sample rows, so exact row-level lookups are answered approximately; no persistence/auth;
suggested charts are heuristic; local Q&A is keyword-based by design. Natural next steps: an
optional "model writes pandas code, sandbox executes it" mode, result caching per dataset hash,
file export of the report as PDF, and a small FastAPI backend with the key kept server-side.

---

## A 2-minute demo script for the interview

1. **Open the app** (E-commerce demo loads): point out the KPI row — 242 rows, 11 columns,
   missing cells, 2 duplicate rows, quality score.
2. **Overview tab:** schema table with inferred kinds, numeric summary, top categories, missing
   chart. Mention the ID-vs-category heuristic on `order_id`.
3. **Charts tab:** trend line shows the festive-season lift; the scatter + fitted line shows the
   strong `revenue ↔ unit_price` relationship; correlation heatmap. Build one custom chart live.
4. **AI Insights tab:** click **Generate with DeepSeek**. Show the JSON-bounded prompt design in
   the code, then the summary/findings/next steps cards. Expand "Rule-based highlights" to show
   what runs with zero AI.
5. **Ask your data tab:** ask "Which product_category has the highest average revenue?" — or
   "What is the average revenue?" with the key removed to show local mode.
6. **Switch to Student performance demo:** study_hours ↔ final_score correlation ≈ 0.8.

Likely questions and short answers:

- *Why Streamlit?* Fastest path from pandas to an interactive app; fine for prototypes and data
  dashboards. For production I would split into a FastAPI backend + React frontend so the API key
  stays server-side.
- *How do you stop hallucinations?* Ground the model in computed statistics, tell it to use only
  that profile, request JSON, and fall back to deterministic answers on failure.
- *What would you improve at scale?* Chunked profiling / sampling for huge files, notebook-style
  DuckDB queries, streaming responses, caching by dataset hash, and evaluation of insight quality.
- *How did you test it?* 37 unittest tests: profiling maths on a synthetic frame, chart builders,
  LLM client against a fake HTTP session (401/402/timeout/empty/garbage JSON), and full-app smoke
  tests via Streamlit's AppTest, including the chat fallback.
