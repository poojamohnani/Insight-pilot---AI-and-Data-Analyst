"""DeepSeek client (OpenAI-compatible REST API) and prompt helpers.

Uses plain ``requests`` instead of a vendor SDK so there is one less dependency
to install, and wraps every failure mode in a user-presentable ``LLMError``.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
AVAILABLE_MODELS = ["deepseek-flash", "deepseek-v4-pro"]
DEFAULT_TIMEOUT = 90


class LLMError(RuntimeError):
    """A user-presentable error from the DeepSeek API layer."""


def load_dotenv(path: str = ".env") -> dict[str, str]:
    """Minimal .env reader: KEY=VALUE lines. Never overrides existing env vars."""
    values: dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key:
                    values[key] = value
                    os.environ.setdefault(key, value)
    except FileNotFoundError:
        pass
    return values


class DeepSeekClient:
    """Thin wrapper over the DeepSeek chat-completions endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEEPSEEK_BASE_URL,
        timeout: int = DEFAULT_TIMEOUT,
        session: Any | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEEPSEEK_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 1500,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request and return the assistant text."""
        if not self.configured:
            raise LLMError("No DeepSeek API key set. Add DEEPSEEK_API_KEY to .env or paste a key in the sidebar.")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        try:
            response = self.session.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout
            )
        except requests.exceptions.Timeout as exc:
            raise LLMError("DeepSeek timed out. Try again, or ask a shorter question.") from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMError("Could not reach the DeepSeek API. Check your internet connection.") from exc
        except requests.exceptions.RequestException as exc:
            raise LLMError(f"DeepSeek request failed: {exc}") from exc

        if response.status_code >= 400:
            raise LLMError(self._error_message(response))

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("DeepSeek returned an unexpected response format.") from exc

        if not content or not str(content).strip():
            raise LLMError("DeepSeek returned an empty answer. Try again.")
        return str(content)

    @staticmethod
    def _error_message(response: Any) -> str:
        detail = ""
        try:
            body = response.json()
            error = body.get("error")
            detail = str((error.get("message") if isinstance(error, dict) else error) or body.get("message") or "")
        except ValueError:
            detail = (getattr(response, "text", "") or "")[:200]

        hints = {
            401: "DeepSeek rejected the API key (401). Check DEEPSEEK_API_KEY.",
            402: "DeepSeek reports insufficient account balance (402). Top up at platform.deepseek.com.",
            429: "DeepSeek rate limit hit (429). Wait a moment and retry.",
            500: "DeepSeek had a server error (500). Retry shortly.",
            503: "DeepSeek is overloaded right now (503). Retry shortly.",
        }
        base = hints.get(response.status_code, f"DeepSeek API error ({response.status_code}).")
        return f"{base} {detail}".strip()


# --------------------------------------------------------------------------- #
# Lenient JSON parsing (models sometimes wrap JSON in prose or code fences)
# --------------------------------------------------------------------------- #
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating fences and surrounding text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty model output.")
    stripped = text.strip()
    candidates: list[str] = [stripped]
    candidates.extend(match.group(1).strip() for match in _FENCE_RE.finditer(stripped))
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = stripped.find(opener), stripped.rfind(closer)
        if start != -1 and end > start:
            candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    raise ValueError("Could not find valid JSON in the model output.")


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
INSIGHT_SYSTEM_PROMPT = """You are a senior data analyst presenting to a business audience.
You receive a compact profile of a dataset (schema, statistics, correlations, sample rows).
Use ONLY facts in the profile; never invent numbers, columns or rows.
Reply with a single JSON object and nothing else, using this exact shape:
{
  "summary": string,
  "insights": [ {"title": string, "detail": string, "severity": "high" | "medium" | "low" | "good"} ],
  "next_steps": [string]
}
Rules: summary is 2-3 sentences on what the dataset is and the headline finding.
Give 3 to 6 insights, most important first; each detail quotes a real number from the profile and is at most 35 words.
Give exactly 3 concrete, actionable next steps."""

QA_SYSTEM_PROMPT = """You are InsightPilot, a careful data analyst answering questions about one dataset.
You only receive a compact profile and a few sample rows of the dataset, so:
- Answer from the profile and sample rows, and quote the numbers you use.
- If the profile lacks enough detail for an exact answer, say what it does tell you and which column or chart would answer the rest.
- Keep answers short (2-5 sentences), in plain language, without markdown tables.
- Never invent values, rows or columns."""


def _normalize_insights(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise LLMError("DeepSeek returned JSON in an unexpected shape. Click Generate again.")

    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = "AI summary unavailable."

    insights_out: list[dict[str, str]] = []
    raw_insights = data.get("insights")
    if isinstance(raw_insights, list):
        for item in raw_insights[:8]:
            if isinstance(item, str):
                item = {"title": "Insight", "detail": item}
            if not isinstance(item, dict):
                continue
            detail = str(item.get("detail") or "").strip()
            if not detail:
                continue
            title = str(item.get("title") or "Insight").strip()[:80] or "Insight"
            severity = str(item.get("severity") or "low").lower().strip()
            if severity not in {"high", "medium", "low", "good"}:
                severity = "low"
            insights_out.append({"title": title, "detail": detail[:400], "severity": severity})

    raw_steps = data.get("next_steps")
    steps = [str(step).strip()[:200] for step in raw_steps if str(step).strip()][:5] if isinstance(raw_steps, list) else []

    return {"summary": summary.strip(), "insights": insights_out, "next_steps": steps}


def generate_insights(client: DeepSeekClient, context: str) -> dict[str, Any]:
    """Ask DeepSeek for a JSON summary, findings and next steps from a profile."""
    raw = client.chat(
        [{"role": "system", "content": INSIGHT_SYSTEM_PROMPT}, {"role": "user", "content": context}],
        temperature=0.2,
        max_tokens=1600,
        json_mode=True,
    )
    try:
        data = extract_json(raw)
    except ValueError as exc:
        raise LLMError("DeepSeek's reply was not valid JSON. Click Generate again.") from exc
    return _normalize_insights(data)


def answer_question(
    client: DeepSeekClient, context: str, history: list[dict[str, str]] | None, question: str
) -> str:
    """Answer a follow-up question with the dataset profile as system context."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": QA_SYSTEM_PROMPT + "\n\nDATASET CONTEXT:\n" + context}
    ]
    for turn in (history or [])[-6:]:
        role, content = turn.get("role"), turn.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)[:2000]})
    messages.append({"role": "user", "content": question})
    return client.chat(messages, temperature=0.3, max_tokens=700).strip()
