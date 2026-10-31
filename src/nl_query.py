"""Natural-language questions -> a fixed JSON command, via a free online LLM.

The model is used ONLY as a translator.  It must answer with one small JSON object
choosing one of a fixed list of actions; the graph engine then computes the answer
from the data.  The model therefore cannot invent facts, and dataset names it
returns are checked against the graph by fuzzy matching.

Any OpenAI-compatible chat endpoint works (Groq, Google Gemini, OpenRouter,
Mistral, ...).  If no key is configured, or the service fails or is rate
limited, the offline rule-based parser (``rules_parse``) is used instead.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from src import graph_engine as ge
from src.graph_builder import normalize_text

LLM_ACTIONS = ("profile", "recommend", "path", "compare", "bridges", "field", "search")

PRESETS: dict[str, dict[str, str]] = {
    "Groq (free, no card)": {"base_url": "https://api.groq.com/openai/v1",
                             "model": "openai/gpt-oss-20b"},
    "Google Gemini (free)": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                             "model": "gemini-2.5-flash"},
    "OpenRouter (free models)": {"base_url": "https://openrouter.ai/api/v1",
                                 "model": "meta-llama/llama-3.3-70b-instruct:free"},
    "Mistral (free plan)": {"base_url": "https://api.mistral.ai/v1",
                            "model": "mistral-small-latest"},
    "Custom": {"base_url": "", "model": ""},
}


class LLMError(Exception):
    """The online model could not be used (the caller falls back to offline rules)."""


@dataclass
class LLMSettings:
    base_url: str = ""
    api_key: str = ""
    model: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)


def load_settings(path: Path) -> LLMSettings:
    """Settings from the JSON file, falling back to environment variables."""
    data: dict[str, Any] = {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    s = LLMSettings(str(data.get("base_url") or os.environ.get("LLM_BASE_URL", "")),
                    str(data.get("api_key") or os.environ.get("LLM_API_KEY", "")),
                    str(data.get("model") or os.environ.get("LLM_MODEL", "")))
    if not s.api_key and os.environ.get("GROQ_API_KEY"):      # convenience
        g = PRESETS["Groq (free, no card)"]
        s = LLMSettings(s.base_url or g["base_url"], os.environ["GROQ_API_KEY"],
                        s.model or g["model"])
    return s


def save_settings(path: Path, s: LLMSettings) -> None:
    path.write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Online model
# --------------------------------------------------------------------------- #
def build_system_prompt(field_labels: list[str]) -> str:
    return (
        "You translate a user's question about a knowledge graph of research datasets "
        "(datasets, the papers that cite them, and fields of study) into ONE JSON object. "
        "Reply with the JSON object only, no other text.\n"
        'Schema: {"action": "profile|recommend|path|compare|bridges|field|search|unknown", '
        '"dataset": string|null, "dataset2": string|null, "field": string|null, '
        '"text": string|null, "novel": boolean}\n'
        "Actions:\n"
        "- profile: details or impact of ONE dataset (dataset).\n"
        "- recommend: datasets similar or related to ONE dataset (dataset). Set novel=true "
        "only if the user asks for new, undiscovered or predicted links.\n"
        "- path: how TWO datasets are connected or related (dataset, dataset2).\n"
        "- compare: compare TWO datasets (dataset, dataset2).\n"
        "- bridges: datasets that bridge or connect different communities or fields; "
        "put a field in field if one is named.\n"
        "- field: top datasets of one field of study (field).\n"
        "- search: datasets about a topic; put the topic keywords in text.\n"
        "- unknown: anything else.\n"
        "Copy dataset names exactly as the user wrote them; never invent names. "
        f"For field use one of: {', '.join(field_labels)}. Use null for unused keys.")


def _http_json(url: str, payload: dict, key: str, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                 "Accept": "application/json",
                 # some providers sit behind firewalls that reject Python's default agent
                 "User-Agent": "dskg-knowledge-graph-app/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        msg = {401: "The API key was rejected - check it in Settings.",
               403: "The API key was rejected (or the request was blocked).",
               404: "Model or URL not found - check the model name and base URL in Settings.",
               429: "Free-tier rate limit reached - wait a minute and try again."
               }.get(exc.code, f"The AI service returned HTTP {exc.code}.")
        err = LLMError(f"{msg} {body if exc.code not in (401, 429) else ''}".strip())
        err.status = exc.code  # type: ignore[attr-defined]
        raise err from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Could not reach the AI service ({exc}). Check your internet.") from None
    except ValueError:
        raise LLMError("The AI service sent a reply that is not valid JSON.") from None


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ``` fences)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("The AI reply did not contain a JSON command.")
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        raise LLMError("The AI reply was not valid JSON.") from None
    if not isinstance(obj, dict):
        raise LLMError("The AI reply was not a JSON object.")
    return obj


def normalize_command(obj: dict) -> dict:
    """Coerce a model reply into the fixed command schema."""
    def text(key: str) -> str | None:
        v = obj.get(key)
        return str(v).strip()[:200] if isinstance(v, (str, int)) and str(v).strip() else None

    action = str(obj.get("action") or "unknown").strip().lower()
    novel = obj.get("novel")
    return {"action": action if action in LLM_ACTIONS else "unknown",
            "dataset": text("dataset"), "dataset2": text("dataset2"),
            "field": text("field"), "text": text("text"),
            "novel": novel is True or str(novel).lower() == "true"}


def llm_parse(question: str, settings: LLMSettings, field_labels: list[str],
              timeout: float = 25.0) -> dict:
    """Ask the online model for a command. Raises :class:`LLMError` on any problem."""
    if not settings.configured:
        raise LLMError("No AI key configured.")
    payload: dict[str, Any] = {
        "model": settings.model, "temperature": 0, "max_tokens": 1000,
        "messages": [{"role": "system", "content": build_system_prompt(field_labels)},
                     {"role": "user", "content": question}],
        "response_format": {"type": "json_object"}}
    if "gpt-oss" in settings.model.lower():
        # reasoning models think before answering; keep that short so the JSON fits
        payload["reasoning_effort"] = "low"
    url = settings.base_url.rstrip("/") + "/chat/completions"
    try:
        data = _http_json(url, payload, settings.api_key, timeout)
    except LLMError as exc:
        if getattr(exc, "status", None) in (400, 422):      # provider dislikes an optional field
            payload.pop("response_format", None)
            payload.pop("reasoning_effort", None)
            data = _http_json(url, payload, settings.api_key, timeout)
        else:
            raise
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("The AI service reply had an unexpected shape.") from None
    if not (content or "").strip():
        raise LLMError("The AI model returned an empty answer - try a different model.")
    return normalize_command(extract_json(content))


# --------------------------------------------------------------------------- #
# Offline fallback (same command schema)
# --------------------------------------------------------------------------- #
def rules_parse(G: nx.MultiDiGraph, question: str) -> dict:
    """Keyword/intent rules, reusing the engine's matching helpers."""
    q = question.lower().strip()
    ds = ge._extract_quoted_or_known_datasets(G, question)
    fields = ge._fields_in_question(G, question)
    cmd = {"action": "unknown", "dataset": None, "dataset2": None, "field": None,
           "text": None, "novel": False}
    if ds:
        cmd["dataset"] = ds[0]
    if len(ds) >= 2:
        cmd["dataset2"] = ds[1]
        compare = ge._has_intent(q, ge._COMPARE_WORDS, exact=("vs",))
        cmd["action"] = "path" if (not compare and ge._has_intent(q, ge._PATH_WORDS)) \
            else "compare"
    elif ds and ge._has_intent(q, ge._RECOMMEND_WORDS):
        cmd.update(action="recommend", novel=ge._has_intent(q, ge._NOVEL_WORDS))
    elif ge._has_intent(q, ge._BRIDGE_WORDS):
        cmd.update(action="bridges", field=fields[0][1] if fields else None)
    elif ds:
        cmd["action"] = "profile"
    elif fields:
        cmd.update(action="field", field=fields[0][1])
    else:
        cleaned = " ".join(t for t in normalize_text(question).split()
                           if t not in ge._QUESTION_STOP)
        if cleaned:
            cmd.update(action="search", text=cleaned)
    return cmd


def parse_question(G: nx.MultiDiGraph, question: str, settings: LLMSettings) -> dict:
    """Best available interpretation: ``{"parsed", "mode": "ai"|"rules", "warning"}``."""
    warning = None
    if settings.configured:
        labels = sorted({d["label"] for _, d in G.nodes(data=True) if d["type"] == "Field"})
        try:
            cmd = llm_parse(question, settings, labels)
            if cmd["action"] != "unknown":
                return {"parsed": cmd, "mode": "ai", "warning": None}
            warning = "The AI could not interpret that, so the offline rules were used."
        except LLMError as exc:
            warning = f"{exc} Used the offline rules instead."
    return {"parsed": rules_parse(G, question), "mode": "rules", "warning": warning}