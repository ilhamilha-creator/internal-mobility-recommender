"""LLM client — grounded text generation over verified facts only.

Design contract (same as rag.py): the LLM never decides nor invents. It only
rewrites a JSON block of *verified* facts (produced by our models/catalog)
into natural language. If the provider is unreachable or misconfigured,
`generate` returns None and callers fall back to deterministic templates —
the product never depends on the LLM being up.

Providers (config `llm.provider`):
  - `ollama`         : local server, data never leaves the machine (prod default)
  - `openai_compat`  : any OpenAI-compatible chat API — xAI Grok
                       (https://api.x.ai/v1), OpenAI, etc. Requires the API key
                       in env `LLM_API_KEY` (never in config — secrets hygiene).
                       ⚠️ Sends fact payloads to a third party: only enable
                       after DPO/legal validation for HR data.
"""
from __future__ import annotations

import os
import time

import httpx

SYSTEM_PROMPT = (
    "Tu es l'assistant mobilité interne d'une entreprise. "
    "Tu réponds UNIQUEMENT à partir du bloc FAITS fourni — jamais de "
    "connaissance externe, jamais de supposition. Règles strictes : "
    "1) cite les identifiants (USR-, PRJ-, FRM-) présents dans les faits ; "
    "2) si l'information demandée est absente des faits, dis-le explicitement ; "
    "3) réponds en français, en 3 phrases maximum, ton professionnel ; "
    "4) ne propose jamais de décision RH (embauche, refus) — tu informes, "
    "les humains décident ; "
    "5) si la question est hors sujet (salaire, autre employé, médecine), "
    "réponds que tu ne peux pas y répondre."
)


def _cfg_llm(cfg: dict) -> dict:
    return cfg.get("llm", {}) or {}


def is_enabled(cfg: dict) -> bool:
    return bool(_cfg_llm(cfg).get("enabled", False))


def _api_key(cfg: dict) -> str | None:
    llm = _cfg_llm(cfg)
    return os.environ.get(llm.get("api_key_env", "LLM_API_KEY")) or None


def available(cfg: dict, timeout: float = 2.0) -> bool:
    """Cheap health check — no billable call."""
    if not is_enabled(cfg):
        return False
    llm = _cfg_llm(cfg)
    provider = llm.get("provider", "ollama")
    try:
        if provider == "openai_compat":
            key = _api_key(cfg)
            if not key:
                return False
            base = llm.get("base_url", "https://api.x.ai/v1").rstrip("/")
            r = httpx.get(f"{base}/models",
                          headers={"Authorization": f"Bearer {key}"},
                          timeout=timeout)
            return r.status_code == 200
        # ollama
        base = llm.get("base_url", "http://localhost:11434").rstrip("/")
        r = httpx.get(f"{base}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def _prompt(facts: dict, question: str,
            history: list[dict] | None = None) -> str:
    import json as _json
    conv = ""
    if history:
        lines = [f"{m['role'].upper()} : {m['text'][:400]}" for m in history[-6:]]
        conv = "CONVERSATION RÉCENTE (contexte seulement, pas des faits) :\n" \
               + "\n".join(lines) + "\n\n"
    return (
        f"FAITS (JSON, seule source de vérité) :\n"
        f"{_json.dumps(facts, ensure_ascii=False)}\n\n"
        f"{conv}"
        f"QUESTION : {question}\n\nRÉPONSE :"
    )


def _generate_openai_compat(cfg: dict, facts: dict, question: str,
                            timeout: float,
                            history: list[dict] | None = None) -> tuple[str | None, float]:
    llm = _cfg_llm(cfg)
    base = llm.get("base_url", "https://api.x.ai/v1").rstrip("/")
    model = llm.get("model", "grok-4-fast")
    t0 = time.time()
    try:
        r = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {_api_key(cfg)}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _prompt(facts, question, history)},
                ],
                "temperature": 0.2,
                "max_tokens": 350,
            },
            timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        return (text or None), round((time.time() - t0) * 1000, 1)
    except Exception:
        return None, round((time.time() - t0) * 1000, 1)


def _generate_ollama(cfg: dict, facts: dict, question: str,
                     timeout: float,
                     history: list[dict] | None = None) -> tuple[str | None, float]:
    llm = _cfg_llm(cfg)
    base = llm.get("base_url", "http://localhost:11434").rstrip("/")
    model = llm.get("model", "qwen2.5:3b")
    t0 = time.time()
    try:
        r = httpx.post(
            f"{base}/api/generate",
            json={
                "model": model,
                "system": SYSTEM_PROMPT,
                "prompt": _prompt(facts, question, history),
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 350},
            },
            timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
        return (text or None), round((time.time() - t0) * 1000, 1)
    except Exception:
        return None, round((time.time() - t0) * 1000, 1)


def generate(cfg: dict, facts: dict, question: str,
             timeout: float | None = None,
             history: list[dict] | None = None) -> tuple[str | None, float]:
    """Ask the configured LLM to phrase `facts` as an answer to `question`.

    Returns (text, latency_ms); (None, latency_ms) on any failure — caller
    must then use the deterministic template answer.
    """
    llm = _cfg_llm(cfg)
    timeout = timeout or float(llm.get("timeout_s", 30))
    provider = llm.get("provider", "ollama")
    if provider == "openai_compat":
        if not _api_key(cfg):
            return None, 0.0
        return _generate_openai_compat(cfg, facts, question, timeout, history)
    return _generate_ollama(cfg, facts, question, timeout, history)


# ---------------- raw completions (routing, summarization) ----------------

_INTENTS = ["explain", "compare", "simulate", "match", "equity",
            "reco", "path", "stats", "search", "help"]


def _complete_openai(cfg: dict, system: str, prompt: str,
                     timeout: float) -> tuple[str | None, float]:
    llm = _cfg_llm(cfg)
    base = llm.get("base_url", "https://api.x.ai/v1").rstrip("/")
    model = llm.get("model", "grok-4-fast")
    t0 = time.time()
    try:
        r = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {_api_key(cfg)}"},
            json={"model": model,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": prompt}],
                  "temperature": 0.0, "max_tokens": 300},
            timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        return (text or None), round((time.time() - t0) * 1000, 1)
    except Exception:
        return None, round((time.time() - t0) * 1000, 1)


def _complete_ollama(cfg: dict, system: str, prompt: str,
                     timeout: float) -> tuple[str | None, float]:
    llm = _cfg_llm(cfg)
    base = llm.get("base_url", "http://localhost:11434").rstrip("/")
    model = llm.get("model", "qwen2.5:3b")
    t0 = time.time()
    try:
        r = httpx.post(
            f"{base}/api/generate",
            json={"model": model, "system": system, "prompt": prompt,
                  "stream": False,
                  "options": {"temperature": 0.0, "num_predict": 300}},
            timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
        return (text or None), round((time.time() - t0) * 1000, 1)
    except Exception:
        return None, round((time.time() - t0) * 1000, 1)


def complete(cfg: dict, system: str, prompt: str,
             timeout: float | None = None) -> tuple[str | None, float]:
    """Raw LLM completion — used ONLY for routing/summarization, never for
    user-facing answers (those go through `generate` + validation)."""
    llm = _cfg_llm(cfg)
    timeout = timeout or float(llm.get("timeout_s", 15))
    if llm.get("provider", "ollama") == "openai_compat":
        if not _api_key(cfg):
            return None, 0.0
        return _complete_openai(cfg, system, prompt, timeout)
    return _complete_ollama(cfg, system, prompt, timeout)


_ROUTE_SYSTEM = (
    "Tu es un routeur d'intentions pour un assistant mobilité interne. "
    "Réponds UNIQUEMENT avec un objet JSON, rien d'autre : "
    '{"intent": "<un des intents>", "user_id": "USR-XXXX"|null, '
    '"project_id": "PRJ-XXXX"|null}. '
    "Règles : extrais les identifiants EXACTEMENT tels qu'écrits ; si un "
    "identifiant n'est pas présent dans la question, mets null ; si la "
    "question ne correspond à aucun intent, intent=\"help\"."
)


def route(cfg: dict, question: str) -> dict | None:
    """LLM intent classification — fallback when regex routing fails.

    The result is VALIDATED by the caller (intent whitelist + entity ids
    checked against the catalog) — the LLM proposes, our code disposes.
    """
    prompt = (f"Intents : {', '.join(_INTENTS)}\n"
              f"Question : {question}\nJSON :")
    text, _ = complete(cfg, _ROUTE_SYSTEM, prompt)
    if not text:
        return None
    import json as _json
    import re as _re
    m = _re.search(r"\{.*\}", text, _re.S)
    if not m:
        return None
    try:
        d = _json.loads(m.group(0))
    except Exception:
        return None
    if d.get("intent") not in _INTENTS:
        return None
    return {"intent": d["intent"],
            "user_id": d.get("user_id"), "project_id": d.get("project_id")}


def summarize(cfg: dict, turns: list[dict]) -> str | None:
    """Rolling summary of older thread turns for long conversations."""
    lines = [f"{m['role'].upper()} : {m['text'][:300]}" for m in turns[-12:]]
    if not lines:
        return None
    text, _ = complete(
        cfg,
        "Tu résumes des conversations pour un assistant métier. "
        "Réponds en 3 phrases maximum, en français, en gardant les "
        "identifiants (USR-, PRJ-, FRM-) mentionnés.",
        "Résume cet échange :\n" + "\n".join(lines))
    return text
