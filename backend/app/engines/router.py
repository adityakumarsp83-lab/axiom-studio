from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from app.engines.pattern import discover_pattern
from app.engines.watchdog import DomainType, run_example_sweep, verify_step

OLLAMA_URL = os.getenv("AXIOM_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("AXIOM_OLLAMA_MODEL", "qwen2.5:3b")


def _normalize_speech(text: str) -> str:
    """Normalize common speech-to-text number phrases (e.g. 'negative 2' -> '-2')."""
    cleaned = text.strip()
    cleaned = re.sub(r"\b(?:negative|minus)\s+(\d+(?:\.\d+)?)\b", r"-\1", cleaned, flags=re.IGNORECASE)
    return cleaned


def _extract_domain(text: str) -> tuple[DomainType | None, str]:
    pattern = re.compile(
        r"\b(?:switch\s+to|change\s+to|use|in|set\s+domain\s+to|domain\s*(?:=|is|to))\s+(?:the\s+)?(real|positive|complex)(?:\s+(?:domain|mode))?\b"
        r"|\b(real|positive|complex)\s+(?:domain|mode)\b",
        re.IGNORECASE,
    )
    match = pattern.search(text)
    if not match:
        return None, text
    dom = (match.group(1) or match.group(2)).lower()
    stripped = (text[: match.start()] + " " + text[match.end() :]).strip()
    stripped = re.sub(r"^(?:and|then)\s+", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s+(?:and|then)\s*$", "", stripped, flags=re.IGNORECASE)
    return dom, stripped  # type: ignore[return-value]


def _parse_verify(text: str) -> tuple[str, str] | None:
    starts_with_audit = bool(
        re.match(r"^(?:please\s+)?(?:verify|check|audit|validate)\b", text, re.IGNORECASE)
    )
    has_sep_kw = bool(
        re.search(r"->|=>|→|\b(?:gives|implies|yields|simplifies\s+to|equals|is\s+equal\s+to)\b", text)
    )
    if not starts_with_audit and not has_sep_kw:
        return None

    body = re.sub(
        r"^(?:please\s+)?(?:what\s+if|verify|check|audit|validate)(?:\s+(?:if|whether|that|step))?\s+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" ?.!")

    split_patterns = [
        r"\s*(?:->|=>|→)\s*",
        r"\s+(?:gives|implies|yields|simplifies\s+to|equals|is\s+equal\s+to|matches)\s+",
    ]
    if starts_with_audit:
        split_patterns.append(r"\s+(?:to|vs\.?|versus|becomes)\s+")

    for pat in split_patterns:
        parts = re.split(pat, body, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(" ?.!") , parts[1].strip(" ?.!")
    return None


def _parse_params(text: str) -> dict[str, float]:
    params: dict[str, float] = {}
    for m in re.finditer(r"\b([abk])\s*(?:=|to|becomes|is|be|as)\s*(-?\d+(?:\.\d+)?)\b", text, re.IGNORECASE):
        params[m.group(1).lower()] = float(m.group(2))
    for m in re.finditer(r"\b(?:set|make|change)\s+([abk])\s+(-?\d+(?:\.\d+)?)\b", text, re.IGNORECASE):
        params[m.group(1).lower()] = float(m.group(2))
    return params


def _parse_expression(text: str) -> str | None:
    match = re.search(
        r"\b(?:plot|sweep|graph|show)\s+(?:me\s+)?(?:the\s+(?:graph|curve)\s+of\s+)?(.+)"
        r"|\b(?:expression|formula|function)\s*(?:=|is|to)\s+(.+)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    raw = (match.group(1) or match.group(2)).strip()
    raw = re.split(
        r"\s+(?:with|where)\s+[abk]\s*(?:=|to|becomes|is|be|as)\b|\s+and\s+(?:set|make|change)\s+[abk]\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    raw = raw.strip(" ?.!")
    return raw or None


def _parse_inline_points(text: str) -> list[dict[str, Any]]:
    pairs = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", text)
    return [{"x": float(x), "y": float(y), "status": "ok"} for x, y in pairs]


def _parse_deterministic(command: str) -> dict[str, Any] | None:
    text = _normalize_speech(command)
    target_domain, remainder = _extract_domain(text)

    verify_pair = _parse_verify(remainder)
    if verify_pair:
        return {
            "intent": "verify_step",
            "before": verify_pair[0],
            "after": verify_pair[1],
            "domain": target_domain,
            "parser": "deterministic",
        }

    if re.search(r"\b(?:curve\s+family|discover|find\s+pattern|compare\s+curves|select\s+all)\b", remainder, re.IGNORECASE):
        pts = _parse_inline_points(remainder)
        return {
            "intent": "discover_family",
            "points": pts,
            "select_all": bool(re.search(r"\bselect\s+all\b", remainder, re.IGNORECASE)),
            "domain": target_domain,
            "parser": "deterministic",
        }

    param_updates = _parse_params(remainder)
    new_expr = _parse_expression(remainder)

    if new_expr or param_updates or target_domain:
        if new_expr:
            intent = "sweep"
        elif param_updates:
            intent = "update_params"
        else:
            intent = "set_domain"
        return {
            "intent": intent,
            "expression": new_expr,
            "params": param_updates,
            "domain": target_domain,
            "parser": "deterministic",
        }

    return None


def _try_ollama_parse(command: str) -> dict[str, Any] | None:
    """Optional fallback to a local Ollama server when deterministic parsing finds no match."""
    system_prompt = (
        "Convert the user's math cockpit command into JSON ONLY with keys: "
        "intent ('verify_step'|'sweep'|'update_params'|'set_domain'|'discover_family'|'unknown'), "
        "before (string|null), after (string|null), expression (string|null), "
        "params (object with optional numeric keys a, b, k), domain ('real'|'positive'|'complex'|null). "
        "Do not solve the math yourself."
    )
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": command},
        ],
        "format": "json",
        "stream": False,
    }
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data.get("message", {}).get("content", "")
        parsed = json.loads(content)
        if isinstance(parsed, dict) and parsed.get("intent") not in (None, "unknown"):
            parsed["parser"] = f"ollama:{OLLAMA_MODEL}"
            return parsed
    except Exception:
        return None
    return None


def execute_command(
    command: str,
    expression: str = "a * x^2 / (x - b)",
    variable: str = "x",
    params: dict[str, float] | None = None,
    k: float = 0.05,
    domain: DomainType = "real",
    start: float = -5.0,
    end: float = 5.0,
    steps: int = 41,
) -> dict[str, Any]:
    """Parse a natural-language command into a structured action and run it on SymPy/Z3."""
    current_params = dict(params or {"a": 1.0, "b": 2.0})
    action = _parse_deterministic(command) or _try_ollama_parse(command)

    if not action:
        return {
            "understood": False,
            "intent": "unknown",
            "parser": "none",
            "updates": {},
            "verify_result": None,
            "sweep_result": None,
            "discover_result": None,
            "voice_summary": (
                "I did not recognize that command yet. Try: "
                "'what if a becomes -2 and b is 3', "
                "'check if x^2 = 4 gives x = 2', "
                "or 'switch to complex and plot sqrt(x)'."
            ),
        }

    intent = action["intent"]
    active_domain: DomainType = action.get("domain") or domain
    updates: dict[str, Any] = {}
    if action.get("domain"):
        updates["domain"] = active_domain

    if intent == "verify_step":
        before = action["before"]
        after = action["after"]
        updates["before"] = before
        updates["after"] = after
        res = verify_step(before, after, domain=active_domain)
        return {
            "understood": True,
            "intent": intent,
            "parser": action["parser"],
            "updates": updates,
            "verify_result": res,
            "sweep_result": None,
            "discover_result": None,
            "voice_summary": res["voice_summary"],
        }

    if intent == "discover_family":
        updates["pane2_tab"] = "family"
        if action.get("select_all"):
            updates["select_all"] = True
        pts = action.get("points") or []
        if len(pts) >= 3:
            disc = discover_pattern(pts, variable=variable)
            return {
                "understood": True,
                "intent": intent,
                "parser": action["parser"],
                "updates": updates,
                "verify_result": None,
                "sweep_result": None,
                "discover_result": disc,
                "voice_summary": disc["voice_summary"],
            }
        return {
            "understood": True,
            "intent": intent,
            "parser": action["parser"],
            "updates": updates,
            "verify_result": None,
            "sweep_result": None,
            "discover_result": None,
            "voice_summary": "Opened Curve Family Explorer."
            + (" Selected all curves." if action.get("select_all") else ""),
        }

    new_expr = action.get("expression") or expression
    raw_params = action.get("params") or {}
    if "a" in raw_params:
        current_params["a"] = float(raw_params["a"])
    if "b" in raw_params:
        current_params["b"] = float(raw_params["b"])
    if "k" in raw_params:
        updates["k"] = float(raw_params["k"])

    if action.get("expression"):
        updates["expression"] = new_expr
        updates["pane2_tab"] = "sweep"
    if "a" in raw_params or "b" in raw_params:
        updates["params"] = current_params

    sweep = run_example_sweep(
        expr_str=new_expr,
        variable=variable,
        start=start,
        end=end,
        steps=steps,
        params=current_params,
        domain=active_domain,
    )

    parts: list[str] = []
    if action.get("domain"):
        parts.append(f"Switched to {active_domain} domain")
    if action.get("expression"):
        parts.append(f"Plotted {new_expr}")
    if raw_params:
        changes = ", ".join(f"{name} = {val:g}" for name, val in raw_params.items())
        parts.append(f"Set {changes}")

    hazard_count = len(sweep.get("hazards") or [])
    if hazard_count:
        parts.append(f"Warning: {hazard_count} domain hazard(s) detected")
    else:
        parts.append("No domain hazards detected")

    return {
        "understood": True,
        "intent": intent,
        "parser": action["parser"],
        "updates": updates,
        "verify_result": None,
        "sweep_result": sweep,
        "discover_result": None,
        "voice_summary": ". ".join(parts) + ".",
    }
