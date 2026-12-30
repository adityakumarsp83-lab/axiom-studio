from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from app.engines.analysis import analyze_curve_flow
from app.engines.pattern import discover_pattern
from app.engines.router import _parse_deterministic
from app.engines.watchdog import DomainType, run_example_sweep, verify_step


def _load_env_file() -> None:
    """Minimal .env loader (no python-dotenv dependency required)."""
    here = Path(__file__).resolve()
    candidates = [here.parents[2] / ".env", here.parents[3] / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)


def _unwrap_url(raw: str) -> str:
    """Strip accidental Markdown link wrapping like [https://...](https://...)."""
    cleaned = raw.strip()
    md_match = re.match(r"^\[[^\]]+\]\(([^)]+)\)\$", cleaned)
    if md_match:
        return md_match.group(1).strip()
    return cleaned


_load_env_file()

DEFAULT_GEMINI_BASE = "https" + "://generativelanguage.googleapis.com"
DEFAULT_OLLAMA_URL = "http" + "://127.0.0.1:11434"

WORD_NUMS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

ALLOWED_TOOLS = {
    "set_domain",
    "verify_step",
    "set_sweep",
    "set_points",
    "append_points",
    "remove_points",
    "clear_points",
    "discover_family",
    "set_k",
    "focus_graph_mode",
    "analyze_curve_flow",
}


def get_jarvis_status() -> dict[str, Any]:
    _load_env_file()
    mode = os.getenv("AXIOM_LLM_PROVIDER", "auto").strip().lower()
    gemini_configured = bool(os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model = os.getenv("AXIOM_GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    ollama_url = _unwrap_url(os.getenv("AXIOM_OLLAMA_URL", DEFAULT_OLLAMA_URL))
    ollama_model = os.getenv("AXIOM_OLLAMA_MODEL", "qwen2.5:7b").strip()

    ollama_reachable = False
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=0.5) as resp:
            ollama_reachable = resp.status == 200
    except Exception:
        ollama_reachable = False

    if mode == "gemini" and gemini_configured:
        active = f"gemini:{gemini_model}"
    elif mode == "ollama" and ollama_reachable:
        active = f"ollama:{ollama_model}"
    elif mode == "deterministic":
        active = "deterministic"
    else:
        if gemini_configured:
            active = f"gemini:{gemini_model}"
        elif ollama_reachable:
            active = f"ollama:{ollama_model}"
        else:
            active = "deterministic"

    return {
        "mode": mode,
        "active_provider": active,
        "gemini_configured": gemini_configured,
        "gemini_model": gemini_model,
        "ollama_reachable": ollama_reachable,
        "ollama_model": ollama_model,
    }


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _call_gemini_json(system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    model = os.getenv("AXIOM_GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    thinking_level = os.getenv("AXIOM_GEMINI_THINKING", "LOW").strip().upper() or "LOW"

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": thinking_level},
            "maxOutputTokens": 4096,
        },
    }
    base_url = _unwrap_url(DEFAULT_GEMINI_BASE)
    url = f"{base_url}/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text_parts = [
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and not p.get("thought") and p.get("text")
    ]
    if not text_parts:
        raise RuntimeError("Gemini returned empty text output")
    return json.loads(_strip_json_fences("\n".join(text_parts))), f"gemini:{model}"


def _call_ollama_json(system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
    url = _unwrap_url(os.getenv("AXIOM_OLLAMA_URL", DEFAULT_OLLAMA_URL))
    model = os.getenv("AXIOM_OLLAMA_MODEL", "qwen2.5:7b").strip()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": "json",
        "options": {"temperature": 0},
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = (data.get("message") or {}).get("content", "")
    if not content:
        raise RuntimeError("Ollama returned empty content")
    return json.loads(_strip_json_fences(content)), f"ollama:{model}"


def _invoke_hybrid_llm(
    system_prompt: str,
    user_prompt: str,
) -> tuple[dict[str, Any] | None, str, str | None]:
    _load_env_file()
    mode = os.getenv("AXIOM_LLM_PROVIDER", "auto").strip().lower()
    errors: list[str] = []

    order: list[str]
    if mode == "gemini":
        order = ["gemini"]
    elif mode == "ollama":
        order = ["ollama"]
    elif mode == "deterministic":
        return None, "deterministic", None
    else:
        order = ["gemini", "ollama"]

    for backend in order:
        try:
            if backend == "gemini":
                if not os.getenv("GEMINI_API_KEY", "").strip():
                    errors.append("gemini:key_missing")
                    continue
                res, label = _call_gemini_json(system_prompt, user_prompt)
                return res, label, None
            if backend == "ollama":
                res, label = _call_ollama_json(system_prompt, user_prompt)
                return res, label, None
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            errors.append(f"{backend}:HTTP{exc.code}({body})")
        except Exception as exc:
            detail = getattr(exc, "reason", None) or str(exc)
            errors.append(f"{backend}:{type(exc).__name__}({detail})")

    return None, "deterministic", "; ".join(errors) if errors else None


def _normalize_spoken_points(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"\b(?:negative|minus)\s+", "-", cleaned, flags=re.IGNORECASE)
    for word, digit in WORD_NUMS.items():
        cleaned = re.sub(rf"\b{word}\b", digit, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\bcomma\b\s*", ",", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"-\s+(\d)", r"-\1", cleaned)
    return cleaned


def _extract_points_anywhere(text: str) -> list[dict[str, Any]]:
    norm = _normalize_spoken_points(text)
    pairs: list[tuple[str, str]] = []
    pairs.extend(re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", norm))
    if not pairs:
        pairs.extend(
            re.findall(r"(?<![.\w])(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)(?![.\w])", norm)
        )
    return [{"x": float(x), "y": float(y), "status": "ok"} for x, y in pairs]


def _deterministic_plan(command: str, state: dict[str, Any]) -> dict[str, Any]:
    """Stateful fallback planner that handles multi-step point edits, analysis, and classic router commands."""
    raw = _normalize_spoken_points(command)
    lower = raw.lower()
    calls: list[dict[str, Any]] = []

    if re.search(r"\b(?:clear|reset|wipe)\s+(?:all\s+)?points\b", lower):
        calls.append({"tool": "clear_points", "args": {}})
        return {"tool_calls": calls, "assistant_note": ""}

    rem_match = re.search(
        r"\b(?:remove|delete|drop)\s+(?:the\s+)?point(?:\s+at)?(?:\s+x\s*=?)?\s*(-?\d+(?:\.\d+)?)",
        lower,
    )
    if rem_match:
        x_rem = float(rem_match.group(1))
        calls.append({"tool": "remove_points", "args": {"xs": [x_rem]}})
        if len(state.get("input_points") or []) - 1 >= 3:
            calls.append({"tool": "discover_family", "args": {"select": "exact_all"}})
            calls.append({"tool": "focus_graph_mode", "args": {"mode": "family"}})
        return {"tool_calls": calls, "assistant_note": ""}

    is_append = bool(re.search(r"\b(?:add|append|include|insert)\b|\balso\b", lower))
    is_replace_family = bool(
        re.search(
            r"\b(?:curve\s+family|discover|find\s+pattern|set\s+points|points?\s+(?:are|to))\b",
            lower,
        )
    )
    pts = _extract_points_anywhere(command)

    if pts and is_append:
        calls.append({"tool": "append_points", "args": {"points": pts}})
        if len(state.get("input_points") or []) + len(pts) >= 3 or re.search(
            r"\b(?:equation|family|graph|plot|show|discover|fit|analyze|analyse)\b", lower
        ):
            select_mode = "all" if "select all" in lower else "exact_all"
            calls.append({"tool": "discover_family", "args": {"select": select_mode}})
            calls.append({"tool": "focus_graph_mode", "args": {"mode": "family"}})
            calls.append({"tool": "analyze_curve_flow", "args": {"target": "family"}})
        return {"tool_calls": calls, "assistant_note": ""}

    if pts and is_replace_family:
        calls.append({"tool": "set_points", "args": {"points": pts}})
        select_mode = "all" if "select all" in lower else "exact_all"
        calls.append({"tool": "discover_family", "args": {"select": select_mode}})
        calls.append({"tool": "focus_graph_mode", "args": {"mode": "family"}})
        calls.append({"tool": "analyze_curve_flow", "args": {"target": "family"}})
        return {"tool_calls": calls, "assistant_note": ""}

    wants_analysis = bool(
        re.search(
            r"\b(?:analyze|analyse|observation|observations|observe|insight|insights|flow|trend|behavior|behaviour|compare|implication|implications|divergence|spread|notice|explain)\b",
            lower,
        )
    )

    parsed = _parse_deterministic(command)
    if parsed:
        intent = parsed["intent"]
        if parsed.get("domain"):
            calls.append({"tool": "set_domain", "args": {"domain": parsed["domain"]}})
        if intent == "verify_step":
            calls.append(
                {"tool": "verify_step", "args": {"before": parsed["before"], "after": parsed["after"]}}
            )
        elif intent == "discover_family":
            select_mode = "all" if parsed.get("select_all") else "exact_all"
            if len(state.get("input_points") or []) >= 3:
                calls.append({"tool": "discover_family", "args": {"select": select_mode}})
            calls.append({"tool": "focus_graph_mode", "args": {"mode": "family"}})
        elif intent in ("sweep", "update_params"):
            sweep_args: dict[str, Any] = {}
            if parsed.get("expression"):
                sweep_args["expression"] = parsed["expression"]
            params = parsed.get("params") or {}
            if "k" in params:
                calls.append({"tool": "set_k", "args": {"k": float(params["k"])}})
            ab = {k: float(v) for k, v in params.items() if k in ("a", "b")}
            if sweep_args or ab:
                if ab:
                    sweep_args["params"] = ab
                calls.append({"tool": "set_sweep", "args": sweep_args})
            if parsed.get("expression"):
                calls.append({"tool": "focus_graph_mode", "args": {"mode": "sweep"}})

    if wants_analysis:
        target = "family" if "family" in lower or state.get("pane2_tab") == "family" else "both"
        calls.append({"tool": "analyze_curve_flow", "args": {"target": target}})

    return {"tool_calls": calls, "assistant_note": ""}


def _sanitize_points(raw_pts: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_pts, list):
        return out
    for item in raw_pts:
        if not isinstance(item, dict):
            continue
        try:
            x_val = float(item["x"])
            y_val = float(item["y"])
        except Exception:
            continue
        out.append({"x": x_val, "y": y_val, "status": "ok"})
    return out


def _sanitize_params(raw_params: dict[str, float] | None) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for pk, pv in (raw_params or {}).items():
        if str(pk).startswith("additionalProp"):
            continue
        try:
            cleaned[str(pk)] = float(pv)
        except Exception:
            continue
    return cleaned or {"a": 1.0, "b": 2.0}


def _sanitize_tool_calls(raw_plan: dict[str, Any]) -> list[dict[str, Any]]:
    raw_calls = raw_plan.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []
    safe: list[dict[str, Any]] = []
    for entry in raw_calls[:8]:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("tool", "")).strip()
        args = entry.get("args")
        if name in ALLOWED_TOOLS and isinstance(args, dict):
            safe.append({"tool": name, "args": args})
    return safe


def _merge_points(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Append points; if an x coordinate already exists (within 1e-6), update its y value."""
    merged = {
        round(float(p["x"]), 6): {"x": float(p["x"]), "y": float(p["y"]), "status": "ok"}
        for p in existing
    }
    for p in incoming:
        merged[round(float(p["x"]), 6)] = {"x": float(p["x"]), "y": float(p["y"]), "status": "ok"}
    return sorted(merged.values(), key=lambda item: item["x"])


def _compact_state_for_llm(state: dict[str, Any]) -> dict[str, Any]:
    disc = state.get("discover_result") if isinstance(state.get("discover_result"), dict) else {}
    cands = [
        {
            "id": c.get("id"),
            "family": c.get("family"),
            "formula": c.get("formula"),
            "exact": c.get("exact"),
        }
        for c in (disc.get("candidates") or [])[:6]
        if isinstance(c, dict)
    ]
    return {
        "domain": state.get("domain"),
        "pane2_tab": state.get("pane2_tab"),
        "expression": state.get("expression"),
        "variable": state.get("variable"),
        "params": state.get("params"),
        "k": state.get("k"),
        "before": state.get("before"),
        "after": state.get("after"),
        "input_points": state.get("input_points"),
        "discovered_candidates": cands,
        "separating_point": disc.get("separating_point"),
        "sequence_hint": disc.get("sequence_hint"),
    }


PLANNER_SYSTEM_PROMPT = """You are Jarvis, the state-aware neuro-symbolic controller for Axiom Studio.
Convert the user's request into a JSON object with this exact shape:
{
  "tool_calls": [
    {"tool": "<tool_name>", "args": { ... }}
  ]
}
Never compute or guess math answers yourself; emit tool calls so SymPy/Z3 and the analyzer execute them.

Available tools:
1. set_domain: {"domain": "real"|"positive"|"complex"}
2. verify_step: {"before": "<expr or eq>", "after": "<expr or eq>"}
3. set_sweep: {"expression": "<optional new expr>", "params": {"a": <num>, "b": <num>}}
4. set_points: {"points": [{"x": <num>, "y": <num>}], "variable": "<optional var>"}
5. append_points: {"points": [{"x": <num>, "y": <num>}]}  (Use when user says "add", "also", "include", "append"!)
6. remove_points: {"xs": [<num>]}
7. clear_points: {}
8. discover_family: {"select": "exact_all"|"all"|"top2"|"none"}
9. set_k: {"k": <num>}
10. focus_graph_mode: {"mode": "sweep"|"family"}
11. analyze_curve_flow: {"target": "active"|"family"|"both"}

Chain tools in order. Example:
If points already exist and user says "add 3,5 point also and show equation and graph":
emit append_points -> discover_family("exact_all") -> focus_graph_mode("family") -> analyze_curve_flow("family").
Return JSON only."""

NARRATOR_SYSTEM_PROMPT = """You are Jarvis, a sharp, honest mathematical collaborator inside Axiom Studio.
Read the verified tool outputs (SymPy, Z3, curve discovery, flow observations) and return JSON ONLY:
{
  "voice_summary": "1-2 crisp spoken sentences summarizing what changed and the key finding.",
  "insights": ["3-5 concrete, grounded observations, trade-offs, mathematical implications, or next test experiments strictly supported by the provided numbers."]
}
Strict rules:
- Never claim a finite set of points uniquely determines one equation.
- Cite only numbers present in the verified tool output; never fabricate values or formulas."""


def run_jarvis(
    command: str,
    domain: DomainType = "real",
    pane2_tab: str = "sweep",
    before: str = "(x^2 - 9) / (x - 3)",
    after: str = "x + 3",
    expression: str = "a * x^2 / (x - b)",
    variable: str = "x",
    params: dict[str, float] | None = None,
    k: float = 0.05,
    start: float = -5.0,
    end: float = 5.0,
    steps: int = 41,
    input_points: list[dict[str, Any]] | None = None,
    discover_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clean_discover = (
        discover_result
        if isinstance(discover_result, dict) and discover_result.get("found")
        else None
    )

    state: dict[str, Any] = {
        "domain": domain,
        "pane2_tab": pane2_tab,
        "before": before,
        "after": after,
        "expression": expression,
        "variable": variable,
        "params": _sanitize_params(params),
        "k": float(k),
        "input_points": _sanitize_points(input_points or []),
        "discover_result": clean_discover,
    }

    planner_prompt = (
        f"CURRENT_WORKSPACE_STATE:\n{json.dumps(_compact_state_for_llm(state))}\n\n"
        f"USER_REQUEST:\n{command}"
    )

    llm_plan, parser_used, fallback_reason = _invoke_hybrid_llm(
        PLANNER_SYSTEM_PROMPT, planner_prompt
    )
    tool_calls = _sanitize_tool_calls(llm_plan) if llm_plan else []
    if not tool_calls:
        det_plan = _deterministic_plan(command, state)
        tool_calls = _sanitize_tool_calls(det_plan)
        if llm_plan is not None:
            parser_used = f"{parser_used}->deterministic"
        else:
            parser_used = "deterministic"

    if not tool_calls:
        return {
            "understood": False,
            "parser": parser_used,
            "fallback_reason": fallback_reason,
            "tool_calls": [],
            "updates": {},
            "verify_result": None,
            "sweep_result": None,
            "discover_result": None,
            "analysis_result": None,
            "observations": [],
            "voice_summary": (
                "I could not turn that into a workspace action yet. Try adding a point "
                "('add 3,5 and show the equation and graph'), asking to analyze the curve family, "
                "or checking a step ('check if x^2 = 4 gives x = 2')."
            ),
        }

    updates: dict[str, Any] = {}
    executed: list[dict[str, Any]] = []
    verify_res: dict[str, Any] | None = None
    sweep_res: dict[str, Any] | None = None
    disc_res: dict[str, Any] | None = state["discover_result"]
    disc_changed = False
    analysis_res: dict[str, Any] | None = None
    summary_bits: list[str] = []

    for call in tool_calls:
        name = call["tool"]
        args = call["args"]
        try:
            if name == "set_domain":
                dom = str(args.get("domain", "")).lower()
                if dom in ("real", "positive", "complex"):
                    state["domain"] = dom
                    updates["domain"] = dom
                    summary_bits.append(f"Switched to {dom} domain")
                    executed.append(call)

            elif name == "verify_step":
                b_str = str(args.get("before", "")).strip()
                a_str = str(args.get("after", "")).strip()
                if b_str and a_str:
                    state["before"] = b_str
                    state["after"] = a_str
                    updates["before"] = b_str
                    updates["after"] = a_str
                    verify_res = verify_step(b_str, a_str, domain=state["domain"])
                    summary_bits.append(str(verify_res.get("voice_summary") or ""))
                    executed.append(call)

            elif name == "set_sweep":
                new_expr = args.get("expression")
                if isinstance(new_expr, str) and new_expr.strip():
                    state["expression"] = new_expr.strip()
                    updates["expression"] = state["expression"]
                raw_p = args.get("params")
                if isinstance(raw_p, dict):
                    for pk, pv in raw_p.items():
                        if pk in ("a", "b"):
                            try:
                                state["params"][pk] = float(pv)
                            except Exception:
                                continue
                    updates["params"] = dict(state["params"])
                sweep_res = run_example_sweep(
                    expr_str=state["expression"],
                    variable=state["variable"],
                    start=start,
                    end=end,
                    steps=steps,
                    params=state["params"],
                    domain=state["domain"],
                )
                haz_n = len(sweep_res.get("hazards") or [])
                summary_bits.append(
                    f"Updated sweep {sweep_res.get('expression')} with {haz_n} domain hazard(s)"
                    if haz_n
                    else f"Updated sweep {sweep_res.get('expression')} with no domain hazards"
                )
                executed.append(call)

            elif name == "set_points":
                pts = _sanitize_points(args.get("points"))
                if pts:
                    state["input_points"] = pts
                    updates["input_points"] = pts
                    if isinstance(args.get("variable"), str) and args["variable"].strip():
                        state["variable"] = args["variable"].strip()
                        updates["variable"] = state["variable"]
                    summary_bits.append(f"Loaded {len(pts)} point(s)")
                    executed.append(call)

            elif name == "append_points":
                pts = _sanitize_points(args.get("points"))
                if pts:
                    state["input_points"] = _merge_points(state["input_points"], pts)
                    updates["input_points"] = state["input_points"]
                    added_txt = ", ".join(f"({p['x']:g}, {p['y']:g})" for p in pts)
                    summary_bits.append(
                        f"Added {added_txt} ({len(state['input_points'])} total points)"
                    )
                    executed.append(call)

            elif name == "remove_points":
                xs_raw = args.get("xs")
                if isinstance(xs_raw, list):
                    drop_set = {round(float(v), 6) for v in xs_raw}
                    state["input_points"] = [
                        p
                        for p in state["input_points"]
                        if round(float(p["x"]), 6) not in drop_set
                    ]
                    updates["input_points"] = state["input_points"]
                    summary_bits.append(
                        f"Removed point(s); {len(state['input_points'])} remaining"
                    )
                    executed.append(call)

            elif name == "clear_points":
                state["input_points"] = []
                updates["input_points"] = []
                disc_res = None
                disc_changed = True
                summary_bits.append("Cleared all points")
                executed.append(call)

            elif name == "discover_family":
                if len(state["input_points"]) >= 3:
                    disc_res = discover_pattern(state["input_points"], variable=state["variable"])
                    state["discover_result"] = disc_res
                    disc_changed = True
                    mode = str(args.get("select", "exact_all"))
                    if mode in ("all", "none", "top2"):
                        updates["selected_mode"] = mode
                    else:
                        updates["selected_mode"] = "exact_all"
                    summary_bits.append(str(disc_res.get("voice_summary") or ""))
                    executed.append(call)
                else:
                    summary_bits.append("Need at least 3 points to discover a curve family")

            elif name == "set_k":
                try:
                    state["k"] = float(args["k"])
                    updates["k"] = state["k"]
                    summary_bits.append(f"Set k = {state['k']:g}")
                    executed.append(call)
                except Exception:
                    continue

            elif name == "focus_graph_mode":
                mode = str(args.get("mode", "")).lower()
                if mode in ("sweep", "family"):
                    state["pane2_tab"] = mode
                    updates["pane2_tab"] = mode
                    executed.append(call)

            elif name == "analyze_curve_flow":
                target = str(args.get("target", "both")).lower()
                if target not in ("active", "family", "both"):
                    target = "both"
                analysis_res = analyze_curve_flow(
                    target=target,
                    expression=state["expression"],
                    variable=state["variable"],
                    params=state["params"],
                    start=start,
                    end=end,
                    domain=state["domain"],
                    discover_result=disc_res,
                )
                executed.append(call)
        except Exception as exc:
            summary_bits.append(f"Skipped {name} ({exc})")

    observations: list[str] = (
        list(analysis_res.get("observations") or []) if isinstance(analysis_res, dict) else []
    )
    voice_summary = (
        ". ".join(bit.rstrip(".") for bit in summary_bits if bit) + "."
        if summary_bits
        else "Done."
    )

    if (analysis_res or disc_changed) and parser_used.startswith(("gemini:", "ollama:")):
        fact_bundle = {
            "command": command,
            "executed_tools": executed,
            "verify_summary": verify_res.get("voice_summary") if isinstance(verify_res, dict) else None,
            "sweep_expression": sweep_res.get("expression") if isinstance(sweep_res, dict) else None,
            "sweep_hazards": sweep_res.get("hazards") if isinstance(sweep_res, dict) else None,
            "discover_summary": disc_res.get("voice_summary") if isinstance(disc_res, dict) else None,
            "candidates": [
                {
                    "family": c.get("family"),
                    "formula": c.get("formula"),
                    "exact": c.get("exact"),
                    "complexity": c.get("complexity"),
                }
                for c in ((disc_res or {}).get("candidates") or [])[:6]
                if isinstance(c, dict)
            ],
            "analysis": analysis_res,
        }
        narr_json, _, _ = _invoke_hybrid_llm(NARRATOR_SYSTEM_PROMPT, json.dumps(fact_bundle))
        if isinstance(narr_json, dict):
            raw_voice = narr_json.get("voice_summary")
            if isinstance(raw_voice, str) and raw_voice.strip():
                voice_summary = raw_voice.strip()
            raw_insights = narr_json.get("insights")
            if isinstance(raw_insights, list):
                cleaned_insights = [str(item).strip() for item in raw_insights if str(item).strip()]
                if cleaned_insights:
                    observations = cleaned_insights

    return {
        "understood": bool(executed),
        "parser": parser_used,
        "fallback_reason": fallback_reason,
        "tool_calls": executed,
        "updates": updates,
        "verify_result": verify_res,
        "sweep_result": sweep_res,
        "discover_result": disc_res if disc_changed else None,
        "analysis_result": analysis_res,
        "observations": observations,
        "voice_summary": voice_summary,
    }
