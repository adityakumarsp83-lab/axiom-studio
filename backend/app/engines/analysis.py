from __future__ import annotations

import math
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from app.engines.watchdog import DomainType, find_domain_hazards

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _parse_math(expr_str: str, variable: str) -> tuple[sp.Expr, sp.Symbol]:
    var = sp.Symbol(variable, real=True)
    local_dict: dict[str, Any] = {variable: var, "i": sp.I}
    if variable != "e":
        local_dict["e"] = sp.E
    expr = parse_expr(expr_str.replace("^", "**"), local_dict=local_dict, transformations=TRANSFORMS)
    return expr, var


def _eval_real(expr: sp.Expr, var: sp.Symbol, x_val: float) -> float | None:
    try:
        raw = expr.subs(var, x_val).evalf()
        if raw in (sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None
        c_val = complex(raw)
        if abs(c_val.imag) > 1e-7 or not math.isfinite(c_val.real):
            return None
        if abs(c_val.real) > 1e7:
            return None
        return float(c_val.real)
    except Exception:
        return None


def _compress_intervals(
    samples: list[tuple[float, float | None]],
    pos_label: str,
    neg_label: str,
    tol: float,
    min_width: float,
) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    cur_label: str | None = None
    cur_start: float | None = None
    cur_end: float | None = None

    for x_val, val in samples:
        if val is None:
            label = None
        elif val > tol:
            label = pos_label
        elif val < -tol:
            label = neg_label
        else:
            label = "flat"

        if label is None:
            if cur_label and cur_start is not None and cur_end is not None and (cur_end - cur_start) >= min_width:
                intervals.append({"state": cur_label, "from": round(cur_start, 3), "to": round(cur_end, 3)})
            cur_label, cur_start, cur_end = None, None, None
            continue

        if label == cur_label:
            cur_end = x_val
        else:
            if cur_label and cur_start is not None and cur_end is not None and (cur_end - cur_start) >= min_width:
                intervals.append({"state": cur_label, "from": round(cur_start, 3), "to": round(cur_end, 3)})
            cur_label, cur_start, cur_end = label, x_val, x_val

    if cur_label and cur_start is not None and cur_end is not None and (cur_end - cur_start) >= min_width:
        intervals.append({"state": cur_label, "from": round(cur_start, 3), "to": round(cur_end, 3)})
    return intervals


def _analyze_single_expression(
    expr_str: str,
    variable: str,
    params: dict[str, float],
    start: float,
    end: float,
    domain: DomainType,
    num_samples: int = 81,
) -> dict[str, Any]:
    expr, var = _parse_math(expr_str, variable)
    subs_map = {sp.Symbol(k, real=True): float(v) for k, v in params.items() if k != variable}
    sub_expr = expr.subs(subs_map) if subs_map else expr
    hazards = find_domain_hazards(sub_expr, domain=domain)

    xs = [start + (end - start) * i / (num_samples - 1) for i in range(num_samples)]
    ys = [_eval_real(sub_expr, var, x_val) for x_val in xs]
    valid_pairs = [(x_val, y_val) for x_val, y_val in zip(xs, ys) if y_val is not None]

    if not valid_pairs:
        return {
            "expression": str(sub_expr),
            "variable": variable,
            "domain": domain,
            "range": None,
            "hazards": hazards,
            "observations": [
                f"No finite real values for {sub_expr} on [{start:g}, {end:g}] in the {domain} domain."
            ],
            "roots_approx": [],
            "local_extrema": [],
            "inflection_points": [],
            "monotonicity": [],
            "concavity": [],
        }

    y_vals = [y for _, y in valid_pairs]
    y_min = min(y_vals)
    y_max = max(y_vals)
    y_span = max(1.0, y_max - y_min)
    jump_guard = max(50.0, 4.0 * y_span)
    min_width = (end - start) / 20.0

    # Approximate sign-change roots, guarding against jumps across asymptotes
    roots_approx: list[float] = []
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if y0 is None or y1 is None:
            continue
        if abs(y0) < 1e-6:
            root_x = round(xs[i], 3)
            if not roots_approx or abs(root_x - roots_approx[-1]) > min_width:
                roots_approx.append(root_x)
        elif y0 * y1 < 0 and abs(y1 - y0) < jump_guard:
            frac = abs(y0) / (abs(y0) + abs(y1))
            root_x = round(xs[i] + frac * (xs[i + 1] - xs[i]), 3)
            if not roots_approx or abs(root_x - roots_approx[-1]) > min_width:
                roots_approx.append(root_x)

    monotonicity: list[dict[str, Any]] = []
    concavity: list[dict[str, Any]] = []
    local_extrema: list[dict[str, Any]] = []
    inflection_points: list[float] = []
    d1_str: str | None = None

    try:
        d1 = sp.diff(sub_expr, var)
        d1_str = str(sp.simplify(d1))
        d1_vals = [_eval_real(d1, var, x_val) for x_val in xs]
        monotonicity = _compress_intervals(
            list(zip(xs, d1_vals)), "increasing", "decreasing", tol=1e-4, min_width=min_width
        )
        for i in range(len(xs) - 1):
            a_val, b_val = d1_vals[i], d1_vals[i + 1]
            if a_val is None or b_val is None or abs(a_val) > 1e4 or abs(b_val) > 1e4:
                continue
            if a_val * b_val < 0:
                frac = abs(a_val) / (abs(a_val) + abs(b_val))
                x_ext = round(xs[i] + frac * (xs[i + 1] - xs[i]), 3)
                y_ext = _eval_real(sub_expr, var, x_ext)
                if y_ext is not None:
                    kind = "local_max" if a_val > 0 else "local_min"
                    local_extrema.append({"type": kind, "x": x_ext, "y": round(y_ext, 4)})
    except Exception:
        pass

    try:
        d2 = sp.diff(sub_expr, var, 2)
        d2_vals = [_eval_real(d2, var, x_val) for x_val in xs]
        concavity = _compress_intervals(
            list(zip(xs, d2_vals)), "concave_up", "concave_down", tol=1e-4, min_width=min_width
        )
        for i in range(len(xs) - 1):
            a_val, b_val = d2_vals[i], d2_vals[i + 1]
            if a_val is None or b_val is None or abs(a_val) > 1e4 or abs(b_val) > 1e4:
                continue
            if a_val * b_val < 0:
                frac = abs(a_val) / (abs(a_val) + abs(b_val))
                inflection_points.append(round(xs[i] + frac * (xs[i + 1] - xs[i]), 3))
    except Exception:
        pass

    obs: list[str] = [
        f"On [{start:g}, {end:g}], {sub_expr} spans y from {y_min:.3g} to {y_max:.3g} across {len(valid_pairs)}/{num_samples} valid real samples."
    ]
    if hazards:
        conds = ", ".join(h["condition"] for h in hazards[:2])
        obs.append(f"Domain/singularity warning in {domain} mode: {conds}.")
    if monotonicity:
        summary_m = ", ".join(f"{seg['state']} on [{seg['from']}, {seg['to']}]" for seg in monotonicity[:4])
        obs.append(f"Flow (derivative trend): {summary_m}.")
    if local_extrema:
        ext_txt = ", ".join(f"{e['type']} near ({e['x']}, {e['y']})" for e in local_extrema[:3])
        obs.append(f"Turning points: {ext_txt}.")
    if roots_approx:
        obs.append(f"Approximate real zero(s) near {variable} = {', '.join(map(str, roots_approx[:4]))}.")
    if inflection_points:
        obs.append(f"Curvature flips (inflection) near {variable} = {', '.join(map(str, inflection_points[:3]))}.")

    return {
        "expression": str(sub_expr),
        "derivative": d1_str,
        "variable": variable,
        "domain": domain,
        "range": {"min": round(y_min, 4), "max": round(y_max, 4)},
        "hazards": hazards,
        "roots_approx": roots_approx[:6],
        "local_extrema": local_extrema[:4],
        "inflection_points": inflection_points[:4],
        "monotonicity": monotonicity[:6],
        "concavity": concavity[:6],
        "observations": obs,
    }


def _analyze_family(
    discover_result: dict[str, Any],
    variable: str,
) -> dict[str, Any]:
    candidates = discover_result.get("candidates") or []
    input_pts = discover_result.get("input_points") or []
    if not candidates or len(input_pts) < 2:
        return {"observations": ["Not enough curve-family data to compare divergence yet."]}

    xs_nodes = sorted(float(p["x"]) for p in input_pts)
    x_min, x_max = xs_nodes[0], xs_nodes[-1]
    pad = max(1.0, (x_max - x_min) * 0.35)
    grid = [x_min - pad + (x_max - x_min + 2 * pad) * i / 40 for i in range(41)]

    parsed: list[tuple[dict[str, Any], sp.Expr, sp.Symbol]] = []
    for c in candidates[:6]:
        try:
            expr, var = _parse_math(str(c["formula"]), variable)
            parsed.append((c, expr, var))
        except Exception:
            continue

    interior_max_spread = 0.0
    interior_at: float | None = None
    extrap_max_spread = 0.0
    extrap_at: float | None = None

    if len(parsed) >= 2:
        for gx in grid:
            if any(abs(gx - nx) < 1e-4 for nx in xs_nodes):
                continue
            vals: list[float] = []
            for _, expr, var in parsed:
                y_val = _eval_real(expr, var, gx)
                if y_val is not None:
                    vals.append(y_val)
            if len(vals) < 2:
                continue
            spread = max(vals) - min(vals)
            if x_min < gx < x_max:
                if spread > interior_max_spread:
                    interior_max_spread = spread
                    interior_at = round(gx, 3)
            else:
                if spread > extrap_max_spread:
                    extrap_max_spread = spread
                    extrap_at = round(gx, 3)

    exact_cands = [c for c in candidates if c.get("exact")]
    hazard_cands = [c["family"] for c in candidates if c.get("hazards")]
    obs: list[str] = [
        f"{len(exact_cands)} exact library hypothesis(es) fit all {len(input_pts)} input nodes (out of {len(candidates)} returned)."
    ]

    if exact_cands:
        simplest = min(exact_cands, key=lambda c: c.get("complexity", 999))
        obs.append(
            f"Simplest exact fit by complexity ({simplest.get('complexity')}) is {simplest['family']}: {simplest['formula']}."
        )

    if len(parsed) >= 2:
        if interior_at is not None:
            obs.append(f"Inside [{x_min:g}, {x_max:g}], max divergence between competing curves is {interior_max_spread:.3g} near {variable} = {interior_at}.")
        if extrap_at is not None:
            obs.append(f"Outside the sample (extrapolation), spread grows to {extrap_max_spread:.3g} near {variable} = {extrap_at}.")

    sep = discover_result.get("separating_point")
    if sep:
        obs.append(
            f"Best separating test point: {variable} = {sep['x']} ({sep['region']}, spread {sep['spread']}). Sampling this point will rule out wrong hypotheses."
        )

    if hazard_cands:
        obs.append(f"Pole/domain hazard(s) appear in: {', '.join(hazard_cands[:3])}, which can blow up between nodes even when node values match.")

    if discover_result.get("sequence_hint"):
        obs.append(str(discover_result["sequence_hint"]))

    return {
        "node_count": len(input_pts),
        "exact_count": len(exact_cands),
        "interior_max_spread": round(interior_max_spread, 4) if interior_at is not None else None,
        "interior_peak_x": interior_at,
        "extrapolation_max_spread": round(extrap_max_spread, 4) if extrap_at is not None else None,
        "extrapolation_peak_x": extrap_at,
        "hazard_families": hazard_cands,
        "separating_point": sep,
        "observations": obs,
    }


def analyze_curve_flow(
    target: str = "both",
    expression: str = "a * x^2 / (x - b)",
    variable: str = "x",
    params: dict[str, float] | None = None,
    start: float = -5.0,
    end: float = 5.0,
    domain: DomainType = "real",
    discover_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute verified symbolic and numerical flow observations for the active curve and/or curve family."""
    active_report: dict[str, Any] | None = None
    family_report: dict[str, Any] | None = None
    observations: list[str] = []

    if target in ("active", "both") and expression.strip():
        active_report = _analyze_single_expression(
            expr_str=expression,
            variable=variable,
            params=params or {},
            start=start,
            end=end,
            domain=domain,
        )
        observations.extend(active_report["observations"])

    if target in ("family", "both") and discover_result and discover_result.get("found"):
        family_report = _analyze_family(discover_result=discover_result, variable=variable)
        observations.extend(family_report["observations"])

    if not observations:
        observations.append("No active curve or discovered family available to analyze yet.")

    return {
        "target": target,
        "active": active_report,
        "family": family_report,
        "observations": observations,
    }
