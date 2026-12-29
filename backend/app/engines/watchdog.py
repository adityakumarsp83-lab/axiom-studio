from __future__ import annotations

import math
from typing import Any, Literal

import sympy as sp
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
import z3

DomainType = Literal["real", "positive", "complex"]
TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


def safe_parse(expr_str: str, domain: DomainType = "real") -> sp.Expr:
    """Parse a human-friendly math string with domain-aware symbol assumptions."""
    cleaned = expr_str.replace("^", "**").strip()
    local_dict: dict[str, Any] = {"I": sp.I, "E": sp.E, "pi": sp.pi}
    if domain == "complex":
        local_dict["i"] = sp.I

    expr = parse_expr(cleaned, local_dict=local_dict, transformations=TRANSFORMATIONS)

    if domain == "real":
        subs_map = {s: sp.Symbol(s.name, real=True) for s in expr.free_symbols}
        expr = expr.subs(subs_map)
    elif domain == "positive":
        subs_map = {s: sp.Symbol(s.name, positive=True) for s in expr.free_symbols}
        expr = expr.subs(subs_map)

    return expr


def find_domain_hazards(expr: sp.Expr, domain: DomainType = "real") -> list[dict[str, str]]:
    """Detect domain restrictions (poles, negative roots, non-positive logs)."""
    hazards: list[dict[str, str]] = []
    for sym in sorted(expr.free_symbols, key=lambda s: s.name):
        if domain in ("real", "positive"):
            base_dom = sp.S.Reals if domain == "real" else sp.Interval.open(0, sp.oo)
            try:
                valid_dom = continuous_domain(expr, sym, base_dom)
                restricted = sp.Complement(base_dom, valid_dom)
                if restricted != sp.EmptySet:
                    hazards.append(
                        {
                            "type": "domain_restriction",
                            "variable": sym.name,
                            "condition": f"{sym.name} in {restricted}",
                            "message": f"Expression is undefined in the {domain} domain when {sym.name} is in {restricted}.",
                        }
                    )
                continue
            except Exception:
                pass

        # Fallback for complex mode or multivariate expressions
        try:
            sings = sp.singularities(expr, sym, domain=sp.S.Complexes if domain == "complex" else sp.S.Reals)
            if sings and sings != sp.EmptySet:
                hazards.append(
                    {
                        "type": "singularity",
                        "variable": sym.name,
                        "condition": f"{sym.name} in {sings}",
                        "message": f"Expression has a singularity when {sym.name} is in {sings}.",
                    }
                )
        except Exception:
            continue
    return hazards


def _sympy_to_z3(expr: sp.Expr, z3_vars: dict[str, Any], denom_guards: list[Any]) -> Any:
    """Convert polynomial/rational SymPy expressions into Z3 Real expressions with denom != 0 guards."""
    if expr.is_Number:
        return z3.RealVal(str(expr))
    if expr.is_Symbol:
        return z3_vars[expr.name]
    if expr.is_Add:
        res = _sympy_to_z3(expr.args[0], z3_vars, denom_guards)
        for arg in expr.args[1:]:
            res = res + _sympy_to_z3(arg, z3_vars, denom_guards)
        return res
    if expr.is_Mul:
        res = _sympy_to_z3(expr.args[0], z3_vars, denom_guards)
        for arg in expr.args[1:]:
            res = res * _sympy_to_z3(arg, z3_vars, denom_guards)
        return res
    if expr.is_Pow:
        base, exp = expr.args
        if exp.is_Integer:
            n = int(exp)
            b = _sympy_to_z3(base, z3_vars, denom_guards)
            if n == 0:
                return z3.RealVal(1)
            if n > 0:
                res = b
                for _ in range(n - 1):
                    res = res * b
                return res
            denom = b
            for _ in range(abs(n) - 1):
                denom = denom * b
            denom_guards.append(denom != 0)
            return z3.RealVal(1) / denom
    raise ValueError(f"Unsupported Z3 operation: {expr}")


def find_z3_counterexample(
    before: sp.Expr, after: sp.Expr, domain: DomainType = "real"
) -> dict[str, str] | None:
    """Use Z3 to find a valid assignment where before != after (excluding singularities)."""
    if domain == "complex":
        return None

    symbols = sorted(before.free_symbols | after.free_symbols, key=lambda s: s.name)
    if not symbols:
        return None

    z3_vars = {s.name: z3.Real(s.name) for s in symbols}
    denom_guards: list[Any] = []
    try:
        z3_before = _sympy_to_z3(before, z3_vars, denom_guards)
        z3_after = _sympy_to_z3(after, z3_vars, denom_guards)
    except ValueError:
        return None

    solver = z3.Solver()
    solver.set("timeout", 1500)
    if domain == "positive":
        for var in z3_vars.values():
            solver.add(var > 0)
    for guard in denom_guards:
        solver.add(guard)
    solver.add(z3_before != z3_after)

    if solver.check() == z3.sat:
        model = solver.model()
        return {name: str(model.evaluate(var, model_completion=True)) for name, var in z3_vars.items()}
    return None


def find_numerical_counterexample(
    before: sp.Expr, after: sp.Expr, domain: DomainType = "real"
) -> dict[str, str] | None:
    """Fallback counterexample probe for trig, log, sqrt, and complex expressions."""
    symbols = sorted(before.free_symbols | after.free_symbols, key=lambda s: s.name)
    if not symbols:
        return None

    if domain == "positive":
        candidates: list[Any] = [0.5, 1.0, 2.0, 3.0, 5.0]
    elif domain == "complex":
        candidates = [1 + sp.I, 2 - sp.I, -1 + 2 * sp.I, 0.5, -2.0]
    else:
        candidates = [0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0]

    for val in candidates:
        subs_map = {s: val for s in symbols}
        try:
            v_before = complex(before.subs(subs_map).evalf())
            v_after = complex(after.subs(subs_map).evalf())
            if domain != "complex" and (abs(v_before.imag) > 1e-9 or abs(v_after.imag) > 1e-9):
                continue
            if not (math.isfinite(v_before.real) and math.isfinite(v_after.real)):
                continue
            if abs(v_before - v_after) > 1e-6:
                return {s.name: str(val) for s in symbols}
        except Exception:
            continue
    return None


def _verify_equation_step(
    before_str: str, after_str: str, domain: DomainType
) -> dict[str, Any]:
    """Compare solution sets of two equations to catch dropped or extraneous roots."""
    b_lhs_s, b_rhs_s = before_str.split("=", 1)
    a_lhs_s, a_rhs_s = after_str.split("=", 1)

    b_lhs, b_rhs = safe_parse(b_lhs_s, domain), safe_parse(b_rhs_s, domain)
    a_lhs, a_rhs = safe_parse(a_lhs_s, domain), safe_parse(a_rhs_s, domain)

    eq_before = sp.Eq(b_lhs, b_rhs)
    eq_after = sp.Eq(a_lhs, a_rhs)

    hazards = find_domain_hazards(b_lhs - b_rhs, domain) + find_domain_hazards(a_lhs - a_rhs, domain)
    unique_hazards = list({h["message"]: h for h in hazards}.values())

    symbols = sorted(eq_before.free_symbols | eq_after.free_symbols, key=lambda s: s.name)

    if len(symbols) == 1:
        sym = symbols[0]
        solve_dom = sp.S.Complexes if domain == "complex" else sp.S.Reals
        sol_before = sp.solveset(eq_before, sym, domain=solve_dom)
        sol_after = sp.solveset(eq_after, sym, domain=solve_dom)

        if domain == "positive":
            pos_int = sp.Interval.open(0, sp.oo)
            sol_before = sp.Intersection(sol_before, pos_int)
            sol_after = sp.Intersection(sol_after, pos_int)

        dropped = sp.Complement(sol_before, sol_after)
        extraneous = sp.Complement(sol_after, sol_before)
        is_valid = bool(dropped == sp.EmptySet and extraneous == sp.EmptySet)

        if is_valid:
            voice_summary = f"Equation step verified in the {domain} domain. Solution set remains {sol_after}."
        else:
            parts = []
            if dropped != sp.EmptySet:
                parts.append(f"you dropped valid solution(s): {dropped}")
            if extraneous != sp.EmptySet:
                parts.append(f"you introduced extraneous solution(s): {extraneous}")
            voice_summary = f"Hold on—{' and '.join(parts)}."

        return {
            "kind": "equation",
            "domain": domain,
            "valid": is_valid,
            "before_latex": sp.latex(eq_before),
            "after_latex": sp.latex(eq_after),
            "solution_before": str(sol_before),
            "solution_after": str(sol_after),
            "dropped_roots": None if dropped == sp.EmptySet else str(dropped),
            "extraneous_roots": None if extraneous == sp.EmptySet else str(extraneous),
            "counterexample": None,
            "hazards": unique_hazards,
            "voice_summary": voice_summary,
        }

    # Multivariate equation check (e.g., 2x + 2y = 4 -> x + y = 2)
    diff_b = sp.simplify(b_lhs - b_rhs)
    diff_a = sp.simplify(a_lhs - a_rhs)
    ratio = sp.simplify(diff_b / diff_a) if diff_a != 0 else None
    is_valid = bool(
        (diff_b == 0 and diff_a == 0)
        or (ratio is not None and ratio.is_Number and ratio != 0)
    )
    voice_summary = (
        "Multivariate equation step verified."
        if is_valid
        else "Hold on—these multivariate equations are not equivalent."
    )
    return {
        "kind": "equation",
        "domain": domain,
        "valid": is_valid,
        "before_latex": sp.latex(eq_before),
        "after_latex": sp.latex(eq_after),
        "dropped_roots": None,
        "extraneous_roots": None,
        "counterexample": None,
        "hazards": unique_hazards,
        "voice_summary": voice_summary,
    }


def verify_step(before_str: str, after_str: str, domain: DomainType = "real") -> dict[str, Any]:
    """Verify algebraic or equation steps, surface domain hazards, and generate counterexamples."""
    has_eq_before = "=" in before_str
    has_eq_after = "=" in after_str

    if has_eq_before != has_eq_after:
        raise ValueError("Cannot compare an equation ('=') with a bare expression.")
    if has_eq_before and has_eq_after:
        return _verify_equation_step(before_str, after_str, domain)

    before = safe_parse(before_str, domain)
    after = safe_parse(after_str, domain)

    diff = sp.simplify(before - after)
    is_equivalent = bool(diff == 0)

    hazards = find_domain_hazards(before, domain) + find_domain_hazards(after, domain)
    unique_hazards = list({h["message"]: h for h in hazards}.values())

    counterexample = None
    if not is_equivalent:
        counterexample = find_z3_counterexample(before, after, domain) or find_numerical_counterexample(
            before, after, domain
        )

    if is_equivalent and not unique_hazards:
        voice_summary = f"Step verified in the {domain} domain with no hazards."
    elif is_equivalent and unique_hazards:
        voice_summary = f"Algebraically equivalent, but watch out: {unique_hazards[0]['message']}"
    elif counterexample:
        vals = ", ".join(f"{k} = {v}" for k, v in counterexample.items())
        voice_summary = f"Hold on—these steps are not equivalent in the {domain} domain. Counterexample found at {vals}."
    else:
        voice_summary = f"Hold on—these steps are not equivalent. The simplified difference is {diff}."

    return {
        "kind": "expression",
        "domain": domain,
        "valid": is_equivalent,
        "before_latex": sp.latex(before),
        "after_latex": sp.latex(after),
        "simplified_diff": str(diff),
        "counterexample": counterexample,
        "hazards": unique_hazards,
        "voice_summary": voice_summary,
    }


def run_example_sweep(
    expr_str: str,
    variable: str = "x",
    start: float = -5.0,
    end: float = 5.0,
    steps: int = 21,
    params: dict[str, float] | None = None,
    domain: DomainType = "real",
) -> dict[str, Any]:
    """Evaluate a formula over a range to feed the Example Runner and Live Graph panes."""
    expr = safe_parse(expr_str, domain)
    if params:
        expr = expr.subs({sp.Symbol(k): v for k, v in params.items()})
        # Also substitute real/positive-assumed versions of parameter symbols
        for k, v in params.items():
            for s in list(expr.free_symbols):
                if s.name == k:
                    expr = expr.subs(s, v)

    var_sym = next((s for s in expr.free_symbols if s.name == variable), sp.Symbol(variable))
    hazards = find_domain_hazards(expr, domain)

    if steps < 2:
        steps = 2
    delta = (end - start) / (steps - 1)

    points: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []

    for i in range(steps):
        x_val = round(start + i * delta, 6)
        try:
            raw = expr.subs(var_sym, x_val).evalf()
            if raw in (sp.zoo, sp.oo, -sp.oo, sp.nan):
                raise ZeroDivisionError("Singularity or undefined value")

            c_val = complex(raw)
            if not (math.isfinite(c_val.real) and math.isfinite(c_val.imag)):
                raise ZeroDivisionError("Non-finite value")

            if domain != "complex" and abs(c_val.imag) > 1e-9:
                raise ValueError("Non-real output (switch to complex domain to evaluate)")

            point: dict[str, Any] = {"x": x_val, "y": round(c_val.real, 6), "status": "ok"}
            if domain == "complex":
                point["im"] = round(c_val.imag, 6)
            points.append(point)
        except Exception as exc:
            points.append({"x": x_val, "y": None, "status": "error"})
            anomalies.append({"x": x_val, "reason": str(exc)})

    return {
        "expression": str(expr),
        "latex": sp.latex(expr),
        "variable": variable,
        "domain": domain,
        "hazards": hazards,
        "anomalies": anomalies,
        "points": points,
    }
