from __future__ import annotations

import math
from typing import Any, Callable

import sympy as sp

from app.engines.watchdog import find_domain_hazards


def _clean_coeff(val: float) -> float:
    if not math.isfinite(val):
        return val
    if abs(val) < 1e-5:
        return 0.0
    nearest = round(val)
    if abs(val - nearest) < 1e-4:
        return float(nearest)
    return round(val, 4)


def _to_num(val: float) -> sp.Expr:
    if abs(val - round(val)) < 1e-9:
        return sp.Integer(int(round(val)))
    return sp.Float(val, 6)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting for small normal equations."""
    n = len(b)
    mat = [a[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-12:
            return None
        mat[col], mat[pivot_row] = mat[pivot_row], mat[col]

        pivot = mat[col][col]
        for r in range(col + 1, n):
            factor = mat[r][col] / pivot
            for c in range(col, n + 1):
                mat[r][c] -= factor * mat[col][c]

    sol = [0.0] * n
    for r in range(n - 1, -1, -1):
        total = mat[r][n] - sum(mat[r][c] * sol[c] for c in range(r + 1, n))
        sol[r] = total / mat[r][r]
    return sol


def _ols_fit(features: list[list[float]], targets: list[float]) -> list[float] | None:
    if not features:
        return None
    k = len(features[0])
    if len(features) < k + 1:
        return None

    ata = [[0.0] * k for _ in range(k)]
    atb = [0.0] * k
    for row, y in zip(features, targets):
        for i in range(k):
            atb[i] += row[i] * y
            for j in range(k):
                ata[i][j] += row[i] * row[j]

    raw = _solve_linear_system(ata, atb)
    if raw is None:
        return None
    return [_clean_coeff(v) for v in raw]


def _detect_sequence_hint(pts: list[tuple[float, float]]) -> str | None:
    """Inspect uniformly spaced points for constant finite differences or ratios."""
    if len(pts) < 4:
        return None
    dx = [pts[i + 1][0] - pts[i][0] for i in range(len(pts) - 1)]
    if not all(abs(d - dx[0]) < 1e-5 for d in dx) or abs(dx[0]) < 1e-9:
        return None

    ys = [y for _, y in pts]

    if all(abs(y) > 1e-9 for y in ys):
        ratios = [_clean_coeff(ys[i + 1] / ys[i]) for i in range(len(ys) - 1)]
        if all(abs(r - ratios[0]) < 1e-3 for r in ratios) and abs(ratios[0] - 1.0) > 1e-3:
            return f"Constant multiplicative ratio (~{ratios[0]:g}) across step {dx[0]:g}: exponential pattern."

    current = ys[:]
    max_order = min(4, len(ys) - 2)
    for order in range(1, max_order + 1):
        current = [current[i + 1] - current[i] for i in range(len(current) - 1)]
        if all(abs(v - current[0]) < 1e-3 for v in current):
            val = _clean_coeff(current[0])
            if order == 1 and val == 0.0:
                return "Constant sequence (zero first difference)."
            return f"Constant order-{order} finite difference ({val:g}) across step {dx[0]:g}: degree-{order} polynomial pattern."
    return None


def _eval_candidate(
    pts: list[tuple[float, float]],
    fn: Callable[[float], float],
) -> tuple[float, int] | None:
    """Evaluate a candidate rule across all valid points; returns (max_abs_err, matched_count)."""
    errors: list[float] = []
    for x_val, y_val in pts:
        try:
            pred = fn(x_val)
            if not math.isfinite(pred):
                continue
            errors.append(abs(pred - y_val))
        except Exception:
            continue

    if len(errors) < max(3, len(pts) - 1):
        return None
    return max(errors), len(errors)


def _make_expr_fn(expr: sp.Expr, var: sp.Symbol) -> Callable[[float], float]:
    def _fn(x_val: float) -> float:
        raw = expr.subs(var, x_val).evalf()
        if raw in (sp.zoo, sp.oo, -sp.oo, sp.nan):
            raise ValueError("Undefined")
        c_val = complex(raw)
        if abs(c_val.imag) > 1e-9 or not math.isfinite(c_val.real):
            raise ValueError("Non-real or non-finite")
        return c_val.real

    return _fn


def _deduplicate_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep symbolically distinct curves, preferring lower complexity on ties."""
    ordered = sorted(
        candidates,
        key=lambda c: (0 if c["exact"] else 1, c["complexity"], c["max_error"]),
    )
    unique: list[dict[str, Any]] = []
    for cand in ordered:
        is_dup = False
        for existing in unique:
            if str(cand["expr"]) == str(existing["expr"]):
                is_dup = True
                break
            try:
                if sp.simplify(cand["expr"] - existing["expr"]) == 0:
                    is_dup = True
                    break
            except Exception:
                continue
        if not is_dup:
            unique.append(cand)
    return unique


def _find_separating_point(
    pool: list[dict[str, Any]],
    xs: list[float],
) -> dict[str, Any] | None:
    """Find an x* where competing curves disagree the most (interior or short extrapolation)."""
    if len(pool) < 2:
        return None

    x_min, x_max = min(xs), max(xs)
    span = x_max - x_min
    pad = max(1.0, span * 0.25)
    start, end = x_min - pad, x_max + pad
    samples = 49
    step = (end - start) / (samples - 1)

    best: dict[str, Any] | None = None
    for i in range(samples):
        x_val = round(start + i * step, 4)
        if any(abs(x_val - x0) < 1e-4 for x0 in xs):
            continue

        preds: list[dict[str, Any]] = []
        for cand in pool:
            try:
                y_val = cand["fn"](x_val)
                if math.isfinite(y_val) and abs(y_val) < 1e6:
                    preds.append(
                        {
                            "id": cand["id"],
                            "family": cand["family"],
                            "y": round(y_val, 4),
                        }
                    )
            except Exception:
                continue

        if len(preds) < 2:
            continue

        ys_pred = [p["y"] for p in preds]
        spread = round(max(ys_pred) - min(ys_pred), 4)
        if spread > 1e-3 and (best is None or spread > best["spread"]):
            best = {
                "x": x_val,
                "spread": spread,
                "region": "interior" if x_min <= x_val <= x_max else "extrapolation",
                "predictions": preds,
            }
    return best


def _build_generalized_family(
    base_expr: sp.Expr,
    pts: list[tuple[float, float]],
    var: sp.Symbol,
    variable: str,
) -> dict[str, Any] | None:
    """Construct f0(x) + k * g(x) * W(x), where W(x) = prod(x - x_i) vanishes on all nodes."""
    xs = [x for x, _ in pts]
    if len(pts) > 8 or len({round(x, 8) for x in xs}) != len(xs):
        return None

    param_name = "k" if variable != "k" else "c"
    k_sym = sp.Symbol(param_name, real=True)
    nodal = sp.Mul(*[(var - _to_num(x_val)) for x_val in xs])
    nodal_str = str(nodal)
    nodal_latex = sp.latex(nodal)

    variants_spec = [
        ("nodal_shift", f"Polynomial shift ({param_name}·W)", k_sym * nodal),
        ("linear_tilt", f"Linear tilt ({param_name}·{variable}·W)", k_sym * var * nodal),
        ("oscillatory", f"Sine wave ({param_name}·sin({variable})·W)", k_sym * sp.sin(var) * nodal),
    ]

    variants = []
    for vid, label, term in variants_spec:
        full_expr = base_expr + term
        variants.append(
            {
                "id": vid,
                "label": label,
                "param": param_name,
                "formula": str(full_expr),
                "latex": sp.latex(full_expr),
            }
        )

    return {
        "param": param_name,
        "base_formula": str(base_expr),
        "base_latex": sp.latex(base_expr),
        "nodal_formula": nodal_str,
        "nodal_latex": nodal_latex,
        "general_formula": f"{base_expr} + {param_name}*g({variable})*{nodal_str}",
        "general_latex": f"{sp.latex(base_expr)} + {param_name}\\,g({sp.latex(var)})\\,{nodal_latex}",
        "variants": variants,
    }


def discover_pattern(
    points: list[dict[str, Any]],
    variable: str = "x",
) -> dict[str, Any]:
    """Return competing candidate curves, exact Lagrange interpolant, and the generalized family."""
    pts: list[tuple[float, float]] = []
    for p in points:
        y = p.get("y")
        x = p.get("x")
        if x is None or y is None or p.get("status") == "error":
            continue
        xf, yf = float(x), float(y)
        if math.isfinite(xf) and math.isfinite(yf):
            pts.append((xf, yf))

    pts.sort(key=lambda item: item[0])
    if len(pts) < 3:
        raise ValueError("Provide at least 3 valid (x, y) points to discover patterns.")

    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    unique_xs = len({round(x, 8) for x in xs}) == len(xs)
    y_scale = max(1.0, max(abs(y) for y in ys))
    var = sp.Symbol(variable, real=True)
    seq_hint = _detect_sequence_hint(pts)

    candidates: list[dict[str, Any]] = []

    def register(family: str, expr: sp.Expr, fn: Callable[[float], float], complexity: int) -> None:
        res = _eval_candidate(pts, fn)
        if res is None:
            return
        max_err, count = res
        rel_err = max_err / y_scale
        candidates.append(
            {
                "family": family,
                "expr": sp.simplify(expr),
                "fn": fn,
                "max_error": round(max_err, 6),
                "rel_error": rel_err,
                "matched_points": count,
                "complexity": complexity,
                "exact": rel_err < 1e-3,
            }
        )

    for deg in range(0, 5):
        feats = [[x**p for p in range(deg + 1)] for x in xs]
        coeffs = _ols_fit(feats, ys)
        if coeffs is None:
            continue
        expr = sum(_to_num(c) * (var**p) for p, c in enumerate(coeffs))
        nz = max(1, sum(1 for c in coeffs if c != 0.0))
        register(
            f"polynomial_deg_{deg}",
            expr,
            lambda x, cs=coeffs: sum(c * (x**p) for p, c in enumerate(cs)),
            nz,
        )

    if all(abs(x) > 1e-8 for x in xs):
        for power, fam in ((1, "inverse"), (2, "inverse_square")):
            coeffs = _ols_fit([[1.0, 1.0 / (x**power)] for x in xs], ys)
            if coeffs is not None:
                c0, c1 = coeffs
                register(
                    fam,
                    _to_num(c0) + _to_num(c1) / (var**power),
                    lambda x, a=c0, b=c1, p=power: a + b / (x**p),
                    sum(1 for c in coeffs if c != 0.0) + 1,
                )

    for num_deg, fam in ((1, "rational_1_1"), (2, "rational_2_1")):
        feats = [[x**p for p in range(num_deg + 1)] + [-y] for x, y in pts]
        targets = [x * y for x, y in pts]
        sol = _ols_fit(feats, targets)
        if sol is None:
            continue
        p_coeffs, q0 = sol[:-1], sol[-1]
        num_expr = sum(_to_num(c) * (var**p) for p, c in enumerate(p_coeffs))
        expr = num_expr / (var + _to_num(q0))
        nz = sum(1 for c in sol if c != 0.0) + 2
        register(
            fam,
            expr,
            lambda x, ps=p_coeffs, q=q0: sum(c * (x**p) for p, c in enumerate(ps)) / (x + q),
            nz,
        )

    if all(x >= 0 for x in xs):
        coeffs = _ols_fit([[1.0, math.sqrt(x)] for x in xs], ys)
        if coeffs is not None:
            c0, c1 = coeffs
            register(
                "sqrt",
                _to_num(c0) + _to_num(c1) * sp.sqrt(var),
                lambda x, a=c0, b=c1: a + b * math.sqrt(x),
                sum(1 for c in coeffs if c != 0.0) + 1,
            )

    if all(x > 1e-8 for x in xs):
        coeffs = _ols_fit([[1.0, math.log(x)] for x in xs], ys)
        if coeffs is not None:
            c0, c1 = coeffs
            register(
                "logarithmic",
                _to_num(c0) + _to_num(c1) * sp.log(var),
                lambda x, a=c0, b=c1: a + b * math.log(x),
                sum(1 for c in coeffs if c != 0.0) + 1,
            )

    if all(y > 1e-9 for y in ys) or all(y < -1e-9 for y in ys):
        sign = 1.0 if ys[0] > 0 else -1.0
        coeffs = _ols_fit([[1.0, x] for x in xs], [math.log(abs(y)) for y in ys])
        if coeffs is not None:
            c0, c1 = coeffs
            amp = _clean_coeff(sign * math.exp(c0))
            base = _clean_coeff(math.exp(c1))
            if base > 0 and amp != 0:
                if abs(base - math.e) < 1e-3:
                    expr = _to_num(amp) * sp.exp(var)
                    fn = lambda x, a=amp: a * math.exp(x)
                else:
                    expr = _to_num(amp) * (_to_num(base) ** var)
                    fn = lambda x, a=amp, b=base: a * (b**x)
                register("exponential", expr, fn, 3)

    if all(x > 1e-8 for x in xs) and (all(y > 1e-9 for y in ys) or all(y < -1e-9 for y in ys)):
        sign = 1.0 if ys[0] > 0 else -1.0
        coeffs = _ols_fit([[1.0, math.log(x)] for x in xs], [math.log(abs(y)) for y in ys])
        if coeffs is not None:
            c0, k = coeffs
            amp = _clean_coeff(sign * math.exp(c0))
            if amp != 0:
                register(
                    "power_law",
                    _to_num(amp) * (var ** _to_num(k)),
                    lambda x, a=amp, p=k: a * (x**p),
                    3,
                )

    for freq, fam in ((1, "trig_1x"), (2, "trig_2x")):
        coeffs = _ols_fit([[1.0, math.sin(freq * x), math.cos(freq * x)] for x in xs], ys)
        if coeffs is not None:
            c0, c1, c2 = coeffs
            expr = _to_num(c0) + _to_num(c1) * sp.sin(freq * var) + _to_num(c2) * sp.cos(freq * var)
            nz = sum(1 for c in coeffs if c != 0.0) + 1
            register(
                fam,
                expr,
                lambda x, a=c0, b=c1, c=c2, w=freq: a + b * math.sin(w * x) + c * math.cos(w * x),
                nz,
            )

    lagrange_expr: sp.Expr | None = None
    if unique_xs and len(pts) <= 8:
        try:
            sym_pts = [(_to_num(x_val), _to_num(y_val)) for x_val, y_val in pts]
            lagrange_expr = sp.expand(sp.interpolate(sym_pts, var))
            register(
                "lagrange_interpolant",
                lagrange_expr,
                _make_expr_fn(lagrange_expr, var),
                len(pts) + 2,
            )
        except Exception:
            lagrange_expr = None

    if not candidates:
        return {
            "found": False,
            "unique": False,
            "exact": False,
            "formula": None,
            "latex": None,
            "family": None,
            "max_error": None,
            "matched_points": 0,
            "input_points": [{"x": x, "y": y} for x, y in pts],
            "sequence_hint": seq_hint,
            "hazards": [],
            "candidates": [],
            "generalized_family": None,
            "separating_point": None,
            "voice_summary": "No matching curve found in the current library. Try deep discovery with PySR later.",
        }

    deduped = _deduplicate_candidates(candidates)
    exact_hits = [c for c in deduped if c["exact"]]
    approx_hits = [c for c in deduped if not c["exact"]][:3]
    selected_pool = exact_hits + approx_hits

    public_candidates: list[dict[str, Any]] = []
    for idx, cand in enumerate(selected_pool):
        cand_id = f"c{idx + 1}"
        cand["id"] = cand_id
        cand_hazards = find_domain_hazards(cand["expr"], domain="real")
        public_candidates.append(
            {
                "id": cand_id,
                "family": cand["family"],
                "formula": str(cand["expr"]),
                "latex": sp.latex(cand["expr"]),
                "exact": cand["exact"],
                "max_error": cand["max_error"],
                "matched_points": cand["matched_points"],
                "complexity": cand["complexity"],
                "hazards": cand_hazards,
            }
        )

    best = selected_pool[0]
    best_hazards = public_candidates[0]["hazards"]
    base_for_family = best["expr"] if best["exact"] else (lagrange_expr or best["expr"])
    generalized = _build_generalized_family(base_for_family, pts, var, variable)

    comp_pool = exact_hits[:6] if len(exact_hits) >= 2 else selected_pool[:4]
    separating = _find_separating_point(comp_pool, xs)

    if len(exact_hits) > 1:
        sep_note = (
            f" Test {variable} = {separating['x']} to separate them (spread {separating['spread']})."
            if separating
            else ""
        )
        voice = (
            f"{len(exact_hits)} distinct formulas match all {best['matched_points']} points "
            f"(simplest: {best['expr']}). A finite set of points does not uniquely determine a curve.{sep_note}"
        )
    elif len(exact_hits) == 1:
        hazard_note = f" Note: watch out for {best_hazards[0]['condition']}." if best_hazards else ""
        voice = (
            f"1 library hypothesis matches all {best['matched_points']} points: {best['expr']} ({best['family']}). "
            f"Use the generalized family with W({variable}) to explore infinitely many other matching curves.{hazard_note}"
        )
    else:
        voice = f"No exact library match. Closest hypothesis is {best['expr']} (max error {best['max_error']})."

    return {
        "found": True,
        "unique": False,
        "exact": best["exact"],
        "formula": str(best["expr"]),
        "latex": sp.latex(best["expr"]),
        "family": best["family"],
        "max_error": best["max_error"],
        "matched_points": best["matched_points"],
        "input_points": [{"x": x, "y": y} for x, y in pts],
        "sequence_hint": seq_hint,
        "hazards": best_hazards,
        "candidates": public_candidates,
        "generalized_family": generalized,
        "separating_point": separating,
        "voice_summary": voice,
    }
