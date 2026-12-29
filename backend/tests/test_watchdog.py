from app.engines.watchdog import run_example_sweep, verify_step


def test_singularity_hazard_caught():
    res = verify_step("(x^2 - 9) / (x - 3)", "x + 3", domain="real")
    assert res["valid"] is True
    assert len(res["hazards"]) == 1
    assert "3" in res["hazards"][0]["condition"]


def test_sqrt_and_log_domain_hazards():
    res_sqrt = verify_step("sqrt(x - 2)", "sqrt(x - 2)", domain="real")
    assert res_sqrt["valid"] is True
    assert len(res_sqrt["hazards"]) == 1

    res_log = verify_step("log(x)", "log(x)", domain="real")
    assert res_log["valid"] is True
    assert len(res_log["hazards"]) == 1


def test_z3_counterexample_and_denom_guard():
    res = verify_step("(x + 1)^2", "x^2 + 1", domain="real")
    assert res["valid"] is False
    assert res["counterexample"] is not None

    # Z3 must not pick x = 0 as a counterexample for 1/x vs 2/x
    res_rat = verify_step("1/x", "2/x", domain="real")
    assert res_rat["valid"] is False
    assert res_rat["counterexample"] is not None
    assert res_rat["counterexample"]["x"] != "0"


def test_trig_numerical_fallback_counterexample():
    res = verify_step("sin(x)^2 + cos(x)^2", "2", domain="real")
    assert res["valid"] is False
    assert res["counterexample"] is not None


def test_domain_assumptions_real_vs_positive():
    res_real = verify_step("sqrt(x^2)", "x", domain="real")
    assert res_real["valid"] is False

    res_pos = verify_step("sqrt(x^2)", "x", domain="positive")
    assert res_pos["valid"] is True


def test_complex_algebra_and_sweep():
    res = verify_step("(1 + i)^2", "2i", domain="complex")
    assert res["valid"] is True

    sweep_real = run_example_sweep("sqrt(x)", start=-4, end=4, steps=3, domain="real")
    assert sweep_real["points"][0]["status"] == "error"

    sweep_complex = run_example_sweep("sqrt(x)", start=-4, end=4, steps=3, domain="complex")
    assert sweep_complex["points"][0]["status"] == "ok"
    assert sweep_complex["points"][0]["y"] == 0.0
    assert sweep_complex["points"][0]["im"] == 2.0


def test_dropped_and_extraneous_roots():
    dropped = verify_step("x^2 = 4", "x = 2", domain="real")
    assert dropped["valid"] is False
    assert dropped["dropped_roots"] == "{-2}"

    extraneous = verify_step("sqrt(x) = -2", "x = 4", domain="real")
    assert extraneous["valid"] is False
    assert extraneous["extraneous_roots"] == "{4}"
