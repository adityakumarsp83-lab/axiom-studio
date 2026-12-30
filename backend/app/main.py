from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.engines.analysis import analyze_curve_flow
from app.engines.jarvis import get_jarvis_status, run_jarvis
from app.engines.pattern import discover_pattern
from app.engines.router import execute_command
from app.engines.watchdog import DomainType, run_example_sweep, verify_step

app = FastAPI(title="Axiom Studio Engine", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class VerifyStepRequest(BaseModel):
    before: str = Field(..., examples=["x^2 = 4"])
    after: str = Field(..., examples=["x = 2"])
    domain: DomainType = "real"


class SweepRequest(BaseModel):
    expression: str = Field(..., examples=["sqrt(x)"])
    variable: str = "x"
    start: float = -4.0
    end: float = 4.0
    steps: int = Field(9, ge=2, le=500)
    params: dict[str, float] = Field(default_factory=dict)
    domain: DomainType = "real"


class PointInput(BaseModel):
    x: float | None = Field(default=None, examples=[0])
    y: float | None = Field(default=None, examples=[3])
    status: str = Field(default="ok", examples=["ok"])


class DiscoverPatternRequest(BaseModel):
    points: list[PointInput]
    variable: str = "x"

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "points": [
                        {"x": 0, "y": 3, "status": "ok"},
                        {"x": 1, "y": 6, "status": "ok"},
                        {"x": 2, "y": 12, "status": "ok"},
                        {"x": 3, "y": 24, "status": "ok"},
                        {"x": 4, "y": 48, "status": "ok"},
                    ],
                    "variable": "x",
                }
            ]
        }
    }


class CommandRequest(BaseModel):
    command: str = Field(..., examples=["What if a becomes -2 and b is 3?"])
    expression: str = "a * x^2 / (x - b)"
    variable: str = "x"
    params: dict[str, float] = Field(default_factory=lambda: {"a": 1.0, "b": 2.0})
    k: float = 0.05
    domain: DomainType = "real"
    start: float = -5.0
    end: float = 5.0
    steps: int = Field(41, ge=2, le=500)


class AnalyzeRequest(BaseModel):
    target: str = "both"
    expression: str = "a * x^2 / (x - b)"
    variable: str = "x"
    params: dict[str, float] = Field(default_factory=lambda: {"a": 1.0, "b": 2.0})
    start: float = -5.0
    end: float = 5.0
    domain: DomainType = "real"
    discover_result: dict[str, Any] | None = None


class JarvisRequest(BaseModel):
    command: str = Field(..., examples=["add 3,5 point also and then show the equation and graph"])
    domain: DomainType = "real"
    pane2_tab: str = "sweep"
    before: str = "(x^2 - 9) / (x - 3)"
    after: str = "x + 3"
    expression: str = "a * x^2 / (x - b)"
    variable: str = "x"
    params: dict[str, float] = Field(default_factory=lambda: {"a": 1.0, "b": 2.0})
    k: float = 0.05
    start: float = -5.0
    end: float = 5.0
    steps: int = Field(41, ge=2, le=500)
    input_points: list[PointInput] = Field(default_factory=list)
    discover_result: dict[str, Any] | None = None


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "sympy+z3", "version": "0.3.0"}


@app.get("/api/v1/assistant/status")
def api_assistant_status():
    return get_jarvis_status()


@app.post("/api/v1/watchdog/verify-step")
def api_verify_step(req: VerifyStepRequest):
    try:
        return verify_step(req.before, req.after, domain=req.domain)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Parse/verification error: {exc}") from exc


@app.post("/api/v1/examples/sweep")
def api_example_sweep(req: SweepRequest):
    try:
        return run_example_sweep(
            expr_str=req.expression,
            variable=req.variable,
            start=req.start,
            end=req.end,
            steps=req.steps,
            params=req.params,
            domain=req.domain,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Sweep error: {exc}") from exc


@app.post("/api/v1/patterns/discover")
def api_discover_pattern(req: DiscoverPatternRequest):
    try:
        raw_points = [p.model_dump() for p in req.points]
        return discover_pattern(raw_points, variable=req.variable)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Pattern discovery error: {exc}") from exc


@app.post("/api/v1/analysis/curve-flow")
def api_analyze_curve_flow(req: AnalyzeRequest):
    try:
        return analyze_curve_flow(
            target=req.target,
            expression=req.expression,
            variable=req.variable,
            params=req.params,
            start=req.start,
            end=req.end,
            domain=req.domain,
            discover_result=req.discover_result,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Analysis error: {exc}") from exc


@app.post("/api/v1/assistant/command")
def api_assistant_command(req: CommandRequest):
    try:
        return execute_command(
            command=req.command,
            expression=req.expression,
            variable=req.variable,
            params=req.params,
            k=req.k,
            domain=req.domain,
            start=req.start,
            end=req.end,
            steps=req.steps,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Command error: {exc}") from exc


@app.post("/api/v1/assistant/jarvis")
def api_assistant_jarvis(req: JarvisRequest):
    try:
        raw_points = [p.model_dump() for p in req.input_points]
        return run_jarvis(
            command=req.command,
            domain=req.domain,
            pane2_tab=req.pane2_tab,
            before=req.before,
            after=req.after,
            expression=req.expression,
            variable=req.variable,
            params=req.params,
            k=req.k,
            start=req.start,
            end=req.end,
            steps=req.steps,
            input_points=raw_points,
            discover_result=req.discover_result,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Jarvis error: {exc}") from exc
