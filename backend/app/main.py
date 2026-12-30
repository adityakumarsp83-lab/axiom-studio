from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.engines.pattern import discover_pattern
from app.engines.watchdog import DomainType, run_example_sweep, verify_step

app = FastAPI(title="Axiom Studio Engine", version="0.2.0")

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


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "sympy+z3", "version": "0.2.0"}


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
