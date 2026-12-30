from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from censeo.api.engine import UnderwritingEngine
from censeo.api.schemas import HealthResponse, LoanApplicationRequest, UnderwriteResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = UnderwritingEngine()
    try:
        yield
    finally:
        app.state.engine = None


app = FastAPI(
    title="Censeo Credit Underwriting Engine",
    version="0.1.0",
    description="Real-time credit risk API: Monotonic LightGBM + Platt/Venn-ABERS + Mondrian Conformal + SR 26-2 Policy Gate + Grouped TreeSHAP + Vasicek Survival ECL.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    engine: UnderwritingEngine = request.app.state.engine
    return HealthResponse(**engine.health_info())


@app.post("/v1/underwrite", response_model=UnderwriteResponse)
def underwrite(payload: LoanApplicationRequest, request: Request) -> UnderwriteResponse:
    engine: UnderwritingEngine = request.app.state.engine
    return UnderwriteResponse(**engine.underwrite(payload.model_dump()))