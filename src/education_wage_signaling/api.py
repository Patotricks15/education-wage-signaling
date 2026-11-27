"""FastAPI service: health check and wage prediction from the fitted trends."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from education_wage_signaling.data import (
    EDU_LEVELS,
    FIRST_YEAR,
    GROUPS,
    LAST_YEAR,
    load_wages,
    to_long,
    validate_wages,
)
from education_wage_signaling.model import fit_trends, predict_log_wage

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "wages_by_education.csv"

EducationLevel = Literal[
    "less_than_hs", "high_school", "some_college", "bachelors_degree", "advanced_degree"
]
Group = Literal["all", "men", "women", "white", "black", "hispanic"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    education: EducationLevel
    year: StrictInt = Field(ge=FIRST_YEAR, le=LAST_YEAR)
    group: Group = "all"


class PredictResponse(BaseModel):
    education: str
    group: str
    year: int
    predicted_hourly_wage: float
    premium_vs_high_school_pct: float
    trend_r2: float
    note: str


def create_app(df: pd.DataFrame | None = None, data_path: Path | str | None = None) -> FastAPI:
    """Build the app. Trends are fitted once, from `df` if given, else from the CSV on disk."""
    if df is None:
        path = Path(data_path or os.environ.get("EWS_DATA_PATH", DEFAULT_DATA_PATH))
        wide = load_wages(path)
    else:
        wide = validate_wages(df)
    trends = fit_trends(to_long(wide))

    app = FastAPI(
        title="Education wage premia",
        description="Descriptive trend predictions from aggregated wage data. Not a causal test of signalling.",
        version="0.1.0",
    )
    app.state.trends = trends

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "groups": list(GROUPS), "levels": list(EDU_LEVELS)}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        trends_df = request.app.state.trends
        log_w = predict_log_wage(trends_df, req.group, req.education, req.year)
        log_hs = predict_log_wage(trends_df, req.group, "high_school", req.year)
        r2 = float(
            trends_df[(trends_df["group"] == req.group) & (trends_df["level"] == req.education)]["r2"].iloc[0]
        )
        return PredictResponse(
            education=req.education,
            group=req.group,
            year=req.year,
            predicted_hourly_wage=round(math.exp(log_w), 4),
            premium_vs_high_school_pct=round(100 * (math.exp(log_w - log_hs) - 1), 2),
            trend_r2=round(r2, 4),
            note="Log-linear time trend fitted to aggregated data; no experience term; descriptive only.",
        )

    return app
