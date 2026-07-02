from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    sentence1: str
    sentence2: str
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    backend: str = "sentence-transformer"
    baselines: list["ModelOption"] | None = None
    threshold: float | None = None
    static: bool | None = Field(default=None, description="Force static trace lookup when true.")
    allow_static_fallback: bool = Field(
        default=False,
        description="Allow live scoring failures to fall back to a static trace.",
    )


class ScoreResponse(BaseModel):
    baseline_score: float
    nash_score: float
    text_score: float
    numeric_score: float
    source: str


class ModelOption(BaseModel):
    id: str
    label: str
    backend: str = "sentence-transformer"
    requires_model_dependencies: bool = True


class BatchPair(BaseModel):
    sentence1: str
    sentence2: str


class BatchRequest(BaseModel):
    pairs: list[BatchPair]
    baseline: ModelOption | None = None
    static: bool | None = None


class TripletRequest(BaseModel):
    anchor: str
    positive: str
    negative: str
    baselines: list[ModelOption] | None = None
    static: bool | None = None


class SensitivityRequest(BaseModel):
    anchor: str
    variants: list[str]
    baseline: ModelOption | None = None
    static: bool | None = None
