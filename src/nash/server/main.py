from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from nash import NASH

from .schemas import ModelOption, ScoreRequest


MODEL_OPTIONS = [
    ModelOption(
        id="bert-base-uncased",
        label="baseline: bert-base-uncased",
        backend="bertscore",
    ),
    ModelOption(
        id="ProsusAI/finbert",
        label="baseline: FinBERT",
        backend="bertscore",
    ),
    ModelOption(
        id="sentence-transformers/all-MiniLM-L6-v2",
        label="all-MiniLM-L6-v2",
    ),
]
DEFAULT_BASELINES = MODEL_OPTIONS

app = FastAPI(title="NASH DEMO API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
        "https://cnclabs.github.io",
        *[origin for origin in os.environ.get("NASH_CORS_ORIGINS", "").split(",") if origin],
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
    }


@app.get("/api/models", response_model=list[ModelOption])
def models() -> list[ModelOption]:
    return MODEL_OPTIONS


@app.post("/api/explain")
def explain(request: ScoreRequest) -> dict[str, Any]:
    if request.baselines:
        return _compare_baselines(request)

    try:
        metric = _metric(request.model_name, request.backend, request.threshold)
        trace = metric.explain(request.sentence1, request.sentence2)
        trace["metadata"] = {
            "source": "live",
            "model_name": request.model_name,
            "backend": request.backend,
        }
        return trace
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict")
def predict(request: ScoreRequest) -> dict[str, Any]:
    return explain(request)


@lru_cache(maxsize=8)
def _metric(model_name: str, backend: str, threshold: float | None) -> NASH:
    return NASH(model_name=model_name, backend=backend, threshold=threshold)


def _compare_baselines(request: ScoreRequest) -> dict[str, Any]:
    baselines = request.baselines or DEFAULT_BASELINES
    traces = []
    rows = []

    for baseline in baselines:
        baseline_request = request.model_copy(
            update={
                "model_name": baseline.id,
                "backend": baseline.backend,
                "baselines": None,
            }
        )
        trace = explain(baseline_request)
        trace["metadata"] = {
            **trace.get("metadata", {}),
            "baseline_id": baseline.id,
            "baseline_label": baseline.label,
            "model_name": baseline.id,
            "backend": baseline.backend,
        }
        traces.append(trace)
        rows.append(_comparison_row(trace, baseline))

    return {
        "input": {
            "sentence1": request.sentence1,
            "sentence2": request.sentence2,
        },
        "rows": rows,
        "traces": traces,
        "selected_trace": traces[0] if traces else None,
    }


def _comparison_row(trace: dict[str, Any], baseline: ModelOption) -> dict[str, Any]:
    return {
        "baseline_id": baseline.id,
        "baseline_label": baseline.label,
        "backend": baseline.backend,
        "baseline_score": float(trace["baseline_comparison"]["baseline_score"]),
        "nash_score": float(trace["baseline_comparison"]["nash_score"]),
        "numeric_score": float(trace["numeric_similarity"]["score"]),
        "text_score": float(trace["textual_similarity"]["score"]),
        "source": str(trace.get("metadata", {}).get("source", "live")),
    }
