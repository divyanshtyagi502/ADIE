from pydantic import BaseModel
from typing import Any


class QueryIn(BaseModel):
    sql: str


class AnalyzeOut(BaseModel):
    features: dict[str, Any]
    actual_execution_time_ms: float | None
    planning_time_ms: float | None
    cardinality_misestimation_ratio: float | None


class PredictOut(BaseModel):
    features: dict[str, Any]
    predicted_time_ms: float
    risk_flag: bool
    observation_id: int


class Suggestion(BaseModel):
    severity: str  # "info" | "warning" | "high"
    message: str


class SuggestOut(BaseModel):
    predicted_time_ms: float
    risk_flag: bool
    observation_id: int
    suggestions: list[Suggestion]


class FeedbackIn(BaseModel):
    observation_id: int
    actual_time_ms: float


class HistoryRow(BaseModel):
    query: str
    calls: int
    mean_exec_time_ms: float
    total_exec_time_ms: float


class OptimizeCandidate(BaseModel):
    relation: str
    column: str
    selectivity: float | None
    reason: str
    applied: bool


class OptimizeOut(BaseModel):
    actual_time_before_ms: float | None
    actual_time_after_ms: float | None
    speedup_factor: float | None
    root_node_before: str
    root_node_after: str
    indexes_applied: list[str]
    candidates_considered: list[OptimizeCandidate]
