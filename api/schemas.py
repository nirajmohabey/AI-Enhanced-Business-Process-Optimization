from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class PredictRequest(BaseModel):
    task_name: str = Field(..., min_length=1, max_length=200)
    duration_hours: float = Field(..., gt=0, le=500)
    error_rate: float = Field(..., ge=0, le=100)


class ScenarioItem(BaseModel):
    duration_hours: float = Field(..., gt=0, le=500)
    error_rate: float = Field(..., ge=0, le=100)


class SimulateRequest(BaseModel):
    task_name: str
    baseline_duration_hours: float = Field(..., gt=0, le=500)
    baseline_error_rate: float = Field(..., ge=0, le=100)
    scenarios: List[ScenarioItem] = Field(default_factory=list, min_length=1, max_length=32)


class OptimizeRequest(BaseModel):
    mode: Literal["minimize_cost", "target_cost"] = "minimize_cost"
    task_name: str = Field(..., min_length=1, max_length=200)
    current_duration_hours: Optional[float] = None
    current_error_rate: Optional[float] = None
    target_cost: Optional[float] = None
    tolerance_pct: float = Field(8.0, ge=1, le=50)

    @model_validator(mode="after")
    def validate_mode_fields(self):
        if self.mode == "target_cost":
            if self.target_cost is None:
                raise ValueError("target_cost is required when mode is target_cost")
            if self.current_duration_hours is None or self.current_error_rate is None:
                raise ValueError("current_duration_hours and current_error_rate required for target_cost mode")
        return self


class FeedbackRequest(BaseModel):
    prediction_id: str
    actual_cost_usd: float = Field(..., ge=0)
