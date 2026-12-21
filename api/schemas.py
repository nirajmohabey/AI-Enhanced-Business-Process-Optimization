from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, UUID4, field_validator, model_validator


class NamedTask(BaseModel):
    task_name: str = Field(..., min_length=1, max_length=200)

    @field_validator("task_name")
    @classmethod
    def printable_task(cls, value: str) -> str:
        if not value.isprintable() or not value.strip():
            raise ValueError("Task name must contain printable text")
        return value.strip()


class PredictRequest(NamedTask):
    duration_hours: float = Field(..., gt=0, le=500)
    error_rate: float = Field(..., ge=0, le=100)


class ScenarioItem(BaseModel):
    duration_hours: float = Field(..., gt=0, le=500)
    error_rate: float = Field(..., ge=0, le=100)


class SimulateRequest(NamedTask):
    baseline_duration_hours: float = Field(..., gt=0, le=500)
    baseline_error_rate: float = Field(..., ge=0, le=100)
    scenarios: List[ScenarioItem] = Field(..., min_length=1, max_length=32)


class OptimizeRequest(NamedTask):
    mode: Literal["minimize_cost", "target_cost"] = "minimize_cost"
    current_duration_hours: Optional[float] = Field(None, gt=0, le=500)
    current_error_rate: Optional[float] = Field(None, ge=0, le=100)
    target_cost: Optional[float] = Field(None, ge=0, le=1_000_000)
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
    prediction_id: UUID4
    actual_cost_usd: float = Field(..., ge=0, le=1_000_000, allow_inf_nan=False)
