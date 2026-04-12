from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_config_yaml() -> Path:
    return _default_root() / "configs" / "default.yaml"


def load_ops_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BPO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=_default_root)
    config_yaml_path: Path = Field(default_factory=_default_config_yaml)
    log_level: str = "INFO"
    api_log_file: str = "api.log"
    raw_data_filename: str = "business_process_data.csv"
    primary_model: str = "random_forest"
    feedback_path: Optional[Path] = None
    predictions_log_path: Optional[Path] = None

    @property
    def data_raw_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def data_processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def artifact_dir(self) -> Path:
        return self.project_root / "models" / "artifacts"

    @property
    def monitoring_dir(self) -> Path:
        return self.project_root / "monitoring" / "data"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def resolved_api_log_path(self) -> Path:
        return self.logs_dir / self.api_log_file

    def resolved_feedback_path(self) -> Path:
        return self.feedback_path or (self.monitoring_dir / "feedback.jsonl")

    def resolved_predictions_log_path(self) -> Path:
        return self.predictions_log_path or (self.monitoring_dir / "predictions.jsonl")

    @model_validator(mode="after")
    def resolve_relative_paths(self) -> "Settings":
        if not self.config_yaml_path.is_absolute():
            self.config_yaml_path = (self.project_root / self.config_yaml_path).resolve()
        return self


def get_settings() -> Settings:
    return Settings()
