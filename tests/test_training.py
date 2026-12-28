import numpy as np
import pandas as pd
import pytest

from core.config import get_settings
from models import training
from models.evaluation import top_permutation_importance


@pytest.fixture(scope="module")
def frame():
    settings = get_settings()
    return pd.read_csv(settings.data_raw_dir / settings.raw_data_filename).head(1000)


def train(frame, path):
    path.mkdir()
    csv = path / "data.csv"
    frame.to_csv(csv, index=False)
    return training.run_training(csv, path / "artifacts")


def test_test_rows_cannot_change_the_selected_model(frame, tmp_path):
    from sklearn.model_selection import train_test_split

    _, test_index = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=42)
    changed = frame.copy()
    cost = changed.columns.get_loc("Cost_USD")
    changed.iloc[test_index, cost] = changed.iloc[test_index, cost].to_numpy()[::-1] * 3 + 100

    a, b = train(frame, tmp_path / "a"), train(changed, tmp_path / "b")
    assert a["n_test"] == len(test_index)
    assert a["metrics_test"] != b["metrics_test"]
    assert a["primary_model"] == b["primary_model"]
    assert a["metrics_validation"] == b["metrics_validation"]


def test_primary_follows_validation_even_when_test_disagrees(frame, tmp_path, monkeypatch):
    if not training._HAS_XGB:
        pytest.skip("Needs two candidates")
    calls = []
    # Validation scores come first (linear, forest, xgboost), then test scores.
    maes = iter([9, 1, 2, 9, 5, 1])

    def fake(y_true, y_pred):
        calls.append(len(y_true))
        return training_report(next(maes))

    def training_report(mae):
        from models.evaluation import EvalReport

        return EvalReport(mae=mae, rmse=mae, r2=0)

    monkeypatch.setattr(training, "evaluate_regressor", fake)
    manifest = train(frame, tmp_path / "x")
    assert manifest["primary_model"] == "random_forest"
    assert calls == [manifest["n_validation"]] * 3 + [manifest["n_test"]] * 3


def test_importance_uses_raw_input_names(frame, tmp_path):
    manifest = train(frame, tmp_path / "x")
    assert {f["feature"] for f in manifest["feature_importance"]} == {"Duration_Hours", "Error_Rate", "Task_Name"}


def test_importance_follows_the_column_that_matters():
    class TaskOnly:
        def fit(self, X, y=None):
            return self

        def predict(self, X):
            return (X["Task_Name"] == "slow").to_numpy() * 100.0

        def score(self, X, y):
            return -float(np.abs(self.predict(X) - y).mean())

    X = pd.DataFrame({"Duration_Hours": range(40), "Error_Rate": 1.0, "Task_Name": ["slow", "fast"] * 20})
    top = top_permutation_importance(TaskOnly(), X, TaskOnly().predict(X))
    assert top[0]["feature"] == "Task_Name"
    assert top[0]["importance_mean"] > 0 == top[1]["importance_mean"]
