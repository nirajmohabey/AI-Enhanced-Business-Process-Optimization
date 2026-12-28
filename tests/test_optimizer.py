import pytest

from decision_engine.optimizer import ProcessOptimizer


class SyntheticModel:
    def __init__(self):
        self.batch_sizes = []

    def predict_primary(self, frame):
        self.batch_sizes.append(len(frame))
        return (frame["Duration_Hours"] + frame["Error_Rate"]).to_numpy()


def test_grid_uses_one_prediction_including_baseline():
    model = SyntheticModel()
    optimizer = ProcessOptimizer(model)
    result = optimizer.minimize_cost("Task")
    assert result["recommended_duration_hours"] == 1
    assert result["recommended_error_rate"] == 0
    assert result["reference_state"]["predicted_cost"] == 31.5
    assert model.batch_sizes == [577]

    target = optimizer.target_cost("Task", 16, 1, 15, grid_d=24, grid_e=16)
    assert target["recommended"]["duration_hours"] == 1
    assert target["recommended"]["error_rate"] == 15
    assert model.batch_sizes == [577, 385]


def test_unreachable_target_is_reported():
    optimizer = ProcessOptimizer(SyntheticModel())
    result = optimizer.target_cost("Task", 1000, 5, 5)
    assert result["target_met"] is False
    assert result["searched_cost_range"] == {"min": 1.0, "max": 39.0}
    assert result["recommended"]["predicted_cost"] == 39.0
    assert optimizer.target_cost("Task", 20, 5, 5)["target_met"] is True


def test_tolerance_boundary_is_inclusive():
    class Flat:
        def predict_primary(self, frame):
            return (frame["Duration_Hours"] * 0 + 108).to_numpy()

    optimizer = ProcessOptimizer(Flat())
    assert optimizer.target_cost("Task", 100, 5, 5, tolerance_pct=8)["target_met"] is True
    assert optimizer.target_cost("Task", 100, 5, 5, tolerance_pct=7.9)["target_met"] is False


@pytest.mark.parametrize("bounds", [{"duration_bounds": (5, 1)}, {"duration_bounds": (0, 1)},
                                    {"error_bounds": (5, 1)}, {"error_bounds": (0, 101)}])
def test_impossible_bounds_are_rejected(bounds):
    with pytest.raises(ValueError):
        ProcessOptimizer(SyntheticModel()).minimize_cost("Task", **bounds)
