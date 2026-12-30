import pytest

from decision_engine.optimizer import ProcessOptimizer
from decision_engine.recommendations import StructuredRecommendationEngine


class SyntheticModel:
    def __init__(self):
        self.batch_sizes = []

    def predict_primary(self, frame):
        self.batch_sizes.append(len(frame))
        return (frame["Duration_Hours"] + frame["Error_Rate"]).to_numpy()


WIDE = {"duration_bounds": (1.0, 24.0), "error_bounds": (0.0, 15.0)}
STATS = {"Duration_Hours": {"min": 1, "max": 24}, "Error_Rate": {"min": 0, "max": 15}}


def test_grid_uses_one_prediction_including_baseline():
    model = SyntheticModel()
    optimizer = ProcessOptimizer(model, reference_stats=STATS)
    result = optimizer.minimize_cost("Task", 20, 8)
    assert result["recommended_duration_hours"] == 15
    assert result["recommended_error_rate"] == 6
    assert result["reference_state"] == {"duration_hours": 20, "error_rate": 8, "predicted_cost": 28}
    assert result["business_metrics"]["modeled_cost_reduction_pct"] == 25
    assert model.batch_sizes == [577]

    target = optimizer.target_cost("Task", 16, 1, 15, grid_d=24, grid_e=16)
    assert target["recommended"]["duration_hours"] == 1
    assert target["recommended"]["error_rate"] == 15
    assert model.batch_sizes == [577, 385]


@pytest.mark.parametrize("duration, error", [(1, 0), (3, 1), (20, 10)])
@pytest.mark.parametrize("reduction", [10, 25, 90])
def test_plan_stays_within_reach_of_the_current_state(duration, error, reduction):
    result = ProcessOptimizer(SyntheticModel()).minimize_cost("Task", duration, error, reduction)
    keep = 1 - reduction / 100
    assert max(1, duration * keep) - 0.01 <= result["recommended_duration_hours"] <= duration
    assert error * keep - 0.01 <= result["recommended_error_rate"] <= error


def test_current_state_is_kept_when_nothing_is_cheaper():
    class ShorterCostsMore:
        def predict_primary(self, frame):
            return (100 - frame["Duration_Hours"] - frame["Error_Rate"]).to_numpy()

    result = ProcessOptimizer(ShorterCostsMore()).minimize_cost("Task", 10, 5)
    assert result["improvement_found"] is False
    assert (result["recommended_duration_hours"], result["recommended_error_rate"]) == (10, 5)
    assert result["business_metrics"]["modeled_cost_reduction_pct"] == 0


@pytest.mark.parametrize("duration, error", [(24, 5), (0.5, 5), (10, 11)])
def test_states_outside_the_training_data_are_rejected(duration, error):
    optimizer = ProcessOptimizer(SyntheticModel())
    with pytest.raises(ValueError, match="outside the training data"):
        optimizer.minimize_cost("Task", duration, error)
    with pytest.raises(ValueError, match="outside the training data"):
        optimizer.target_cost("Task", 100, duration, error)


def test_unreachable_target_is_reported():
    optimizer = ProcessOptimizer(SyntheticModel())
    result = optimizer.target_cost("Task", 1000, 5, 5, **WIDE)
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
        ProcessOptimizer(SyntheticModel()).target_cost("Task", 10, 5, 5, **bounds)


def importance(duration, error):
    return [{"feature": name, "importance_mean": mean, "importance_std": 0.05}
            for name, mean in (("Duration_Hours", duration), ("Error_Rate", error))]


@pytest.mark.parametrize("error_importance, error_saving", [(-0.03, None), (0.5, 300)])
def test_savings_come_from_the_model(error_importance, error_saving):
    stats = {"Duration_Hours": {"mean": 10}, "Error_Rate": {"mean": 5}}
    engine = StructuredRecommendationEngine(stats, importance(1.0, error_importance))

    def cost(duration, error):
        return duration * 50 + error * 100

    recs = {r["id"]: r for r in engine.recommend("Task", 15, 8, cost(15, 8), cost_at=cost)}
    assert recs["reduce_error_rate"]["estimated_impact_usd"] == error_saving
    assert recs["compress_cycle_time"]["estimated_impact_usd"] == 250
    assert not any("confidence" in r for r in recs.values())


def test_no_saving_without_a_model():
    recs = StructuredRecommendationEngine().recommend("Task", 15, 8, 500, linear_baseline_cost=400)
    assert len(recs) == 4 and all(r["estimated_impact_usd"] is None for r in recs)
