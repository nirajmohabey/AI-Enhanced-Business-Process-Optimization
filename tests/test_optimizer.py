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
