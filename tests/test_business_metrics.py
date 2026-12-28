from __future__ import annotations

from decision_engine.business_metrics import BusinessMetricsCalculator


def test_throughput_proxy_relative_to_baseline_duration():
    calc = BusinessMetricsCalculator(hourly_value_usd=100)
    out = calc.compute(
        baseline_cost=1000,
        scenario_cost=800,
        baseline_duration_hours=10.0,
        scenario_duration_hours=8.0,
        baseline_error_rate=5.0,
        scenario_error_rate=4.0,
    )
    assert out["modeled_throughput_improvement_pct"] == 25.0
    assert out["modeled_efficiency_gain_pct"] == 20.0


def test_same_inputs_zero_duration_efficiency():
    calc = BusinessMetricsCalculator()
    out = calc.compare_models_same_inputs(
        linear_baseline_cost=500.0,
        primary_cost=450.0,
        duration_hours=8.0,
        error_rate=3.0,
    )
    assert out["modeled_efficiency_gain_pct"] == 0.0
    assert out["modeled_throughput_improvement_pct"] == 0.0
    assert out["modeled_cost_reduction_pct"] == 10.0


def test_zero_error_baseline_reports_points_not_a_percentage():
    out = BusinessMetricsCalculator().compute(1000, 1000, 10, 10, 0.0, 5.0)
    assert out["modeled_error_change_points"] == 5.0
    assert out["modeled_error_reduction_pct"] is None

    unchanged = BusinessMetricsCalculator().compute(1000, 1000, 10, 10, 0.0, 0.0)
    assert unchanged["modeled_error_change_points"] == 0.0
    assert unchanged["modeled_error_reduction_pct"] is None


def test_other_zero_baselines_are_undefined():
    out = BusinessMetricsCalculator().compute(0, 200, 0, 4, 5.0, 10.0)
    assert out["modeled_cost_reduction_pct"] is None
    assert out["modeled_efficiency_gain_pct"] is None
    assert out["modeled_throughput_improvement_pct"] is None
    assert out["modeled_hours_saved"] == -4
    assert out["modeled_error_reduction_pct"] == -100.0
