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
