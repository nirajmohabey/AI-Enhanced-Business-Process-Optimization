document.getElementById('predictionForm').addEventListener('submit', async (event) => {
    event.preventDefault();

    const taskName = document.getElementById('task_name').value;
    const durationHours = parseFloat(document.getElementById('duration_hours').value);
    const errorRate = parseFloat(document.getElementById('error_rate').value);

    const payload = {
        task_name: taskName,
        duration_hours: durationHours,
        error_rate: errorRate
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || 'Prediction failed');
        }

        const data = await response.json();

        document.getElementById('result').classList.remove('hidden');
        document.getElementById('predictionId').textContent = data.prediction_id || 'Anonymous preview';
        document.getElementById('predictedCost').textContent = data.predicted_cost.toFixed(2);
        document.getElementById('linearCost').textContent = data.baseline_linear_cost.toFixed(2);
        document.getElementById('modelName').textContent = data.primary_model;

        const list = document.getElementById('recommendations');
        list.innerHTML = (data.recommendations || []).map((r) => {
            const impact = r.estimated_impact_usd != null
                ? ` · est. $${Number(r.estimated_impact_usd).toFixed(0)}`
                : '';
            const conf = r.confidence != null ? ` · conf ${r.confidence}` : '';
            return `<li><strong>${r.title}</strong> (${r.priority})${impact}${conf}<br><small>${r.rationale}</small></li>`;
        }).join('');

        const m = data.modeled_business_impact || {};
        const parts = [
            m.modeled_cost_reduction_pct != null ? `Cost vs linear baseline: ${m.modeled_cost_reduction_pct}%` : '',
            m.modeled_throughput_improvement_pct != null ? `Throughput (cycle-time proxy): ${m.modeled_throughput_improvement_pct}%` : '',
            m.disclaimer || ''
        ].filter(Boolean);
        document.getElementById('disclaimer').textContent = parts.join(' · ');
    } catch (error) {
        console.error('Error:', error);
        alert(error.message || 'An error occurred. Train models first if this is a fresh clone.');
    }
});
