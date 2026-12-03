"""
Engineering Monitoring Dashboard HTML Template
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

def get_dashboard_html_content() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RG-SPA BattNN Real-Time Battery Modeling Platform</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --card-bg: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent: #38bdf8;
            --accent-green: #34d399;
            --accent-amber: #fbbf24;
            --accent-rose: #f43f5e;
            --border: #334155;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
            margin: 0;
            padding: 20px;
        }
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
            padding-bottom: 15px;
            margin-bottom: 20px;
        }
        h1 { margin: 0; font-size: 1.5rem; color: var(--accent); }
        .badge {
            background-color: #0369a1;
            color: #e0f2fe;
            padding: 4px 10px;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .grid-kpi {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }
        .kpi-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 15px;
        }
        .kpi-title { font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 5px; }
        .kpi-value { font-size: 1.4rem; font-weight: bold; }
        .grid-charts {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }
        .chart-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 15px;
            min-height: 280px;
        }
        .panel {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 20px;
        }
        button {
            background: var(--accent);
            color: #0f172a;
            border: none;
            padding: 8px 16px;
            border-radius: 6px;
            font-weight: 600;
            cursor: pointer;
            margin-right: 8px;
        }
        button:hover { opacity: 0.9; }
        table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 10px; }
        th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); }
        th { color: var(--text-secondary); }
    </style>
</head>
<body>
    <header>
        <div>
            <h1>RG-SPA BattNN Real-Time Battery Modeling Platform</h1>
            <div style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 4px;">
                Dual-Polarization 2-RC Physics + Sparse Neural Residual Adaptation
            </div>
        </div>
        <div>
            <span id="runtime-status-badge" class="badge">INITIALIZING</span>
        </div>
    </header>

    <div class="grid-kpi">
        <div class="kpi-card">
            <div class="kpi-title">PREDICTED VOLTAGE</div>
            <div id="kpi-vpred" class="kpi-value">-- V</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">MEASURED VOLTAGE</div>
            <div id="kpi-vmeas" class="kpi-value">-- V</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">MEAN ABS ERROR (MAE)</div>
            <div id="kpi-mae" class="kpi-value" style="color: var(--accent-green);">-- mV</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">STATE OF CHARGE (SOC)</div>
            <div id="kpi-soc" class="kpi-value">-- %</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">INFERENCE LATENCY</div>
            <div id="kpi-latency" class="kpi-value">-- µs</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">ACTIVE CHECKPOINT</div>
            <div id="kpi-ckpt" class="kpi-value" style="font-size: 0.95rem; word-break: break-all;">--</div>
        </div>
    </div>

    <div class="panel">
        <div style="font-weight: 600; margin-bottom: 10px;">OPERATOR CONTROLS</div>
        <button onclick="startReplay()">Start CSV Replay</button>
        <button onclick="stepReplay()">Step 1 Sample</button>
        <button onclick="pauseRuntime()">Pause</button>
        <button onclick="resumeRuntime()">Resume</button>
        <button onclick="resetRuntime()">Reset State</button>
        <button onclick="startCalibration()">Trigger RG-SPA Calibration</button>
    </div>

    <div class="grid-charts">
        <div class="chart-card">
            <div style="font-weight: 600; margin-bottom: 10px;">Terminal Voltage: Predicted vs Measured vs Pure 2-RC</div>
            <canvas id="voltageChart"></canvas>
        </div>
        <div class="chart-card">
            <div style="font-weight: 600; margin-bottom: 10px;">Neural Residual Correction & Prediction Error (mV)</div>
            <canvas id="errorChart"></canvas>
        </div>
    </div>

    <div class="panel">
        <div style="font-weight: 600; margin-bottom: 10px;">RECENT TELEMETRY & PHYSICAL DIAGNOSTICS</div>
        <table>
            <thead>
                <tr>
                    <th>Sample ID</th>
                    <th>Time (s)</th>
                    <th>Current (A)</th>
                    <th>V_2RC (V)</th>
                    <th>Neural Delta (V)</th>
                    <th>V_Pred (V)</th>
                    <th>Measured (V)</th>
                    <th>Error (mV)</th>
                    <th>Diagnostics</th>
                </tr>
            </thead>
            <tbody id="telemetry-table-body">
                <tr><td colspan="9">Awaiting telemetry stream...</td></tr>
            </tbody>
        </table>
    </div>

    <script>
        const vCtx = document.getElementById('voltageChart').getContext('2d');
        const vChart = new Chart(vCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: 'Predicted (Hybrid)', borderColor: '#38bdf8', data: [], fill: false, tension: 0.1 },
                    { label: 'Measured', borderColor: '#34d399', data: [], borderDash: [4, 4], fill: false, tension: 0.1 },
                    { label: 'Pure 2-RC Physics', borderColor: '#94a3b8', data: [], fill: false, tension: 0.1 }
                ]
            },
            options: { responsive: true, maintainAspectRatio: false, animation: false }
        });

        const eCtx = document.getElementById('errorChart').getContext('2d');
        const eChart = new Chart(eCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: 'Error (mV)', borderColor: '#f43f5e', data: [], fill: false, tension: 0.1 },
                    { label: 'Neural Correction (mV)', borderColor: '#fbbf24', data: [], fill: false, tension: 0.1 }
                ]
            },
            options: { responsive: true, maintainAspectRatio: false, animation: false }
        });

        async function updateStatus() {
            try {
                const res = await fetch('/status');
                const data = await res.json();
                document.getElementById('runtime-status-badge').innerText = data.status;
                document.getElementById('kpi-mae').innerText = data.recent_mae_mv ? data.recent_mae_mv.toFixed(2) + ' mV' : '-- mV';
                document.getElementById('kpi-latency').innerText = data.mean_latency_us ? data.mean_latency_us.toFixed(1) + ' µs' : '-- µs';
                document.getElementById('kpi-ckpt').innerText = data.active_checkpoint_hash || '--';
            } catch(e) {}
        }

        async function pollTelemetry() {
            try {
                const res = await fetch('/telemetry/latest?limit=25');
                const samples = await res.json();
                if (!samples || samples.length === 0) return;

                const latest = samples[0];
                document.getElementById('kpi-vpred').innerText = latest.v_predicted_v.toFixed(3) + ' V';
                document.getElementById('kpi-vmeas').innerText = latest.measured_voltage_v ? latest.measured_voltage_v.toFixed(3) + ' V' : '-- V';
                document.getElementById('kpi-soc').innerText = (latest.soc_bounded * 100).toFixed(1) + ' %';

                // Update charts
                const ascSamples = [...samples].reverse();
                vChart.data.labels = ascSamples.map(s => s.timestamp_s.toFixed(1));
                vChart.data.datasets[0].data = ascSamples.map(s => s.v_predicted_v);
                vChart.data.datasets[1].data = ascSamples.map(s => s.measured_voltage_v);
                vChart.data.datasets[2].data = ascSamples.map(s => s.v_physics_2rc_v);
                vChart.update();

                eChart.data.labels = ascSamples.map(s => s.timestamp_s.toFixed(1));
                eChart.data.datasets[0].data = ascSamples.map(s => s.voltage_error_mv);
                eChart.data.datasets[1].data = ascSamples.map(s => s.neural_delta_v * 1000.0);
                eChart.update();

                // Update table
                const tbody = document.getElementById('telemetry-table-body');
                tbody.innerHTML = samples.slice(0, 10).map(s => `
                    <tr>
                        <td>${s.sample_id}</td>
                        <td>${s.timestamp_s.toFixed(1)}</td>
                        <td>${s.current_a.toFixed(2)}</td>
                        <td>${s.v_physics_2rc_v.toFixed(3)}</td>
                        <td>${(s.neural_delta_v * 1000.0).toFixed(1)}</td>
                        <td>${s.v_predicted_v.toFixed(3)}</td>
                        <td>${s.measured_voltage_v !== null ? s.measured_voltage_v.toFixed(3) : '--'}</td>
                        <td>${s.voltage_error_mv !== null ? s.voltage_error_mv.toFixed(2) : '--'}</td>
                        <td><span style="color: ${s.diagnostic_flags.length ? '#f43f5e' : '#34d399'}">${s.diagnostic_flags.join(', ') || 'NOMINAL'}</span></td>
                    </tr>
                `).join('');
            } catch(e) {}
        }

        async function startReplay() {
            await fetch('/replay/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({csv_path: 'custom_bms_pinn/datasets/BasePaper_Lab1.csv', dataset_id: 'BasePaper_Lab1'})
            });
        }
        async function stepReplay() { await fetch('/replay/step', { method: 'POST' }); }
        async function pauseRuntime() { await fetch('/runtime/pause', { method: 'POST' }); }
        async function resumeRuntime() { await fetch('/runtime/resume', { method: 'POST' }); }
        async function resetRuntime() { await fetch('/runtime/reset', { method: 'POST' }); }
        async function startCalibration() { await fetch('/adaptation/calibration', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({k_selected: 25}) }); }

        setInterval(updateStatus, 1000);
        setInterval(pollTelemetry, 1000);
    </script>
</body>
</html>
"""

