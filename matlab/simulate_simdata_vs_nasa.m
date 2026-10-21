%% simulate_simdata_vs_nasa.m
% =========================================================================
% ISRO Battery Project: Exact SimData vs NASA Battery Simulation
% Uses the exact verified circuit parameters from BattNN get_args:
%   - SimData: V0=4.183V, VEOD=3.0V, qMax=7856.32C, Rp=10000 Ohm, Rs=0.1 Ohm, Csp=10F, Cs=400F
%   - NASA:    V0=4.200V, VEOD=3.2V, qMax=8000.00C, Rp=1000 Ohm,  Rs=0.5 Ohm, Csp=15F, Cs=500F
% =========================================================================

clear; clc; close all;

fprintf('=================================================================\n');
fprintf('  Simulating SimData vs NASA Battery Datasets with Exact Parameters\n');
fprintf('=================================================================\n\n');

% Time vector: 0 to 120 seconds
dt = 1.0;
time = 0:dt:120;
N = length(time);

% Pulse discharge load current: 2.0 A (active from t=10s to 80s)
current = zeros(1, N);
current(11:81) = 2.0;

% -------------------------------------------------------------------------
% 1. SIMDATA EXPERIMENT CONFIGURATION
% -------------------------------------------------------------------------
p_sim.V0 = 4.183;
p_sim.VEOD = 3.0;
p_sim.qMax = 7856.3254;
p_sim.Rp = 10000.0;
p_sim.Rs = 0.1;
p_sim.Csp = 10.0;
p_sim.Cs = 400.0;
p_sim.dt = dt;
p_sim.duration = 120;
p_sim.profile_type = 'custom';
p_sim.custom_current = current;
p_sim.capacity_Ah = p_sim.qMax / 3600.0;
p_sim.initial_soc = 1.0;

[~, ~, Vt_sim, soc_sim, Vb_sim, Rsp_sim] = battery_neural_simulator(p_sim);

% -------------------------------------------------------------------------
% 2. NASA EXPERIMENT CONFIGURATION
% -------------------------------------------------------------------------
p_nasa.V0 = 4.200;
p_nasa.VEOD = 3.2;
p_nasa.qMax = 8000.0000;
p_nasa.Rp = 1000.0;
p_nasa.Rs = 0.5;
p_nasa.Csp = 15.0;
p_nasa.Cs = 500.0;
p_nasa.dt = dt;
p_nasa.duration = 120;
p_nasa.profile_type = 'custom';
p_nasa.custom_current = current;
p_nasa.capacity_Ah = p_nasa.qMax / 3600.0;
p_nasa.initial_soc = 1.0;

[~, ~, Vt_nasa, soc_nasa, Vb_nasa, Rsp_nasa] = battery_neural_simulator(p_nasa);

% -------------------------------------------------------------------------
% 3. DISPLAY PERFORMANCE METRICS
% -------------------------------------------------------------------------
fprintf('SimData (Synthetic Simulation Benchmark):\n');
fprintf('  - Initial OCV          : %.3f V\n', Vb_sim(1));
fprintf('  - Min Voltage under Load: %.3f V\n', min(Vt_sim));
fprintf('  - Cutoff VEOD Threshold : %.3f V\n', p_sim.VEOD);
fprintf('  - Final SOC             : %.2f %%\n\n', soc_sim(end)*100);

fprintf('NASA (Real Hardware 18650 Cell Benchmark):\n');
fprintf('  - Initial OCV          : %.3f V\n', Vb_nasa(1));
fprintf('  - Min Voltage under Load: %.3f V (Higher Rs=0.5 causes larger drop)\n', min(Vt_nasa));
fprintf('  - Cutoff VEOD Threshold : %.3f V\n', p_nasa.VEOD);
fprintf('  - Final SOC             : %.2f %%\n\n', soc_nasa(end)*100);

% -------------------------------------------------------------------------
% 4. PLOT COMPARATIVE SIMULATION DASHBOARD
% -------------------------------------------------------------------------
hFig = figure('Name', 'BattNN: SimData vs NASA Battery Model Comparison', ...
              'Color', 'w', 'Position', [100, 80, 1050, 750]);

% Subplot 1: Applied Current
subplot(3, 1, 1);
plot(time, current, 'LineWidth', 2, 'Color', [0.1, 0.45, 0.85]);
grid on; ylabel('Current [A]', 'FontWeight', 'bold');
title('1. Common Applied Discharge Load Profile (2.0 A Pulse, 70s Duration)', 'FontWeight', 'bold');
ylim([-0.5, 3.0]);

% Subplot 2: Terminal Voltage Comparison & EOD Thresholds
subplot(3, 1, 2);
plot(time, Vt_sim, 'LineWidth', 2.2, 'Color', [0.2, 0.7, 0.3], 'DisplayName', 'SimData Battery (Rs = 0.1 \Omega)');
hold on;
plot(time, Vt_nasa, 'LineWidth', 2.2, 'Color', [0.85, 0.2, 0.2], 'DisplayName', 'NASA Battery (Rs = 0.5 \Omega)');
yline(p_sim.VEOD, ':', 'Color', [0.2, 0.7, 0.3], 'LineWidth', 1.8, 'DisplayName', 'SimData Cutoff VEOD = 3.0 V');
yline(p_nasa.VEOD, '--', 'Color', [0.85, 0.2, 0.2], 'LineWidth', 1.8, 'DisplayName', 'NASA Cutoff VEOD = 3.2 V');
grid on; ylabel('Voltage [V]', 'FontWeight', 'bold');
title('2. Predicted Terminal Voltage & Cutoff VEOD Comparison', 'FontWeight', 'bold');
legend('Location', 'southwest');
ylim([2.8, 4.3]);

% Subplot 3: State of Charge (SOC) Trajectory
subplot(3, 1, 3);
plot(time, soc_sim * 100, 'LineWidth', 2, 'Color', [0.2, 0.7, 0.3], 'DisplayName', 'SimData SOC (qMax = 7856 C)');
hold on;
plot(time, soc_nasa * 100, 'LineWidth', 2, 'Color', [0.85, 0.2, 0.2], 'DisplayName', 'NASA SOC (qMax = 8000 C)');
grid on; xlabel('Time [seconds]', 'FontWeight', 'bold');
ylabel('SOC [%]', 'FontWeight', 'bold');
title('3. State-of-Charge Decay Trajectories', 'FontWeight', 'bold');
legend('Location', 'southwest');

fprintf('Comparison waveforms plotted successfully!\n');
