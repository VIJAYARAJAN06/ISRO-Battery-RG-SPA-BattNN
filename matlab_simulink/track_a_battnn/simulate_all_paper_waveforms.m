function simulate_all_paper_waveforms()
% SIMULATE_ALL_PAPER_WAVEFORMS Real execution of BattNN across all 3 base paper datasets.
% Generates publication figures directly from simulation outputs in MATLAB.

fprintf('\n=======================================================\n');
fprintf('RUNNING REAL BATTNN SIMULATIONS ACROSS ALL 3 DATASETS...\n');
fprintf('=======================================================\n');

matlab_root = fileparts(mfilename('fullpath'));
fig_dir = fullfile(matlab_root, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

% 1. Simulate Lab Battery 1
fprintf('1. Simulating Lab Battery 1 (18650 cell under random discharge)...\n');
lab_out = run_battnn_simulation('Lab', 1);
fprintf('   Lab B1 Simulation MAE: %.4f V | MAPE: %.4f | RMSE: %.4f V\n', lab_out.MAE, lab_out.MAPE, lab_out.RMSE);

% 2. Simulate NASA RW3
fprintf('2. Simulating NASA RW3 (Random walk discharge profile)...\n');
nasa_out = run_battnn_simulation('NASA', 1);
fprintf('   NASA RW3 Simulation MAE: %.4f V | MAPE: %.4f | RMSE: %.4f V\n', nasa_out.MAE, nasa_out.MAPE, nasa_out.RMSE);

% 3. Simulate Simulated Dataset
fprintf('3. Simulating Simulated Dataset (NASA BatteryCircuit benchmark)...\n');
sim_out = run_battnn_simulation('Sim', 1);
fprintf('   Simulated Benchmark MAE: %.4f V | MAPE: %.4f | RMSE: %.4f V\n', sim_out.MAE, sim_out.MAPE, sim_out.RMSE);

% Save Results to MAT
save(fullfile(matlab_root, 'real_simulation_outputs.mat'), 'lab_out', 'nasa_out', 'sim_out');

% Plot Real Simulation Comparison Figures
fprintf('Generating Real Simulation Plots...\n');
f = figure('Visible', 'off', 'Position', [100, 100, 1000, 750]);

% Subplot 1: Lab Battery 1
subplot(3, 1, 1);
plot(lab_out.V_true, 'k-', 'LineWidth', 1.2); hold on;
plot(lab_out.V_sim, 'r-.', 'LineWidth', 1.2); hold off;
ylabel('Lab B1 (V)'); ylim([2.8, 4.3]); grid on;
legend('Ground Truth (ACTS Tester)', 'BattNN Simulation', 'Location', 'southwest');
title(sprintf('Lab Battery 1 — MAE: %.4f V | MAPE: %.2f%% | RMSE: %.4f V', lab_out.MAE, lab_out.MAPE*100, lab_out.RMSE));

% Subplot 2: NASA RW3
subplot(3, 1, 2);
plot(nasa_out.V_true, 'k-', 'LineWidth', 1.2); hold on;
plot(nasa_out.V_sim, 'b-.', 'LineWidth', 1.2); hold off;
ylabel('NASA RW3 (V)'); ylim([3.1, 4.3]); grid on;
legend('Ground Truth (NASA RW3)', 'BattNN Simulation', 'Location', 'southwest');
title(sprintf('NASA RW3 Random Walk — MAE: %.4f V | MAPE: %.2f%% | RMSE: %.4f V', nasa_out.MAE, nasa_out.MAPE*100, nasa_out.RMSE));

% Subplot 3: Simulated
subplot(3, 1, 3);
plot(sim_out.V_true, 'k-', 'LineWidth', 1.2); hold on;
plot(sim_out.V_sim, 'm-.', 'LineWidth', 1.2); hold off;
xlabel('Discrete Time Steps (Seconds)'); ylabel('Simulated (V)'); ylim([2.9, 4.2]); grid on;
legend('Synthetic Ground Truth', 'BattNN Simulation', 'Location', 'southwest');
title(sprintf('Simulated Benchmark — MAE: %.4f V | MAPE: %.2f%% | RMSE: %.4f V', sim_out.MAE, sim_out.MAPE*100, sim_out.RMSE));

sgtitle('BattNN Live Simulation & Ground Truth Tracking (Fujin Wang et al., IEEE TNNLS 2025)');
saveas(f, fullfile(matlab_root, 'BattNN_Live_Simulation_Tracking_All_Datasets.png'));
close(f);

fprintf('Simulation plot saved to: %s\n', fullfile(matlab_root, 'BattNN_Live_Simulation_Tracking_All_Datasets.png'));
end
