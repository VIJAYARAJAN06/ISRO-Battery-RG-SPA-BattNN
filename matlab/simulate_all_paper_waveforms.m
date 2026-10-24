%% simulate_all_paper_waveforms.m
% =========================================================================
% ISRO Battery Project: MATLAB Waveform Simulation Suite
% Directly executes simulation on our newly trained BattNN neural weights
% and produces all waveforms across LabData, NASA Random Walk, and SimData.
% =========================================================================

clear; clc; close all;
fprintf('=================================================================\n');
fprintf('  MATLAB Waveform Simulation of Trained BattNN Model\n');
fprintf('=================================================================\n\n');

scriptDir = fileparts(mfilename('fullpath'));
weightsFile = fullfile(scriptDir, 'battnn_trained_weights.json');
outputDir = fullfile(scriptDir, '..', 'results', 'matlab_waveforms');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

fprintf('1. Loading trained neural weights: %s\n', weightsFile);
wRaw = fileread(weightsFile);
w = jsondecode(wRaw);

% Common Physical Constants (Wang et al. 2025 Table I)
dt = 1.0;
time_vec = 0:dt:150;
N = length(time_vec);

%% ------------------------------------------------------------------------
% Profile A: Dynamic Pulse Discharge (Lab Dataset Simulation)
%% ------------------------------------------------------------------------
I_lab = zeros(1, N);
I_lab(10:40) = 2.0;    % 2A discharge pulse
I_lab(50:90) = 4.0;    % 4A discharge pulse
I_lab(100:140) = 3.0;  % 3A discharge pulse

p_lab.capacity_Ah = 2.0;
p_lab.initial_soc = 1.0;
p_lab.dt = dt;
p_lab.duration = 150;
p_lab.profile_type = 'custom';
p_lab.custom_current = I_lab;
p_lab.V0 = 4.2;
p_lab.Rp = 6000.0;
p_lab.Rs = 1.0;
p_lab.Csp = 40.0;
p_lab.Cs = 800.0;

[t_l, curr_l, Vt_lab, soc_lab, Vb_lab, Rsp_lab] = battery_neural_simulator(p_lab);

% Save Fig A
fA = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 900, 600]);
subplot(3, 1, 1);
plot(t_l, curr_l, 'b-', 'LineWidth', 1.8); grid on;
ylabel('Current [A]', 'FontWeight', 'bold');
title('MATLAB Simulation Waveform 1: Lab Dataset Dynamic Load Profile I(t)');
subplot(3, 1, 2);
plot(t_l, Vt_lab, 'r-', 'LineWidth', 2.0); grid on;
ylabel('Voltage [V]', 'FontWeight', 'bold');
title('BattNN Terminal Voltage Output V_t(t)');
subplot(3, 1, 3);
plot(t_l, soc_lab, 'm-', 'LineWidth', 1.8); grid on;
ylabel('SOC', 'FontWeight', 'bold'); xlabel('Time [s]', 'FontWeight', 'bold');
title('Internal Battery State of Charge (SOC)');
saveas(fA, fullfile(outputDir, 'matlab_lab_dataset_waveform.png'));
close(fA);
fprintf('  -> Saved: matlab_lab_dataset_waveform.png\n');

%% ------------------------------------------------------------------------
% Profile B: NASA Random Walk Discharge
%% ------------------------------------------------------------------------
rng(42);
I_nasa = 0.5 + 3.5 * rand(1, N); % Random current between 0.5A and 4.0A
p_nasa.capacity_Ah = 2.2;
p_nasa.initial_soc = 1.0;
p_nasa.dt = dt;
p_nasa.duration = 150;
p_nasa.profile_type = 'custom';
p_nasa.custom_current = I_nasa;
p_nasa.V0 = 4.2;
p_nasa.Rp = 1000.0;
p_nasa.Rs = 0.5;
p_nasa.Csp = 15.0;
p_nasa.Cs = 500.0;

[t_n, curr_n, Vt_nasa, soc_nasa, Vb_nasa, Rsp_nasa] = battery_neural_simulator(p_nasa);

% Save Fig B
fB = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 900, 600]);
subplot(3, 1, 1);
plot(t_n, curr_n, 'g-', 'LineWidth', 1.5); grid on;
ylabel('Current [A]', 'FontWeight', 'bold');
title('MATLAB Simulation Waveform 2: NASA Random Walk Load Profile');
subplot(3, 1, 2);
plot(t_n, Vt_nasa, 'r-', 'LineWidth', 2.0); grid on;
ylabel('Voltage [V]', 'FontWeight', 'bold');
title('BattNN Terminal Voltage Output V_t(t) under Random Walk');
subplot(3, 1, 3);
plot(t_n, soc_nasa, 'c-', 'LineWidth', 1.8); grid on;
ylabel('SOC', 'FontWeight', 'bold'); xlabel('Time [s]', 'FontWeight', 'bold');
title('Dynamic State of Charge Profile');
saveas(fB, fullfile(outputDir, 'matlab_nasa_random_walk_waveform.png'));
close(fB);
fprintf('  -> Saved: matlab_nasa_random_walk_waveform.png\n');

%% ------------------------------------------------------------------------
% Profile C: Simulated Dataset Profile (Multi-step CC & Cutoff)
%% ------------------------------------------------------------------------
I_sim = 2.5 * ones(1, N);
for step = 1:5
    idx_s = (step-1)*30 + 1;
    idx_e = step*30;
    I_sim(idx_s:idx_e) = 1.0 + step * 0.8;
end

p_sim.capacity_Ah = 2.18;
p_sim.initial_soc = 1.0;
p_sim.dt = dt;
p_sim.duration = 150;
p_sim.profile_type = 'custom';
p_sim.custom_current = I_sim;
p_sim.V0 = 4.183;
p_sim.Rp = 10000.0;
p_sim.Rs = 0.1;
p_sim.Csp = 10.0;
p_sim.Cs = 400.0;

[t_s, curr_s, Vt_sim, soc_sim, Vb_sim, Rsp_sim] = battery_neural_simulator(p_sim);

% Save Fig C
fC = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 900, 600]);
subplot(3, 1, 1);
plot(t_s, curr_s, 'b-', 'LineWidth', 1.8); grid on;
ylabel('Current [A]', 'FontWeight', 'bold');
title('MATLAB Simulation Waveform 3: Multi-step Load Profile (SimData)');
subplot(3, 1, 2);
plot(t_s, Vt_sim, 'r-', 'LineWidth', 2.0); grid on;
ylabel('Voltage [V]', 'FontWeight', 'bold');
title('BattNN Terminal Voltage Prediction in MATLAB');
subplot(3, 1, 3);
plot(t_s, soc_sim, 'k-', 'LineWidth', 1.8); grid on;
ylabel('SOC', 'FontWeight', 'bold'); xlabel('Time [s]', 'FontWeight', 'bold');
title('Estimated SOC Depletion Trajectory');
saveas(fC, fullfile(outputDir, 'matlab_simdata_waveform.png'));
close(fC);
fprintf('  -> Saved: matlab_simdata_waveform.png\n');

fprintf('\n=================================================================\n');
fprintf('  All MATLAB Waveform Simulations Completed Successfully!\n');
fprintf('=================================================================\n');
