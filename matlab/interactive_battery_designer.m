%% interactive_battery_designer.m
% =========================================================================
% ISRO Battery Project: Interactive Battery Modelling & Neural Network Designer
% =========================================================================
% Allows you to enter custom battery parameters (Capacity, Initial SOC,
% Internal Resistance, Voltage, Wave Type, Amplitude) and dynamically predicts
% and plots the generated waveforms (Vt, SOC, Vb, Overpotential).
% =========================================================================

clear; clc; close all;

fprintf('=================================================================\n');
fprintf('  ISRO Project: Interactive Battery & PINN Neural Waveform Designer\n');
fprintf('=================================================================\n\n');

%% 1. ENTER YOUR CUSTOM PARAMETERS HERE:
% -------------------------------------------------------------------------
params.capacity_Ah  = 2.2;          % Battery Capacity in Ah (e.g. 2.2, 3.0, 5.0)
params.initial_soc  = 0.95;         % Initial State of Charge (0.0 to 1.0)
params.V0           = 4.2;          % Max Open Circuit Voltage (V)
params.duration     = 120;          % Simulation Duration in seconds
params.dt           = 1.0;          % Time step in seconds

% Load Profile Design:
% Choose profile_type: 'pulse', 'sine', 'cc' (constant current)
params.profile_type = 'pulse';      % Change to 'sine' or 'cc' to test other waves!
params.amplitude    = 3.0;          % Load Current Amplitude in Amperes
params.frequency    = 0.04;         % Frequency in Hz (used if profile_type = 'sine')

% Equivalent Circuit Parameters (Physics-Informed)
params.Rp           = 10000.0;      % Leakage / parasitic resistance (Ohms)
params.Rs           = 0.05389;      % Diffusion resistance (Ohms)
params.Csp          = 14.822;       % Surface capacitance (Farads)
params.Cs           = 234.387;      % Diffusion capacitance (Farads)
% -------------------------------------------------------------------------

fprintf('Simulating Battery with Custom Configuration:\n');
fprintf('  - Capacity      : %.2f Ah\n', params.capacity_Ah);
fprintf('  - Initial SOC   : %.1f %%\n', params.initial_soc * 100);
fprintf('  - Load Profile  : %s (Amplitude = %.2f A)\n', upper(params.profile_type), params.amplitude);
fprintf('  - Duration      : %d seconds\n\n', params.duration);

%% 2. Run Forward Neural Network Prediction
fprintf('Running Physics-Informed Neural Network (BattNN) Inference...\n');
tic;
[time, current, Vt, soc, Vb, Rsp] = battery_neural_simulator(params);
sim_time = toc;
fprintf('Prediction finished in %.4f seconds!\n\n', sim_time);

%% 3. Display Performance Metrics
fprintf('Predicted Waveform Summary:\n');
fprintf('  - Max Terminal Voltage : %.3f V\n', max(Vt));
fprintf('  - Min Terminal Voltage : %.3f V\n', min(Vt));
fprintf('  - Final SOC            : %.2f %%\n', soc(end) * 100);
fprintf('  - Mean Overpotential   : %.3f V\n', mean(Vb - Vt));
fprintf('  - Mean Dyn Resistance  : %.4f Ohm\n\n', mean(Rsp));

%% 4. Plot Full Interactive Waveforms
hFig = figure('Name', 'Battery Modelling & PINN Neural Waveform Designer', ...
              'Color', 'w', 'Position', [100, 80, 1000, 750]);

% Subplot 1: Applied Load Current Waveform
subplot(4, 1, 1);
plot(time, current, 'LineWidth', 2, 'Color', [0.1, 0.45, 0.85]);
grid on;
ylabel('Current I(t) [A]', 'FontWeight', 'bold');
title(sprintf('1. Applied Load Profile: %s (Amp = %.1f A)', upper(params.profile_type), params.amplitude), ...
      'FontWeight', 'bold', 'FontSize', 11);
xlim([0, params.duration]);

% Subplot 2: Predicted Terminal Voltage vs Open Circuit Voltage
subplot(4, 1, 2);
plot(time, Vb, '--', 'LineWidth', 1.8, 'Color', [0.2, 0.7, 0.3], 'DisplayName', 'Neural OCV V_b(t)');
hold on;
plot(time, Vt, '-', 'LineWidth', 2.2, 'Color', [0.85, 0.2, 0.2], 'DisplayName', 'Terminal Voltage V_t(t)');
grid on;
ylabel('Voltage [V]', 'FontWeight', 'bold');
title('2. Predicted Terminal Voltage V_t & Neural OCV V_b', 'FontWeight', 'bold', 'FontSize', 11);
legend('Location', 'southwest');
xlim([0, params.duration]);
ylim([min(Vt)-0.1, max(Vb)+0.1]);

% Subplot 3: State of Charge (SOC) Waveform
subplot(4, 1, 3);
plot(time, soc * 100, 'LineWidth', 2, 'Color', [0.9, 0.5, 0.0]);
grid on;
ylabel('SOC [%]', 'FontWeight', 'bold');
title(sprintf('3. Estimated State-of-Charge (Initial = %.0f%% -> Final = %.1f%%)', params.initial_soc*100, soc(end)*100), ...
      'FontWeight', 'bold', 'FontSize', 11);
xlim([0, params.duration]);

% Subplot 4: Dynamic Overpotential & Learned Polarization Resistance
subplot(4, 1, 4);
yyaxis left;
plot(time, Vb - Vt, 'LineWidth', 1.8, 'Color', [0.6, 0.2, 0.8]);
ylabel('Overpotential \eta [V]', 'FontWeight', 'bold');
yyaxis right;
plot(time, Rsp, ':', 'LineWidth', 2, 'Color', [0.2, 0.6, 0.6]);
ylabel('Learned R_{sp} [\Omega]', 'FontWeight', 'bold');
xlabel('Time [seconds]', 'FontWeight', 'bold');
title('4. Dynamic Polarization Overpotential & Nonlinear Resistance Waveforms', ...
      'FontWeight', 'bold', 'FontSize', 11);
grid on;
xlim([0, params.duration]);

fprintf('Waveforms generated and plotted successfully!\n');
