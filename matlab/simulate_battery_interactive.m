%% simulate_battery_interactive.m
% =========================================================================
% ISRO Battery Project: Easy Step-by-Step Interactive MATLAB Simulation
% =========================================================================
% How to run:
%   Just open this file in MATLAB and click "Run" (Green Play button)
%   OR type: simulate_battery_interactive in the MATLAB Command Window.
% =========================================================================

clear; clc; close all;

fprintf('=====================================================\n');
fprintf('   ISRO Battery ECM & PINN Simulation Demo\n');
fprintf('=====================================================\n');

%% Step 1: Define Battery Physical Parameters (From Base Paper)
R0 = 0.05;       % Ohmic internal resistance (Ohms)
R1 = 0.02;       % Polarization resistance 1 (Ohms)
C1 = 280.0;      % Polarization capacitance 1 (Farads)
R2 = 0.008;      % Diffusion resistance 2 (Ohms)
C2 = 16.0;       % Diffusion capacitance 2 (Farads)
dt = 1.0;        % Sampling time step (1 second)
ocv = 4.2;       % Fully charged Open Circuit Voltage (4.2 Volts)

fprintf('1. Battery Parameters Loaded:\n');
fprintf('   R0 = %.3f Ohm, R1 = %.3f Ohm, C1 = %.1f F\n', R0, R1, C1);
fprintf('   R2 = %.3f Ohm, C2 = %.1f F, OCV = %.1f V\n\n', R2, C2, ocv);

%% Step 2: Create a Realistic Load Current Profile
% 0A (Rest: 10s) -> 2A (Normal Load: 20s) -> 5A (High Pulse: 15s) -> 0A (Rest: 20s)
time = 0:1:64; % 65 seconds total
current = [zeros(1, 10), 2.0*ones(1, 20), 5.0*ones(1, 15), zeros(1, 20)];

fprintf('2. Dynamic Current Profile Created (65 seconds duration).\n');

%% Step 3: Run the Physics-Informed 2-RC Battery Simulation
fprintf('3. Running 2-RC Thevenin ECM Simulation...\n');
results = battery_ecm(current, dt, R0, R1, C1, R2, C2, ocv, 0.0, 0.0);

Vt = results.terminal_voltage;
V1 = results.V1;
V2 = results.V2;

fprintf('   Simulation Finished Successfully!\n');
fprintf('   Initial Voltage (t=0s)   : %.4f V\n', Vt(1));
fprintf('   At 2A Load      (t=15s)  : %.4f V\n', Vt(15));
fprintf('   At 5A Pulse     (t=35s)  : %.4f V\n', Vt(35));
fprintf('   Final Recovery  (t=65s)  : %.4f V\n\n', Vt(end));

%% Step 4: Plot and Display Beautiful Graphs
fprintf('4. Generating Plots...\n');
hFig = figure('Name', 'ISRO Battery Simulation Results', 'Color', 'w', 'Position', [100, 100, 850, 700]);

% Subplot 1: Applied Load Current
subplot(3, 1, 1);
plot(time, current, 'Color', [0.1, 0.4, 0.8], 'LineWidth', 2);
grid on;
ylabel('Current (A)', 'FontWeight', 'bold');
title('Applied Current Profile (Discharge)', 'FontWeight', 'bold', 'FontSize', 12);
ylim([-0.5, 6]);

% Subplot 2: Terminal Output Voltage
subplot(3, 1, 2);
plot(time, Vt, 'Color', [0.85, 0.2, 0.2], 'LineWidth', 2);
grid on;
ylabel('Terminal Voltage (V)', 'FontWeight', 'bold');
title('Battery Terminal Voltage Vt(t) Response', 'FontWeight', 'bold', 'FontSize', 12);
ylim([3.7, 4.3]);

% Subplot 3: Internal RC Polarization Overpotentials
subplot(3, 1, 3);
plot(time, V1, 'LineWidth', 1.8, 'Color', [0.2, 0.7, 0.3], 'DisplayName', 'V1 (Fast Polarization RC1)');
hold on;
plot(time, V2, 'LineWidth', 1.8, 'Color', [0.9, 0.5, 0.1], 'DisplayName', 'V2 (Diffusion RC2)');
grid on;
xlabel('Time (seconds)', 'FontWeight', 'bold');
ylabel('Drop (V)', 'FontWeight', 'bold');
title('Internal Polarization & Diffusion Overpotentials', 'FontWeight', 'bold', 'FontSize', 12);
legend('Location', 'northeast');

fprintf('=====================================================\n');
fprintf('SUCCESS! The simulation plots are now visible on your screen.\n');
fprintf('=====================================================\n');
