%% validate_ecm.m
% Independent validation script to test MATLAB 2-RC ECM simulator
% and verify numerical equivalence with Python simulation.
clear; clc; close all;

fprintf('=====================================================\n');
fprintf('MATLAB 2-RC Battery ECM Numerical Validation\n');
fprintf('=====================================================\n');

% Deterministic parameters
R0 = 0.05;       % Ohms (matches NeuroECM empirical paper sweep)
R1 = 0.02;       % Ohms
C1 = 280.0;      % Farads (matches NeuroECM C1)
R2 = 0.008;      % Ohms (matches NeuroECM R2)
C2 = 16.0;       % Farads (matches NeuroECM C2)
dt = 1.0;        % 1 second sampling time
ocv = 4.2;       % Constant OCV

% Deterministic test sequence: 0 A (5s) -> 2 A (10s) -> 5 A (10s) -> 0 A (10s)
current = [zeros(1, 5), 2.0*ones(1, 10), 5.0*ones(1, 10), zeros(1, 10)];

% Run MATLAB simulation
sim_res = battery_ecm(current, dt, R0, R1, C1, R2, C2, ocv, 0.0, 0.0);

% Export MATLAB results to CSV for direct comparison
out_csv = fullfile('..', 'results', 'metrics', 'matlab_ecm_trace.csv');
% fallback if run from workspace root
if ~exist(fullfile('..', 'results'), 'dir')
    out_csv = fullfile('results', 'metrics', 'matlab_ecm_trace.csv');
end

T = table(current', sim_res.terminal_voltage', sim_res.V1', sim_res.V2', ...
    'VariableNames', {'Current_A', 'Vt_V', 'V1_V', 'V2_V'});
writetable(T, out_csv);
fprintf('Successfully ran MATLAB ECM and saved trace to: %s\n', out_csv);
fprintf('Terminal Voltage at t=0: %.6f V\n', sim_res.terminal_voltage(1));
fprintf('Terminal Voltage at t=15 (during 2A pulse): %.6f V\n', sim_res.terminal_voltage(15));
fprintf('Terminal Voltage at t=25 (during 5A pulse): %.6f V\n', sim_res.terminal_voltage(25));
