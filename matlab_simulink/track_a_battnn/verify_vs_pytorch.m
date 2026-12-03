%% VERIFY_VS_PYTORCH.M
% =========================================================================
% Independent MATLAB verification script for PyTorch vs MATLAB consistency.
% Runs battnn_pinn_step.m with trained weights on Lab1 cycle current profile
% and writes results to reproduction_pkg/reproduced_results/matlab_voltage.csv.
% =========================================================================

clc; clear;

matlab_root = fileparts(mfilename('fullpath'));
repo_root = fileparts(matlab_root);
results_dir = fullfile(repo_root, 'fresh_benchmark_results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

% 1. Load trained weights exported from real PyTorch training
weights_path = fullfile(matlab_root, 'BattNN-Lab-batch_size=30-seq_len=60.mat');
if ~exist(weights_path, 'file')
    error('Trained weights file not found: %s', weights_path);
end
w = load(weights_path);

% 2. Circuit parameters for LabData
params = struct();
params.V0 = 4.2;
params.x0 = [8000; 0; 0];
params.dt = 1.0;
params.VEOD = 3.2;
params.Rp = 6000;
params.Rs = 1.0;
params.Csp = 40;
params.Cs = 800;

% 3. Load input current profile (sent from PyTorch test sequence)
profile_path = fullfile(results_dir, 'test_current_profile.csv');
if ~exist(profile_path, 'file')
    error('Current profile file not found: %s', profile_path);
end
T_in = readtable(profile_path);
I_seq = T_in.Current_A;
n_steps = length(I_seq);

% 4. Run MATLAB battnn_pinn_step forward simulation
V_matlab = zeros(n_steps, 1);
q = params.x0;

for t = 1:n_steps
    [v_step, q] = battnn_pinn_step(I_seq(t), q, params, w);
    V_matlab(t) = v_step;
end

% 5. Save output voltage to CSV
T_out = table((1:n_steps)', I_seq, V_matlab, 'VariableNames', {'Step', 'Current_A', 'Voltage_V'});
out_csv = fullfile(results_dir, 'matlab_voltage.csv');
writetable(T_out, out_csv);
fprintf('MATLAB forward simulation complete. Saved %d points to %s\n', n_steps, out_csv);
