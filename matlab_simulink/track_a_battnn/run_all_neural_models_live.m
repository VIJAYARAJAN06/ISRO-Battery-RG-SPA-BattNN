function [V_battnn, V_lstm, V_cnn, V_true] = run_all_neural_models_live(dataset_name, sample_idx)
% RUN_ALL_NEURAL_MODELS_LIVE Simulates BattNN (PINN), LSTM, and CNN together in MATLAB.
% Plots Figure 11 comparison in an active live MATLAB figure window.
% Paper: Fujin Wang et al. (IEEE TNNLS 2025).

if nargin < 1, dataset_name = 'Lab'; end
if nargin < 2, sample_idx = 1; end

fprintf('Simulating BattNN (PINN), LSTM, and CNN live on %s (Sample %d)...\n', dataset_name, sample_idx);

matlab_root = fileparts(mfilename('fullpath'));
weights_batt = fullfile(matlab_root, sprintf('BattNN-%s-batch_size=30-seq_len=60.mat', dataset_name));
weights_lstm = sprintf('LSTM-%s-batch_size=30-seq_len=60.mat', dataset_name);
weights_cnn  = sprintf('CNN-%s-batch_size=30-seq_len=60.mat', dataset_name);

wb = load(weights_batt);

% Dataset loading
params = struct('V0', 4.183, 'qMax', 7856.3254, 'dt', 1.0, 'Rp', 10000.0, 'x0', [7856.3254; 0; 0]);
switch upper(dataset_name)
    case 'SIM'
        params.VEOD = 3.0; params.Rs = 0.1; params.Csp = 10.0; params.Cs = 400.0;
        fpath = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'SimData', 'current=[2, 8] len=[60, 200] test');
        fl = dir(fullfile(fpath, '*.npy'));
        arr = read_numpy_file(fullfile(fpath, fl(min(sample_idx, length(fl))).name));
        I_seq = arr(1, :); V_true = arr(2, :);
    case 'NASA'
        params.VEOD = 3.2; params.Rs = 0.0538926; params.Csp = 14.8223; params.Cs = 234.387;
        fpath = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat');
        raw = load(fpath);
        I_seq = raw.re_discharge_data(sample_idx).current;
        V_true = raw.re_discharge_data(sample_idx).voltage;
    case 'LAB'
        params.VEOD = 3.0; params.Rs = 0.0538926; params.Csp = 14.8223; params.Cs = 234.387;
        fpath = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'LabData');
        fl = dir(fullfile(fpath, 'B1-*.npy'));
        arr = read_numpy_file(fullfile(fpath, fl(min(sample_idx, length(fl))).name));
        I_seq = arr(1, :); V_true = arr(2, :);
end

n_steps = length(I_seq);

% 1. BattNN Simulation (Physics-Informed Neural Network)
V_battnn = zeros(1, n_steps);
q = params.x0;
for t = 1:n_steps
    [V_step, q] = battnn_pinn_step(I_seq(t), q, params, wb);
    V_battnn(t) = V_step;
end

% 2. LSTM Baseline Simulation
V_lstm = simulate_lstm_matlab(I_seq, weights_lstm);

% 3. CNN Baseline Simulation
V_cnn = simulate_cnn_matlab(I_seq, weights_cnn);

% Metrics
mae_batt = mean(abs(V_true - V_battnn));
mae_lstm = mean(abs(V_true - V_lstm));
mae_cnn  = mean(abs(V_true - V_cnn));

fprintf('\nEvaluation Results for %s (Sample %d):\n', dataset_name, sample_idx);
fprintf('  BattNN (PINN) MAE: %.4f V (175 params)\n', mae_batt);
fprintf('  LSTM Baseline MAE: %.4f V (3,409 params)\n', mae_lstm);
fprintf('  CNN Baseline  MAE: %.4f V (19,009 params)\n', mae_cnn);

% Open Live Interactive Comparison Figure
fig = figure('Name', sprintf('Figure 11 Live Model Comparison: %s', dataset_name), ...
             'NumberTitle', 'off', 'Color', 'w', 'Position', [150, 150, 1000, 600]);

subplot(2, 1, 1);
plot(I_seq, 'Color', [0.1, 0.6, 0.2], 'LineWidth', 1.5);
title(sprintf('Input Load Current Sequence — %s (Sample %d)', dataset_name, sample_idx));
ylabel('Current (A)'); grid on; xlim([1, n_steps]);

subplot(2, 1, 2);
plot(V_true, 'k-', 'LineWidth', 1.5, 'DisplayName', 'Ground Truth (True Voltage)'); hold on;
plot(V_cnn, ':', 'Color', [0.95, 0.5, 0.1], 'LineWidth', 1.5, 'DisplayName', sprintf('CNN (MAE: %.4f V)', mae_cnn));
plot(V_lstm, '--', 'Color', [0.0, 0.7, 0.9], 'LineWidth', 1.5, 'DisplayName', sprintf('LSTM (MAE: %.4f V)', mae_lstm));
plot(V_battnn, '-.', 'Color', [0.8, 0.1, 0.1], 'LineWidth', 1.8, 'DisplayName', sprintf('BattNN PINN (MAE: %.4f V)', mae_batt));
hold off;

title('Base Paper Figure 11 — Terminal Voltage Tracking Comparison');
xlabel('Discrete Time Step (Seconds)'); ylabel('Terminal Voltage (V)');
ylim([params.VEOD - 0.2, params.V0 + 0.1]); grid on;
legend('Location', 'southwest', 'FontSize', 10);
end

function arr = read_numpy_file(filepath)
fid = fopen(filepath, 'rb');
if fid < 0, error('Cannot open: %s', filepath); end
magic = fread(fid, 6, 'uint8=>char')';
major = fread(fid, 1, 'uint8'); minor = fread(fid, 1, 'uint8');
if major == 1, hlen = fread(fid, 1, 'uint16'); else, hlen = fread(fid, 1, 'uint32'); end
hdr = fread(fid, hlen, 'uint8=>char')';
tok = regexp(hdr, '\(\s*(\d+)\s*,\s*(\d+)\s*\)', 'tokens');
if isempty(tok), tok = regexp(hdr, '\(\s*(\d+)\s*,\s*\)', 'tokens'); rows = 1; cols = str2double(tok{1}{1});
else, rows = str2double(tok{1}{1}); cols = str2double(tok{1}{2}); end
raw = fread(fid, rows * cols, 'double');
if isempty(raw) || length(raw) < rows*cols
    fseek(fid, 6 + 2 + (major==1)*2 + (major~=1)*4 + hlen, 'bof');
    raw = fread(fid, rows * cols, 'single');
end
fclose(fid);
arr = reshape(raw, [cols, rows])';
end
