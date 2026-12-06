function live_battnn_realtime_simulation(dataset_name, sample_idx)
% LIVE_BATTNN_REALTIME_SIMULATION Real-time step-by-step interactive waveform simulation.
% Updates MATLAB plot dynamically at each time step (no static picture).
% Paper: Fujin Wang et al. (IEEE TNNLS 2025).

if nargin < 1, dataset_name = 'Lab'; end
if nargin < 2, sample_idx = 1; end

fprintf('\n=======================================================\n');
fprintf('STARTING REAL-TIME INTERACTIVE SIMULATION: %s (Sample %d)\n', dataset_name, sample_idx);
fprintf('=======================================================\n');

matlab_root = fileparts(mfilename('fullpath'));
weights_file = fullfile(matlab_root, sprintf('BattNN-%s-batch_size=30-seq_len=60.mat', dataset_name));
if ~exist(weights_file, 'file')
    weights_file = fullfile(matlab_root, 'BattNN-Sim-batch_size=30-seq_len=60.mat');
end
weights = load(weights_file);

% Circuit constants
params = struct();
params.V0 = 4.183;
params.qMax = 7856.3254;
params.dt = 1.0;
params.Rp = 10000.0;
params.x0 = [7856.3254; 0; 0];

switch upper(dataset_name)
    case 'SIM'
        params.VEOD = 3.0;
        params.Rs = 0.1;
        params.Csp = 10.0;
        params.Cs = 400.0;
        sim_folder = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'SimData', 'current=[2, 8] len=[60, 200] test');
        files = dir(fullfile(sim_folder, '*.npy'));
        arr = read_npy_data(fullfile(sim_folder, files(min(sample_idx, length(files))).name));
        I_seq = arr(1, :);
        V_true = arr(2, :);
        
    case 'NASA'
        params.VEOD = 3.2;
        params.Rs = 0.0538926;
        params.Csp = 14.8223;
        params.Cs = 234.387;
        nasa_file = fullfile(matlab_root, '..', '..', 'references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat');
        raw = load(nasa_file);
        I_seq = raw.re_discharge_data(sample_idx).current;
        V_true = raw.re_discharge_data(sample_idx).voltage;
        
    case 'LAB'
        params.VEOD = 3.0;
        params.Rs = 0.0538926;
        params.Csp = 14.8223;
        params.Cs = 234.387;
        lab_folder = fullfile(matlab_root, '..', '..', 'references', 'BattNN', 'data', 'LabData');
        files = dir(fullfile(lab_folder, 'B1-*.npy'));
        arr = read_npy_data(fullfile(lab_folder, files(min(sample_idx, length(files))).name));
        I_seq = arr(1, :);
        V_true = arr(2, :);
end

n_steps = length(I_seq);

% Set up interactive live Figure Window
hFig = figure('Name', sprintf('BattNN Real-Time Live Simulator - %s', dataset_name), ...
              'NumberTitle', 'off', 'Color', 'w', 'Position', [150, 150, 1050, 650]);

% Top Subplot: Current Input
subplot(2, 1, 1);
h_curr = animatedline('Color', [0.1, 0.6, 0.2], 'LineWidth', 1.5);
title(sprintf('Real-Time Input Load Current Sequence — %s (Sample %d)', dataset_name, sample_idx), 'FontSize', 12);
xlabel('Time Step (Seconds)'); ylabel('Current I (A)');
xlim([1, n_steps]); ylim([min(I_seq)-0.5, max(I_seq)+1.0]);
grid on; set(gca, 'GridLineStyle', ':');

% Bottom Subplot: Voltage Ground Truth vs Real-Time BattNN PINN Output
subplot(2, 1, 2);
h_vtrue = animatedline('Color', 'k', 'LineWidth', 1.5, 'DisplayName', 'Actual Voltage (Ground Truth)');
h_vpred = animatedline('Color', 'r', 'LineWidth', 1.8, 'LineStyle', '-.', 'DisplayName', 'BattNN PINN Real-Time Output');
title('Real-Time Physical State Recurrence & Terminal Voltage Tracking', 'FontSize', 12);
xlabel('Time Step (Seconds)'); ylabel('Terminal Voltage V (Volts)');
xlim([1, n_steps]); ylim([params.VEOD - 0.2, params.V0 + 0.1]);
grid on; set(gca, 'GridLineStyle', ':');
legend('Location', 'southwest', 'FontSize', 10);

% Simulation Loop: animate live step-by-step
q_state = params.x0;
V_sim = zeros(1, n_steps);

for t = 1:n_steps
    if ~ishandle(hFig), break; end % User closed window
    
    u = I_seq(t);
    [V_step, q_state] = battnn_pinn_step(u, q_state, params, weights);
    V_sim(t) = V_step;
    
    % Update plot lines dynamically
    addpoints(h_curr, t, u);
    addpoints(h_vtrue, t, V_true(t));
    addpoints(h_vpred, t, V_step);
    
    drawnow limitrate;
    pause(0.015); % Smooth visual animation
end

% Final metrics printout
final_mae = mean(abs(V_true(1:t) - V_sim(1:t)));
final_mape = mean(abs(V_true(1:t) - V_sim(1:t)) ./ V_true(1:t)) * 100.0;
fprintf('Real-Time Simulation Completed!\n');
fprintf('Final Evaluated MAE:  %.4f V\n', final_mae);
fprintf('Final Evaluated MAPE: %.2f %%\n', final_mape);
end

function arr = read_npy_data(filepath)
fid = fopen(filepath, 'rb');
if fid < 0, error('Cannot open: %s', filepath); end
magic = fread(fid, 6, 'uint8=>char')';
major = fread(fid, 1, 'uint8');
minor = fread(fid, 1, 'uint8');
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
