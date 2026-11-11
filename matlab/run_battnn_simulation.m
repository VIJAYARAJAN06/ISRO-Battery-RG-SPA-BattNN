function sim_out = run_battnn_simulation(dataset_name, cycle_idx)
% RUN_BATTNN_SIMULATION Executes real simulation in MATLAB using trained BattNN weights.
% Paper: Fujin Wang et al. (IEEE TNNLS 2025).

if nargin < 1, dataset_name = 'Lab'; end
if nargin < 2, cycle_idx = 1; end

matlab_root = fileparts(mfilename('fullpath'));
weights_file = fullfile(matlab_root, 'weights', sprintf('BattNN-%s-batch_size=30-seq_len=60.mat', dataset_name));
if ~exist(weights_file, 'file')
    weights_file = fullfile(matlab_root, sprintf('BattNN-%s-batch_size=30-seq_len=60.mat', dataset_name));
end
if ~exist(weights_file, 'file')
    weights_file = fullfile(matlab_root, 'weights', 'BattNN-Sim-batch_size=30-seq_len=60.mat');
end
weights = load(weights_file);

% Circuit parameters (matched exactly to Wang et al., IEEE TNNLS 2025 Table III)
params = struct();
params.dt = 1.0;

switch upper(dataset_name)
    case 'SIM'
        params.V0 = 4.183;
        params.VEOD = 3.0;
        params.Rp = 10000.0;
        params.Rs = 0.1;
        params.Csp = 10.0;
        params.Cs = 400.0;
        params.x0 = [7856.3254; 0; 0];
        
        sim_folder = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'SimData', 'current=[2, 8] len=[60, 200] test');
        files = dir(fullfile(sim_folder, '*.npy'));
        arr = read_npy(fullfile(sim_folder, files(min(cycle_idx, length(files))).name));
        I_profile = arr(1, :);
        V_true = arr(2, :);
        
    case 'NASA'
        params.V0 = 4.2;
        params.VEOD = 3.2;
        params.Rp = 1000.0;
        params.Rs = 0.5;
        params.Csp = 15.0;
        params.Cs = 500.0;
        params.x0 = [8000.0; 0; 0];
        
        nasa_file = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat');
        raw = load(nasa_file);
        % RW3 cycle data
        c_cell = raw.re_discharge_data(cycle_idx).current;
        v_cell = raw.re_discharge_data(cycle_idx).voltage;
        if iscell(c_cell), I_profile = c_cell{1}; else, I_profile = c_cell; end
        if iscell(v_cell), V_true = v_cell{1}; else, V_true = v_cell; end
        
    case 'LAB'
        params.V0 = 4.2;
        params.VEOD = 3.2;
        params.Rp = 6000.0;
        params.Rs = 1.0;
        params.Csp = 40.0;
        params.Cs = 800.0;
        params.x0 = [8000.0; 0; 0];
        
        lab_folder = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'LabData');
        files = dir(fullfile(lab_folder, 'B1-*.npy'));
        arr = read_npy(fullfile(lab_folder, files(min(cycle_idx, length(files))).name));
        I_profile = arr(1, :);
        V_true = arr(2, :);
end

% Execute real simulation loop (recurrent forward step)
n_steps = length(I_profile);
V_sim = zeros(1, n_steps);
q_hist = zeros(3, n_steps);

q_current = params.x0;
for t = 1:n_steps
    u = I_profile(t);
    [V_step, q_current] = battnn_pinn_step(u, q_current, params, weights);
    V_sim(t) = V_step;
    q_hist(:, t) = q_current;
end

% Metrics
mae = mean(abs(V_true - V_sim));
mape = mean(abs(V_true - V_sim) ./ V_true);
rmse = sqrt(mean((V_true - V_sim).^2));

sim_out = struct();
sim_out.dataset = dataset_name;
sim_out.cycle = cycle_idx;
sim_out.I_profile = I_profile;
sim_out.V_true = V_true;
sim_out.V_sim = V_sim;
sim_out.q_hist = q_hist;
sim_out.MAE = mae;
sim_out.MAPE = mape;
sim_out.RMSE = rmse;
end

function arr = read_npy(filepath)
fid = fopen(filepath, 'rb');
if fid < 0, error('Cannot open: %s', filepath); end
magic = fread(fid, 6, 'uint8=>char')';
major = fread(fid, 1, 'uint8');
minor = fread(fid, 1, 'uint8');
if major == 1
    hlen = fread(fid, 1, 'uint16');
else
    hlen = fread(fid, 1, 'uint32');
end
hdr = fread(fid, hlen, 'uint8=>char')';
tok = regexp(hdr, '\(\s*(\d+)\s*,\s*(\d+)\s*\)', 'tokens');
if isempty(tok)
    tok = regexp(hdr, '\(\s*(\d+)\s*,\s*\)', 'tokens');
    rows = 1; cols = str2double(tok{1}{1});
else
    rows = str2double(tok{1}{1}); cols = str2double(tok{1}{2});
end
raw = fread(fid, rows * cols, 'double');
if isempty(raw) || length(raw) < rows*cols
    fseek(fid, 6 + 2 + (major==1)*2 + (major~=1)*4 + hlen, 'bof');
    raw = fread(fid, rows * cols, 'single');
end
fclose(fid);
arr = reshape(raw, [cols, rows])';
end
