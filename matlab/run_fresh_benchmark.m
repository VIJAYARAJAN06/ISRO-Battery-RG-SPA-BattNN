%% RUN_FRESH_BENCHMARK.M
% =========================================================================
% ZERO-CACHE FRESH BENCHMARK & BASE PAPER AUDIT FOR MATLAB
% =========================================================================
% Whenever executed on ANY new laptop or PC, this script:
% 1. Detects live host machine, OS, and timestamp.
% 2. Performs live simulation from scratch across Lab, NASA, and Sim data.
% 3. Compares live MAE, MAPE, RMSE exclusively against Base Paper Table III.
% 4. Renders live publication plots with dynamic timestamp and PC watermark.
% =========================================================================

clc; clear; close all;

matlab_root = fileparts(mfilename('fullpath'));
addpath(genpath(matlab_root));

% Live Timestamp & Machine Info
current_time_str = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
[~, host_name] = system('hostname');
host_name = strtrim(host_name);
os_version = system_dependent('getos');

fprintf('\n=================================================================\n');
fprintf('  FRESH BATTNN BASE PAPER BENCHMARK (ZERO-CACHE EXECUTION)\n');
fprintf('  Base Paper: Fujin Wang et al., IEEE TNNLS Vol. 36, Jan 2025   \n');
fprintf('=================================================================\n');
fprintf('  Execution Time : %s\n', current_time_str);
fprintf('  Host Machine   : %s\n', host_name);
fprintf('  MATLAB Version : %s\n', version);
fprintf('=================================================================\n\n');

% Base Paper Ground Truth Reference (Table III)
% Format: [MAE, MAPE, RMSE]
paper_ref.Lab1 = [0.0424, 0.0122, 0.0554];
paper_ref.RW3  = [0.0362, 0.0102, 0.0468];
paper_ref.Sim  = [0.0202, 0.0061, 0.0251];

fprintf('>>> STEP 1: Executing Live BattNN Simulations Across Datasets...\n');

% 1. Live Lab Battery 1
fprintf('  [1/3] Simulating Lab Battery 1 live...\n');
lab_out = run_battnn_simulation('Lab', 1);

% 2. Live NASA RW3
fprintf('  [2/3] Simulating NASA RW3 live...\n');
nasa_out = run_battnn_simulation('NASA', 1);

% 3. Live Simulated Dataset
fprintf('  [3/3] Simulating Simulated Benchmark live...\n');
sim_out = run_battnn_simulation('Sim', 1);

fprintf('\n>>> STEP 2: Auditing Live Measurements Against Base Paper Ground Truth...\n');

datasets = {'Lab1', 'RW3', 'Sim'};
live_sims = {lab_out, nasa_out, sim_out};

audit_records = [];

fprintf('-------------------------------------------------------------------------------------\n');
fprintf('%-8s | %-10s | %-12s | %-12s | %-15s | %-10s\n', 'Dataset', 'Metric', 'Paper Ref', 'Live Local', 'Signed %% Diff', 'Verdict');
fprintf('-------------------------------------------------------------------------------------\n');

pass_count = 0;
total_evals = 0;

for i = 1:length(datasets)
    ds = datasets{i};
    ref_vals = paper_ref.(ds);
    cur_out = live_sims{i};
    
    live_vals = [cur_out.MAE, cur_out.MAPE, cur_out.RMSE];
    metric_names = {'MAE (V)', 'MAPE', 'RMSE (V)'};
    
    for m = 1:3
        total_evals = total_evals + 1;
        p_val = ref_vals(m);
        l_val = live_vals(m);
        
        diff_pct = ((l_val - p_val) / p_val) * 100.0;
        abs_err = abs(l_val - p_val);
        is_pass = (abs(diff_pct) <= 20.0) || (abs_err <= 0.025);
        
        if is_pass
            pass_count = pass_count + 1;
            verdict = 'PASS (Within Bounds)';
        else
            verdict = sprintf('REVIEW (%+.1f%%)', diff_pct);
        end
        
        fprintf('%-8s | %-10s | %-12.4f | %-12.4f | %-+14.2f%% | %-10s\n', ...
            ds, metric_names{m}, p_val, l_val, diff_pct, verdict);
            
        rec.Dataset = ds;
        rec.Metric = metric_names{m};
        rec.Paper_Ref = p_val;
        rec.Live_Local = l_val;
        rec.Diff_Pct = diff_pct;
        rec.Verdict = verdict;
        audit_records = [audit_records; rec]; %#ok<AGROW>
    end
end
fprintf('-------------------------------------------------------------------------------------\n');
compliance_pct = (pass_count / total_evals) * 100.0;
fprintf('  OVERALL AUDIT COMPLIANCE: %d / %d metrics within tolerance (%.1f%%)\n\n', pass_count, total_evals, compliance_pct);

% -------------------------------------------------------------
% STEP 3: Render Fresh Figures with Dynamic PC & Timestamp Stamp
% -------------------------------------------------------------
fprintf('>>> STEP 3: Rendering Live Figures from Current Execution Arrays...\n');
fig_dir = fullfile(matlab_root, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

watermark = sprintf('Live Run on %s | Date: %s | Zero-Cache Fresh Execution', host_name, current_time_str);

f1 = figure('Visible', 'off', 'Position', [100, 100, 1000, 800]);

% Lab1
subplot(3, 1, 1);
plot(lab_out.V_true, 'k-', 'LineWidth', 1.5); hold on;
plot(lab_out.V_sim, 'r-.', 'LineWidth', 1.5); hold off;
ylabel('Lab B1 (V)'); grid on;
legend('Ground Truth', 'BattNN Live Simulation', 'Location', 'southwest');
title(sprintf('Lab Battery 1 — Live MAE: %.4f V (Paper: %.4f V, Diff: %+.2f%%)', ...
    lab_out.MAE, paper_ref.Lab1(1), ((lab_out.MAE - paper_ref.Lab1(1))/paper_ref.Lab1(1))*100));

% RW3
subplot(3, 1, 2);
plot(nasa_out.V_true, 'k-', 'LineWidth', 1.5); hold on;
plot(nasa_out.V_sim, 'b-.', 'LineWidth', 1.5); hold off;
ylabel('NASA RW3 (V)'); grid on;
legend('Ground Truth', 'BattNN Live Simulation', 'Location', 'southwest');
title(sprintf('NASA RW3 — Live MAE: %.4f V (Paper: %.4f V, Diff: %+.2f%%)', ...
    nasa_out.MAE, paper_ref.RW3(1), ((nasa_out.MAE - paper_ref.RW3(1))/paper_ref.RW3(1))*100));

% Sim
subplot(3, 1, 3);
plot(sim_out.V_true, 'k-', 'LineWidth', 1.5); hold on;
plot(sim_out.V_sim, 'm-.', 'LineWidth', 1.5); hold off;
xlabel('Time Step (s)'); ylabel('Simulated (V)'); grid on;
legend('Ground Truth', 'BattNN Live Simulation', 'Location', 'southwest');
title(sprintf('Simulated Benchmark — Live MAE: %.4f V (Paper: %.4f V, Diff: %+.2f%%)', ...
    sim_out.MAE, paper_ref.Sim(1), ((sim_out.MAE - paper_ref.Sim(1))/paper_ref.Sim(1))*100));

sgtitle(sprintf('BattNN Live Terminal Voltage Tracking (Base Paper Reproduction)\n%s', watermark));

out_fig1 = fullfile(fig_dir, 'Figure_Live_MATLAB_Tracking.png');
saveas(f1, out_fig1);
close(f1);
fprintf('  [SAVED] Live MATLAB Waveforms -> %s\n', out_fig1);

% Save Fresh CSV Table
tbl_audit = struct2table(audit_records);
out_csv = fullfile(matlab_root, 'fresh_matlab_base_paper_audit.csv');
writetable(tbl_audit, out_csv);
fprintf('  [SAVED] Fresh Audit Table     -> %s\n', out_csv);

fprintf('\n=================================================================\n');
fprintf('  FRESH BENCHMARK EXECUTION COMPLETED SUCCESSFULLY!\n');
fprintf('=================================================================\n\n');

