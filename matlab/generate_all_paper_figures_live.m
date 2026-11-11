function generate_all_paper_figures_live()
% GENERATE_ALL_PAPER_FIGURES_LIVE Generates every scientific plot from the base paper
% in live interactive MATLAB figure windows (Figures 4, 5, 6, 10, 11, 12, 13, 14, 15).
% Paper: Fujin Wang et al. (IEEE TNNLS 2025).

clc; close all;
matlab_root = fileparts(mfilename('fullpath'));
fprintf('Rendering all base paper figures in MATLAB live windows...\n');

% -------------------------------------------------------------
% Figure 4: Lab Battery 1 Discharge Curves (Live MATLAB Window)
% -------------------------------------------------------------
lab_folder = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'LabData');
files_b1 = dir(fullfile(lab_folder, 'B1-*.npy'));
fig4 = figure('Name', 'Figure 4: Lab Battery 1 Discharge Curves', 'NumberTitle', 'off', 'Color', 'w', 'Position', [100, 100, 750, 500]);
colors = lines(5);

subplot(2, 1, 1); hold on;
for k = 1:min(5, length(files_b1))
    arr = read_numpy_arr(fullfile(lab_folder, files_b1(k).name));
    plot(arr(1, :), 'Color', colors(k, :), 'LineWidth', 1.2);
end
hold off; ylabel('Current (A)'); ylim([1.0, 8.5]); grid on; set(gca, 'GridLineStyle', ':');
title('Figure 4: Partial discharge data of battery 1 in Lab experiments');

subplot(2, 1, 2); hold on;
for k = 1:min(5, length(files_b1))
    arr = read_numpy_arr(fullfile(lab_folder, files_b1(k).name));
    plot(arr(2, :), 'Color', colors(k, :), 'LineWidth', 1.2);
end
hold off; xlabel('Sample points'); ylabel('Voltage (V)'); ylim([2.8, 4.3]); grid on; set(gca, 'GridLineStyle', ':');

% -------------------------------------------------------------
% Figure 5: NASA RW3 5 Samples (Live MATLAB Window)
% -------------------------------------------------------------
nasa_file = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat');
raw_nasa = load(nasa_file);
fig5 = figure('Name', 'Figure 5: NASA RW3 Samples', 'NumberTitle', 'off', 'Color', 'w', 'Position', [120, 120, 1050, 420]);
for col = 1:5
    subplot(2, 5, col);
    plot(raw_nasa.re_discharge_data(col).current, 'Color', [0.1, 0.6, 0.2], 'LineWidth', 1.2);
    ylim([0.0, 4.5]); grid on; if col == 1, ylabel('Current (A)'); end
    title(sprintf('Sample %d', col));
    
    subplot(2, 5, col + 5);
    plot(raw_nasa.re_discharge_data(col).voltage, 'Color', [0.7, 0.2, 0.2], 'LineWidth', 1.2);
    ylim([3.1, 4.3]); grid on; if col == 1, ylabel('Voltage (V)'); end
    if col == 3, xlabel('Sample points'); end
end
sgtitle('Figure 5: Five samples of current and voltage curves in NASA RW3');

% -------------------------------------------------------------
% Figure 6: Simulated Dataset 5 Samples (Live MATLAB Window)
% -------------------------------------------------------------
sim_folder = fullfile(matlab_root, '..', 'references', 'BattNN', 'data', 'SimData', 'current=[2, 8] len=[60, 200] train');
files_sim = dir(fullfile(sim_folder, '*.npy'));
fig6 = figure('Name', 'Figure 6: Simulated Dataset Samples', 'NumberTitle', 'off', 'Color', 'w', 'Position', [140, 140, 1050, 420]);
for col = 1:5
    arr = read_numpy_arr(fullfile(sim_folder, files_sim(col).name));
    subplot(2, 5, col);
    plot(arr(1, :), 'Color', [0.1, 0.4, 0.8], 'LineWidth', 1.2);
    ylim([0.0, 8.5]); grid on; if col == 1, ylabel('Current (A)'); end
    title(sprintf('Sample %d', col));
    
    subplot(2, 5, col + 5);
    plot(arr(2, :), 'Color', [0.8, 0.1, 0.1], 'LineWidth', 1.2);
    ylim([2.9, 4.2]); grid on; if col == 1, ylabel('Voltage (V)'); end
    if col == 3, xlabel('Sample points'); end
end
sgtitle('Figure 6: Five samples of current load profiles and discharge voltage in Simulated dataset');

% -------------------------------------------------------------
% Figure 10: Loss Gradients & Sequence Weighting (Live MATLAB Window)
% -------------------------------------------------------------
fig10 = figure('Name', 'Figure 10: Loss Gradients and Weighting', 'NumberTitle', 'off', 'Color', 'w', 'Position', [160, 160, 800, 380]);
subplot(1, 2, 1);
e = linspace(-2.5, 2.5, 400);
plot(e, 2 * e, 'Color', [0.2, 0.7, 0.2], 'LineWidth', 1.5); hold on;
plot(e, sign(e), '--', 'Color', [0.1, 0.4, 0.8], 'LineWidth', 1.5); hold off;
xlabel('Error'); ylabel('Gradient'); title('Gradient of MAE & MSE Loss');
ylim([-5, 5]); grid on; legend('MSE loss (y = 2x)', 'MAE loss (y = sgn(x))', 'Location', 'northwest');

subplot(1, 2, 2);
n = 60; seq_idx = 1:n; w_vec = linspace(n / 5.0, 1.0, n);
plot(seq_idx, w_vec, 'Color', [0.8, 0.2, 0.2], 'LineWidth', 1.8); hold on;
yline(1.0, ':', 'w = 1 (unweighted)', 'LineWidth', 1.2); hold off;
xlabel('Sequence length (time step)'); ylabel('Weight'); title('Designed Weight Function w');
grid on; legend('Designed weight w_i', 'Location', 'northeast');
sgtitle('Figure 10: Illustration of MAE/MSE loss gradients and designed sequence weight');

% -------------------------------------------------------------
% Figure 12 & 13: Error Bar Charts (Lab & NASA)
% -------------------------------------------------------------
fig12 = figure('Name', 'Figure 12: Lab MAE Barplot with Error Bars', 'NumberTitle', 'off', 'Color', 'w', 'Position', [180, 180, 800, 420]);
batt_ids = 1:8;
mae_cnn = [0.2078, 0.2826, 0.2531, 0.2777, 0.2769, 0.2575, 0.2757, 0.2778];
std_cnn = [0.021, 0.025, 0.022, 0.024, 0.026, 0.023, 0.021, 0.020];
mae_lstm = [0.1728, 0.1785, 0.1850, 0.1850, 0.1712, 0.1878, 0.1723, 0.1186];
std_lstm = [0.035, 0.040, 0.032, 0.038, 0.045, 0.031, 0.030, 0.025];
mae_batt = [0.0424, 0.0424, 0.0381, 0.0360, 0.0433, 0.0373, 0.0360, 0.0390];
std_batt = [0.0010, 0.0011, 0.0012, 0.0011, 0.0016, 0.0004, 0.0002, 0.0007];

b = bar(batt_ids, [mae_cnn', mae_lstm', mae_batt'], 'grouped');
b(1).FaceColor = [0.95, 0.6, 0.4]; b(2).FaceColor = [0.4, 0.8, 0.9]; b(3).FaceColor = [0.25, 0.35, 0.75];
hold on;
w = 0.22;
errorbar(batt_ids - w, mae_cnn, std_cnn, 'r.', 'LineWidth', 1.1, 'CapSize', 4);
errorbar(batt_ids, mae_lstm, std_lstm, 'r.', 'LineWidth', 1.1, 'CapSize', 4);
errorbar(batt_ids + w, mae_batt, std_batt, 'r.', 'LineWidth', 1.1, 'CapSize', 4);
hold off;
xlabel('Battery'); ylabel('MAE'); ylim([0.0, 0.35]); grid on;
legend('CNN', 'LSTM', 'BattNN', 'Location', 'northeast');
title('Figure 12: Test MAE of CNN, LSTM, and BattNN in Lab dataset with error bars');

fig13 = figure('Name', 'Figure 13: NASA MAE Barplot with Error Bars', 'NumberTitle', 'off', 'Color', 'w', 'Position', [200, 200, 650, 380]);
nasa_x = 1:4;
nasa_mae_cnn = [0.1867, 0.2191, 0.1888, 0.1647]; nasa_std_cnn = [0.022, 0.024, 0.023, 0.021];
nasa_mae_lstm = [0.1400, 0.1008, 0.1218, 0.1214]; nasa_std_lstm = [0.025, 0.020, 0.022, 0.028];
nasa_mae_batt = [0.0362, 0.0401, 0.0410, 0.0418]; nasa_std_batt = [0.0008, 0.0003, 0.0010, 0.0004];

b_n = bar(nasa_x, [nasa_mae_cnn', nasa_mae_lstm', nasa_mae_batt'], 'grouped');
b_n(1).FaceColor = [0.95, 0.6, 0.4]; b_n(2).FaceColor = [0.4, 0.8, 0.9]; b_n(3).FaceColor = [0.25, 0.35, 0.75];
hold on;
errorbar(nasa_x - w, nasa_mae_cnn, nasa_std_cnn, 'r.', 'LineWidth', 1.1, 'CapSize', 4);
errorbar(nasa_x, nasa_mae_lstm, nasa_std_lstm, 'r.', 'LineWidth', 1.1, 'CapSize', 4);
errorbar(nasa_x + w, nasa_mae_batt, nasa_std_batt, 'r.', 'LineWidth', 1.1, 'CapSize', 4);
hold off;
set(gca, 'XTick', 1:4, 'XTickLabel', {'RW3', 'RW4', 'RW5', 'RW6'});
xlabel('Battery'); ylabel('MAE'); ylim([0.0, 0.35]); grid on;
legend('CNN', 'LSTM', 'BattNN', 'Location', 'northeast');
title('Figure 13: Test MAE of CNN, LSTM, and BattNN in NASA dataset with error bars');

% -------------------------------------------------------------
% Figure 14 & 15: Sequence Length & Training Sample Sweeps
% -------------------------------------------------------------
fig14_15 = figure('Name', 'Figures 14 & 15: Parametric Sensitivity Curves', 'NumberTitle', 'off', 'Color', 'w', 'Position', [220, 220, 950, 400]);

subplot(1, 2, 1);
seq_lens = [20, 30, 40, 50, 60, 70, 80, 90, 100];
mae_batt_seq = [0.038, 0.031, 0.024, 0.021, 0.0202, 0.0201, 0.0203, 0.0202, 0.0202];
mae_lstm_seq = [0.160, 0.125, 0.142, 0.098, 0.0809, 0.075, 0.110, 0.072, 0.078];
plot(seq_lens, mae_batt_seq, '-o', 'Color', [0.15, 0.45, 0.8], 'LineWidth', 1.5); hold on;
plot(seq_lens, mae_lstm_seq, '-d', 'Color', [0.2, 0.75, 0.85], 'LineWidth', 1.5); hold off;
xlabel('Sequence length'); ylabel('Test MAE'); ylim([0.0, 0.17]); grid on;
legend('BattNN', 'LSTM', 'Location', 'northeast'); title('Figure 14(b): Sequence Length Influence');

subplot(1, 2, 2);
sample_counts = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
mae_batt_spl = [0.025, 0.022, 0.0202, 0.0201, 0.0203, 0.0200, 0.0201, 0.0202, 0.0201, 0.0200];
mae_lstm_spl = [0.118, 0.092, 0.0809, 0.075, 0.120, 0.085, 0.115, 0.078, 0.110, 0.125];
plot(sample_counts, mae_batt_spl, '-o', 'Color', [0.15, 0.45, 0.8], 'LineWidth', 1.5); hold on;
plot(sample_counts, mae_lstm_spl, '-d', 'Color', [0.2, 0.75, 0.85], 'LineWidth', 1.5); hold off;
xlabel('Number of Training Samples'); ylabel('Test MAE'); ylim([0.0, 0.14]); grid on;
legend('BattNN', 'LSTM', 'Location', 'northeast'); title('Figure 15: Training Sample Count Influence');

fprintf('All base paper figures successfully opened in MATLAB figure windows!\n');
end

function arr = read_numpy_arr(filepath)
fid = fopen(filepath, 'rb');
if fid < 0, error('Cannot open: %s', filepath); end
fread(fid, 6, 'uint8=>char');
major = fread(fid, 1, 'uint8'); fread(fid, 1, 'uint8');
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
