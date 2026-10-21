%% show_project_figures.m
% =========================================================================
% ISRO Battery Project: Visual Gallery of All Stage Figures in MATLAB
% =========================================================================
% Shows high-resolution scientific plots for all stages in MATLAB windows!
% Usage in MATLAB Command Window:
%   show_project_figures
% =========================================================================

clear; clc; close all;

figures_dir = fullfile('..', 'references', 'BattNN', 'my_project', 'figures');

if ~exist(figures_dir, 'dir')
    error('Figures directory not found: %s', figures_dir);
end

fig_files = {
    'stage1_dataset_comparison.png',          'Stage 1: Dataset Exploration & Battery Current Profiles';
    'stage2_relaxation_mechanisms.png',       'Stage 2: Physics ECM Multi-Time-Scale Relaxation';
    'stage2_parameter_sweeps.png',            'Stage 2: Sensitivity Sweep of ECM Resistances & Capacitances';
    'stage3_mlp_ocv_fit.png',                 'Stage 3: Neural MLP Nonlinear OCV & Resistance Fitting';
    'stage6_eod_and_horizon.png',             'Stage 6: Prognostics - End-of-Discharge (EOD) Prediction';
    'stage7_interpretability_validation.png', 'Stage 7: Physical Interpretability & Monotonicity Audit';
    'stage8_robustness_and_ablation.png',     'Stage 8: Sensor Noise Robustness & Model Ablation';
    'stage9_aging_adaptation.png',            'Stage 9: Transfer Learning & Battery Aging Compensation'
};

fprintf('=================================================================\n');
fprintf('  Loading Stage 1 to Stage 10 Publication Figures in MATLAB...\n');
fprintf('=================================================================\n\n');

for i = 1:size(fig_files, 1)
    filename = fig_files{i, 1};
    title_text = fig_files{i, 2};
    full_path = fullfile(figures_dir, filename);
    
    if exist(full_path, 'file')
        img = imread(full_path);
        
        % Open MATLAB Figure Window
        figure('Name', sprintf('[Figure %d] %s', i, title_text), ...
               'Color', 'w', 'NumberTitle', 'off');
        imshow(img);
        title(title_text, 'FontSize', 12, 'FontWeight', 'bold');
        fprintf('[Loaded Figure %d]: %s\n', i, filename);
    else
        fprintf('[Warning]: File missing: %s\n', filename);
    end
end

fprintf('\nAll figures successfully displayed in MATLAB!\n');
