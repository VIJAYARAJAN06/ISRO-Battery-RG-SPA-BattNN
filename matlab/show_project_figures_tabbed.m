%% show_project_figures_tabbed.m
% Displays all project figures inside a single clean tabbed MATLAB window
clear; clc; close all;

figures_dir = fullfile('..', 'references', 'BattNN', 'my_project', 'figures');

fig_files = {
    'stage1_dataset_comparison.png',          'Stage 1: Datasets';
    'stage2_relaxation_mechanisms.png',       'Stage 2: Relaxation';
    'stage2_parameter_sweeps.png',            'Stage 2: Sweeps';
    'stage3_mlp_ocv_fit.png',                 'Stage 3: MLP OCV';
    'stage6_eod_and_horizon.png',             'Stage 6: EOD Prognosis';
    'stage7_interpretability_validation.png', 'Stage 7: Interpretability';
    'stage8_robustness_and_ablation.png',     'Stage 8: Robustness';
    'stage9_aging_adaptation.png',            'Stage 9: Aging Adaptation'
};

hFig = figure('Name', 'ISRO Project: Master Publication Results Gallery', ...
              'Color', 'w', 'Position', [100, 80, 1100, 750], 'NumberTitle', 'off');

tabGroup = uitabgroup(hFig);

for i = 1:size(fig_files, 1)
    filename = fig_files{i, 1};
    tab_name = fig_files{i, 2};
    full_path = fullfile(figures_dir, filename);
    
    if exist(full_path, 'file')
        tab = uitab(tabGroup, 'Title', tab_name);
        ax = axes('Parent', tab);
        img = imread(full_path);
        imshow(img, 'Parent', ax);
        title(ax, tab_name, 'FontSize', 12, 'FontWeight', 'bold');
    end
end
fprintf('Master Figure Gallery ready in MATLAB Tabs!\n');
