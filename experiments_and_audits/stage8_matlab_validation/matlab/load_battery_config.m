function config = load_battery_config(config_csv_path, target_dataset_id)
% LOAD_BATTERY_CONFIG Loads strongly validated battery parameters from CSV
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Usage:
%   config = load_battery_config('stage8_matlab_validation/reference_export/BATTERY_CONFIG.csv', 'BasePaper_Lab1')

    if nargin < 2
        error('Both config_csv_path and target_dataset_id must be provided.');
    end
    
    opts = detectImportOptions(config_csv_path);
    tbl = readtable(config_csv_path, opts);
    
    match_idx = find(strcmp(tbl.dataset_id, target_dataset_id));
    if isempty(match_idx)
        error('Dataset ID %s not found in %s', target_dataset_id, config_csv_path);
    end
    
    row = tbl(match_idx(1), :);
    config = struct();
    config.dataset_id = char(row.dataset_id);
    config.cell_id = char(row.cell_id);
    config.nominal_capacity_ah = double(row.nominal_capacity_ah);
    config.nominal_capacity_coulombs = double(row.nominal_capacity_coulombs);
    config.r0_ohmic = double(row.r0_ohmic);
    config.r1_fast = double(row.r1_fast);
    config.c1_fast = double(row.c1_fast);
    config.r2_slow = double(row.r2_slow);
    config.c2_slow = double(row.c2_slow);
    config.v0_upper_cutoff = double(row.v0_upper_cutoff);
    config.veod_lower_cutoff = double(row.veod_lower_cutoff);
    config.initial_soc = double(row.initial_soc);
    config.provenance = char(row.provenance);
    
    validate_battery_config(config);
end

