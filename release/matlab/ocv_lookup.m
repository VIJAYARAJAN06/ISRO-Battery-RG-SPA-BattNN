function ocv_val = ocv_lookup(soc_query, ocv_csv_path)
% OCV_LOOKUP Evaluates Open Circuit Voltage via linear interpolation
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Implements linear interpolation matching Python scipy.interpolate.interp1d
% with flat boundary extrapolation outside [0.0, 1.0].

    persistent soc_table ocv_table
    
    if isempty(soc_table) || nargin >= 2 && ~isempty(ocv_csv_path)
        if nargin < 2 || isempty(ocv_csv_path)
            ocv_csv_path = 'stage8_matlab_validation/reference_export/OCV_LOOKUP.csv';
        end
        tbl = readtable(ocv_csv_path);
        soc_table = double(tbl.soc);
        ocv_table = double(tbl.ocv_v);
    end
    
    % Clamp query to [soc_min, soc_max] to replicate Python flat extrapolation
    soc_clamped = min(max(soc_query, min(soc_table)), max(soc_table));
    ocv_val = interp1(soc_table, ocv_table, soc_clamped, 'linear');
end

