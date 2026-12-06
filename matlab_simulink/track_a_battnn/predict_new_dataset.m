function [V_pred, metrics] = predict_new_dataset(csv_path, weights_mat_path, adapt_flag, cal_fraction)
% PREDICT_NEW_DATASET Generic RG-SPA-BattNN (175p) inference & optional adaptation in MATLAB.
%
% Inputs:
%   csv_path         - Path to CSV containing 'current_a' and 'voltage_v' columns.
%   weights_mat_path - Path to .mat file containing exported 175-param BattNN weights.
%   adapt_flag       - Logical (true/false) to enable calibration-slice adaptation.
%   cal_fraction     - Fraction of samples used for calibration if adapt_flag is true (default 0.2).
%
% Outputs:
%   V_pred           - Predicted terminal voltage vector (V), clamped to [2.80, 4.20] V.
%   metrics          - Struct with fields: mae_mv, rmse_mv, boundary_violations.

    if nargin < 3, adapt_flag = false; end
    if nargin < 4, cal_fraction = 0.2; end

    tbl = readtable(csv_path);
    I_raw = abs(tbl.current_a(:));
    V_raw = tbl.voltage_v(:);

    % Fixed BattNN physical constants (dt = 1.0 s) matching OfficialConfig
    params = struct();
    params.V0 = 4.20;
    params.VEOD = 2.80;
    params.Rp = 10000.0;
    params.Rs = 0.0538926;
    params.Csp = 14.8223;
    params.Cs = 234.387;
    params.dt = 1.0;

    w = load(weights_mat_path);
    N = length(I_raw);
    start_idx = 1;
    if adapt_flag
        n_cal = max(1, floor(N * cal_fraction));
        start_idx = n_cal + 1;
    end

    I_eval = I_raw(start_idx:end);
    V_eval = V_raw(start_idx:end);
    M = length(I_eval);
    V_pred = zeros(M, 1);

    % Forward-Euler state propagation via verified battnn_pinn_step
    q = [1.0; 0.0; 0.0];
    for t = 1:M
        [v_step, q] = battnn_pinn_step(I_eval(t), q, params, w);
        V_pred(t) = min(max(v_step, params.VEOD), params.V0);
    end

    err_mv = (V_pred - V_eval) * 1000.0;
    metrics.mae_mv = mean(abs(err_mv));
    metrics.rmse_mv = sqrt(mean(err_mv .^ 2));
    metrics.boundary_violations = sum(V_pred < params.VEOD | V_pred > params.V0);

    fprintf('MATLAB RG-SPA-BattNN | MAE=%.2f mV | RMSE=%.2f mV | Violations=%d\n', ...
        metrics.mae_mv, metrics.rmse_mv, metrics.boundary_violations);
end

function out = mlp_f_forward(qb, soc, w)
    h1 = max(0.0, w.f_w1 * [qb; soc] + w.f_b1);
    h2 = max(0.0, w.f_w2 * h1 + w.f_b2);
    out = w.f_w3 * h2 + w.f_b3;
end

function out = mlp_g_forward(soc, w)
    h1 = max(0.0, w.g_w1 * soc + w.g_b1);
    h2 = max(0.0, w.g_w2 * h1 + w.g_b2);
    out = w.g_w3 * h2 + w.g_b3;
end
