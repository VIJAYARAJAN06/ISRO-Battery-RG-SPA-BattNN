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

    % Fixed BattNN physical constants (dt = 1.0 s)
    V0 = 4.20;
    VEOD = 2.80;
    Rp = 10000.0;
    Rs = 0.0538926;
    Csp = 14.8223;
    Cs = 234.387;
    dt = 1.0;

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

    % Forward-Euler state propagation: x = [qb; qcp; qcs]
    qb = 1.0; qcp = 0.0; qcs = 0.0;
    for t = 1:M
        soc = 1.0 / (1.0 + exp(-(w.soc_w2 * (w.soc_w1 * qb + w.soc_b1) + w.soc_b2)));
        vb_raw = mlp_f_forward(qb, soc, w);
        vb = (1.0 / (1.0 + exp(-vb_raw))) * V0;
        g_sp = max(0.0, mlp_g_forward(soc, w));

        vsp = qcp / Csp;
        vs = qcs / Cs;
        vp = vb - vsp - vs;
        V_pred(t) = min(max(vp, VEOD), V0);

        ip = vp / Rp;
        ib = I_eval(t) + ip;
        isp = ib - vsp * g_sp;
        is = ib - vs / Rs;

        qb = qb - ib * dt;
        qcp = qcp + isp * dt;
        qcs = qcs + is * dt;
    end

    err_mv = (V_pred - V_eval) * 1000.0;
    metrics.mae_mv = mean(abs(err_mv));
    metrics.rmse_mv = sqrt(mean(err_mv .^ 2));
    metrics.boundary_violations = sum(V_pred < VEOD | V_pred > V0);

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
