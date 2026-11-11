function [v1_next, v2_next] = rc_zoh_step(v1_curr, v2_curr, i_load, dt, r1, c1, r2, c2)
% RC_ZOH_STEP Computes exact analytical Zero-Order Hold (ZOH) update for 2-RC network
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Mathematical formulation (matching Stage 3):
%   alpha_1 = exp(-dt / (r1 * c1))
%   alpha_2 = exp(-dt / (r2 * c2))
%   v1_next = alpha_1 * v1_curr + r1 * (1 - alpha_1) * i_load
%   v2_next = alpha_2 * v2_curr + r2 * (1 - alpha_2) * i_load

    assert(dt > 0, 'dt must be positive');
    tau1 = r1 * c1;
    tau2 = r2 * c2;
    
    alpha1 = exp(-dt / tau1);
    alpha2 = exp(-dt / tau2);
    
    v1_next = alpha1 * v1_curr + r1 * (1.0 - alpha1) * i_load;
    v2_next = alpha2 * v2_curr + r2 * (1.0 - alpha2) * i_load;
end

