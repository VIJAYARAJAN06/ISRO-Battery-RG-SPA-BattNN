function [v_term, v_ohmic] = terminal_voltage(ocv_val, v1_val, v2_val, i_load, r0)
% TERMINAL_VOLTAGE Calculates cell terminal voltage from equivalent circuit components
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Formulation:
%   v_ohmic = i_load * r0
%   v_term = ocv_val - v1_val - v2_val - v_ohmic

    v_ohmic = i_load * r0;
    v_term = ocv_val - v1_val - v2_val - v_ohmic;
end

