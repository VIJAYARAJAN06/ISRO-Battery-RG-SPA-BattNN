function [soc_phys_next, soc_bounded_next] = soc_step(soc_curr, i_load, dt, capacity_coulombs)
% SOC_STEP Computes discrete Coulomb counting integration
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Mathematical formulation:
%   delta_soc = (i_load * dt) / capacity_coulombs
%   soc_phys_next = soc_curr - delta_soc
%   soc_bounded_next = min(max(soc_phys_next, 0.0), 1.0)
%
% Sign convention:
%   i_load > 0 (Discharge) => SOC decreases
%   i_load < 0 (Charge)    => SOC increases

    assert(dt > 0, 'dt must be positive');
    assert(capacity_coulombs > 0, 'Capacity must be positive');
    
    delta_soc = (i_load * dt) / capacity_coulombs;
    soc_phys_next = soc_curr - delta_soc;
    soc_bounded_next = min(max(soc_phys_next, 0.0), 1.0);
end

