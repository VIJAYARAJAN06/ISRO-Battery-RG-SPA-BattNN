function validate_battery_config(config)
% VALIDATE_BATTERY_CONFIG Validates physical battery configuration parameters
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation

    assert(config.nominal_capacity_coulombs > 0, 'Capacity must be positive');
    assert(config.r0_ohmic > 0, 'R0 must be positive');
    assert(config.r1_fast > 0, 'R1 must be positive');
    assert(config.c1_fast > 0, 'C1 must be positive');
    assert(config.r2_slow > 0, 'R2 must be positive');
    assert(config.c2_slow > 0, 'C2 must be positive');
    assert(config.v0_upper_cutoff > config.veod_lower_cutoff, 'V_upper must be strictly greater than V_lower');
    assert(config.initial_soc >= 0 && config.initial_soc <= 1.0, 'Initial SOC must be in [0, 1]');
end

