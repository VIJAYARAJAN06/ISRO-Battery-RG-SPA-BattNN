function [results_table, state_history] = simulate_2rc(config, current_series, time_series, ocv_csv_path)
% SIMULATE_2RC Independent MATLAB batch simulation of 2-RC battery physics
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Replicates the exact Stage 3 Python BatteryPhysicsEngine.simulate() behavior.

    if nargin < 4 || isempty(ocv_csv_path)
        ocv_csv_path = 'stage8_matlab_validation/reference_export/OCV_LOOKUP.csv';
    end
    
    n = length(current_series);
    assert(length(time_series) == n, 'Current and time series length mismatch');
    
    % Preallocate state arrays
    soc_phys = zeros(n, 1);
    soc_bound = zeros(n, 1);
    v_fast = zeros(n, 1);
    v_slow = zeros(n, 1);
    ocv = zeros(n, 1);
    v_ohmic = zeros(n, 1);
    v_term = zeros(n, 1);
    
    % Initialize states
    curr_soc_phys = config.initial_soc;
    curr_soc_bound = config.initial_soc;
    curr_v1 = 0.0;
    curr_v2 = 0.0;
    
    r0 = config.r0_ohmic;
    r1 = config.r1_fast;
    c1 = config.c1_fast;
    r2 = config.r2_slow;
    c2 = config.c2_slow;
    cap_c = config.nominal_capacity_coulombs;
    
    last_t = time_series(1);
    
    for k = 1:n
        t = time_series(k);
        i_load = current_series(k);
        
        if k == 1
            dt = 1.0;
        else
            dt = t - last_t;
            if dt <= 0
                dt = 1.0;
            end
        end
        last_t = t;
        
        % In Stage 3 Python implementation:
        % At step k, physical states are updated using i_load and dt:
        [curr_v1, curr_v2] = rc_zoh_step(curr_v1, curr_v2, i_load, dt, r1, c1, r2, c2);
        [curr_soc_phys, curr_soc_bound] = soc_step(curr_soc_phys, i_load, dt, cap_c);
        
        ocv_k = ocv_lookup(curr_soc_bound, ocv_csv_path);
        [v_term_k, v_ohmic_k] = terminal_voltage(ocv_k, curr_v1, curr_v2, i_load, r0);
        
        soc_phys(k) = curr_soc_phys;
        soc_bound(k) = curr_soc_bound;
        v_fast(k) = curr_v1;
        v_slow(k) = curr_v2;
        ocv(k) = ocv_k;
        v_ohmic(k) = v_ohmic_k;
        v_term(k) = v_term_k;
    end
    
    results_table = table(time_series, current_series, soc_phys, soc_bound, ...
        v_fast, v_slow, ocv, v_ohmic, v_term, ...
        'VariableNames', {'time_s', 'current_a', 'soc_physical', 'soc_bounded', ...
        'v_fast_v', 'v_slow_v', 'ocv_v', 'v_ohmic_v', 'v_terminal_model_v'});
        
    state_history = struct('v_fast', v_fast, 'v_slow', v_slow, 'soc', soc_phys);
end

