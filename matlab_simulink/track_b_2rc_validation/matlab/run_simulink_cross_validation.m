% RUN_SIMULINK_CROSS_VALIDATION
% Simulates battery_2rc_validation.slx and cross-compares directly with MATLAB script & Python reference

function run_simulink_cross_validation()
    model_name = 'battery_2rc_validation';
    model_dir = 'stage8_matlab_validation/simulink';
    output_dir = 'stage8_matlab_validation';
    addpath(model_dir);
    
    load_system(fullfile(model_dir, model_name));
    
    % Simulate for 188 seconds (matching BasePaper_Lab1 duration)
    sim_out = sim(model_name, 'StopTime', '188.0');
    
    t_sim = (0:188)';
    soc_sim = sim_out.sim_soc(:);
    v_rc1_sim = sim_out.sim_v_rc1(:);
    v_rc2_sim = sim_out.sim_v_rc2(:);
    
    % Compare against MATLAB script simulate_2rc for constant 2A discharge
    cfg = struct('initial_soc', 1.0, 'nominal_capacity_coulombs', 7200.0, ...
        'r0_ohmic', 0.035, 'r1_fast', 0.015, 'c1_fast', 120.0, ...
        'r2_slow', 0.025, 'c2_slow', 1500.0, 'v0_upper_cutoff', 4.20, 'veod_lower_cutoff', 2.80);
    
    curr_const = 2.0 * ones(length(t_sim), 1);
    [mat_res, ~] = simulate_2rc(cfg, curr_const, t_sim);
    
    diff_soc = abs(soc_sim - mat_res.soc_physical);
    diff_v1 = abs(v_rc1_sim - mat_res.v_fast_v);
    diff_v2 = abs(v_rc2_sim - mat_res.v_slow_v);
    
    fprintf('=== SIMULINK VS MATLAB SCRIPT EQUIVALENCE ===\n');
    fprintf('  Max Diff SOC:   %.2e\n', max(diff_soc));
    fprintf('  Max Diff V_RC1: %.2e V\n', max(diff_v1));
    fprintf('  Max Diff V_RC2: %.2e V\n', max(diff_v2));
    
    sim_tbl = table({'BasePaper_Lab1_Constant2A'}, max(diff_soc), mean(diff_soc), ...
        max(diff_v1), mean(diff_v1), max(diff_v2), mean(diff_v2), ...
        'VariableNames', {'condition', 'max_diff_soc', 'mae_diff_soc', ...
        'max_diff_vrc1_v', 'mae_diff_vrc1_v', 'max_diff_vrc2_v', 'mae_diff_vrc2_v'});
        
    writetable(sim_tbl, fullfile(output_dir, 'SIMULINK_COMPARISON.csv'));
    fprintf('Saved SIMULINK_COMPARISON.csv\n');
    
    close_system(model_name, 0);
end

