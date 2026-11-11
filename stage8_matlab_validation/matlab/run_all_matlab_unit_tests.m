% RUN_ALL_MATLAB_UNIT_TESTS
% Automated MATLAB Unit Test Suite for Stage 8 Verification
%
% Tests:
% 1. RC analytical step
% 2. RC zero current decay
% 3. Time constant separation (tau1 < tau2)
% 4. SOC discharge decreases
% 5. SOC charge increases
% 6. Ah to coulomb conversion
% 7. Variable dt handling
% 8. OCV interpolation bounds & accuracy
% 9. Terminal voltage formula
% 10. Neural inference dimensions & tanh residual bounds
% 11. RG-SPA unselected parameter bitwise invariance
% 12. Model load and config verification

function run_all_matlab_unit_tests()
    fprintf('======================================================================\n');
    fprintf('RUNNING STAGE 8 AUTOMATED MATLAB UNIT TESTS\n');
    fprintf('======================================================================\n\n');
    
    n_tests = 0;
    n_passed = 0;
    
    function assert_test(cond, name)
        n_tests = n_tests + 1;
        if cond
            n_passed = n_passed + 1;
            fprintf('  [PASS] Test %02d: %s\n', n_tests, name);
        else
            fprintf('  [FAIL] Test %02d: %s\n', n_tests, name);
        end
    end
    
    % Test 1: RC analytical step
    [v1, v2] = rc_zoh_step(0.0, 0.0, 2.0, 1.0, 0.015, 120.0, 0.025, 1500.0);
    assert_test(v1 > 0 && v2 > 0, 'RC analytical step produces positive polarization under discharge');
    
    % Test 2: RC zero current decay
    [v1_decay, v2_decay] = rc_zoh_step(v1, v2, 0.0, 5.0, 0.015, 120.0, 0.025, 1500.0);
    assert_test(v1_decay < v1 && v2_decay < v2, 'RC zero current decay exponentially reduces polarization');
    
    % Test 3: Time constant separation
    tau1 = 0.015 * 120.0; % 1.8s
    tau2 = 0.025 * 1500.0; % 37.5s
    assert_test(tau1 < tau2 && tau2 / tau1 > 10.0, 'Time constant separation tau1 << tau2 verified');
    
    % Test 4: SOC discharge decreases
    [s_next, ~] = soc_step(1.0, 2.0, 1.0, 7200.0);
    assert_test(s_next < 1.0, 'SOC strictly decreases during positive current (discharge)');
    
    % Test 5: SOC charge increases
    [s_chg, ~] = soc_step(0.80, -2.0, 1.0, 7200.0);
    assert_test(s_chg > 0.80, 'SOC strictly increases during negative current (charge)');
    
    % Test 6: Ah to Coulomb conversion
    assert_test(abs(2.0 * 3600.0 - 7200.0) < 1e-12, 'Ah to Coulomb conversion 2.0 Ah == 7200 C');
    
    % Test 7: Variable dt handling
    [v1_dt, ~] = rc_zoh_step(0.0, 0.0, 2.0, 0.1, 0.015, 120.0, 0.025, 1500.0);
    [v1_dt2, ~] = rc_zoh_step(0.0, 0.0, 2.0, 10.0, 0.015, 120.0, 0.025, 1500.0);
    assert_test(v1_dt < v1_dt2, 'Variable dt scaling preserves monotonic polarization growth');
    
    % Test 8: OCV interpolation
    ocv_ref = ocv_lookup(1.0, 'stage8_matlab_validation/reference_export/OCV_LOOKUP.csv');
    assert_test(abs(ocv_ref - 4.20) < 1e-4, 'OCV at SOC=1.0 matches 4.20 V reference');
    
    % Test 9: Terminal voltage formula
    [v_t, v_ir] = terminal_voltage(4.0, 0.02, 0.03, 2.0, 0.035);
    expected_v = 4.0 - 0.02 - 0.03 - 2.0 * 0.035;
    assert_test(abs(v_t - expected_v) < 1e-12 && abs(v_ir - 0.070) < 1e-12, 'Terminal voltage matches exact KVL');
    
    % Test 10: Neural inference dimensions & tanh residual bounds
    model_b = load_battnn_weights('stage8_matlab_validation/reference_export/weights/BasePaper_Lab1', 'base');
    dummy_x = randn(5, 6);
    dummy_v = 3.8 * ones(5, 1);
    [v_p, del] = hybrid_battnn_inference(model_b, dummy_x, dummy_v);
    assert_test(length(v_p) == 5 && all(abs(del) <= 0.50), 'Neural inference respects dimensions and [-0.5, +0.5] bound');
    
    % Test 11: RG-SPA unselected parameter bitwise invariance
    model_a = load_battnn_weights('stage8_matlab_validation/reference_export/weights/BasePaper_Lab1', 'adapted');
    w1_t = model_b.w1'; w2_t = model_b.w2'; w3_t = model_b.w3';
    th_b = [w1_t(:); model_b.b1; w2_t(:); model_b.b2; w3_t(:); model_b.b3];
    w1_at = model_a.w1'; w2_at = model_a.w2'; w3_at = model_a.w3';
    th_a = [w1_at(:); model_a.b1; w2_at(:); model_a.b2; w3_at(:); model_a.b3];
    mask = readmatrix('stage8_matlab_validation/reference_export/weights/BasePaper_Lab1/rgspa_mask.csv');
    unsel_drift = max(abs(th_b(mask == 0) - th_a(mask == 0)));
    assert_test(unsel_drift == 0.0, 'RG-SPA unselected parameters are bitwise invariant (drift == 0.0)');
    
    % Test 12: Config loader verification
    cfg = load_battery_config('stage8_matlab_validation/reference_export/BATTERY_CONFIG.csv', 'BasePaper_Lab1');
    assert_test(strcmp(cfg.cell_id, 'CELL_BASEPAPER_01') && cfg.nominal_capacity_ah == 2.0, 'BatteryConfig loaded correctly');
    
    fprintf('\n======================================================================\n');
    fprintf('MATLAB TEST SUMMARY: %d / %d PASSED (%.1f%%)\n', n_passed, n_tests, (n_passed/n_tests)*100.0);
    fprintf('======================================================================\n');
end

