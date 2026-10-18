function [pass, results] = test_ecm_equations()
    % TEST_ECM_EQUATIONS Equation-level tests for 2-RC Battery ECM
    disp('--- Running Test 1: Equation-Level Boundary & Physical Bounds ---');
    pass = true;
    results = struct();

    % Parameters: battery_ecm(current, dt, R0, R1, C1, R2, C2, ocv, v1_0, v2_0)
    V0 = 4.2; R0 = 0.05; R1 = 0.01; R2 = 0.008;
    C1 = 280.0; C2 = 16.0; dt = 1.0;
    
    % Test A: Zero Current (Relaxation)
    I_zero = zeros(10, 1);
    res_zero = battery_ecm(I_zero, dt, R0, R1, C1, R2, C2, V0, 0.0, 0.0);
    Vt_zero = res_zero.terminal_voltage;
    if any(isnan(Vt_zero)) || any(Vt_zero ~= 4.2)
        disp('FAIL: Zero current should maintain constant 4.2V');
        pass = false;
    else
        disp('PASS: Zero current relaxation test passed');
    end

    % Test B: Step Current Physical Direction (Ohmic Drop)
    I_step = [0; 5; 5; 5]; % 5A discharge
    res_step = battery_ecm(I_step, dt, R0, R1, C1, R2, C2, V0, 0.0, 0.0);
    Vt_step = res_step.terminal_voltage;
    expected_instant_drop = 5.0 * R0; % 0.25 V
    actual_drop = Vt_step(1) - Vt_step(2);
    if abs(actual_drop - expected_instant_drop) > 1e-4
        disp(['FAIL: Ohmic drop mismatch. Expected: ' num2str(expected_instant_drop) ', got: ' num2str(actual_drop)]);
        pass = false;
    else
        disp('PASS: Step discharge instant ohmic drop test passed');
    end

    results.zero_current_pass = pass;
end
