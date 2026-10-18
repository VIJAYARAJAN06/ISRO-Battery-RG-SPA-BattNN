function all_pass = run_all_validation()
    % RUN_ALL_VALIDATION Master test suite for MATLAB Battery ECM & PINN audit
    fprintf('=====================================================\n');
    fprintf('MATLAB Comprehensive Battery Validation Suite\n');
    fprintf('MATLAB Version: %s\n', version);
    fprintf('=====================================================\n\n');

    % Step 1: Run standard ECM simulation to regenerate latest trace
    validate_ecm();

    % Step 2: Run Equation Tests
    [eq_pass, ~] = test_ecm_equations();

    % Step 3: Run Python vs MATLAB 2-RC ECM Comparison
    [comp_pass, max_diff_ecm] = test_python_matlab_trace_compare();

    % Step 4: Run Full BattNN Neural Network PINN Cross-Platform Validation
    [battnn_pass, max_diff_battnn] = test_battnn_neural_equivalence();

    all_pass = eq_pass && comp_pass && battnn_pass;

    % Save results summary to results/matlab/
    out_dir = fullfile('..', 'results', 'matlab');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    summary_file = fullfile(out_dir, 'matlab_validation_summary.json');
    fid = fopen(summary_file, 'w');
    fprintf(fid, '{\n');
    fprintf(fid, '  "matlab_version": "%s",\n', version);
    fprintf(fid, '  "equation_tests_passed": %s,\n', mat2str(eq_pass));
    fprintf(fid, '  "ecm_cross_platform_passed": %s,\n', mat2str(comp_pass));
    fprintf(fid, '  "ecm_max_diff_vt": %.4e,\n', max_diff_ecm);
    fprintf(fid, '  "battnn_neural_cross_platform_passed": %s,\n', mat2str(battnn_pass));
    fprintf(fid, '  "battnn_neural_max_diff_vt": %.4e,\n', max_diff_battnn);
    fprintf(fid, '  "all_tests_passed": %s\n', mat2str(all_pass));
    fprintf(fid, '}\n');
    fclose(fid);

    fprintf('\n=====================================================\n');
    if all_pass
        fprintf('ALL IMPLEMENTED MATLAB VALIDATION TESTS PASSED\n');
        fprintf('Results saved to: %s\n', summary_file);
    else
        fprintf('TEST SUITE FAILED\n');
    end
    fprintf('=====================================================\n');
end


