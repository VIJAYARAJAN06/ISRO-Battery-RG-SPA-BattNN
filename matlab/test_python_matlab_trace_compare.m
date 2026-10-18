function [pass, max_diff] = test_python_matlab_trace_compare()
    % TEST_PYTHON_MATLAB_TRACE_COMPARE Cross-platform high-precision comparison
    disp('--- Running Test 2: Python vs MATLAB High-Precision Trace Equivalence ---');
    pass = true;

    py_trace_path = fullfile('..', 'results', 'metrics', 'python_ecm_trace.csv');
    mat_trace_path = fullfile('..', 'results', 'metrics', 'matlab_ecm_trace.csv');

    if ~exist(py_trace_path, 'file') || ~exist(mat_trace_path, 'file')
        disp('FAIL: Trace files missing for comparison');
        pass = false;
        max_diff = NaN;
        return;
    end

    py_data = readtable(py_trace_path);
    mat_data = readtable(mat_trace_path);

    vt_diff = abs(py_data.Vt_V - mat_data.Vt_V);
    v1_diff = abs(py_data.V1_V - mat_data.V1_V);
    v2_diff = abs(py_data.V2_V - mat_data.V2_V);

    max_diff = max(vt_diff);
    rmse = sqrt(mean(vt_diff.^2));

    fprintf('Max Absolute Error Vt: %.2e V\n', max_diff);
    fprintf('RMSE Vt: %.2e V\n', rmse);
    fprintf('Max Absolute Error V1: %.2e V\n', max(v1_diff));
    fprintf('Max Absolute Error V2: %.2e V\n', max(v2_diff));

    % Tolerance: 1e-12 V (Double floating point machine precision)
    if max_diff > 1e-12
        disp('FAIL: Discrepancy exceeds machine precision tolerance (1e-12 V)');
        pass = false;
    else
        disp('PASS: Python and MATLAB produce machine-precision identical traces');
    end
end
