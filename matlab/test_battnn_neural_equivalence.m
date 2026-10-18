function [pass, max_diff] = test_battnn_neural_equivalence()
    % TEST_BATTNN_NEURAL_EQUIVALENCE
    % Validates the complete BattNN forward neural inference and KVL/KCL
    % state update in MATLAB against Python using author checkpoint weights.
    disp('--- Running Test 3: BattNN Full Neural Network Cross-Platform Equivalence ---');
    pass = true;

    weights_file = fullfile('battnn_trained_weights.json');
    py_trace_file = fullfile('..', 'results', 'metrics', 'python_battnn_neural_trace.csv');

    if ~exist(weights_file, 'file') || ~exist(py_trace_file, 'file')
        disp('FAIL: Required weight or trace file missing');
        pass = false;
        max_diff = NaN;
        return;
    end

    % Read weights
    raw = fileread(weights_file);
    w = jsondecode(raw);

    % Unpack weight matrices and biases directly (already decoded as double arrays by MATLAB)
    % PyTorch weights: (out_features, in_features), transpose to multiply column vectors or x * W'
    W_soc0 = double(w.SOC_0_weight)';
    b_soc0 = double(w.SOC_0_bias(:))';
    W_soc1 = double(w.SOC_1_weight)';
    b_soc1 = double(w.SOC_1_bias(:))';

    W_f0 = double(w.f_0_weight)';
    b_f0 = double(w.f_0_bias(:))';
    W_f2 = double(w.f_2_weight)';
    b_f2 = double(w.f_2_bias(:))';
    W_f4 = double(w.f_4_weight)';
    b_f4 = double(w.f_4_bias(:))';

    W_g0 = double(w.g_0_weight)';
    b_g0 = double(w.g_0_bias(:))';
    W_g2 = double(w.g_2_weight)';
    b_g2 = double(w.g_2_bias(:))';
    W_g4 = double(w.g_4_weight)';
    b_g4 = double(w.g_4_bias(:))';

    % Read Python trace
    py_data = readtable(py_trace_file);
    N = height(py_data);

    % Activation functions
    sigmoid = @(z) 1.0 ./ (1.0 + exp(-z));
    relu = @(z) max(0.0, z);

    % Physical constants (author defaults)
    V0 = 4.2;
    Rp = 10000.0;
    Rs = 0.0538926;
    Csp = 14.8223;
    Cs = 234.387;

    mat_Vt = zeros(N, 1);
    mat_qb = zeros(N, 1);
    mat_Vb = zeros(N, 1);

    x = [8000.0, 0.0, 0.0]; % qb, qcp, qcs

    for k = 1:N
        u = py_data.u(k);
        qb = x(1);
        Vsp = x(2) / Csp;
        Vs = x(3) / Cs;

        % SOC network: [qb] -> [SOC]
        h_soc = qb * W_soc0 + b_soc0;
        soc = sigmoid(h_soc * W_soc1 + b_soc1);

        % g network: [SOC] -> [Rsp]
        h_g1 = relu(soc * W_g0 + b_g0);
        h_g2 = relu(h_g1 * W_g2 + b_g2);
        Rsp = relu(h_g2 * W_g4 + b_g4);

        % f network: [qb, SOC] -> [Vb]
        f_in = [qb, soc];
        h_f1 = relu(f_in * W_f0 + b_f0);
        h_f2 = relu(h_f1 * W_f2 + b_f2);
        Vb = sigmoid(h_f2 * W_f4 + b_f4) * V0;

        % KVL / KCL
        Vp = Vb - Vsp - Vs;
        ip = Vp / Rp;
        ib = u + ip;
        isp = ib - Vsp * Rsp;
        is_curr = ib - Vs / Rs;

        dx = [-ib, isp, is_curr];
        new_x = x + dx;

        % Terminal voltage
        new_qb = new_x(1);
        new_Vsp = new_x(2) / Csp;
        new_Vs = new_x(3) / Cs;
        new_h_soc = new_qb * W_soc0 + b_soc0;
        new_soc = sigmoid(new_h_soc * W_soc1 + b_soc1);

        new_f_in = [new_qb, new_soc];
        new_h_f1 = relu(new_f_in * W_f0 + b_f0);
        new_h_f2 = relu(new_h_f1 * W_f2 + b_f2);
        new_Vb = sigmoid(new_h_f2 * W_f4 + b_f4) * V0;

        new_Vt = new_Vb - new_Vsp - new_Vs;

        mat_Vt(k) = new_Vt;
        mat_qb(k) = new_x(1);
        mat_Vb(k) = new_Vb;

        x = new_x;
    end

    vt_diff = abs(py_data.Vt - mat_Vt);
    max_diff = max(vt_diff);
    rmse = sqrt(mean(vt_diff.^2));

    fprintf('BattNN Neural Inference Comparison across %d steps:\n', N);
    fprintf('Max Absolute Error in Vt: %.2e V\n', max_diff);
    fprintf('RMSE in Vt: %.2e V\n', rmse);

    if max_diff > 1e-10
        disp('FAIL: BattNN neural inference differs between Python and MATLAB');
        pass = false;
    else
        disp('PASS: Full BattNN neural network matches Python within machine precision');
    end

    % Save MATLAB neural trace
    mat_trace = table(py_data.t, py_data.u, mat_qb, mat_Vb, mat_Vt, ...
        'VariableNames', {'t', 'u', 'qb', 'Vb', 'Vt'});
    writetable(mat_trace, fullfile('..', 'results', 'metrics', 'matlab_battnn_neural_trace.csv'));
end
