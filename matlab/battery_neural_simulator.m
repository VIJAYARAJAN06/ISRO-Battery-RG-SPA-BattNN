function [time, current, Vt, soc, Vb, Rsp] = battery_neural_simulator(params)
    % BATTERY_NEURAL_SIMULATOR
    % Full Physics-Informed Neural Network (BattNN) battery simulation.
    % Predicts terminal voltage, SOC, OCV, and dynamic resistance for any
    % custom battery parameters and load profiles.
    
    if nargin < 1 || isempty(params)
        params = struct();
    end
    
    % Default Physical & Electrochemical Parameters
    if ~isfield(params, 'capacity_Ah'), params.capacity_Ah = 2.2; end       % 2.2 Ah cell
    if ~isfield(params, 'initial_soc'),  params.initial_soc = 1.0; end       % 100% full
    if ~isfield(params, 'dt'),           params.dt = 1.0; end                % 1 sec step
    if ~isfield(params, 'duration'),     params.duration = 100; end          % 100 sec
    if ~isfield(params, 'profile_type'), params.profile_type = 'pulse'; end  % 'pulse', 'sine', 'cc', 'custom'
    if ~isfield(params, 'amplitude'),    params.amplitude = 2.0; end         % 2 A
    if ~isfield(params, 'frequency'),    params.frequency = 0.05; end        % 0.05 Hz
    if ~isfield(params, 'V0'),           params.V0 = 4.2; end                % Nominal full OCV
    if ~isfield(params, 'Rp'),           params.Rp = 10000.0; end            % Self-discharge resistance
    if ~isfield(params, 'Rs'),           params.Rs = 0.05389; end            % Diffusion resistance
    if ~isfield(params, 'Csp'),          params.Csp = 14.822; end            % Surface capacitance
    if ~isfield(params, 'Cs'),           params.Cs = 234.387; end            % Diffusion capacitance
    
    % Generate Time Vector
    time = 0:params.dt:params.duration;
    N = length(time);
    
    % Generate Current Waveform based on selected profile
    switch lower(params.profile_type)
        case 'pulse'
            % Rest -> Load Pulse -> Rest -> High Pulse
            current = zeros(1, N);
            t1 = round(N * 0.15);
            t2 = round(N * 0.45);
            t3 = round(N * 0.65);
            t4 = round(N * 0.85);
            current(t1:t2) = params.amplitude;
            current(t3:t4) = params.amplitude * 1.5;
        case 'sine'
            % Sinusoidal fluctuating load with DC bias
            current = max(0, params.amplitude * (1 + sin(2 * pi * params.frequency * time)));
        case 'cc'
            % Constant Current discharge
            current = params.amplitude * ones(1, N);
        case 'custom'
            if isfield(params, 'custom_current') && length(params.custom_current) == N
                current = params.custom_current;
            else
                current = params.amplitude * ones(1, N);
            end
        otherwise
            current = params.amplitude * ones(1, N);
    end
    
    % Load BattNN Trained Neural Network Weights
    weights_file = fullfile(fileparts(mfilename('fullpath')), 'battnn_trained_weights.json');
    if ~exist(weights_file, 'file')
        error('BattNN weights file not found: %s', weights_file);
    end
    raw = fileread(weights_file);
    w = jsondecode(raw);
    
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
    
    % Activation Functions
    sigmoid = @(z) 1.0 ./ (1.0 + exp(-z));
    relu = @(z) max(0.0, z);
    
    % Scale Initial Charge to Battery Capacity
    % Q_total (Coulombs) = Ah * 3600
    q_max = params.capacity_Ah * 3600;
    q_init = q_max * params.initial_soc;
    
    % Reference base scale from 8000 As training domain
    scale_factor = 8000.0 / q_max;
    
    % State: [q_bulk, q_surface, q_diffusion]
    x = [q_init * scale_factor, 0.0, 0.0];
    
    % Preallocate Output Waves
    Vt = zeros(1, N);
    soc = zeros(1, N);
    Vb = zeros(1, N);
    Rsp = zeros(1, N);
    
    % Step-by-Step PINN Forward Recurrence
    for k = 1:N
        u = current(k);
        qb = x(1);
        Vsp = x(2) / params.Csp;
        Vs = x(3) / params.Cs;
        
        % Subnet 1: Neural SOC Estimator (qb -> SOC)
        h_soc = qb * W_soc0 + b_soc0;
        curr_soc = sigmoid(h_soc * W_soc1 + b_soc1);
        
        % Subnet 2: Dynamic Nonlinear Resistance Network (SOC -> Rsp)
        h_g1 = relu(curr_soc * W_g0 + b_g0);
        h_g2 = relu(h_g1 * W_g2 + b_g2);
        curr_Rsp = relu(h_g2 * W_g4 + b_g4);
        
        % Subnet 3: Physics Open Circuit Voltage Network ([qb, SOC] -> Vb)
        f_in = [qb, curr_soc];
        h_f1 = relu(f_in * W_f0 + b_f0);
        h_f2 = relu(h_f1 * W_f2 + b_f2);
        curr_Vb = sigmoid(h_f2 * W_f4 + b_f4) * params.V0;
        
        % Kirchhoff's Voltage & Current Laws (Physics State Integration)
        Vp = curr_Vb - Vsp - Vs;
        ip = Vp / params.Rp;
        ib = u + ip;
        isp = ib - Vsp * curr_Rsp;
        is_curr = ib - Vs / params.Rs;
        
        % Continuous state derivative -> Euler integration
        dx = [-ib * scale_factor, isp, is_curr] * params.dt;
        new_x = x + dx;
        
        % Predict next step state outputs
        new_qb = new_x(1);
        new_Vsp = new_x(2) / params.Csp;
        new_Vs = new_x(3) / params.Cs;
        
        new_h_soc = new_qb * W_soc0 + b_soc0;
        new_soc = sigmoid(new_h_soc * W_soc1 + b_soc1);
        
        new_f_in = [new_qb, new_soc];
        new_h_f1 = relu(new_f_in * W_f0 + b_f0);
        new_h_f2 = relu(new_h_f1 * W_f2 + b_f2);
        new_Vb = sigmoid(new_h_f2 * W_f4 + b_f4) * params.V0;
        
        new_Vt = new_Vb - new_Vsp - new_Vs;
        
        % Store predictions
        Vt(k) = new_Vt;
        soc(k) = new_soc;
        Vb(k) = new_Vb;
        Rsp(k) = curr_Rsp;
        
        x = new_x;
    end
end
