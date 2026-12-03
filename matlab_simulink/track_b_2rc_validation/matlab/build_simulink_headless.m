% BUILD_SIMULINK_HEADLESS Programmatic generator for 2-RC Battery Simulink Model
% Headless generation without opening graphical UI

function build_simulink_headless()
    model_name = 'battery_2rc_validation';
    simulink_dir = 'stage8_matlab_validation/simulink';
    if ~exist(simulink_dir, 'dir')
        mkdir(simulink_dir);
    end
    model_path = fullfile(simulink_dir, model_name);
    
    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    
    % Create without opening GUI
    new_system(model_name);
    load_system(model_name);
    
    set_param(model_name, 'SolverType', 'Fixed-step');
    set_param(model_name, 'Solver', 'FixedStepDiscrete');
    set_param(model_name, 'FixedStep', '1.0');
    set_param(model_name, 'StopTime', '188.0');
    
    % Source
    add_block('simulink/Sources/Constant', [model_name, '/Current_Load']);
    set_param([model_name, '/Current_Load'], 'Value', '2.0');
    
    % Gain for R0
    add_block('simulink/Math Operations/Gain', [model_name, '/Gain_R0']);
    set_param([model_name, '/Gain_R0'], 'Gain', '0.035');
    
    % Discrete Transfer Function for RC1: R1*(1-alpha1) / (z - alpha1)
    % For dt=1, R1=0.015, C1=120 -> tau1=1.8s, alpha1 = exp(-1/1.8) = 0.573753
    % num = 0.015 * (1 - 0.573753) = 0.0063937
    add_block('simulink/Discrete/Discrete Filter', [model_name, '/RC1_Filter']);
    set_param([model_name, '/RC1_Filter'], 'Numerator', '[0.0063937]', 'Denominator', '[1, -0.573753]', 'SampleTime', '1.0');
    
    % Discrete Transfer Function for RC2: R2*(1-alpha2) / (z - alpha2)
    % For dt=1, R2=0.025, C2=1500 -> tau2=37.5s, alpha2 = exp(-1/37.5) = 0.973685
    % num = 0.025 * (1 - 0.973685) = 0.0006579
    add_block('simulink/Discrete/Discrete Filter', [model_name, '/RC2_Filter']);
    set_param([model_name, '/RC2_Filter'], 'Numerator', '[0.0006579]', 'Denominator', '[1, -0.973685]', 'SampleTime', '1.0');
    
    % Gain for negative coulomb counting integration: -1.0 / 7200.0
    add_block('simulink/Math Operations/Gain', [model_name, '/Gain_Coulomb']);
    set_param([model_name, '/Gain_Coulomb'], 'Gain', '-1.0/7200.0');
    
    % Discrete Integrator for Coulomb counting: InitialCondition = 1.0, gainval = 1.0
    add_block('simulink/Discrete/Discrete-Time Integrator', [model_name, '/Coulomb_Counter']);
    set_param([model_name, '/Coulomb_Counter'], 'gainval', '1.0', 'InitialCondition', '1.0', 'SampleTime', '1.0');
    
    % Sinks
    add_block('simulink/Sinks/To Workspace', [model_name, '/V_RC1_Out']);
    set_param([model_name, '/V_RC1_Out'], 'VariableName', 'sim_v_rc1', 'SaveFormat', 'Array');
    
    add_block('simulink/Sinks/To Workspace', [model_name, '/V_RC2_Out']);
    set_param([model_name, '/V_RC2_Out'], 'VariableName', 'sim_v_rc2', 'SaveFormat', 'Array');
    
    add_block('simulink/Sinks/To Workspace', [model_name, '/SOC_Out']);
    set_param([model_name, '/SOC_Out'], 'VariableName', 'sim_soc', 'SaveFormat', 'Array');
    
    % Connect
    add_line(model_name, 'Current_Load/1', 'Gain_R0/1');
    add_line(model_name, 'Current_Load/1', 'RC1_Filter/1');
    add_line(model_name, 'Current_Load/1', 'RC2_Filter/1');
    add_line(model_name, 'Current_Load/1', 'Gain_Coulomb/1');
    add_line(model_name, 'Gain_Coulomb/1', 'Coulomb_Counter/1');
    
    add_line(model_name, 'RC1_Filter/1', 'V_RC1_Out/1');
    add_line(model_name, 'RC2_Filter/1', 'V_RC2_Out/1');
    add_line(model_name, 'Coulomb_Counter/1', 'SOC_Out/1');
    
    save_system(model_name, [model_path, '.slx']);
    
    % Run simulation
    sim_out = sim(model_name, 'StopTime', '10.0');
    fprintf('Simulink Model Simulated Successfully!\n');
    fprintf('  Simulated SOC at t=10s: %.4f\n', sim_out.sim_soc(end));
    fprintf('  Simulated V_RC1 at t=10s: %.4f V\n', sim_out.sim_v_rc1(end));
    fprintf('  Simulated V_RC2 at t=10s: %.4f V\n', sim_out.sim_v_rc2(end));
    
    close_system(model_name, 0);
end
