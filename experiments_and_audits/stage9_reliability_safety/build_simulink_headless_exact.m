% BUILD_SIMULINK_HEADLESS_EXACT
% Programmatic generator for high-precision 2-RC Battery Simulink Model
% Enforces exact double precision coefficients and synchronized logging

function build_simulink_headless_exact()
    model_name = 'battery_2rc_exact';
    simulink_dir = 'stage9_reliability_safety';
    if ~exist(simulink_dir, 'dir')
        mkdir(simulink_dir);
    end
    model_path = fullfile(simulink_dir, model_name);
    
    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    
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
    
    % Exact double-precision string representations for filters
    dt = 1.0;
    r1 = 0.015; c1 = 120.0; tau1 = r1 * c1;
    alpha1 = exp(-dt / tau1);
    num1_str = sprintf('%.16e', r1 * (1.0 - alpha1));
    den1_str = sprintf('[1.0, -%.16e]', alpha1);
    
    r2 = 0.025; c2 = 1500.0; tau2 = r2 * c2;
    alpha2 = exp(-dt / tau2);
    num2_str = sprintf('%.16e', r2 * (1.0 - alpha2));
    den2_str = sprintf('[1.0, -%.16e]', alpha2);
    
    % Discrete Transfer Function for RC1
    add_block('simulink/Discrete/Discrete Filter', [model_name, '/RC1_Filter']);
    set_param([model_name, '/RC1_Filter'], 'Numerator', num1_str, 'Denominator', den1_str, 'SampleTime', '1.0');
    
    % Discrete Transfer Function for RC2
    add_block('simulink/Discrete/Discrete Filter', [model_name, '/RC2_Filter']);
    set_param([model_name, '/RC2_Filter'], 'Numerator', num2_str, 'Denominator', den2_str, 'SampleTime', '1.0');
    
    % Gain for negative coulomb counting integration: -1.0 / 7200.0
    coulomb_gain_str = sprintf('-1.0 / %.16e', 7200.0);
    add_block('simulink/Math Operations/Gain', [model_name, '/Gain_Coulomb']);
    set_param([model_name, '/Gain_Coulomb'], 'Gain', coulomb_gain_str);
    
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
    close_system(model_name, 0);
    fprintf('Exact Simulink model successfully built and saved to %s.slx\n', model_path);
end

