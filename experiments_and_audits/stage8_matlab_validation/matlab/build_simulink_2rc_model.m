% BUILD_SIMULINK_2RC_MODEL Programmatic generator for 2-RC Battery Simulink Model
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 Simulink Cross-Validation

function build_simulink_2rc_model()
    model_name = 'battery_2rc_validation';
    simulink_dir = 'stage8_matlab_validation/simulink';
    if ~exist(simulink_dir, 'dir')
        mkdir(simulink_dir);
    end
    
    model_path = fullfile(simulink_dir, model_name);
    
    % Close if open
    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    
    % Create new system
    new_system(model_name);
    open_system(model_name);
    
    % Set solver configuration
    set_param(model_name, 'SolverType', 'Fixed-step');
    set_param(model_name, 'Solver', 'FixedStepDiscrete');
    set_param(model_name, 'FixedStep', '1.0');
    set_param(model_name, 'StopTime', '188.0');
    
    % Add Inport (Current load)
    add_block('simulink/Sources/From Workspace', [model_name, '/Current_Input']);
    set_param([model_name, '/Current_Input'], 'VariableName', 'sim_current_in');
    
    % Add MATLAB System / Function Block executing exact ZOH 2-RC physics
    add_block('simulink/User-Defined Functions/MATLAB Function', [model_name, '/Exact_2RC_ZOH_Physics']);
    
    block_h = find_system(model_name, 'Name', 'Exact_2RC_ZOH_Physics');
    sfun_path = [model_name, '/Exact_2RC_ZOH_Physics'];
    
    chart_h = find_system(model_name, 'FindAll', 'on', 'type', 'chart');
    
    % MATLAB Function script definition
    f_code = sprintf([...
        'function [v_term, soc, v_fast, v_slow] = Exact_2RC_ZOH_Physics(i_load)\n', ...
        '%% Exact Analytical ZOH Dual-RC Discrete Update\n', ...
        'persistent v1 v2 soc_p\n', ...
        'if isempty(v1)\n', ...
        '    v1 = 0.0;\n', ...
        '    v2 = 0.0;\n', ...
        '    soc_p = 1.0;\n', ...
        'end\n', ...
        'dt = 1.0;\n', ...
        'r0 = 0.035; r1 = 0.015; c1 = 120.0; r2 = 0.025; c2 = 1500.0; cap_c = 7200.0;\n', ...
        'alpha1 = exp(-dt / (r1 * c1));\n', ...
        'alpha2 = exp(-dt / (r2 * c2));\n', ...
        'v1 = alpha1 * v1 + r1 * (1.0 - alpha1) * i_load;\n', ...
        'v2 = alpha2 * v2 + r2 * (1.0 - alpha2) * i_load;\n', ...
        'soc_p = soc_p - (i_load * dt) / cap_c;\n', ...
        'soc = min(max(soc_p, 0.0), 1.0);\n', ...
        'v_fast = v1;\n', ...
        'v_slow = v2;\n', ...
        '%% Polynomial OCV fit for BasePaper\n', ...
        'ocv = 3.01 + 1.19 * soc;\n', ...
        'v_term = ocv - v1 - v2 - i_load * r0;\n', ...
        'end\n']);
        
    set_param(sfun_path, 'MATLABFunctionText', f_code);
    
    % Add Outport blocks
    add_block('simulink/Sinks/To Workspace', [model_name, '/To_Workspace_Vterm']);
    set_param([model_name, '/To_Workspace_Vterm'], 'VariableName', 'simulink_v_term', 'SaveFormat', 'Array');
    
    add_block('simulink/Sinks/To Workspace', [model_name, '/To_Workspace_SOC']);
    set_param([model_name, '/To_Workspace_SOC'], 'VariableName', 'simulink_soc', 'SaveFormat', 'Array');
    
    % Connect blocks
    add_line(model_name, 'Current_Input/1', 'Exact_2RC_ZOH_Physics/1');
    add_line(model_name, 'Exact_2RC_ZOH_Physics/1', 'To_Workspace_Vterm/1');
    add_line(model_name, 'Exact_2RC_ZOH_Physics/2', 'To_Workspace_SOC/1');
    
    % Save model
    save_system(model_name, [model_path, '.slx']);
    close_system(model_name);
    fprintf('Successfully built and saved Simulink model: %s.slx\n', model_path);
end

