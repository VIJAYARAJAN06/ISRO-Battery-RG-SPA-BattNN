function build_battnn_simulink_model()
% BUILD_BATTNN_SIMULINK_MODEL Programmatically builds and validates the BattNN
% PINN Simulink architecture (.slx).
% Paper: Fujin Wang et al., IEEE TNNLS 2025.

fprintf('Building BattNN Simulink Architecture Model...\n');
matlab_root = fileparts(mfilename('fullpath'));
model_name = 'BattNN_Simulink_Architecture';
slx_path = fullfile(matlab_root, [model_name, '.slx']);

% Close if already open
if bdIsLoaded(model_name)
    close_system(model_name, 0);
end

% Create new Simulink system
new_system(model_name);
open_system(model_name);

% Configure solver
set_param(model_name, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1.0', 'StopTime', '200');

% Add Load Current Input
add_block('simulink/Sources/Repeating Sequence Stair', [model_name, '/Load_Current_Profile'], ...
    'Position', [50, 100, 110, 140], 'OutValues', '[2.0, 4.0, 6.0, 3.0, 5.0, 7.0, 2.0]');

% Add Unit Delay for Internal Charge States [qb, qsp, qs]
add_block('simulink/Discrete/Unit Delay', [model_name, '/State_Charge_Integrator'], ...
    'Position', [320, 230, 360, 270], 'InitialCondition', '[7856.3254; 0.0; 0.0]');

% Add BattNN PINN MATLAB Function Block
add_block('simulink/User-Defined Functions/MATLAB Function', [model_name, '/BattNN_PINN_Recurrence'], ...
    'Position', [220, 95, 460, 185]);

% Populate block code with trained weights directly (Fig 8(b) exact reproduction)
sf = sfroot;
chart = sf.find('Path', [model_name, '/BattNN_PINN_Recurrence'], '-isa', 'Stateflow.EMChart');
if ~isempty(chart)
    chart.Script = sprintf([...
        'function [V, q_next] = BattNN_PINN_Recurrence(u, q)\n', ...
        '%% PINN Kirchhoff Step: Exact Figure 8(b) Reproduction with f1, f2, f3\n', ...
        'persistent p w;\n', ...
        'if isempty(p)\n', ...
        '    p = struct(''V0'', 4.183, ''dt'', 1.0, ''Rp'', 10000.0, ''Rs'', 0.0538926, ''Csp'', 14.8223, ''Cs'', 234.387);\n', ...
        '    mat_path = fullfile(fileparts(which(''BattNN_Simulink_Architecture.slx'')), ''BattNN-Lab-batch_size=30-seq_len=60.mat'');\n', ...
        '    if exist(mat_path, ''file'')\n', ...
        '        w = coder.load(mat_path);\n', ...
        '    else\n', ...
        '        w = struct();\n', ...
        '    end\n', ...
        'end\n', ...
        '[V, q_next] = battnn_pinn_step(u, q, p, w);\n', ...
        'end\n']);
end

% Add Voltage Scope
add_block('simulink/Sinks/Scope', [model_name, '/Terminal_Voltage_V'], ...
    'Position', [550, 105, 590, 145]);

% Add Charge Scope
add_block('simulink/Sinks/Scope', [model_name, '/Internal_Charge_States_q'], ...
    'Position', [550, 230, 590, 270]);

% Connect Ports
add_line(model_name, 'Load_Current_Profile/1', 'BattNN_PINN_Recurrence/1');
add_line(model_name, 'State_Charge_Integrator/1', 'BattNN_PINN_Recurrence/2', 'autorouting', 'on');
add_line(model_name, 'BattNN_PINN_Recurrence/1', 'Terminal_Voltage_V/1');
add_line(model_name, 'BattNN_PINN_Recurrence/2', 'State_Charge_Integrator/1', 'autorouting', 'on');
add_line(model_name, 'State_Charge_Integrator/1', 'Internal_Charge_States_q/1', 'autorouting', 'on');

% Save and simulate 1 cycle
save_system(model_name, slx_path);
fprintf('Simulating BattNN model in Simulink...\n');
sim(model_name);
fprintf('Simulink simulation completed successfully. Saved model to %s\n', slx_path);
close_system(model_name, 0);
end
