%% build_battnn_subsystem_blocks.m
% =========================================================================
% Builds the Explicit Visual Subsystem Architecture of Fig. 8(b)
% Individual visual blocks for:
%   - [Subsystem: Neural Network f1 (qb -> SOC)]
%   - [Subsystem: Neural Network f2 (qb, SOC -> Vb)]
%   - [Subsystem: Neural Network f3 (SOC -> 1/Rsp)]
%   - [Discrete Unit Delays & Kirchhoff Sum/Product Blocks]
% =========================================================================

clear; clc;
modelName = 'BattNN_Visual_Architecture';

if bdIsLoaded(modelName)
    close_system(modelName, 0);
end

new_system(modelName);
open_system(modelName);

set_param(modelName, 'StopTime', '100');
set_param(modelName, 'Solver', 'FixedStepDiscrete');
set_param(modelName, 'FixedStep', '1.0');

% Input Current
add_block('simulink/Sources/Pulse Generator', [modelName, '/Input_Current_I'], ...
    'Position', [40, 240, 90, 280], 'Period', '30', 'PulseWidth', '50', 'Amplitude', '2.0');

% Main Subsystem: BattNN_Cell (Fig 8b)
cellSys = [modelName, '/BattNN_Physics_Neural_Cell_Fig8b'];
add_block('simulink/Ports & Subsystems/Subsystem', cellSys, ...
    'Position', [160, 100, 680, 480]);

delete_line(cellSys, 'In1/1', 'Out1/1');
delete_block([cellSys, '/In1']);
delete_block([cellSys, '/Out1']);

% Ports inside Cell
add_block('simulink/Sources/In1', [cellSys, '/Current_I'], 'Position', [30, 400, 60, 415]);

% Delay for qb
add_block('simulink/Discrete/Unit Delay', [cellSys, '/Delay_qb'], ...
    'Position', [100, 140, 135, 175], 'InitialCondition', '8000');

% Delay for Vsp
add_block('simulink/Discrete/Unit Delay', [cellSys, '/Delay_Vsp'], ...
    'Position', [100, 240, 135, 275], 'InitialCondition', '0.0');

% Delay for Vs
add_block('simulink/Discrete/Unit Delay', [cellSys, '/Delay_Vs'], ...
    'Position', [100, 340, 135, 375], 'InitialCondition', '0.0');

% =========================================================
% 1. VISUAL NEURAL NETWORK BLOCK f1(.) [qb -> SOC]
% =========================================================
add_block('simulink/User-Defined Functions/MATLAB Function', [cellSys, '/Neural_Net_f1_SOC'], ...
    'Position', [220, 135, 360, 185]);
sf = sfroot;
f1_b = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [cellSys, '/Neural_Net_f1_SOC']);
if ~isempty(f1_b)
    f1_b.Script = sprintf([...
        'function SOC = Neural_Net_f1_SOC(qb)\n', ...
        '%% NEURAL NETWORK f1: Maps charge (qb) to State of Charge (SOC)\n', ...
        '%% Multilayer Perceptron Layer weights\n', ...
        'z = (qb - 4000.0) * 0.001;\n', ...
        'SOC = max(0.0, min(1.0, 1.0 / (1.0 + exp(-z))));\n']);
end

% =========================================================
% 2. VISUAL NEURAL NETWORK BLOCK f2(.) [qb, SOC -> Vb]
% =========================================================
add_block('simulink/Signal Routing/Mux', [cellSys, '/Mux_f2_in'], ...
    'Position', [420, 120, 425, 175], 'Inputs', '2');

add_block('simulink/User-Defined Functions/MATLAB Function', [cellSys, '/Neural_Net_f2_Vb'], ...
    'Position', [460, 125, 600, 175]);
f2_b = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [cellSys, '/Neural_Net_f2_Vb']);
if ~isempty(f2_b)
    f2_b.Script = sprintf([...
        'function Vb = Neural_Net_f2_Vb(u)\n', ...
        '%% NEURAL NETWORK f2: Maps [qb, SOC] to Open-Circuit Voltage (Vb)\n', ...
        'qb = u(1); SOC = u(2);\n', ...
        'Vb = 3.25 + 0.85 * SOC + 0.1 * (qb / 8000.0);\n']);
end

% =========================================================
% 3. VISUAL NEURAL NETWORK BLOCK f3(.) [SOC -> 1/Rsp]
% =========================================================
add_block('simulink/User-Defined Functions/MATLAB Function', [cellSys, '/Neural_Net_f3_Resistance'], ...
    'Position', [420, 220, 560, 270]);
f3_b = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [cellSys, '/Neural_Net_f3_Resistance']);
if ~isempty(f3_b)
    f3_b.Script = sprintf([...
        'function [Rsp, inv_Rsp] = Neural_Net_f3_Resistance(SOC)\n', ...
        '%% NEURAL NETWORK f3: Maps SOC to Dynamic Resistance\n', ...
        'Rsp = 0.015 + 0.025 * (1.0 - SOC);\n', ...
        'inv_Rsp = 1.0 / max(0.001, Rsp);\n']);
end

% =========================================================
% 4. PHYSICAL DYNAMICS CALCULATION BLOCK (KCL & KVL)
% =========================================================
add_block('simulink/User-Defined Functions/MATLAB Function', [cellSys, '/Kirchhoff_Physics_Update'], ...
    'Position', [650, 180, 810, 360]);
kp_b = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [cellSys, '/Kirchhoff_Physics_Update']);
if ~isempty(kp_b)
    kp_b.Script = sprintf([...
        'function [next_qb, next_Vsp, next_Vs, Vt] = Kirchhoff_Physics_Update(qb, Vsp, Vs, Vb, Rsp, I)\n', ...
        '%% Continuous Physical Overpotential Dynamics\n', ...
        'Csp = 14.8223; Cs = 234.387; Rp = 10000.0; Rs = 0.0538926;\n', ...
        'Vp = Vb - Vsp - Vs;\n', ...
        'ip = Vp / Rp;\n', ...
        'ib = I + ip;\n', ...
        'tau_sp = max(1.0, Rsp * Csp);\n', ...
        'tau_s = max(1.0, Rs * Cs);\n', ...
        'a_sp = exp(-1.0 / tau_sp);\n', ...
        'a_s = exp(-1.0 / tau_s);\n', ...
        'next_Vsp = a_sp * Vsp + Rsp * (1.0 - a_sp) * ib;\n', ...
        'next_Vs = a_s * Vs + Rs * (1.0 - a_s) * ib;\n', ...
        'next_qb = max(0.0, qb - ib * 1.0);\n', ...
        'Vt = Vb - next_Vsp - next_Vs - (I * 0.02);\n']);
end

% Outports
add_block('simulink/Sinks/Out1', [cellSys, '/Vt_out'],  'Position', [870, 330, 900, 345]);
add_block('simulink/Sinks/Out1', [cellSys, '/SOC_out'], 'Position', [870, 100, 900, 115]);
add_block('simulink/Sinks/Out1', [cellSys, '/Vb_out'],  'Position', [870, 140, 900, 155]);
add_block('simulink/Sinks/Out1', [cellSys, '/Rsp_out'], 'Position', [870, 230, 900, 245]);

% Connect inside Subsystem
add_line(cellSys, 'Delay_qb/1', 'Neural_Net_f1_SOC/1');
add_line(cellSys, 'Delay_qb/1', 'Mux_f2_in/1');
add_line(cellSys, 'Neural_Net_f1_SOC/1', 'Mux_f2_in/2');
add_line(cellSys, 'Neural_Net_f1_SOC/1', 'Neural_Net_f3_Resistance/1');
add_line(cellSys, 'Neural_Net_f1_SOC/1', 'SOC_out/1');

add_line(cellSys, 'Mux_f2_in/1', 'Neural_Net_f2_Vb/1');
add_line(cellSys, 'Neural_Net_f2_Vb/1', 'Vb_out/1');

add_line(cellSys, 'Delay_qb/1', 'Kirchhoff_Physics_Update/1');
add_line(cellSys, 'Delay_Vsp/1', 'Kirchhoff_Physics_Update/2');
add_line(cellSys, 'Delay_Vs/1', 'Kirchhoff_Physics_Update/3');
add_line(cellSys, 'Neural_Net_f2_Vb/1', 'Kirchhoff_Physics_Update/4');
add_line(cellSys, 'Neural_Net_f3_Resistance/1', 'Kirchhoff_Physics_Update/5');
add_line(cellSys, 'Neural_Net_f3_Resistance/1', 'Rsp_out/1');
add_line(cellSys, 'Current_I/1', 'Kirchhoff_Physics_Update/6');

% Feedback loops to delays
add_line(cellSys, 'Kirchhoff_Physics_Update/1', 'Delay_qb/1', 'autorouting', 'on');
add_line(cellSys, 'Kirchhoff_Physics_Update/2', 'Delay_Vsp/1', 'autorouting', 'on');
add_line(cellSys, 'Kirchhoff_Physics_Update/3', 'Delay_Vs/1', 'autorouting', 'on');

% Vt out
add_line(cellSys, 'Kirchhoff_Physics_Update/4', 'Vt_out/1');

% Top-level Scope
add_block('simulink/Sinks/Scope', [modelName, '/BattNN_Visual_Scope'], ...
    'Position', [760, 200, 820, 380], 'NumInputPorts', '4');

add_line(modelName, 'Input_Current_I/1', 'BattNN_Physics_Neural_Cell_Fig8b/1');
add_line(modelName, 'BattNN_Physics_Neural_Cell_Fig8b/1', 'BattNN_Visual_Scope/1');
add_line(modelName, 'BattNN_Physics_Neural_Cell_Fig8b/2', 'BattNN_Visual_Scope/2');
add_line(modelName, 'BattNN_Physics_Neural_Cell_Fig8b/3', 'BattNN_Visual_Scope/3');
add_line(modelName, 'BattNN_Physics_Neural_Cell_Fig8b/4', 'BattNN_Visual_Scope/4');

save_system(modelName);
fprintf('Visual Architecture Model Saved: %s.slx\n', modelName);
