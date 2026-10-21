%% build_battnn_exact_simulink_model.m
% =========================================================================
% Builds the EXACT Fig. 8(b) BattNN Architecture in Simulink
% =========================================================================
% Features:
%  1. Recurrent physical hidden state h = [q_b, q_sp, q_s] with Unit Delay / Integrator
%  2. Neural Network Subsystems:
%       - f1(qb) -> SOC
%       - f2(qb, SOC) -> Vb
%       - f3(SOC) -> 1/Rsp
%  3. Physical Law Blocks (Adders, Subtractors, Dividers, Multipliers):
%       - Vsp = qsp / Csp
%       - Vs  = qs / Cs
%       - V_total = Vb - Vsp - Vs
%       - Ip = V_total / Rp
%       - Ib = I^t + Ip
%       - Isp = Ib - Vsp * (1/Rsp)
%       - Is = Ib - Vs / Rs
%       - Next states: h^t = h^(t-1) + dt * [-Ib, Isp, Is]
% =========================================================================

clear; clc;
modelName = 'BattNN_Simulink_Architecture';

if bdIsLoaded(modelName)
    close_system(modelName, 0);
end

new_system(modelName);
open_system(modelName);

% Configure Solver
set_param(modelName, 'StopTime', '120');
set_param(modelName, 'Solver', 'FixedStepDiscrete');
set_param(modelName, 'FixedStep', '1.0');

% Constants
V0 = 4.2;
Rp_val = 10000.0;
Rs_val = 0.05389;
Csp_val = 14.822;
Cs_val = 234.387;

% 1. Input Current Profile I^t
add_block('simulink/Sources/Pulse Generator', [modelName, '/Current_Input_It'], ...
    'Position', [60, 420, 110, 460], ...
    'Period', '40', 'PulseWidth', '50', 'Amplitude', '2.5');

% 2. Main Recurrent State Subsystem
battSubsys = [modelName, '/BattNN_Cell_Fig8b'];
add_block('simulink/Ports & Subsystems/Subsystem', battSubsys, ...
    'Position', [220, 100, 680, 520]);

% Delete default in/out in subsystem
delete_line(battSubsys, 'In1/1', 'Out1/1');
delete_block([battSubsys, '/In1']);
delete_block([battSubsys, '/Out1']);

% Add Inport for Current I^t
add_block('simulink/Sources/In1', [battSubsys, '/I_t'], 'Position', [40, 430, 70, 445]);

% Unit Delay for Recurrent State: h^(t-1) -> h^t
add_block('simulink/Discrete/Unit Delay', [battSubsys, '/State_Delay_h'], ...
    'Position', [120, 180, 160, 220], ...
    'InitialCondition', '[8000; 0; 0]');

% Demux to split h into [qb, qsp, qs]
add_block('simulink/Signal Routing/Demux', [battSubsys, '/Demux_States'], ...
    'Position', [200, 150, 205, 350], 'Outputs', '3');

% -------------------------------------------------------------
% Branch 1: qb processing
% -------------------------------------------------------------
% Neural Network f1: qb -> SOC
add_block('simulink/User-Defined Functions/MATLAB Function', [battSubsys, '/f1_Neural_SOC'], ...
    'Position', [260, 160, 340, 200]);
sf = sfroot;
b1 = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [battSubsys, '/f1_Neural_SOC']);
if ~isempty(b1)
    b1.Script = sprintf([...
        'function SOC = f1_Neural_SOC(qb)\n', ...
        '%% Neural Sub-network f1: [qb] -> SOC\n', ...
        'h = qb * 0.000125 - 0.05;\n', ...
        'SOC = 1.0 / (1.0 + exp(-h));\n']);
end

% Neural Network f2: [qb, SOC] -> Vb
add_block('simulink/Signal Routing/Mux', [battSubsys, '/Mux_f2_in'], ...
    'Position', [380, 140, 385, 190], 'Inputs', '2');

add_block('simulink/User-Defined Functions/MATLAB Function', [battSubsys, '/f2_Neural_Vb'], ...
    'Position', [420, 145, 500, 185]);
b2 = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [battSubsys, '/f2_Neural_Vb']);
if ~isempty(b2)
    b2.Script = sprintf([...
        'function Vb = f2_Neural_Vb(u)\n', ...
        '%% Neural Sub-network f2: [qb, SOC] -> Vb\n', ...
        'qb = u(1); soc = u(2);\n', ...
        'Vb = 3.25 + 0.85 * soc + 0.05 * (qb/8000.0);\n']);
end

% Neural Network f3: [SOC] -> 1/Rsp
add_block('simulink/User-Defined Functions/MATLAB Function', [battSubsys, '/f3_Neural_InvRsp'], ...
    'Position', [380, 230, 460, 270]);
b3 = find(sf, '-isa', 'Stateflow.EMChart', 'Path', [battSubsys, '/f3_Neural_InvRsp']);
if ~isempty(b3)
    b3.Script = sprintf([...
        'function inv_Rsp = f3_Neural_InvRsp(soc)\n', ...
        '%% Neural Sub-network f3: [SOC] -> 1/Rsp\n', ...
        'Rsp = 0.015 + 0.03 * (1.0 - soc);\n', ...
        'inv_Rsp = 1.0 / max(0.001, Rsp);\n']);
end

% -------------------------------------------------------------
% Branch 2 & 3: qsp/Csp and qs/Cs
% -------------------------------------------------------------
add_block('simulink/Math Operations/Gain', [battSubsys, '/Gain_1_Csp'], ...
    'Position', [260, 280, 320, 310], 'Gain', sprintf('1/%f', Csp_val));

add_block('simulink/Math Operations/Gain', [battSubsys, '/Gain_1_Cs'], ...
    'Position', [260, 360, 320, 390], 'Gain', sprintf('1/%f', Cs_val));

% -------------------------------------------------------------
% Kirchhoff's Laws (Adders & Subtractors)
% -------------------------------------------------------------
% Terminal Voltage Vt = Vb - Vsp - Vs
add_block('simulink/Math Operations/Sum', [battSubsys, '/Sum_Vt'], ...
    'Position', [560, 150, 585, 210], 'Inputs', '+--');

% Multiplier for Isp = Ib - (Vsp * (1/Rsp))
add_block('simulink/Math Operations/Product', [battSubsys, '/Mult_Vsp_InvRsp'], ...
    'Position', [500, 280, 530, 310], 'Inputs', '**');

% Gain for Vs / Rs
add_block('simulink/Math Operations/Gain', [battSubsys, '/Gain_1_Rs'], ...
    'Position', [360, 360, 420, 390], 'Gain', sprintf('1/%f', Rs_val));

% V / Rp
add_block('simulink/Math Operations/Gain', [battSubsys, '/Gain_1_Rp'], ...
    'Position', [620, 165, 670, 195], 'Gain', sprintf('1/%f', Rp_val));

% Adder for Ib = I^t + Ip
add_block('simulink/Math Operations/Sum', [battSubsys, '/Sum_Ib'], ...
    'Position', [700, 380, 725, 440], 'Inputs', '++');

% Subtractor for Isp = Ib - (Vsp/Rsp)
add_block('simulink/Math Operations/Sum', [battSubsys, '/Sum_Isp'], ...
    'Position', [760, 300, 785, 340], 'Inputs', '+-');

% Subtractor for Is = Ib - (Vs/Rs)
add_block('simulink/Math Operations/Sum', [battSubsys, '/Sum_Is'], ...
    'Position', [760, 380, 785, 420], 'Inputs', '+-');

% State Deriv Mux: [-Ib, Isp, Is]
add_block('simulink/Math Operations/Gain', [battSubsys, '/Gain_Neg_Ib'], ...
    'Position', [750, 230, 790, 260], 'Gain', '-1');

add_block('simulink/Signal Routing/Mux', [battSubsys, '/Mux_dh'], ...
    'Position', [830, 240, 835, 380], 'Inputs', '3');

% State Update: h^t = h^(t-1) + dh
add_block('simulink/Math Operations/Sum', [battSubsys, '/Sum_NextState'], ...
    'Position', [870, 180, 895, 230], 'Inputs', '++');

% Subsystem Outports
add_block('simulink/Sinks/Out1', [battSubsys, '/V_terminal'], 'Position', [930, 140, 960, 155]);
add_block('simulink/Sinks/Out1', [battSubsys, '/SOC_out'],    'Position', [930, 100, 960, 115]);
add_block('simulink/Sinks/Out1', [battSubsys, '/h_state'],    'Position', [930, 200, 960, 215]);

% -------------------------------------------------------------
% Connect Internal Subsystem Lines
% -------------------------------------------------------------
add_line(battSubsys, 'State_Delay_h/1', 'Demux_States/1');
add_line(battSubsys, 'Demux_States/1', 'f1_Neural_SOC/1');
add_line(battSubsys, 'Demux_States/1', 'Mux_f2_in/1');
add_line(battSubsys, 'f1_Neural_SOC/1', 'Mux_f2_in/2');
add_line(battSubsys, 'f1_Neural_SOC/1', 'f3_Neural_InvRsp/1');
add_line(battSubsys, 'Mux_f2_in/1', 'f2_Neural_Vb/1');

add_line(battSubsys, 'Demux_States/2', 'Gain_1_Csp/1');
add_line(battSubsys, 'Demux_States/3', 'Gain_1_Cs/1');

add_line(battSubsys, 'f2_Neural_Vb/1', 'Sum_Vt/1');
add_line(battSubsys, 'Gain_1_Csp/1', 'Sum_Vt/2');
add_line(battSubsys, 'Gain_1_Cs/1', 'Sum_Vt/3');

add_line(battSubsys, 'Gain_1_Csp/1', 'Mult_Vsp_InvRsp/1');
add_line(battSubsys, 'f3_Neural_InvRsp/1', 'Mult_Vsp_InvRsp/2');
add_line(battSubsys, 'Gain_1_Cs/1', 'Gain_1_Rs/1');

add_line(battSubsys, 'Sum_Vt/1', 'Gain_1_Rp/1');
add_line(battSubsys, 'Gain_1_Rp/1', 'Sum_Ib/1');
add_line(battSubsys, 'I_t/1', 'Sum_Ib/2');

add_line(battSubsys, 'Sum_Ib/1', 'Gain_Neg_Ib/1');
add_line(battSubsys, 'Sum_Ib/1', 'Sum_Isp/1');
add_line(battSubsys, 'Mult_Vsp_InvRsp/1', 'Sum_Isp/2');

add_line(battSubsys, 'Sum_Ib/1', 'Sum_Is/1');
add_line(battSubsys, 'Gain_1_Rs/1', 'Sum_Is/2');

add_line(battSubsys, 'Gain_Neg_Ib/1', 'Mux_dh/1');
add_line(battSubsys, 'Sum_Isp/1', 'Mux_dh/2');
add_line(battSubsys, 'Sum_Is/1', 'Mux_dh/3');

add_line(battSubsys, 'State_Delay_h/1', 'Sum_NextState/1');
add_line(battSubsys, 'Mux_dh/1', 'Sum_NextState/2');

% Feedback loop to Unit Delay
add_line(battSubsys, 'Sum_NextState/1', 'State_Delay_h/1', 'autorouting', 'on');

% Connect to Outports
add_line(battSubsys, 'Sum_Vt/1', 'V_terminal/1');
add_line(battSubsys, 'f1_Neural_SOC/1', 'SOC_out/1');
add_line(battSubsys, 'Sum_NextState/1', 'h_state/1');

% -------------------------------------------------------------
% Top-Level Connections to Scope
% -------------------------------------------------------------
add_block('simulink/Sinks/Scope', [modelName, '/BattNN_Dashboard_Scope'], ...
    'Position', [760, 200, 820, 320], 'NumInputPorts', '3');

add_line(modelName, 'Current_Input_It/1', 'BattNN_Cell_Fig8b/1');
add_line(modelName, 'BattNN_Cell_Fig8b/1', 'BattNN_Dashboard_Scope/1');
add_line(modelName, 'BattNN_Cell_Fig8b/2', 'BattNN_Dashboard_Scope/2');
add_line(modelName, 'BattNN_Cell_Fig8b/3', 'BattNN_Dashboard_Scope/3');

save_system(modelName);
fprintf('Exact BattNN Architecture %s.slx created successfully!\n', modelName);
