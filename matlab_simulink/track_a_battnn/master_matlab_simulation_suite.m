%% MASTER_MATLAB_SIMULATION_SUITE.M
% =========================================================================
% MASTER SCRIPT: COMPLETE MATLAB & SIMULINK SIMULATION SUITE
% Base Paper: "Inherently Interpretable Physics-Informed Neural Network
%              for Battery Modeling and Prognosis"
% Authors: Fujin Wang et al. (IEEE TNNLS 2025)
% =========================================================================

clc; clear; close all;
fprintf('=================================================================\n');
fprintf('STARTING MASTER MATLAB & SIMULINK SIMULATION SUITE\n');
fprintf('=================================================================\n');

% Set paths
matlab_dir = fileparts(mfilename('fullpath'));
addpath(genpath(matlab_dir));

% 1. Programmatically Ensure and Simulate Simulink Architecture
try
    if ensure_simulink_model()
        sim('BattNN_Simulink_Architecture');
        fprintf('Simulink fixed-step simulation complete.\n');
    else
        fprintf('Simulink bypassed; continuing with pure-MATLAB simulation.\n');
    end
catch ME
    fprintf('Note on Simulink: %s\n', ME.message);
    fprintf('Continuing with pure-MATLAB simulation.\n');
end

% 2. Run Real Simulation on all 3 Datasets (Lab, NASA, Sim)
simulate_all_paper_waveforms();

fprintf('\n=================================================================\n');
fprintf('MASTER SIMULATION SUITE COMPLETED SUCCESSFULLY!\n');
fprintf('Simulink Model: matlab/simulink_models/BattNN_Simulink_Architecture.slx\n');
fprintf('Figures:        matlab/figures/\n');
fprintf('Results:        matlab/results/\n');
fprintf('=================================================================\n');
