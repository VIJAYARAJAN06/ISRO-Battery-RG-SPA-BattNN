%% RUN_ME.M
% =========================================================================
% INTERACTIVE MASTER SIMULATOR FOR MATLAB
% Open folder in MATLAB, then simply run: RUN_ME
% =========================================================================

clc; clear; close all;

fprintf('\n=================================================================\n');
fprintf('        BATTNN REAL-TIME PHYSICS-INFORMED BATTERY SIMULATOR      \n');
fprintf('     Base Paper: Fujin Wang et al., IEEE TNNLS Vol. 36 (2025)   \n');
fprintf('=================================================================\n');

% Set up paths
matlab_dir = fileparts(mfilename('fullpath'));
addpath(genpath(matlab_dir));

fprintf('\nChoose real-time simulation:\n');
fprintf('  1. Live Tracking Comparison: BattNN (PINN) vs LSTM vs CNN (Figure 11 Live)\n');
fprintf('  2. Step-by-Step Animated Real-Time Simulation on Lab Battery 1\n');
fprintf('  3. Step-by-Step Animated Real-Time Simulation on NASA RW3 Battery\n');
fprintf('  4. Step-by-Step Animated Real-Time Simulation on Simulated Benchmark\n');
fprintf('  5. Open Native Simulink Block Model (BattNN_Simulink_Architecture.slx)\n');
fprintf('  6. Render All Base Paper Figures Live in MATLAB Windows (Figures 4-15)\n');

choice = input('\nEnter choice [1-6] (default is 1): ');
if isempty(choice), choice = 1; end

switch choice
    case 1
        run_all_neural_models_live('Lab', 1);
    case 2
        live_battnn_realtime_simulation('Lab', 1);
    case 3
        live_battnn_realtime_simulation('NASA', 1);
    case 4
        live_battnn_realtime_simulation('Sim', 1);
    case 5
        if ensure_simulink_model()
            open_system('BattNN_Simulink_Architecture.slx');
            fprintf('Simulink model opened in separate window. Click Run to simulate!\n');
        else
            fprintf('Simulink model could not be loaded or licensed. Running pure MATLAB simulation instead...\n');
            run_all_neural_models_live('Lab', 1);
        end
    case 6
        generate_all_paper_figures_live();
    otherwise
        run_all_neural_models_live('Lab', 1);
end
