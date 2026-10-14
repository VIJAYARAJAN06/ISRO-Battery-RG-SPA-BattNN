%% inspect_data.m
% Independent MATLAB script to inspect and visualize original .mat and .npy datasets
clear; clc; close all;

%% 1. Inspect NASA .mat dataset directly in native MATLAB
% Dynamically locate dataset whether running from workspace root or matlab/ folder
if exist(fullfile('..', 'references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat'), 'file')
    nasa_path = fullfile('..', 'references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat');
elseif exist(fullfile('references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat'), 'file')
    nasa_path = fullfile('references', 'BattNN', 'data', 'NASA11', 'Dis_RW3.mat');
else
    error('Dis_RW3.mat not found. Please set your MATLAB Current Folder to the project directory or matlab/ directory.');
end
    fprintf('=====================================================\n');
    fprintf('Loading Native NASA Dataset: %s\n', nasa_path);
    fprintf('=====================================================\n');
    
    nasa_data = load(nasa_path);
    cycles = nasa_data.re_discharge_data;
    total_cycles = length(cycles);
    fprintf('Total cycles loaded: %d\n', total_cycles);
    
    % Inspect Cycle 1
    cycle1 = cycles(1);
    curr = cycle1.current;
    volt = cycle1.voltage;
    
    fprintf('Cycle 1 Samples: %d\n', length(curr));
    fprintf('Current Range : %.3f A to %.3f A\n', min(curr), max(curr));
    fprintf('Voltage Range : %.3f V to %.3f V\n', min(volt), max(volt));
    
    % Native MATLAB Plot
    figure('Name', 'NASA Battery Data RW3', 'Color', 'w');
    subplot(2, 1, 1);
    plot(curr, 'LineWidth', 1.8, 'Color', [0 0.5 0.5]);
    title('NASA Ames RW3 - Cycle 1 Current Profile', 'FontWeight', 'bold');
    ylabel('Current (A)');
    grid on;
    
    subplot(2, 1, 2);
    plot(volt, 'LineWidth', 1.8, 'Color', [0.5 0 0.5]);
    title('NASA Ames RW3 - Cycle 1 Voltage Response', 'FontWeight', 'bold');
    xlabel('Sample Step');
    ylabel('Voltage (V)');
    grid on;
else
    fprintf('File not found: %s\n', nasa_path);
end
