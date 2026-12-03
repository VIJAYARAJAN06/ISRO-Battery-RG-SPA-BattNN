function model = load_battnn_weights(weights_dir, model_prefix)
% LOAD_BATTNN_WEIGHTS Loads exported PyTorch MLP weights and biases into MATLAB
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Layer topology:
%   Linear 1: 6 -> 32
%   Linear 2: 32 -> 16
%   Linear 3: 16 -> 1

    if nargin < 2 || isempty(model_prefix)
        model_prefix = 'base';
    end
    
    model = struct();
    model.w1 = readmatrix(fullfile(weights_dir, sprintf('%s_w1.csv', model_prefix))); % 32x6
    model.b1 = readmatrix(fullfile(weights_dir, sprintf('%s_b1.csv', model_prefix))); % 32x1 or 1x32
    model.w2 = readmatrix(fullfile(weights_dir, sprintf('%s_w2.csv', model_prefix))); % 16x32
    model.b2 = readmatrix(fullfile(weights_dir, sprintf('%s_b2.csv', model_prefix))); % 16x1 or 1x16
    model.w3 = readmatrix(fullfile(weights_dir, sprintf('%s_w3.csv', model_prefix))); % 1x16
    model.b3 = readmatrix(fullfile(weights_dir, sprintf('%s_b3.csv', model_prefix))); % 1x1
    
    % Ensure biases are column vectors
    model.b1 = model.b1(:);
    model.b2 = model.b2(:);
    model.b3 = model.b3(:);
    
    model.scaler_mean = readmatrix(fullfile(weights_dir, 'scaler_mean.csv'));
    model.scaler_std = readmatrix(fullfile(weights_dir, 'scaler_std.csv'));
    model.scaler_mean = model.scaler_mean(:);
    model.scaler_std = model.scaler_std(:);
    
    model.residual_scale = 0.50;
end

