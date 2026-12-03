function [v_pred, delta_v] = hybrid_battnn_inference(model, features_norm, v_2rc)
% HYBRID_BATTNN_INFERENCE Independent native MATLAB forward pass for Track B model
% Unified 2-RC RG-SPA-BattNN Platform - Stage 8 MATLAB Cross-Validation
%
% Architecture:
%   h1 = tanh(w1 * x + b1)
%   h2 = tanh(w2 * h1 + b2)
%   delta_v = 0.50 * tanh(w3 * h2 + b3)
%   v_pred = v_2rc + delta_v
%
% Features:
%   features_norm: [N x 6] normalized causal feature matrix
%   v_2rc: [N x 1] 2-RC physical terminal voltage

    n = size(features_norm, 1);
    delta_v = zeros(n, 1);
    v_pred = zeros(n, 1);
    
    w1 = model.w1; % 32x6
    b1 = model.b1; % 32x1
    w2 = model.w2; % 16x32
    b2 = model.b2; % 16x1
    w3 = model.w3; % 1x16
    b3 = model.b3; % 1x1
    scale = model.residual_scale; % 0.50
    
    for i = 1:n
        x_i = features_norm(i, :)'; % 6x1
        
        % Layer 1 (Tanh)
        z1 = w1 * x_i + b1;
        a1 = tanh(z1);
        
        % Layer 2 (Tanh)
        z2 = w2 * a1 + b2;
        a2 = tanh(z2);
        
        % Residual Output Layer (Scaled Tanh)
        z3 = w3 * a2 + b3;
        delta_i = scale * tanh(z3);
        
        delta_v(i) = delta_i;
        v_pred(i) = v_2rc(i) + delta_i;
    end
end
