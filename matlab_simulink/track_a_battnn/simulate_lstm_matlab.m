function [V_pred, state_history] = simulate_lstm_matlab(I_seq, weights_mat)
% SIMULATE_LSTM_MATLAB Exact baseline LSTM forward simulation in native MATLAB.
% Base Paper: Fujin Wang et al., Table II & Section IV (3,409 parameters)

if nargin < 2
    weights_mat = 'LSTM-Sim-batch_size=30-seq_len=60.mat';
end
matlab_root = fileparts(mfilename('fullpath'));
target_mat = fullfile(matlab_root, weights_mat);
if ~exist(target_mat, 'file')
    target_mat = fullfile(matlab_root, 'weights', weights_mat);
end
w = load(target_mat);

% Input shape: [seq_len, 1]
n_steps = length(I_seq);
V_pred = zeros(1, n_steps);

% LSTM Layer 1 (hidden_size=16) & Layer 2 (hidden_size=16)
h1 = zeros(16, 1); c1 = zeros(16, 1);
h2 = zeros(16, 1); c2 = zeros(16, 1);

W_ih_l0 = w.lstm_weight_ih_l0; % [64, 1]
W_hh_l0 = w.lstm_weight_hh_l0; % [64, 16]
b_ih_l0 = w.lstm_bias_ih_l0(:); % [64, 1]
b_hh_l0 = w.lstm_bias_hh_l0(:); % [64, 1]

W_ih_l1 = w.lstm_weight_ih_l1; % [64, 16]
W_hh_l1 = w.lstm_weight_hh_l1; % [64, 16]
b_ih_l1 = w.lstm_bias_ih_l1(:); % [64, 1]
b_hh_l1 = w.lstm_bias_hh_l1(:); % [64, 1]

fc_w = w.fc_weight; % [1, 16]
fc_b = w.fc_bias(:); % [1, 1]

sigmoid = @(x) 1.0 ./ (1.0 + exp(-x));

for t = 1:n_steps
    x = I_seq(t);
    
    % Layer 0 gates: i, f, g, o
    gates0 = W_ih_l0 * x + b_ih_l0 + W_hh_l0 * h1 + b_hh_l0;
    i0 = sigmoid(gates0(1:16));
    f0 = sigmoid(gates0(17:32));
    g0 = tanh(gates0(33:48));
    o0 = sigmoid(gates0(49:64));
    c1 = f0 .* c1 + i0 .* g0;
    h1 = o0 .* tanh(c1);
    
    % Layer 1 gates: i, f, g, o
    gates1 = W_ih_l1 * h1 + b_ih_l1 + W_hh_l1 * h2 + b_hh_l1;
    i1 = sigmoid(gates1(1:16));
    f1 = sigmoid(gates1(17:32));
    g1 = tanh(gates1(33:48));
    o1 = sigmoid(gates1(49:64));
    c2 = f1 .* c2 + i1 .* g1;
    h2 = o1 .* tanh(c2);
    
    % Linear output
    V_pred(t) = fc_w * h2 + fc_b;
end
state_history = [h1; h2];
end
