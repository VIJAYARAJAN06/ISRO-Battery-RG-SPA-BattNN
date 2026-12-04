function V_pred = simulate_cnn_matlab(I_seq, weights_mat)
% SIMULATE_CNN_MATLAB Exact 1D Convolutional Neural Network forward simulator in MATLAB.
% Base Paper: Fujin Wang et al., Table II & Section IV (19,009 parameters)

if nargin < 2
    weights_mat = 'CNN-Sim-batch_size=30-seq_len=60.mat';
end
matlab_root = fileparts(mfilename('fullpath'));
target_mat = fullfile(matlab_root, weights_mat);
if ~exist(target_mat, 'file')
    target_mat = fullfile(matlab_root, 'weights', weights_mat);
end
w = load(target_mat);

% 5-Layer 1D Convolution with BatchNorm
% Layer 0: Conv1d(1, 16, 3, pad=1)
x = reshape(I_seq, [1, 1, length(I_seq)]);
y0 = conv1d_layer(x, w.net_0_weight, w.net_0_bias);
y0 = batchnorm1d_layer(y0, w.net_1_weight, w.net_1_bias, w.net_1_running_mean, w.net_1_running_var);

% Layer 1: Conv1d(16, 64, 3, pad=1)
y1 = conv1d_layer(y0, w.net_2_weight, w.net_2_bias);
y1 = batchnorm1d_layer(y1, w.net_3_weight, w.net_3_bias, w.net_3_running_mean, w.net_3_running_var);

% Layer 2: Conv1d(64, 64, 3, pad=1)
y2 = conv1d_layer(y1, w.net_4_weight, w.net_4_bias);
y2 = batchnorm1d_layer(y2, w.net_5_weight, w.net_5_bias, w.net_5_running_mean, w.net_5_running_var);

% Layer 3: Conv1d(64, 16, 3, pad=1)
y3 = conv1d_layer(y2, w.net_6_weight, w.net_6_bias);
y3 = batchnorm1d_layer(y3, w.net_7_weight, w.net_7_bias, w.net_7_running_mean, w.net_7_running_var);

% Layer 4: Conv1d(16, 1, 3, pad=1)
y4 = conv1d_layer(y3, w.net_8_weight, w.net_8_bias);
V_pred = squeeze(y4)';
end

function out = conv1d_layer(inp, W, b)
% inp: [1, in_channels, seq_len]
% W: [out_channels, in_channels, 3]
[out_ch, in_ch, ~] = size(W);
seq_len = size(inp, 3);
out = zeros(1, out_ch, seq_len);

for o = 1:out_ch
    acc = zeros(1, seq_len);
    for i = 1:in_ch
        sig = squeeze(inp(1, i, :))';
        kernel = squeeze(W(o, i, :))';
        acc = acc + conv(sig, fliplr(kernel), 'same');
    end
    out(1, o, :) = acc + b(o);
end
end

function out = batchnorm1d_layer(inp, gamma, beta, mean_val, var_val, eps)
if nargin < 6, eps = 1e-5; end
[~, ch, ~] = size(inp);
out = zeros(size(inp));
for c = 1:ch
    std_val = sqrt(var_val(c) + eps);
    norm_c = (squeeze(inp(1, c, :))' - mean_val(c)) ./ std_val;
    out(1, c, :) = gamma(c) * norm_c + beta(c);
end
end
