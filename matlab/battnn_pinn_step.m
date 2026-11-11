function [V, q_next] = battnn_pinn_step(u, q, params, weights)
% BATTNN_PINN_STEP Simulink-compatible MATLAB Function block for BattNN.
% Implements exact forward recurrence of Figure 8(b) and Equations (1)-(15).
% Inputs:
%   u: Scalar current (A)
%   q: Internal state vector [qb; qsp; qs] (Coulombs)
%   params: Struct with circuit constants (Rp, Rs, Csp, Cs, V0, dt)
%   weights: Struct with trained MLP weights for f1, f2, f3
% Outputs:
%   V: Terminal output voltage (V)
%   q_next: Advanced state vector [qb(t+1); qsp(t+1); qs(t+1)]

% Normalize weight field names to support both f1_W1/f2_W1 and SOC_0_weight/f_0_weight
if isfield(weights, 'f1_W1')
    w.SOC_0_weight = weights.f1_W1;
    w.SOC_0_bias   = weights.f1_b1;
    w.SOC_1_weight = weights.f1_W2;
    w.SOC_1_bias   = weights.f1_b2;
    w.f_0_weight   = weights.f2_W1;
    w.f_0_bias     = weights.f2_b1;
    w.f_2_weight   = weights.f2_W2;
    w.f_2_bias     = weights.f2_b2;
    w.f_4_weight   = weights.f2_W3;
    w.f_4_bias     = weights.f2_b3;
    w.g_0_weight   = weights.f3_W1;
    w.g_0_bias     = weights.f3_b1;
    w.g_2_weight   = weights.f3_W2;
    w.g_2_bias     = weights.f3_b2;
    w.g_4_weight   = weights.f3_W3;
    w.g_4_bias     = weights.f3_b3;
else
    w = weights;
end

qb = q(1);
qsp = q(2);
qs = q(3);

Vs = qs / params.Cs;
Vsp = qsp / params.Csp;

% Sub-network f1: [qb] -> [SOC]
a1 = w.SOC_0_weight * qb + w.SOC_0_bias(:);
a2 = w.SOC_1_weight * a1 + w.SOC_1_bias(:);
soc = 1.0 ./ (1.0 + exp(-a2));

% Sub-network f2: [qb, SOC] -> [Vb/OCV]
f_in = [qb; soc];
h1 = max(0, w.f_0_weight * f_in + w.f_0_bias(:));
h2 = max(0, w.f_2_weight * h1 + w.f_2_bias(:));
a3 = w.f_4_weight * h2 + w.f_4_bias(:);
norm_vb = 1.0 ./ (1.0 + exp(-a3));
vb = norm_vb * params.V0;

% Sub-network f3: [SOC] -> [1/Rsp]
g1 = max(0, w.g_0_weight * soc + w.g_0_bias(:));
g2 = max(0, w.g_2_weight * g1 + w.g_2_bias(:));
g3 = w.g_4_weight * g2 + w.g_4_bias(:);
inv_rsp = max(0, g3);

% Circuit Kirchhoff relationships
Vp = vb - Vsp - Vs;
ip = Vp / params.Rp;
ib = u + ip;
isp = ib - Vsp * inv_rsp;
i_s = ib - Vs / params.Rs;

% State integration (Eqs. 8-10)
q_next = zeros(3, 1);
q_next(1) = qb - ib * params.dt;
q_next(2) = qsp + isp * params.dt;
q_next(3) = qs + i_s * params.dt;

% Terminal voltage (Eq. 1)
out_a1 = w.SOC_0_weight * q_next(1) + w.SOC_0_bias(:);
out_a2 = w.SOC_1_weight * out_a1 + w.SOC_1_bias(:);
out_soc = 1.0 ./ (1.0 + exp(-out_a2));

out_fin = [q_next(1); out_soc];
out_h1 = max(0, w.f_0_weight * out_fin + w.f_0_bias(:));
out_h2 = max(0, w.f_2_weight * out_h1 + w.f_2_bias(:));
out_a3 = w.f_4_weight * out_h2 + w.f_4_bias(:);
out_vb = (1.0 ./ (1.0 + exp(-out_a3))) * params.V0;

out_vsp = q_next(2) / params.Csp;
out_vs = q_next(3) / params.Cs;

V = out_vb - out_vsp - out_vs;
end
