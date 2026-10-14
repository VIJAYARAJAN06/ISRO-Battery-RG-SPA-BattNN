function results = battery_ecm(current, dt, R0, R1, C1, R2, C2, ocv, v1_0, v2_0)
% BATTERY_ECM Simulates a generic 2-RC Thevenin battery equivalent circuit model.
%
% Sign convention: Positive current I > 0 indicates discharge.
% Equations:
%   V_terminal = OCV - I*R0 - V1 - V2
%   V1_next = exp(-dt/(R1*C1))*V1 + R1*(1 - exp(-dt/(R1*C1)))*I
%   V2_next = exp(-dt/(R2*C2))*V2 + R2*(1 - exp(-dt/(R2*C2)))*I
%
% Inputs:
%   current: vector of current values in Amps (1xN or Nx1)
%   dt: sampling time step in seconds
%   R0: Ohmic resistance in Ohms
%   R1: Polarization resistance 1 in Ohms
%   C1: Polarization capacitance 1 in Farads
%   R2: Diffusion resistance 2 in Ohms
%   C2: Diffusion capacitance 2 in Farads
%   ocv: scalar OCV or vector matching current length (default 4.2 V)
%   v1_0: initial V1 voltage drop in Volts (default 0.0)
%   v2_0: initial V2 voltage drop in Volts (default 0.0)
%
% Outputs struct containing:
%   results.terminal_voltage
%   results.V1
%   results.V2
%   results.current
%   results.ocv

    if nargin < 8 || isempty(ocv)
        ocv = 4.2;
    end
    if nargin < 9 || isempty(v1_0)
        v1_0 = 0.0;
    end
    if nargin < 10 || isempty(v2_0)
        v2_0 = 0.0;
    end

    current = current(:)'; % row vector
    N = length(current);

    if isscalar(ocv)
        ocv_vec = repmat(ocv, 1, N);
    else
        ocv_vec = ocv(:)';
    end

    tau1 = R1 * C1;
    tau2 = R2 * C2;

    a1 = exp(-dt / tau1);
    b1 = R1 * (1.0 - a1);

    a2 = exp(-dt / tau2);
    b2 = R2 * (1.0 - a2);

    V1 = zeros(1, N);
    V2 = zeros(1, N);
    Vt = zeros(1, N);

    v1_curr = v1_0;
    v2_curr = v2_0;

    for k = 1:N
        V1(k) = v1_curr;
        V2(k) = v2_curr;
        ik = current(k);

        % Terminal voltage
        Vt(k) = ocv_vec(k) - ik * R0 - v1_curr - v2_curr;

        % State update
        v1_curr = a1 * v1_curr + b1 * ik;
        v2_curr = a2 * v2_curr + b2 * ik;
    end

    results.terminal_voltage = Vt;
    results.V1 = V1;
    results.V2 = V2;
    results.current = current;
    results.ocv = ocv_vec;
end
