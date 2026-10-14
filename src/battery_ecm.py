"""
Independent Generic 2-RC Thevenin Equivalent Circuit Model (ECM) Simulator.

Equations:
    Sign convention: Positive current I > 0 indicates DISCHARGE.
    V_terminal(t) = OCV(t) - I(t)*R0 - V1(t) - V2(t)

Under constant current over sample interval dt (Zero-Order Hold exact ODE solution):
    dV1/dt = -V1/(R1*C1) + I/C1
    => V1[k+1] = exp(-dt/(R1*C1))*V1[k] + R1*(1 - exp(-dt/(R1*C1)))*I[k]
    
    dV2/dt = -V2/(R2*C2) + I/C2
    => V2[k+1] = exp(-dt/(R2*C2))*V2[k] + R2*(1 - exp(-dt/(R2*C2)))*I[k]
"""

import numpy as np
from typing import Dict, Tuple, Optional, Union

class TwoRCBatteryECM:
    def __init__(self, R0: float, R1: float, C1: float, R2: float, C2: float):
        """
        Initialize the 2-RC Equivalent Circuit Model parameters.
        :param R0: Ohmic resistance in Ohms
        :param R1: First RC branch polarization resistance in Ohms
        :param C1: First RC branch polarization capacitance in Farads
        :param R2: Second RC branch diffusion resistance in Ohms
        :param C2: Second RC branch diffusion capacitance in Farads
        """
        assert R0 >= 0, "R0 must be non-negative"
        assert R1 > 0 and C1 > 0, "R1 and C1 must be strictly positive"
        assert R2 > 0 and C2 > 0, "R2 and C2 must be strictly positive"
        
        self.R0 = float(R0)
        self.R1 = float(R1)
        self.C1 = float(C1)
        self.R2 = float(R2)
        self.C2 = float(C2)
        
        self.tau1 = self.R1 * self.C1
        self.tau2 = self.R2 * self.C2

    def simulate(
        self,
        current: np.ndarray,
        dt: float,
        ocv: Union[float, np.ndarray] = 4.2,
        v1_0: float = 0.0,
        v2_0: float = 0.0
    ) -> Dict[str, np.ndarray]:
        """
        Simulate the 2-RC model across discrete time steps.
        :param current: Array of current samples in Amps [shape (N,)]
        :param dt: Sampling interval in seconds
        :param ocv: Open-Circuit Voltage, scalar float or array matching current length
        :param v1_0: Initial voltage drop across RC1 in Volts
        :param v2_0: Initial voltage drop across RC2 in Volts
        :return: Dict containing 'terminal_voltage', 'V1', 'V2', 'current', 'OCV'
        """
        current = np.asarray(current, dtype=np.float64)
        N = len(current)
        assert N > 0, "Current sequence cannot be empty"
        assert dt > 0, "Time step dt must be positive"
        
        if np.isscalar(ocv):
            ocv_arr = np.full(N, float(ocv), dtype=np.float64)
        else:
            ocv_arr = np.asarray(ocv, dtype=np.float64)
            assert len(ocv_arr) == N, "OCV array length must match current length"
            
        V1 = np.zeros(N, dtype=np.float64)
        V2 = np.zeros(N, dtype=np.float64)
        Vt = np.zeros(N, dtype=np.float64)
        
        a1 = np.exp(-dt / self.tau1)
        b1 = self.R1 * (1.0 - a1)
        
        a2 = np.exp(-dt / self.tau2)
        b2 = self.R2 * (1.0 - a2)
        
        # State at step 0
        v1_current = float(v1_0)
        v2_current = float(v2_0)
        
        for k in range(N):
            V1[k] = v1_current
            V2[k] = v2_current
            ik = current[k]
            
            # Terminal voltage equation: V_t = OCV - I*R0 - V1 - V2
            Vt[k] = ocv_arr[k] - ik * self.R0 - v1_current - v2_current
            
            # State update for next step:
            v1_current = a1 * v1_current + b1 * ik
            v2_current = a2 * v2_current + b2 * ik
            
        return {
            "terminal_voltage": Vt,
            "V1": V1,
            "V2": V2,
            "current": current,
            "ocv": ocv_arr
        }
