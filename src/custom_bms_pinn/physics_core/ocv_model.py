"""
========================================================================================
     TABULATED & INTERPOLATED OPEN CIRCUIT POTENTIAL (OCV-SOC) MODEL
========================================================================================
Supports piece-wise linear interpolation over validated, strictly monotonic SOC
coordinate tables. Emits explicit diagnostic warnings on boundary extrapolation.
========================================================================================
"""

from typing import Tuple, Optional
import numpy as np
from custom_bms_pinn.physics_core.diagnostics import InvalidParameterError, DiagnosticFlag


class OCVModel:
    """
    Interpolated Open-Circuit Potential Model V_ocv(SOC).
    """
    def __init__(
        self,
        soc_table: Optional[np.ndarray] = None,
        ocv_table: Optional[np.ndarray] = None,
        soc_points: Optional[np.ndarray] = None,
        ocv_points: Optional[np.ndarray] = None,
        curve_name: str = "Generic_OCV_Curve"
    ):
        soc_src = soc_points if soc_points is not None else soc_table
        ocv_src = ocv_points if ocv_points is not None else ocv_table
        if soc_src is None or ocv_src is None:
            raise InvalidParameterError("Both soc and ocv points/tables must be provided.")

        soc_arr = np.asarray(soc_src, dtype=np.float64)
        ocv_arr = np.asarray(ocv_src, dtype=np.float64)

        if len(soc_arr) < 2 or len(ocv_arr) < 2:
            raise InvalidParameterError(f"OCV table must have at least 2 points. Found: {len(soc_arr)}")
        if len(soc_arr) != len(ocv_arr):
            raise InvalidParameterError(f"Mismatched OCV table lengths: {len(soc_arr)} vs {len(ocv_arr)}")

        # Validate Monotonicity of SOC coordinates
        if np.any(np.diff(soc_arr) <= 0):
            raise InvalidParameterError("SOC lookup coordinates must be strictly monotonically increasing.")

        # Validate Finite Values
        if not np.all(np.isfinite(soc_arr)) or not np.all(np.isfinite(ocv_arr)):
            raise InvalidParameterError("Non-finite values found in OCV lookup table.")

        self.soc_pts = soc_arr
        self.ocv_pts = ocv_arr
        self.curve_name = curve_name

    def evaluate(self, soc: float) -> float:
        """Evaluates OCV for a given SOC, returning float."""
        val = np.interp(soc, self.soc_pts, self.ocv_pts)
        return float(val)

    def evaluate_with_diagnostics(self, soc: float) -> Tuple[float, list]:
        """
        Evaluates OCV for a given SOC with boundary extrapolation diagnostics.
        """
        flags = []
        if soc < self.soc_pts[0] or soc > self.soc_pts[-1]:
            flags.append(DiagnosticFlag.OCV_EXTRAPOLATION_WARNING)

        # Linear interpolation with boundary clamping
        val = np.interp(soc, self.soc_pts, self.ocv_pts)
        return float(val), flags

    @classmethod
    def create_synthetic_li_ion(cls, v0: float = 4.20, veod: float = 2.80) -> 'OCVModel':
        """Alias for standard synthetic Li-ion verification curve."""
        return cls.create_synthetic_verification_curve(v0=v0, veod=veod)

    @classmethod
    def create_synthetic_verification_curve(cls, v0: float = 4.20, veod: float = 2.80) -> 'OCVModel':
        """
        Standard analytical verification curve for Li-ion software validation.
        Clearly designated as SYNTHETIC VERIFICATION ONLY (not an empirical cell characterization).
        """
        soc_grid = np.linspace(0.0, 1.0, 21)
        # Standard Li-ion S-curve plateau between 3.5V - 4.1V with steep knees at ends
        ocv_grid = veod + (v0 - veod) * (0.15 + 0.70 * soc_grid + 0.15 * (soc_grid ** 3))
        return cls(soc_table=soc_grid, ocv_table=ocv_grid, curve_name="SYNTHETIC_VERIFICATION_OCV_CURVE")
