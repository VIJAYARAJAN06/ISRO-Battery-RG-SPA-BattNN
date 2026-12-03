"""
Product Domain Schemas & Contracts
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class RuntimeStatus(str, Enum):
    INITIALIZING = "INITIALIZING"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    WARNING = "WARNING"
    ERROR = "ERROR"


class AdaptationMode(str, Enum):
    INFERENCE_ONLY = "INFERENCE_ONLY"
    COLLECTION = "COLLECTION"
    ADAPTING = "ADAPTING"
    VALIDATING = "VALIDATING"
    PROMOTED = "PROMOTED"


class TelemetrySample(BaseModel):
    timestamp_s: float = Field(..., description="Measurement timestamp in seconds.")
    current_a: float = Field(..., description="Load current in Amperes (>0 discharge, <0 charge).")
    voltage_v: Optional[float] = Field(None, description="Optional measured terminal voltage in Volts.")
    sample_id: int = Field(0, description="Monotonic discrete sample sequence identifier.")
    dataset_id: str = Field("DEFAULT_STREAM", description="Originating dataset or telemetry source ID.")
    cell_id: str = Field("GENERIC_CELL", description="Physical cell identifier.")


class InferenceResult(BaseModel):
    sample_id: int
    timestamp_s: float
    dataset_id: str
    cell_id: str
    current_a: float
    measured_voltage_v: Optional[float] = None
    soc_bounded: float
    soc_physical: float
    ocv_v: float
    v_fast_v: float
    v_slow_v: float
    v_ohmic_v: float
    v_physics_2rc_v: float
    neural_delta_v: float
    v_predicted_v: float
    voltage_error_mv: Optional[float] = None
    model_version: str
    checkpoint_hash: str
    inference_duration_us: float
    sampling_dt_s: float
    diagnostic_flags: List[str] = Field(default_factory=list)
    runtime_status: RuntimeStatus = RuntimeStatus.RUNNING


class CalibrationConfig(BaseModel):
    k_selected: int = Field(25, ge=1, le=769, description="Active parameters for RG-SPA adaptation.")
    anchor_lambda: float = Field(1.0, ge=0.0, description="Anchor regularizer weight.")
    epochs: int = Field(60, ge=1, le=500, description="Adaptation optimization epochs.")
    learning_rate: float = Field(0.001, gt=0.0, description="Sparse Adam learning rate.")
    max_calibration_samples: int = Field(90, ge=2, le=500, description="Maximum samples in authorized calibration buffer.")


class PromotionRequest(BaseModel):
    candidate_hash: str
    max_permitted_mae_mv: float = Field(200.0, description="Safety guardrail ceiling for candidate promotion.")
    confirm_promotion: bool = Field(False, description="Explicit operator confirmation flag.")


class RollbackRequest(BaseModel):
    target_checkpoint_hash: Optional[str] = None
    confirm_rollback: bool = Field(False, description="Explicit operator confirmation flag.")

