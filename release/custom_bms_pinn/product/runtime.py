"""
Real-Time Battery Modeling Runtime Engine
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

import os
import time
import copy
import hashlib
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine
from custom_bms_pinn.neural_heads import ProposedHybridBattNN, HybridBattNNConfig, FeatureScaler, CausalFeatureBuilder
from custom_bms_pinn.adaptation_engine import RGSPAConfig, RGSPAAdaptationRunner, AdaptationCheckpointManager
from custom_bms_pinn.training.evaluation import compute_regression_metrics
from custom_bms_pinn.product.schemas import TelemetrySample, InferenceResult, RuntimeStatus, AdaptationMode, CalibrationConfig
from custom_bms_pinn.product.storage import TelemetryDatabase


class RealTimeModelingRuntime:
    """
    Coordinating stateful runtime managing:
    - Step-by-step exact discretization 2-RC streaming physics
    - Causal neural residual inference with trained scalers
    - Candidate model adaptation, validation, atomic promotion, and rollback
    - Continuous diagnostic checking and audit logging
    """
    def __init__(
        self,
        battery_config: BatteryConfig,
        checkpoint_path: str,
        session_id: Optional[str] = None,
        db_path: str = "stage7_product/telemetry_audit.db",
        device: str = "cpu"
    ):
        self.session_id = session_id if session_id is not None else f"SESSION_{int(time.time())}"
        self.device = torch.device(device)
        self.battery_config = battery_config
        self.checkpoint_path = checkpoint_path
        self.db = TelemetryDatabase(db_path=db_path)

        self.status = RuntimeStatus.INITIALIZING
        self.adaptation_mode = AdaptationMode.INFERENCE_ONLY
        self.step_count = 0
        self.last_timestamp_s: Optional[float] = None
        self.default_dt_s = 1.0

        # Stateful 2-RC streaming physics engine
        self.engine = BatteryPhysicsEngine(config=self.battery_config)

        # Load active model and scaler from checkpoint
        self.active_checkpoint_path = checkpoint_path
        self.active_checkpoint_hash = self._compute_hash(checkpoint_path)
        self._load_active_checkpoint(checkpoint_path)

        # Candidate model for RG-SPA adaptation isolation
        self.candidate_model: Optional[ProposedHybridBattNN] = None
        self.candidate_hash: Optional[str] = None
        self.candidate_validation_metrics: Optional[Dict[str, float]] = None

        # Calibration buffer
        self.calibration_buffer: List[Dict[str, Any]] = []
        self.cal_config = CalibrationConfig()

        # Monitoring statistics
        self.recent_errors_mv: List[float] = []
        self.recent_latencies_us: List[float] = []
        self.processed_samples: List[InferenceResult] = []

        self.status = RuntimeStatus.READY

    def _compute_hash(self, path: str) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    def _load_active_checkpoint(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint path not found: {path}")

        checkpoint_data = torch.load(path, map_location=self.device, weights_only=False)
        self.model_config = HybridBattNNConfig(**checkpoint_data["config"])
        self.scaler = FeatureScaler.from_dict(checkpoint_data["scaler"])

        self.active_model = ProposedHybridBattNN(self.model_config)
        self.active_model.load_state_dict(checkpoint_data["model_state_dict"])
        self.active_model.to(self.device)
        self.active_model.eval()

        self.model_version = f"HybridBattNN_{self.active_checkpoint_hash}"

    def reset(self, initial_soc: Optional[float] = None):
        """Reset runtime states cleanly without corrupting models."""
        init_soc = initial_soc if initial_soc is not None else self.battery_config.initial_soc
        self.engine.reset(initial_soc=init_soc)
        self.step_count = 0
        self.last_timestamp_s = None
        self.recent_errors_mv.clear()
        self.recent_latencies_us.clear()
        self.calibration_buffer.clear()
        self.status = RuntimeStatus.READY

    def process_sample(self, sample: TelemetrySample) -> InferenceResult:
        """
        Processes a single incoming telemetry packet strictly sequentially.
        """
        if self.status in [RuntimeStatus.PAUSED, RuntimeStatus.STOPPED, RuntimeStatus.ERROR]:
            raise RuntimeError(f"Cannot process sample in state: {self.status}")

        t0_inf = time.perf_counter()
        flags: List[str] = []

        # Validate timestamps & compute dt
        if self.last_timestamp_s is None:
            dt = self.default_dt_s
        else:
            dt = sample.timestamp_s - self.last_timestamp_s
            if dt <= 0.0:
                flags.append("NON_MONOTONIC_TIMESTAMP")
                dt = self.default_dt_s
            elif dt > 10.0:
                flags.append("LARGE_TIMESTAMP_GAP")

        self.last_timestamp_s = sample.timestamp_s
        self.step_count += 1

        # 1. Stateful streaming physics step
        phys_step = self.engine.step(
            i_load=sample.current_a,
            dt=dt,
            measured_voltage=sample.voltage_v
        )
        if phys_step.flags:
            flags.extend([f.value for f in phys_step.flags])

        # 2. Extract 6 causal features matching Stage 4 order:
        # [SOC_bounded, current, V_fast, V_slow, OCV, V_ohmic]
        feat_raw = np.array([[
            phys_step.soc_bounded,
            phys_step.current_A,
            phys_step.v_fast_V,
            phys_step.v_slow_V,
            phys_step.ocv_V,
            phys_step.v_ohmic_V
        ]], dtype=np.float32)

        feat_norm = self.scaler.transform(feat_raw)
        x_tensor = torch.tensor(feat_norm, dtype=torch.float32, device=self.device)
        v2rc_tensor = torch.tensor([[phys_step.v_terminal_model_V]], dtype=torch.float32, device=self.device)

        # 3. Model forward inference
        with torch.no_grad():
            v_pred_tensor, delta_v_tensor = self.active_model(x_tensor, v2rc_tensor)
            v_predicted = float(v_pred_tensor.squeeze().item())
            delta_v = float(delta_v_tensor.squeeze().item())

        # Physical diagnostics on prediction
        if abs(delta_v) >= 0.495:
            flags.append("RESIDUAL_HEAD_SATURATION")
        if v_predicted < self.battery_config.veod_lower_cutoff:
            flags.append("LOWER_VOLTAGE_CUTOFF_EXCEEDED")
        elif v_predicted > self.battery_config.v0_upper_cutoff:
            flags.append("UPPER_VOLTAGE_CUTOFF_EXCEEDED")

        # Measured error if target available
        err_mv = None
        if sample.voltage_v is not None:
            err_mv = (v_predicted - sample.voltage_v) * 1000.0
            self.recent_errors_mv.append(abs(err_mv))
            if len(self.recent_errors_mv) > 200:
                self.recent_errors_mv.pop(0)

        # Ingestion for authorized calibration buffer
        if self.adaptation_mode == AdaptationMode.COLLECTION:
            if sample.voltage_v is not None and len(self.calibration_buffer) < self.cal_config.max_calibration_samples:
                self.calibration_buffer.append({
                    "feat_norm": feat_norm.reshape(-1),
                    "v2rc": phys_step.v_terminal_model_V,
                    "target": sample.voltage_v,
                    "timestamp_s": sample.timestamp_s,
                    "sample_id": sample.sample_id
                })

        inf_duration_us = (time.perf_counter() - t0_inf) * 1000000.0
        self.recent_latencies_us.append(inf_duration_us)
        if len(self.recent_latencies_us) > 200:
            self.recent_latencies_us.pop(0)

        res = InferenceResult(
            sample_id=sample.sample_id,
            timestamp_s=sample.timestamp_s,
            dataset_id=sample.dataset_id if sample.dataset_id else "STREAM",
            cell_id=sample.cell_id,
            current_a=sample.current_a,
            measured_voltage_v=sample.voltage_v,
            soc_bounded=phys_step.soc_bounded,
            soc_physical=phys_step.soc_physical,
            ocv_v=phys_step.ocv_V,
            v_fast_v=phys_step.v_fast_V,
            v_slow_v=phys_step.v_slow_V,
            v_ohmic_v=phys_step.v_ohmic_V,
            v_physics_2rc_v=phys_step.v_terminal_model_V,
            neural_delta_v=delta_v,
            v_predicted_v=v_predicted,
            voltage_error_mv=err_mv,
            model_version=self.model_version,
            checkpoint_hash=self.active_checkpoint_hash,
            inference_duration_us=inf_duration_us,
            sampling_dt_s=dt,
            diagnostic_flags=flags,
            runtime_status=self.status
        )

        # Persist prediction
        self.db.log_prediction(self.session_id, res)
        self.processed_samples.append(res)
        return res

    def start_calibration_collection(self, config: Optional[CalibrationConfig] = None):
        """Enter authorized calibration data collection mode."""
        if config is not None:
            self.cal_config = config
        self.calibration_buffer.clear()
        self.adaptation_mode = AdaptationMode.COLLECTION

    def run_candidate_adaptation(self) -> Dict[str, Any]:
        """Run RG-SPA adaptation on a deepcopy candidate model."""
        if len(self.calibration_buffer) < 2:
            raise ValueError(f"Insufficient calibration samples ({len(self.calibration_buffer)}). Need >= 2.")

        self.adaptation_mode = AdaptationMode.ADAPTING
        n_use = min(len(self.calibration_buffer), self.cal_config.max_calibration_samples)
        use_buf = self.calibration_buffer[:n_use]

        x_cal = np.array([b["feat_norm"] for b in use_buf], dtype=np.float32)
        v2rc_cal = np.array([b["v2rc"] for b in use_buf], dtype=np.float32).reshape(-1, 1)
        y_cal = np.array([b["target"] for b in use_buf], dtype=np.float32).reshape(-1, 1)

        cal_ds = TensorDataset(torch.tensor(x_cal), torch.tensor(v2rc_cal), torch.tensor(y_cal))
        cal_loader = DataLoader(cal_ds, batch_size=min(16, n_use), shuffle=False)

        # Clone active model to candidate
        self.candidate_model = copy.deepcopy(self.active_model)
        rg_cfg = RGSPAConfig(
            k_selected=self.cal_config.k_selected,
            anchor_lambda=self.cal_config.anchor_lambda,
            learning_rate=self.cal_config.learning_rate,
            epochs=self.cal_config.epochs
        )
        runner = RGSPAAdaptationRunner(rg_cfg)
        adapt_res = runner.run_adaptation(self.candidate_model, cal_loader, method="RG_SPA")

        # Save candidate checkpoint
        cand_dir = "stage7_product/candidates"
        os.makedirs(cand_dir, exist_ok=True)
        cand_path = os.path.join(cand_dir, f"candidate_{int(time.time())}.pt")
        cand_payload = {
            "config": self.model_config.to_dict() if hasattr(self.model_config, "to_dict") else dict(self.model_config.__dict__),
            "model_state_dict": self.candidate_model.state_dict(),
            "scaler": self.scaler.to_dict(),
            "provenance": "ADAPTATION_GENERATED",
            "k_selected": self.cal_config.k_selected,
            "anchor_lambda": self.cal_config.anchor_lambda
        }
        torch.save(cand_payload, cand_path)
        self.candidate_hash = self._compute_hash(cand_path)
        self.candidate_checkpoint_path = cand_path

        self.db.log_adaptation_event(
            session_id=self.session_id,
            event_type="CANDIDATE_READY",
            source_hash=self.active_checkpoint_hash,
            candidate_hash=self.candidate_hash,
            k=self.cal_config.k_selected,
            lambda_a=self.cal_config.anchor_lambda,
            n_samples=n_use,
            val_mae_mv=0.0,
            status="SUCCESS",
            details={"param_l2_movement": adapt_res["param_l2_movement"]}
        )
        return adapt_res

    def validate_candidate(self, validation_samples: List[TelemetrySample]) -> Dict[str, float]:
        """Evaluates candidate model against active model on an authorized validation partition."""
        if self.candidate_model is None:
            raise RuntimeError("No candidate model available to validate.")

        self.adaptation_mode = AdaptationMode.VALIDATING
        x_val, v2rc_val, y_val = [], [], []

        for s in validation_samples:
            if s.voltage_v is None:
                continue
            # Step clone engine
            p_step = self.engine.step(s.current_a, dt=1.0, measured_voltage=s.voltage_v)
            f_raw = np.array([[
                p_step.soc_bounded, p_step.current_A, p_step.v_fast_V,
                p_step.v_slow_V, p_step.ocv_V, p_step.v_ohmic_V
            ]], dtype=np.float32)
            x_val.append(self.scaler.transform(f_raw).reshape(-1))
            v2rc_val.append([p_step.v_terminal_model_V])
            y_val.append(s.voltage_v)

        x_t = torch.tensor(np.array(x_val), dtype=torch.float32, device=self.device)
        v2rc_t = torch.tensor(np.array(v2rc_val), dtype=torch.float32, device=self.device)
        y_arr = np.array(y_val)

        with torch.no_grad():
            v_active, _ = self.active_model(x_t, v2rc_t)
            v_cand, _ = self.candidate_model(x_t, v2rc_t)

        m_active = compute_regression_metrics(y_arr, v_active.cpu().numpy().reshape(-1))
        m_cand = compute_regression_metrics(y_arr, v_cand.cpu().numpy().reshape(-1))

        self.candidate_validation_metrics = {
            "active_mae_mv": m_active["mae_mv"],
            "candidate_mae_mv": m_cand["mae_mv"],
            "improvement_mv": m_active["mae_mv"] - m_cand["mae_mv"]
        }
        return self.candidate_validation_metrics

    def promote_candidate(self, max_permitted_mae_mv: float = 200.0) -> bool:
        """Atomically promotes candidate model to active model upon satisfying validation criteria."""
        if self.candidate_model is None or self.candidate_hash is None:
            raise RuntimeError("No candidate model available to promote.")

        if self.candidate_validation_metrics:
            cand_mae = self.candidate_validation_metrics.get("candidate_mae_mv", 0.0)
            if cand_mae > max_permitted_mae_mv:
                raise ValueError(f"Candidate MAE {cand_mae:.2f} mV exceeds safety threshold {max_permitted_mae_mv} mV.")

        old_hash = self.active_checkpoint_hash
        self.active_model = self.candidate_model
        self.active_checkpoint_hash = self.candidate_hash
        self.active_checkpoint_path = self.candidate_checkpoint_path
        self.model_version = f"HybridBattNN_{self.active_checkpoint_hash}"

        self.candidate_model = None
        self.candidate_hash = None
        self.candidate_validation_metrics = None
        self.adaptation_mode = AdaptationMode.PROMOTED

        self.db.log_adaptation_event(
            session_id=self.session_id,
            event_type="CANDIDATE_PROMOTED",
            source_hash=old_hash,
            candidate_hash=self.active_checkpoint_hash,
            k=self.cal_config.k_selected,
            lambda_a=self.cal_config.anchor_lambda,
            n_samples=len(self.calibration_buffer),
            val_mae_mv=cand_mae if self.candidate_validation_metrics else 0.0,
            status="PROMOTED",
            details={"active_hash": self.active_checkpoint_hash}
        )
        return True

    def rollback_to_checkpoint(self, checkpoint_path: str) -> bool:
        """Rolls back the active model to a prior serialized checkpoint."""
        old_hash = self.active_checkpoint_hash
        self._load_active_checkpoint(checkpoint_path)
        self.active_checkpoint_path = checkpoint_path
        self.active_checkpoint_hash = self._compute_hash(checkpoint_path)

        self.candidate_model = None
        self.candidate_hash = None
        self.candidate_validation_metrics = None
        self.adaptation_mode = AdaptationMode.INFERENCE_ONLY

        self.db.log_adaptation_event(
            session_id=self.session_id,
            event_type="CHECKPOINT_ROLLBACK",
            source_hash=old_hash,
            candidate_hash=self.active_checkpoint_hash,
            k=0,
            lambda_a=0.0,
            n_samples=0,
            val_mae_mv=0.0,
            status="ROLLED_BACK",
            details={"restored_path": checkpoint_path}
        )
        return True

