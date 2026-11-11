"""
Local REST Application API for Battery Modeling Product
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

import os
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from custom_bms_pinn.physics_core import BatteryConfig
from custom_bms_pinn.product.schemas import (
    TelemetrySample,
    InferenceResult,
    RuntimeStatus,
    AdaptationMode,
    CalibrationConfig,
    PromotionRequest,
    RollbackRequest
)
from custom_bms_pinn.product.runtime import RealTimeModelingRuntime
from custom_bms_pinn.product.ingestion import CSVReplaySource, SyntheticTelemetryGenerator
from custom_bms_pinn.product.dashboard import get_dashboard_html_content

app = FastAPI(
    title="RG-SPA BattNN Real-Time Battery Modeling Platform",
    description="Dual-Polarization 2-RC Physics + Sparse Neural Residual Adaptation Edge Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global runtime defaults
DEFAULT_CFG = BatteryConfig.from_ah("CELL_BASEPAPER_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20)
DEFAULT_CKPT = "stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt"

RUNTIME: Optional[RealTimeModelingRuntime] = None
REPLAY_SOURCE: Optional[CSVReplaySource] = None


def get_runtime() -> RealTimeModelingRuntime:
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = RealTimeModelingRuntime(battery_config=DEFAULT_CFG, checkpoint_path=DEFAULT_CKPT)
    return RUNTIME


@app.get("/health")
def get_health() -> Dict[str, str]:
    return {"status": "UP", "product": "RG-SPA-BattNN-Platform", "version": "1.0.0"}


@app.get("/status")
def get_status() -> Dict[str, Any]:
    rt = get_runtime()
    mae = float(sum(rt.recent_errors_mv) / len(rt.recent_errors_mv)) if rt.recent_errors_mv else None
    lat = float(sum(rt.recent_latencies_us) / len(rt.recent_latencies_us)) if rt.recent_latencies_us else None
    return {
        "status": rt.status.value,
        "adaptation_mode": rt.adaptation_mode.value,
        "session_id": rt.session_id,
        "step_count": rt.step_count,
        "model_version": rt.model_version,
        "active_checkpoint_hash": rt.active_checkpoint_hash,
        "candidate_checkpoint_hash": rt.candidate_hash,
        "recent_mae_mv": mae,
        "mean_latency_us": lat,
        "cal_buffer_size": len(rt.calibration_buffer)
    }


@app.post("/runtime/start")
def start_runtime():
    rt = get_runtime()
    rt.status = RuntimeStatus.RUNNING
    return {"status": rt.status.value}


@app.post("/runtime/pause")
def pause_runtime():
    rt = get_runtime()
    rt.status = RuntimeStatus.PAUSED
    return {"status": rt.status.value}


@app.post("/runtime/resume")
def resume_runtime():
    rt = get_runtime()
    rt.status = RuntimeStatus.RUNNING
    return {"status": rt.status.value}


@app.post("/runtime/reset")
def reset_runtime(initial_soc: Optional[float] = None):
    rt = get_runtime()
    rt.reset(initial_soc=initial_soc)
    return {"status": rt.status.value}


@app.post("/telemetry/sample", response_model=InferenceResult)
def submit_sample(sample: TelemetrySample):
    rt = get_runtime()
    return rt.process_sample(sample)


@app.post("/telemetry/batch", response_model=List[InferenceResult])
def submit_batch(samples: List[TelemetrySample]):
    rt = get_runtime()
    results = []
    for s in samples:
        results.append(rt.process_sample(s))
    return results


@app.get("/telemetry/latest", response_model=List[Dict[str, Any]])
def get_latest_telemetry(limit: int = 50):
    rt = get_runtime()
    return rt.db.get_latest_predictions(rt.session_id, limit=limit)


@app.post("/replay/start")
def start_csv_replay(payload: Dict[str, Any]):
    global REPLAY_SOURCE
    csv_path = payload.get("csv_path", "custom_bms_pinn/datasets/BasePaper_Lab1.csv")
    dataset_id = payload.get("dataset_id", "BasePaper_Lab1")
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail=f"File not found: {csv_path}")

    REPLAY_SOURCE = CSVReplaySource(csv_path=csv_path, dataset_id=dataset_id)
    rt = get_runtime()
    rt.status = RuntimeStatus.RUNNING
    return {"status": "REPLAY_INITIALIZED", "total_samples": len(REPLAY_SOURCE.telemetry.time_s)}


@app.post("/replay/step", response_model=Optional[InferenceResult])
def step_replay():
    global REPLAY_SOURCE
    if REPLAY_SOURCE is None or not REPLAY_SOURCE.has_next():
        return None
    sample = REPLAY_SOURCE.next_sample()
    if sample is None:
        return None
    rt = get_runtime()
    return rt.process_sample(sample)


@app.post("/adaptation/calibration")
def start_calibration(config: CalibrationConfig):
    rt = get_runtime()
    rt.start_calibration_collection(config=config)
    return {"status": "CALIBRATION_COLLECTION_STARTED", "config": config.dict()}


@app.post("/adaptation/run")
def run_adaptation():
    rt = get_runtime()
    try:
        res = rt.run_candidate_adaptation()
        return {"status": "CANDIDATE_READY", "candidate_hash": rt.candidate_hash, "metrics": res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/adaptation/promote")
def promote_candidate(req: PromotionRequest):
    if not req.confirm_promotion:
        raise HTTPException(status_code=400, detail="Explicit operator confirmation (confirm_promotion=True) required.")
    rt = get_runtime()
    try:
        rt.promote_candidate(max_permitted_mae_mv=req.max_permitted_mae_mv)
        return {"status": "PROMOTED", "active_checkpoint_hash": rt.active_checkpoint_hash}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/adaptation/rollback")
def rollback_model(req: RollbackRequest):
    if not req.confirm_rollback:
        raise HTTPException(status_code=400, detail="Explicit operator confirmation (confirm_rollback=True) required.")
    rt = get_runtime()
    target = req.target_checkpoint_hash or DEFAULT_CKPT
    try:
        rt.rollback_to_checkpoint(target)
        return {"status": "ROLLED_BACK", "active_checkpoint_hash": rt.active_checkpoint_hash}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/session/export")
def export_session(payload: Dict[str, str]):
    csv_path = payload.get("csv_path", "stage7_product/session_export.csv")
    rt = get_runtime()
    rt.db.export_session_to_csv(rt.session_id, csv_path)
    return {"status": "EXPORTED", "csv_path": csv_path}


@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard():
    return HTMLResponse(content=get_dashboard_html_content(), status_code=200)

