"""
Telemetry Database & Audit Trail Storage
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

import os
import sqlite3
import json
import time
from typing import Dict, Any, List, Optional
import pandas as pd
from custom_bms_pinn.product.schemas import InferenceResult, TelemetrySample


class TelemetryDatabase:
    """
    Lightweight SQLite storage for real-time telemetry and model audit trail.
    """
    def __init__(self, db_path: str = "stage7_product/telemetry_audit.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    session_id TEXT,
                    sample_id INTEGER,
                    timestamp_s REAL,
                    dataset_id TEXT,
                    cell_id TEXT,
                    current_a REAL,
                    measured_voltage_v REAL,
                    soc_bounded REAL,
                    soc_physical REAL,
                    ocv_v REAL,
                    v_fast_v REAL,
                    v_slow_v REAL,
                    v_ohmic_v REAL,
                    v_physics_2rc_v REAL,
                    neural_delta_v REAL,
                    v_predicted_v REAL,
                    voltage_error_mv REAL,
                    model_version TEXT,
                    checkpoint_hash TEXT,
                    inference_duration_us REAL,
                    sampling_dt_s REAL,
                    diagnostic_flags TEXT,
                    created_at REAL,
                    PRIMARY KEY(session_id, sample_id)
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS adaptation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    timestamp_s REAL,
                    event_type TEXT,
                    source_checkpoint_hash TEXT,
                    candidate_checkpoint_hash TEXT,
                    k_selected INTEGER,
                    anchor_lambda REAL,
                    calibration_samples INTEGER,
                    validation_mae_mv REAL,
                    status TEXT,
                    details_json TEXT
                )
            ''')
            conn.commit()

    def log_prediction(self, session_id: str, res: InferenceResult):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO predictions (
                    session_id, sample_id, timestamp_s, dataset_id, cell_id,
                    current_a, measured_voltage_v, soc_bounded, soc_physical,
                    ocv_v, v_fast_v, v_slow_v, v_ohmic_v, v_physics_2rc_v,
                    neural_delta_v, v_predicted_v, voltage_error_mv,
                    model_version, checkpoint_hash, inference_duration_us,
                    sampling_dt_s, diagnostic_flags, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session_id,
                res.sample_id,
                res.timestamp_s,
                res.dataset_id,
                res.cell_id,
                res.current_a,
                res.measured_voltage_v,
                res.soc_bounded,
                res.soc_physical,
                res.ocv_v,
                res.v_fast_v,
                res.v_slow_v,
                res.v_ohmic_v,
                res.v_physics_2rc_v,
                res.neural_delta_v,
                res.v_predicted_v,
                res.voltage_error_mv,
                res.model_version,
                res.checkpoint_hash,
                res.inference_duration_us,
                res.sampling_dt_s,
                json.dumps(res.diagnostic_flags),
                time.time()
            ))
            conn.commit()

    def log_adaptation_event(
        self,
        session_id: str,
        event_type: str,
        source_hash: str,
        candidate_hash: str,
        k: int,
        lambda_a: float,
        n_samples: int,
        val_mae_mv: float,
        status: str,
        details: Dict[str, Any]
    ):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO adaptation_events (
                    session_id, timestamp_s, event_type, source_checkpoint_hash,
                    candidate_checkpoint_hash, k_selected, anchor_lambda,
                    calibration_samples, validation_mae_mv, status, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session_id,
                time.time(),
                event_type,
                source_hash,
                candidate_hash,
                k,
                lambda_a,
                n_samples,
                val_mae_mv,
                status,
                json.dumps(details)
            ))
            conn.commit()

    def get_latest_predictions(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM predictions
                WHERE session_id = ?
                ORDER BY sample_id DESC
                LIMIT ?
            ''', (session_id, limit))
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def export_session_to_csv(self, session_id: str, csv_path: str):
        with self._get_connection() as conn:
            df = pd.read_sql_query(
                'SELECT * FROM predictions WHERE session_id = ? ORDER BY sample_id ASC',
                conn,
                params=(session_id,)
            )
            os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
            df.to_csv(csv_path, index=False)

