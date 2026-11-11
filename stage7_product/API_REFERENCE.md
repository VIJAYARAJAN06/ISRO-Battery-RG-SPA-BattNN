# PRODUCT APPLICATION REST API REFERENCE
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `API_REFERENCE.md`  
**Stage:** 7 of 10  

---

## 1. REST Endpoint Index

Base URL: `http://127.0.0.1:8000` (Localhost only)

| Method | Endpoint | Description | Request Payload | Response |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service health status | None | `{"status": "UP", "version": "1.0.0"}` |
| `GET` | `/status` | Current runtime state | None | Runtime KPI & state object |
| `POST` | `/runtime/start` | Start/Resume runtime | None | `{"status": "RUNNING"}` |
| `POST` | `/runtime/pause` | Pause runtime | None | `{"status": "PAUSED"}` |
| `POST` | `/runtime/resume` | Resume runtime | None | `{"status": "RUNNING"}` |
| `POST` | `/runtime/reset` | Reset physics & step count | `{"initial_soc": 1.0}` (opt) | `{"status": "READY"}` |
| `POST` | `/telemetry/sample` | Process single packet | `TelemetrySample` JSON | `InferenceResult` JSON |
| `POST` | `/telemetry/batch` | Process list of packets | List of `TelemetrySample` | List of `InferenceResult` |
| `GET` | `/telemetry/latest` | Query recent predictions | Query param `?limit=50` | List of inference records |
| `POST` | `/replay/start` | Initialize CSV replay | `{"csv_path": "...", "dataset_id": "..."}` | Replay metadata |
| `POST` | `/replay/step` | Advance replay 1 sample | None | `InferenceResult` JSON |
| `POST` | `/adaptation/calibration` | Start buffer collection | `CalibrationConfig` JSON | Confirmation |
| `POST` | `/adaptation/run` | Execute candidate RG-SPA | None | Candidate metrics & hash |
| `POST` | `/adaptation/promote` | Promote candidate to active| `PromotionRequest` JSON | Promotion status |
| `POST` | `/adaptation/rollback`| Restore prior checkpoint | `RollbackRequest` JSON | Rollback status |
| `POST` | `/session/export` | Export session to CSV | `{"csv_path": "..."}` | Export confirmation |
| `GET` | `/dashboard` | Interactive Web Dashboard | None | HTML Web Dashboard |

