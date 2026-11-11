"""
========================================================================================
     CANONICAL DATASET LOADER & EXPLICIT COLUMN MAPPER
========================================================================================
Parses CSV and NPY formats, maps diverse header conventions into canonical fields,
validates schemas, and produces immutable CanonicalTelemetry objects.
========================================================================================
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Dict
from custom_bms_pinn.data_engine.schemas import CanonicalTelemetry, ProvenanceClassification


class DatasetLoader:
    """
    Standardized ingestion engine for battery time-series data.
    """
    # Canonical mapping for supported column aliases
    COLUMN_ALIASES = {
        'time': ['time_s', 'time', 't', 'timestamp', 'step', 'time(s)'],
        'current': ['current_a', 'current', 'i', 'current(a)', 'i_load'],
        'voltage': ['terminal_voltage_v', 'voltage_v', 'voltage', 'v', 'terminal_voltage', 'v_meas', 'voltage(v)'],
        'temperature': ['temperature_c', 'temp_c', 'temp', 'temperature']
    }

    @classmethod
    def load_csv(
        cls,
        file_path: str,
        dataset_id: str,
        cell_id: str = "Cell_001",
        provenance: ProvenanceClassification = ProvenanceClassification.UNKNOWN,
        max_rows: Optional[int] = None
    ) -> CanonicalTelemetry:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file not found at: {file_path}")

        df = pd.read_csv(file_path, nrows=max_rows)
        col_lower_map = {c.strip().lower(): c for c in df.columns}

        # Resolve Time Column
        time_col = None
        for alias in cls.COLUMN_ALIASES['time']:
            if alias in col_lower_map:
                time_col = col_lower_map[alias]
                break

        # Resolve Current Column
        curr_col = None
        for alias in cls.COLUMN_ALIASES['current']:
            if alias in col_lower_map:
                curr_col = col_lower_map[alias]
                break

        # Resolve Voltage Column
        volt_col = None
        for alias in cls.COLUMN_ALIASES['voltage']:
            if alias in col_lower_map:
                volt_col = col_lower_map[alias]
                break

        # Resolve Temperature Column (optional)
        temp_col = None
        for alias in cls.COLUMN_ALIASES['temperature']:
            if alias in col_lower_map:
                temp_col = col_lower_map[alias]
                break

        if curr_col is None or volt_col is None:
            raise ValueError(f"CSV schema error in {file_path}. Columns must contain current and voltage. Found: {list(df.columns)}")

        # Construct time vector if time column is missing
        if time_col is not None:
            time_arr = df[time_col].values.astype(np.float64)
        else:
            time_arr = np.arange(len(df), dtype=np.float64)

        curr_arr = df[curr_col].values.astype(np.float64)
        volt_arr = df[volt_col].values.astype(np.float64)
        temp_arr = df[temp_col].values.astype(np.float64) if temp_col is not None else None

        # Capture any extra non-canonical fields as metadata
        extra_cols = [c for c in df.columns if c not in [time_col, curr_col, volt_col, temp_col]]
        meta = {col: df[col].values for col in extra_cols}

        return CanonicalTelemetry(
            time_s=time_arr,
            current_a=curr_arr,
            measured_voltage_v=volt_arr,
            temperature_c=temp_arr,
            cell_id=cell_id,
            dataset_id=dataset_id,
            provenance=provenance,
            metadata=meta
        )

    @classmethod
    def load_numpy_2row(
        cls,
        file_path: str,
        dataset_id: str,
        cell_id: str = "Cell_001",
        provenance: ProvenanceClassification = ProvenanceClassification.UNKNOWN,
        dt: float = 1.0
    ) -> CanonicalTelemetry:
        """
        Loads standard BattNN 2-row NPY file (Row 0: Current, Row 1: Voltage).
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"NPY file not found: {file_path}")

        arr = np.load(file_path)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"Expected 2-row NPY array [Current, Voltage]. Found shape: {arr.shape}")

        curr_arr = arr[0].astype(np.float64)
        volt_arr = arr[1].astype(np.float64)
        time_arr = np.arange(len(curr_arr), dtype=np.float64) * dt

        return CanonicalTelemetry(
            time_s=time_arr,
            current_a=curr_arr,
            measured_voltage_v=volt_arr,
            temperature_c=None,
            cell_id=cell_id,
            dataset_id=dataset_id,
            provenance=provenance
        )

