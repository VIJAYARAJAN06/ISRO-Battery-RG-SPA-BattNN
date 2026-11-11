"""
========================================================================================
     DATA ENGINE PUBLIC API
========================================================================================
Exposes canonical data schemas, loaders, validators, preprocessors, and splitters.
========================================================================================
"""

from custom_bms_pinn.data_engine.schemas import (
    ProvenanceClassification,
    SplitType,
    BatteryMetadata,
    CanonicalTelemetry
)
from custom_bms_pinn.data_engine.loader import DatasetLoader
from custom_bms_pinn.data_engine.validator import DataQualityValidator, ValidationReport, DiagnosticSeverity
from custom_bms_pinn.data_engine.preprocessor import TelemetryPreprocessor, NormalizationScaler
from custom_bms_pinn.data_engine.splitter import DatasetSplitter, SplitManifest
from custom_bms_pinn.data_engine.exporter import DataExporter

__all__ = [
    "ProvenanceClassification",
    "SplitType",
    "BatteryMetadata",
    "CanonicalTelemetry",
    "DatasetLoader",
    "DataQualityValidator",
    "ValidationReport",
    "DiagnosticSeverity",
    "TelemetryPreprocessor",
    "NormalizationScaler",
    "DatasetSplitter",
    "SplitManifest",
    "DataExporter"
]

