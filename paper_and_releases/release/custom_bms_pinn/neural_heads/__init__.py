"""
Neural Heads Package Initialization
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4
"""

from .model_config import BattNNBaseConfig, HybridBattNNConfig
from .battnn_model import BasePaperBattNN
from .hybrid_model import ProposedHybridBattNN, ResidualHeadMLP
from .fair_data_driven_model import FairDataDrivenBaseline
from .feature_builder import CausalFeatureBuilder, FeatureScaler
from .loss_functions import PhysicsInformedLoss

__all__ = [
    "BattNNBaseConfig",
    "HybridBattNNConfig",
    "BasePaperBattNN",
    "ProposedHybridBattNN",
    "ResidualHeadMLP",
    "FairDataDrivenBaseline",
    "CausalFeatureBuilder",
    "FeatureScaler",
    "PhysicsInformedLoss"
]

