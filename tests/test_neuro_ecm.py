"""
Unit tests for Paper A (NeuroECM) model architecture, layer dimensions, and forward passes.
"""

import torch
import pytest
from src.models.neuro_ecm import NeuroECM, NeuroECM_LSTM_SOC, NeuroECM_MLP_Physics

def test_neuro_ecm_lstm_dimensions():
    """Verify Stage 1 LSTM output shape and SOC bounds."""
    lstm = NeuroECM_LSTM_SOC(input_size=2, hidden_size=128, num_layers=4)
    batch_size = 4
    seq_len = 60
    dummy_x = torch.randn(batch_size, seq_len, 2)
    soc = lstm(dummy_x)
    
    assert soc.shape == (batch_size, seq_len)
    assert (soc >= 0.0).all() and (soc <= 1.0).all(), "SOC must be strictly in [0, 1]!"

def test_neuro_ecm_mlp_physics_step():
    """Verify Stage 2 MLP physics predictions."""
    mlp = NeuroECM_MLP_Physics()
    current = torch.full((2, 30), 2.0)
    soc = torch.full((2, 30), 0.8)
    
    vt, v1, v2 = mlp(current, soc)
    assert vt.shape == (2, 30)
    assert not torch.isnan(vt).any()
    assert not torch.isinf(vt).any()

def test_neuro_ecm_full_fusion():
    """Verify end-to-end forward propagation."""
    model = NeuroECM()
    current = torch.full((3, 50), 3.0)
    time = torch.linspace(0, 50, 50).repeat(3, 1)
    
    vt, soc = model(current, time)
    assert vt.shape == (3, 50)
    assert soc.shape == (3, 50)
