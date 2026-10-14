"""
Unit tests for modular BattNN architecture, parameter counts, and physics constraints.
"""

import torch
import pytest
from src.models.batt_nn import BattNN
from src.loss import WeightedSmoothMAELoss, BatteryBoundaryLoss, TotalPINNLoss

def test_batt_nn_exact_parameter_count():
    """Verify that BattNN has exactly 175 learnable parameters as reported in Table I/V of Paper B."""
    model = BattNN()
    param_count = model.count_parameters()
    assert param_count == 175, f"Expected 175 parameters, got {param_count}"

def test_batt_nn_forward_dimensions():
    """Verify input/output tensor shapes across batch and time."""
    model = BattNN()
    batch_size = 4
    seq_len = 50
    dummy_current = torch.full((batch_size, seq_len), 2.0, dtype=torch.float32)
    
    pred_v, states = model(dummy_current)
    assert pred_v.shape == (batch_size, seq_len), f"Expected {(batch_size, seq_len)}, got {pred_v.shape}"
    assert states.shape == (batch_size, seq_len + 1, 3), f"Expected {(batch_size, seq_len + 1, 3)}, got {states.shape}"

def test_batt_nn_no_nans_on_discharge():
    """Verify that forward pass produces finite, non-NaN values."""
    model = BattNN()
    current = torch.tensor([[2.0, 3.0, 4.0, 5.0, 2.0]], dtype=torch.float32)
    pred_v, states = model(current)
    
    assert not torch.isnan(pred_v).any(), "Found NaN in predicted voltage!"
    assert not torch.isinf(pred_v).any(), "Found Inf in predicted voltage!"

def test_loss_functions():
    """Verify loss calculation and backpropagation gradients."""
    loss_fn = TotalPINNLoss(beta=0.1, V0=4.2, VEOD=3.2)
    pred = torch.tensor([[4.1, 4.0, 3.9]], requires_grad=True)
    target = torch.tensor([[4.12, 4.02, 3.88]])
    
    total, l_wmae, l_b = loss_fn(pred, target)
    assert total > 0
    assert l_wmae > 0
    # Values within [3.2, 4.2] should have zero boundary loss
    assert l_b.item() == 0.0
    
    # Backprop test
    total.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any()
