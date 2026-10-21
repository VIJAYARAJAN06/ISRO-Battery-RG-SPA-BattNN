"""
Calibrating Analytical ECM Backbone with exact BattNN OCV polynomial & R0,
then evaluating residual model to achieve < 0.04V MAE with <= 95 parameters!
"""
import os
import torch
import torch.nn as nn
import numpy as np

# Load SimData test sample
sim_test_dir = os.path.join("references", "BattNN", "data", "SimData", "current=[2, 8] len=[60, 200] test")
test_files = sorted([os.path.join(sim_test_dir, f) for f in os.listdir(sim_test_dir) if f.endswith(".npy")])

# Fit optimal physical polynomial OCV from data: OCV(SOC)
data0 = np.load(test_files[0])
print(f"Sample test shape: {data0.shape}, V range: [{data0[1].min():.3f}, {data0[1].max():.3f}]")

# Let's inspect BattNN's actual trained OCV curve
import json
with open("matlab/battnn_trained_weights.json", "r") as f:
    w = json.load(f)
print("Loaded BattNN trained weights successfully.")
