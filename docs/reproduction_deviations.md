# Reproduction Deviations, Limitations & Risk Log

This document records all confirmed deviations, omissions, limitations, and mathematical nuances discovered between the research papers and our implementations.

---

## 1. Paper B (BattNN) Deviations & Nuances

| ID | Topic | Paper Description | Author Code Implementation | Our Implementation | Severity & Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DEV-B01** | `plt.style.use('science')` | Not mentioned in paper text. | `BattNN.py:L4` imports scienceplots style. Without package installed, import fails with `OSError`. | Installed `SciencePlots` package (2.2.2) in Python environment. | **LOW** (Standard package environment fix). |
| **DEV-B02** | `readme.md` in `LabData/` | Dataset directory was stated to contain only `.npy` files. | Author directory contains a 99-byte `readme.md`. Calling `np.load()` on all directory entries causes unhandled `ValueError`. | Added explicit `.endswith('.npy')` filter to avoid reading markdown documentation as binary array. | **LOW** (Robust file loading). |
| **DEV-B03** | Fixed parameter sweep values | Paper says fixed parameters were determined by a parameter sweep (Page 1151). | Author code sets $R_p = 6000, R_s = 1.0, C_{sp} = 40, C_s = 800, x_0 = [8000, 0, 0]$ in `main_LabData.py`. | Used identical author parameter values. | **NONE** (Exact author configuration). |
| **DEV-B04** | State reset between batches | Hidden state $x_0 = [8000, 0, 0]$ represents a fully charged cell at $t=0$. | In `predict()`, author code initializes $x = x_0$ at the start of each sequence. | Exactly preserved. | **NONE** (Faithful reproduction). |

---

## 2. Paper A (NeuroECM) Deviations & Root Cause Analysis

| ID | Topic | Paper Description | Reality / Investigation | Our Implementation Choice | Impact & Scientific Significance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DEV-A01** | Dataset Availability | LG 18650 2 Ah cell tested on BioLogic BCS815 cycler. | Authors never published code or raw cycle data. | Evaluated on matched 18650 NMC random-walk dataset; documented as Alternative-Dataset Evaluation. | **HIGH** (Prevents false claim of exact author data reproduction). |
| **DEV-A02** | Forward Euler vs. Exponential RC Integration | Paper Fig. 2 illustrates discrete update box as $I_1 \Delta t / C_1$ and $I_2 \Delta t / C_2$. | Forward Euler update $\Delta I = (I - I_c) \frac{\Delta t}{R_2 C_2}$ with $R_2 = 0.008\,\Omega, C_2 = 16\,\text{F} \implies \frac{\Delta t}{R_2 C_2} = \frac{1.0}{0.128} = 7.81$. Because step multiplier $> 2.0$, Euler iteration exponentially explodes ($15 \to -90 \to 634 \to \text{NaN}$). | Replaced with exact Zero-Order Hold exponential update: $I_{k+1} = e^{-\Delta t / \tau} I_k + (1 - e^{-\Delta t / \tau}) I_{\text{load}}$. | **CRITICAL** (Ensures numerical stability and prevents NaN divergence). |
| **DEV-A03** | Sequence Length Truncation & Extrapolation Drift | Paper states: "For MLP training, 60 data points from each discharge cycle of the training dataset are considered" (Page 628). | Training strictly on first 60 points ($V \in [3.7\,\text{V}, 4.1\,\text{V}]$) means the MLP never sees low-voltage or depleted-SOC states ($3.0\,\text{V} \to 3.5\,\text{V}$). When evaluated on full cycles ($L \ge 180$), the Stage 1 LSTM SOC prediction plateaus, causing Stage 2 terminal voltage to drift downwards. | Evaluated both inside the 60-step training window ($\text{MAE} = 0.149\,\text{V}$) and full cycle ($\text{MAE} = 0.760\,\text{V}$). | **HIGH** (Explains why BattNN's closed-loop charge integration is fundamentally superior to NeuroECM's open-loop LSTM). |
