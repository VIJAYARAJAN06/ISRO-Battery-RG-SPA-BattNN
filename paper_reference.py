"""
PAPER_REFERENCE.PY
=============================================================================
Single Source of Truth for Reference Ground-Truth Values Published in:
"Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis"
(Fujin Wang, Mengxuan Li, et al., IEEE Transactions on Neural Networks and Learning Systems, Jan 2025)

CRITICAL INSTRUCTION:
These values are used SOLELY for validation comparison columns against locally
trained empirical results. NEVER inject or copy these into training, predictions,
or locally generated metric tables.
=============================================================================
"""

# Table III: Comprehensive Terminal Voltage Prediction Error Metrics
# Format: (MAE [V], MAPE, RMSE [V])
TABLE_III_BATTNN = {
    "Lab1": (0.0424, 0.0122, 0.0554),
    "Lab2": (0.0424, 0.0123, 0.0553),
    "Lab3": (0.0381, 0.0110, 0.0491),
    "Lab4": (0.0360, 0.0102, 0.0449),
    "Lab5": (0.0433, 0.0125, 0.0543),
    "Lab6": (0.0373, 0.0107, 0.0466),
    "Lab7": (0.0360, 0.0103, 0.0456),
    "Lab8": (0.0390, 0.0112, 0.0482),
    "RW3":  (0.0362, 0.0102, 0.0468),
    "RW4":  (0.0401, 0.0113, 0.0504),
    "RW5":  (0.0410, 0.0116, 0.0524),
    "RW6":  (0.0418, 0.0118, 0.0547),
    "Sim":  (0.0202, 0.0061, 0.0251),
}

TABLE_III_LSTM = {
    "Lab1": (0.1728, 0.0510, 0.2257),
    "Lab2": (0.1785, 0.0525, 0.2333),
    "Lab3": (0.1850, 0.0543, 0.2410),
    "Lab4": (0.1850, 0.0543, 0.2393),
    "Lab5": (0.1712, 0.0504, 0.2225),
    "Lab6": (0.1878, 0.0553, 0.2440),
    "Lab7": (0.1723, 0.0510, 0.2294),
    "Lab8": (0.1186, 0.0353, 0.1672),
    "RW3":  (0.1400, 0.0397, 0.1741),
    "RW4":  (0.1008, 0.0286, 0.1282),
    "RW5":  (0.1218, 0.0346, 0.1538),
    "RW6":  (0.1214, 0.0346, 0.1544),
    "Sim":  (0.0809, 0.0247, 0.1062),
}

TABLE_III_CNN = {
    "Lab1": (0.2772, 0.0809, 0.3349),
    "Lab2": (0.2826, 0.0823, 0.3383),
    "Lab3": (0.2531, 0.0736, 0.3084),
    "Lab4": (0.2777, 0.0791, 0.3409),
    "Lab5": (0.2769, 0.0808, 0.3364),
    "Lab6": (0.2575, 0.0749, 0.3133),
    "Lab7": (0.2757, 0.0804, 0.3297),
    "Lab8": (0.2778, 0.0812, 0.3346),
    "RW3":  (0.1867, 0.0526, 0.2257),
    "RW4":  (0.2191, 0.0620, 0.2501),
    "RW5":  (0.1888, 0.0536, 0.2254),
    "RW6":  (0.1647, 0.0466, 0.1968),
    "Sim":  (0.1471, 0.0445, 0.1746),
}

# Table IV: Ablation of Loss Function (BattNN MAE under MSE loss vs proposed wMAE loss)
# Note: Proposed wMAE loss MAE matches Table III BattNN MAE.
TABLE_IV_MSE_BATTNN = {
    "Lab1": 0.0439,
    "Lab2": 0.0453,
    "Lab3": 0.0396,
    "Lab4": 0.0386,
    "Lab5": 0.0441,
    "Lab6": 0.0407,
    "Lab7": 0.0374,
    "Lab8": 0.0407,
    "RW3":  0.0470,
    "RW4":  0.0453,
    "RW5":  0.0416,
    "RW6":  0.0476,
    "Sim":  0.0255,
}

# Table V: Computational Complexity & Training Time
# Measured in paper: 30 training samples, seq_len 60, early stop 50 epochs, averaged over 20 trainings.
# Paper hardware: Intel Core i5-10400F CPU @ 2.90 GHz, no GPU.
TABLE_V_PAPER = {
    "BattNN": {
        "learnable_params": 175,
        "training_time_s": 21.5,
    },
    "LSTM": {
        "learnable_params": 3409,
        "training_time_s": 39.0,
    },
    "CNN": {
        "learnable_params": 19009,
        "training_time_s": 3.3,
    },
    "hardware_spec": "Intel Core i5-10400F CPU @ 2.90GHz, no GPU"
}
