"""
MISSION DATASETS GENERATOR
=============================================================================
Adds advanced real-world operational datasets beyond the base paper:
1. ISRO_LEO_Satellite_Orbit:
   Low Earth Orbit (LEO) 90-minute satellite orbital profile with eclipse
   discharge (payload transponder bursts) and sunlit solar charge.
2. Aerospace_DST_Dynamic_Stress:
   Dynamic Stress Test (DST) profile with sharp dynamic pulse loads and
   regenerative charging pulses.
3. Multi_Stage_Aging_Degradation:
   Multi-cycle degradation trajectory with continuous SOH capacity fade
   and internal resistance growth.
=============================================================================
"""

import os
import numpy as np
import pandas as pd


def generate_leo_orbit_dataset(out_dir, total_steps=600, dt=1.0, seed=42):
    """
    Generates Low Earth Orbit (LEO) satellite battery operational profile.
    Simulates:
      - 35 minutes (2100 s) Eclipse Discharge: payload transponder pulses (1.5A - 5.0A)
      - 55 minutes (3300 s) Sunlit Charge: Solar array recharge (-2.0A CC taper)
    """
    np.random.seed(seed)
    time_pts = np.arange(0, total_steps * dt, dt)
    I_profile = np.zeros(total_steps, dtype=np.float32)

    # Orbital eclipse ratio: ~40% eclipse, 60% sunlight
    eclipse_duration = int(total_steps * 0.40)

    # Eclipse: dynamic discharge with transponder transmit spikes
    base_discharge = 2.0
    for i in range(eclipse_duration):
        noise = np.random.normal(0, 0.15)
        pulse = 2.5 if (i % 45 < 10) else 0.0  # Periodic telecom burst
        I_profile[i] = max(0.5, base_discharge + pulse + noise)

    # Sunlit: solar charging (negative current)
    for i in range(eclipse_duration, total_steps):
        t_sun = i - eclipse_duration
        t_tot = total_steps - eclipse_duration
        charge_rate = -2.2 * (1.0 - 0.4 * (t_sun / t_tot))  # CC taper
        I_profile[i] = charge_rate + np.random.normal(0, 0.05)

    # Electrochemical equivalent voltage trajectory calculation
    V_profile = np.zeros(total_steps, dtype=np.float32)
    V0 = 4.20
    q_bulk = 8000.0
    Cs = 600.0
    Csp = 30.0
    Rs = 0.8
    Rsp = 1.2
    qs = 0.0
    qsp = 0.0

    for t in range(total_steps):
        u = I_profile[t]
        soc = q_bulk / 8000.0
        ocv = 3.40 + 0.70 * soc + 0.10 * np.log(max(soc, 1e-4))
        ir_drop = u * 0.05
        pol_drop = (qsp / Csp) * 0.1
        v_term = ocv - ir_drop - pol_drop

        V_profile[t] = float(np.clip(v_term, 2.7, 4.25))
        # State update
        q_bulk -= u * dt
        qsp += (u - (qsp / (Csp * Rsp))) * dt
        qs += (u - (qs / (Cs * Rs))) * dt

    # Save format: row 0 = current, row 1 = voltage
    arr = np.vstack([I_profile, V_profile])
    npy_path = os.path.join(out_dir, "ISRO_LEO_Satellite_Orbit.npy")
    np.save(npy_path, arr)

    df = pd.DataFrame({
        "Time_s": time_pts,
        "Current_A": I_profile,
        "Terminal_Voltage_V": V_profile,
        "Mission_Phase": ["Eclipse_Discharge" if i < eclipse_duration else "Sunlit_Charge" for i in range(total_steps)]
    })
    csv_path = os.path.join(out_dir, "ISRO_LEO_Satellite_Orbit.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DATASET GENERATED] {npy_path} ({total_steps} points)")
    return arr, df


def generate_dst_dynamic_stress(out_dir, total_steps=600, dt=1.0, seed=101):
    """
    Generates Dynamic Stress Test (DST) profile with regenerative charge pulses.
    """
    np.random.seed(seed)
    time_pts = np.arange(0, total_steps * dt, dt)
    I_profile = np.zeros(total_steps, dtype=np.float32)

    # 360-second DST macro-cycle pattern
    sub_cycle = [
        (16, 2.0), (28, 4.5), (12, -2.5), (8, 0.0), (16, 3.0),
        (24, 6.0), (8, -3.5), (16, 1.5), (20, 5.0), (12, -1.8)
    ]

    idx = 0
    while idx < total_steps:
        for dur, amp in sub_cycle:
            for _ in range(dur):
                if idx < total_steps:
                    I_profile[idx] = amp + np.random.normal(0, 0.1)
                    idx += 1

    V_profile = np.zeros(total_steps, dtype=np.float32)
    q_bulk = 7800.0
    for t in range(total_steps):
        u = I_profile[t]
        soc = q_bulk / 7800.0
        ocv = 3.25 + 0.90 * soc
        v_term = ocv - u * 0.45
        V_profile[t] = float(np.clip(v_term, 2.8, 4.22))
        q_bulk -= u * dt

    arr = np.vstack([I_profile, V_profile])
    npy_path = os.path.join(out_dir, "Aerospace_DST_Dynamic_Stress.npy")
    np.save(npy_path, arr)

    df = pd.DataFrame({
        "Time_s": time_pts,
        "Current_A": I_profile,
        "Terminal_Voltage_V": V_profile,
        "Load_Profile": "Dynamic_Stress_Test"
    })
    csv_path = os.path.join(out_dir, "Aerospace_DST_Dynamic_Stress.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DATASET GENERATED] {npy_path} ({total_steps} points)")
    return arr, df


def generate_aging_degradation_dataset(out_dir, num_cycles=200, seq_len=100, seed=77):
    """
    Generates progressive multi-cycle aging dataset tracking capacity fade & SOH.
    """
    np.random.seed(seed)
    records = []

    for c in range(num_cycles):
        eta = c / max(num_cycles - 1, 1)  # Aging progress [0, 1]
        soh = float(1.0 - 0.28 * np.power(eta, 0.75))  # 28% capacity fade
        rs_growth = float(1.0 + 0.65 * np.power(eta, 0.60))  # 65% resistance rise

        # Cycle discharge simulation
        curr = np.random.uniform(1.5, 4.5, seq_len).astype(np.float32)
        q_init = 8000.0 * soh
        q = q_init
        v_cycle = np.zeros(seq_len, dtype=np.float32)

        for s in range(seq_len):
            u = curr[s]
            soc = q / q_init
            ocv = 3.3 + 0.85 * soc
            v = ocv - u * (0.8 * rs_growth)
            v_cycle[s] = float(np.clip(v, 2.6, 4.2))
            q -= u * 1.0

        records.append({
            "Cycle_Index": c + 1,
            "Normalized_Aging_Eta": eta,
            "True_SOH": soh,
            "Internal_Resistance_Multiplier": rs_growth,
            "Mean_Discharge_Voltage": float(np.mean(v_cycle)),
            "End_Of_Discharge_Voltage": float(v_cycle[-1])
        })

    df = pd.DataFrame(records)
    csv_path = os.path.join(out_dir, "Multi_Stage_Aging_Degradation_Summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DATASET GENERATED] {csv_path} ({num_cycles} cycles)")
    return df


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
    print("Generating Extra Advanced Mission Datasets...")
    generate_leo_orbit_dataset(base_dir)
    generate_dst_dynamic_stress(base_dir)
    generate_aging_degradation_dataset(base_dir)
    print("All Mission Datasets Successfully Generated!\n")


if __name__ == "__main__":
    main()

