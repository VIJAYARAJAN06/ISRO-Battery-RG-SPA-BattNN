# Battery Parameter Registry & Provenance
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 3 — 2-RC Battery Physics Engine Development  
**Document ID:** REG-ENG-STAGE3-PARAMS-V1  
**Status:** ACTIVE REGISTRY  

---

## 1. Registry Policy & Constraints

Every battery configuration used by the `BatteryPhysicsEngine` must be an explicit, immutable instance of `BatteryConfig` with recorded parameter provenance.

Universal hardcoding of single-cell parameters is strictly prohibited. Every entry records:
- Cell Identifier (`cell_id`)
- Nominal Capacity in Coulombs ($C = \text{Ah} \times 3600$) and Ah
- Ohmic Resistance ($R_0$ in $\Omega$)
- Fast Polarization Parameters ($R_1$ in $\Omega$, $C_1$ in $\text{F}$, $\tau_1 = R_1 C_1$ in $\text{s}$)
- Slow Diffusion Parameters ($R_2$ in $\Omega$, $C_2$ in $\text{F}$, $\tau_2 = R_2 C_2$ in $\text{s}$)
- Operational Voltage Boundaries ($V_{\text{upper}}, V_{\text{lower}}$)
- Provenance Classification (Empirical, Synthetic, or Simulation Baseline)

---

## 2. Active Cell Configurations

### 2.1 CELL_BASEPAPER_01 (Laboratory Baseline)
- **Cell ID**: `CELL_BASEPAPER_01`
- **Application**: Reference baseline validation against literature benchmark.
- **Nominal Capacity**: $2.0\text{ Ah}$ ($7,200\text{ Coulombs}$)
- **Internal Resistances**:
  - Ohmic Resistance $R_0$: $0.035\text{ }\Omega$ ($35\text{ m}\Omega$)
  - Fast Polarization $R_1$: $0.015\text{ }\Omega$ ($15\text{ m}\Omega$)
  - Slow Diffusion $R_2$: $0.025\text{ }\Omega$ ($25\text{ m}\Omega$)
- **Internal Capacitances**:
  - Fast Double-Layer $C_1$: $120.0\text{ F}$ ($\tau_1 = 1.80\text{ s}$)
  - Slow Concentration $C_2$: $1500.0\text{ F}$ ($\tau_2 = 37.50\text{ s}$)
- **Voltage Thresholds**: $V_{\text{upper}} = 4.20\text{ V}$, $V_{\text{lower}} = 2.80\text{ V}$
- **Initial SOC**: $1.00$ ($100\%$)
- **Provenance**: `STAGE3_PHYSICS_BASELINE_ESTIMATE` (Synthetic equivalent for academic lab profile).

### 2.2 CELL_ISRO_LEO_01 (Satellite LEO Orbit Payload)
- **Cell ID**: `CELL_ISRO_LEO_01`
- **Application**: Low Earth Orbit (LEO) 90-minute satellite power cycling (Sunlit charge / Eclipse discharge).
- **Nominal Capacity**: $3.2\text{ Ah}$ ($11,520\text{ Coulombs}$)
- **Internal Resistances**:
  - Ohmic Resistance $R_0$: $0.028\text{ }\Omega$ ($28\text{ m}\Omega$)
  - Fast Polarization $R_1$: $0.012\text{ }\Omega$ ($12\text{ m}\Omega$)
  - Slow Diffusion $R_2$: $0.020\text{ }\Omega$ ($20\text{ m}\Omega$)
- **Internal Capacitances**:
  - Fast Double-Layer $C_1$: $150.0\text{ F}$ ($\tau_1 = 1.80\text{ s}$)
  - Slow Concentration $C_2$: $1800.0\text{ F}$ ($\tau_2 = 36.00\text{ s}$)
- **Voltage Thresholds**: $V_{\text{upper}} = 4.20\text{ V}$, $V_{\text{lower}} = 2.80\text{ V}$
- **Initial SOC**: $0.95$ ($95\%$)
- **Provenance**: `STAGE3_PHYSICS_BASELINE_ESTIMATE` (Synthetic aerospace orbital profile).

### 2.3 CELL_AERO_DST_01 (Dynamic Stress Profile)
- **Cell ID**: `CELL_AERO_DST_01`
- **Application**: High-dynamic pulsed load testing (Dynamic Stress Test).
- **Nominal Capacity**: $2.5\text{ Ah}$ ($9,000\text{ Coulombs}$)
- **Internal Resistances**:
  - Ohmic Resistance $R_0$: $0.030\text{ }\Omega$ ($30\text{ m}\Omega$)
  - Fast Polarization $R_1$: $0.018\text{ }\Omega$ ($18\text{ m}\Omega$)
  - Slow Diffusion $R_2$: $0.032\text{ }\Omega$ ($32\text{ m}\Omega$)
- **Internal Capacitances**:
  - Fast Double-Layer $C_1$: $100.0\text{ F}$ ($\tau_1 = 1.80\text{ s}$)
  - Slow Concentration $C_2$: $1200.0\text{ F}$ ($\tau_2 = 38.40\text{ s}$)
- **Voltage Thresholds**: $V_{\text{upper}} = 4.20\text{ V}$, $V_{\text{lower}} = 2.80\text{ V}$
- **Initial SOC**: $0.90$ ($90\%$)
- **Provenance**: `STAGE3_PHYSICS_BASELINE_ESTIMATE` (Synthetic dynamic stress profile).

---

## 3. Configuration Comparison Matrix

| Parameter | Unit | `CELL_BASEPAPER_01` | `CELL_ISRO_LEO_01` | `CELL_AERO_DST_01` |
| :--- | :--- | :--- | :--- | :--- |
| **Capacity** | Ah (C) | 2.0 (7200 C) | 3.2 (11520 C) | 2.5 (9000 C) |
| **Ohmic $R_0$** | $\Omega$ | 0.035 | 0.028 | 0.030 |
| **Fast $R_1$** | $\Omega$ | 0.015 | 0.012 | 0.018 |
| **Fast $C_1$** | F | 120.0 | 150.0 | 100.0 |
| **Time Constant $\tau_1$** | s | 1.80 s | 1.80 s | 1.80 s |
| **Slow $R_2$** | $\Omega$ | 0.025 | 0.020 | 0.032 |
| **Slow $C_2$** | F | 1500.0 | 1800.0 | 1200.0 |
| **Time Constant $\tau_2$** | s | 37.50 s | 36.00 s | 38.40 s |
| **Ratio $\tau_2 / \tau_1$** | - | 20.83 | 20.00 | 21.33 |
| **Initial SOC** | - | 1.00 | 0.95 | 0.90 |
| **Provenance** | string | SYNTHETIC_BASELINE | SYNTHETIC_BASELINE | SYNTHETIC_BASELINE |

---

## 4. Parameter Identifiability Warning

> [!IMPORTANT]
> The above baseline parameter sets serve as the nominal equivalent-circuit prior $\theta_0$. In Stage 4 and Stage 5, the residual-guided sparse adaptation (RG-SPA) algorithm will adapt these physical parameters to target batteries while preserving thermodynamic constraints.

