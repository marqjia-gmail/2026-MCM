# 2026 MCM Problem A — Paper Draft (Model → Solution → Analysis)

This draft is organized strictly in a progressive order (**model → solution → analysis**) and is written to be copied into the MCM/ICM paper. It intentionally excludes stand-alone sections such as assumptions, symbol lists, or broad application discussions.

---

# Summary

Smartphone battery life varies substantially across daily usage because the total drain is the aggregation of multiple component loads (display, CPU/GPU, radios, sensors, background services), while battery-side physics (SOC–voltage nonlinearity, aging-related capacity fade, and temperature effects) alters the effective energy available. We build a mechanism-driven, continuous-time SOC model supported by the provided datasets:

- **AndroWatts** smartphone component-power tests (1000 aggregated runs)
- **Mendeley** battery aging states (36 aging-state configurations)
- A stitched **master table** (36,000 combinations) that enables controlled “same workload, different SOH” comparison

For Question 1, we derive an explicit continuous-time ODE IVP from energy conservation using an aging-specific \(Q_{\mathrm{ref}}(SOH)\) and a data-fitted \(OCV(SOC)\) polynomial. Temperature is written explicitly via \(Q_{\mathrm{eff}}(T,SOH)=Q_{\mathrm{ref}}(SOH)f_T(T)\). To ensure physical consistency between phone-side aggregated power accounting and battery-terminal electrical power, we estimate a single **system-to-battery coupling factor** \(k_{\mathrm{sys\to bat}}\) from discharge-current proxies and OCV, and verify it via a train/test split.

Artifacts (figures/CSVs) are produced by `2026-A解题/Q1/Q1-solution/q1_soc_model.py`.

**Keywords:** SOC; OCV(SOC); continuous-time modeling; smartphone power decomposition; SOH

---

# 1 Introduction

Smartphone power drain is driven by multiple subsystems with large variability (screen brightness, CPU/GPU load, networking activity, GPS, and background services). Meanwhile, battery aging changes the effective charge capacity and the SOC–voltage relationship, making time-to-empty inconsistent across scenarios. The problem calls for a continuous-time model grounded in physical mechanisms.

---

# 2 Question 1 — Continuous-Time Mechanism Model

## 2.1 Model (How SOC evolves in continuous time)

### 2.1.1 Mapping smartphone loads to measurable power

Use the master table columns to compute system power \(P_{\mathrm{sys}}(t)\) (from `P_total_uW*1e-6`) and grouped component powers (CPU/GPU/Display/Net/GPS/Infra/Memory/Other). We assume additive superposition at the accounting level, and absorb residual interaction/overhead into an explicit remainder term (Other).

### 2.1.2 Battery-side energy with OCV(SOC) and aging

For each battery state, use:

- \(Q_{\mathrm{ref}}\) from `Q_eff_C`
- \(SOH\) from `SOH`
- \(OCV(z)\) polynomial from `ocv_c0..ocv_c5`

Define remaining energy:

\[
Q_{\mathrm{eff}}(T,SOH)=Q_{\mathrm{ref}}(SOH)\,f_T(T),\qquad
E(z)=Q_{\mathrm{eff}}(T,SOH)\int_0^{z} OCV(\xi)\,d\xi.
\]

### 2.1.3 System-to-battery coupling factor \(k_{\mathrm{sys\to bat}}\)

Introduce

\[
P_{\mathrm{bat}}(t)=k_{\mathrm{sys\to bat}}\,P_{\mathrm{sys}}(t).
\]

Estimate \(k_{\mathrm{sys\to bat}}\) using the physical proxy \(I_{\mathrm{obs}}\,OCV(z_0)\) and the system power proxy \(P_{\mathrm{sys}}\):

\[
k_i=\frac{I_{\mathrm{obs}}\,OCV(z_0)}{P_{\mathrm{sys}}},\qquad k_{\mathrm{sys\to bat}}=\mathrm{median}(k_i).
\]

### 2.1.4 Continuous-time SOC ODE

Energy conservation \(dE/dt=-P_{\mathrm{bat}}(t)\) yields

\[
\boxed{\frac{dz}{dt}=-\frac{P_{\mathrm{bat}}(t)}{Q_{\mathrm{eff}}(T,SOH)\,OCV(z(t))}},\qquad z(0)=z_0.
\]

## 2.2 Solution (How we compute SOC(t) from data)

### 2.2.1 Efficient data extraction

Filter the master table by a single `battery_state_id` (e.g., `D3_Cell01_new`) to obtain exactly one row per phone test (1000 tests), then apply random sampling for statistics and scenario construction.

### 2.2.2 Stable SOC propagation

Define \(F(z)=\int_0^z OCV(\xi)d\xi\). Under constant power segments:

\[
\frac{dF}{dt}=-\frac{P_{\mathrm{bat}}}{Q_{\mathrm{eff}}(T,SOH)}.
\]

Update \(F\) linearly and invert \(F\to z\) by bisection (monotone, stable). Build a mixed schedule by random selection within scenario candidate sets.

## 2.3 Analysis (What the Q1 model explains)

Use generated outputs to discuss:

- Aging effect via \(Q_{\mathrm{eff}}\) and \(OCV\) changes (new → old → eol)
- Driver attribution via component shares (CPU/GPU/Display vs networking vs infrastructure)
- Continuous-time mechanism consistency (ODE IVP from energy conservation; \(k_{\mathrm{sys\to bat}}\) as a physical accounting/efficiency coupling)
- Generalization check (train/test split error of \(k_{\mathrm{sys\to bat}}\))
- Temperature sensitivity (T-sweep under \(f_T\) to quantify TTE shifts)

Figures are produced under `2026-A解题/Q1/Q1-solution/figures`.

---

# 3 Question 2 — Time-to-Empty Prediction (planned)

## 3.1 Model

Use the Q1 SOC dynamics as the only state equation. Define scenario inputs by selecting or composing phone tests into piecewise constant segments.

## 3.2 Solution

Compute TTE as the first time SOC reaches the terminal condition (baseline SOC=0; optional cutoff-SOC convention).

## 3.3 Analysis

Quantify uncertainty by sampling workloads (within scenario sets) and battery states (36 configurations). Identify dominant drivers by marginal contributions.

---

# 4 Question 3 — Sensitivity and Robustness (planned)

## 4.1 Model parameters to perturb

- \(k_{\mathrm{sys\to bat}}\) within empirical percentile range
- terminal condition convention (SOC=0 vs cutoff)
- temperature correction factor range (if introduced)
- scenario composition/time allocation perturbations

## 4.2 Solution

Use local elasticities and Monte Carlo propagation to obtain TTE intervals.

## 4.3 Analysis

Explain which uncertainties dominate TTE variability and under what conditions predictions are least stable.

---

# 5 Question 4 — Recommendations (planned)

## 5.1 Model-based levers

Quantify \(\Delta TTE\) from reducing dominant power groups (brightness/display, CPU/GPU caps, network preference, background scheduling).

## 5.2 Analysis

Provide ranked recommendations with explicit tradeoffs (battery gain vs usability/latency/performance).
