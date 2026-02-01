r"""q1_soc_model.py

MCM 2026 Problem A - Question 1
Continuous-time mechanism model for smartphone SOC(t) using the provided
master table (AndroWatts phone power tests x Mendeley battery states).

Key design goals
----------------
1) FAST: finish in < 15 minutes (typically < 2 minutes).
2) REPRODUCIBLE: random sampling uses a fixed seed.
3) MECHANISM-DRIVEN: explicit continuous-time ODE derived from energy conservation.
4) DATA-MAPPED: every model term maps to a column in the provided CSV tables.

Model (Q1)
----------
Battery-side energy with OCV(SOC):
    E(z) = Q_eff(T,SOH) * \int_0^z OCV(xi) dxi
Energy conservation:
    dE/dt = -P_bat(t)
Chain rule gives an explicit ODE IVP:
    dz/dt = - P_bat(t) / (Q_eff(T,SOH) * OCV(z(t)))
    z(0)  = z0

Where:
- Q_eff_C is from MCM2026_battery_state_table.csv (aging/SOH-aware) and we expose
  an explicit temperature scaling Q_eff(T,SOH)=Q_eff_C * f_T(T).
  Default in Q1: f_T(T)=1 (no explicit correction), but the function is coded.
- OCV(SOC) is a 5th-order polynomial (coefficients ocv_c0..ocv_c5).

System-to-battery power coupling factor k_sys2bat
-------------------------------------------------
The master table provides P_total_uW, a system-level aggregated power proxy.
We define
    P_sys(t) = P_total_uW * 1e-6   [W]
    P_bat(t) = k_sys2bat * P_sys(t)

k_sys2bat absorbs (i) unit/aggregation conventions, (ii) power-path efficiency
(PMIC, conversion losses), and (iii) residual coupling between system accounting
and battery-terminal electrical power.

We estimate per-test
    k_i = (I_obs_A * OCV(soc0)) / P_sys
and use median(k_i) as k_sys2bat; we also run a 70/30 cross-validation split to
verify the factor generalizes beyond the data used to estimate it.

Important clarifications
------------------------
- I_obs_A is a discharge-current *proxy* from AndroWatts (aggregated over the
  phone-test window). We interpret it as a mean-current scale, so k_i is an
  effective *average* coupling factor (not an instantaneous one).
- The SOC solver inverts F(z)=∫OCV by bisection. This requires F to be
  strictly increasing, i.e. OCV(z)>0 on [0,1]. We verify OCV positivity on a
  dense grid and also report any small OCV monotonicity violations as a
  plausibility check (not required for inversion correctness).

Outputs
-------
- data/*.csv: k_sys2bat stats + CV, scenario selection, SOC(t) time series
- figures/*.png: k_sys2bat histogram + CV, OCV curves by aging, power share, SOC trajectories

"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.figure import Figure


# -----------------------------
# Utilities
# -----------------------------


def safe_float(x: object, default: float = 0.0) -> float:
    """Convert value to float safely (empty/NaN/None -> default)."""
    if x is None:
        return default
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return default
    try:
        return float(s)
    except Exception:
        return default


def percentile(x: np.ndarray, p: float) -> float:
    """Percentile with numpy, but tolerant of empty arrays."""
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, p))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clamp(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))


def configure_matplotlib() -> None:
    """Set a clean, publication-friendly style.

    Q1 figures are required to use Times New Roman, and axis labels must be bold.
    """

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.labelsize": 11,
            "axes.titlesize": 13,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            # Font
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            # Make mathtext look like Times New Roman
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
        }
    )


def maybe_show(fig: Figure) -> None:
    """Show figure if the backend is interactive; always safe in headless runs."""
    backend = matplotlib.get_backend().lower()
    if "agg" in backend:
        print(f"[matplotlib] Backend '{matplotlib.get_backend()}' is non-interactive; skip plt.show().")
        return
    try:
        fig.show()
        plt.show(block=False)
        plt.pause(0.3)
    except Exception as e:
        print(f"[matplotlib] Could not display figure ({type(e).__name__}); figures are saved on disk.")


# -----------------------------
# Data structures
# -----------------------------


@dataclass(frozen=True)
class BatteryState:
    battery_state_id: str
    battery_dataset: int
    battery_cell: str
    battery_state_label: str
    Q_eff_C: float
    SOH: float
    ocv_coeffs: Tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class PhoneTest:
    phone_test_id: int

    # device/battery starting state
    soc0: float
    temp_c: float
    I_obs_A: float

    # total power proxy
    P_total_uW: float

    # key feature columns for scenario selection and contribution analysis
    Brightness: float
    TOTAL_DATA_WIFI_BYTES: float

    # component power columns (uW, consistent with P_total_uW column convention)
    CPU_BIG_ENERGY_UW: float
    CPU_MID_ENERGY_UW: float
    CPU_LITTLE_ENERGY_UW: float
    GPU_ENERGY_UW: float
    GPU3D_ENERGY_UW: float
    Display_ENERGY_UW: float
    L22M_DISP_ENERGY_UW: float
    WLANBT_ENERGY_UW: float
    CELLULAR_ENERGY_UW: float
    CELLULAR_ENERGY_UW_1: float
    GPS_ENERGY_UW: float
    Memory_ENERGY_UW: float
    Memory_ENERGY_UW_1: float
    INFRASTRUCTURE_ENERGY_UW: float
    INFRASTRUCTURE_ENERGY_UW_1: float
    UFS_Disk_ENERGY_UW: float
    Sensor_ENERGY_UW: float
    Camera_ENERGY_UW: float
    TPU_ENERGY_UW: float


# -----------------------------
# Battery OCV helpers
# -----------------------------


def ocv_poly(z: float, c: Tuple[float, float, float, float, float, float]) -> float:
    """Evaluate OCV(z) polynomial at z in [0,1]."""
    z = float(np.clip(z, 0.0, 1.0))
    c0, c1, c2, c3, c4, c5 = c
    return c0 + c1 * z + c2 * z**2 + c3 * z**3 + c4 * z**4 + c5 * z**5


def int_ocv_poly(z: float, c: Tuple[float, float, float, float, float, float]) -> float:
    """Compute F(z)=∫_0^z OCV(ξ)dξ for the 5th-order polynomial."""
    z = float(np.clip(z, 0.0, 1.0))
    c0, c1, c2, c3, c4, c5 = c
    return (
        c0 * z
        + c1 * z**2 / 2.0
        + c2 * z**3 / 3.0
        + c3 * z**4 / 4.0
        + c4 * z**5 / 5.0
        + c5 * z**6 / 6.0
    )


def invert_F(target_F: float, c: Tuple[float, float, float, float, float, float], z_hi: float) -> float:
    """Solve for z in [0, z_hi] such that F(z)=target_F using bisection.

    Why bisection?
    - F'(z)=OCV(z). If OCV(z)>0 on [0,1], then F is strictly increasing and invertible.
      (We verify OCV positivity on a dense grid; OCV itself need not be monotone.)
    - Bisection is robust and fast enough for minute-level simulation.
    """
    if target_F <= 0.0:
        return 0.0
    z_lo = 0.0
    z_hi = float(np.clip(z_hi, 0.0, 1.0))
    F_hi = int_ocv_poly(z_hi, c)
    if target_F >= F_hi:
        return z_hi
    # 40 iterations -> ~1e-12 relative in [0,1]
    for _ in range(40):
        z_mid = 0.5 * (z_lo + z_hi)
        F_mid = int_ocv_poly(z_mid, c)
        if F_mid < target_F:
            z_lo = z_mid
        else:
            z_hi = z_mid
    return 0.5 * (z_lo + z_hi)


def analyze_ocv_monotonicity(
    states: Dict[str, BatteryState],
    *,
    z_grid: np.ndarray,
    tol_V: float = 1e-6,
) -> Tuple[List[dict], dict]:
    """Check basic physical plausibility of OCV(z) polynomials.

    We report two properties:
    1) Positivity: OCV(z) > 0 for z in [0,1]. This is sufficient to guarantee
       F(z)=∫_0^z OCV is strictly increasing (needed by bisection inversion).
    2) Monotonicity (optional plausibility check): OCV(z) should be non-decreasing
       with SOC for typical Li-ion cells. Polynomial fits may show tiny local
       violations; we quantify their magnitude.

    tol_V is the tolerance for declaring a non-monotone step (to ignore numerical
    noise)."""

    rows: List[dict] = []
    for st in states.values():
        V = np.array([ocv_poly(float(z), st.ocv_coeffs) for z in z_grid], dtype=float)
        dV = np.diff(V)

        min_v = float(np.min(V)) if V.size else float("nan")
        max_v = float(np.max(V)) if V.size else float("nan")
        min_dv = float(np.min(dV)) if dV.size else float("nan")

        viol = dV < -float(tol_V)
        n_viol = int(np.sum(viol)) if dV.size else 0
        total_drop_V = float(np.sum(-dV[viol])) if np.any(viol) else 0.0
        max_drop_V = float(-np.min(dV)) if (dV.size and np.min(dV) < 0.0) else 0.0

        rows.append(
            {
                "battery_state_id": st.battery_state_id,
                "battery_state_label": st.battery_state_label,
                "battery_dataset": int(st.battery_dataset),
                "battery_cell": st.battery_cell,
                "SOH": float(st.SOH),
                "min_ocv_V": min_v,
                "max_ocv_V": max_v,
                "min_step_dV_mV": 1e3 * min_dv,
                "n_monotone_viol": n_viol,
                "max_drop_mV": 1e3 * max_drop_V,
                "total_drop_mV": 1e3 * total_drop_V,
                "ocv_positive": bool(np.isfinite(min_v) and min_v > 0.0),
                "ocv_monotone_nondec": bool(n_viol == 0),
            }
        )

    # Summary
    pos_flags = [r["ocv_positive"] for r in rows]
    mono_flags = [r["ocv_monotone_nondec"] for r in rows]
    worst = max(rows, key=lambda r: float(r["total_drop_mV"])) if rows else None

    summary = {
        "n_states": int(len(rows)),
        "n_positive": int(sum(bool(x) for x in pos_flags)),
        "n_monotone": int(sum(bool(x) for x in mono_flags)),
        "global_min_ocv_V": float(min((r["min_ocv_V"] for r in rows), default=float("nan"))),
        "global_min_step_dV_mV": float(min((r["min_step_dV_mV"] for r in rows), default=float("nan"))),
        "worst_state_id": worst["battery_state_id"] if worst else "",
        "worst_total_drop_mV": float(worst["total_drop_mV"]) if worst else float("nan"),
        "worst_max_drop_mV": float(worst["max_drop_mV"]) if worst else float("nan"),
    }
    return rows, summary


def plot_ocv_monotonicity_report(
    report_rows: List[dict],
    states: Dict[str, BatteryState],
    *,
    z_grid: np.ndarray,
    out_path: Path,
) -> None:
    """Plot monotonicity diagnostics + worst-case curve."""
    if not report_rows:
        return

    # Histogram of min step dV across states
    min_steps = np.array([safe_float(r.get("min_step_dV_mV"), float("nan")) for r in report_rows], dtype=float)
    min_steps = min_steps[np.isfinite(min_steps)]

    # Pick worst state by total_drop_mV
    worst = max(report_rows, key=lambda r: safe_float(r.get("total_drop_mV"), 0.0))
    worst_id = str(worst.get("battery_state_id", ""))
    st = states.get(worst_id)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"width_ratios": [1.0, 1.2]})

    ax0.hist(min_steps, bins=24, color="#2A6F97", alpha=0.85, edgecolor="white")
    ax0.axvline(0.0, color="#333333", linewidth=1.2)
    ax0.set_title("OCV Monotonicity Check (All Battery States)\nmin(ΔOCV) near/below 0 indicates local non-monotonicity")
    ax0.set_xlabel("min step ΔOCV (mV) on grid")
    ax0.set_ylabel("Count (battery states)")

    if st is None:
        ax1.text(0.5, 0.5, "Worst state not found", ha="center", va="center")
    else:
        V = np.array([ocv_poly(float(z), st.ocv_coeffs) for z in z_grid], dtype=float)
        V_mono = np.maximum.accumulate(V)
        ax1.plot(z_grid, V, color="#F77F00", linewidth=2.2, label="OCV polynomial")
        ax1.plot(z_grid, V_mono, color="#2A6F97", linewidth=2.0, linestyle="--", label="Monotone envelope")
        ax1.fill_between(z_grid, V, V_mono, where=(V_mono > V), color="#2A6F97", alpha=0.15)
        ax1.set_title(
            "Worst-case (by total drop)\n"
            f"{worst_id}: total drop≈{safe_float(worst.get('total_drop_mV'), 0.0):.2f} mV"
        )
        ax1.set_xlabel("SOC z")
        ax1.set_ylabel("OCV (V)")
        ax1.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


# -----------------------------
# Data loading
# -----------------------------


def load_battery_states(path: Path) -> Dict[str, BatteryState]:
    """Load 36 battery states."""
    states: Dict[str, BatteryState] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row["battery_state_id"].strip()
            states[sid] = BatteryState(
                battery_state_id=sid,
                battery_dataset=int(row["battery_dataset"]),
                battery_cell=row["battery_cell"].strip(),
                battery_state_label=row["battery_state_label"].strip(),
                Q_eff_C=safe_float(row["Q_eff_C"]),
                SOH=safe_float(row["SOH"]),
                ocv_coeffs=(
                    safe_float(row["ocv_c0"]),
                    safe_float(row["ocv_c1"]),
                    safe_float(row["ocv_c2"]),
                    safe_float(row["ocv_c3"]),
                    safe_float(row["ocv_c4"]),
                    safe_float(row["ocv_c5"]),
                ),
            )
    return states


def load_variable_dictionary(path: Path, max_rows: int = 30) -> List[dict]:
    """Load the first few rows of the variable dictionary for logging."""
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            rows.append(row)
    return rows


def extract_phone_tests_for_state(master_path: Path, ref_state_id: str) -> Dict[int, PhoneTest]:
    """Extract exactly one row per phone_test_id by filtering on ref_state_id.

    The master table is a Cartesian product (phone tests × battery states).
    Filtering on one battery_state_id yields one record per phone_test_id,
    i.e. exactly 1000 rows, without reading/picking a biased head/tail subset.
    """
    needed = {
        "phone_test_id",
        "battery_state_id",
        "soc0",
        "temp_c",
        "I_obs_A",
        "P_total_uW",
        "Brightness",
        "TOTAL_DATA_WIFI_BYTES",
        "CPU_BIG_ENERGY_UW",
        "CPU_MID_ENERGY_UW",
        "CPU_LITTLE_ENERGY_UW",
        "GPU_ENERGY_UW",
        "GPU3D_ENERGY_UW",
        "Display_ENERGY_UW",
        "L22M_DISP_ENERGY_UW",
        "WLANBT_ENERGY_UW",
        "CELLULAR_ENERGY_UW",
        "CELLULAR_ENERGY_UW.1",
        "GPS_ENERGY_UW",
        "Memory_ENERGY_UW",
        "Memory_ENERGY_UW.1",
        "INFRASTRUCTURE_ENERGY_UW",
        "INFRASTRUCTURE_ENERGY_UW.1",
        "UFS(Disk)_ENERGY_UW",
        "Sensor_ENERGY_UW",
        "Camera_ENERGY_UW",
        "TPU_ENERGY_UW",
    }

    out: Dict[int, PhoneTest] = {}
    with master_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in needed if c not in fieldnames]
        if missing:
            raise RuntimeError(f"Missing required columns in master table: {missing}")

        for row in reader:
            if row["battery_state_id"].strip() != ref_state_id:
                continue
            pid = int(row["phone_test_id"])
            if pid in out:
                continue
            out[pid] = PhoneTest(
                phone_test_id=pid,
                soc0=float(np.clip(safe_float(row["soc0"], 1.0), 0.0, 1.0)),
                temp_c=safe_float(row["temp_c"]),
                I_obs_A=safe_float(row["I_obs_A"]),
                P_total_uW=safe_float(row["P_total_uW"]),
                Brightness=safe_float(row["Brightness"]),
                TOTAL_DATA_WIFI_BYTES=safe_float(row["TOTAL_DATA_WIFI_BYTES"]),
                CPU_BIG_ENERGY_UW=safe_float(row["CPU_BIG_ENERGY_UW"]),
                CPU_MID_ENERGY_UW=safe_float(row["CPU_MID_ENERGY_UW"]),
                CPU_LITTLE_ENERGY_UW=safe_float(row["CPU_LITTLE_ENERGY_UW"]),
                GPU_ENERGY_UW=safe_float(row["GPU_ENERGY_UW"]),
                GPU3D_ENERGY_UW=safe_float(row["GPU3D_ENERGY_UW"]),
                Display_ENERGY_UW=safe_float(row["Display_ENERGY_UW"]),
                L22M_DISP_ENERGY_UW=safe_float(row["L22M_DISP_ENERGY_UW"]),
                WLANBT_ENERGY_UW=safe_float(row["WLANBT_ENERGY_UW"]),
                CELLULAR_ENERGY_UW=safe_float(row["CELLULAR_ENERGY_UW"]),
                CELLULAR_ENERGY_UW_1=safe_float(row["CELLULAR_ENERGY_UW.1"]),
                GPS_ENERGY_UW=safe_float(row["GPS_ENERGY_UW"]),
                Memory_ENERGY_UW=safe_float(row["Memory_ENERGY_UW"]),
                Memory_ENERGY_UW_1=safe_float(row["Memory_ENERGY_UW.1"]),
                INFRASTRUCTURE_ENERGY_UW=safe_float(row["INFRASTRUCTURE_ENERGY_UW"]),
                INFRASTRUCTURE_ENERGY_UW_1=safe_float(row["INFRASTRUCTURE_ENERGY_UW.1"]),
                UFS_Disk_ENERGY_UW=safe_float(row["UFS(Disk)_ENERGY_UW"]),
                Sensor_ENERGY_UW=safe_float(row["Sensor_ENERGY_UW"]),
                Camera_ENERGY_UW=safe_float(row["Camera_ENERGY_UW"]),
                TPU_ENERGY_UW=safe_float(row["TPU_ENERGY_UW"]),
            )
            # We expect exactly 1000 unique phone tests.
            if len(out) >= 1000:
                break
    if len(out) != 1000:
        print(f"[warn] Expected 1000 phone tests for state {ref_state_id}, got {len(out)}")
    return out


# -----------------------------
# Derived features
# -----------------------------


def component_groups_uW(pt: PhoneTest) -> Dict[str, float]:
    """Group component powers (uW) for attribution."""
    cpu = pt.CPU_BIG_ENERGY_UW + pt.CPU_MID_ENERGY_UW + pt.CPU_LITTLE_ENERGY_UW
    gpu = pt.GPU_ENERGY_UW + pt.GPU3D_ENERGY_UW
    disp = pt.Display_ENERGY_UW + pt.L22M_DISP_ENERGY_UW
    cellular = pt.CELLULAR_ENERGY_UW + pt.CELLULAR_ENERGY_UW_1
    wifi = pt.WLANBT_ENERGY_UW
    gps = pt.GPS_ENERGY_UW
    mem = pt.Memory_ENERGY_UW + pt.Memory_ENERGY_UW_1
    infra = pt.INFRASTRUCTURE_ENERGY_UW + pt.INFRASTRUCTURE_ENERGY_UW_1
    storage = pt.UFS_Disk_ENERGY_UW
    sensors = pt.Sensor_ENERGY_UW
    camera = pt.Camera_ENERGY_UW
    tpu = pt.TPU_ENERGY_UW

    known_sum = cpu + gpu + disp + cellular + wifi + gps + mem + infra + storage + sensors + camera + tpu
    other = max(0.0, pt.P_total_uW - known_sum)

    return {
        "CPU": cpu,
        "GPU": gpu,
        "Display": disp,
        "WiFi/BT": wifi,
        "Cellular": cellular,
        "GPS": gps,
        "Infrastructure": infra,
        "Memory": mem,
        "Storage": storage,
        "Sensors": sensors,
        "Camera": camera,
        "TPU": tpu,
        "Other": other,
    }


def P_sys_W(pt: PhoneTest) -> float:
    """System power proxy in Watts (table is in micro-W convention)."""
    return float(pt.P_total_uW) * 1e-6


def temperature_factor(
    temp_c: float,
    *,
    model: str = "none",
    T_ref_c: float = 25.0,
    alpha_per_c: float = 0.004,
    clip: Tuple[float, float] = (0.85, 1.15),
) -> float:
    """f_T(T) for Q_eff(T,SOH)=Q_ref(SOH)*f_T(T).

    model:
    - "none": f_T(T)=1
    - "linear": f_T(T)=1+alpha*(T-T_ref)

    The clip is a safety guardrail to prevent unreasonable extrapolation.
    """
    if model == "none":
        return 1.0
    if model != "linear":
        raise ValueError(f"Unknown temp model: {model}")

    if not np.isfinite(temp_c):
        return 1.0
    f = 1.0 + float(alpha_per_c) * (float(temp_c) - float(T_ref_c))
    return clamp(f, float(clip[0]), float(clip[1]))


# -----------------------------
# k_sys2bat estimation + CV
# -----------------------------


def summarize_scalar(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)) if x.size else float("nan"),
        "std": float(np.std(x)) if x.size else float("nan"),
        "p10": percentile(x, 10),
        "p50": percentile(x, 50),
        "p90": percentile(x, 90),
        "min": float(np.min(x)) if x.size else float("nan"),
        "max": float(np.max(x)) if x.size else float("nan"),
    }


def compute_k_sys2bat_rows(
    phone_tests: Dict[int, PhoneTest],
    ref_battery_state: BatteryState,
) -> List[dict]:
    """Compute per-test k_i and proxy powers.

    P_sys = P_total_uW * 1e-6.
    P_proxy ~= I_obs * OCV(soc0).
    Note: I_obs_A is an aggregated discharge-current proxy from AndroWatts.
    We interpret it as a test-window mean current scale (not an instantaneous
    point current), so k_i is an *effective average* system-to-battery coupling.
    k_i = P_proxy / P_sys.
    """
    rows: List[dict] = []
    for pid, pt in phone_tests.items():
        Psys = P_sys_W(pt)
        I = float(pt.I_obs_A)
        if Psys <= 0.0 or I <= 0.0:
            continue
        voc = ocv_poly(pt.soc0, ref_battery_state.ocv_coeffs)
        if not np.isfinite(voc) or voc <= 0.0:
            continue
        Pproxy = I * voc
        if not np.isfinite(Pproxy) or Pproxy <= 0.0:
            continue
        k_i = Pproxy / Psys
        if not np.isfinite(k_i) or k_i <= 0.0:
            continue
        rows.append(
            {
                "phone_test_id": int(pid),
                "soc0": float(pt.soc0),
                "temp_c": float(pt.temp_c),
                "I_obs_A": float(pt.I_obs_A),
                "P_sys_W": float(Psys),
                "OCV_at_soc0_V": float(voc),
                "P_proxy_W": float(Pproxy),
                "k_sys2bat_i": float(k_i),
            }
        )
    return rows


def split_train_test(ids: np.ndarray, rng: np.random.Generator, train_frac: float) -> Tuple[set, set]:
    ids = np.asarray(ids, dtype=int)
    if ids.size == 0:
        return set(), set()
    train_frac = clamp(float(train_frac), 0.05, 0.95)
    perm = rng.permutation(ids)
    n_train = int(round(train_frac * perm.size))
    n_train = int(clamp(n_train, 1, perm.size - 1))
    train = set(int(x) for x in perm[:n_train])
    test = set(int(x) for x in perm[n_train:])
    return train, test


def error_metrics(rel_err: np.ndarray) -> dict:
    rel_err = np.asarray(rel_err, dtype=float)
    rel_err = rel_err[np.isfinite(rel_err)]
    if rel_err.size == 0:
        return {"n": 0, "mre": float("nan"), "mare": float("nan"), "medre": float("nan"), "medare": float("nan"), "p10": float("nan"), "p90": float("nan")}
    abs_err = np.abs(rel_err)
    return {
        "n": int(rel_err.size),
        "mre": float(np.mean(rel_err)),
        "mare": float(np.mean(abs_err)),
        "medre": float(np.median(rel_err)),
        "medare": float(np.median(abs_err)),
        "p10": float(np.percentile(rel_err, 10)),
        "p90": float(np.percentile(rel_err, 90)),
    }


def cross_validate_k_sys2bat(
    rows: List[dict],
    *,
    seed: int,
    train_frac: float = 0.7,
) -> Tuple[float, dict, dict, List[dict]]:
    """Train/test split: fit k on train, evaluate on test.

    Relative error is computed against the proxy power P_proxy:
        rel_err = (k_fit * P_sys - P_proxy) / P_proxy
    """
    rng = np.random.default_rng(int(seed))
    ids = np.array([r["phone_test_id"] for r in rows], dtype=int)
    train_ids, test_ids = split_train_test(ids, rng, train_frac)

    k_train = np.array([r["k_sys2bat_i"] for r in rows if r["phone_test_id"] in train_ids], dtype=float)
    k_fit = float(np.median(k_train)) if k_train.size else float("nan")

    out_rows: List[dict] = []
    rel_train = []
    rel_test = []
    for r in rows:
        pid = int(r["phone_test_id"])
        split = "train" if pid in train_ids else "test"
        Psys = float(r["P_sys_W"])
        Pproxy = float(r["P_proxy_W"])
        Ppred = float(k_fit) * Psys if np.isfinite(k_fit) else float("nan")
        rel = (Ppred - Pproxy) / Pproxy if Pproxy > 0 and np.isfinite(Ppred) else float("nan")
        rr = dict(r)
        rr.update({"split": split, "k_sys2bat_fit": float(k_fit), "P_pred_W": float(Ppred), "rel_err": float(rel)})
        out_rows.append(rr)
        if split == "train":
            rel_train.append(rel)
        else:
            rel_test.append(rel)

    train_metrics = error_metrics(np.array(rel_train, dtype=float))
    test_metrics = error_metrics(np.array(rel_test, dtype=float))
    return k_fit, train_metrics, test_metrics, out_rows


# -----------------------------
# Scenario selection (random within rule-based candidate sets)
# -----------------------------


def select_scenarios(
    phone_tests: Dict[int, PhoneTest],
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Pick representative phone tests for typical scenarios.

    Important: we avoid picking deterministic extremes by sampling randomly
    from candidate sets.
    """
    pids = np.array(list(phone_tests.keys()), dtype=int)
    P = np.array([phone_tests[i].P_total_uW for i in pids], dtype=float)
    B = np.array([phone_tests[i].Brightness for i in pids], dtype=float)
    WIFI_BYTES = np.array([phone_tests[i].TOTAL_DATA_WIFI_BYTES for i in pids], dtype=float)

    CPU = np.array(
        [
            phone_tests[i].CPU_BIG_ENERGY_UW
            + phone_tests[i].CPU_MID_ENERGY_UW
            + phone_tests[i].CPU_LITTLE_ENERGY_UW
            for i in pids
        ],
        dtype=float,
    )
    GPU = np.array([phone_tests[i].GPU_ENERGY_UW + phone_tests[i].GPU3D_ENERGY_UW for i in pids], dtype=float)
    GPS = np.array([phone_tests[i].GPS_ENERGY_UW for i in pids], dtype=float)
    DISP = np.array([phone_tests[i].Display_ENERGY_UW + phone_tests[i].L22M_DISP_ENERGY_UW for i in pids], dtype=float)
    WIFI_PWR = np.array([phone_tests[i].WLANBT_ENERGY_UW for i in pids], dtype=float)
    CELL_PWR = np.array(
        [phone_tests[i].CELLULAR_ENERGY_UW + phone_tests[i].CELLULAR_ENERGY_UW_1 for i in pids],
        dtype=float,
    )

    def pick_from_mask(mask: np.ndarray, fallback_metric: np.ndarray, top_k: int = 80) -> int:
        idx = np.where(mask)[0]
        if idx.size == 0:
            # fallback: pick randomly from top_k (or bottom_k) by metric
            order = np.argsort(fallback_metric)
            # if metric is "bad" (higher means more), caller can pass -metric
            cand = order[: min(top_k, order.size)]
            return int(rng.choice(pids[cand]))
        return int(rng.choice(pids[idx]))

    # Percentile thresholds
    p20 = np.percentile(P, 20)
    p40 = np.percentile(P, 40)
    p60 = np.percentile(P, 60)
    p80 = np.percentile(P, 80)
    p90 = np.percentile(P, 90)
    w80 = np.percentile(WIFI_BYTES, 80)
    gps80 = np.percentile(GPS, 80)
    disp60 = np.percentile(DISP, 60)

    scenarios: Dict[str, int] = {}

    # Standby: low brightness + low total power
    mask = (B <= 10) & (P <= p20)
    scenarios["standby"] = pick_from_mask(mask, P)  # smallest P fallback

    # Browsing: moderate brightness + moderate power + some Wi-Fi traffic
    mask = (B >= 20) & (B <= 70) & (P >= p40) & (P <= p60) & (WIFI_BYTES >= np.median(WIFI_BYTES))
    scenarios["browsing"] = pick_from_mask(mask, P)

    # Video: high Wi-Fi bytes + display not low + power moderately high
    mask = (WIFI_BYTES >= w80) & (DISP >= disp60) & (P >= p60) & (P <= p90)
    scenarios["video"] = pick_from_mask(mask, -WIFI_BYTES)  # fallback: largest WIFI_BYTES

    # Gaming: high CPU+GPU and high total power
    mask = (CPU + GPU >= np.percentile(CPU + GPU, 90)) & (P >= p80)
    scenarios["gaming"] = pick_from_mask(mask, -(CPU + GPU))

    # Navigation: GPS power high; if GPS mostly zeros, fallback to highest GPS
    mask = (GPS >= gps80) & (B >= 40)
    scenarios["navigation"] = pick_from_mask(mask, -GPS)

    return scenarios


# -----------------------------
# SOC simulation (piecewise constant power segments)
# -----------------------------


@dataclass(frozen=True)
class Segment:
    label: str
    phone_test_id: int
    duration_s: int


def simulate_schedule(
    segments: List[Segment],
    phone_tests: Dict[int, PhoneTest],
    battery_state: BatteryState,
    k_sys2bat: float,
    dt_s: int,
    z0: float,
    *,
    temp_model: str = "none",
    T_ref_c: float = 25.0,
    temp_alpha_per_c: float = 0.004,
    temp_clip: Tuple[float, float] = (0.85, 1.15),
    temp_override_c: float | None = None,
    repeat_last_until_empty: bool = True,
    tmax_s: int = 24 * 3600,
) -> List[dict]:
    """Simulate SOC(t) for a piecewise-constant schedule.

    We use the robust energy-integral update:
        F(z) = ∫ OCV
        dF/dt = -(P_bat / Q_eff)
    So F decreases linearly over time at constant power.

    Then invert F -> z by monotone bisection.
    """
    Q_ref = battery_state.Q_eff_C
    c = battery_state.ocv_coeffs

    # IVP initial condition
    z = float(np.clip(z0, 0.0, 1.0))
    Fz = int_ocv_poly(z, c)

    out: List[dict] = []
    t = 0

    def push_row(seg_label: str, pid: int, t_s: int, z: float, P_bat_W: float, Q_eff_C: float, temp_c: float, f_T: float) -> None:
        out.append(
            {
                "t_s": t_s,
                "t_h": t_s / 3600.0,
                "segment": seg_label,
                "phone_test_id": pid,
                "SOC": z,
                "OCV_V": ocv_poly(z, c),
                "temp_c": temp_c,
                "f_T": f_T,
                "P_bat_W": P_bat_W,
                "Q_eff_C": Q_eff_C,
                "Q_eff_ref_C": Q_ref,
                "SOH": battery_state.SOH,
                "battery_state_id": battery_state.battery_state_id,
            }
        )

    for seg in segments:
        pt = phone_tests[seg.phone_test_id]
        P_bat_W = float(k_sys2bat) * P_sys_W(pt)
        temp_c = float(pt.temp_c) if temp_override_c is None else float(temp_override_c)
        fT = temperature_factor(temp_c, model=temp_model, T_ref_c=T_ref_c, alpha_per_c=temp_alpha_per_c, clip=temp_clip)
        Q_eff = Q_ref * fT

        steps = max(1, int(math.ceil(seg.duration_s / dt_s)))
        for _ in range(steps):
            if t >= tmax_s or z <= 0:
                break
            push_row(seg.label, seg.phone_test_id, t, z, P_bat_W, Q_eff, temp_c, fT)

            # Update energy integral
            dF = (P_bat_W / Q_eff) * dt_s
            Fz_new = Fz - dF
            z_new = invert_F(Fz_new, c, z_hi=z)

            z = z_new
            Fz = Fz_new
            t += dt_s

        if t >= tmax_s or z <= 0:
            break

    # Optionally repeat last segment so the trajectory reaches empty
    if repeat_last_until_empty and z > 0 and t < tmax_s and segments:
        last = segments[-1]
        pt = phone_tests[last.phone_test_id]
        P_bat_W = float(k_sys2bat) * P_sys_W(pt)
        temp_c = float(pt.temp_c) if temp_override_c is None else float(temp_override_c)
        fT = temperature_factor(temp_c, model=temp_model, T_ref_c=T_ref_c, alpha_per_c=temp_alpha_per_c, clip=temp_clip)
        Q_eff = Q_ref * fT
        while z > 0 and t < tmax_s:
            push_row(last.label + " (repeat)", last.phone_test_id, t, z, P_bat_W, Q_eff, temp_c, fT)
            dF = (P_bat_W / Q_eff) * dt_s
            Fz_new = Fz - dF
            z_new = invert_F(Fz_new, c, z_hi=z)
            z = z_new
            Fz = Fz_new
            t += dt_s

    return out


# -----------------------------
# Plotting
# -----------------------------


def plot_kconv_hist(k_values: np.ndarray, stats: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.hist(k_values, bins=30, color="#2A6F97", alpha=0.85, edgecolor="white")
    # Percentile lines
    for key, color in [("p10", "#EF476F"), ("p50", "#06D6A0"), ("p90", "#EF476F")]:
        ax.axvline(stats[key], color=color, linestyle="--", linewidth=2)

    # Keep some headroom so labels never overlap bars
    ax.margins(y=0.12)

    # Percentile labels: place directly above corresponding vertical lines (data coordinates)
    pct_items = [
        ("P10", float(stats["p10"]), "#EF476F"),
        ("P50", float(stats["p50"]), "#06D6A0"),
        ("P90", float(stats["p90"]), "#EF476F"),
    ]
    # Use blended transform: x in data coords, y in axes coords
    trans = ax.get_xaxis_transform()
    for name, xv, color in pct_items:
        ax.text(
            xv,
            0.965,
            f"{name}={xv:.4f}",
            transform=trans,
            color=color,
            rotation=0,
            va="top",
            ha="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=10,
        )

    ax.set_title("k_sys2bat (System→Battery Coupling)\nMedian used; spread reflects accounting+efficiency variability")
    ax.set_xlabel(r"$k_{\mathrm{sys}\to\mathrm{bat}}$", fontweight="bold")
    ax.set_ylabel("Count (phone tests)", fontweight="bold")

    # Stats text: place below x-axis to avoid overlap (use actual stats values)
    stats_text = f"n={stats['n']}, mean={stats['mean']:.4f}, std={stats['std']:.4f}"
    ax.text(
        0.01,
        -0.18,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        color="#333333",
        va="top",
        ha="left",
        clip_on=False,
    )

    # Extra bottom margin so the stats line never collides with ticks/xlabel
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_k_sys2bat_cv(k_cv_rows: List[dict], out_path: Path) -> None:
    """Visualize CV generalization: prediction vs proxy + error hist."""
    if not k_cv_rows:
        return

    split = np.array([r.get("split", "") for r in k_cv_rows], dtype=object)
    Pproxy = np.array([safe_float(r.get("P_proxy_W", float("nan"))) for r in k_cv_rows], dtype=float)
    Ppred = np.array([safe_float(r.get("P_pred_W", float("nan"))) for r in k_cv_rows], dtype=float)
    rel = np.array([safe_float(r.get("rel_err", float("nan"))) for r in k_cv_rows], dtype=float)

    m_train = (split == "train") & np.isfinite(Pproxy) & np.isfinite(Ppred) & (Pproxy > 0)
    m_test = (split == "test") & np.isfinite(Pproxy) & np.isfinite(Ppred) & (Pproxy > 0)

    fig = plt.figure(figsize=(9.0, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.scatter(Pproxy[m_train], Ppred[m_train], s=14, alpha=0.55, color="#2A6F97", label="Calibration")
    ax0.scatter(Pproxy[m_test], Ppred[m_test], s=14, alpha=0.55, color="#F77F00", label="Validation")
    lo = float(np.nanmin(Pproxy[np.isfinite(Pproxy)]))
    hi = float(np.nanmax(Pproxy[np.isfinite(Pproxy)]))
    ax0.plot([lo, hi], [lo, hi], color="#333333", linewidth=1.5, linestyle="--", label="Ideal")
    ax0.set_xlabel("Physical Reference Power (W)", fontweight="bold")
    ax0.set_ylabel("Model Predicted Power (W)", fontweight="bold")
    ax0.set_title("k_sys2bat Cross-Validation\nFit on calibration, evaluate on validation")
    ax0.legend(loc="upper left")

    ax1 = fig.add_subplot(gs[0, 1])
    rel_train = 100.0 * rel[(split == "train") & np.isfinite(rel)]
    rel_test = 100.0 * rel[(split == "test") & np.isfinite(rel)]
    bins = np.linspace(-50.0, 50.0, 41).tolist()
    ax1.hist(rel_train, bins=bins, color="#2A6F97", alpha=0.6, label="Calibration")
    ax1.hist(rel_test, bins=bins, color="#F77F00", alpha=0.6, label="Validation")
    ax1.axvline(0.0, color="#333333", linewidth=1.2)
    ax1.set_xlabel("Relative Power Estimation Error (%)", fontweight="bold")
    ax1.set_ylabel("Frequency (Count)", fontweight="bold")
    ax1.set_title("Generalization Error")
    ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_ocv_by_aging(states: List[BatteryState], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    z = np.linspace(0, 1, 400)
    palette = ["#003049", "#2A6F97", "#70A288", "#F77F00", "#D62828", "#6A4C93"]
    for i, st in enumerate(states):
        v = np.array([ocv_poly(zz, st.ocv_coeffs) for zz in z])
        ax.plot(z, v, linewidth=2.4, color=palette[i % len(palette)], label=f"{st.battery_state_label} (SOH={st.SOH:.3f})")
    ax.set_title(f"OCV(SOC) Curves by Aging (Dataset {states[0].battery_dataset}, {states[0].battery_cell})")
    ax.set_xlabel("SOC")
    ax.set_ylabel("OCV (V)")
    ax.set_xlim(0, 1)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_power_share(mean_uW: Dict[str, float], out_path: Path, k_sys2bat: float) -> None:
    labels = list(mean_uW.keys())
    vals = np.array([mean_uW[k] for k in labels], dtype=float)
    total = float(np.sum(vals))
    shares = vals / total if total > 0 else np.zeros_like(vals)
    order = np.argsort(shares)

    labels_ord = [labels[i] for i in order]
    shares_ord = shares[order]
    watts_ord = vals[order] * 1e-6 * float(k_sys2bat)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.barh(labels_ord, shares_ord * 100.0, color="#2A6F97", alpha=0.9)
    for y, (pct, w) in enumerate(zip(shares_ord * 100.0, watts_ord)):
        ax.text(pct + 0.4, y, f"{pct:.1f}%  ({w:.2f}W)", va="center", fontsize=9)
    ax.set_title("Mean Component Power Share\nCPU+Display dominate; 'Other' captures ungrouped/interaction overhead")
    ax.set_xlabel("Share of total (%)")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_soc_trajectories(
    series_list: List[Tuple[str, List[dict]]],
    segments: List[Segment],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    colors = ["#2A6F97", "#F77F00", "#D62828"]

    # Segment boundaries
    boundary_h = [0.0]
    t_acc = 0
    for seg in segments:
        t_acc += seg.duration_s
        boundary_h.append(t_acc / 3600.0)

    # Collect TTE values for horizontal spacing adjustments
    tte_values = []
    for i, (label, series) in enumerate(series_list):
        t = np.array([r["t_h"] for r in series], dtype=float)
        z = np.array([r["SOC"] for r in series], dtype=float)
        ax.plot(t, z, linewidth=2.6, color=colors[i % len(colors)], label=label)
        if len(t):
            tte_values.append((i, float(t[-1]), colors[i % len(colors)]))

    # Sort TTE values to determine label positioning
    tte_values_sorted = sorted(tte_values, key=lambda x: x[1])

    # Place TTE labels with adjusted positions to avoid overlap
    for idx, (i, tte, color) in enumerate(tte_values_sorted):
        # Determine horizontal alignment and offset based on position
        if idx == 0:
            # Leftmost (earliest TTE, e.g., red/eol): align right, offset left
            ha = "right"
            x_offset = -0.02
        elif idx == len(tte_values_sorted) - 1:
            # Rightmost (latest TTE, e.g., blue/new): align left, slight offset right
            ha = "left"
            x_offset = 0.02
        else:
            # Middle (e.g., orange/old): align right to separate from rightmost
            ha = "right"
            x_offset = -0.02

        # Place TTE label above y=0 (at y=0.05) with white background
        ax.text(
            tte + x_offset,
            0.05,
            f"TTE≈{tte:.2f}h",
            ha=ha,
            va="bottom",
            fontsize=10,
            color=color,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
            zorder=10,
        )

    for b in boundary_h[1:]:
        ax.axvline(b, color="#999999", linestyle=":", linewidth=1)

    # Segment labels (top) - place above axes but below title
    for (b0, b1), seg in zip(zip(boundary_h[:-1], boundary_h[1:]), segments):
        mid = 0.5 * (b0 + b1)
        ax.text(
            mid,
            1.03,
            seg.label,
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=0,
            transform=ax.get_xaxis_transform(),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
        )

    ax.set_title("SOC(t) Under a Mixed Schedule (Different Battery Aging States)", pad=38)
    ax.set_xlabel("Time (hours)", fontweight="bold")
    ax.set_ylabel("SOC", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 2.9)  # Reduce right whitespace to avoid crowding with legend
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))  # Move legend down slightly
    # More headroom to guarantee no overlap between title and phase labels
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_temp_sensitivity_tte(rows: List[dict], out_path: Path) -> None:
    """Plot TTE vs temperature for multiple battery states."""
    if not rows:
        return

    temps = sorted({float(r["temp_c"]) for r in rows if np.isfinite(float(r.get("temp_c", float("nan"))))})
    states = sorted({str(r["battery_state_id"]) for r in rows})

    # Order by SOH descending if available
    def soh_of(sid: str) -> float:
        vals = [float(r["SOH"]) for r in rows if str(r["battery_state_id"]) == sid and np.isfinite(float(r.get("SOH", float("nan"))))]
        return float(np.median(vals)) if vals else float("nan")

    states = sorted(states, key=lambda s: (-soh_of(s), s))

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    palette = ["#2A6F97", "#F77F00", "#D62828", "#003049", "#6A4C93"]

    for i, sid in enumerate(states):
        tte = []
        for T in temps:
            m = [r for r in rows if str(r["battery_state_id"]) == sid and abs(float(r["temp_c"]) - float(T)) < 1e-9]
            tte.append(float(m[0]["TTE_h"]) if m else float("nan"))
        ax.plot(
            temps,
            tte,
            marker="o",
            linewidth=2.4,
            color=palette[i % len(palette)],
            label=f"(SOH≈{soh_of(sid):.2f})",
        )

    ax.set_title("Temperature Sensitivity (Capacity Scaling)\nHigher T increases Q_eff and extends TTE")
    ax.set_xlabel("Temperature (C)", fontweight="bold")
    ax.set_ylabel("TTE under mixed schedule (hours)", fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[save] {out_path}")
    maybe_show(fig)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Q1 continuous-time SOC model (fast + reproducible).")
    parser.add_argument("--seed", type=int, default=20260131, help="Random seed for sampling (default: 20260131)")
    parser.add_argument("--n-sample", type=int, default=300, help="Sample size for power-share stats when not using all tests (default: 300)")
    parser.add_argument(
        "--power-share",
        type=str,
        default="all",
        choices=["all", "random", "stratified"],
        help="How to compute mean component power share: all|random|stratified (default: all)",
    )
    parser.add_argument("--ref-state", type=str, default="D3_Cell01_new", help="Reference battery_state_id for k_sys2bat extraction")
    parser.add_argument("--cv-train-frac", type=float, default=0.7, help="Train fraction for k_sys2bat CV split (default: 0.7)")
    parser.add_argument("--cv-seed", type=int, default=0, help="Seed for CV split (default: 0 -> use --seed)")
    parser.add_argument("--z0", type=float, default=1.0, help="Initial SOC z(0) for schedule simulation (default: 1.0)")
    parser.add_argument(
        "--temp-model",
        type=str,
        default="none",
        choices=["none", "linear"],
        help="Temperature factor f_T(T) in Q_eff(T,SOH)=Q_ref* f_T: none|linear (default: none)",
    )
    parser.add_argument("--temp-ref", type=float, default=25.0, help="Reference temperature for linear temp model (default: 25C)")
    parser.add_argument("--temp-alpha", type=float, default=0.004, help="Linear temp coefficient per C (default: 0.004)")
    parser.add_argument("--temp-clip", type=str, default="0.85,1.15", help="Clip for f_T(T), e.g. '0.85,1.15'")
    parser.add_argument(
        "--schedule-temp",
        type=float,
        default=None,
        help="Override temperature (C) used in schedule simulation; default uses each phone test's temp_c",
    )
    parser.add_argument(
        "--do-temp-sweep",
        action="store_true",
        help="Run temperature-sensitivity sweep (constant-T schedule runs) and save TTE vs T figure/CSV",
    )
    parser.add_argument(
        "--temp-sweep",
        type=str,
        default="0,25,40",
        help="Comma-separated temperatures for sweep, e.g. '0,25,40' (default: 0,25,40)",
    )
    parser.add_argument(
        "--master",
        type=str,
        default="",
        help="Path to master_modeling_table.csv (optional override)",
    )
    parser.add_argument(
        "--battery-states",
        type=str,
        default="",
        help="Path to battery_state_table.csv (optional override)",
    )
    parser.add_argument(
        "--dictionary",
        type=str,
        default="",
        help="Path to variable dictionary CSV (optional override)",
    )
    parser.add_argument("--dt", type=int, default=60, help="Time step in seconds for SOC simulation (default: 60)")
    args = parser.parse_args()

    clip_parts = [p.strip() for p in str(args.temp_clip).split(",") if p.strip()]
    if len(clip_parts) != 2:
        raise RuntimeError("--temp-clip must be like '0.85,1.15'")
    temp_clip = (float(clip_parts[0]), float(clip_parts[1]))

    configure_matplotlib()

    # Resolve default paths by locating the workspace root.
    # This repo has the data folder at <workspace>/mcm2026参考/...
    def find_workspace_root(script_path: Path) -> Path:
        start = script_path.resolve().parent
        for p in [start] + list(start.parents):
            if (p / "mcm2026参考").exists():
                return p
        # fallback: historical layout (best effort)
        return script_path.resolve().parents[3]

    project_root = find_workspace_root(Path(__file__))

    master_path = Path(args.master) if args.master else project_root / "mcm2026参考" / "A题数据" / "MCM2026A题锂电池数据表：master_modeling_table.csv"
    battery_state_path = (
        Path(args.battery_states)
        if args.battery_states
        else project_root / "mcm2026参考" / "A题数据" / "MCM2026_battery_state_table.csv"
    )
    dict_path = Path(args.dictionary) if args.dictionary else project_root / "mcm2026参考" / "A题数据" / "锂电池数据集：变量字典.csv"

    print("[paths]")
    print("  master:", master_path)
    print("  battery states:", battery_state_path)
    print("  dictionary:", dict_path)
    print("  cwd(out):", Path.cwd())

    if not master_path.exists():
        raise FileNotFoundError(f"Master table not found: {master_path}")
    if not battery_state_path.exists():
        raise FileNotFoundError(f"Battery state table not found: {battery_state_path}")

    out_data = Path("data")
    out_fig = Path("figures")
    ensure_dir(out_data)
    ensure_dir(out_fig)

    # Load battery states
    states = load_battery_states(battery_state_path)
    print(f"[battery] loaded {len(states)} battery states")
    if args.ref_state not in states:
        raise RuntimeError(f"ref_state_id '{args.ref_state}' not found in battery states")
    ref_state = states[args.ref_state]
    print(f"[battery] ref_state={ref_state.battery_state_id}  dataset={ref_state.battery_dataset}  cell={ref_state.battery_cell}  SOH={ref_state.SOH}")

    # OCV(z) plausibility checks (requested by teacher): positivity + monotonicity.
    # Positivity (OCV>0) is sufficient for F(z)=∫OCV to be strictly increasing,
    # which guarantees bisection inversion correctness.
    z_grid = np.linspace(0.0, 1.0, 1001)
    ocv_rows, ocv_summary = analyze_ocv_monotonicity(states, z_grid=z_grid, tol_V=1e-6)
    ocv_report_path = out_data / "q1_ocv_monotonicity_report.csv"
    with ocv_report_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ocv_rows[0].keys()) if ocv_rows else [])
        if ocv_rows:
            w.writeheader()
            w.writerows(sorted(ocv_rows, key=lambda r: float(r["total_drop_mV"]), reverse=True))
    print(f"[save] {ocv_report_path}")

    ocv_summary_path = out_data / "q1_ocv_monotonicity_summary.csv"
    with ocv_summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(ocv_summary.keys()))
        w.writerow([ocv_summary[k] for k in ocv_summary.keys()])
    print(f"[save] {ocv_summary_path}")

    print("[ocv check] positivity + monotonicity on grid:")
    print(f"  states: {ocv_summary['n_states']}  positive(OCV>0): {ocv_summary['n_positive']}  monotone(nondec): {ocv_summary['n_monotone']}")
    print(f"  global min OCV: {ocv_summary['global_min_ocv_V']:.4f} V")
    print(f"  worst total drop: {ocv_summary['worst_total_drop_mV']:.2f} mV  (state={ocv_summary['worst_state_id']})")

    plot_ocv_monotonicity_report(ocv_rows, states, z_grid=z_grid, out_path=out_fig / "q1_fig_ocv_monotonicity.png")

    # Load variable dictionary (optional, for logging)
    if dict_path.exists():
        vd = load_variable_dictionary(dict_path)
        print("[dictionary] preview (first rows):")
        for r in vd[:10]:
            print(f"  - {r.get('variable','')} | {r.get('unit','')} | {r.get('description','')} | {r.get('source','')}")
    else:
        print("[dictionary] not found (optional), skip")

    # Extract phone tests for ref_state_id
    phone_tests = extract_phone_tests_for_state(master_path, args.ref_state)
    print(f"[phone] extracted {len(phone_tests)} phone tests for ref_state={args.ref_state}")

    # Estimate k_sys2bat on all tests + cross-validate
    k_rows = compute_k_sys2bat_rows(phone_tests, ref_state)
    k_values = np.array([r["k_sys2bat_i"] for r in k_rows], dtype=float)
    k_stats = summarize_scalar(k_values)
    k_sys2bat = float(k_stats["p50"])
    print("[k_sys2bat] stats (all valid tests):")
    for k in ["n", "min", "p10", "p50", "p90", "max", "mean", "std"]:
        print(f"  {k:>4s}: {k_stats[k]}")
    print(f"[k_sys2bat] using median(p50) = {k_sys2bat:.6f}")

    cv_seed = int(args.seed) if int(args.cv_seed) == 0 else int(args.cv_seed)
    k_fit, train_metrics, test_metrics, k_cv_rows = cross_validate_k_sys2bat(
        k_rows,
        seed=cv_seed,
        train_frac=float(args.cv_train_frac),
    )
    print("[k_sys2bat CV] fit on train -> evaluate on test (relative to P_proxy=I_obs*OCV(soc0))")
    print(f"  seed={cv_seed}  train_frac={float(args.cv_train_frac):.2f}  k_fit={k_fit:.6f}")
    print(f"  train: n={train_metrics['n']}  med|err|={100*train_metrics['medare']:.2f}%  mean|err|={100*train_metrics['mare']:.2f}%")
    print(f"   test: n={test_metrics['n']}  med|err|={100*test_metrics['medare']:.2f}%  mean|err|={100*test_metrics['mare']:.2f}%")

    # Save k_sys2bat data (new) + keep legacy filenames (do not remove)
    k_per_path = out_data / "q1_k_sys2bat_per_test.csv"
    with k_per_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(k_rows[0].keys()) if k_rows else ["phone_test_id", "k_sys2bat_i"])
        w.writeheader()
        w.writerows(k_rows)
    print(f"[save] {k_per_path}")

    k_stats_path = out_data / "q1_k_sys2bat_stats.csv"
    with k_stats_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(k_stats.keys()))
        w.writerow([k_stats[k] for k in k_stats.keys()])
    print(f"[save] {k_stats_path}")

    cv_path = out_data / "q1_k_sys2bat_cv_per_test.csv"
    with cv_path.open("w", newline="", encoding="utf-8") as f:
        keys = list(k_cv_rows[0].keys()) if k_cv_rows else []
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(k_cv_rows)
    print(f"[save] {cv_path}")

    cv_stats_path = out_data / "q1_k_sys2bat_cv_stats.csv"
    with cv_stats_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "train_frac", "k_fit", "train_n", "train_medare", "train_mare", "test_n", "test_medare", "test_mare"])
        w.writerow(
            [
                cv_seed,
                float(args.cv_train_frac),
                float(k_fit),
                train_metrics["n"],
                train_metrics["medare"],
                train_metrics["mare"],
                test_metrics["n"],
                test_metrics["medare"],
                test_metrics["mare"],
            ]
        )
    print(f"[save] {cv_stats_path}")

    # Legacy outputs (k_conv naming) for compatibility with older drafts
    legacy_per = out_data / "q1_kconv_per_test.csv"
    with legacy_per.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phone_test_id", "k_conv_i"])
        for r in k_rows:
            w.writerow([r["phone_test_id"], r["k_sys2bat_i"]])
    print(f"[save] {legacy_per}")

    legacy_stats = out_data / "q1_kconv_stats.csv"
    with legacy_stats.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(k_stats.keys()))
        w.writerow([k_stats[k] for k in k_stats.keys()])
    print(f"[save] {legacy_stats}")

    # Plot k_sys2bat histogram (legacy filename retained)
    plot_kconv_hist(k_values, k_stats, out_fig / "q1_fig_kconv_hist.png")

    # Plot CV diagnostics
    plot_k_sys2bat_cv(k_cv_rows, out_fig / "q1_fig_k_sys2bat_cv.png")

    # Power-share stats (prefer all tests by default; optional sampling modes)
    # Use separate RNG streams so that changing one sampling size does not
    # implicitly change scenario selection (improves reproducibility).
    rng_sample = np.random.default_rng(args.seed)
    rng_scenario = np.random.default_rng(args.seed + 10007)
    all_ids = np.array(list(phone_tests.keys()), dtype=int)
    if args.power_share == "all":
        sample_ids = all_ids
        print(f"[power share] mode=all, n={sample_ids.size}")
    elif args.power_share == "random":
        n_sample = int(min(args.n_sample, all_ids.size))
        sample_ids = rng_sample.choice(all_ids, size=n_sample, replace=False)
        print(f"[power share] mode=random, n={n_sample}, seed={args.seed}")
    else:
        # stratified by P_sys quantiles to better represent low/med/high drains
        n_sample = int(min(args.n_sample, all_ids.size))
        P = np.array([P_sys_W(phone_tests[int(i)]) for i in all_ids], dtype=float)
        bins = np.quantile(P, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        picked = []
        per_bin = max(1, int(math.ceil(n_sample / 5)))
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (P >= b0) & (P <= b1)
            cand = all_ids[mask]
            if cand.size == 0:
                continue
            k = int(min(per_bin, cand.size))
            picked.extend(list(rng_sample.choice(cand, size=k, replace=False)))
        sample_ids = np.array(picked[:n_sample], dtype=int) if picked else all_ids
        print(f"[power share] mode=stratified, n={sample_ids.size}, target={n_sample}, seed={args.seed}")

    n_used = int(sample_ids.size)

    # Save sampled phone tests (key features)
    sample_path = out_data / "q1_selected_phone_sample.csv"
    with sample_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "phone_test_id",
                "P_total_uW",
                "P_sys_W",
                "P_bat_W",
                "Brightness",
                "TOTAL_DATA_WIFI_BYTES",
                "temp_c",
                "I_obs_A",
                "CPU_uW",
                "GPU_uW",
                "Display_uW",
                "WiFiBT_uW",
                "Cellular_uW",
                "GPS_uW",
                "Infra_uW",
                "Mem_uW",
            ]
        )
        for pid in sample_ids:
            pt = phone_tests[int(pid)]
            groups = component_groups_uW(pt)
            cpu = groups["CPU"]
            gpu = groups["GPU"]
            disp = groups["Display"]
            wifi = groups["WiFi/BT"]
            cell = groups["Cellular"]
            gps = groups["GPS"]
            infra = groups["Infrastructure"]
            mem = groups["Memory"]
            P_bat = float(k_sys2bat) * P_sys_W(pt)
            w.writerow(
                [
                    pt.phone_test_id,
                    pt.P_total_uW,
                    P_sys_W(pt),
                    P_bat,
                    pt.Brightness,
                    pt.TOTAL_DATA_WIFI_BYTES,
                    pt.temp_c,
                    pt.I_obs_A,
                    cpu,
                    gpu,
                    disp,
                    wifi,
                    cell,
                    gps,
                    infra,
                    mem,
                ]
            )
    print(f"[save] {sample_path}")

    # Compute mean power share on selected set
    mean_uW: Dict[str, float] = {}
    for pid in sample_ids:
        g = component_groups_uW(phone_tests[int(pid)])
        for k, v in g.items():
            mean_uW[k] = mean_uW.get(k, 0.0) + v
    for k in list(mean_uW.keys()):
        mean_uW[k] /= max(1, n_used)

    # Plot power share
    plot_power_share(mean_uW, out_fig / "q1_fig_power_share.png", k_sys2bat=k_sys2bat)

    # Plot OCV curves (6 aging states) for one dataset/cell (default: dataset=3, cell=Cell01)
    def pick_aging_curve_states(dataset: int, cell: str) -> List[BatteryState]:
        order = ["new", "slight", "moderate", "aged", "old", "eol"]
        m = {(s.battery_state_label): s for s in states.values() if s.battery_dataset == dataset and s.battery_cell == cell}
        return [m[o] for o in order if o in m]

    ocv_states = pick_aging_curve_states(dataset=ref_state.battery_dataset, cell=ref_state.battery_cell)
    if ocv_states:
        plot_ocv_by_aging(ocv_states, out_fig / "q1_fig_ocv_by_aging.png")
    else:
        print("[warn] Could not find 6 aging states for plotting OCV curves")

    # Scenario selection (random within rule-based candidates)
    scenarios = select_scenarios(phone_tests, rng_scenario)
    print("[scenarios] selected phone_test_id per scenario:")
    for k, v in scenarios.items():
        print(f"  - {k:10s}: {v}")

    # Save scenario selection with key metrics
    scen_path = out_data / "q1_selected_scenarios.csv"
    with scen_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "scenario",
                "phone_test_id",
                "P_total_uW",
                "P_sys_W",
                "P_bat_W",
                "Brightness",
                "WiFiBytes",
                "CPU_uW",
                "GPU_uW",
                "Display_uW",
                "WiFiBT_uW",
                "Cellular_uW",
                "GPS_uW",
                "Infra_uW",
                "Mem_uW",
            ]
        )
        for name, pid in scenarios.items():
            pt = phone_tests[pid]
            g = component_groups_uW(pt)
            w.writerow(
                [
                    name,
                    pid,
                    pt.P_total_uW,
                    P_sys_W(pt),
                    float(k_sys2bat) * P_sys_W(pt),
                    pt.Brightness,
                    pt.TOTAL_DATA_WIFI_BYTES,
                    g["CPU"],
                    g["GPU"],
                    g["Display"],
                    g["WiFi/BT"],
                    g["Cellular"],
                    g["GPS"],
                    g["Infrastructure"],
                    g["Memory"],
                ]
            )
    print(f"[save] {scen_path}")

    # Build a mixed schedule (minutes-level) using selected scenarios
    # Total is ~3 hours; then repeat the last segment to reach empty.
    schedule = [
        Segment("Standby", scenarios["standby"], 15 * 60),
        Segment("Browsing", scenarios["browsing"], 30 * 60),
        Segment("Video", scenarios["video"], 45 * 60),
        Segment("Navigation", scenarios["navigation"], 30 * 60),
        Segment("Gaming", scenarios["gaming"], 60 * 60),
    ]

    # Compare three battery aging states (same dataset/cell as ref by default)
    def get_state_id(dataset: int, cell: str, label: str) -> str:
        return f"D{dataset}_{cell}_{label}"

    # Prefer dataset=3 (phone-like capacity) even if ref differs; fallback to ref
    main_dataset = 3 if get_state_id(3, "Cell01", "new") in states else ref_state.battery_dataset
    main_cell = "Cell01" if get_state_id(main_dataset, "Cell01", "new") in states else ref_state.battery_cell

    state_new = states[get_state_id(main_dataset, main_cell, "new")]
    state_old = states[get_state_id(main_dataset, main_cell, "old")]
    state_eol = states[get_state_id(main_dataset, main_cell, "eol")]

    print("[battery compare] using states:")
    for st in [state_new, state_old, state_eol]:
        print(f"  - {st.battery_state_id}: SOH={st.SOH:.3f}, Q_eff={st.Q_eff_C:.1f} C")

    print(
        f"[temp] Q_eff(T,SOH)=Q_ref* f_T(T), model={args.temp_model}, T_ref={float(args.temp_ref):.1f}C, alpha={float(args.temp_alpha):.4f}/C, clip={temp_clip}"
    )
    series_new = simulate_schedule(
        schedule,
        phone_tests,
        state_new,
        k_sys2bat,
        args.dt,
        z0=float(args.z0),
        temp_model=args.temp_model,
        T_ref_c=float(args.temp_ref),
        temp_alpha_per_c=float(args.temp_alpha),
        temp_clip=temp_clip,
        temp_override_c=args.schedule_temp,
    )
    series_old = simulate_schedule(
        schedule,
        phone_tests,
        state_old,
        k_sys2bat,
        args.dt,
        z0=float(args.z0),
        temp_model=args.temp_model,
        T_ref_c=float(args.temp_ref),
        temp_alpha_per_c=float(args.temp_alpha),
        temp_clip=temp_clip,
        temp_override_c=args.schedule_temp,
    )
    series_eol = simulate_schedule(
        schedule,
        phone_tests,
        state_eol,
        k_sys2bat,
        args.dt,
        z0=float(args.z0),
        temp_model=args.temp_model,
        T_ref_c=float(args.temp_ref),
        temp_alpha_per_c=float(args.temp_alpha),
        temp_clip=temp_clip,
        temp_override_c=args.schedule_temp,
    )

    # Save time series
    def save_series(series: List[dict], name: str) -> Path:
        path = out_data / f"q1_soc_timeseries_{name}.csv"
        if not series:
            return path
        keys = list(series[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(series)
        print(f"[save] {path}")
        return path

    save_series(series_new, "new")
    save_series(series_old, "old")
    save_series(series_eol, "eol")

    plot_soc_trajectories(
        [
            (f"new (SOH={state_new.SOH:.2f})", series_new),
            (f"old (SOH={state_old.SOH:.2f})", series_old),
            (f"eol (SOH={state_eol.SOH:.2f})", series_eol),
        ],
        schedule,
        out_fig / "q1_fig_soc_trajectory.png",
    )

    # Temperature sensitivity sweep (constant-T schedule)
    if args.do_temp_sweep:
        temps = []
        for s in str(args.temp_sweep).split(","):
            s = s.strip()
            if not s:
                continue
            temps.append(float(s))
        temps = sorted(set(temps))
        if not temps:
            print("[temp sweep] empty --temp-sweep; skip")
        else:
            print(f"[temp sweep] temps={temps}")
            rows = []
            # Match the teacher version: use the linear temperature factor in the sweep
            # to quantify how Q_eff(T,SOH)=Q_ref*f_T(T) changes TTE across temperatures.
            temp_model_sweep = "linear"
            for T in temps:
                for st in [state_new, state_old, state_eol]:
                    series = simulate_schedule(
                        schedule,
                        phone_tests,
                        st,
                        k_sys2bat,
                        args.dt,
                        z0=float(args.z0),
                        temp_model=temp_model_sweep,
                        T_ref_c=float(args.temp_ref),
                        temp_alpha_per_c=float(args.temp_alpha),
                        temp_clip=temp_clip,
                        temp_override_c=float(T),
                    )
                    tte = float(series[-1]["t_h"]) if series else float("nan")
                    fT = temperature_factor(
                        float(T),
                        model=temp_model_sweep,
                        T_ref_c=float(args.temp_ref),
                        alpha_per_c=float(args.temp_alpha),
                        clip=temp_clip,
                    )
                    rows.append(
                        {
                            "temp_c": float(T),
                            "battery_state_id": st.battery_state_id,
                            "SOH": float(st.SOH),
                            "Q_eff_ref_C": float(st.Q_eff_C),
                            "f_T": float(fT),
                            "Q_eff_C": float(st.Q_eff_C) * float(fT),
                            "TTE_h": float(tte),
                        }
                    )

            temp_path = out_data / "q1_temp_sensitivity_tte.csv"
            with temp_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"[save] {temp_path}")
            plot_temp_sensitivity_tte(rows, out_fig / "q1_fig_temp_sensitivity_tte.png")

    print("\n[done] Q1 outputs are saved under:")
    print("  data/    -> CSV results")
    print("  figures/ -> PNG figures")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
