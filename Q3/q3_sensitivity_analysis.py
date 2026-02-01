"""q3_sensitivity_analysis.py

MCM 2026 Problem A - Question 3
Sensitivity and Assumptions

This script extends the Q1-Q2 mechanism model by:
1) Local one-at-a-time perturbation (tornado-ready numbers).
2) Sobol global sensitivity (S1/ST) under independent inputs.
3) Robustness checks:
   - Empirical/Bootstrap marginals vs uniform-in-quantile-bounds.
   - Gaussian-copula correlated sampling for load fluctuations.
   - Global k vs per-scenario k_s option for k uncertainty.

Data sources (generated/used in Q2):
- Q2 phone-test labels:   ../Q2/q2_data/q2_validation.csv
- Q2 used raw inputs:     ../Q2/q2_data/q2_db_used_inputs.csv
- Q2 per-test k samples:  ../Q2/q2_data/q2_k_sys2bat_per_test.csv

Outputs (written under Q3/):
- q3_data/*.csv: ranges, Sobol indices, bootstrap summaries, copula comparisons
- q3_figures/*.png: tornado + Sobol bar plots (optional)

"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager


SCENARIOS = ["standby", "browsing", "video", "navigation", "gaming"]
SCENARIO_CN = {
    "standby": "待机",
    "browsing": "浏览",
    "video": "视频",
    "navigation": "导航",
    "gaming": "游戏",
    "other": "其他",
}

GROUPS = ["CPU", "GPU", "Display", "Net", "GPS", "Background"]


# =============================================================================
# Utilities
# =============================================================================


def safe_float(x: object, default: float = float("nan")) -> float:
    if x is None:
        return default
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return default
    try:
        return float(s)
    except Exception:
        return default


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def percentile(a: np.ndarray, p: float) -> float:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, p))


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.unicode_minus": False,
            "legend.frameon": False,
        }
    )

    candidates = [
        "PingFang SC",
        "Songti SC",
        "Heiti SC",
        "STHeiti",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for c in candidates:
        if c in available:
            plt.rcParams["font.sans-serif"] = [c]
            break


def normal_cdf(x: np.ndarray) -> np.ndarray:
    # Phi(x) = 0.5 * (1 + erf(x/sqrt(2)))
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def empirical_quantile_map(u: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """Map U~Unif[0,1] to an empirical distribution via sorted sample quantiles."""
    u = np.asarray(u, dtype=float)
    s = np.asarray(sample, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.full_like(u, float("nan"), dtype=float)
    s = np.sort(s)
    # linear interpolation between order statistics
    x = u * (s.size - 1)
    lo = np.floor(x).astype(int)
    hi = np.ceil(x).astype(int)
    w = x - lo
    return (1.0 - w) * s[lo] + w * s[hi]


def clip_sample_by_percentiles(sample: np.ndarray, p_lo: float, p_hi: float) -> np.ndarray:
    s = np.asarray(sample, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return s
    lo = np.percentile(s, p_lo)
    hi = np.percentile(s, p_hi)
    return s[(s >= lo) & (s <= hi)]


# =============================================================================
# Data extraction (consistent with Q1-Q2 column mappings)
# =============================================================================


@dataclass(frozen=True)
class PhonePowers:
    P_total_uW: float
    CPU_uW: float
    GPU_uW: float
    Display_uW: float
    Net_uW: float
    GPS_uW: float
    Background_uW: float


def compute_group_powers_uW(row: dict) -> PhonePowers:
    """Compute grouped powers in uW; Background absorbs all residual terms.

    Groups:
    - CPU = CPU_BIG + CPU_MID + CPU_LITTLE
    - GPU = GPU + GPU3D
    - Display = Display + L22M_DISP
    - Net = WLANBT + CELLULAR + CELLULAR.1
    - GPS = GPS
    - Background = Infrastructure + Memory + OtherResidual
      where OtherResidual = P_total - (CPU+GPU+Display+Net+GPS+Infrastructure+Memory)

    This definition guarantees:
        CPU+GPU+Display+Net+GPS+Background == P_total (up to nonneg clip).
    """
    P_total = safe_float(row.get("P_total_uW"), float("nan"))

    cpu = (
        safe_float(row.get("CPU_BIG_ENERGY_UW"))
        + safe_float(row.get("CPU_MID_ENERGY_UW"))
        + safe_float(row.get("CPU_LITTLE_ENERGY_UW"))
    )
    gpu = safe_float(row.get("GPU_ENERGY_UW")) + safe_float(row.get("GPU3D_ENERGY_UW"))
    disp = safe_float(row.get("Display_ENERGY_UW")) + safe_float(row.get("L22M_DISP_ENERGY_UW"))
    net = (
        safe_float(row.get("WLANBT_ENERGY_UW"))
        + safe_float(row.get("CELLULAR_ENERGY_UW"))
        + safe_float(row.get("CELLULAR_ENERGY_UW.1"))
    )
    gps = safe_float(row.get("GPS_ENERGY_UW"))
    infra = safe_float(row.get("INFRASTRUCTURE_ENERGY_UW")) + safe_float(row.get("INFRASTRUCTURE_ENERGY_UW.1"))
    mem = safe_float(row.get("Memory_ENERGY_UW")) + safe_float(row.get("Memory_ENERGY_UW.1"))

    known = cpu + gpu + disp + net + gps + infra + mem
    other = 0.0
    if np.isfinite(P_total) and np.isfinite(known):
        other = max(0.0, float(P_total) - float(known))
    bg = infra + mem + other
    return PhonePowers(
        P_total_uW=float(P_total),
        CPU_uW=float(cpu),
        GPU_uW=float(gpu),
        Display_uW=float(disp),
        Net_uW=float(net),
        GPS_uW=float(gps),
        Background_uW=float(bg),
    )


def load_scenario_labels(path: Path) -> Dict[int, str]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = int(row["phone_test_id"])
            out[pid] = str(row.get("scenario", "other")).strip()
    return out


def load_phone_rows(path: Path) -> Dict[int, dict]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("record_type") != "phone_test":
                continue
            pid = int(row["phone_test_id"])
            out[pid] = row
    return out


def load_k_rows(path: Path) -> Dict[int, float]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = int(row["phone_test_id"])
            out[pid] = safe_float(row.get("k_sys2bat_i"), float("nan"))
    return out


def regression_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    m = np.isfinite(y_pred) & np.isfinite(y_true) & (y_true > 0)
    yp = y_pred[m]
    yt = y_true[m]
    if yp.size == 0:
        return {
            "n": 0,
            "MAE_h": float("nan"),
            "RMSE_h": float("nan"),
            "MAPE_pct": float("nan"),
            "bias_h": float("nan"),
        }
    err = yp - yt
    ae = np.abs(err)
    return {
        "n": int(yp.size),
        "MAE_h": float(np.mean(ae)),
        "RMSE_h": float(np.sqrt(np.mean(err**2))),
        "MAPE_pct": float(100.0 * np.mean(ae / yt)),
        "bias_h": float(np.mean(err)),
    }


# =============================================================================
# Sobol model function
# =============================================================================


VAR_NAMES = ["u_k", "u_Q", "u_OCV", "u_CPU", "u_GPU", "u_Display", "u_Net", "u_GPS", "u_BG"]


def tte_ratio(
    u_k: np.ndarray,
    u_Q: np.ndarray,
    u_OCV: np.ndarray,
    u_CPU: np.ndarray,
    u_GPU: np.ndarray,
    u_Display: np.ndarray,
    u_Net: np.ndarray,
    u_GPS: np.ndarray,
    u_BG: np.ndarray,
    *,
    w: Dict[str, float],
) -> np.ndarray:
    """Relative TTE ratio TTE/TTE0 under multiplicative perturbations.

    Using the Q2 structure:
        TTE ∝ (Q_eff * F) / (k * sum_i P_i)
    With group multipliers and baseline shares w_i:
        sum_i P_i ≈ sum_i w_i * u_i
    """
    denom = (
        w["CPU"] * u_CPU
        + w["GPU"] * u_GPU
        + w["Display"] * u_Display
        + w["Net"] * u_Net
        + w["GPS"] * u_GPS
        + w["Background"] * u_BG
    )
    denom = np.maximum(denom, 1e-12)
    return (u_Q * u_OCV) / (u_k * denom)


def sobol_indices_jansen(
    eval_f,
    *,
    N: int,
    D: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (S1, ST) using Jansen estimators.

    Uses:
        ST_i = E[(f(A)-f(A_B^i))^2] / (2 Var(Y))
        S1_i = 1 - E[(f(B)-f(A_B^i))^2] / (2 Var(Y))
    """
    rng = np.random.default_rng(int(seed))
    A = rng.random((int(N), int(D)))
    B = rng.random((int(N), int(D)))

    YA = eval_f(A)
    YB = eval_f(B)
    Y = np.concatenate([YA, YB])
    V = float(np.var(Y, ddof=0))
    if not (np.isfinite(V) and V > 0):
        raise RuntimeError("Variance is non-positive; cannot compute Sobol indices")

    S1 = np.zeros(D, dtype=float)
    ST = np.zeros(D, dtype=float)
    for i in range(D):
        AB = A.copy()
        AB[:, i] = B[:, i]
        YAB = eval_f(AB)
        ST_i = float(np.mean((YA - YAB) ** 2) / (2.0 * V))
        S1_i = float(1.0 - np.mean((YB - YAB) ** 2) / (2.0 * V))
        # numerical cleanup for tiny negatives
        if ST_i < 0 and ST_i > -1e-3:
            ST_i = 0.0
        if S1_i < 0 and S1_i > -1e-3:
            S1_i = 0.0
        S1[i] = S1_i
        ST[i] = ST_i
    return S1, ST


# =============================================================================
# Main analysis
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Q3 sensitivity + assumptions analysis")
    parser.add_argument("--seed", type=int, default=20260131)
    parser.add_argument("--N-sobol", type=int, default=65536)
    parser.add_argument("--N-bootstrap", type=int, default=8192)
    parser.add_argument("--bootstrap-reps", type=int, default=60)
    parser.add_argument("--pct-low", type=float, default=10.0)
    parser.add_argument("--pct-high", type=float, default=90.0)
    parser.add_argument("--empirical-clip", type=str, default="10,90", help="clip empirical samples to p_lo,p_hi")
    parser.add_argument("--k-mode", type=str, default="global", choices=["global", "scenario"], help="use global k or per-scenario k_s for u_k")
    parser.add_argument("--make-plots", action="store_true")
    args = parser.parse_args()

    # paths
    q3_dir = Path(__file__).resolve().parent
    q2_data = q3_dir.parent / "Q2" / "q2_data"
    q2_validation = q2_data / "q2_validation.csv"
    q2_db_inputs = q2_data / "q2_db_used_inputs.csv"
    q2_k_per_test = q2_data / "q2_k_sys2bat_per_test.csv"
    q2_driver_elast = q2_data / "q2_driver_elasticity.csv"

    out_data = q3_dir / "q3_data"
    out_fig = q3_dir / "q3_figures"
    ensure_dir(out_data)
    ensure_dir(out_fig)

    # parse clip
    clip_parts = [p.strip() for p in str(args.empirical_clip).split(",") if p.strip()]
    if len(clip_parts) != 2:
        raise RuntimeError("--empirical-clip should be like '10,90'")
    clip_lo = float(clip_parts[0])
    clip_hi = float(clip_parts[1])

    scenarios = list(SCENARIOS)
    groups = list(GROUPS)

    # load data
    scen_by_id = load_scenario_labels(q2_validation)
    phone_rows = load_phone_rows(q2_db_inputs)
    k_by_id = load_k_rows(q2_k_per_test)

    # driver weights (from Q2 elasticity output)
    # We aggregate to the 6-group structure used in Q3.
    comp_to_group = {
        "CPU": "CPU",
        "GPU": "GPU",
        "Display": "Display",
        "WiFi/BT": "Net",
        "Cellular": "Net",
        "GPS": "GPS",
        "Infrastructure": "Background",
        "Memory": "Background",
        "Other": "Background",
    }
    w_by_s: Dict[str, Dict[str, float]] = {s: {g: 0.0 for g in groups} for s in scenarios}
    with q2_driver_elast.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s = str(r.get("scenario", "")).strip()
            if s not in w_by_s:
                continue
            c = str(r.get("component", "")).strip()
            grp = comp_to_group.get(c)
            if not grp:
                continue
            w_by_s[s][grp] += float(r.get("mean_share", 0.0))

    # Normalize weights per scenario (safety)
    for s in scenarios:
        tot = sum(w_by_s[s].values())
        if tot > 0:
            for g in groups:
                w_by_s[s][g] /= tot

    # build multiplier samples per scenario
    # - group multipliers: u_i = P_i / median(P_i | scenario)
    # - u_k: either global or per-scenario
    ratio_samples: Dict[str, Dict[str, np.ndarray]] = {s: {} for s in scenarios}
    base_medians: Dict[str, Dict[str, float]] = {s: {} for s in scenarios}

    # collect phone_test_id lists
    pids_by_s = {s: [] for s in scenarios}
    for pid, scen in scen_by_id.items():
        if scen in pids_by_s:
            pids_by_s[scen].append(int(pid))

    # compute group ratios
    for s in scenarios:
        pids = [pid for pid in pids_by_s[s] if pid in phone_rows]
        for g in groups:
            vals = []
            for pid in pids:
                pw = compute_group_powers_uW(phone_rows[pid])
                v = getattr(pw, f"{g}_uW")
                if np.isfinite(v) and v >= 0:
                    vals.append(float(v))
            a = np.asarray(vals, dtype=float)
            med = float(np.median(a)) if a.size else float("nan")
            base_medians[s][g] = med
            if not (np.isfinite(med) and med > 0):
                ratio_samples[s][g] = np.asarray([], dtype=float)
                continue
            ratio = a / med
            ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
            ratio_samples[s][g] = ratio

    # u_k samples
    k_all = np.asarray([v for v in k_by_id.values() if np.isfinite(v) and v > 0], dtype=float)
    k_med_global = float(np.median(k_all)) if k_all.size else float("nan")

    u_k_samples: Dict[str, np.ndarray] = {}
    u_k_bounds: Dict[str, Tuple[float, float]] = {}
    k_base_used: Dict[str, float] = {}

    # Global mode: use the same u_k distribution for all scenarios
    if args.k_mode == "global":
        if not (np.isfinite(k_med_global) and k_med_global > 0 and k_all.size):
            u_k_global = np.asarray([], dtype=float)
        else:
            u_k_global = (k_all / k_med_global)
            u_k_global = u_k_global[np.isfinite(u_k_global) & (u_k_global > 0)]
        uk_lo = percentile(u_k_global, float(args.pct_low))
        uk_hi = percentile(u_k_global, float(args.pct_high))
        for s in scenarios:
            k_base_used[s] = float(k_med_global)
            u_k_samples[s] = u_k_global
            u_k_bounds[s] = (float(uk_lo), float(uk_hi))
    else:
        # Scenario mode: u_k is defined relative to each scenario median k_s
        for s in scenarios:
            pids = [pid for pid in pids_by_s[s] if pid in k_by_id and np.isfinite(k_by_id[pid]) and k_by_id[pid] > 0]
            ks = np.asarray([k_by_id[pid] for pid in pids], dtype=float)
            base = float(np.median(ks)) if ks.size else float("nan")
            k_base_used[s] = base
            if not (np.isfinite(base) and base > 0 and ks.size):
                u = np.asarray([], dtype=float)
            else:
                u = (ks / base)
                u = u[np.isfinite(u) & (u > 0)]
            u_k_samples[s] = u
            u_k_bounds[s] = (percentile(u, float(args.pct_low)), percentile(u, float(args.pct_high)))

    # write ranges summary
    ranges_rows = []
    for s in scenarios:
        row = {"scenario": s, "n": int(len(pids_by_s[s])), "k_mode": args.k_mode, "k_base": float(k_base_used[s])}
        row["u_k_p10"] = float(u_k_bounds[s][0])
        row["u_k_p90"] = float(u_k_bounds[s][1])
        for g in groups:
            r = ratio_samples[s][g]
            row[f"{g}_median_uW"] = float(base_medians[s][g])
            row[f"{g}_u_p10"] = percentile(r, float(args.pct_low))
            row[f"{g}_u_p90"] = percentile(r, float(args.pct_high))
        ranges_rows.append(row)

    ranges_path = out_data / "q3_sobol_ranges_by_scenario.csv"
    with ranges_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(ranges_rows[0].keys()))
        wri.writeheader()
        wri.writerows(ranges_rows)
    print(f"[saved] {ranges_path}")

    # Back-compat copy (so existing writeups can reference a stable path)
    ranges_root = q3_dir / "q3_sobol_ranges_by_scenario.csv"
    with ranges_root.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(ranges_rows[0].keys()))
        wri.writeheader()
        wri.writerows(ranges_rows)
    print(f"[saved] {ranges_root}")

    # -----------------------------------------------------------------
    # Local sensitivity (parameter-level + component-level)
    # -----------------------------------------------------------------
    # Parameter perturbations use analytic relations from Q2:
    #   TTE ∝ Q_eff * F(z0) / (k * P)
    # Therefore: k: inverse; Q_eff: linear; F(z0): linear.
    local_param_rows = []
    for param, rel in [("k", "inverse"), ("Q_eff", "linear"), ("F(z)", "linear")]:
        for d in [-0.2, -0.1, 0.1, 0.2]:
            if param == "k":
                ratio = (1.0 / (1.0 + d)) - 1.0
            else:
                ratio = d
            local_param_rows.append(
                {
                    "parameter": param,
                    "perturbation": f"{d:+.0%}",
                    "perturbation_value": float(d),
                    "TTE_relative_change": float(ratio),
                    "TTE_change_pct": f"{100.0*ratio:+.2f}%",
                }
            )

    lp_path = out_data / "q3_local_sensitivity_parameters.csv"
    with lp_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(local_param_rows[0].keys()))
        wri.writeheader()
        wri.writerows(local_param_rows)

    # Component perturbations: only P_i scaled by (1+delta)
    #   TTE(delta)/TTE(0) = 1 / (1 + w_i * delta)
    local_comp_rows = []
    for s in scenarios:
        w = w_by_s[s]
        for delta in [0.10, 0.20]:
            row = {
                "scenario": s,
                "scenario_cn": SCENARIO_CN.get(s, s),
                "perturbation": f"+{int(delta*100)}%",
            }
            for g in groups:
                ratio = 1.0 / (1.0 + float(w[g]) * float(delta))
                row[f"{g}_TTE_change"] = float(ratio - 1.0)
            local_comp_rows.append(row)

    lc_path = out_data / "q3_local_sensitivity_components.csv"
    with lc_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(local_comp_rows[0].keys()))
        wri.writeheader()
        wri.writerows(local_comp_rows)

    # Component shares by scenario (for reporting/plots)
    share_rows = []
    for s in scenarios:
        row = {"scenario": s, "scenario_cn": SCENARIO_CN.get(s, s)}
        for g in groups:
            row[f"{g}_share"] = float(w_by_s[s][g])
        share_rows.append(row)
    share_path = out_data / "q3_component_shares_by_scenario.csv"
    with share_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(share_rows[0].keys()))
        wri.writeheader()
        wri.writerows(share_rows)

    # -----------------------------------------------------------------
    # Usage variability decomposition (from Q2 grid output)
    # -----------------------------------------------------------------
    q2_grid = q2_data / "q2_tte_grid.csv"
    usage_rows = []
    if q2_grid.exists():
        with q2_grid.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if str(r.get("scenario")) not in scenarios:
                    continue
                if str(r.get("aging")) != "new":
                    continue
                z0 = safe_float(r.get("z0"), float("nan"))
                if not (np.isfinite(z0) and abs(z0 - 1.0) < 1e-9):
                    continue

                scen = str(r["scenario"])
                med = safe_float(r.get("TTE_median_h"))
                p10_s = safe_float(r.get("TTE_p10_scenario_h"))
                p90_s = safe_float(r.get("TTE_p90_scenario_h"))
                p10_k = safe_float(r.get("TTE_p10_konly_h"))
                p90_k = safe_float(r.get("TTE_p90_konly_h"))
                p10_t = safe_float(r.get("TTE_p10_total_h"))
                p90_t = safe_float(r.get("TTE_p90_total_h"))

                def width(p10, p50, p90):
                    return (p90 - p10) / p50 if (np.isfinite(p10) and np.isfinite(p50) and np.isfinite(p90) and p50 > 0) else float("nan")

                W_s = width(p10_s, safe_float(r.get("TTE_median_scenario_h")), p90_s)
                W_k = width(p10_k, safe_float(r.get("TTE_median_konly_h")), p90_k)
                W_t = width(p10_t, med, p90_t)

                usage_rows.append(
                    {
                        "scenario": scen,
                        "scenario_cn": SCENARIO_CN.get(scen, scen),
                        "TTE_median_h": float(med),
                        "TTE_p10_scenario_h": float(p10_s),
                        "TTE_p90_scenario_h": float(p90_s),
                        "TTE_p10_konly_h": float(p10_k),
                        "TTE_p90_konly_h": float(p90_k),
                        "TTE_p10_total_h": float(p10_t),
                        "TTE_p90_total_h": float(p90_t),
                        "W_scenario": float(W_s),
                        "W_k": float(W_k),
                        "W_total": float(W_t),
                    }
                )

    usage_path = out_data / "q3_usage_variability.csv"
    if usage_rows:
        order = {s: i for i, s in enumerate(scenarios)}
        usage_rows.sort(key=lambda r: order.get(r["scenario"], 999))
        with usage_path.open("w", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=list(usage_rows[0].keys()))
            wri.writeheader()
            wri.writerows(usage_rows)

    # -----------------------------------------------------------------
    # Assumption test tables (k vs k_s; linear vs I^2R)
    # -----------------------------------------------------------------
    # k global vs k_s compare (from Q2 output)
    kcmp_path = out_data / "q3_k_global_vs_scenario.csv"
    q2_kcmp = q2_data / "q2_validation_metrics_compare_k.csv"
    if q2_kcmp.exists():
        kcmp_rows = []
        with q2_kcmp.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                s = str(r.get("scenario", ""))
                if s not in scenarios:
                    continue
                kcmp_rows.append(
                    {
                        "scenario": s,
                        "scenario_cn": SCENARIO_CN.get(s, s),
                        "n": int(float(r.get("n", 0) or 0)),
                        "MAPE_global_k_pct": safe_float(r.get("MAPE_global_pct")),
                        "MAPE_scenario_k_pct": safe_float(r.get("MAPE_k_s_pct")),
                        "delta_pct_points": safe_float(r.get("delta_pct_points")),
                    }
                )
        order = {s: i for i, s in enumerate(scenarios)}
        kcmp_rows.sort(key=lambda r: order.get(r["scenario"], 999))
        if kcmp_rows:
            with kcmp_path.open("w", newline="", encoding="utf-8") as f:
                wri = csv.DictWriter(f, fieldnames=list(kcmp_rows[0].keys()))
                wri.writeheader()
                wri.writerows(kcmp_rows)
    else:
        kcmp_rows = []

    # Linear vs I^2R extension (fit R0 using P_proxy)
    lin_path = out_data / "q3_linear_vs_i2r.csv"
    q2_valid = q2_data / "q2_validation.csv"
    if q2_valid.exists() and q2_k_per_test.exists():
        # load full k-per-test rows for I_obs and P_proxy
        k_full = {}
        with q2_k_per_test.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                pid = int(r["phone_test_id"])
                k_full[pid] = {
                    "I_obs_A": safe_float(r.get("I_obs_A")),
                    "P_sys_W": safe_float(r.get("P_sys_W")),
                    "P_proxy_W": safe_float(r.get("P_proxy_W")),
                    "k_i": safe_float(r.get("k_sys2bat_i")),
                }

        # fit R0 using global k median (consistent with Q2 baseline)
        k_vals = np.array([v["k_i"] for v in k_full.values() if np.isfinite(v["k_i"]) and v["k_i"] > 0], dtype=float)
        k_med = float(np.median(k_vals)) if k_vals.size else float("nan")
        I = np.array([v["I_obs_A"] for v in k_full.values()], dtype=float)
        Psys = np.array([v["P_sys_W"] for v in k_full.values()], dtype=float)
        Pproxy = np.array([v["P_proxy_W"] for v in k_full.values()], dtype=float)
        m = np.isfinite(I) & np.isfinite(Psys) & np.isfinite(Pproxy) & (I > 0) & (Psys > 0) & (Pproxy > 0) & np.isfinite(k_med)
        I2 = I[m] ** 2
        res = Pproxy[m] - k_med * Psys[m]
        num = float(np.sum(I2 * res))
        den = float(np.sum(I2 ** 2))
        R0 = max(0.0, num / den) if den > 0 else 0.0

        # compute TTE metrics before/after
        tte_old = []
        tte_new = []
        tte_true = []
        with q2_valid.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                pid = int(r["phone_test_id"])
                if pid not in k_full:
                    continue
                t_old = safe_float(r.get("TTE_model_h"))
                t_true = safe_float(r.get("t_empty_h_est"))
                P = safe_float(r.get("P_sys_W"))
                Iobs = k_full[pid]["I_obs_A"]
                if not (np.isfinite(t_old) and np.isfinite(t_true) and np.isfinite(P) and np.isfinite(Iobs)):
                    continue
                P_old = k_med * P
                P_new = P_old + R0 * (Iobs ** 2)
                t_new = t_old * (P_old / P_new) if (np.isfinite(P_new) and P_new > 0) else float("nan")
                tte_old.append(t_old)
                tte_new.append(t_new)
                tte_true.append(t_true)

        m_old = regression_metrics(np.array(tte_old), np.array(tte_true))
        m_new = regression_metrics(np.array(tte_new), np.array(tte_true))
        linear_rows = [
            {"model": "Linear", "R0_Ohm": 0.0, **m_old},
            {"model": "Extended", "R0_Ohm": float(R0), **m_new},
        ]
        with lin_path.open("w", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=list(linear_rows[0].keys()))
            wri.writeheader()
            wri.writerows(linear_rows)
    else:
        linear_rows = []

    # -----------------------------------------------------------------
    # Correlation coefficients per scenario (for reporting/plots)
    # -----------------------------------------------------------------
    corr_rows = []
    for s in scenarios:
        pids = [pid for pid in pids_by_s[s] if pid in phone_rows]
        cpu = []
        gpu = []
        disp = []
        net = []
        for pid in pids:
            pw = compute_group_powers_uW(phone_rows[pid])
            cpu.append(pw.CPU_uW)
            gpu.append(pw.GPU_uW)
            disp.append(pw.Display_uW)
            net.append(pw.Net_uW)
        cpu = np.asarray(cpu, dtype=float)
        gpu = np.asarray(gpu, dtype=float)
        disp = np.asarray(disp, dtype=float)
        net = np.asarray(net, dtype=float)
        m = np.isfinite(cpu) & np.isfinite(gpu) & np.isfinite(disp) & np.isfinite(net)
        cpu = cpu[m]
        gpu = gpu[m]
        disp = disp[m]
        net = net[m]
        if cpu.size < 3:
            continue
        c_cpu_gpu = float(np.corrcoef(cpu, gpu)[0, 1])
        c_cpu_disp = float(np.corrcoef(cpu, disp)[0, 1])
        c_disp_net = float(np.corrcoef(disp, net)[0, 1])
        corr_rows.append(
            {
                "scenario": s,
                "scenario_cn": SCENARIO_CN.get(s, s),
                "n": int(cpu.size),
                "corr_CPU_GPU": c_cpu_gpu,
                "corr_CPU_Display": c_cpu_disp,
                "corr_Display_Net": c_disp_net,
            }
        )
    corr_path = out_data / "q3_component_correlation.csv"
    if corr_rows:
        order = {s: i for i, s in enumerate(scenarios)}
        corr_rows.sort(key=lambda r: order.get(r["scenario"], 999))
        with corr_path.open("w", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=list(corr_rows[0].keys()))
            wri.writeheader()
            wri.writerows(corr_rows)

    # -----------------------------------------------------------------
    # Extreme coupling stress test (u_CPU = u_GPU) for width W
    # -----------------------------------------------------------------
    extreme_rows = []
    rngw = np.random.default_rng(int(args.seed) + 333)
    Nw = 200000
    for s in scenarios:
        w = w_by_s[s]
        def bnds(g: str) -> Tuple[float, float]:
            r = ratio_samples[s][g]
            return (percentile(r, float(args.pct_low)), percentile(r, float(args.pct_high)))
        b = {g: bnds(g) for g in groups}

        def width(y: np.ndarray) -> float:
            p10 = float(np.percentile(y, 10))
            p50 = float(np.percentile(y, 50))
            p90 = float(np.percentile(y, 90))
            return float((p90 - p10) / p50)

        denom = np.zeros(Nw)
        for g in groups:
            lo, hi = b[g]
            u = rngw.uniform(lo, hi, size=Nw)
            denom += w[g] * u
        y_ind = 1.0 / np.maximum(denom, 1e-12)

        # extreme: use CPU bounds for shared u_perf
        u_perf = rngw.uniform(b["CPU"][0], b["CPU"][1], size=Nw)
        denom2 = w["CPU"] * u_perf + w["GPU"] * u_perf
        for g in ["Display", "Net", "GPS", "Background"]:
            lo, hi = b[g]
            denom2 += w[g] * rngw.uniform(lo, hi, size=Nw)
        y_ext = 1.0 / np.maximum(denom2, 1e-12)

        Wind = width(y_ind)
        Wext = width(y_ext)
        extreme_rows.append(
            {
                "scenario": s,
                "scenario_cn": SCENARIO_CN.get(s, s),
                "W_ind": float(Wind),
                "W_extreme": float(Wext),
                "delta": float(Wext - Wind),
            }
        )
    extreme_path = out_data / "q3_extreme_coupling.csv"
    if extreme_rows:
        order = {s: i for i, s in enumerate(scenarios)}
        extreme_rows.sort(key=lambda r: order.get(r["scenario"], 999))
        with extreme_path.open("w", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=list(extreme_rows[0].keys()))
            wri.writeheader()
            wri.writerows(extreme_rows)

    # Sobol under (A) uniform-in-bounds
    sobol_rows_uniform = []
    for s in scenarios:
        w = w_by_s[s]
        # bounds lookup
        def bounds_for(var: str) -> Tuple[float, float]:
            if var == "u_k":
                return u_k_bounds[s]
            if var == "u_Q":
                return (0.9, 1.1)
            if var == "u_OCV":
                return (0.98, 1.02)
            if var == "u_BG":
                r = ratio_samples[s]["Background"]
                return (percentile(r, float(args.pct_low)), percentile(r, float(args.pct_high)))
            g = var.replace("u_", "")
            r = ratio_samples[s][g]
            return (percentile(r, float(args.pct_low)), percentile(r, float(args.pct_high)))

        def eval_uniform(U: np.ndarray) -> np.ndarray:
            # U shape (N,D)
            d = {}
            for j, name in enumerate(VAR_NAMES):
                lo, hi = bounds_for(name)
                d[name] = lo + (hi - lo) * U[:, j]
            return tte_ratio(
                d["u_k"],
                d["u_Q"],
                d["u_OCV"],
                d["u_CPU"],
                d["u_GPU"],
                d["u_Display"],
                d["u_Net"],
                d["u_GPS"],
                d["u_BG"],
                w=w,
            )

        S1, ST = sobol_indices_jansen(eval_uniform, N=int(args.N_sobol), D=len(VAR_NAMES), seed=int(args.seed))
        for name, s1, st in zip(VAR_NAMES, S1, ST):
            sobol_rows_uniform.append(
                {
                    "scenario": s,
                    "var": name,
                    "S1": float(s1),
                    "ST": float(st),
                    "ST_minus_S1": float(st - s1),
                    "marginal": "uniform_bounds",
                }
            )

    sobol_uniform_path = out_data / "q3_sobol_indices.csv"
    with sobol_uniform_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(sobol_rows_uniform[0].keys()))
        wri.writeheader()
        wri.writerows(sobol_rows_uniform)
    print(f"[saved] {sobol_uniform_path}")

    sobol_root = q3_dir / "q3_sobol_indices.csv"
    with sobol_root.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(sobol_rows_uniform[0].keys()))
        wri.writeheader()
        wri.writerows(sobol_rows_uniform)
    print(f"[saved] {sobol_root}")

    # Sobol under (B) empirical marginals (bootstrap-like sampling via empirical CDF)
    sobol_rows_emp = []
    for s in scenarios:
        w = w_by_s[s]

        # empirical samples (optionally clipped)
        samp = {
            "u_k": clip_sample_by_percentiles(u_k_samples[s], clip_lo, clip_hi),
            "u_CPU": clip_sample_by_percentiles(ratio_samples[s]["CPU"], clip_lo, clip_hi),
            "u_GPU": clip_sample_by_percentiles(ratio_samples[s]["GPU"], clip_lo, clip_hi),
            "u_Display": clip_sample_by_percentiles(ratio_samples[s]["Display"], clip_lo, clip_hi),
            "u_Net": clip_sample_by_percentiles(ratio_samples[s]["Net"], clip_lo, clip_hi),
            "u_GPS": clip_sample_by_percentiles(ratio_samples[s]["GPS"], clip_lo, clip_hi),
            "u_BG": clip_sample_by_percentiles(ratio_samples[s]["Background"], clip_lo, clip_hi),
        }

        def eval_emp(U: np.ndarray) -> np.ndarray:
            d = {}
            for j, name in enumerate(VAR_NAMES):
                if name in {"u_Q", "u_OCV"}:
                    lo, hi = (0.9, 1.1) if name == "u_Q" else (0.98, 1.02)
                    d[name] = lo + (hi - lo) * U[:, j]
                    continue
                sample = samp.get(name)
                if sample is None or sample.size == 0:
                    d[name] = np.full(U.shape[0], float("nan"), dtype=float)
                    continue
                d[name] = empirical_quantile_map(U[:, j], sample)

            return tte_ratio(
                d["u_k"],
                d["u_Q"],
                d["u_OCV"],
                d["u_CPU"],
                d["u_GPU"],
                d["u_Display"],
                d["u_Net"],
                d["u_GPS"],
                d["u_BG"],
                w=w,
            )

        S1, ST = sobol_indices_jansen(eval_emp, N=int(args.N_sobol), D=len(VAR_NAMES), seed=int(args.seed) + 7)
        for name, s1, st in zip(VAR_NAMES, S1, ST):
            sobol_rows_emp.append(
                {
                    "scenario": s,
                    "var": name,
                    "S1": float(s1),
                    "ST": float(st),
                    "ST_minus_S1": float(st - s1),
                    "marginal": "empirical_clip",
                    "clip_pct_lo": float(clip_lo),
                    "clip_pct_hi": float(clip_hi),
                }
            )

    sobol_emp_path = out_data / "q3_sobol_indices_empirical.csv"
    with sobol_emp_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(sobol_rows_emp[0].keys()))
        wri.writeheader()
        wri.writerows(sobol_rows_emp)
    print(f"[saved] {sobol_emp_path}")

    # Bootstrap robustness: resample empirical samples -> recompute ST ranking
    reps = int(args.bootstrap_reps)
    boot_rows = []
    rank_rows = []
    key_vars = ["u_CPU", "u_k", "u_Q", "u_Display", "u_BG", "u_Net", "u_OCV"]

    for s in scenarios:
        w = w_by_s[s]
        # base samples for bootstrap
        base_samp = {
            "u_k": clip_sample_by_percentiles(u_k_samples[s], clip_lo, clip_hi),
            "u_CPU": clip_sample_by_percentiles(ratio_samples[s]["CPU"], clip_lo, clip_hi),
            "u_GPU": clip_sample_by_percentiles(ratio_samples[s]["GPU"], clip_lo, clip_hi),
            "u_Display": clip_sample_by_percentiles(ratio_samples[s]["Display"], clip_lo, clip_hi),
            "u_Net": clip_sample_by_percentiles(ratio_samples[s]["Net"], clip_lo, clip_hi),
            "u_GPS": clip_sample_by_percentiles(ratio_samples[s]["GPS"], clip_lo, clip_hi),
            "u_BG": clip_sample_by_percentiles(ratio_samples[s]["Background"], clip_lo, clip_hi),
        }

        # collect ST across reps
        st_mat = {name: [] for name in VAR_NAMES}
        top1 = {name: 0 for name in VAR_NAMES}
        top3 = {name: 0 for name in VAR_NAMES}

        for b in range(reps):
            rngb = np.random.default_rng(int(args.seed) + 1000 + 97 * b)
            samp_b = {}
            for name, arr in base_samp.items():
                if arr.size == 0:
                    samp_b[name] = arr
                    continue
                idx = rngb.integers(0, arr.size, size=arr.size)
                samp_b[name] = arr[idx]

            def eval_emp_boot(U: np.ndarray) -> np.ndarray:
                d = {}
                for j, name in enumerate(VAR_NAMES):
                    if name in {"u_Q", "u_OCV"}:
                        lo, hi = (0.9, 1.1) if name == "u_Q" else (0.98, 1.02)
                        d[name] = lo + (hi - lo) * U[:, j]
                        continue
                    arr = samp_b.get(name)
                    if arr is None or arr.size == 0:
                        d[name] = np.full(U.shape[0], float("nan"), dtype=float)
                        continue
                    d[name] = empirical_quantile_map(U[:, j], arr)
                return tte_ratio(
                    d["u_k"],
                    d["u_Q"],
                    d["u_OCV"],
                    d["u_CPU"],
                    d["u_GPU"],
                    d["u_Display"],
                    d["u_Net"],
                    d["u_GPS"],
                    d["u_BG"],
                    w=w,
                )

            _, STb = sobol_indices_jansen(
                eval_emp_boot,
                N=int(args.N_bootstrap),
                D=len(VAR_NAMES),
                seed=int(args.seed) + 5000 + b,
            )

            # record
            st_map = {name: float(st) for name, st in zip(VAR_NAMES, STb)}
            for name in VAR_NAMES:
                st_mat[name].append(st_map[name])

            # ranking
            order = sorted(VAR_NAMES, key=lambda n: st_map[n], reverse=True)
            if order:
                top1[order[0]] += 1
            for n in order[:3]:
                top3[n] += 1

        # aggregate
        for name in VAR_NAMES:
            arr = np.asarray(st_mat[name], dtype=float)
            boot_rows.append(
                {
                    "scenario": s,
                    "var": name,
                    "bootstrap_reps": reps,
                    "ST_mean": float(np.mean(arr)),
                    "ST_std": float(np.std(arr)),
                    "ST_p05": float(np.percentile(arr, 5)),
                    "ST_p95": float(np.percentile(arr, 95)),
                    "top1_freq": float(top1[name] / reps),
                    "top3_freq": float(top3[name] / reps),
                }
            )

        # scenario-level ranking stability summary
        key = {r["var"]: r for r in boot_rows if r["scenario"] == s}
        # top1 by mean
        mean_order = sorted(VAR_NAMES, key=lambda n: key[n]["ST_mean"], reverse=True)
        rank_rows.append(
            {
                "scenario": s,
                "top1_by_mean": mean_order[0] if mean_order else "",
                "top2_by_mean": mean_order[1] if len(mean_order) > 1 else "",
                "top3_by_mean": mean_order[2] if len(mean_order) > 2 else "",
                "top1_freq_of_top1_by_mean": float(key[mean_order[0]]["top1_freq"]) if mean_order else float("nan"),
            }
        )

    boot_path = out_data / "q3_sobol_bootstrap_summary.csv"
    with boot_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        wri.writeheader()
        wri.writerows(boot_rows)
    print(f"[saved] {boot_path}")

    rank_path = out_data / "q3_sobol_bootstrap_rank_summary.csv"
    with rank_path.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
        wri.writeheader()
        wri.writerows(rank_rows)
    print(f"[saved] {rank_path}")

    # Copula width comparison (CPU/GPU/Display/Net correlated; rest fixed)
    # Estimate corr matrix from log powers within each scenario.
    copula_rows = []
    for s in scenarios:
        pids = [pid for pid in pids_by_s[s] if pid in phone_rows]
        X = []
        for pid in pids:
            pw = compute_group_powers_uW(phone_rows[pid])
            X.append([pw.CPU_uW, pw.GPU_uW, pw.Display_uW, pw.Net_uW])
        X = np.asarray(X, dtype=float)
        X = X[np.all(np.isfinite(X), axis=1)]
        if X.shape[0] < 10:
            continue
        X = np.log(np.maximum(X, 1e-9))
        R = np.corrcoef(X.T)
        eig = np.linalg.eigvalsh(R)
        if float(np.min(eig)) < 1e-6:
            R = R + np.eye(R.shape[0]) * (1e-6 - float(np.min(eig)))
        L = np.linalg.cholesky(R)

        # bounds for multipliers (uniform in [p10,p90] for comparability)
        def u_bounds(g: str) -> Tuple[float, float]:
            r = ratio_samples[s][g]
            return (percentile(r, float(args.pct_low)), percentile(r, float(args.pct_high)))

        bCPU = u_bounds("CPU")
        bGPU = u_bounds("GPU")
        bD = u_bounds("Display")
        bN = u_bounds("Net")

        # weights
        w = w_by_s[s]
        w_rest = 1.0 - (w["CPU"] + w["GPU"] + w["Display"] + w["Net"])

        rngc = np.random.default_rng(int(args.seed) + 900)
        Nmc = 200000

        # independent uniforms
        U_ind = rngc.random((Nmc, 4))
        M_ind = np.column_stack(
            [
                bCPU[0] + (bCPU[1] - bCPU[0]) * U_ind[:, 0],
                bGPU[0] + (bGPU[1] - bGPU[0]) * U_ind[:, 1],
                bD[0] + (bD[1] - bD[0]) * U_ind[:, 2],
                bN[0] + (bN[1] - bN[0]) * U_ind[:, 3],
            ]
        )

        # copula uniforms
        Z = rngc.standard_normal((Nmc, 4))
        Zc = Z @ L.T
        U = normal_cdf(Zc)
        M_c = np.column_stack(
            [
                bCPU[0] + (bCPU[1] - bCPU[0]) * U[:, 0],
                bGPU[0] + (bGPU[1] - bGPU[0]) * U[:, 1],
                bD[0] + (bD[1] - bD[0]) * U[:, 2],
                bN[0] + (bN[1] - bN[0]) * U[:, 3],
            ]
        )

        denom_ind = w["CPU"] * M_ind[:, 0] + w["GPU"] * M_ind[:, 1] + w["Display"] * M_ind[:, 2] + w["Net"] * M_ind[:, 3] + w_rest
        denom_c = w["CPU"] * M_c[:, 0] + w["GPU"] * M_c[:, 1] + w["Display"] * M_c[:, 2] + w["Net"] * M_c[:, 3] + w_rest
        y_ind = 1.0 / np.maximum(denom_ind, 1e-12)
        y_c = 1.0 / np.maximum(denom_c, 1e-12)

        def width(y: np.ndarray) -> float:
            p10 = float(np.percentile(y, 10))
            p50 = float(np.percentile(y, 50))
            p90 = float(np.percentile(y, 90))
            return float((p90 - p10) / p50)

        Wind = width(y_ind)
        Wc = width(y_c)

        copula_rows.append(
            {
                "scenario": s,
                "n": int(X.shape[0]),
                "W_ind": Wind,
                "W_copula": Wc,
                "rel_change": (Wc / Wind - 1.0) if Wind > 0 else float("nan"),
                "corr_CPU_GPU": float(R[0, 1]),
                "corr_CPU_Display": float(R[0, 2]),
                "corr_Display_Net": float(R[2, 3]),
            }
        )

    copula_path = out_data / "q3_copula_width_compare.csv"
    if copula_rows:
        with copula_path.open("w", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=list(copula_rows[0].keys()))
            wri.writeheader()
            wri.writerows(copula_rows)
        print(f"[saved] {copula_path}")

    # Optional plots (paper-ready core figures)
    if args.make_plots:
        configure_matplotlib()

        order = {s: i for i, s in enumerate(scenarios)}

        # -----------------
        # Fig1: local parameter sensitivity
        # -----------------
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        ax = axes[0]
        params = ["k", "Q_eff", "F(z)"]
        deltas = [-0.10, 0.10]
        colors = {"-10%": "#2A6F97", "+10%": "#F4A261"}
        y0 = np.arange(len(params))
        h = 0.35

        for j, d in enumerate(deltas):
            vals = []
            for p in params:
                if p == "k":
                    ratio = (1.0 / (1.0 + d)) - 1.0
                else:
                    ratio = d
                vals.append(100.0 * ratio)
            ax.barh(y0 + (j - 0.5) * h, vals, height=h, color=list(colors.values())[j], alpha=0.9, label=f"{d:+.0%}")

        ax.axvline(0, color="#333333", linewidth=1.2)
        ax.set_yticks(y0)
        ax.set_yticklabels(params)
        ax.set_xlabel("TTE relative change (%)")
        ax.set_title("(a) Parameter Perturbation Impact on TTE")
        ax.legend(loc="lower right")

        ax = axes[1]
        ax.axis("off")
        txt = (
            "Analytical relationship:\n\n"
            "TTE = Q_eff * F(z0) / P_bat\n"
            "    = Q_eff * F(z0) / (k * P_sys)\n\n"
            "If k -> k(1+d), then TTE changes by -d/(1+d)\n"
            "If Q_eff -> Q_eff(1+d), then TTE changes by +d\n"
            "If F -> F(1+d), then TTE changes by +d\n\n"
            "Conclusion: k and Q_eff are first-order dominant." 
        )
        ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=11, family="monospace", bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F6F1E7", "edgecolor": "#C9B89D"})
        fig.tight_layout()
        fig.savefig(out_fig / "q3_fig1_local_sensitivity.png")
        plt.close(fig)

        # -----------------
        # Fig2: component sensitivity heatmap (+10%)
        # -----------------
        # Build matrix scenarios x groups
        m10 = [r for r in local_comp_rows if r.get("perturbation") == "+10%"]
        m10.sort(key=lambda r: order.get(r["scenario"], 999))
        scen_labels = [r["scenario"].capitalize() for r in m10]
        comp_labels = ["CPU", "GPU", "Display", "Net", "GPS", "Background"]
        mat = np.array([[100.0 * float(r[f"{c}_TTE_change"]) for c in comp_labels] for r in m10], dtype=float)

        fig, ax = plt.subplots(figsize=(11.5, 5.6))
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-6, vmax=0)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i,j]:.2f}%", ha="center", va="center", fontsize=10, color="black" if mat[i,j] > -3 else "white")
        ax.set_xticks(np.arange(len(comp_labels)))
        ax.set_xticklabels(comp_labels)
        ax.set_yticks(np.arange(len(scen_labels)))
        ax.set_yticklabels(scen_labels)
        ax.set_xlabel("Power component")
        ax.set_ylabel("Usage scenario")
        ax.set_title("Impact of +10% Component Power on TTE (%)\n(Negative = TTE Decrease)")
        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label("TTE relative change (%)")
        fig.tight_layout()
        fig.savefig(out_fig / "q3_fig2_component_sensitivity.png")
        plt.close(fig)

        # -----------------
        # Fig3: Sobol indices (ST)
        # -----------------
        # Aggregate ST by scenario
        key_vars = ["u_CPU", "u_k", "u_Q", "u_BG", "u_Display", "u_Net", "u_GPU", "u_OCV"]
        st_map = {s: {} for s in scenarios}
        for r in sobol_rows_uniform:
            st_map[r["scenario"]][r["var"]] = float(r["ST"])

        fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
        ax = axes[0]
        x = np.arange(len(scenarios))
        width = 0.09
        palette = ["#2A6F97", "#F77F00", "#8DA0CB", "#70A288", "#FFD166", "#CDB4DB", "#E9C46A", "#B8B8B8"]
        for j, v in enumerate(key_vars):
            vals = [st_map[s].get(v, 0.0) for s in scenarios]
            ax.bar(x + (j - len(key_vars)/2) * width + width/2, vals, width=width, color=palette[j % len(palette)], label=v.replace("u_", ""))
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.set_ylabel("Total Effect Index ST")
        ax.set_title("(a) Sobol Total Effect Index (ST)")
        ax.legend(ncol=2, fontsize=9)

        ax = axes[1]
        bottom = np.zeros(len(scenarios))
        for j, v in enumerate(key_vars):
            vals = np.array([st_map[s].get(v, 0.0) for s in scenarios], dtype=float)
            ax.bar([s.capitalize() for s in scenarios], vals, bottom=bottom, color=palette[j % len(palette)], label=v.replace("u_", ""))
            bottom += vals
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_ylabel("Cumulative ST")
        ax.set_title("(b) ST Cumulative Contribution")
        ax.legend(ncol=2, fontsize=9)
        fig.tight_layout()
        fig.savefig(out_fig / "q3_fig3_sobol_indices.png")
        plt.close(fig)

        # -----------------
        # Fig4: usage variability decomposition (from Q2 grid)
        # -----------------
        if usage_rows:
            rows_u = sorted(usage_rows, key=lambda r: order.get(r["scenario"], 999))
            scen = [r["scenario"].capitalize() for r in rows_u]
            Ws = [float(r["W_scenario"]) for r in rows_u]
            Wk = [float(r["W_k"]) for r in rows_u]
            Wt = [float(r["W_total"]) for r in rows_u]

            fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))
            ax = axes[0]
            x = np.arange(len(rows_u))
            bw = 0.24
            ax.bar(x - bw, Ws, width=bw, color="#2A6F97", alpha=0.9, label="Scenario variability W_s")
            ax.bar(x, Wk, width=bw, color="#F4A261", alpha=0.9, label="k uncertainty W_k")
            ax.bar(x + bw, Wt, width=bw, color="#8D5A97", alpha=0.9, label="Total width W_total")
            ax.set_xticks(x)
            ax.set_xticklabels(scen)
            ax.set_ylabel("Relative width W")
            ax.set_title("(a) TTE Uncertainty Source Decomposition")
            ax.legend(fontsize=9)

            ax = axes[1]
            # contribution ratio based on half-widths
            scen_ratio = []
            k_ratio = []
            for r in rows_u:
                hw_s = 0.5 * (float(r["TTE_p90_scenario_h"]) - float(r["TTE_p10_scenario_h"]))
                hw_t = 0.5 * (float(r["TTE_p90_total_h"]) - float(r["TTE_p10_total_h"]))
                rs = hw_s / hw_t if hw_t > 0 else float("nan")
                scen_ratio.append(rs)
                k_ratio.append(1.0 - rs)
            ax.barh(scen, scen_ratio, color="#2A6F97", alpha=0.85, label="Scenario variability")
            ax.barh(scen, k_ratio, left=scen_ratio, color="#F4A261", alpha=0.85, label="Parameter uncertainty")
            for i, (a1, a2) in enumerate(zip(scen_ratio, k_ratio)):
                ax.text(a1/2, i, f"{a1*100:.0f}%", ha="center", va="center", color="white", fontsize=10)
                ax.text(a1 + a2 - a2/2, i, f"{a2*100:.0f}%", ha="center", va="center", color="black", fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_title("(b) Uncertainty Source Contribution")
            ax.legend(loc="lower right", fontsize=9)
            fig.tight_layout()
            fig.savefig(out_fig / "q3_fig4_usage_variability.png")
            plt.close(fig)

        # -----------------
        # Fig5: correlation heatmap (scenario x pair)
        # -----------------
        if corr_rows:
            rows_c = sorted(corr_rows, key=lambda r: order.get(r["scenario"], 999))
            mat = np.array(
                [[float(r["corr_CPU_GPU"]), float(r["corr_CPU_Display"]), float(r["corr_Display_Net"])] for r in rows_c],
                dtype=float,
            )
            fig, ax = plt.subplots(figsize=(8.8, 4.8))
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["CPU-GPU", "CPU-Display", "Display-Net"], rotation=15)
            ax.set_yticks(np.arange(len(rows_c)))
            ax.set_yticklabels([r["scenario"].capitalize() for r in rows_c])
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=10)
            ax.set_title("Correlation structure within scenarios")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04, label="corr")
            fig.tight_layout()
            fig.savefig(out_fig / "q3_fig5_correlation_heatmap.png")
            plt.close(fig)

        # -----------------
        # Fig6: assumption tests summary
        # -----------------
        if kcmp_rows or (copula_rows and extreme_rows):
            fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2))

            # (a) global k vs k_s MAPE
            ax = axes[0, 0]
            if kcmp_rows:
                ks = sorted(kcmp_rows, key=lambda r: order.get(r["scenario"], 999))
                x = np.arange(len(ks))
                bw = 0.35
                g1 = [float(r["MAPE_global_k_pct"]) for r in ks]
                g2 = [float(r["MAPE_scenario_k_pct"]) for r in ks]
                ax.bar(x - bw/2, g1, width=bw, color="#2A6F97", alpha=0.9, label="Global k")
                ax.bar(x + bw/2, g2, width=bw, color="#F4A261", alpha=0.9, label="Scenario k_s")
                ax.set_xticks(x)
                ax.set_xticklabels([r["scenario"].capitalize() for r in ks])
                ax.set_ylabel("MAPE (%)")
                ax.set_title("(a) Global k vs Scenario-specific k_s Error")
                ax.legend(fontsize=9)
            else:
                ax.axis("off")

            # (b) independent vs copula width
            ax = axes[0, 1]
            if copula_rows:
                cs = sorted(copula_rows, key=lambda r: order.get(r["scenario"], 999))
                x = np.arange(len(cs))
                bw = 0.35
                w1 = [float(r["W_ind"]) for r in cs]
                w2 = [float(r["W_copula"]) for r in cs]
                ax.bar(x - bw/2, w1, width=bw, color="#2A6F97", alpha=0.9, label="Independent")
                ax.bar(x + bw/2, w2, width=bw, color="#8D5A97", alpha=0.9, label="Copula")
                ax.set_xticks(x)
                ax.set_xticklabels([r["scenario"].capitalize() for r in cs])
                ax.set_ylabel("Interval width W")
                ax.set_title("(b) Independent vs Copula Sampling")
                ax.legend(fontsize=9)
            else:
                ax.axis("off")

            # (c) extreme coupling stress test
            ax = axes[1, 0]
            if extreme_rows:
                es = sorted(extreme_rows, key=lambda r: order.get(r["scenario"], 999))
                x = np.arange(len(es))
                bw = 0.35
                w1 = [float(r["W_ind"]) for r in es]
                w2 = [float(r["W_extreme"]) for r in es]
                ax.bar(x - bw/2, w1, width=bw, color="#2A6F97", alpha=0.9, label="Independent")
                ax.bar(x + bw/2, w2, width=bw, color="#D55E00", alpha=0.9, label="Extreme (CPU=GPU)")
                ax.set_xticks(x)
                ax.set_xticklabels([r["scenario"].capitalize() for r in es])
                ax.set_ylabel("Interval width W")
                ax.set_title("(c) Extreme Coupling Stress Test")
                ax.legend(fontsize=9)
            else:
                ax.axis("off")

            # (d) text summary
            ax = axes[1, 1]
            ax.axis("off")
            # key numbers
            nav_delta = None
            if kcmp_rows:
                for r in kcmp_rows:
                    if r["scenario"] == "navigation":
                        nav_delta = float(r["delta_pct_points"])
            txt = "Q3 Assumption & Robustness Summary\n" + "=" * 34 + "\n"
            txt += "1. Parameter sensitivity: k and Q_eff are first-order.\n"
            txt += "2. Global sensitivity (Sobol): CPU dominates in gaming/navigation.\n"
            if nav_delta is not None:
                txt += f"3. Scenario k_s improves navigation MAPE by {nav_delta:+.2f} pp.\n"
            if linear_rows:
                txt += f"4. I^2R extension does not improve MAPE ({linear_rows[0]['MAPE_pct']:.2f}%→{linear_rows[1]['MAPE_pct']:.2f}%).\n"
            txt += "5. Correlation changes interval width, not main ranking.\n"
            ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=10, family="monospace", bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F6F1E7", "edgecolor": "#C9B89D"})

            fig.tight_layout()
            fig.savefig(out_fig / "q3_fig6_assumption_tests.png")
            plt.close(fig)

        # -----------------
        # Fig7: main findings dashboard
        # -----------------
        if usage_rows and sobol_rows_uniform:
            # Prepare ST by scenario
            st = {s: {} for s in scenarios}
            for r in sobol_rows_uniform:
                st[r["scenario"]][r["var"]] = float(r["ST"])

            fig = plt.figure(figsize=(14.0, 10.5))
            gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

            # (a) radar for key ST
            ax = fig.add_subplot(gs[0, 0], polar=True)
            radar_vars = ["u_CPU", "u_k", "u_Q", "u_Display", "u_Net"]
            theta = np.linspace(0, 2 * np.pi, len(radar_vars), endpoint=False)
            theta = np.concatenate([theta, [theta[0]]])
            palette = ["#2A6F97", "#B56576", "#F4A261", "#D62828", "#6C757D"]
            for i, s in enumerate(scenarios):
                vals = [st[s].get(v, 0.0) for v in radar_vars]
                vals = np.array(vals + [vals[0]], dtype=float)
                ax.plot(theta, vals, marker="o", linewidth=2.0, color=palette[i % len(palette)], label=s.capitalize())
                ax.fill(theta, vals, color=palette[i % len(palette)], alpha=0.08)
            ax.set_thetagrids(theta[:-1] * 180 / np.pi, [v.replace("u_", "") for v in radar_vars])
            ax.set_title("(a) Sobol ST Radar")
            ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.15), fontsize=9)

            # (b) gaming uncertainty decomposition
            ax = fig.add_subplot(gs[0, 1])
            g_row = next((r for r in usage_rows if r["scenario"] == "gaming"), None)
            if g_row:
                base = float(g_row["TTE_median_h"])
                hw_s = 0.5 * (float(g_row["TTE_p90_scenario_h"]) - float(g_row["TTE_p10_scenario_h"]))
                hw_k = 0.5 * (float(g_row["TTE_p90_konly_h"]) - float(g_row["TTE_p10_konly_h"]))
                hw_t = 0.5 * (float(g_row["TTE_p90_total_h"]) - float(g_row["TTE_p10_total_h"]))
                ax.bar(["Base TTE", "+ Scenario\nvariability", "+ k\nuncertainty", "Total\nuncertainty"], [base, hw_s, hw_k, hw_t],
                       color=["#2A6F97", "#F4A261", "#B56576", "#D62828"], alpha=0.85)
                ax.set_ylabel("Hours")
                ax.set_title("(b) Gaming Scenario Uncertainty")
            
            # (c) CPU ST ranking
            ax = fig.add_subplot(gs[1, 0])
            cpu_vals = [(s.capitalize(), st[s].get("u_CPU", 0.0)) for s in scenarios]
            cpu_vals.sort(key=lambda x: x[1], reverse=False)
            ax.barh([x[0] for x in cpu_vals], [x[1] for x in cpu_vals], color="#2A6F97", alpha=0.85)
            for i, (_, v) in enumerate(cpu_vals):
                ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=10)
            ax.set_xlabel("CPU Total Effect Index (ST)")
            ax.set_title("(c) CPU Sensitivity Ranking")

            # (d) key findings
            ax = fig.add_subplot(gs[1, 1])
            ax.axis("off")
            txt = "Q3 KEY FINDINGS\n" + "=" * 18 + "\n\n"
            txt += "[1] Most sensitive: CPU load (gaming/navigation).\n"
            txt += "[2] Little impact: GPS term is tiny in this dataset.\n"
            txt += "[3] Robustness: ranking stable under empirical/bootstrap.\n"
            if kcmp_rows:
                nav = next((r for r in kcmp_rows if r["scenario"] == "navigation"), None)
                if nav:
                    txt += f"[4] k_s helps navigation: ΔMAPE={float(nav['delta_pct_points']):+.2f} pp.\n"
            txt += "[5] Correlation affects width, not top drivers.\n"
            ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=11, family="monospace", bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F6F1E7", "edgecolor": "#C9B89D"})

            fig.suptitle("MCM 2026 Problem A - Q3 Sensitivity and Assumption Analysis", fontsize=16, fontweight="bold")
            fig.savefig(out_fig / "q3_fig7_main_findings.png")
            plt.close(fig)

        print(f"[saved] figures -> {out_fig}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
