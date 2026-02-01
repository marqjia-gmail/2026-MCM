#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reproduce key numeric results for 2026 MCM Problem A draft (no third-party deps).

Default inputs (relative to repo root):
  - AndroWatts aggregated: mcm2026参考/A题数据/2026美赛A题锂电池原始数据集！/open_data/material/res_test/aggregated.csv
  - Battery state table:  mcm2026参考/A题数据/MCM2026_battery_state_table.csv
  - Master modeling table: mcm2026参考/A题数据/MCM2026A题锂电池数据表：master_modeling_table.csv

Examples:
  python3 2026-MCM/problemA_reproduce.py
  python3 2026-MCM/problemA_reproduce.py --state D3_Cell01_new --write-soc 2026-MCM/soc_curves.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from typing import Iterable, List, Dict, Tuple, Optional


DEFAULT_AGGREGATED = (
    "mcm2026参考/A题数据/2026美赛A题锂电池原始数据集！/open_data/material/res_test/aggregated.csv"
)
DEFAULT_BATTERY_STATE = "mcm2026参考/A题数据/MCM2026_battery_state_table.csv"
DEFAULT_MASTER = "mcm2026参考/A题数据/MCM2026A题锂电池数据表：master_modeling_table.csv"


def median(xs: List[float]) -> float:
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        raise ValueError("median() of empty list")
    m = n // 2
    if n % 2 == 1:
        return xs[m]
    return 0.5 * (xs[m - 1] + xs[m])


def percentile(xs: List[float], p: float) -> float:
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0,1]")
    xs = sorted(xs)
    if not xs:
        raise ValueError("percentile() of empty list")
    idx = int(p * (len(xs) - 1))
    return xs[idx]


@dataclass(frozen=True)
class LinFit:
    intercept: float
    slope: float
    r2: float
    n: int


def linfit(x: List[float], y: List[float]) -> LinFit:
    if len(x) != len(y):
        raise ValueError("x and y length mismatch")
    n = len(x)
    if n < 2:
        raise ValueError("not enough points")
    sx = sum(x)
    sy = sum(y)
    sxx = sum(v * v for v in x)
    sxy = sum(v * yy for v, yy in zip(x, y))
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        raise ValueError("singular fit")
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    mean_y = sy / n
    ss_tot = sum((yy - mean_y) ** 2 for yy in y)
    ss_res = sum((yy - (intercept + slope * xx)) ** 2 for xx, yy in zip(x, y))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return LinFit(intercept=intercept, slope=slope, r2=r2, n=n)


@dataclass(frozen=True)
class BatteryState:
    state_id: str
    q_eff_c: float
    ocv: Tuple[float, float, float, float, float, float]


def read_battery_state_table(path: str) -> Dict[str, BatteryState]:
    out: Dict[str, BatteryState] = {}
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            state_id = row["battery_state_id"]
            ocv = tuple(float(row[f"ocv_c{k}"]) for k in range(6))  # type: ignore[misc]
            out[state_id] = BatteryState(
                state_id=state_id,
                q_eff_c=float(row["Q_eff_C"]),
                ocv=ocv,  # type: ignore[arg-type]
            )
    return out


def uoc_poly(z: float, c: Tuple[float, float, float, float, float, float]) -> float:
    z = max(0.0, min(1.0, float(z)))
    return sum(c[k] * (z ** k) for k in range(6))


def estimate_kappa(master_csv: str, state_id: str) -> Tuple[float, float, float]:
    ratios: List[float] = []
    with open(master_csv, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("battery_state_id") != state_id:
                continue
            try:
                p_uw = float(row["P_total_uW"])
                i_a = float(row["I_obs_A"])
                soc0 = float(row["soc0"])
                c = tuple(float(row[f"ocv_c{k}"]) for k in range(6))  # type: ignore[misc]
            except Exception:
                continue
            if p_uw <= 0 or i_a <= 0:
                continue
            ratios.append(i_a * uoc_poly(soc0, c) / (p_uw * 1e-6))
    if not ratios:
        raise RuntimeError(f"No valid rows found for state_id={state_id}")
    return percentile(ratios, 0.10), median(ratios), percentile(ratios, 0.90)


def component_stats_uw(aggregated_csv: str, cols: List[str]) -> Dict[str, Dict[str, float]]:
    values: Dict[str, List[float]] = {c: [] for c in cols}
    with open(aggregated_csv, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            for c in cols:
                try:
                    values[c].append(float(row[c]))
                except Exception:
                    continue
    out: Dict[str, Dict[str, float]] = {}
    for c in cols:
        arr = values[c]
        if not arr:
            out[c] = {"n": 0}
            continue
        out[c] = {
            "n": float(len(arr)),
            "mean": sum(arr) / len(arr),
            "median": median(arr),
            "p90": percentile(arr, 0.90),
        }
    return out


def fit_from_aggregated(
    aggregated_csv: str, y_col: str, x_col: str, x_transform=None
) -> LinFit:
    x: List[float] = []
    y: List[float] = []
    with open(aggregated_csv, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                yy = float(row[y_col])
                xx = float(row[x_col])
            except Exception:
                continue
            if x_transform is not None:
                xx = x_transform(xx)
            x.append(xx)
            y.append(yy)
    return linfit(x, y)


def current_from_power(u: float, vp: float, r0: float, p_bat: float) -> float:
    ueff = max(u - vp, 1e-6)
    disc = ueff * ueff - 4.0 * r0 * p_bat
    if disc < 0:
        p_bat = 0.999 * (ueff * ueff) / (4.0 * r0)
        disc = ueff * ueff - 4.0 * r0 * p_bat
    i = (ueff - math.sqrt(max(disc, 0.0))) / (2.0 * r0)
    return max(i, 0.0)


def simulate_constant_power(
    state: BatteryState,
    p_load_w: float,
    eta: float = 0.9,
    r0: float = 0.07,
    r1: float = 0.02,
    c1: float = 2000.0,
    z0: float = 1.0,
    z_min: float = 0.05,
    dt: float = 1.0,
    sample_every_s: int = 600,
    tmax_s: int = 24 * 3600,
) -> Tuple[float, List[Tuple[float, float, float, float]]]:
    z = z0
    vp = 0.0
    t = 0.0
    series: List[Tuple[float, float, float, float]] = []
    while t < tmax_s and z > z_min:
        u = uoc_poly(z, state.ocv)
        p_bat = p_load_w / eta
        i = current_from_power(u, vp, r0, p_bat)
        dvp = (-vp / (r1 * c1) + i / c1)
        dz = -i / state.q_eff_c
        vp += dvp * dt
        z += dz * dt
        t += dt
        if int(t) % sample_every_s == 0:
            v = u - vp - i * r0
            series.append((t / 3600.0, z, v, i))
    return t / 3600.0, series


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregated", default=DEFAULT_AGGREGATED)
    ap.add_argument("--battery-state", default=DEFAULT_BATTERY_STATE)
    ap.add_argument("--master", default=DEFAULT_MASTER)
    ap.add_argument("--state", default="D3_Cell01_new")
    ap.add_argument("--write-soc", default="")
    args = ap.parse_args()

    states = read_battery_state_table(args.battery_state)
    if args.state not in states:
        raise SystemExit(f"state not found: {args.state}")

    print("=== kappa_P calibration (master table) ===")
    k10, k50, k90 = estimate_kappa(args.master, args.state)
    print("state:", args.state)
    print("kappa_P p10:", k10)
    print("kappa_P median:", k50)
    print("kappa_P p90:", k90)
    print()

    print("=== component stats (aggregated.csv) ===")
    cols = [
        "Display_ENERGY_UW",
        "CPU_BIG_ENERGY_UW",
        "CPU_MID_ENERGY_UW",
        "CPU_LITTLE_ENERGY_UW",
        "GPU_ENERGY_UW",
        "WLANBT_ENERGY_UW",
        "CELLULAR_ENERGY_UW",
        "GPS_ENERGY_UW",
    ]
    stats = component_stats_uw(args.aggregated, cols)
    for c in cols:
        s = stats[c]
        if s.get("n", 0) == 0:
            continue
        print(c, "mean", s["mean"], "median", s["median"], "p90", s["p90"])
    print()

    print("=== linear fits (aggregated.csv) ===")
    disp = fit_from_aggregated(args.aggregated, "Display_ENERGY_UW", "Brightness")
    print("Display_ENERGY_UW ~ a0 + a1*Brightness:", disp)

    big = fit_from_aggregated(args.aggregated, "CPU_BIG_ENERGY_UW", "CPU_BIG_FREQ_KHz")
    print("CPU_BIG_ENERGY_UW ~ b0 + b1*f_big_kHz:", big)

    mid = fit_from_aggregated(args.aggregated, "CPU_MID_ENERGY_UW", "CPU_MID_FREQ_KHz")
    print("CPU_MID_ENERGY_UW ~ b0 + b1*f_mid_kHz:", mid)

    little = fit_from_aggregated(args.aggregated, "CPU_LITTLE_ENERGY_UW", "CPU_LITTLE_FREQ_KHz")
    print("CPU_LITTLE_ENERGY_UW ~ b0 + b1*f_little_kHz:", little)

    gpu = fit_from_aggregated(args.aggregated, "GPU_ENERGY_UW", "GPU0_FREQ")
    print("GPU_ENERGY_UW ~ b0 + b1*GPU0_FREQ:", gpu)

    wlan = fit_from_aggregated(
        args.aggregated,
        "WLANBT_ENERGY_UW",
        "TOTAL_DATA_WIFI_BYTES",
        x_transform=lambda b: b / 1e6,  # MB
    )
    print("WLANBT_ENERGY_UW ~ b0 + b1*(WiFi_MB):", wlan)
    print()

    if args.write_soc:
        print("=== writing SOC curve samples ===")
        state = states[args.state]
        # representative loads in W (feel free to modify)
        loads = [("low", 2.12), ("med", 2.95), ("high", 4.48)]
        with open(args.write_soc, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "t_h", "soc", "V", "I_A"])
            for name, p in loads:
                tte, series = simulate_constant_power(state, p)
                for t_h, soc, v, i_a in series:
                    w.writerow([name, f"{t_h:.4f}", f"{soc:.6f}", f"{v:.6f}", f"{i_a:.6f}"])
                print(name, "P_load_W", p, "TTE_h", tte, "n_points", len(series))
        print("wrote:", args.write_soc)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

