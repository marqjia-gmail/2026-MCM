r"""q2_tte_predictions.py

MCM 2026 Problem A - Question 2
Time-to-Empty (TTE) Predictions with Uncertainty Quantification

================================================================================
核心思路 (Core Approach)
================================================================================
1. 模型：沿用 Q1 的机理模型，使用解析 TTE 公式
   - TTE = Q_eff(T,SOH) * F(z0) / P_bat
   - 其中 F(z) = ∫_0^z OCV(ξ)dξ 是 OCV 多项式的积分

2. 求解：多维度批量计算
   - 多个初始 SOC 水平 (z0 = 1.0, 0.8, 0.5, 0.25)
   - 多个使用场景 (待机、浏览、视频、游戏、导航)
   - 多个电池老化状态 (new, old, eol)
   - 可选的温度变化

3. 分析：
   - 与 t_empty_h_est 基线对比验证
   - 量化不确定性（场景内采样 + k 系数分布）
   - 识别耗电驱动因素

================================================================================
重要说明 (Important Clarifications - 继承自 Q1)
================================================================================
- I_obs_A 是 AndroWatts 的放电电流**代理**（proxy），是测试窗口内的聚合值。
  我们将其解释为测试窗口内的**平均电流尺度**（mean-current scale），
  因此 k_i = (I_obs * OCV(soc0)) / P_sys 是**有效平均**系统-电池耦合系数，
  而非瞬时耦合系数。

- 解析 TTE 公式依赖 F(z)=∫OCV 的反演。这要求 F 严格递增，即 OCV(z)>0 对所有 z∈[0,1]。
  我们在 Q1 中验证了所有电池状态的 OCV 正性（positivity）。
  OCV 本身不要求单调（monotone），但我们也报告了单调性违规作为物理合理性检查。

================================================================================
输出 (Outputs)
================================================================================
- q2_data/*.csv: TTE 预测结果、验证数据、驱动因素分析
- q2_figures/*.png: 8 张核心可视化图

================================================================================
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib.patches as mpatches


# =============================================================================
# 基础工具函数 (Utility Functions)
# =============================================================================


def safe_float(x: object, default: float = 0.0) -> float:
    """
    安全地将字符串转换为浮点数。
    处理空值、NaN、None 等情况，返回默认值。

    Args:
        x: 待转换的字符串
        default: 转换失败时的默认值

    Returns:
        转换后的浮点数，或默认值
    """
    if x is None:
        return default
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null", ""}:
        return default
    try:
        return float(s)
    except Exception:
        return default


def percentile(x: np.ndarray, p: float) -> float:
    """
    计算百分位数，容忍空数组。

    Args:
        x: 输入数组
        p: 百分位 (0-100)

    Returns:
        百分位值，空数组返回 NaN
    """
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, p))


def ensure_dir(path: Path) -> None:
    """确保目录存在，不存在则创建。"""
    path.mkdir(parents=True, exist_ok=True)


def clamp(x: float, lo: float, hi: float) -> float:
    """将数值限制在 [lo, hi] 范围内。"""
    return float(min(max(x, lo), hi))


def summarize_scalar(x: np.ndarray) -> dict:
    """
    计算标量数组的统计摘要。

    Returns:
        包含 n, mean, std, p10, p50, p90, min, max 的字典
    """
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


def regression_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    """Compute MAE / MAPE / RMSE and a few supporting stats.

    All metrics are computed on valid entries where y_true>0 and both finite.
    - MAE: mean absolute error (same units as y)
    - MAPE: mean absolute percentage error (unitless; multiply by 100 for %)
    - RMSE: root mean squared error (same units as y)
    """
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    m = np.isfinite(y_pred) & np.isfinite(y_true) & (y_true > 0)
    yp = y_pred[m]
    yt = y_true[m]
    if yp.size == 0:
        return {
            "n": 0,
            "mae": float("nan"),
            "mape": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "median_ae": float("nan"),
        }
    err = yp - yt
    ae = np.abs(err)
    se = err**2
    pe = ae / yt
    return {
        "n": int(yp.size),
        "mae": float(np.mean(ae)),
        "mape": float(np.mean(pe)),
        "rmse": float(np.sqrt(np.mean(se))),
        "bias": float(np.mean(err)),
        "median_ae": float(np.median(ae)),
    }


def group_metrics(rows: List[dict], *, group_key: str, pred_key: str, true_key: str) -> List[dict]:
    """Compute regression metrics by groups.

    Returns a list of dict rows: group_value + MAE/MAPE/RMSE.
    """
    groups = {}
    for r in rows:
        g = str(r.get(group_key, ""))
        groups.setdefault(g, []).append(r)

    out = []
    for g, rs in groups.items():
        y_pred = np.array([safe_float(x.get(pred_key), float("nan")) for x in rs], dtype=float)
        y_true = np.array([safe_float(x.get(true_key), float("nan")) for x in rs], dtype=float)
        m = regression_metrics(y_pred, y_true)
        out.append({
            "group_key": group_key,
            "group_value": g,
            "n": m["n"],
            "MAE_h": m["mae"],
            "MAPE": m["mape"],
            "RMSE_h": m["rmse"],
            "bias_h": m["bias"],
            "median_AE_h": m["median_ae"],
        })
    # Sort: biggest n first, then by error
    out.sort(key=lambda r: (-int(r["n"]), float(r["MAPE"]) if np.isfinite(float(r["MAPE"])) else 1e9))
    return out


# =============================================================================
# Matplotlib 配置 (解决中文和负号显示问题)
# =============================================================================


def configure_matplotlib() -> None:
    """
    配置 matplotlib 以支持：
    1. 中文字体显示
    2. 负号正确渲染
    3. 论文级别的清晰样式
    """
    # 设置清晰、适合论文的样式
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.titlesize": 13,
        "legend.frameon": False,
        # 关键：修复负号显示问题
        "axes.unicode_minus": False,
    })

    # 中文字体候选链（macOS 优先，兼容 Windows/Linux）
    candidates = [
        "PingFang SC",      # macOS
        "Songti SC",        # macOS
        "Heiti SC",         # macOS
        "STHeiti",          # macOS legacy
        "Microsoft YaHei",  # Windows
        "SimHei",           # Windows
        "Noto Sans CJK SC", # Linux / cross-platform
        "Arial Unicode MS", # fallback
    ]

    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = None
    for c in candidates:
        if c in available:
            chosen = c
            break

    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen]
        print(f"[matplotlib] 使用中文字体: {chosen}")
    else:
        print("[matplotlib] 警告: 未找到中文字体，中文标签可能无法正确显示")
        print(f"[matplotlib] 可用字体数量: {len(available)}")


def maybe_show(fig: matplotlib.figure.Figure) -> None:
    """
    尝试显示图形。如果后端是非交互式的（如 Agg），则跳过显示。
    图形始终会保存到文件。
    """
    backend = matplotlib.get_backend().lower()
    if "agg" in backend:
        print(f"[matplotlib] 后端 '{matplotlib.get_backend()}' 非交互式，跳过 plt.show()")
        return
    try:
        fig.show()
        plt.show(block=False)
        plt.pause(0.3)
    except Exception as e:
        print(f"[matplotlib] 无法显示图形 ({type(e).__name__})，图形已保存到文件")


def tr(lang: str, cn: str, en: str) -> str:
    """Tiny i18n helper for figure strings."""
    return cn if lang == "cn" else en


SCEN_LABEL_CN = {
    "standby": "待机",
    "browsing": "浏览",
    "video": "视频",
    "gaming": "游戏",
    "navigation": "导航",
    "other": "其他",
}


def scen_label(s: str, lang: str) -> str:
    s = str(s)
    return SCEN_LABEL_CN.get(s, s) if lang == "cn" else s.capitalize()


def fig_path(out_dir: Path, base_name: str, lang: str) -> Path:
    """Return language-specific figure output path.

    Convention:
    - Chinese figures keep the original filename (no suffix).
    - English figures append '_en' before '.png'.
    """
    base_name = str(base_name)
    if lang == "cn":
        return out_dir / base_name
    if base_name.lower().endswith(".png"):
        return out_dir / (base_name[:-4] + "_en.png")
    return out_dir / (base_name + "_en")


# =============================================================================
# 数据结构 (Data Structures)
# =============================================================================


@dataclass(frozen=True)
class BatteryState:
    """
    电池状态数据类。

    Attributes:
        battery_state_id: 唯一标识符 (如 "D3_Cell01_new")
        battery_dataset: 数据集编号 (1-3)
        battery_cell: 电芯标识 (如 "Cell01")
        battery_state_label: 老化状态标签 (new/slight/moderate/aged/old/eol)
        Q_eff_C: 有效容量 (库仑)
        SOH: 健康状态 (0-1)
        ocv_coeffs: OCV 多项式系数 (c0, c1, c2, c3, c4, c5)
    """
    battery_state_id: str
    battery_dataset: int
    battery_cell: str
    battery_state_label: str
    Q_eff_C: float
    SOH: float
    ocv_coeffs: Tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class PhoneTest:
    """
    手机测试数据类，包含一次测试的所有关键指标。

    Attributes:
        phone_test_id: 测试唯一标识
        soc0: 初始 SOC
        temp_c: 温度 (摄氏度)
        I_obs_A: 观测电流 (安培)
        P_total_uW: 总功率 (微瓦)
        t_empty_h_est: 估计的到空时间 (小时) - 用于验证
        ... (各组件功耗)
    """
    phone_test_id: int

    # 设备/电池初始状态
    soc0: float
    temp_c: float
    I_obs_A: float

    # 功率与验证基线
    P_total_uW: float
    t_empty_h_est: float  # Q2 新增：用于验证的估计到空时间

    # 场景识别特征
    Brightness: float
    TOTAL_DATA_WIFI_BYTES: float

    # 组件功耗 (微瓦)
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


# =============================================================================
# OCV 多项式与积分函数 (Battery OCV Helpers)
# =============================================================================


def ocv_poly(z: float, c: Tuple[float, float, float, float, float, float]) -> float:
    """
    计算 OCV(z) 多项式在 z 处的值。

    OCV(z) = c0 + c1*z + c2*z^2 + c3*z^3 + c4*z^4 + c5*z^5

    Args:
        z: SOC 值，范围 [0, 1]
        c: 多项式系数 (c0, c1, c2, c3, c4, c5)

    Returns:
        OCV 电压值 (伏特)
    """
    z = float(np.clip(z, 0.0, 1.0))
    c0, c1, c2, c3, c4, c5 = c
    return c0 + c1 * z + c2 * z**2 + c3 * z**3 + c4 * z**4 + c5 * z**5


def int_ocv_poly(z: float, c: Tuple[float, float, float, float, float, float]) -> float:
    """
    计算 F(z) = ∫_0^z OCV(ξ)dξ，即 OCV 多项式的定积分。

    解析形式：F(z) = c0*z + c1*z²/2 + c2*z³/3 + c3*z⁴/4 + c4*z⁵/5 + c5*z⁶/6

    Args:
        z: SOC 值，范围 [0, 1]
        c: OCV 多项式系数

    Returns:
        积分值 F(z)
    """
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


def temperature_factor(
    temp_c: float,
    *,
    model: str = "none",
    T_ref_c: float = 25.0,
    alpha_per_c: float = 0.004,
    clip: Tuple[float, float] = (0.85, 1.15),
) -> float:
    """
    计算温度因子 f_T(T)，用于 Q_eff(T,SOH) = Q_ref(SOH) * f_T(T)。

    Args:
        temp_c: 当前温度 (摄氏度)
        model: 温度模型类型
            - "none": f_T = 1 (无温度修正)
            - "linear": f_T = 1 + alpha * (T - T_ref)
        T_ref_c: 参考温度 (默认 25°C)
        alpha_per_c: 线性模型的温度系数 (每度)
        clip: 安全裁剪范围，防止外推过度

    Returns:
        温度因子 f_T
    """
    if model == "none":
        return 1.0
    if model != "linear":
        raise ValueError(f"未知的温度模型: {model}")

    if not np.isfinite(temp_c):
        return 1.0
    f = 1.0 + float(alpha_per_c) * (float(temp_c) - float(T_ref_c))
    return clamp(f, float(clip[0]), float(clip[1]))


# =============================================================================
# OCV 正性/单调性验证 (继承自 Q1 的改进)
# =============================================================================


def analyze_ocv_positivity(
    states: Dict[str, BatteryState],
    *,
    z_grid: np.ndarray,
    tol_V: float = 1e-6,
) -> Tuple[List[dict], dict]:
    """
    验证 OCV(z) 多项式的物理合理性。

    我们检查两个性质：
    1) 正性 (Positivity): OCV(z) > 0 对所有 z ∈ [0,1]
       这是 F(z)=∫OCV 严格递增的充分条件，保证二分法反演正确。
       对于解析 TTE 公式也是必需的。

    2) 单调性 (Monotonicity，可选): OCV(z) 应随 SOC 非递减（典型锂电池特性）
       多项式拟合可能产生小的局部违规，我们量化其幅度作为合理性检查。

    Args:
        states: 电池状态字典
        z_grid: SOC 网格点
        tol_V: 单调性违规阈值（忽略数值噪声）

    Returns:
        (详细报告列表, 摘要字典)
    """
    rows: List[dict] = []

    for st in states.values():
        V = np.array([ocv_poly(float(z), st.ocv_coeffs) for z in z_grid], dtype=float)
        dV = np.diff(V)

        min_v = float(np.min(V)) if V.size else float("nan")
        max_v = float(np.max(V)) if V.size else float("nan")
        min_dv = float(np.min(dV)) if dV.size else float("nan")

        # 单调性违规检测
        viol = dV < -float(tol_V)
        n_viol = int(np.sum(viol)) if dV.size else 0
        total_drop_V = float(np.sum(-dV[viol])) if np.any(viol) else 0.0
        max_drop_V = float(-np.min(dV)) if (dV.size and np.min(dV) < 0.0) else 0.0

        rows.append({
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
        })

    # 摘要统计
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
        "all_positive": all(pos_flags),  # 关键：是否所有 OCV 都为正
    }
    return rows, summary


# =============================================================================
# 解析 TTE 公式 (Analytic TTE - Q2 核心)
# =============================================================================


def tte_constant_power(
    z0: float,
    Q_eff_C: float,
    ocv_coeffs: Tuple[float, float, float, float, float, float],
    P_bat_W: float,
) -> float:
    """
    在恒定功率负载下计算解析 TTE (Time-to-Empty)。

    关键公式（Q2 核心）：
    TTE = Q_eff * F(z0) / P_bat

    其中 F(z0) = ∫_0^{z0} OCV(ξ)dξ

    物理意义：
    - Q_eff * F(z0) 代表从 SOC=z0 放电到 SOC=0 释放的能量 (焦耳)
    - P_bat 是电池侧恒定功率 (瓦特)
    - TTE 是放电时间 (秒)

    Args:
        z0: 初始 SOC (0-1)
        Q_eff_C: 有效容量 (库仑)
        ocv_coeffs: OCV 多项式系数
        P_bat_W: 电池侧功率 (瓦特)

    Returns:
        TTE (秒)，无效输入返回 NaN
    """
    # 输入验证
    if not np.isfinite(z0) or z0 <= 0:
        return float("nan")
    if not np.isfinite(Q_eff_C) or Q_eff_C <= 0:
        return float("nan")
    if not np.isfinite(P_bat_W) or P_bat_W <= 0:
        return float("nan")

    z0 = float(np.clip(z0, 0.0, 1.0))

    # 计算 F(z0) = ∫_0^{z0} OCV(ξ)dξ
    F_z0 = int_ocv_poly(z0, ocv_coeffs)

    if not np.isfinite(F_z0) or F_z0 <= 0:
        return float("nan")

    # 解析 TTE 公式
    TTE_s = Q_eff_C * F_z0 / P_bat_W

    return TTE_s


def tte_hours(
    z0: float,
    Q_eff_C: float,
    ocv_coeffs: Tuple[float, float, float, float, float, float],
    P_bat_W: float,
) -> float:
    """
    计算 TTE 并转换为小时。

    Args:
        z0: 初始 SOC
        Q_eff_C: 有效容量 (库仑)
        ocv_coeffs: OCV 多项式系数
        P_bat_W: 电池侧功率 (瓦特)

    Returns:
        TTE (小时)
    """
    tte_s = tte_constant_power(z0, Q_eff_C, ocv_coeffs, P_bat_W)
    if not np.isfinite(tte_s):
        return float("nan")
    return tte_s / 3600.0


# =============================================================================
# 数据加载 (Data Loading)
# =============================================================================


def find_workspace_root(script_path: Path) -> Path:
    """
    向上查找包含 'mcm2026参考' 的工作区根目录。

    Args:
        script_path: 脚本路径

    Returns:
        工作区根目录路径
    """
    start = script_path.resolve().parent
    for p in [start] + list(start.parents):
        if (p / "mcm2026参考").exists():
            return p
    # 回退：尝试常见布局
    return script_path.resolve().parents[3]


def load_battery_states(path: Path) -> Dict[str, BatteryState]:
    """
    加载 36 个电池状态配置。

    Args:
        path: battery_state_table.csv 路径

    Returns:
        {battery_state_id: BatteryState} 字典
    """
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


def extract_phone_tests_for_state(master_path: Path, ref_state_id: str) -> Dict[int, PhoneTest]:
    """
    从主表中提取指定电池状态的所有手机测试数据。

    主表是 (phone tests × battery states) 的笛卡尔积。
    过滤单个 battery_state_id 得到每个 phone_test_id 恰好一行（共 1000 条）。

    Q2 新增：提取 t_empty_h_est 列用于验证。

    Args:
        master_path: master_modeling_table.csv 路径
        ref_state_id: 参考电池状态 ID

    Returns:
        {phone_test_id: PhoneTest} 字典
    """
    # 必需的列名
    needed = {
        "phone_test_id",
        "battery_state_id",
        "soc0",
        "temp_c",
        "I_obs_A",
        "P_total_uW",
        "t_empty_h_est",  # Q2 新增：验证基线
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
            print(f"[警告] 缺少列: {missing}")
            # 如果缺少 t_empty_h_est，尝试继续（设为 NaN）
            if "t_empty_h_est" in missing and len(missing) == 1:
                print("[提示] t_empty_h_est 缺失，将使用 NaN")
            else:
                raise RuntimeError(f"主表缺少必需列: {missing}")

        for row in reader:
            if row["battery_state_id"].strip() != ref_state_id:
                continue
            pid = int(row["phone_test_id"])
            if pid in out:
                continue

            # t_empty_h_est 可能缺失
            t_empty_val = safe_float(row.get("t_empty_h_est", "nan"), float("nan"))

            out[pid] = PhoneTest(
                phone_test_id=pid,
                soc0=float(np.clip(safe_float(row["soc0"], 1.0), 0.0, 1.0)),
                temp_c=safe_float(row["temp_c"]),
                I_obs_A=safe_float(row["I_obs_A"]),
                P_total_uW=safe_float(row["P_total_uW"]),
                t_empty_h_est=t_empty_val,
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
            if len(out) >= 1000:
                break

    if len(out) != 1000:
        print(f"[警告] 预期 1000 条测试记录（{ref_state_id}），实际获取 {len(out)} 条")

    return out


# =============================================================================
# k_sys2bat 估计与交叉验证 (System-to-Battery Coupling Factor)
# =============================================================================


def P_sys_W(pt: PhoneTest) -> float:
    """系统功率代理 (瓦特)，从微瓦转换。"""
    return float(pt.P_total_uW) * 1e-6


def compute_k_rows(
    phone_tests: Dict[int, PhoneTest],
    ref_battery_state: BatteryState,
) -> List[dict]:
    """
    计算每个测试的 k_i = P_proxy / P_sys。

    P_proxy = I_obs * OCV(soc0)  -- 电池侧功率估计
    P_sys = P_total_uW * 1e-6   -- 系统侧功率代理

    重要说明：
    I_obs_A 是 AndroWatts 的放电电流代理，是测试窗口内的聚合值。
    我们将其解释为测试窗口内的**平均电流尺度**（mean-current scale），
    因此 k_i 是**有效平均**系统-电池耦合系数（不是瞬时值）。

    Args:
        phone_tests: 测试数据字典
        ref_battery_state: 参考电池状态

    Returns:
        每行包含 phone_test_id, k_sys2bat_i, P_sys_W, P_proxy_W 等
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
        rows.append({
            "phone_test_id": int(pid),
            "soc0": float(pt.soc0),
            "temp_c": float(pt.temp_c),
            "I_obs_A": float(pt.I_obs_A),
            "P_sys_W": float(Psys),
            "OCV_at_soc0_V": float(voc),
            "P_proxy_W": float(Pproxy),
            "k_sys2bat_i": float(k_i),
        })
    return rows


def split_train_test(ids: np.ndarray, rng: np.random.Generator, train_frac: float) -> Tuple[set, set]:
    """将 ID 数组随机划分为训练集和测试集。"""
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
    """计算相对误差的统计指标。"""
    rel_err = np.asarray(rel_err, dtype=float)
    rel_err = rel_err[np.isfinite(rel_err)]
    if rel_err.size == 0:
        return {"n": 0, "mre": float("nan"), "mare": float("nan"),
                "medre": float("nan"), "medare": float("nan"),
                "p10": float("nan"), "p90": float("nan")}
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


def cross_validate_k(
    rows: List[dict],
    *,
    seed: int,
    train_frac: float = 0.7,
) -> Tuple[float, dict, dict, List[dict]]:
    """
    交叉验证 k_sys2bat：在训练集上拟合，在测试集上评估。

    Args:
        rows: compute_k_rows 的输出
        seed: 随机种子
        train_frac: 训练集比例

    Returns:
        (k_fit, train_metrics, test_metrics, detailed_rows)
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


# =============================================================================
# 组件功耗分组 (Component Power Groups)
# =============================================================================


def component_groups_uW(pt: PhoneTest) -> Dict[str, float]:
    """
    将组件功耗分组，用于驱动因素分析。

    分组：CPU, GPU, Display, WiFi/BT, Cellular, GPS,
          Infrastructure, Memory, Storage, Sensors, Camera, TPU, Other

    Args:
        pt: 手机测试数据

    Returns:
        {组件名: 功耗(微瓦)} 字典
    """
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


# =============================================================================
# 场景构建 (Scenario Construction)
# =============================================================================


def build_scenario_candidates(
    phone_tests: Dict[int, PhoneTest],
    *,
    min_candidates: int = 60,
) -> Tuple[Dict[str, List[int]], List[dict]]:
    """
    基于规则为每个使用场景筛选候选测试集合。

    场景定义：
    - standby (待机): 低亮度 + 低功耗
    - browsing (浏览): 中等亮度 + 中等功耗 + 有 WiFi 流量
    - video (视频): 高 WiFi 流量 + 显示活跃 + 中高功耗
    - gaming (游戏): 高 CPU+GPU 负载 + 高功耗
    - navigation (导航): GPS 活跃 + 亮度较高

    Args:
        phone_tests: 测试数据字典

    Returns:
        {场景名: [候选 phone_test_id 列表]} 字典
    """
    pids = np.array(list(phone_tests.keys()), dtype=int)
    P = np.array([phone_tests[i].P_total_uW for i in pids], dtype=float)
    B = np.array([phone_tests[i].Brightness for i in pids], dtype=float)
    WIFI_BYTES = np.array([phone_tests[i].TOTAL_DATA_WIFI_BYTES for i in pids], dtype=float)

    CPU = np.array([
        phone_tests[i].CPU_BIG_ENERGY_UW + phone_tests[i].CPU_MID_ENERGY_UW + phone_tests[i].CPU_LITTLE_ENERGY_UW
        for i in pids
    ], dtype=float)
    GPU = np.array([phone_tests[i].GPU_ENERGY_UW + phone_tests[i].GPU3D_ENERGY_UW for i in pids], dtype=float)
    GPS = np.array([phone_tests[i].GPS_ENERGY_UW for i in pids], dtype=float)
    DISP = np.array([phone_tests[i].Display_ENERGY_UW + phone_tests[i].L22M_DISP_ENERGY_UW for i in pids], dtype=float)

    # Quantile thresholds (paper-reproducible rules)
    p20, p40, p60, p70, p80, p90 = np.percentile(P, [20, 40, 60, 70, 80, 90])
    b20, b40, b60, b80, b90 = np.percentile(B, [20, 40, 60, 80, 90])
    w50, w80 = np.percentile(WIFI_BYTES, [50, 80])
    gps80 = np.percentile(GPS, 80)
    disp60 = np.percentile(DISP, 60)
    cpu_gpu85 = np.percentile(CPU + GPU, 85)

    candidates: Dict[str, List[int]] = {}
    rules: List[dict] = []

    def pick_with_relaxation(name: str, make_mask, relax_steps: List[dict]) -> List[int]:
        chosen = []
        chosen_step = None
        for step in relax_steps:
            mask = make_mask(step)
            ids = [int(pids[i]) for i in np.where(mask)[0]]
            if len(ids) >= min_candidates:
                chosen = ids
                chosen_step = step
                break
        # If still too small, fall back deterministically to top-ranked by a score
        if len(chosen) == 0:
            chosen = [int(pids[i]) for i in np.argsort(P)[:max(30, min_candidates)]]
            chosen_step = {"fallback": "lowest_power"}

        rules.append({
            "scenario": name,
            "min_candidates_target": int(min_candidates),
            "n_candidates": int(len(chosen)),
            "p20": float(p20), "p40": float(p40), "p60": float(p60), "p70": float(p70), "p80": float(p80), "p90": float(p90),
            "b20": float(b20), "b40": float(b40), "b60": float(b60), "b80": float(b80), "b90": float(b90),
            "w50": float(w50), "w80": float(w80),
            "gps80": float(gps80), "disp60": float(disp60), "cpu_gpu85": float(cpu_gpu85),
            "rule_used": str(chosen_step),
        })
        return chosen

    # Standby: low brightness + low power (quantile rules)
    candidates["standby"] = pick_with_relaxation(
        "standby",
        lambda step: (B <= step["b"])
                     & (P <= step["p"]),
        relax_steps=[
            {"b": b20, "p": p20},
            {"b": b40, "p": p20},
            {"b": b40, "p": p40},
        ],
    )

    # Browsing: mid brightness + mid power + non-low WiFi
    candidates["browsing"] = pick_with_relaxation(
        "browsing",
        lambda step: (B >= step["b_lo"]) & (B <= step["b_hi"]) & (P >= step["p_lo"]) & (P <= step["p_hi"]) & (WIFI_BYTES >= step["w_lo"]),
        relax_steps=[
            {"b_lo": b40, "b_hi": b80, "p_lo": p40, "p_hi": p60, "w_lo": w50},
            {"b_lo": b20, "b_hi": b80, "p_lo": p40, "p_hi": p60, "w_lo": w50},
            {"b_lo": b20, "b_hi": b90, "p_lo": p20, "p_hi": p70, "w_lo": w50},
        ],
    )

    # Video: WiFi bytes >= P80 and display >= P60 and power not low
    candidates["video"] = pick_with_relaxation(
        "video",
        lambda step: (WIFI_BYTES >= step["w_lo"]) & (DISP >= step["disp_lo"]) & (P >= step["p_lo"]) & (P <= step["p_hi"]),
        relax_steps=[
            {"w_lo": w80, "disp_lo": disp60, "p_lo": p60, "p_hi": p90},
            {"w_lo": w50, "disp_lo": disp60, "p_lo": p60, "p_hi": p90},
            {"w_lo": w50, "disp_lo": np.percentile(DISP, 50), "p_lo": p40, "p_hi": p90},
        ],
    )

    # Gaming: CPU+GPU >= P85 and high system power
    candidates["gaming"] = pick_with_relaxation(
        "gaming",
        lambda step: ((CPU + GPU) >= step["cg_lo"]) & (P >= step["p_lo"]),
        relax_steps=[
            {"cg_lo": cpu_gpu85, "p_lo": p80},
            {"cg_lo": np.percentile(CPU + GPU, 80), "p_lo": p80},
            {"cg_lo": np.percentile(CPU + GPU, 80), "p_lo": p60},
        ],
    )

    # Navigation: GPS high + brightness higher-than-median
    candidates["navigation"] = pick_with_relaxation(
        "navigation",
        lambda step: (GPS >= step["gps_lo"]) & (B >= step["b_lo"]) & (P >= step["p_lo"]),
        relax_steps=[
            {"gps_lo": gps80, "b_lo": b60, "p_lo": p60},
            {"gps_lo": gps80, "b_lo": b40, "p_lo": p40},
            {"gps_lo": np.percentile(GPS, 70), "b_lo": b40, "p_lo": p40},
        ],
    )

    return candidates, rules


def assign_primary_scenario(pt: PhoneTest, scenario_candidates: Dict[str, List[int]]) -> str:
    """
    为单个测试分配主要场景标签（用于分组统计）。

    优先级：gaming > navigation > video > browsing > standby
    """
    pid = pt.phone_test_id
    if pid in scenario_candidates.get("gaming", []):
        return "gaming"
    if pid in scenario_candidates.get("navigation", []):
        return "navigation"
    if pid in scenario_candidates.get("video", []):
        return "video"
    if pid in scenario_candidates.get("browsing", []):
        return "browsing"
    if pid in scenario_candidates.get("standby", []):
        return "standby"
    return "other"


# =============================================================================
# TTE 批量计算与不确定性量化 (Batch TTE with Uncertainty)
# =============================================================================


def sample_tte_for_scenario(
    candidate_pids: List[int],
    phone_tests: Dict[int, PhoneTest],
    battery_state: BatteryState,
    k_sys2bat: float,
    z0: float,
    rng: np.random.Generator,
    n_samples: int = 200,
    temp_model: str = "none",
    T_ref_c: float = 25.0,
    temp_alpha: float = 0.004,
    temp_clip: Tuple[float, float] = (0.85, 1.15),
    temp_override_c: Optional[float] = None,
) -> np.ndarray:
    """
    对场景内的候选集合进行抽样，计算 TTE 分布。

    这是 Q2 不确定性量化的关键：同一场景内部的样本不确定性。

    Args:
        candidate_pids: 候选 phone_test_id 列表
        phone_tests: 测试数据字典
        battery_state: 电池状态
        k_sys2bat: 系统到电池的功率耦合系数
        z0: 初始 SOC
        rng: 随机数生成器
        n_samples: 抽样次数
        temp_*: 温度模型参数

    Returns:
        TTE 值数组 (小时)
    """
    if not candidate_pids:
        return np.array([float("nan")])

    ttes = []
    Q_ref = battery_state.Q_eff_C
    ocv_c = battery_state.ocv_coeffs

    # 抽样（有放回）
    samples = rng.choice(candidate_pids, size=min(n_samples, len(candidate_pids) * 10), replace=True)

    for pid in samples:
        pt = phone_tests[pid]
        P_sys = P_sys_W(pt)
        P_bat = k_sys2bat * P_sys

        # 温度因子
        temp_c = float(pt.temp_c) if temp_override_c is None else float(temp_override_c)
        f_T = temperature_factor(temp_c, model=temp_model, T_ref_c=T_ref_c,
                                  alpha_per_c=temp_alpha, clip=temp_clip)
        Q_eff = Q_ref * f_T

        # 计算 TTE
        tte = tte_hours(z0, Q_eff, ocv_c, P_bat)
        if np.isfinite(tte) and tte > 0:
            ttes.append(tte)

    return np.array(ttes) if ttes else np.array([float("nan")])


def grid_tte(
    scenario_candidates: Dict[str, List[int]],
    phone_tests: Dict[int, PhoneTest],
    battery_states: Dict[str, BatteryState],
    k_sys2bat: float,
    k_param_samples: np.ndarray,
    z0_list: List[float],
    aging_labels: List[str],
    rng: np.random.Generator,
    n_samples: int = 200,
    temp_model: str = "none",
    T_ref_c: float = 25.0,
    temp_alpha: float = 0.004,
    temp_clip: Tuple[float, float] = (0.85, 1.15),
    dataset: int = 3,
    cell: str = "Cell01",
) -> List[dict]:
    """
    批量计算 TTE 网格：场景 × 初始 SOC × 老化状态，并将不确定性拆为两类：

    - 场景不确定性：同一场景候选集合内的负载波动（抽样 phone tests）
    - 参数不确定性：口径耦合系数 k 的分布（抽样 k_param_samples）
    - 总不确定性：同时抽样 (phone test, k) 得到最终区间

    Args:
        scenario_candidates: 场景候选集合
        phone_tests: 测试数据字典
        battery_states: 电池状态字典
        k_sys2bat: 功率耦合系数
        z0_list: 初始 SOC 列表
        aging_labels: 老化状态标签列表 (如 ["new", "old", "eol"])
        rng: 随机数生成器
        n_samples: 每个组合的抽样数

    Returns:
        结果行列表，每行包含场景、z0、老化、TTE 统计量
    """
    rows = []

    k_param_samples = np.asarray(k_param_samples, dtype=float)
    k_param_samples = k_param_samples[np.isfinite(k_param_samples) & (k_param_samples > 0)]
    k_p10 = float(np.percentile(k_param_samples, 10)) if k_param_samples.size else float("nan")
    k_p50 = float(np.percentile(k_param_samples, 50)) if k_param_samples.size else float("nan")
    k_p90 = float(np.percentile(k_param_samples, 90)) if k_param_samples.size else float("nan")

    for scenario_name, candidates in scenario_candidates.items():
        for z0 in z0_list:
            for aging in aging_labels:
                state_id = f"D{dataset}_{cell}_{aging}"
                if state_id not in battery_states:
                    continue
                bstate = battery_states[state_id]

                # (A) Scenario uncertainty only: sample phone tests, fix k=k_sys2bat (p50)
                ttes_scenario = sample_tte_for_scenario(
                    candidates,
                    phone_tests,
                    bstate,
                    k_sys2bat,
                    z0,
                    rng,
                    n_samples,
                    temp_model,
                    T_ref_c,
                    temp_alpha,
                    temp_clip,
                )
                stats_s = summarize_scalar(ttes_scenario)

                # Precompute a representative system power for k-only uncertainty
                Psys_vals = np.array([P_sys_W(phone_tests[pid]) for pid in candidates], dtype=float) if candidates else np.array([], dtype=float)
                Psys_vals = Psys_vals[np.isfinite(Psys_vals) & (Psys_vals > 0)]
                Psys_med = float(np.median(Psys_vals)) if Psys_vals.size else float("nan")

                # (B) k uncertainty only: fix P_sys at scenario median, sample k
                ttes_k = []
                if np.isfinite(Psys_med) and Psys_med > 0 and k_param_samples.size:
                    k_draws = rng.choice(k_param_samples, size=n_samples, replace=True)
                    for kd in k_draws:
                        # Keep temperature fixed at reference for k-only slice
                        Q_eff_k = bstate.Q_eff_C * temperature_factor(T_ref_c, model=temp_model, T_ref_c=T_ref_c, alpha_per_c=temp_alpha, clip=temp_clip)
                        ttes_k.append(tte_hours(z0, Q_eff_k, bstate.ocv_coeffs, float(kd) * Psys_med))
                stats_k = summarize_scalar(np.array(ttes_k, dtype=float))

                # (C) Total uncertainty: sample (phone test, k) pairs
                ttes_total = []
                if candidates and k_param_samples.size:
                    pid_draws = rng.choice(np.array(candidates, dtype=int), size=n_samples, replace=True)
                    k_draws = rng.choice(k_param_samples, size=n_samples, replace=True)
                    for pid_d, kd in zip(pid_draws, k_draws):
                        Psys = P_sys_W(phone_tests[int(pid_d)])
                        temp_c = float(phone_tests[int(pid_d)].temp_c)
                        fT = temperature_factor(temp_c, model=temp_model, T_ref_c=T_ref_c, alpha_per_c=temp_alpha, clip=temp_clip)
                        Q_eff_t = bstate.Q_eff_C * fT
                        ttes_total.append(tte_hours(z0, Q_eff_t, bstate.ocv_coeffs, float(kd) * Psys))
                else:
                    ttes_total = list(ttes_scenario)  # fallback
                stats_t = summarize_scalar(np.array(ttes_total, dtype=float))

                rows.append({
                    "scenario": scenario_name,
                    "z0": z0,
                    "aging": aging,
                    "battery_state_id": state_id,
                    "SOH": bstate.SOH,
                    "Q_eff_C": bstate.Q_eff_C,
                    "n_samples": int(n_samples),
                    "P_sys_median_W": Psys_med,
                    "k_param_p10": k_p10,
                    "k_param_p50": k_p50,
                    "k_param_p90": k_p90,

                    # Scenario-only interval
                    "TTE_p10_scenario_h": stats_s["p10"],
                    "TTE_median_scenario_h": stats_s["p50"],
                    "TTE_p90_scenario_h": stats_s["p90"],

                    # k-only interval (at scenario-median power)
                    "TTE_p10_konly_h": stats_k["p10"],
                    "TTE_median_konly_h": stats_k["p50"],
                    "TTE_p90_konly_h": stats_k["p90"],

                    # Total (final) interval
                    "TTE_p10_total_h": stats_t["p10"],
                    "TTE_median_h": stats_t["p50"],
                    "TTE_p90_total_h": stats_t["p90"],
                    "TTE_mean_h": stats_t["mean"],
                    "TTE_std_h": stats_t["std"],

                    # Backward-compatible aliases (plots use these)
                    "TTE_p10_h": stats_t["p10"],
                    "TTE_p90_h": stats_t["p90"],
                })

    return rows


# =============================================================================
# 验证：TTE_model vs t_empty_h_est (Validation)
# =============================================================================


def validate_against_t_empty(
    phone_tests: Dict[int, PhoneTest],
    battery_state: BatteryState,
    k_sys2bat: float,
    scenario_candidates: Dict[str, List[int]],
    k_by_scenario: Optional[Dict[str, float]] = None,
    temp_model: str = "none",
    T_ref_c: float = 25.0,
    temp_alpha: float = 0.004,
    temp_clip: Tuple[float, float] = (0.85, 1.15),
) -> List[dict]:
    """
    在参考电池状态下，比较模型预测 TTE 与表中的 t_empty_h_est。

    t_empty_h_est 是数据表给的物理派生量（常电流近似），
    符合题面要求的 "observed or plausible behavior"。

    Args:
        phone_tests: 测试数据字典
        battery_state: 电池状态
        k_sys2bat: 功率耦合系数

    Returns:
        验证结果行列表
    """
    rows = []
    Q_ref = battery_state.Q_eff_C
    ocv_c = battery_state.ocv_coeffs

    # Prepare stratification thresholds
    P_all = np.array([P_sys_W(pt) for pt in phone_tests.values()], dtype=float)
    P_all = P_all[np.isfinite(P_all)]
    q_edges = np.quantile(P_all, [0.2, 0.4, 0.6, 0.8]) if P_all.size else np.array([np.nan, np.nan, np.nan, np.nan])
    soc_edges = [0.0, 0.25, 0.5, 0.75, 1.0]

    def power_bin(P: float) -> str:
        if not np.isfinite(P):
            return "P_nan"
        a, b, c, d = q_edges
        if P <= a:
            return "P0-20"
        if P <= b:
            return "P20-40"
        if P <= c:
            return "P40-60"
        if P <= d:
            return "P60-80"
        return "P80-100"

    def soc_bin(z: float) -> str:
        if not np.isfinite(z):
            return "SOC_nan"
        z = float(np.clip(z, 0.0, 1.0))
        if z < soc_edges[1]:
            return "SOC0-25"
        if z < soc_edges[2]:
            return "SOC25-50"
        if z < soc_edges[3]:
            return "SOC50-75"
        return "SOC75-100"

    for pid, pt in phone_tests.items():
        scen = assign_primary_scenario(pt, scenario_candidates)
        k_used = float(k_sys2bat)
        if k_by_scenario is not None and scen in k_by_scenario and np.isfinite(float(k_by_scenario[scen])):
            k_used = float(k_by_scenario[scen])

        P_sys = P_sys_W(pt)
        P_bat = k_used * P_sys

        temp_c = float(pt.temp_c)
        f_T = temperature_factor(
            temp_c,
            model=temp_model,
            T_ref_c=T_ref_c,
            alpha_per_c=temp_alpha,
            clip=temp_clip,
        )
        Q_eff = Q_ref * f_T

        z0 = float(pt.soc0)
        tte_model = tte_hours(z0, Q_eff, ocv_c, P_bat)
        tte_est = float(pt.t_empty_h_est)

        err_h = (tte_model - tte_est) if np.isfinite(tte_model) and np.isfinite(tte_est) else float("nan")
        abs_err_h = abs(err_h) if np.isfinite(err_h) else float("nan")
        rel_err = err_h / tte_est if np.isfinite(err_h) and np.isfinite(tte_est) and tte_est > 0 else float("nan")
        ape = abs_err_h / tte_est if np.isfinite(abs_err_h) and np.isfinite(tte_est) and tte_est > 0 else float("nan")

        rows.append(
            {
                "phone_test_id": int(pid),
                "scenario": scen,
                "power_bin": power_bin(P_sys),
                "soc_bin": soc_bin(z0),
                "soc0": z0,
                "temp_c": temp_c,
                "P_sys_W": float(P_sys),
                "k_used": float(k_used),
                "P_bat_W": float(P_bat),
                "TTE_model_h": float(tte_model),
                "t_empty_h_est": float(tte_est),
                "err_h": float(err_h),
                "abs_err_h": float(abs_err_h),
                "rel_err": float(rel_err),
                "ape": float(ape),
            }
        )

    return rows


# =============================================================================
# 可视化函数 (Visualization Functions)
# =============================================================================


def plot_k_hist(k_values: np.ndarray, stats: dict, out_path: Path, *, lang: str = "cn") -> None:
    """
    图1：k_sys2bat 分布直方图，标注 p10/p50/p90。
    """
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

    ax.set_title(
        tr(
            lang,
            "k_sys2bat 分布 (系统→电池功率耦合系数)\n中位数用于计算，分布反映不确定性",
            "k_sys2bat Distribution (System→Battery Coupling)\nMedian used; spread reflects accounting/efficiency variability",
        )
    )
    ax.set_xlabel(r"$k_{\mathrm{sys}\to\mathrm{bat}}$", fontweight="bold")
    ax.set_ylabel(tr(lang, "计数 (测试次数)", "Count (phone tests)"), fontweight="bold")

    # Stats text: place below x-axis to avoid overlap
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
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_cv(k_cv_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    """
    图2：k_sys2bat 交叉验证图（预测 vs 代理 + 误差直方图）。
    """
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
    ax0.scatter(Pproxy[m_train], Ppred[m_train], s=14, alpha=0.55, color="#2A6F97", label=tr(lang, "校准集", "Calibration"))
    ax0.scatter(Pproxy[m_test], Ppred[m_test], s=14, alpha=0.55, color="#F77F00", label=tr(lang, "验证集", "Validation"))
    lo = float(np.nanmin(Pproxy[np.isfinite(Pproxy)]))
    hi = float(np.nanmax(Pproxy[np.isfinite(Pproxy)]))
    ax0.plot([lo, hi], [lo, hi], color="#333333", linewidth=1.5, linestyle="--", label=tr(lang, "理想线", "Ideal"))
    ax0.set_xlabel(tr(lang, "物理参考功率 (W)", "Physical Reference Power (W)"), fontweight="bold")
    ax0.set_ylabel(tr(lang, "模型预测功率 (W)", "Model Predicted Power (W)"), fontweight="bold")
    ax0.set_title(tr(lang, "k_sys2bat 交叉验证\n在校准集拟合，在验证集评估", "k_sys2bat Cross-Validation\nFit on calibration, evaluate on validation"))
    ax0.legend(loc="upper left")

    ax1 = fig.add_subplot(gs[0, 1])
    rel_train = rel[(split == "train") & np.isfinite(rel)]
    rel_test = rel[(split == "test") & np.isfinite(rel)]
    bins = np.linspace(-0.5, 0.5, 41)
    ax1.hist(rel_train * 100.0, bins=np.linspace(-50.0, 50.0, 41), color="#2A6F97", alpha=0.6, label=tr(lang, "校准集", "Calibration"))
    ax1.hist(rel_test * 100.0, bins=np.linspace(-50.0, 50.0, 41), color="#F77F00", alpha=0.6, label=tr(lang, "验证集", "Validation"))
    ax1.axvline(0.0, color="#333333", linewidth=1.2)
    ax1.set_xlabel(tr(lang, "相对功率估计误差 (%)", "Relative Power Estimation Error (%)"), fontweight="bold")
    ax1.set_ylabel(tr(lang, "频数 (计数)", "Frequency (Count)"), fontweight="bold")
    ax1.set_title(tr(lang, "泛化误差分布", "Generalization Error"))
    ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_validation_panel(
    validation_rows: List[dict],
    scenario_candidates: Dict[str, List[int]],
    phone_tests: Dict[int, PhoneTest],
    out_path: Path,
    *,
    lang: str = "cn",
) -> None:
    """
    图3：验证面板 (TTE_model vs t_empty_h_est + 误差分布 + 误差 vs 功耗/SOC)。
    """
    if not validation_rows:
        return

    tte_model = np.array([r["TTE_model_h"] for r in validation_rows], dtype=float)
    tte_est = np.array([r["t_empty_h_est"] for r in validation_rows], dtype=float)
    rel_err = np.array([r["rel_err"] for r in validation_rows], dtype=float)
    P_sys = np.array([r["P_sys_W"] for r in validation_rows], dtype=float)
    soc0 = np.array([r["soc0"] for r in validation_rows], dtype=float)

    # 有效数据掩码
    valid = np.isfinite(tte_model) & np.isfinite(tte_est) & (tte_est > 0) & (tte_model > 0)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Overall quantitative metrics (hard requirements for Q2)
    met = regression_metrics(tte_model, tte_est)

    # (0,0) 散点图：TTE_model vs t_empty_h_est
    ax = axes[0, 0]
    ax.scatter(tte_est[valid], tte_model[valid], s=12, alpha=0.5, color="#2A6F97")
    lim_max = max(np.nanmax(tte_est[valid]), np.nanmax(tte_model[valid])) * 1.05
    ax.plot([0, lim_max], [0, lim_max], "k--", linewidth=1.5, label="y=x")
    ax.set_xlabel(tr(lang, "t_empty_h_est (基线，小时)", "t_empty_h_est (baseline, hours)"))
    ax.set_ylabel(tr(lang, "TTE_model (预测，小时)", "TTE_model (predicted, hours)"))
    ax.set_title(tr(lang, "模型预测 vs 基线估计", "Predicted vs Baseline"))
    ax.legend()
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)

    ax.text(
        0.02,
        0.98,
        f"MAE={met['mae']:.3f}h\nRMSE={met['rmse']:.3f}h\nMAPE={100*met['mape']:.1f}%\nn={met['n']}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#DDDDDD"},
    )

    # (0,1) 误差直方图
    ax = axes[0, 1]
    rel_valid = rel_err[valid & np.isfinite(rel_err)]
    ax.hist(rel_valid * 100, bins=40, color="#2A6F97", alpha=0.85, edgecolor="white")
    ax.axvline(0, color="k", linestyle="--", linewidth=1.2)
    med_err = np.median(rel_valid) * 100
    ax.axvline(
        med_err,
        color="#EF476F",
        linestyle="-",
        linewidth=2,
        label=tr(lang, f"中位数={med_err:.1f}%", f"Median={med_err:.1f}%"),
    )
    ax.set_xlabel(tr(lang, "相对误差 (%)", "Relative error (%)"))
    ax.set_ylabel(tr(lang, "计数", "Count"))
    ax.set_title(tr(lang, "TTE 相对误差分布\n(TTE_model - t_empty_h_est) / t_empty_h_est", "Relative error distribution\n(TTE_model - t_empty_h_est) / t_empty_h_est"))
    ax.legend()

    # (1,0) 误差 vs 功耗
    ax = axes[1, 0]
    mask = valid & np.isfinite(rel_err)
    ax.scatter(P_sys[mask], rel_err[mask] * 100, s=12, alpha=0.5, color="#F77F00")
    ax.axhline(0, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel(tr(lang, "系统功率 P_sys (W)", "System power P_sys (W)"))
    ax.set_ylabel(tr(lang, "相对误差 (%)", "Relative error (%)"))
    ax.set_title(tr(lang, "误差 vs 功耗\n高功耗场景误差是否更大？", "Error vs Power\nDo high-power regimes deviate more?"))

    # (1,1) 误差 vs 初始 SOC
    ax = axes[1, 1]
    ax.scatter(soc0[mask], rel_err[mask] * 100, s=12, alpha=0.5, color="#06D6A0")
    ax.axhline(0, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel(tr(lang, "初始 SOC (soc0)", "Initial SOC (soc0)"))
    ax.set_ylabel(tr(lang, "相对误差 (%)", "Relative error (%)"))
    ax.set_title(tr(lang, "误差 vs 初始电量\n低电量预测是否更难？", "Error vs Initial SOC\nIs low SOC harder?"))

    fig.suptitle(
        tr(lang, "Q2 验证面板：模型 TTE 与基线 t_empty_h_est 对比", "Q2 Validation Panel: Model TTE vs Baseline t_empty_h_est"),
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_k_by_scenario(k_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    """Plot per-scenario k_s median with P10-P90 bars."""
    if not k_rows:
        return

    # Keep a stable order
    order = ["standby", "browsing", "video", "navigation", "gaming", "other"]
    k_rows = sorted(k_rows, key=lambda r: order.index(r["scenario"]) if r["scenario"] in order else 999)

    scen = [r["scenario"] for r in k_rows]
    p50 = np.array([safe_float(r.get("k_p50"), float("nan")) for r in k_rows], dtype=float)
    p10 = np.array([safe_float(r.get("k_p10"), float("nan")) for r in k_rows], dtype=float)
    p90 = np.array([safe_float(r.get("k_p90"), float("nan")) for r in k_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(scen))
    ax.bar(x, p50, color="#2A6F97", alpha=0.85, edgecolor="white")
    ax.errorbar(x, p50, yerr=[p50 - p10, p90 - p50], fmt="none", ecolor="#111111", capsize=4, capthick=1.6)
    ax.set_xticks(x)
    ax.set_xticklabels([scen_label(s, lang) for s in scen], rotation=15)
    ax.set_ylabel(tr(lang, r"$k$（无量纲）", r"$k$ (dimensionless)"))
    ax.set_xlabel(tr(lang, "使用场景", "Scenario"))
    ax.set_title(
        tr(
            lang,
            r"分场景 $k_s$ 估计（中位数±P10/P90）" + "\n" + r"不同场景的功耗口径/效率差异会导致 $k$ 漂移",
            r"Per-scenario $k_s$ (median with P10/P90)" + "\n" + r"Scenario-dependent accounting/efficiency can shift $k$",
        )
    )

    for i, v in enumerate(p50):
        if np.isfinite(v):
            ax.text(i, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_k_s_improvement(
    by_scenario_global: List[dict],
    by_scenario_local: List[dict],
    out_path: Path,
    *,
    lang: str = "cn",
) -> None:
    """Compare per-scenario validation MAPE before/after using k_s."""
    if not by_scenario_global or not by_scenario_local:
        return

    # Index by scenario
    g = {r["group_value"]: r for r in by_scenario_global}
    l = {r["group_value"]: r for r in by_scenario_local}
    scen = sorted(set(g.keys()) | set(l.keys()))
    # Stable order
    order = ["standby", "browsing", "video", "navigation", "gaming", "other"]
    scen = sorted(scen, key=lambda s: order.index(s) if s in order else 999)

    mape_g = [100 * float(g[s]["MAPE"]) if s in g and np.isfinite(float(g[s]["MAPE"])) else float("nan") for s in scen]
    mape_l = [100 * float(l[s]["MAPE"]) if s in l and np.isfinite(float(l[s]["MAPE"])) else float("nan") for s in scen]

    x = np.arange(len(scen))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.bar(
        x - w / 2,
        mape_g,
        width=w,
        color="#95A5A6",
        alpha=0.9,
        edgecolor="white",
        label=tr(lang, r"全局 $k$", r"Global $k$"),
    )
    ax.bar(
        x + w / 2,
        mape_l,
        width=w,
        color="#2A6F97",
        alpha=0.9,
        edgecolor="white",
        label=tr(lang, r"分场景 $k_s$", r"Per-scenario $k_s$"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([scen_label(s, lang) for s in scen], rotation=15)
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel(tr(lang, "使用场景", "Scenario"))
    ax.set_title(
        tr(
            lang,
            r"分场景 $k_s$ 的收益：MAPE 对比" + "\n" + r"若显著下降，说明 $k$ 的确存在场景依赖",
            r"Benefit of per-scenario $k_s$: MAPE comparison" + "\n" + r"Large drops indicate scenario-dependent coupling",
        )
    )
    ax.legend(loc="upper right")
    ax.set_ylim(0, np.nanmax([v for v in (mape_g + mape_l) if np.isfinite(v)]) * 1.25 if any(np.isfinite(v) for v in (mape_g + mape_l)) else 10)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_validation_stratified(
    metrics_by_scenario: List[dict],
    metrics_by_power: List[dict],
    metrics_by_soc: List[dict],
    out_path: Path,
    *,
    lang: str = "cn",
) -> None:
    """Extra validation figure: stratified errors.

    This directly answers the prompt: identify where model performs well/poorly.
    We visualize MAPE (%) as the primary scale-free metric.
    """

    def barplot(ax, rows, title, xlabel, *, map_scen: bool = False):
        if not rows:
            ax.text(0.5, 0.5, "(no data)", ha="center", va="center")
            return
        labels = [r["group_value"] for r in rows]
        if map_scen:
            labels = [scen_label(s, lang) for s in labels]
        vals = [100 * float(r["MAPE"]) for r in rows]
        ax.bar(labels, vals, color="#2A6F97", alpha=0.85, edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("MAPE (%)")
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="x", rotation=20)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    barplot(axes[0], metrics_by_scenario, tr(lang, "分场景误差（MAPE）", "By scenario (MAPE)"), tr(lang, "场景", "Scenario"), map_scen=True)
    barplot(axes[1], metrics_by_power, tr(lang, "按功耗分位分层误差（MAPE）", "By power quantile bin (MAPE)"), tr(lang, "功耗分位", "Power bin"))
    barplot(axes[2], metrics_by_soc, tr(lang, "按初始SOC分段误差（MAPE）", "By initial SOC bin (MAPE)"), tr(lang, "SOC 分段", "SOC bin"))

    fig.suptitle(
        tr(lang, "Q2 分层验证：模型在哪里更准/更不准", "Q2 Stratified Validation: Where the model performs well/poorly"),
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_scenario_tte_violin(grid_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    """
    图4：各场景 TTE 分布（箱线图/小提琴图）。
    """
    if not grid_rows:
        return

    # 筛选 z0=1.0, aging=new 的数据
    rows = [r for r in grid_rows if abs(r["z0"] - 1.0) < 0.01 and r["aging"] == "new"]
    if not rows:
        rows = grid_rows[:5]  # fallback

    order = ["standby", "browsing", "video", "navigation", "gaming", "other"]
    scenarios = sorted(set(r["scenario"] for r in rows), key=lambda s: order.index(s) if s in order else 999)
    medians = [next((r["TTE_median_h"] for r in rows if r["scenario"] == s), 0) for s in scenarios]
    p10s = [next((r["TTE_p10_h"] for r in rows if r["scenario"] == s), 0) for s in scenarios]
    p90s = [next((r["TTE_p90_h"] for r in rows if r["scenario"] == s), 0) for s in scenarios]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(scenarios))

    # 绘制误差条（p10-p90）
    for i, (s, med, lo, hi) in enumerate(zip(scenarios, medians, p10s, p90s)):
        ax.bar(i, med, color="#2A6F97", alpha=0.85, edgecolor="white", width=0.6)
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], color="black", capsize=5, capthick=2)
        ax.text(i, hi + 0.3, f"{med:.1f}h", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([scen_label(s, lang) for s in scenarios], rotation=15)
    ax.set_xlabel(tr(lang, "使用场景", "Scenario"))
    ax.set_ylabel(tr(lang, "TTE (小时)", "TTE (hours)"))
    ax.set_title(
        tr(
            lang,
            "各场景 TTE 分布 (新电池, SOC=100%)\n误差条表示 P10-P90 不确定性范围",
            "Scenario TTE (new battery, SOC=100%)\nError bars show P10-P90 uncertainty",
        )
    )

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_heatmap_scenario_soc(grid_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    """
    图5：热力图 - 场景 × 初始 SOC 的中位 TTE（新电池）。
    """
    if not grid_rows:
        return

    # 筛选 aging=new
    rows = [r for r in grid_rows if r["aging"] == "new"]
    if not rows:
        return

    order = ["standby", "browsing", "video", "navigation", "gaming", "other"]
    scenarios = sorted(set(r["scenario"] for r in rows), key=lambda s: order.index(s) if s in order else 999)
    z0s = sorted(set(r["z0"] for r in rows), reverse=True)

    # 构建矩阵
    matrix = np.zeros((len(z0s), len(scenarios)))
    for i, z0 in enumerate(z0s):
        for j, scen in enumerate(scenarios):
            val = next((r["TTE_median_h"] for r in rows if r["scenario"] == scen and abs(r["z0"] - z0) < 0.01), np.nan)
            matrix[i, j] = val

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")

    # 添加数值标注
    for i in range(len(z0s)):
        for j in range(len(scenarios)):
            val = matrix[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=10,
                       color="white" if val < np.nanmean(matrix) else "black")

    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels([scen_label(s, lang) for s in scenarios], rotation=15)
    ax.set_yticks(np.arange(len(z0s)))
    ax.set_yticklabels([f"{int(z*100)}%" for z in z0s])
    ax.set_xlabel(tr(lang, "使用场景", "Scenario"))
    ax.set_ylabel(tr(lang, "初始 SOC", "Initial SOC"))
    ax.set_title(tr(lang, "TTE 热力图：场景 × 初始电量 (新电池)\n单位：小时", "TTE heatmap: scenario × initial SOC (new battery)\nUnits: hours"))

    fig.colorbar(im, ax=ax, label=tr(lang, "TTE (小时)", "TTE (hours)"))
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_heatmap_scenario_aging(grid_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    """
    图6：热力图 - 场景 × 老化状态的中位 TTE（SOC=100%）。
    """
    if not grid_rows:
        return

    # 筛选 z0=1.0
    rows = [r for r in grid_rows if abs(r["z0"] - 1.0) < 0.01]
    if not rows:
        return

    order = ["standby", "browsing", "video", "navigation", "gaming", "other"]
    scenarios = sorted(set(r["scenario"] for r in rows), key=lambda s: order.index(s) if s in order else 999)
    agings = ["new", "old", "eol"]  # 有序

    # 构建矩阵
    matrix = np.zeros((len(agings), len(scenarios)))
    for i, aging in enumerate(agings):
        for j, scen in enumerate(scenarios):
            val = next((r["TTE_median_h"] for r in rows if r["scenario"] == scen and r["aging"] == aging), np.nan)
            matrix[i, j] = val

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")

    for i in range(len(agings)):
        for j in range(len(scenarios)):
            val = matrix[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=11,
                       color="white" if val < np.nanmean(matrix) else "black")

    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels([scen_label(s, lang) for s in scenarios], rotation=15)
    ax.set_yticks(np.arange(len(agings)))
    ax.set_yticklabels(tr(lang, "新电池,老化,寿命末期", "New,Old,EOL").split(","))
    ax.set_xlabel(tr(lang, "使用场景", "Scenario"))
    ax.set_ylabel(tr(lang, "电池老化状态", "Battery aging state"))
    ax.set_title(tr(lang, "TTE 热力图：场景 × 老化状态 (满电启动)\n单位：小时", "TTE heatmap: scenario × aging state (SOC=100%)\nUnits: hours"))

    fig.colorbar(im, ax=ax, label=tr(lang, "TTE (小时)", "TTE (hours)"))
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_driver_stacked_bar(
    scenario_candidates: Dict[str, List[int]],
    phone_tests: Dict[int, PhoneTest],
    out_path: Path,
    *,
    lang: str = "cn",
) -> None:
    """
    图7：堆叠条形图 - 不同场景的组件功耗占比（驱动因素分析）。
    """
    scenarios = list(scenario_candidates.keys())

    # 聚合每个场景的平均功耗
    component_names = ["CPU", "GPU", "Display", "WiFi/BT", "Cellular", "GPS",
                       "Infrastructure", "Memory", "Other"]

    data = {c: [] for c in component_names}

    for scen in scenarios:
        candidates = scenario_candidates[scen]
        if not candidates:
            for c in component_names:
                data[c].append(0)
            continue

        # 计算该场景所有候选的平均功耗
        totals = {c: 0.0 for c in component_names}
        for pid in candidates:
            pt = phone_tests[pid]
            groups = component_groups_uW(pt)
            for c in component_names:
                if c in groups:
                    totals[c] += groups[c]
                elif c == "Other":
                    totals[c] += groups.get("Other", 0)

        total_power = sum(totals.values())
        for c in component_names:
            pct = (totals[c] / total_power * 100) if total_power > 0 else 0
            data[c].append(pct)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(scenarios))
    width = 0.6

    # 颜色映射
    colors = ["#2A6F97", "#F77F00", "#D62828", "#06D6A0", "#9B59B6",
              "#1ABC9C", "#E74C3C", "#3498DB", "#95A5A6"]

    bottom = np.zeros(len(scenarios))
    for i, c in enumerate(component_names):
        vals = np.array(data[c])
        ax.bar(x, vals, width, bottom=bottom, label=c, color=colors[i % len(colors)])
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([scen_label(s, lang) for s in scenarios], rotation=15)
    ax.set_xlabel(tr(lang, "使用场景", "Scenario"))
    ax.set_ylabel(tr(lang, "功耗占比 (%)", "Power share (%)"))
    ax.set_title(
        tr(
            lang,
            r"各场景组件功耗构成（驱动因素分析）" + "\n" + r"由模型可得 $\partial \ln(\mathrm{TTE})/\partial \ln(P_i) = -P_i / \sum_j P_j$（弹性 = −占比）",
            r"Component power shares by scenario (drivers)" + "\n" + r"Model implies $\partial \ln(\mathrm{TTE})/\partial \ln(P_i) = -P_i / \sum_j P_j$ (elasticity = −share)",
        )
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    ax.set_ylim(0, 100)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def compute_driver_elasticity(
    scenario_candidates: Dict[str, List[int]],
    phone_tests: Dict[int, PhoneTest],
) -> List[dict]:
    """Model-derived driver contribution via elasticity.

    Under constant power segments, TTE ∝ 1 / (sum_j P_j).
    Therefore:
        ∂ ln(TTE) / ∂ ln(P_i) = - P_i / (sum_j P_j)
    i.e. the elasticity equals minus the power share.

    We compute mean component shares per scenario and report elasticity.
    """
    component_names = ["CPU", "GPU", "Display", "WiFi/BT", "Cellular", "GPS", "Infrastructure", "Memory", "Other"]
    out: List[dict] = []
    for scen, pids in scenario_candidates.items():
        if not pids:
            continue
        totals = {c: 0.0 for c in component_names}
        for pid in pids:
            groups = component_groups_uW(phone_tests[int(pid)])
            for c in component_names:
                totals[c] += float(groups.get(c, 0.0))
        total_power = sum(totals.values())
        if total_power <= 0:
            continue
        for c in component_names:
            share = totals[c] / total_power
            out.append({
                "scenario": scen,
                "component": c,
                "mean_share": float(share),
                "elasticity": float(-share),
            })
    return out


def convergence_check(
    scenario_candidates: Dict[str, List[int]],
    phone_tests: Dict[int, PhoneTest],
    battery_state: BatteryState,
    k_sys2bat: float,
    *,
    z0: float = 1.0,
    N_list: List[int] = [50, 100, 200, 400],
    seed: int = 20260131,
    temp_model: str = "none",
    T_ref_c: float = 25.0,
    temp_alpha: float = 0.004,
    temp_clip: Tuple[float, float] = (0.85, 1.15),
) -> List[dict]:
    """Check stability of scenario sampling with increasing N.

    For each scenario, compute (P10, P50, P90) TTE estimates under a sequence of
    sample sizes N. If these stabilize quickly, the reported uncertainty bands are
    not artifacts of small-sample noise.
    """
    out = []
    rng = np.random.default_rng(int(seed))
    for scen, pids in scenario_candidates.items():
        for N in N_list:
            ttes = sample_tte_for_scenario(
                pids,
                phone_tests,
                battery_state,
                k_sys2bat,
                z0,
                rng,
                n_samples=int(N),
                temp_model=temp_model,
                T_ref_c=float(T_ref_c),
                temp_alpha=float(temp_alpha),
                temp_clip=temp_clip,
            )
            st = summarize_scalar(ttes)
            out.append({
                "scenario": scen,
                "N": int(N),
                "z0": float(z0),
                "TTE_p10_h": float(st["p10"]),
                "TTE_p50_h": float(st["p50"]),
                "TTE_p90_h": float(st["p90"]),
                "TTE_std_h": float(st["std"]),
                "n_valid": int(st["n"]),
            })
    return out


def plot_convergence(convergence_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    if not convergence_rows:
        return
    scenarios = sorted(set(r["scenario"] for r in convergence_rows))
    N_list = sorted(set(int(r["N"]) for r in convergence_rows))

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    palette = ["#2A6F97", "#F77F00", "#D62828", "#6A4C93", "#70A288", "#6C757D"]

    for i, scen in enumerate(scenarios):
        rs = [r for r in convergence_rows if r["scenario"] == scen]
        rs = sorted(rs, key=lambda r: int(r["N"]))
        y = [float(r["TTE_p50_h"]) for r in rs]
        y10 = [float(r["TTE_p10_h"]) for r in rs]
        y90 = [float(r["TTE_p90_h"]) for r in rs]
        ax.plot(
            N_list,
            y,
            marker="o",
            linewidth=2.2,
            color=palette[i % len(palette)],
            label=scen_label(scen, lang),
        )
        ax.fill_between(N_list, y10, y90, color=palette[i % len(palette)], alpha=0.12)

    ax.set_xlabel(tr(lang, "抽样次数 N", "Sampling size N"))
    ax.set_ylabel(tr(lang, "TTE 中位数 (小时)", "TTE median (hours)"))
    ax.set_title(
        tr(
            lang,
            "抽样收敛性检查（N 增大后 P50/P10/P90 是否稳定）\n稳定性增强了不确定性区间的可信度",
            "Sampling convergence (do P50/P10/P90 stabilize as N increases?)\nStability increases confidence in uncertainty bands",
        )
    )
    ax.legend(ncol=3, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


def plot_tte_reduction_ranking(grid_rows: List[dict], out_path: Path, *, lang: str = "cn") -> None:
    """
    图8：排名图 - 相对待机的 TTE 减少幅度（哪些活动最耗电）。
    """
    if not grid_rows:
        return

    # 筛选 z0=1.0, aging=new
    rows = [r for r in grid_rows if abs(r["z0"] - 1.0) < 0.01 and r["aging"] == "new"]
    if not rows:
        return

    # 以 standby 为基准
    standby_tte = next((r["TTE_median_h"] for r in rows if r["scenario"] == "standby"), None)
    if standby_tte is None or standby_tte <= 0:
        print("[警告] 无法找到 standby TTE，跳过排名图")
        return

    # 计算相对减少
    reductions = []
    for r in rows:
        if r["scenario"] == "standby":
            continue
        reduction = (standby_tte - r["TTE_median_h"]) / standby_tte * 100
        reductions.append((r["scenario"], reduction, r["TTE_median_h"]))

    # 排序（减少最多的在前）
    reductions.sort(key=lambda x: -x[1])

    fig, ax = plt.subplots(figsize=(8, 5))
    scenarios = [scen_label(r[0], lang) for r in reductions]
    values = [r[1] for r in reductions]
    ttes = [r[2] for r in reductions]

    colors = ["#D62828" if v > 50 else "#F77F00" if v > 30 else "#2A6F97" for v in values]
    bars = ax.barh(scenarios, values, color=colors, alpha=0.85)

    # 添加数值标注
    for i, (bar, tte) in enumerate(zip(bars, ttes)):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
               f"{values[i]:.0f}% (→{tte:.1f}h)", va="center", fontsize=10)

    ax.set_xlabel(tr(lang, "相对待机的 TTE 减少 (%)", "TTE reduction vs standby (%)"))
    ax.set_ylabel(tr(lang, "使用场景", "Scenario"))
    ax.set_title(
        tr(
            lang,
            f"场景耗电排名（基准：待机 {standby_tte:.1f}h）\n红色 > 50%，橙色 30-50%，蓝色 < 30%",
            f"Drain ranking (baseline: Standby {standby_tte:.1f}h)\nRed > 50%, Orange 30-50%, Blue < 30%",
        )
    )
    ax.axvline(50, color="#D62828", linestyle="--", alpha=0.5, label=tr(lang, "50% 减少", "50% reduction"))
    ax.axvline(30, color="#F77F00", linestyle="--", alpha=0.5, label=tr(lang, "30% 减少", "30% reduction"))
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(values) * 1.2 if values else 100)

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[保存] {out_path}")
    maybe_show(fig)
    plt.close(fig)


# =============================================================================
# 主函数 (Main)
# =============================================================================


def main() -> int:
    """
    Q2 TTE 预测脚本主函数。

    执行流程：
    1. 加载数据（电池状态 + 手机测试）
    2. 估计 k_sys2bat 并交叉验证
    3. 构建使用场景候选集
    4. 批量计算 TTE 网格
    5. 验证模型与基线
    6. 生成 8 张可视化图
    7. 保存所有结果
    """
    parser = argparse.ArgumentParser(description="Q2 TTE 预测与不确定性量化")
    parser.add_argument("--seed", type=int, default=20260131, help="随机种子")
    parser.add_argument("--ref-state", type=str, default="D3_Cell01_new", help="参考电池状态 ID")
    parser.add_argument("--z0-list", type=str, default="1.0,0.8,0.5,0.25", help="初始 SOC 列表")
    parser.add_argument("--aging-levels", type=int, default=3, choices=[3, 6], help="老化等级数量")
    parser.add_argument("--n-per-scenario", type=int, default=200, help="每场景抽样数")
    parser.add_argument("--temp-model", type=str, default="none", choices=["none", "linear"], help="温度模型")
    parser.add_argument("--temp-ref", type=float, default=25.0, help="参考温度 (C)")
    parser.add_argument("--temp-alpha", type=float, default=0.004, help="温度系数 (/C)")
    parser.add_argument("--temp-clip", type=str, default="0.85,1.15", help="温度因子裁剪范围")
    parser.add_argument("--master", type=str, default="", help="主表路径（可选覆盖）")
    parser.add_argument("--battery-states", type=str, default="", help="电池状态表路径（可选覆盖）")
    parser.add_argument("--cv-train-frac", type=float, default=0.7, help="交叉验证训练集比例")
    parser.add_argument(
        "--lang",
        type=str,
        default="both",
        choices=["cn", "en", "both"],
        help="图表语言: cn|en|both (默认 both 同时输出中文与英文版本)",
    )
    args = parser.parse_args()

    # 解析参数
    clip_parts = [p.strip() for p in str(args.temp_clip).split(",") if p.strip()]
    if len(clip_parts) != 2:
        raise RuntimeError("--temp-clip 应为 '0.85,1.15' 格式")
    temp_clip = (float(clip_parts[0]), float(clip_parts[1]))

    z0_list = [float(x.strip()) for x in args.z0_list.split(",") if x.strip()]

    if args.aging_levels == 3:
        aging_labels = ["new", "old", "eol"]
    else:
        aging_labels = ["new", "slight", "moderate", "aged", "old", "eol"]

    # 配置 matplotlib
    configure_matplotlib()

    # 解析路径
    project_root = find_workspace_root(Path(__file__))
    master_path = Path(args.master) if args.master else project_root / "mcm2026参考" / "A题数据" / "MCM2026A题锂电池数据表：master_modeling_table.csv"
    battery_state_path = Path(args.battery_states) if args.battery_states else project_root / "mcm2026参考" / "A题数据" / "MCM2026_battery_state_table.csv"

    print("=" * 60)
    print("MCM 2026 Problem A - Q2 TTE 预测")
    print("=" * 60)
    print(f"[路径] 主表: {master_path}")
    print(f"[路径] 电池状态表: {battery_state_path}")
    print(f"[参数] 种子: {args.seed}")
    print(f"[参数] 初始 SOC: {z0_list}")
    print(f"[参数] 老化等级: {aging_labels}")
    print(f"[参数] 每场景抽样: {args.n_per_scenario}")

    if not master_path.exists():
        raise FileNotFoundError(f"主表未找到: {master_path}")
    if not battery_state_path.exists():
        raise FileNotFoundError(f"电池状态表未找到: {battery_state_path}")

    # 创建输出目录
    out_data = Path("q2_data")
    out_fig = Path("q2_figures")
    ensure_dir(out_data)
    ensure_dir(out_fig)

    # =================================================================
    # Step 1: 加载数据
    # =================================================================
    print("\n[Step 1] 加载数据...")
    battery_states = load_battery_states(battery_state_path)
    print(f"  - 加载 {len(battery_states)} 个电池状态")

    if args.ref_state not in battery_states:
        raise RuntimeError(f"参考状态 '{args.ref_state}' 不存在")
    ref_state = battery_states[args.ref_state]
    print(f"  - 参考状态: {ref_state.battery_state_id}, SOH={ref_state.SOH:.3f}")

    # OCV 正性验证（继承自 Q1 的改进）
    # 解析 TTE 公式依赖 F(z)=∫OCV 的正性
    print("\n[OCV 验证] 检查 OCV(z) > 0 (解析 TTE 公式的前提条件)...")
    z_grid = np.linspace(0.0, 1.0, 1001)
    ocv_rows, ocv_summary = analyze_ocv_positivity(battery_states, z_grid=z_grid, tol_V=1e-6)

    # 保存 OCV 检查报告
    ocv_report_path = out_data / "q2_ocv_positivity_check.csv"
    with ocv_report_path.open("w", newline="", encoding="utf-8") as f:
        if ocv_rows:
            w = csv.DictWriter(f, fieldnames=list(ocv_rows[0].keys()))
            w.writeheader()
            w.writerows(sorted(ocv_rows, key=lambda r: float(r["total_drop_mV"]), reverse=True))
    print(f"  [保存] {ocv_report_path}")

    print(f"  - 电池状态数: {ocv_summary['n_states']}")
    print(f"  - OCV>0 (正性): {ocv_summary['n_positive']}/{ocv_summary['n_states']} ✓" if ocv_summary['all_positive'] else f"  - OCV>0: {ocv_summary['n_positive']}/{ocv_summary['n_states']} ⚠")
    print(f"  - 全局最小 OCV: {ocv_summary['global_min_ocv_V']:.4f} V")
    if not ocv_summary['all_positive']:
        print("  [警告] 存在 OCV ≤ 0 的状态，解析 TTE 公式可能产生无效结果！")

    phone_tests = extract_phone_tests_for_state(master_path, args.ref_state)
    print(f"  - 加载 {len(phone_tests)} 条手机测试记录")

    # =================================================================
    # Step 2: 估计 k_sys2bat
    # =================================================================
    print("\n[Step 2] 估计系统-电池功率耦合系数 k_sys2bat...")
    rng = np.random.default_rng(args.seed)

    k_rows = compute_k_rows(phone_tests, ref_state)
    k_values = np.array([r["k_sys2bat_i"] for r in k_rows], dtype=float)
    k_stats = summarize_scalar(k_values)
    k_sys2bat = float(k_stats["p50"])

    print(f"  - 有效样本: {k_stats['n']}")
    print(f"  - P10: {k_stats['p10']:.4f}")
    print(f"  - P50 (使用): {k_stats['p50']:.4f}")
    print(f"  - P90: {k_stats['p90']:.4f}")

    # 交叉验证
    k_fit, train_metrics, test_metrics, k_cv_rows = cross_validate_k(
        k_rows, seed=args.seed, train_frac=args.cv_train_frac
    )
    print(f"\n[k_sys2bat 交叉验证]")
    print(f"  训练集: n={train_metrics['n']}, 中位误差={100*train_metrics['medare']:.2f}%")
    print(f"  测试集: n={test_metrics['n']}, 中位误差={100*test_metrics['medare']:.2f}%")

    # 保存 k 数据
    k_per_path = out_data / "q2_k_sys2bat_per_test.csv"
    with k_per_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(k_rows[0].keys()) if k_rows else [])
        w.writeheader()
        w.writerows(k_rows)
    print(f"  [保存] {k_per_path}")

    # =================================================================
    # Step 3: 构建场景候选集
    # =================================================================
    print("\n[Step 3] 构建使用场景候选集...")
    scenario_candidates, scenario_rules = build_scenario_candidates(phone_tests, min_candidates=60)
    for scen, cands in scenario_candidates.items():
        print(f"  - {scen}: {len(cands)} 个候选测试")

    # 保存场景规则（可复现阈值 + 回退策略）
    rules_path = out_data / "q2_scenario_rules.csv"
    with rules_path.open("w", newline="", encoding="utf-8") as f:
        if scenario_rules:
            w = csv.DictWriter(f, fieldnames=list(scenario_rules[0].keys()))
            w.writeheader()
            w.writerows(scenario_rules)
    print(f"  [保存] {rules_path}")

    # 分场景 k_s（低成本改进项）：仍用鲁棒中位数，但按场景分别估计
    k_by_pid = {int(r["phone_test_id"]): float(r["k_sys2bat_i"]) for r in k_rows}
    k_by_scenario: Dict[str, float] = {}
    k_s_rows: List[dict] = []
    for scen, pids in scenario_candidates.items():
        ks = np.array([k_by_pid.get(int(pid), float("nan")) for pid in pids], dtype=float)
        ks = ks[np.isfinite(ks) & (ks > 0)]
        st = summarize_scalar(ks)
        k_by_scenario[scen] = float(st["p50"]) if st["n"] else float("nan")
        k_s_rows.append({
            "scenario": scen,
            "n": int(st["n"]),
            "k_p10": float(st["p10"]),
            "k_p50": float(st["p50"]),
            "k_p90": float(st["p90"]),
            "k_mean": float(st["mean"]),
            "k_std": float(st["std"]),
        })
    k_s_path = out_data / "q2_k_sys2bat_by_scenario.csv"
    with k_s_path.open("w", newline="", encoding="utf-8") as f:
        if k_s_rows:
            w = csv.DictWriter(f, fieldnames=list(k_s_rows[0].keys()))
            w.writeheader()
            w.writerows(k_s_rows)
    print(f"  [保存] {k_s_path}")

    # =================================================================
    # Step 4: 批量计算 TTE 网格
    # =================================================================
    print("\n[Step 4] 批量计算 TTE 网格 (场景 × SOC × 老化)...")
    grid_rows = grid_tte(
        scenario_candidates,
        phone_tests,
        battery_states,
        k_sys2bat,
        k_values,
        z0_list,
        aging_labels,
        rng,
        args.n_per_scenario,
        args.temp_model,
        float(args.temp_ref),
        float(args.temp_alpha),
        temp_clip,
        dataset=ref_state.battery_dataset, cell=ref_state.battery_cell
    )
    print(f"  - 计算 {len(grid_rows)} 个组合")

    # 保存网格结果
    grid_path = out_data / "q2_tte_grid.csv"
    with grid_path.open("w", newline="", encoding="utf-8") as f:
        if grid_rows:
            w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
            w.writeheader()
            w.writerows(grid_rows)
    print(f"  [保存] {grid_path}")

    # 抽样收敛性检查：展示 N=200 的统计不是“抽样凑出来的”
    conv_rows = convergence_check(
        scenario_candidates,
        phone_tests,
        ref_state,
        k_sys2bat,
        z0=1.0,
        N_list=[50, 100, 200, 400],
        seed=int(args.seed),
        temp_model=args.temp_model,
        T_ref_c=float(args.temp_ref),
        temp_alpha=float(args.temp_alpha),
        temp_clip=temp_clip,
    )
    conv_path = out_data / "q2_convergence.csv"
    with conv_path.open("w", newline="", encoding="utf-8") as f:
        if conv_rows:
            w = csv.DictWriter(f, fieldnames=list(conv_rows[0].keys()))
            w.writeheader()
            w.writerows(conv_rows)
    print(f"  [保存] {conv_path}")

    # 打印部分结果
    print("\n[TTE 预测结果示例 (SOC=100%, 新电池)]")
    print("-" * 50)
    for r in grid_rows:
        if abs(r["z0"] - 1.0) < 0.01 and r["aging"] == "new":
            print(f"  {r['scenario']:12s}: {r['TTE_median_h']:.2f}h (P10={r['TTE_p10_h']:.2f}, P90={r['TTE_p90_h']:.2f})")

    # =================================================================
    # Step 5: 验证模型
    # =================================================================
    print("\n[Step 5] 验证模型 (TTE_model vs t_empty_h_est)...")
    validation_rows = validate_against_t_empty(
        phone_tests,
        ref_state,
        k_sys2bat,
        scenario_candidates,
        k_by_scenario=None,
        temp_model=args.temp_model,
        T_ref_c=float(args.temp_ref),
        temp_alpha=float(args.temp_alpha),
        temp_clip=temp_clip,
    )
    validation_rows_k_s = validate_against_t_empty(
        phone_tests,
        ref_state,
        k_sys2bat,
        scenario_candidates,
        k_by_scenario=k_by_scenario,
        temp_model=args.temp_model,
        T_ref_c=float(args.temp_ref),
        temp_alpha=float(args.temp_alpha),
        temp_clip=temp_clip,
    )

    # 总体指标（硬量化：MAE/MAPE/RMSE）
    y_pred = np.array([safe_float(r.get("TTE_model_h"), float("nan")) for r in validation_rows], dtype=float)
    y_true = np.array([safe_float(r.get("t_empty_h_est"), float("nan")) for r in validation_rows], dtype=float)
    overall = regression_metrics(y_pred, y_true)
    print(f"  - 有效比较: {overall['n']} 条")
    print(f"  - MAE:  {overall['mae']:.3f} h")
    print(f"  - RMSE: {overall['rmse']:.3f} h")
    print(f"  - MAPE: {100*overall['mape']:.2f}%")

    # 分层误差（按场景/功耗分位/初始SOC分段）
    by_scenario = group_metrics(validation_rows, group_key="scenario", pred_key="TTE_model_h", true_key="t_empty_h_est")
    by_power = group_metrics(validation_rows, group_key="power_bin", pred_key="TTE_model_h", true_key="t_empty_h_est")
    by_soc = group_metrics(validation_rows, group_key="soc_bin", pred_key="TTE_model_h", true_key="t_empty_h_est")

    # 保存验证数据（全局k 与 分场景k_s）
    valid_path = out_data / "q2_validation.csv"
    with valid_path.open("w", newline="", encoding="utf-8") as f:
        if validation_rows:
            w = csv.DictWriter(f, fieldnames=list(validation_rows[0].keys()))
            w.writeheader()
            w.writerows(validation_rows)
    print(f"  [保存] {valid_path}")

    valid_k_path = out_data / "q2_validation_k_by_scenario.csv"
    with valid_k_path.open("w", newline="", encoding="utf-8") as f:
        if validation_rows_k_s:
            w = csv.DictWriter(f, fieldnames=list(validation_rows_k_s[0].keys()))
            w.writeheader()
            w.writerows(validation_rows_k_s)
    print(f"  [保存] {valid_k_path}")

    # 保存量化指标
    overall_path = out_data / "q2_validation_metrics_overall.csv"
    with overall_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["n", "MAE_h", "RMSE_h", "MAPE", "MAPE_pct", "bias_h", "median_AE_h"])
        w.writeheader()
        w.writerow({
            "n": overall["n"],
            "MAE_h": overall["mae"],
            "RMSE_h": overall["rmse"],
            "MAPE": overall["mape"],
            "MAPE_pct": 100 * overall["mape"],
            "bias_h": overall["bias"],
            "median_AE_h": overall["median_ae"],
        })
    print(f"  [保存] {overall_path}")

    for name, rows_ in [
        ("q2_validation_metrics_by_scenario.csv", by_scenario),
        ("q2_validation_metrics_by_power_bin.csv", by_power),
        ("q2_validation_metrics_by_soc_bin.csv", by_soc),
    ]:
        p = out_data / name
        with p.open("w", newline="", encoding="utf-8") as f:
            if rows_:
                w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
                w.writeheader()
                w.writerows(rows_)
        print(f"  [保存] {p}")

    # 对比：全局k vs 分场景k_s 的误差下降幅度
    by_scenario_g = by_scenario
    by_scenario_l = group_metrics(validation_rows_k_s, group_key="scenario", pred_key="TTE_model_h", true_key="t_empty_h_est")
    compare_path = out_data / "q2_validation_metrics_compare_k.csv"
    with compare_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "n", "MAPE_global_pct", "MAPE_k_s_pct", "delta_pct_points"])
        w.writeheader()
        gmap = {r["group_value"]: r for r in by_scenario_g}
        lmap = {r["group_value"]: r for r in by_scenario_l}
        for scen in sorted(set(gmap.keys()) | set(lmap.keys())):
            rg = gmap.get(scen, {})
            rl = lmap.get(scen, {})
            n = int(rl.get("n", rg.get("n", 0)) or 0)
            mg = 100 * float(rg.get("MAPE", float("nan")))
            ml = 100 * float(rl.get("MAPE", float("nan")))
            w.writerow({
                "scenario": scen,
                "n": n,
                "MAPE_global_pct": mg,
                "MAPE_k_s_pct": ml,
                "delta_pct_points": (ml - mg) if np.isfinite(mg) and np.isfinite(ml) else float("nan"),
            })
    print(f"  [保存] {compare_path}")

    # 额外验证：在多个电池老化状态上重复验证指标（new/old/eol）
    print("\n[额外验证] 多电池状态一致性检验 (new/old/eol)...")
    ref_parts = str(args.ref_state).split("_")
    prefix = ref_parts[0] if len(ref_parts) >= 1 else ""
    cell = ref_parts[1] if len(ref_parts) >= 2 else ""
    validate_labels = ["new", "old", "eol"]

    validate_state_ids: List[str] = []
    for lbl in validate_labels:
        sid = f"{prefix}_{cell}_{lbl}" if prefix and cell else ""
        if sid and sid in battery_states:
            validate_state_ids.append(sid)

    # 至少包含参考状态
    if args.ref_state not in validate_state_ids and args.ref_state in battery_states:
        validate_state_ids.insert(0, str(args.ref_state))

    multi_rows: List[dict] = []
    for sid in validate_state_ids:
        st = battery_states[sid]
        pts = extract_phone_tests_for_state(master_path, sid)
        # 对每个电池状态分别估计 k（保持方法一致，避免不公平比较）
        k_rows_s = compute_k_rows(pts, st)
        k_vals_s = np.array([r["k_sys2bat_i"] for r in k_rows_s], dtype=float)
        k_vals_s = k_vals_s[np.isfinite(k_vals_s) & (k_vals_s > 0)]
        k_s = float(np.median(k_vals_s)) if k_vals_s.size else float("nan")

        val_rows_s = validate_against_t_empty(
            pts,
            st,
            k_s,
            scenario_candidates,
            k_by_scenario=None,
            temp_model=args.temp_model,
            T_ref_c=float(args.temp_ref),
            temp_alpha=float(args.temp_alpha),
            temp_clip=temp_clip,
        )
        y_pred = np.array([r.get("TTE_model_h", float("nan")) for r in val_rows_s], dtype=float)
        y_true = np.array([r.get("t_empty_h_est", float("nan")) for r in val_rows_s], dtype=float)
        met_s = regression_metrics(y_pred, y_true)

        multi_rows.append({
            "battery_state_id": st.battery_state_id,
            "battery_state_label": st.battery_state_label,
            "SOH": float(st.SOH),
            "k_median": float(k_s),
            "n": int(met_s["n"]),
            "MAE_h": float(met_s["mae"]),
            "RMSE_h": float(met_s["rmse"]),
            "MAPE": float(met_s["mape"]),
            "MAPE_pct": float(100 * met_s["mape"]),
            "bias_h": float(met_s["bias"]),
            "median_AE_h": float(met_s["median_ae"]),
        })
        print(f"  - {st.battery_state_id}: n={met_s['n']}  MAPE={100*met_s['mape']:.2f}%  MAE={met_s['mae']:.3f}h")

    multi_path = out_data / "q2_validation_metrics_by_battery_state.csv"
    with multi_path.open("w", newline="", encoding="utf-8") as f:
        if multi_rows:
            w = csv.DictWriter(f, fieldnames=list(multi_rows[0].keys()))
            w.writeheader()
            w.writerows(multi_rows)
    print(f"  [保存] {multi_path}")

    # =================================================================
    # Step 6: 生成可视化
    # =================================================================
    print("\n[Step 6] 生成可视化图表...")

    # 保存驱动因素的“弹性”定量表（模型推导的贡献）
    driver_elast = compute_driver_elasticity(scenario_candidates, phone_tests)
    driver_path = out_data / "q2_driver_elasticity.csv"
    with driver_path.open("w", newline="", encoding="utf-8") as f:
        if driver_elast:
            w = csv.DictWriter(f, fieldnames=list(driver_elast[0].keys()))
            w.writeheader()
            w.writerows(driver_elast)
    print(f"  [保存] {driver_path}")

    langs = ["cn"] if args.lang == "cn" else (["en"] if args.lang == "en" else ["cn", "en"])

    for lang in langs:
        # 图1: k_sys2bat 分布
        plot_k_hist(k_values, k_stats, fig_path(out_fig, "q2_fig1_k_sys2bat_hist.png", lang), lang=lang)

        # 图2: k 交叉验证
        plot_cv(k_cv_rows, fig_path(out_fig, "q2_fig2_k_cv.png", lang), lang=lang)

        # 图3: 验证面板
        plot_validation_panel(
            validation_rows,
            scenario_candidates,
            phone_tests,
            fig_path(out_fig, "q2_fig3_validation_panel.png", lang),
            lang=lang,
        )

        # 图3b: 分层误差（场景/功耗分位/SOC分段）
        plot_validation_stratified(
            by_scenario,
            by_power,
            by_soc,
            fig_path(out_fig, "q2_fig3b_validation_stratified.png", lang),
            lang=lang,
        )

        # 图4: 场景 TTE 分布
        plot_scenario_tte_violin(grid_rows, fig_path(out_fig, "q2_fig4_scenario_tte.png", lang), lang=lang)

        # 图5: 热力图 场景×SOC
        plot_heatmap_scenario_soc(grid_rows, fig_path(out_fig, "q2_fig5_heatmap_soc.png", lang), lang=lang)

        # 图6: 热力图 场景×老化
        plot_heatmap_scenario_aging(grid_rows, fig_path(out_fig, "q2_fig6_heatmap_aging.png", lang), lang=lang)

        # 图7: 驱动因素堆叠条形图
        plot_driver_stacked_bar(
            scenario_candidates,
            phone_tests,
            fig_path(out_fig, "q2_fig7_driver_stacked.png", lang),
            lang=lang,
        )

        # 图8: TTE 减少排名
        plot_tte_reduction_ranking(grid_rows, fig_path(out_fig, "q2_fig8_tte_ranking.png", lang), lang=lang)

        # 图9: 分场景 k_s
        plot_k_by_scenario(k_s_rows, fig_path(out_fig, "q2_fig9_k_by_scenario.png", lang), lang=lang)

        # 图10: k_s 是否改善误差（MAPE）
        plot_k_s_improvement(
            by_scenario_g,
            by_scenario_l,
            fig_path(out_fig, "q2_fig10_k_s_improvement.png", lang),
            lang=lang,
        )

        # 图11: 抽样收敛性
        plot_convergence(conv_rows, fig_path(out_fig, "q2_fig11_convergence.png", lang), lang=lang)

    # =================================================================
    # 完成
    # =================================================================
    print("\n" + "=" * 60)
    print("Q2 TTE 预测完成！")
    print("=" * 60)
    print(f"[输出目录]")
    print(f"  数据: {out_data.absolute()}")
    print(f"  图表: {out_fig.absolute()}")
    print("\n[生成文件]")
    for f in sorted(out_data.glob("*.csv")):
        print(f"  - {f.name}")
    for f in sorted(out_fig.glob("*.png")):
        print(f"  - {f.name}")

    # =================================================================
    # 可能的报错与解决方案
    # =================================================================
    print("\n" + "=" * 60)
    print("常见问题与解决方案")
    print("=" * 60)
    print("""
1) FileNotFoundError: 主表未找到
   - 原因: 脚本无法定位数据文件
   - 解决: 使用 --master 和 --battery-states 指定绝对路径
   - 示例: python q2_tte_predictions.py --master "/path/to/master.csv"

2) ModuleNotFoundError: No module named 'numpy' / 'matplotlib'
   - 解决: pip install numpy matplotlib
   - 或使用虚拟环境: /Users/marqjia/.venvs/mcm2026/bin/python -m pip install numpy matplotlib

3) 中文显示为方块
   - 原因: 系统缺少中文字体
   - 解决: macOS 通常已有 PingFang SC；Windows 需确保有 Microsoft YaHei
   - 代码已内置字体候选链，会自动尝试

4) 负号显示异常 (方块)
   - 原因: Unicode 负号渲染问题
   - 解决: 代码已设置 axes.unicode_minus=False

5) 图形无法弹窗显示
   - 原因: 后端是 Agg (无 GUI 环境)
   - 解决: 图形已保存到 q2_figures/，可直接查看文件
   - 或安装 GUI 后端: pip install PyQt5

6) TTE 计算结果为 NaN
   - 原因: P_total_uW <= 0 或 Q_eff <= 0
   - 解决: 代码已自动过滤无效数据，统计会显示有效样本数

7) 验证误差较大
   - 原因: 恒功率模型与恒流估计 (t_empty_h_est) 的物理差异
   - 说明: 这是预期行为，误差分布图可用于分析模型适用范围
""")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
