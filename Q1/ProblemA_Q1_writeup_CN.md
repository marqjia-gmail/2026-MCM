# 2026 MCM Problem A — 第 1 问写作稿（模型 → 求解 → 分析）

本文严格按“**模型 → 求解 → 分析**”的递进顺序组织，并且所有公式与变量都与提供的数据表字段一一对应。文中不设置独立的“模型假设/符号说明/推广应用”章节。

下文引用的图表与 CSV 均由脚本生成：

`2026-A解题/Q1/Q1-solution/q1_soc_model.py`

---

## 1. 题意到数据的映射（为什么本问不需要拍脑袋给功耗常数）

第 1 问要求建立显式连续时间 SOC 机理模型：耗电由多个手机组件负载叠加而成，电池历史（老化）与温度会影响有效容量与性能。

我们直接使用拼接主表，将题面因素映射为可量化字段：

- 主表：`mcm2026参考/A题数据/MCM2026A题锂电池数据表：master_modeling_table.csv`
  - 每一行是“phone_test × battery_state”的组合样本。
  - 手机侧关键字段：`P_total_uW`、组件功耗列（CPU/GPU/Display/WLANBT/CELLULAR/GPS/INFRASTRUCTURE/Memory...）、`Brightness`、`TOTAL_DATA_WIFI_BYTES`、`soc0`、`temp_c`、`I_obs_A`。
- 电池状态表：`mcm2026参考/A题数据/MCM2026_battery_state_table.csv`
  - 给出老化状态对应的电池参数：`Q_eff_C`、`SOH`、以及 OCV 多项式系数 `ocv_c0..ocv_c5`。

因此，屏幕、处理器、网络、GPS、后台/基础设施等负载均来自数据列，不需要外部“套常数”。

---

## 2. 连续时间机理模型（Model）

### 2.1 手机侧负载：从组件功耗列构造系统功率

记手机侧系统功率为 \(P_{\mathrm{sys}}(t)\)。主表提供 `P_total_uW`（系统聚合功耗代理，由组件功耗列求和得到）。换算为 W：

\[
P_{\mathrm{sys}}(t)=P_{\mathrm{total\_uW}}\times 10^{-6}.
\]

同时，为了后续“驱动因素解释”，我们按组汇总组件功耗，并在口径层面做**可加性（叠加）假设**；未显式分组/交互/底噪开销统一并入残差项 Other：

\[
P_{\mathrm{sys}} = \sum_i P_i = P_{\mathrm{CPU}} + P_{\mathrm{GPU}} + P_{\mathrm{Display}} + P_{\mathrm{Net}} + P_{\mathrm{GPS}} + P_{\mathrm{Infra}} + P_{\mathrm{Mem}} + P_{\mathrm{Other}}.
\]

例如：

- \(P_{\mathrm{CPU}}\)：`CPU_BIG_ENERGY_UW + CPU_MID_ENERGY_UW + CPU_LITTLE_ENERGY_UW`
- \(P_{\mathrm{GPU}}\)：`GPU_ENERGY_UW + GPU3D_ENERGY_UW`
- \(P_{\mathrm{Display}}\)：`Display_ENERGY_UW + L22M_DISP_ENERGY_UW`
- \(P_{\mathrm{Net}}\)：`WLANBT_ENERGY_UW + CELLULAR_ENERGY_UW (+ .1)`
- 等。

### 2.2 电池侧：用 OCV(SOC) 表示剩余能量（显式写出温度）

令 \(z(t)\in[0,1]\) 表示 SOC。对给定电池老化状态，状态表提供老化相关的参考有效电荷量与 OCV 曲线：

- \(Q_{\mathrm{ref}}\)（C，对应 `Q_eff_C`）
- \(SOH\)（对应 `SOH`）
- 开路电压函数（五次多项式）：

\[
OCV(z) = c_0 + c_1 z + c_2 z^2 + c_3 z^3 + c_4 z^4 + c_5 z^5.
\]

为把温度作用写清楚（并与数据字段 `temp_c` 对齐），我们定义

\[
Q_{\mathrm{eff}}(T,SOH)=Q_{\mathrm{ref}}(SOH)\,f_T(T).
\]

在 Q1 中取 \(f_T(T)\equiv 1\)（温度作为观测量保留，用于描述/分层与后续敏感性），但模型形式已显式写出。

采用 OCV 能量近似，将 SOC 与剩余能量建立机制联系：

\[
E(z)=Q_{\mathrm{eff}}(T,SOH)\int_0^{z} OCV(\xi)\,d\xi.
\]

该表达式把电池历史显式写入模型：老化通过 \(Q_{\mathrm{eff}}\)（容量衰减）与 \(OCV\)（电压曲线变化）共同影响可用能量。

### 2.3 功耗口径一致性：系统→电池耦合系数 \(k_{\mathrm{sys\to bat}}\)

主表的系统功率代理 \(P_{\mathrm{sys}}\) 不必然等于电池端电功率（存在计量口径差异与电源路径效率）。为确保物理一致性，引入单一系统→电池耦合系数：

\[
P_{\mathrm{bat}}(t)=k_{\mathrm{sys\to bat}}\,P_{\mathrm{sys}}(t).
\]

对每条 phone test，主表还给出放电电流代理 `I_obs_A` 与初始 SOC `soc0`。`I_obs_A` 来自 AndroWatts 的统计窗口，是放电电流的**聚合/均值尺度代理**（并非瞬时电流），因此 \(k_i\) 表示平均意义下的系统→电池功率耦合。在该 SOC 下，电池端功率量级代理可写为 \(\bar I_{\mathrm{obs}}\,OCV(z_0)\)。据此估计：

\[
k_i = \frac{I_{\mathrm{obs}}\,OCV(z_0)}{P_{\mathrm{sys}}},\qquad k_{\mathrm{sys\to bat}} = \mathrm{median}(k_i).
\]

其中 \(k_{\mathrm{sys\to bat}}\) 可理解为“口径换算 + PMIC/电源路径效率 + 统计耦合误差”的合并系数。

这一过程不是“拟合结果曲线”，而是通过物理恒等关系做功耗口径校正。

### 2.4 连续时间 SOC 动力学方程（IVP）

能量守恒：

\[
\frac{dE}{dt}=-P_{\mathrm{bat}}(t).
\]

由链式法则 \(dE/dt = Q_{\mathrm{eff}}(T,SOH)\,OCV(z)\,dz/dt\)，得到显式 ODE：

\[
\boxed{\frac{dz}{dt}=-\frac{P_{\mathrm{bat}}(t)}{Q_{\mathrm{eff}}(T,SOH)\,OCV(z(t))}},\qquad z(0)=z_0.
\]

该方程自然解释“末段掉电更快”：当 \(z\) 下降时 \(OCV(z)\) 通常下降，导致在同一功率负载下 \(|dz/dt|\) 增大。

---

## 3. 求解流程（Solution）

### 3.1 快速无偏的数据抽取（避免全表重算）

主表是 phone tests 与 battery states 的笛卡尔积。为得到“每个 phone_test 一条记录”，我们按键筛选：

- `battery_state_id == D3_Cell01_new`

这会得到恰好 **1000** 条唯一 `phone_test_id` 记录（每个 phone test 一条），并非“取前/取后 N 行”。随后在这 1000 条上做随机抽样与场景构造。

### 3.2 \(k_{\mathrm{sys\to bat}}\) 的数据估计与交叉验证

以参考电池状态 `D3_Cell01_new` 计算 phone tests 的 \(k_i\) 并取其中位数作为 \(k_{\mathrm{sys\to bat}}\)。为避免“用同一数据自证”，我们额外做 70/30 切分：在训练集估计 \(k\)，并在测试集上检验 \(k\cdot P_{\mathrm{sys}}\) 对 \(I_{\mathrm{obs}}OCV(z_0)\) 的一致性误差。

### 3.3 用 OCV 积分实现稳定的 SOC 推进

定义

\[
F(z)=\int_0^z OCV(\xi)\,d\xi.
\]

则由 ODE 有

\[
\frac{dF}{dt}=-\frac{P_{\mathrm{bat}}}{Q_{\mathrm{eff}}(T,SOH)}.
\]

在分段常功率负载下，\(F\) 线性下降。对步长 \(\Delta t\)：

\[
F_{t+\Delta t}=F_t-\frac{P_{\mathrm{bat}}}{Q_{\mathrm{eff}}(T,SOH)}\Delta t.
\]

由于 \(F'(z)=OCV(z)\)，只要 \(OCV(z)>0\) 则 \(F(z)\) 在 \([0,1]\) 严格单调递增，从而可用二分法稳定反解 \(F\to z\) 得到 \(SOC(t)\)。我们在 \([0,1]\) 的密集网格上检查 36 个电池状态的 OCV 多项式：均满足 \(\min OCV(z)>0\)（全局最小值约 2.711 V）。作为合理性检验，我们同时检查 OCV 的单调性：Dataset 3 的 OCV 曲线为单调不减；Dataset 5 的五次多项式拟合存在轻微局部振荡（单步最大下降约 1.7 mV），但不影响 \(F\) 的可逆性。详细结果见 `Q1-solution/data/q1_ocv_monotonicity_report.csv`。

![](Q1-solution/figures/q1_fig_ocv_monotonicity.png)

### 3.4 情景构造：规则筛选 + 候选集内随机抽取

为了避免“永远选极值”造成偏差，我们采用：

1) 规则筛选定义候选集合（例如 gaming=CPU+GPU 高分位，video=Wi‑Fi bytes 高分位且显示功耗不低）；
2) 在候选集中随机抽取 1 条代表记录（固定随机种子保证可复现）。

选中的 `phone_test_id` 与关键特征保存于 `Q1-solution/data/q1_selected_scenarios.csv`。

---

## 4. 结果展示（Results）

### 4.1 不同老化档位的 OCV 曲线

图 1 展示 Dataset 3、Cell01 在 new→eol 六个档位下的 \(OCV(SOC)\) 曲线。

![](Q1-solution/figures/q1_fig_ocv_by_aging.png)

### 4.2 \(k_{\mathrm{sys\to bat}}\) 分布、取值与泛化检验

对 phone tests（参考状态 `D3_Cell01_new`）估计得到：

- \(k_{\mathrm{sys\to bat}}\) 中位数 \(\approx 0.039323\)
- P10–P90 \(\approx [0.035668,\,0.044136]\)

其分布如图 2，交叉验证诊断如图 3。

在 70/30 切分（seed=20260131）下，训练集估计的 \(k\) 在测试集上的中位数绝对相对误差约 5.4%（均值约 6.5%），相对基准为 \(P_{\mathrm{proxy}}=I_{\mathrm{obs}}\,OCV(z_0)\)。

![](Q1-solution/figures/q1_fig_kconv_hist.png)

![](Q1-solution/figures/q1_fig_k_sys2bat_cv.png)

### 4.3 组件功耗构成（默认使用全体 phone tests）

默认在全体 phone tests 上按组统计平均功耗占比。图 4 给出可视化：CPU 与屏幕为主导项，Other 为未分组/交互残差。

- CPU：45.0%
- Display：13.0%
- Other：10.0%（未显式分组的列）
- GPU：9.3%
- Wi‑Fi/BT：8.2%
- Infrastructure：7.7%
- Memory：6.6%
- Cellular：0.22%
- GPS：0.02%

![](Q1-solution/figures/q1_fig_power_share.png)

### 4.4 混合日程下的 SOC(t) 与老化对比

构造混合日程（Standby → Browsing → Video → Navigation → Gaming，随后重复最后一段直至耗尽），并对 Dataset 3、Cell01 的三种老化状态进行仿真。该混合日程用于机理展示，取初值 \(z(0)=1\)（满电），并采用参考温度 \(T=25^\circ\mathrm{C}\)（此时 \(f_T(T)=1\)）；若要复现某条 phone test，可取 \(z(0)=\texttt{soc0}\)。

- new：SOH=1.000，\(Q_{\mathrm{eff}}\approx 10002.4\) C
- old：SOH\(\approx 0.800\)，\(Q_{\mathrm{eff}}\approx 7998.4\) C
- eol：SOH\(\approx 0.633\)，\(Q_{\mathrm{eff}}\approx 6332.7\) C

得到 SOC 轨迹如图 5，对应该日程下的近似 TTE：

- new：TTE \(\approx 2.67\) h
- old：TTE \(\approx 2.22\) h
- eol：TTE \(\approx 1.88\) h

![](Q1-solution/figures/q1_fig_soc_trajectory.png)

### 4.5 温度敏感性（用容量因子刻画）

为在不引入额外等效电路参数的前提下量化温度影响，我们使用显式形式 \(Q_{\mathrm{eff}}(T,SOH)=Q_{\mathrm{ref}}(SOH)f_T(T)\)，并做恒温扫描（\(T\in\{0,25,40\}^\circ\mathrm{C}\)）。在同一混合日程下：

- new：TTE \(\approx\) 2.43 h（0C）→ 2.67 h（25C）→ 2.80 h（40C）
- old：TTE \(\approx\) 2.03 h（0C）→ 2.22 h（25C）→ 2.33 h（40C）
- eol：TTE \(\approx\) 1.77 h（0C）→ 1.88 h（25C）→ 1.95 h（40C）

图 6 汇总了 TTE 随温度的变化。

![](Q1-solution/figures/q1_fig_temp_sensitivity_tte.png)

---

## 5. 结果分析（Analysis）

### 5.1 老化影响来自模型结构而非回归

在相同负载日程下，\(Q_{\mathrm{eff}}\) 变小与 \(OCV\) 曲线变化会同时加快 \(F(z)\) 的下降并缩短 TTE，因此 new→old→eol 的 TTE 单调降低是模型结构的直接推论，而不是对最终续航的黑箱拟合。

### 5.2 驱动因素定位与题面一致

功耗构成统计显示 CPU/GPU 与屏幕为主要贡献者，同时 Wi‑Fi/BT 与基础设施/内存体现出持续的底噪开销。这为后续问中的“快速耗电关键驱动因素”提供了定量依据。

### 5.3 连续时间与机理一致性

本问的核心输出来自连续时间 ODE（能量守恒推导），并未直接对 SOC 曲线做离散拟合。唯一估计的标量 \(k_{\mathrm{sys\to bat}}\) 用于系统功率口径到电池端功率的耦合校正，并通过交叉验证给出泛化误差；其分布区间保留用于第 3 问的敏感性与稳健性分析。

### 5.4 本问刻意不展开的机制

主表不包含网络信号质量与 RRC 状态等显式变量，因此 Q1 中不强行加入 tail/弱信号参数化；这部分机制在后续可通过敏感性（对网络功耗项的扰动）与外部数据增强来处理。

---

## 参考文献

1) AndroWatts (Zenodo): https://zenodo.org/records/14314943

2) Battery Degradation Datasets (Mendeley Data): https://data.mendeley.com/datasets/v8k6bsr6tf/1

---

## 附录（代码与输出）

- 代码：`2026-A解题/Q1/Q1-solution/q1_soc_model.py`
- 输出：`2026-A解题/Q1/Q1-solution/data` 与 `2026-A解题/Q1/Q1-solution/figures`
