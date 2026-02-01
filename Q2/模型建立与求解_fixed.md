# 第 2 问：模型建立与求解（Time-to-Empty, TTE）

本章面向赛题第 2 问"Time-to-Empty predictions"的要求：在第 1 问建立的连续时间机理模型基础上，给出可计算的到耗尽时间（TTE）预测方法，量化不确定性，并识别导致快速掉电的关键驱动因素。模型以锂离子电池的能量守恒为主线，将手机侧多组件负载与电池侧老化/温度效应统一到同一连续时间框架中，避免离散曲线拟合与黑箱回归。

---

## 1. 模型假设

为在可解释性与可计算性之间取得平衡，并与数据表的统计粒度一致，我们采用如下假设：

1. **单状态变量**：电池 SOC 记为 $z(t)\in[0,1]$，作为电池剩余可用能量状态的单一表征。
2. **分段常功率负载**：主表每条 phone test 为一个统计时间窗内的聚合功耗；在 Q2 情景预测中，将该时间窗对应负载视作常功率输入，用分段常值近似构造使用情景。
3. **组件功耗可加（口径层面）**：系统功耗代理 $P_{\mathrm{sys}}$ 由组件功耗列叠加构成；未被显式分组的交互、底噪与遗漏项吸收进残差项 Other。
4. **电池老化状态在单次放电内固定**：在一次 TTE 预测过程中，$SOH$、$Q_{\mathrm{ref}}$、$OCV(z)$ 不随时间变化；不同老化通过不同 `battery_state_id` 对比体现。
5. **OCV 能量近似**：在缺少等效电路参数（$R_0,R_1,C_1$）的条件下，用开路电压 $OCV(z)$ 近似准静态端电压尺度，采用 $E=\int V\,dq$ 的能量表达建立连续时间方程。
6. **温度作用显式写入容量，但保持简洁**：定义 $Q_{\mathrm{eff}}(T,SOH)=Q_{\mathrm{ref}}(SOH)\,f_T(T)$。Q2 默认可取 $f_T\equiv 1$ 或采用简单线性 $f_T$ 做条件对比；更细致的热-电耦合属于后续敏感性/扩展方向。
7. **系统功耗到电池功率耦合系数为全局常数**：由于系统功耗代理并非严格等于电池端电功率，引入单一耦合系数 $k_{\mathrm{sys}\to\mathrm{bat}}$；在数据覆盖范围内用常数近似，并通过交叉验证评估泛化误差。
8. **电流代理的物理含义**：`I_obs_A` 为 AndroWatts 的放电电流代理（统计窗口聚合量），在 Q2 中视为窗口平均电流尺度 $\bar I_{\mathrm{obs}}$，从而 $k_{\mathrm{sys}\to\mathrm{bat}}$ 表示"平均意义下"的功率耦合。

这些假设与赛题背景高度一致：手机耗电具有显著的"场景差异"和"统计波动"，而数据本身以聚合量提供，因此分段常功率近似是对数据结构的尊重；同时，通过能量守恒与 OCV 能量表达保留锂电池的物理机制，避免纯统计拟合。

---

## 2. 符号说明

| 符号 | 含义 | 单位 |
|---|---|---|
| $t$ | 时间 | s / h |
| $z(t)$ | SOC（State of Charge） | 1 |
| $z_0$ | 初始 SOC | 1 |
| $OCV(z)$ | 开路电压函数（由数据给定的 5 次多项式） | V |
| $c_0,\ldots,c_5$ | $OCV(z)$ 多项式系数 | V |
| $F(z)=\int_0^z OCV(\xi)\,d\xi$ | OCV 积分函数（能量积分核） | V |
| $Q_{\mathrm{ref}}(SOH)$ | 老化状态对应参考有效电荷量（数据列 `Q_eff_C`） | C |
| $f_T(T)$ | 温度容量因子（无量纲） | 1 |
| $Q_{\mathrm{eff}}(T,SOH)$ | 温度/老化修正后的有效电荷量 | C |
| $P_{\mathrm{sys}}(t)$ | 系统功耗代理（由 `P_total_uW*1e-6`） | W |
| $k_{\mathrm{sys}\to\mathrm{bat}}$ | 系统→电池功率耦合系数 | 1 |
| $P_{\mathrm{bat}}(t)$ | 电池端输出功率 | W |
| $\bar I_{\mathrm{obs}}$ | 放电电流代理（窗口平均尺度） | A |
| $TTE$ | Time-to-Empty（到耗尽时间） | s / h |
| `t_empty_h_est` | 数据表给出的常流近似到空时间（合理基线） | h |

---

## 3. 模型建立

### 3.1 手机侧功耗：从多组件到系统功耗代理

主表给出系统功耗代理 `P_total_uW`（微瓦口径）。我们定义

$$
P_{\mathrm{sys}}(t)=P_{\mathrm{total\_uW}}\times 10^{-6}.
$$

为实现"快速耗电驱动因素识别"，将组件功耗按题面因素分组并采用可加口径：

$$
P_{\mathrm{sys}}(t)=\sum_i P_i(t)=P_{\mathrm{CPU}}+P_{\mathrm{GPU}}+P_{\mathrm{Display}}+P_{\mathrm{Net}}+P_{\mathrm{GPS}}+P_{\mathrm{Infra}}+P_{\mathrm{Mem}}+P_{\mathrm{Other}}.
$$

其中 Other 为残差项，吸收未显式列、交互与底噪，使功率守恒。

### 3.2 电池侧能量：OCV 积分表达与连续时间方程

锂电池在准静态尺度下满足能量恒等式 $E=\int V\,dq$。令 SOC 为 $z=q/Q_{\mathrm{eff}}$，用开路电压近似电压尺度 $V\approx OCV(z)$，则从 SOC=0 充到 SOC=$z$ 的可用能量可写为

$$
E(z)=\int_0^{Q_{\mathrm{eff}}z} OCV\!\left(\frac{q}{Q_{\mathrm{eff}}}\right)dq
=Q_{\mathrm{eff}}(T,SOH)\int_0^z OCV(\xi)\,d\xi.
$$

定义积分函数

$$
F(z)=\int_0^z OCV(\xi)\,d\xi.
$$

则 $E(z)=Q_{\mathrm{eff}}(T,SOH)\,F(z)$。由能量守恒

$$
\frac{dE}{dt}=-P_{\mathrm{bat}}(t),
$$

并使用链式法则 $dE/dt=Q_{\mathrm{eff}}(T,SOH)\,OCV(z)\,dz/dt$，得到连续时间 IVP：

$$
\boxed{\frac{dz}{dt}=-\frac{P_{\mathrm{bat}}(t)}{Q_{\mathrm{eff}}(T,SOH)\,OCV(z(t))}},\qquad z(0)=z_0.
$$

### 3.3 系统→电池功率耦合：$k_{\mathrm{sys}\to\mathrm{bat}}$

系统功耗代理 $P_{\mathrm{sys}}$ 与电池端电功率 $P_{\mathrm{bat}}$ 在口径上可能存在比例差异（单位/聚合规则、PMIC 与电源路径效率、统计耦合误差等）。定义

$$
P_{\mathrm{bat}}(t)=k_{\mathrm{sys}\to\mathrm{bat}}\,P_{\mathrm{sys}}(t).
$$

主表给出放电电流代理 `I_obs_A` 与初始 SOC `soc0`。我们将 `I_obs_A` 解释为测试窗口内平均电流尺度 $\bar I_{\mathrm{obs}}$。在初始 SOC 处，电池功率量级代理为

$$
P_{\mathrm{proxy}}\approx \bar I_{\mathrm{obs}}\,OCV(z_0).
$$

从而得到每条测试的耦合系数样本

$$
k_i=\frac{\bar I_{\mathrm{obs}}\,OCV(z_0)}{P_{\mathrm{sys}}},\qquad
k_{\mathrm{sys}\to\mathrm{bat}}=\mathrm{median}(k_i).
$$

下图展示了 $k_{\mathrm{sys}\to\mathrm{bat}}$ 的分布情况：

![耦合系数分布](q2_figures/q2_fig1_k_sys2bat_hist.png)

### 3.4 Q2 的创新点：从 ODE 到解析 TTE

第 2 问的核心输出是 TTE。传统做法往往需要对 SOC 曲线离散积分或回归预测；本模型利用 $F(z)$ 的能量积分结构，将 TTE 推导为闭式表达，从而实现"快速、可解释、可批量化"的情景预测。

---

## 4. 模型求解

### 4.1 OCV 多项式与积分函数的显式形式

数据提供 $OCV(z)$ 的 5 次多项式：

$$
OCV(z)=c_0+c_1z+c_2z^2+c_3z^3+c_4z^4+c_5z^5.
$$

因此

$$
\boxed{F(z)=c_0 z+\frac{c_1}{2}z^2+\frac{c_2}{3}z^3+\frac{c_3}{4}z^4+\frac{c_4}{5}z^5+\frac{c_5}{6}z^6.}
$$

### 4.2 恒定功率情景下的解析 TTE

在一个 phone test 时间窗内，我们采用常功率近似 $P_{\mathrm{bat}}\equiv k_{\mathrm{sys}\to\mathrm{bat}}P_{\mathrm{sys}}$。由

$$
\frac{dF}{dt}=-\frac{P_{\mathrm{bat}}}{Q_{\mathrm{eff}}(T,SOH)}
$$

可得从 $z_0$ 放电到 0 的到耗尽时间

$$
\boxed{TTE=\frac{Q_{\mathrm{eff}}(T,SOH)\,F(z_0)}{P_{\mathrm{bat}}}}.
$$

该式具备明确物理含义：分子是从 $z_0$ 到 0 的可释放能量，分母是电池输出功率。

### 4.3 情景构造与不确定性量化

赛题强调“现实使用条件”的差异与波动。我们将“使用场景”定义为一个**可复现的候选集合**（而非单一样本），并在集合内抽样得到 TTE 的统计区间。

**(1) 可复现规则（分位数阈值）**

为避免主观阈值与不同设备/测试尺度不一致，我们用分位数规则定义候选集（阈值由 1000 条 phone tests 的经验分布给出）：

- Standby：亮度 $\le B_{20}$ 且 $P_{\mathrm{sys}}\le P_{20}$
- Browsing：$B\in[B_{40},B_{80}]$ 且 $P_{\mathrm{sys}}\in[P_{40},P_{60}]$ 且 WiFi 流量 $\ge W_{50}$
- Video：WiFi 流量 $\ge W_{80}$ 且 Display 功耗 $\ge D_{60}$ 且 $P_{\mathrm{sys}}\in[P_{60},P_{90}]$
- Gaming：$P_{\mathrm{CPU}}+P_{\mathrm{GPU}}\ge (CPU+GPU)_{85}$ 且 $P_{\mathrm{sys}}\ge P_{80}$
- Navigation：$P_{\mathrm{GPS}}\ge GPS_{80}$ 且 $B\ge B_{60}$ 且 $P_{\mathrm{sys}}\ge P_{60}$

若某场景候选数不足，为保证稳健统计，我们采用“分位数逐步放宽”的确定性回退策略（详见输出：`q2_data/q2_scenario_rules.csv`）。

**字段映射（来自主表列名，确保可复现）**

- 亮度 $B$：`Brightness`
- WiFi 流量 $W$：`TOTAL_DATA_WIFI_BYTES`
- Display 功耗：`Display_ENERGY_UW + L22M_DISP_ENERGY_UW`
- CPU 功耗：`CPU_BIG_ENERGY_UW + CPU_MID_ENERGY_UW + CPU_LITTLE_ENERGY_UW`
- GPU 功耗：`GPU_ENERGY_UW + GPU3D_ENERGY_UW`
- WiFi/BT 功耗：`WLANBT_ENERGY_UW`
- Cellular 功耗：`CELLULAR_ENERGY_UW + CELLULAR_ENERGY_UW.1`
- GPS 功耗：`GPS_ENERGY_UW`
- Infrastructure 功耗：`INFRASTRUCTURE_ENERGY_UW + INFRASTRUCTURE_ENERGY_UW.1`
- Memory 功耗：`Memory_ENERGY_UW + Memory_ENERGY_UW.1`

**(2) 不确定性来源拆分（两类 + 总区间）**

我们将 TTE 的不确定性拆为两类，并给出总区间：

- **场景不确定性（usage variability）**：同一场景候选集合内功耗波动导致的 TTE 分布。做法：在候选集合内抽样 $N=200$ 次（有放回），计算 $TTE$ 的 P10/P50/P90。
- **参数不确定性（parameter uncertainty）**：系统→电池耦合系数 $k_{\mathrm{sys}\to\mathrm{bat}}$ 的散布导致的 TTE 区间。做法：利用 1000 条 phone tests 的 $k_i$ 分布，抽样传播到 $TTE$。
- **总区间（final interval）**：同时抽样 $(\text{phone test},k)$ 得到联合分布，并以其 P10/P50/P90 作为最终 TTE 区间。

对应的“拆分区间 + 总区间”均已写入：`q2_data/q2_tte_grid.csv`（字段 `TTE_*_scenario_h`、`TTE_*_konly_h`、`TTE_*_total_h`）。

**(3) 抽样稳定性（收敛性）**

为避免“不确定性区间是抽样凑出来的”，我们对 $N\in\{50,100,200,400\}$ 做收敛检查：若 P50/P10/P90 随 $N$ 增大趋于稳定，则表明 $N=200$ 的区间估计已足够稳健。结果见：

![](q2_figures/q2_fig11_convergence.png)

下图展示了不同使用场景下的 TTE 预测分布（误差条为最终 P10–P90 总区间）：

![场景 TTE 预测](q2_figures/q2_fig4_scenario_tte.png)

---

## 5. 模型验证

### 5.1 OCV 正性验证（解析 TTE 的必要前提）

解析 TTE 使用 $F(z)=\int_0^z OCV$ 并要求 $F(z)>0$ 对 $z>0$。这在物理上对应 $OCV(z)>0$（电压为正）。我们对 36 个电池状态在 $[0,1]$ 密集网格上检查 $OCV(z)$ 的最小值，结果显示所有状态均满足 $\min OCV(z)>0$，全局最小约 2.71 V，因此解析 TTE 公式在数据范围内始终有效。

### 5.2 $k_{\mathrm{sys}\to\mathrm{bat}}$ 的交叉验证

由于 $k_{\mathrm{sys}\to\mathrm{bat}}$ 来源于数据一致性校正，我们采用 70/30 切分：训练集拟合 $k$（取中位数），在测试集上检验 $k\cdot P_{\mathrm{sys}}$ 与 $\bar I_{\mathrm{obs}}OCV(z_0)$ 的一致性误差。该步骤将"口径校正"与"结果预测"分离，避免自证式验证。

下图展示了训练/测试的一致性散点与误差分布：

![耦合系数交叉验证](q2_figures/q2_fig2_k_cv.png)

### 5.3 与合理基线 `t_empty_h_est` 的一致性对比

主表提供 `t_empty_h_est`，其来源为常电流近似（由 `I_obs_A` 与 `Q_eff_C` 派生）得到的到空时间，属于题面允许的 "observed or plausible behavior"。我们在参考电池状态（如 `D3_Cell01_new`）的 1000 条 phone tests 上计算

- 模型预测：$TTE_{\mathrm{model}}(z_0=\texttt{soc0})$
- 数据派生基线：`t_empty_h_est`

并统计误差分布与误差结构（随功耗/初始SOC变化）。为满足赛题“compare predictions to observed or plausible behavior、identify where model performs well/poorly”的硬要求，我们采用三类量化指标：

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^n |\hat y_i-y_i|,\qquad
\mathrm{MAPE}=\frac{1}{n}\sum_{i=1}^n \frac{|\hat y_i-y_i|}{y_i},\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^n (\hat y_i-y_i)^2},
$$

其中 $y_i=\texttt{t\_empty\_h\_est}$，$\hat y_i=TTE_{\mathrm{model}}$。在参考状态 `D3_Cell01_new` 的 1000 条 phone tests 上得到：

- MAE $\approx 0.239$ h
- RMSE $\approx 0.329$ h
- MAPE $\approx 8.50\%$

以上三项量化指标由脚本自动生成并写入：`q2_data/q2_validation_metrics_overall.csv`。

结果面板见下图：

![模型验证面板](q2_figures/q2_fig3_validation_panel.png)

进一步，我们做“分层误差”（按场景、按功耗分位、按初始SOC分段），从而明确模型边界：

- **按场景**：Navigation 的 MAPE 最高（约 12.65%），说明该场景内部负载/口径波动更强；Video 最低（约 7.72%）。
- **按功耗分位**：低功耗分位（P0–20）的 MAPE 较高（约 9.34%），提示低功耗区间的口径噪声/残差占比更大；中高功耗分位（P60–80）更低（约 7.56%）。
- **按初始SOC分段**：高 SOC（75–100%）段的 MAPE 较高（约 10.22%），表明“满电附近”的 `t_empty_h_est` 常流近似与常功率 OCV 能量模型之间存在系统性差异；中等 SOC 区间误差更小。

上述分层指标由脚本自动生成并写入：`q2_data/q2_validation_metrics_by_scenario.csv`、`q2_data/q2_validation_metrics_by_power_bin.csv`、`q2_data/q2_validation_metrics_by_soc_bin.csv`。

分层结果可视化见：

![](q2_figures/q2_fig3b_validation_stratified.png)

这些分层结论直接回答赛题要求：模型在 Video/中高功耗区间表现更好，在 Navigation/低功耗与高 SOC 段更容易偏离。

### 5.4 低成本改进：分场景耦合系数 $k_s$

全局常数 $k_{\mathrm{sys}\to\mathrm{bat}}$ 是合理的一阶近似，但不同场景下电源路径效率、系统功耗统计口径与“Other 残差”占比不同，可能导致 $k$ 存在场景漂移。为此我们按场景用鲁棒中位数估计

$$
k_s=\mathrm{median}\{k_i\mid i\in \text{scenario }s\},
$$

并比较“全局 $k$”与“分场景 $k_s$”对验证误差的改善。结果表明：Navigation 的 MAPE 可下降约 3.51 个百分点（12.65% → 9.14%），说明分场景 $k_s$ 能显著吸收该场景的口径差异；而 Video 等场景改善不明显。

分场景 $k_s$ 的估计见：

![](q2_figures/q2_fig9_k_by_scenario.png)

误差改善对比见：

![](q2_figures/q2_fig10_k_s_improvement.png)

“全局 $k$ vs 分场景 $k_s$”的逐场景对比表由脚本自动生成并写入：`q2_data/q2_validation_metrics_compare_k.csv`。

### 5.5 多电池状态复验（new/old/eol）

为回应“模型在不同电池老化状态下是否仍然合理”的要求，我们在同一套 phone tests 上分别对 `new/old/eol` 三个电池状态重复：

1) 用该状态的 $OCV(z)$ 与 $Q_{\mathrm{eff}}$ 进行 TTE 计算；
2) 采用同样的方法重新估计该状态的 $k$（避免不公平比较）；
3) 与该状态行的 `t_empty_h_est` 计算 MAE/MAPE/RMSE。

所有复验指标由脚本自动生成并写入：`q2_data/q2_validation_metrics_by_battery_state.csv`。

---

## 6. TTE 敏感性分析

### 6.1 初始 SOC 对 TTE 的影响

下图展示了不同初始 SOC 水平下各场景 TTE 的热力图：

![SOC 敏感性热力图](q2_figures/q2_fig5_heatmap_soc.png)

### 6.2 电池老化对 TTE 的影响

下图展示了不同老化状态下 TTE 的变化：

![老化敏感性热力图](q2_figures/q2_fig6_heatmap_aging.png)

---

## 7. 快速耗电驱动因素识别

### 7.1 组件功耗贡献分析

在常功率近似下，解析 TTE 为

$$
TTE=\frac{Q_{\mathrm{eff}}(T,SOH)\,F(z_0)}{P_{\mathrm{bat}}}
=\frac{Q_{\mathrm{eff}}(T,SOH)\,F(z_0)}{k_{\mathrm{sys}\to\mathrm{bat}}\sum_j P_j}.
$$

因此对任一组件功耗 $P_i$ 的对数弹性（elasticity）为

$$
\boxed{\frac{\partial\ln(TTE)}{\partial\ln(P_i)}=-\frac{P_i}{\sum_j P_j}.}
$$

这意味着：**某组件的功耗占比越高，它对缩短 TTE 的边际贡献越大**；反之，占比很小的组件即便变化很大，对 TTE 的影响也会“surprisingly little”。

下图给出各场景的功耗占比（占比即弹性的负值），从而把“驱动因素识别”从统计展示升级为模型推导的定量贡献：

![组件功耗贡献](q2_figures/q2_fig7_driver_stacked.png)

### 7.2 TTE 影响因素排名

下图展示了各因素对 TTE 影响的排名：

![TTE 影响因素排名](q2_figures/q2_fig8_tte_ranking.png)

### 7.3 定量结论（最耗电 & surprisingly little）

- **最耗电活动**：在新电池、SOC=100% 下，Gaming 的 TTE 中位数约 $2.13$ h（P10–P90: $1.52$–$2.61$ h），显著低于 Standby 的约 $4.85$ h；相对待机减少约 $56\%$（数据来自 `q2_data/q2_tte_grid.csv`，并可在 `q2_figures/q2_fig8_tte_ranking.png` 直观看到）。
- **surprisingly little 的示例**：以 Gaming 为例，GPS 的平均功耗占比仅约 $0.013\%$，对应弹性约 $-0.00013$；即便 GPS 功耗变化 $1\%$，TTE 的相对变化也只有约 $0.013\%$（数据来自 `q2_data/q2_driver_elasticity.csv`）。

---

## 8. 局限性与改进方向（明确“哪里差 & 为什么差”）

分层验证表明：Navigation 场景与低功耗分位的误差更大。这主要来源于：

1) **分段常功率近似误差**：某些场景功耗随时间波动更强，常功率代表会放大区间。
2) **口径系数漂移**：不同场景下系统功耗统计口径与电源路径效率不同，全局 $k$ 难以完全吸收；分场景 $k_s$ 可部分改进（已验证对 Navigation 有显著收益）。
3) **忽略电阻损耗与动态极化**：高电流条件下存在 $I^2R$ 损耗与极化电压，常用的扩展形式为

$$
P_{\mathrm{bat}} = k\,P_{\mathrm{sys}} + I^2 R_0,
$$

其中 $I$ 可用 `I_obs_A` 作为窗口平均尺度近似。该扩展可在不引入复杂 RC 动态的情况下提升高功耗区间拟合度，属于后续增强方向。

---

## 图表来源说明

本章引用图片均来自：`2026-A解题/Q2/q2_figures/`。

若需英文图表输出，可运行脚本 `q2_tte_predictions.py` 并使用 `--lang en`（或 `--lang both`），英文图表将以 `_en.png` 后缀输出到同一目录。

## 结果与复现文件（供阅卷/交接）

与本章对应的数据输出位于：`2026-A解题/Q2/q2_data/`，关键文件包括：

- `q2_tte_grid.csv`：包含“场景不确定性 / 参数不确定性 / 总区间”的 TTE 统计结果
- `q2_validation.csv`：全局 $k$ 下的逐条验证（含分层标签）
- `q2_validation_metrics_overall.csv`、`q2_validation_metrics_by_*.csv`：MAE/MAPE/RMSE 等量化指标与分层误差
- `q2_validation_metrics_by_battery_state.csv`：多电池状态（new/old/eol）复验指标
- `q2_k_sys2bat_by_scenario.csv`：分场景 $k_s$ 估计
- `q2_driver_elasticity.csv`：由模型推导的弹性（对数贡献）结果表
