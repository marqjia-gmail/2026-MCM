MCM 2026 Problem A - Q1 交接说明（给论文手）

这份文件夹是“第1问（连续时间机理模型）”的一整套可交付材料：
1) 可直接放进论文的中英文段落（md/docx）
2) 可复现实验的代码 + 自动生成的图表与数据（Q1-solution）

你只需要：
- 优先使用 docx 版本直接复制进最终论文（格式最省事）
- 或使用 md 版本复制进论文（需要自己处理排版）
- 引用图表时，直接用 Q1-solution/figures 里的 png

------------------------------------------------------------
一、文件结构（你现在所在目录：2026-A解题/Q1）

1) 论文可用内容（英文）
- ProblemA_Q1_writeup.docx
  说明：Q1 完整写作稿（模型 -> 求解 -> 分析），已嵌入图。
- ProblemA_Q1_writeup.md
  说明：与 docx 同内容的 Markdown 版本（图片是相对路径引用）。

2) 论文可用内容（中文）
- ProblemA_Q1_writeup_CN.docx
  说明：Q1 中文写作稿（模型 -> 求解 -> 分析），已嵌入图。
- ProblemA_Q1_writeup_CN.md

3) 全题框架“骨架稿”（供总论文结构参考）
- ProblemA_paper_content.md
- ProblemA_paper_content_CN.md
  说明：只给全题的模型->求解->分析骨架，Q2-Q4 是待展开的占位写法。

4) 思路与代码计划
- 思路+代码计划.md
  说明：交接给写代码/复现实验的同学；包含数据路径、随机抽样策略、输出清单。

5) 代码与运行产物（最重要）
- Q1-solution/
  - q1_soc_model.py           可运行脚本（生成所有图和CSV）
  - data/                     生成的CSV（k_conv、场景选择、SOC时间序列等）
  - figures/                  生成的图片（PNG，可直接进论文）

------------------------------------------------------------
二、Q1 的“模型核心”写作要点（你在写论文时要抓住的主线）

Q1 我们做的是：用数据支撑的“连续时间机理模型”，而不是拟合 SOC 曲线。

1) 题面因素如何进入模型（必须写清）
- 屏幕/CPU/GPU/网络/GPS/后台等负载：来自 master_modeling_table.csv 的组件功耗列
  例如 CPU_*_ENERGY_UW、GPU*_ENERGY_UW、Display_ENERGY_UW、WLANBT_ENERGY_UW、CELLULAR_ENERGY_UW、GPS_ENERGY_UW、INFRASTRUCTURE_ENERGY_UW、Memory_ENERGY_UW。

2) 电池历史（老化）如何进入模型
- Q_eff_C（有效电荷量，C）与 SOH、以及 OCV(SOC) 多项式系数 ocv_c0~ocv_c5 来自 battery_state_table.csv。

3) 连续时间主方程（能量守恒推导）
- 用 OCV 表示剩余能量：E(z)=Q_eff * ∫_0^z OCV(ξ)dξ
- 能量守恒：dE/dt = -P_bat(t)
- 得到显式 ODE：dz/dt = - P_bat(t) / (Q_eff * OCV(z(t)))

4) 为什么引入 k_sys2bat（非常关键，避免单位/口径被质疑）
- master 表里的 P_total_uW 是系统聚合功耗指标，口径未必等于电池端功率。
- 定义 P_sys=P_total_uW*1e-6（W），并引入系统→电池耦合系数：P_bat=k_sys2bat*P_sys。
- 用数据里的 I_obs_A 与 OCV(soc0) 做物理一致性校正：
  k_i = I_obs_A * OCV(soc0) / (P_total_uW * 1e-6)
  k_sys2bat = median(k_i)
- 重要：I_obs_A 是 AndroWatts 的聚合放电电流代理（近似测试窗口平均电流尺度），因此 k_i 表示“平均意义下”的功率耦合。
- k_sys2bat 的分布与分位数（P10/P50/P90）会在图与CSV里给出，后续可用于第3问敏感性。

5) 求解方法（稳定、可复现）
- 定义 F(z)=∫_0^z OCV(ξ)dξ，则 dF/dt = -P_bat/Q_eff。
- 常功率段下 F 线性下降；用二分法反解 F->z（单调、稳定）。

------------------------------------------------------------
三、图表怎么用（建议直接插入论文）

所有图在：Q1-solution/figures/

建议插入的五张：
1) q1_fig_ocv_by_aging.png
   用途：展示不同 SOH 下 OCV(SOC) 曲线差异（电池历史进入模型的证据）。
2) q1_fig_kconv_hist.png
   用途：展示 k_sys2bat 估计的分布与分位数（功耗口径校正的证据）。
3) q1_fig_power_share.png
   用途：展示组件功耗占比（驱动因素解释）。
4) q1_fig_soc_trajectory.png
   用途：展示同一日程在 new/old/eol 下 SOC(t) 与 TTE 差异（老化效应）。
5) q1_fig_ocv_monotonicity.png
   用途：验证 OCV(z) 的正值性（保证 F 可逆）并报告多项式拟合导致的局部单调性波动。

对应的数值数据在：Q1-solution/data/

------------------------------------------------------------
四、如何复现实验（给论文手/排版手也能看懂）

在终端运行：

  cd "/Users/marqjia/Documents/2026MCM:ICM/2026-A解题/Q1/Q1-solution"
  /Users/marqjia/.venvs/mcm2026/bin/python q1_soc_model.py --seed 20260131 --n-sample 300

运行完成后会：
- 在 data/ 和 figures/ 写出所有结果
- 在终端打印关键统计（k_sys2bat 分位数、场景选择 id、对比电池状态等）

------------------------------------------------------------
五、常见问题（论文手遇到可直接反馈给建模手）

1) docx 里图没显示/显示为占位
- 确认使用的是 ProblemA_Q1_writeup*.docx（这些是从 md 再生成且已嵌入图的版本）。
- 或者直接从 Q1-solution/figures/ 手动插图。

1.1) docx 里公式没渲染 / 图片丢失（pandoc 生成设置问题）
- 必须用：`--from=markdown+tex_math_single_backslash`（识别 \(...\) 与 \[...\] 的单反斜杠数学公式）
- 必须用：`--resource-path=".:Q1-solution:Q1-solution/figures"`（确保能找到图片并嵌入）
- Windows 字体兼容：不要用 Aptos/等线；使用 `reference_win_calibri_yahei.docx`（Calibri + Microsoft YaHei）

在 `2026-A解题/Q1` 目录运行：

  pandoc --from=markdown+tex_math_single_backslash \
    --resource-path=".:Q1-solution:Q1-solution/figures" \
    "ProblemA_Q1_writeup.md" -o "ProblemA_Q1_writeup.docx" \
    --reference-doc "reference_win_calibri_yahei.docx"

  pandoc --from=markdown+tex_math_single_backslash \
    --resource-path=".:Q1-solution:Q1-solution/figures" \
    "ProblemA_Q1_writeup_CN.md" -o "ProblemA_Q1_writeup_CN.docx" \
    --reference-doc "reference_win_calibri_yahei.docx"

2) “为什么不用 Thevenin/RC 等效电路？”
- 当前数据表直接提供 OCV(SOC) 与 Q_eff（老化），最匹配的是能量守恒 ODE（机理+数据一一对应）。
- Thevenin/RC 需要额外的 R0/R1/C1 参数或外部时序拟合，适合做后续增强（第3问稳健性或附录扩展），不强行塞进 Q1 主模型避免参数空转。

3) “k_sys2bat 是不是在拟合？”
- k_sys2bat 是功耗口径/单位一致性校正（由 I_obs*OCV 与 P_sys 的物理一致性得到），不是对 SOC 曲线拟合。

4) 随机性导致每次选到的场景不同？
- 代码固定随机种子；同 seed 下可完全复现。
- 场景选择与抽样 RNG 分开，避免改变抽样量影响场景。

------------------------------------------------------------
六、推荐写作方式（最快出成稿）

1) 若写英文论文：直接用 ProblemA_Q1_writeup.docx 拷贝到总论文对应章节。
2) 若写中文讲义/讲解：用 ProblemA_Q1_writeup_CN.docx。
3) 若需要全题结构：参考 ProblemA_paper_content*.md（Q2-Q4 目前是骨架占位）。
