# data_readme.md（Q1/Q2 生成数据说明）

本仓库中有两类“数据”：

1) **原始输入数据（程序读取的输入）**：位于 `mcm2026参考/A题数据/`，例如
   - `mcm2026参考/A题数据/MCM2026A题锂电池数据表：master_modeling_table.csv`（主表，phone tests × battery states）
   - `mcm2026参考/A题数据/MCM2026_battery_state_table.csv`（36 个电池状态/老化档位）
   - `mcm2026参考/A题数据/锂电池数据集：变量字典.csv`（字段说明）

2) **派生输出数据（程序运行后生成的中间结果/统计结果）**：用于复现、作图、写论文。
   - Q1：`2026-A解题/Q1/Q1-solution/data/`
   - Q2：`2026-A解题/Q2/q2_data/`

结论：你问的这两个目录**主要是程序输出（generated outputs）**，不是原始输入数据；程序本身运行时读取的是 `mcm2026参考/A题数据/`。不过这些输出会被论文引用、也可被后续脚本/排版使用，因此也可以理解为“程序使用的产物数据”。

此外，为了方便交接与归档，我们也导出了“脚本实际用到的原始输入子集”（从数据库/原始CSV中筛选出来）：

- Q1：`2026-A解题/Q1/Q1-solution/data/q1_db_used_inputs.csv`
- Q2：`2026-A解题/Q2/q2_data/q2_db_used_inputs.csv`

这两个文件在一个 CSV 内同时包含：

- `record_type=battery_state`：来自 `MCM2026_battery_state_table.csv` 的必要列
- `record_type=phone_test`：来自 `master_modeling_table.csv` 且 `battery_state_id==D3_Cell01_new` 的 1000 条 phone tests 必要列

---

## Q1：`2026-A解题/Q1/Q1-solution/data/`

这些文件由 `2026-A解题/Q1/Q1-solution/q1_soc_model.py` 生成，用于支撑第 1 问的校准、验证与仿真图表。

| 文件 | 主要字段/内容 | 用途 |
|---|---|---|
| `q1_k_sys2bat_per_test.csv` | `phone_test_id,soc0,temp_c,I_obs_A,P_sys_W,OCV_at_soc0_V,P_proxy_W,k_sys2bat_i` | 逐 phone test 计算 \(k_{sys\to bat}\) 样本：\(k_i=(I_{obs}\cdot OCV(soc0))/P_{sys}\)；用于直方图与分位数统计 |
| `q1_k_sys2bat_stats.csv` | `n,mean,std,p10,p50,p90,min,max` | \(k_{sys\to bat}\) 的总体统计（用于正文报告与敏感性范围） |
| `q1_k_sys2bat_cv_per_test.csv` | 在 `q1_k_sys2bat_per_test.csv` 基础上追加：`split,k_sys2bat_fit,P_pred_W,rel_err` | 70/30 交叉验证逐条误差明细；`rel_err=(k_fit*P_sys-P_proxy)/P_proxy` |
| `q1_k_sys2bat_cv_stats.csv` | `seed,train_frac,k_fit,train_n,...,test_medare,test_mare` | 交叉验证统计摘要（训练/测试的 median/mean 绝对相对误差） |
| `q1_kconv_per_test.csv` / `q1_kconv_stats.csv` | 与 `q1_k_sys2bat_*` 同数值但旧命名 | 兼容旧稿/旧引用（不建议新写作继续用 k_conv 记号） |
| `q1_ocv_monotonicity_report.csv` | 每个 `battery_state_id` 的 `min_ocv_V,max_ocv_V,min_step_dV_mV,n_monotone_viol,...` | OCV 正性与单调性检查报告；保证 \(F(z)=\int OCV\) 可逆（二分反解正确性） |
| `q1_ocv_monotonicity_summary.csv` | 全局汇总（36 状态正性通过、最小 OCV、最坏振荡等） | 写作时一句话引用（“OCV>0 满足”） |
| `q1_selected_phone_sample.csv` | `P_total_uW,P_sys_W,P_bat_W` + 分组功耗 `CPU_uW,...,Mem_uW` | 计算/画“平均功耗占比”用的数据（默认全体 1000 条 phone tests） |
| `q1_selected_scenarios.csv` | 每个场景（standby/browsing/video/gaming/navigation）的 `phone_test_id` 与关键特征 | 记录“混合日程”仿真所用的代表性 phone tests（保证可复现） |
| `q1_soc_timeseries_new.csv` | `t_s,t_h,segment,phone_test_id,SOC,OCV_V,temp_c,f_T,P_bat_W,Q_eff_C,...` | 新电池（new）在混合日程下的 SOC(t) 仿真时间序列 |
| `q1_soc_timeseries_old.csv` | 同上 | 老化（old）状态的 SOC(t) |
| `q1_soc_timeseries_eol.csv` | 同上 | 寿命末期（eol）状态的 SOC(t) |
| `q1_temp_sensitivity_tte.csv` | `temp_c,battery_state_id,SOH,Q_eff_ref_C,f_T,Q_eff_C,TTE_h` | 温度敏感性扫描（恒温 0/25/40C）下的 TTE 结果（Q1 扩展） |

备注：这些文件都可通过重新运行 `q1_soc_model.py` 再生成；如果你改了模型/参数，建议删掉旧输出以免混淆。

---

## Q2：`2026-A解题/Q2/q2_data/`

这些文件由 `2026-A解题/Q2/q2_tte_predictions.py` 生成，用于第 2 问（TTE 预测、验证、不确定性、驱动因素）的数据支撑。

| 文件 | 主要字段/内容 | 用途 |
|---|---|---|
| `q2_ocv_positivity_check.csv` | 与 Q1 的 OCV 检查报告字段一致 | Q2 的解析 TTE 公式前提检查：确保 `OCV(z)>0`（从而 `F(z)` 严格递增） |
| `q2_k_sys2bat_per_test.csv` | `phone_test_id,...,k_sys2bat_i` | Q2 中重新估计/复用 \(k_{sys\to bat}\) 的逐条样本（用于图1/图2与不确定性说明） |
| `q2_tte_grid.csv` | `scenario,z0,aging,battery_state_id,SOH,Q_eff_C,n_samples,TTE_p10_h,TTE_median_h,TTE_p90_h,...` | 核心结果表：场景 × 初始 SOC × 老化状态 的 TTE 分布统计（由候选集合抽样得到） |
| `q2_validation.csv` | `phone_test_id,soc0,temp_c,P_sys_W,P_bat_W,TTE_model_h,t_empty_h_est,rel_err,abs_err_h` | 与“合理基线” `t_empty_h_est` 的逐条对比验证；用于误差面板图与“哪里好/差”的分析 |

备注：Q2 图表目录 `2026-A解题/Q2/q2_figures/`（8 张图）均是基于 `q2_data/` 内的统计结果生成。

---

## 常见问题

1) 这些 CSV 能否删？
- 可以；它们是派生输出，随时可通过脚本重新生成。但删前建议先确认论文/排版是否直接引用了这些 CSV。

2) 为什么 Q1、Q2 都有 k 和 OCV 检查文件？
- Q2 是独立脚本复现关键校准与前提检查，保证“单脚本可复现”；这会造成少量重复输出，但有利于交接与审稿。
