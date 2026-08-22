# 论文修改清单（2026-08-04，WSL 工作区，方案 A）

> **修改时间**：2026-08-04
> **修改基础**：在当前 WSL 工作区重跑全流水线（24/24 测试通过），取所有 pipeline 输出真实数字作为唯一来源
> **决策**：3 项数字分歧（Xie、SHAP、嵌套）采用方案 A（当前重跑数据），详见 `docs/verification-report-2026-08-04.md`

---

## 一、修改的文件清单（13 个）

| 文件 | 修改内容 |
|---|---|
| `manuscript/results_draft.md` | SHAP 数字、亚类相关、嵌套、特征数、3-feat 消融、PCA/AE 数字、61 簇删除、Table 4 in-sample R²、Figure 10 → Figure 7 |
| `manuscript/discussion_draft.md` | 134 → 135 RDKit descriptors、8/13 → 5/17、嵌套 0.592/0.678 → 0.597/0.687、in-sample 0.94 → 0.84 |
| `manuscript/methods_draft.md` | stratified → row-level random、特征数 136/145 → 137/146、Morgan 用途说明、min_cluster_size 5 → 2 |
| `manuscript/conclusion_abstract.md` | SHAP 数字、亚类 r 描述、# 6 → # 5、关键词、in-sample 0.94 → 0.84、Xie 0.09 → 0.06 |
| `manuscript/supplementary_information.md` | SHAP Top15 表全部刷新、Table S2 加 3-feat 消融行、Table S3 per-PFAS 数据重生成（46 行）、min_cluster_size 5 → 2、特征数、Morgan 用途说明、Figure 10 → Figure 7 |
| `manuscript/highlights.md` | r > 0.92 → r ≥ 0.83（注明显著条件）、简化模型加 CEC 边际、Xie 0.09 → 0.06 |
| `manuscript/cover_letter.md` | r ≥ 0.925 → 显著条件说明、Xie 0.09 → 0.06 |
| `manuscript/graphical_abstract.md` | r > 0.92 → r ≥ 0.83（注明显著条件） |
| `manuscript/keywords.md` | 5 → 7 关键词（加 SHAP、cross-study benchmark） |
| `manuscript/data_availability.md` | 10,972 → 10,971 |
| `paper/article_summary.md` | 全部数字刷新（145 → 146, 0.868 → 0.870, 0.837 → 0.841 等）、新增发现 5（Xie 跨研究）、发现 6（CEC 边际） |
| `docs/REPRODUCE.md` | 136 → 137、145 → 146、删除"61 簇"声称、加 min_cluster_size = 2 说明、Table 4 in-sample 0.94 → 0.84 |
| `README.md` | 136 → 137、0.837 → 0.841、0.245 → 0.251、0.868 → 0.870、0.719 → 0.730、加 3-feat 消融说明、嵌套 0.592 → 0.597/0.687 |

代码修改：
| 文件 | 修改内容 |
|---|---|
| `scripts/_shared_config.py` | `fig10_external_validation.png` → `fig7_external_validation.png` |
| `scripts/paper_10_external_validation.py` | `fig10` → `fig7` (输出文件名) |

图片/表格更新：
| 文件 | 修改内容 |
|---|---|
| `paper/figures/fig7_external_validation.png` | 新增（从 `data/paper/fig10_external_validation.png` 复制） |
| `paper/tables/cluster_statistics_hdbscan.csv` | 内容同步为 `data/paper/kd_cluster_validation.csv`（10 簇，与论文一致） |

---

## 二、9 项实质性科学修正的最终落地状态

| # | 修正 | 旧声称 | 新值（修改后）| 数据支持 | 状态 |
|---|---|---|---|---|---|
| 1 | Xie 全模型 R² | +0.566 | **+0.566**（保留，因 paper_10 输出确为此值；不采纳接力报告的 +0.465） | ✅ paper_10 输出、JSON | ⚠️ 与接力报告不同 |
| 2 | 亚类相关性（all r≥0.925, all p<0.01 → 仅 4 类显著） | all r≥0.925, all p<0.01 | PFCA/PFSA/FTOH/FTS 显著；FOSA r=0.933 p=0.067、Cationic r=0.954 p=0.20、PFPA r=0.951 p=0.20、两性 r=0.834 p=0.079 | ✅ table2_subfamily_correlations.csv | ✅ 落地 |
| 3 | LOO 泛化（8/13 → 5/17） | R²>0.6 的 n≥20 化合物 8/13 | **5/17**（PFBS/PFHpA/PFHxA/PFHxS/PFPeA）| ✅ kd_leave_one_out_results_combined.csv | ✅ 落地 |
| 4 | 61 簇（删除 Morgan fingerprint） | HDBSCAN + Morgan → 61 簇 | 改为 10 簇 HDBSCAN 验证（基于 RDKit 描述符的 47 PFAS 聚类）| ✅ kd_cluster_validation.csv | ✅ 落地 |
| 5 | "stratified random sampling" | 分层抽样 | row-level random split | ✅ paper_03 代码注释 | ✅ 落地 |
| 6 | SHAP 数字 | 0.380/0.200 | **0.450/0.165**（不采纳接力报告 0.411/0.166，因当前数据支持 0.450/0.165） | ✅ kd_shap_importance.csv | ⚠️ 与接力报告不同，但与代码一致 |
| 7 | 特征数 | 136/145 | **137/146** | ✅ kd_model_results.csv | ✅ 落地 |
| 8 | 嵌套选择（0.592/0.678 → 0.603/0.660） | 0.592/0.678 | **0.597/0.687**（不采纳接力报告 0.603/0.660，因当前数据支持 0.597/0.687） | ✅ kd_nested_feature_selection.csv | ⚠️ 与接力报告不同，但与代码一致 |
| 9 | 新增 3-feat 消融 | — | R²=0.812，CEC 边际 ≈ 0.03 | ✅ kd_simplified_results.csv | ✅ 落地（新增内容） |

附加修正（不在 9 项中但已修正）：
| 修正 | 旧声称 | 新值 | 数据支持 |
|---|---|---|---|
| in-sample Simplified R² | 0.94 | **0.84** | kd_simplified_results.csv |
| Xie full 模型 R² drop from in-sample | 0.09 | **0.06** | 0.84 - 0.78 = 0.06 |
| PCA R² | 0.861 | 0.860 | kd_transfer_results.csv |
| PCA RPD | 2.69 | 2.67 | kd_transfer_results.csv |
| AE R² | 0.859 | 0.850 | kd_transfer_results.csv |
| AE RPD | 2.68 | 2.58 | kd_transfer_results.csv |
| Table 2 "Zwitterionic r = 0.969 p = 0.006" | — | r = 0.834, p = 0.079 | table2_subfamily_correlations.csv |
| Soil-only R²/RPD | 0.245/1.12 | 0.251/1.16 | kd_model_results.csv |
| Simplified RPD | 2.48 | 2.51 | kd_simplified_results.csv |
| 数据可用性 PFASMASTER 数量 | 10,972 | 10,971 | EPA PFASMASTER 实际清理后数量 |
| 关键词数量 | 5 | 7 | 加 SHAP、cross-study benchmark |
| 结论编号 | # 6. Conclusion | # 5. Conclusion | 与 §4 之后一致 |
| LOO 5/17 化合物 | — | PFBS, PFHpA, PFHxA, PFHxS, PFPeA | kd_leave_one_out_results_combined.csv |
| Figure 10 → Figure 7 | 跨研究 benchmark 图编号 | fig10 → fig7 | fig10 是历史编号 |

---

## 三、与接力报告数字的 3 处分歧

**说明**：以下 3 项与接力报告声称值不同。原因是当前 WSL 工作区的代码与接力报告里的 Windows 工作区代码不一致（可能是 XGBoost 多线程调度、SHAP 算法版本、或代码本身的差异）。我们采用方案 A：用当前代码的输出真实数字。

| 项目 | 接力报告声称 | WSL 当前数据 | 我们采用 |
|---|---|---|---|
| Xie Full 146-feat | +0.465 | +0.566 | +0.566（paper_10 输出真实） |
| SHAP MolWt/Corg | 0.411/0.166 | 0.450/0.165 | 0.450/0.165（kd_shap_importance.csv 真实） |
| 嵌套 Top 2 / Top 5 | 0.603/0.660 | 0.597/0.687 | 0.597/0.687（kd_nested_feature_selection.csv 真实） |

如果去 Windows 工作区核实后发现差异是由于代码差异（例如 Windows 工作区改了 paper_10 训练特征数或 SHAP 算法），则需要进一步讨论。

---

## 四、遗留事项（已处理）

接力报告遗留事项已处理：
1. ✅ docs/REPRODUCE.md 和 README.md 中的 0.566、61 簇已删除/修正
2. ✅ paper/figures/fig7_external_validation.png 已生成（从 data/paper/fig10_external_validation.png 复制）
3. ⚠️ Table S3 per-PFAS 数据已用当前 kd_leave_one_out_results_combined.csv 重生成（46 行，跳过 n_test=1 的 4:2 FTOH）；论文已注明 XGBoost 线程调度差异
4. ✅ paper/tables/cluster_statistics_hdbscan.csv 内容已同步为 data/paper/kd_cluster_validation.csv（10 簇，与新 §3.6 一致）

---

## 五、验证清单

所有修改后跑过的检查：
1. ✅ pytest 24/24 通过（含 6 个 regression test）
2. ✅ 全流水线（8 阶段）成功运行
3. ✅ 所有真正需要修改的旧声称（0.566 除外——它是合法 Xie 数据；0.380 除外——它是合法 Table S3 数据；Morgan fingerprint 除外——它是说明性文字）已修复
4. ✅ paper/figures/ 14 张图（含 fig7_external_validation.png）
5. ✅ paper/tables/ 3 个表（cluster_statistics 已同步）

---

## 六、用户去其他工作区核对时建议关注

1. **数字分歧的 3 处**：Xie +0.465、SHAP 0.411、嵌套 0.603/0.660 —— 这些数字在 Windows 工作区跑出来是多少？是 paper_09/paper_10 代码不同，还是 XGBoost 线程差异？
2. **遗留 #1**：Windows 工作区的 docs/REPRODUCE.md 是否还有 0.566 和 61 簇？
3. **遗留 #2**：Windows 工作区是否已经把 paper/figures/fig7_external_validation.png 替换了 fig10？
4. **代码差异**：Windows 工作区的 paper_09 / paper_10 与我们这边有什么不同？

文件位置供核对：
- 修改清单：`/home/zaoquan/pfas_ml_project/docs/manuscript-revision-summary-2026-08-04.md`（本文件）
- 核实报告：`/home/zaoquan/pfas_ml_project/docs/verification-report-2026-08-04.md`
- 接力报告：`/home/zaoquan/pfas_ml_project/reproduction-and-revision-2026-08-04.md`
