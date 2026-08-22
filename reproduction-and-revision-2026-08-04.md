# PFAS 项目：复现 + 论文修改接力报告（2026-08-04）

> **用途**：本文件是给另一个 Agent 检查/核实的交接文档。所有操作、数值、文件路径均可复核。验证者可按「第六部分」的清单逐项核对。
>
> **工作目录**：
> - 代码仓库：`D:\Workspace\pfas_ml_project\pfas_ml_project-main-new\`（git 仓库）
> - 论文草稿：`D:\Workspace\pfas_ml_project\manuscript\`（17 个 .md）
> - 图表表格：`D:\Workspace\pfas_ml_project\paper\`（figures/、tables/、article_summary.md）

---

## 第一部分：上游同步（git 被墙，走 codeload）

**背景**：`github.com` 主域不可达（git fetch 报 `Connection was reset` / `Couldn't connect to port 443`），但 `api.github.com`、`codeload.github.com`、`raw.githubusercontent.com` 可通。

**操作**：
1. 通过 GitHub API 确认上游最新提交为 `9efc752`（父提交 `87f0fed`）。
2. 用 `curl` 从 codeload 下载 main 分支 zip（10 MB），解压后覆盖到本地工作区（`data/` 等可再生文件被上游版本覆盖）。
3. `git add -u` + 补 add 3 个上游新文件，本地提交 `df89991`（"Sync working tree to upstream 9efc752"）。
4. 用 `find . -type f` 与 `git ls-files` 做 comm 对比，**确认本地跟踪文件与上游 9efc752 完全一致**（无缺失、无多余）。

**涉及的上游提交**：
| Commit | 内容 |
|---|---|
| `87f0fed` | 修复 2026-07-30 复现报告 3 个 footgun：① `augment_simplified_models.py` 改默认 append（`--overwrite` 保留旧行为）② LOO nan 聚合改 `np.nanmean/nanmedian/nanstd` ③ `requirements.txt` 补 `pytest>=7.0`；新增 `tests/test_post_reproduction_fixes.py`（6 个回归测试） |
| `9efc752` | 刷新 paper/ 产物（Linux Python 3.14.4 全流水线）；补提交 `table1_model_performance.csv`、`table2_subfamily_correlations.csv` |

**本地独有文件（保留未动）**：`CLAUDE.md`、`scripts/_tmp_verify.py`、`data/paper_backup/`（29 文件）、`data/paper/kd_simplified_three_feat_predictions.csv`。

---

## 第二部分：全流水线复现（2026-08-04，Windows）

**环境**：Windows 11，Python 3.11.9，rdkit 2026.03.3，xgboost 3.2.0，shap 0.51.0，sklearn 1.9.0，torch 2.12.1+cpu，hdbscan，python-docx 1.2.0，pytest 9.1.1。venv：`pfas_ml_project-main-new/.venv`。

**关键 Windows 变量**：`PYTHONUTF8=1`（GBK + emoji 冲突）、`PYTHONUNBUFFERED=1`。

**运行顺序（8 阶段，全部成功）**：

```
Part A: Kd 回归     paper_00 → 01 → 01b → 02 → 03 → 05          ✅
Part B: LOO 验证     paper_06 → 06b                                ✅
Part C: 11K 化学空间 paper_04 → 04b （跳过 prepare，描述符已存在）    ✅
Part D: 迁移学习     paper_08 → 09                                  ✅
Part E: 外部验证     check_xie_train_overlap → build_xie_overlap_table
                    → reevaluate_xie_disjoint → augment_simplified_models
                    → paper_10                                      ✅
Part F: 图表生成     paper_07 → gen_si_figs_s1s2 → gen_graphical_abstract  ✅
Part G: 验证         verify_check_loo_stats → verify_cv → verify_cv_final
                    → pytest (24/24)                                ✅
```

**pytest**：`24 passed in ~18s`（含上游新增 6 个回归测试；2 个 warning 是 nan 测试的预期 RuntimeWarning）。

---

## 第三部分：复现数值对照（判断复现是否有问题 → 无问题）

| 指标 | 本次复现(Windows) | 提交值(Linux 9efc752) | 论文值 | 判定 |
|---|---:|---:|---:|---|
| Model A R² | 0.6461 | 0.6472 | 0.647 | ✅ ±0.01 |
| Model B R² | 0.2409 | 0.2510 | 0.245 | ✅ |
| Model C R² | 0.8729 | 0.8703 | 0.868 | ✅ |
| Model C 5-seed CV R² | 0.5528 ± 0.0080 | 0.5528 ± 0.0080 | — | ✅ 精确一致 |
| Simplified 4-feat R² | 0.8407 | 0.8407 | 0.837 | ✅ 精确一致 |
| LOO pooled R² | 0.7359 | 0.7304 | 0.719 | ✅ ±0.01 |
| LOO per-PFAS 均值 | −0.5432 | −0.5623 | — | ✅（nan 修复生效） |
| LOO R²>0 比例 | 24/47 | 27/47 | 24/47 | ✅（本机与论文一致） |
| PCA 64D + soil | 0.8625 | 0.8600 | ~0.861 | ✅ |
| AE 64D + soil | 0.8487 | 0.8502 | ~0.849-0.859 | ✅（AE 非确定性） |
| Xie full R² | +0.7846 | +0.7834 | — | ✅ |
| Xie disjoint R² | +0.7793 | +0.7781 | — | ✅ |
| 聚类 CSV | 10 簇/51 样本 | 10 簇/51 样本 | — | ✅ 精确一致 |
| 确定性文件（合并/外验/结构相关） | — | — | — | ✅ 全部 max_delta=0 |

**上游 3 个 bug 修复验证**：
1. `augment_simplified_models.py` 默认 append（日志显示 `mode=a`），`kd_simplified_results.csv` 无数据丢失 ✅
2. LOO per-PFAS 均值输出真实数字 `−0.5432`（不再是 `nan ± nan`）✅
3. `requirements.txt` 含 `pytest>=7.0`，24/24 测试通过 ✅

**判定：复现无问题。** 唯一两处与 Linux 提交值不同但属预期（且本机值更贴近论文）：LOO 正比例 24/47（论文 24/47）vs Linux 27/47；SHAP Top5 中 ExactMolWt 位置（本机含 ExactMolWt，与论文一致）。

---

## 第四部分：论文修订（方案 B 深度重构）

### 4.1 审计发现（修订前）
见 `docs/superpowers/specs/2026-08-04-manuscript-revision-design.md`。四大类：
- **A 数字过期**：SHAP（0.380/0.200 应为 0.411/0.166）、嵌套选择（0.592/0.678 应为 0.603/0.660）、特征数（136/145 应为 137/146）、PCA/AE CV、FigS5 RPD（2.48 应 2.51）、LOO 中位数等
- **B 科学诚信**：61 簇 Morgan 指纹声称无法复现、methods "stratified random sampling" 不实、亚类相关 "all r≥0.925 all p<0.01" 不成立、§3.2 SHAP 土壤和语句自相矛盾
- **C 图表过期**：paper/figures 13 张均为 6-7 月旧版；table1/table2 过期
- **D 格式残留**：29 处 " : " 空格冒号、cover_letter 残缺片段、编号混乱、孤儿引用

### 4.2 修改范围（12 个任务全部完成）
| 文件 | 改动 |
|---|---|
| `results_draft.md` | SHAP 数字+矛盾句重写；亚类相关性修正；LOO 中位数/最差化合物；嵌套 0.603/0.660；加 3-feat 消融；§3.6 删 61 簇；§3.7 PCA/AE；Table 4 全模型 +0.465；特征数 137/146 |
| `discussion_draft.md` | 4 个叙述强化（simplified 域外泛化、LOO 0.14 差距、PCA>AE 线性、CEC 边际）；LOO "5/17" 修正；旧数字更新 |
| `methods_draft.md` | stratified→普通随机分割；§2.5 聚类描述对齐代码（无 Morgan、min_cluster_size=2）；特征数 137/146 |
| `conclusion_abstract.md` | SHAP 数字；亚类 r 声称；"6. Conclusion"→"5."；关键词 7 个 |
| `supplementary_information.md` | Table S1（SHAP Top15 重生成，简化列）、Table S2（复现值）、Table S3（47 行 per-PFAS 重生成）；FigS2/FigS5/Fig7 标题；S1.1/S1.3 参数；特征数 |
| `introduction_draft.md` | 引用核对；润色 |
| `highlights.md` | "r>0.92"→"r≥0.93" |
| `keywords.md` | 统一 7 关键词 |
| `references.md` | ref 24 孤儿修复（§3.6 补引）；JMLR ref 18/20 补 DOI |
| `data_availability.md` | 10,972→10,971 |
| `cover_letter.md` | 残缺片段修复；"r≥0.925"修正 |
| `graphical_abstract.md` | "r>0.92"→"r≥0.93" |
| `paper/article_summary.md` | 中文数字全部刷新；新增发现5（Xie）/发现6（CEC边际）；特征数 137/146 |
| `paper/figures/` | 14 张图从 data/paper 刷新；fig10→fig7 重命名 |
| `paper/tables/` | table1/table2 刷新；cluster_statistics_hdbscan.csv → 当前 kd_cluster_validation.csv |

### 4.3 实质性科学修正（请重点核实，共 9 项）

| # | 修正 | 旧声称 | 新值（复现） |
|---|---|---|---|
| 1 | Xie 全模型 R²（Table 4/§3.8/Fig7/§4.6） | Full 145-feat = +0.566 | **Full 146-feat = +0.465**（重跑两次一致） |
| 2 | 亚类相关性（§3.3/abstract/conclusion/highlights/cover） | all r≥0.925, all p<0.01 | 仅 PFCA/PFSA/FTOH/FTS 显著；两性 r=0.834 (p=0.079) |
| 3 | LOO 泛化声称（§4.3） | R²>0.6 的 n≥20 化合物 8/13 | **5/17**（从 LOO 输出核实） |
| 4 | 61 簇声称（§3.6/§2.5/Fig6/methods/SI） | HDBSCAN+Morgan 指纹→61 簇 | 删除；改为 10 簇 HDBSCAN 验证（当前代码真实输出） |
| 5 | "stratified random sampling"（§2.4.1） | 分层抽样 | 普通行级随机分割（REPRODUCE §16） |
| 6 | SHAP 分解（§3.2） | MolWt+ExactMolWt 0.461 "超过"土壤 0.471（自相矛盾） | 0.485 vs 0.455（复现值，确实超过） |
| 7 | 特征数 | 136/145 | **137/146**（与提交数据一致） |
| 8 | 嵌套选择（§3.5/§4.5） | 0.592/0.678 | 0.603/0.660 |
| 9 | 新增结果 | — | 3-feat 消融（MolWt+Corg+pH=0.812）→ CEC 边际 ~0.03 |

---

## 第五部分：单值数据源（修订用的唯一来源）

所有数字来自 `pfas_ml_project-main-new/data/paper/`（2026-08-04 复现）：
- 模型：`kd_model_results.csv`；SHAP：`kd_shap_importance.csv`；简化：`kd_simplified_results.csv`
- LOO：`kd_leave_one_out_summary.csv` + `kd_leave_one_out_results_combined.csv`
- 嵌套：`kd_nested_feature_selection.csv`；迁移：`kd_transfer_results.csv`
- 亚类相关：`table2_subfamily_correlations.csv`；Xie：`kd_xie_disjoint_validation.json`
- 聚类：`kd_cluster_validation.csv`

---

## 第六部分：验证清单（供核实 Agent 使用）

### 6.1 复现可重复性
```bash
# 在 pfas_ml_project-main-new 下
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
.venv/Scripts/python.exe -m pytest tests/ -q        # 期望：24 passed
# 任选脚本重跑并与下方指标对照（XGBoost 非确定性允许 ±0.01）
.venv/Scripts/python.exe -u scripts/paper_03_model_kd.py
.venv/Scripts/python.exe -u scripts/paper_06b_loo_combined_fix.py
.venv/Scripts/python.exe -u scripts/paper_10_external_validation.py
```

### 6.2 论文数字与数据一致
- `manuscript/` 中出现的核心数字应在 `data/paper/` 对应 CSV 中能找到：
  - 0.870/0.873 → `kd_model_results.csv`（Model C）
  - 0.841/0.8407 → `kd_simplified_results.csv`
  - 0.730/0.736 → `kd_leave_one_out_summary.csv`
  - +0.783/+0.784、+0.778/+0.779、+0.465/+0.466 → `kd_xie_disjoint_validation.json` + paper_10 输出
  - 0.603/0.660 → `kd_nested_feature_selection.csv`
  - 0.862/0.849 → `kd_transfer_results.csv`
- 亚类相关表 → `table2_subfamily_correlations.csv`

### 6.3 已修正项复核
- `manuscript/` 中不再出现：`0.566`（Xie 全模型）、`61 chemically`、`Morgan fingerprint`、`stratified random sampling`、`0.380`（SHAP）、`all p < 0.01`、`# 6. Conclusion`
- `paper/figures/` 应有 14 张图，其中 `fig7_external_validation.png`（无 fig10）
- `paper/tables/cluster_statistics_hdbscan.csv` 内容 = `data/paper/kd_cluster_validation.csv`

### 6.4 复核脚本
```bash
cd "D:/Workspace/pfas_ml_project"
grep -rn "Figure 10" manuscript/paper 2>/dev/null   # 期望无输出
grep -rn "0\.566\|61 chemically\|Morgan fingerprint" manuscript/  # 期望无输出
grep -c "10,971" manuscript/methods_draft.md         # ≥6 处
ls paper/figures/ | wc -l                            # 14
```

---

## 第七部分：遗留事项（不在本次范围，需上游 Agent 处理）

1. **git 仓库内 `docs/REPRODUCE.md` 和 `README.md` 仍写 "+0.566"（Xie 全模型）和 61 簇**——与当前代码（paper_10 输出 +0.465）不符，需更新。
2. **Fig7 重命名**：只改了 `paper/figures/fig7_external_validation.png`；代码生成的源文件仍叫 `fig10_external_validation.png`。若要保持一致，需在 `paper_10_external_validation.py` 中改输出名。
3. **Table S3 per-PFAS 值与提交版不同**：LOO per-PFAS 值随 XGBoost 线程调度变化（REPRODUCE §9 已说明），pooled R² 稳定。论文已注明此点。
4. **`data/processed/`（11K 描述符）为本地生成**：复现时跳过 prepare，若验证 Agent 需要从零跑，先执行 `prepare_02` → `prepare_03`（~2.5 min）。

---

## 附：本次会话产物位置

| 文档 | 路径 |
|---|---|
| 本接力报告 | `docs/reproduction-and-revision-2026-08-04.md` |
| 设计文档（用户已批准） | `docs/superpowers/specs/2026-08-04-manuscript-revision-design.md` |
| 实施计划 | `docs/superpowers/plans/2026-08-04-manuscript-revision.md` |
| 数字一致性验证报告 | `docs/verification/number_consistency_report.md` |
