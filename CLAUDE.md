# PFAS ML Project — CLAUDE.md

> 基于 2026-07-25 端到端复现会话生成（commit 49b55b6），2026-12-16 按仓库重组后更新。

## 项目概述

PFAS 土壤吸附预测的 RDKit + XGBoost 机器学习框架。论文 "Predicting PFAS Soil Sorption from Molecular Structure: An RDKit-Based Machine Learning Framework with Chemical Space Expansion"（投稿 Journal of Environmental Management）。

## 目录结构

```
.
├── README.md                         # 项目说明 + Quick Start
├── CLAUDE.md                         # 本文件
├── requirements.txt                  # Python 依赖（已做 Windows 适配）
├── docs/
│   ├── REPRODUCE.md                  # 官方复现指南 + bug 修复记录（§0–§18）
│   ├── reproduction-report-*.md      # 历史复现报告（本地保留，不推送）
│   └── superpowers/                  # 修订计划 / 规格（本地保留，不推送）
├── data/
│   ├── source/                       # 原始数据 + 外部验证数据
│   │   ├── es4c13284_si_002.xlsx     # Fabregat-Palau 2025 SI（CC BY 4.0，已推送）
│   │   ├── Morales_2026_SI.xlsx      # Morales 2026 外部验证
│   │   ├── morales_long_reextracted.csv
│   │   ├── fu2025/                   # Fu 2025 SI（需自行下载解压，gitignored）
│   │   ├── Elucidating per-...       # Xie 2024 论文 + SI（需自行下载，gitignored）
│   │   └── es4c11313_si_00{1.pdf,2.zip}  # Fu 2025 SI 原件（gitignored）
│   ├── raw/                          # EPA PFASMASTER 列表
│   ├── processed/                    # 11K PFAS 描述符（gitignored，本地生成）
│   └── paper/                        # 模型结果 + 图表 + 中间数据（已 commit）
├── scripts/                          # 35 个脚本
│   ├── paper_00 → paper_10           # 核心流水线（含 paper_10 Xie 外部验证）
│   ├── paper_11_*.py                 # Fu 2025 外部验证（名称映射 → 描述符 → 审计）
│   ├── paper_12_head_group_analysis.py  # 头基官能团 ANOVA
│   ├── paper_13_nested_simplified.py    # 4 特征模型嵌套 LOO
│   ├── paper_03b_model_comparison.py    # XGBoost / LightGBM / RF / CatBoost
│   ├── prepare_02 → prepare_03       # 11K 化学空间流水线
│   ├── gen_*.py                      # 图表生成
│   └── verify_*.py                   # 验证脚本
├── tests/                            # 12 个 pytest 模块，53 个测试
├── manuscript/                       # 手稿草稿（gitignored，不推送）
└── paper/                            # 图表工作副本（gitignored，不推送）
```

## 核心 Pipeline 执行顺序

```text
Part A: Kd 回归（~1 min）
  paper_00 → paper_01 → paper_01b → paper_02 → paper_03 → paper_05

Part B: LOO 验证（~5 min）
  paper_06 → paper_06b

Part C: 11K 化学空间（~3.5 min，已生成可跳过 prepare）
  prepare_02 → prepare_03 → paper_04 → paper_04b

Part D: 迁移学习 + 嵌套特征选择（~5 min）
  paper_08 → paper_09

Part E: 外部验证（~2 min，Xie 外验需 python-docx）
  paper_10

Part F: 图表生成（~2 min）
  paper_07 → gen_si_figs_s1s2 → gen_graphical_abstract

Part G: 验证（~1 min）
  verify_cv → verify_cv_final → verify_check_loo_stats

Part H: Fu 2025 独立外部验证（~5 min，需 data/source/fu2025/）
  paper_11_name_mapping → paper_11_enrich_smiles → paper_11_calc_descriptors_fu
  → paper_11_external_validation_fu → paper_11_overlap_audit

Part I: 多模型对比 + 头基分析 + 嵌套简化模型
  paper_03b_model_comparison → paper_12_head_group_analysis → paper_13_nested_simplified
```

## 2026-07-25 复现结果

### 核心模型（paper_03）

| 模型 | 复现 R² | 论文值 | RPD | 判定 |
|---|---|---|---:|---:|
| **Model C (Combined)** | **0.8729** | 0.868 | 2.81 | ✅ |
| Model A (RDKit) | 0.6461 | 0.647 | 1.68 | ✅ |
| Model B (Soil) | 0.2409 | 0.245 | 1.15 | ✅ |

### SHAP 前 5 特征 (Model C)
MolWt (0.411), Corg_% (0.166), ExactMolWt (0.074), pH (0.066), CEC (0.060)

### LOO 验证（paper_06b）

| 指标 | 复现 | 论文值 | 判定 |
|---|---|---|---:|---:|
| Combined LOO pooled R² | **0.7359** | 0.719 | ✅ |
| Simplified (4-feat) R² | **0.8407** | 0.837 | ✅ |
| R² > 0 PFAS | 24/47 | 24/47 | ✅ |

### 迁移学习（paper_08）

| 模型 | 复现 R² | 预期 | 判定 |
|---|---|---|---:|---:|
| PCA 64D + soil | **0.8625** | ~0.861 | ✅ |
| AE 64D + soil | **0.8487** | ~0.849-0.859 | ✅ |

### 外部验证（paper_10）

| 数据集 | Simplified R² | 说明 |
|---|---|---:|
| Xie 2024 (1,780 行, 22 PFAS) | **+0.7846** | 泛化良好 ✅ |
| Morales 2026 (57 行, 9 PFAS) | **-3.45** | 野外土壤域迁移失败（预期内） |

### 独立外部验证（paper_11，2026-09-25 新增）

| 数据集 | Full 234-feat R² | Simplified 4-feat R² |
|---|---|---:|
| Fu 2025 全量 (5,814 行) | **+0.648** | **+0.625** |
| Fu 2025 严格去重叠子集 (5,235 行) | +0.603 | +0.578 |

审计产物：`data/paper/kd_fu2025_overlap_report.json`（重叠行数）、`kd_fu2025_disjoint_validation.csv`。
输入需自行下载并解压到 `data/source/fu2025/`，见 README「Data sources」。

### 验证脚本

| 脚本 | 结果 |
|---|---|
| verify_cv | CV R² = 0.5546 ± 0.1681 |
| verify_cv_final | 5-seed mean CV = 0.5528 ± 0.0080 |
| verify_check_loo_stats | Pooled LOO = 0.7359 |

## Windows 复现注意事项

### 环境配置
```powershell
python3.11 -m venv .venv
.venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.venv\Scripts\pip install python-docx  # Xie 2024 SI 解析需要
```

### 与 Linux 比需要的修改
1. **删除** `requirements.txt` 中的 `nvidia-nccl-cu12==2.30.4`（仅 Linux CUDA）
2. **降级** `shap==0.52.0` → `0.51.0`（0.52.0 无 Windows cp311 wheel）
3. 运行使用 `PYTHONUTF8=1` 环境变量（防 GBK + emoji 冲突）
4. 长任务建议加 `-u` 参数（无缓冲 stdout）
5. `pip install python-docx`（`paper_10` 解析 Xie SI 的 .docx 表格需要）

### 已验证的包版本
- Python 3.11.9
- rdkit 2026.03.3, xgboost 3.2.0, shap 0.51.0
- torch 2.12.1+cpu, scikit-learn 1.9.0, hdbscan 0.8.44
- python-docx 1.2.0（外部验证用）

## 已知的历史 Bug（当前版本已修复）

1. `paper_02_merge_features.py` — `len(data_rows)` 应为 `len(final_rows)`（变量名拼写）
2. `paper_02_merge_features.py` — Fe/Al 列名需要双括号 `((g/kg))`
3. `paper_01b_fix_descriptors.py` — 修复 8:2 FtSaB（N.A.）和 6:2 FtSaAm（括号不匹配）的 SMILES
4. 硬编码的绝对家目录路径（已改为 `os.path.dirname(__file__)` 相对路径）
5. `paper_07_generate_figures.py` 的 FIG_DIR 从 `paper/figures/` 改为 `data/paper/`
6. `paper_10_external_validation.py` — 路径硬编码（2026-07-25 修复）
7. `paper_10_external_validation.py` — Xie 数据为空时崩溃（2026-07-25 修复）
8. Xie Table 5 缓存路径生产方与消费方不一致（2026-12-16 修复）：`paper_10` 写入
   `tempfile.gettempdir()`，而 `check_xie_train_overlap.py` 与 `tests/test_xie_train_overlap.py`
   读的是硬编码 `/tmp/xie2024_table5.csv` —— Linux 上恰好相同，Windows 上解析成
   `<当前盘>:\tmp\` 而找不到。现统一走 `_shared_config.XIE_TABLE5_CACHE`。

## 关键文件速查

| 文件 | 说明 |
|---|---|
| `scripts/paper_03_model_kd.py:138-209` | 核心 XGBoost 三模型训练 |
| `scripts/paper_06_loo_validation.py:114-233` | Leave-one-PFAS-out 验证 |
| `scripts/paper_08_transfer_learning.py:60-179` | Autoencoder 迁移学习 |
| `scripts/paper_04b_validate_clusters.py:168-186` | HDBSCAN 聚类 |
| `scripts/paper_10_external_validation.py` | 外部验证（Xie 2024 + Morales 2026） |
| `data/paper/feature_matrix_kd_info.txt` | 特征矩阵统计信息 |
| `docs/reproduction-report-2026-07-25.md` | 完整复现报告（含代码改进建议 §13 + 科学评价 §14） |

## 代码改进建议（摘要）

详见复现报告 §13，重点：
1. **提取 `_config.py`** 统一 `NON_FEATURE`、XGBoost 参数、路径常量
2. **用 logging 替代 print**（分级日志）
3. **图表目录统一**到 `data/paper/`（目前 `gen_si_figs_s1s2` 输出到 `paper/figures/`）
4. **`warnings.filterwarnings("ignore")` 缩小范围**
5. **单元测试**覆盖核心逻辑

## 科学评价（摘要）

详见复现报告 §14。核心发现：4 个特征（MolWt + Corg + pH + CEC）即达 ~87% 全模型性能，Kd 主要由分子大小和土壤有机质驱动。LOO R²=0.72 才是"未见化合物"的真实性能。野外土壤数据仍为开放挑战。

## R² 偏差说明

- XGBoost 2.1→3.2 版本差引起约 ±0.01 R² 漂移
- Autoencoder 训练存在非确定性（即使 fixed seed），AE 64D 结果每轮不同
- LOO pooled R² 受聚合方式影响（per-PFAS 均值 vs 全部点合并）
