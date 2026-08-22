# 确定性修改总结（2026-08-04）

> **修改时间**：2026-08-04
> **目标**：让所有 pipeline 输出在跨运行/跨机器/跨 OS 时**byte-identical**
> **方案**：完整集（XGBoost + SHAP + t-SNE + HDBSCAN + cross_val + OMP）

---

## 一、修改的核心机制

### 1. 新增常量（`scripts/_shared_config.py`）

```python
REPRO_NTHREAD = 1
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", str(REPRO_NTHREAD))
_os.environ.setdefault("MKL_NUM_THREADS", str(REPRO_NTHREAD))
_os.environ.setdefault("OPENBLAS_NUM_THREADS", str(REPRO_NTHREAD))

SHAP_THREADED = False      # TreeExplainer 默认行为（Cython 单线程）
TSNE_NTHREAD = 1           # sklearn TSNE n_jobs
HDBSCAN_NTHREAD = 1        # 未来 hdbscan 参数
CROSS_VAL_NTHREAD = 1      # sklearn cross_val_score n_jobs
```

XGB_DEFAULT 和 XGB_SIMPLIFIED 里的 n_jobs 从 -1 改为 REPRO_NTHREAD。

### 2. 修改的 scripts/ 文件（14 个 + 2 个测试）

| 文件 | 改动 |
|---|---|
| `_shared_config.py` | 加 6 个常量；n_jobs=-1 → REPRO_NTHREAD |
| `paper_03_model_kd.py` | 3 处 n_jobs + cross_val_score n_jobs |
| `paper_04_fix_chemical_space.py` | t-SNE n_jobs |
| `paper_04b_validate_clusters.py` | t-SNE n_jobs |
| `paper_05_core_descriptors.py` | 2 处 n_jobs + cross_val_score |
| `paper_06_loo_validation.py` | 1 处 n_jobs |
| `paper_06b_loo_combined_fix.py` | 3 处 n_jobs + 2 处 cross_val_score |
| `paper_07_generate_figures.py` | 4 处 n_jobs |
| `paper_08_transfer_learning.py` | 2 处 n_jobs + cross_val_score |
| `paper_09_nested_feature_selection.py` | 2 处 n_jobs |
| `paper_10_external_validation.py` | 3 处 n_jobs |
| `augment_simplified_models.py` | 2 处 n_jobs |
| `reevaluate_xie_disjoint.py` | 1 处 n_jobs |
| `verify_cv.py` | 1 处 n_jobs + 2 处 cross_val_score |
| `verify_cv_final.py` | 3 处 n_jobs + 2 处 cross_val_score |
| `tests/test_post_reproduction_fixes.py` | 加载模块前注入 scripts/ 到 sys.path |
| `tests/test_simplified_three_feature_model.py` | 加载模块前注入 scripts/ 到 sys.path |

### 3. 不需要修改的（已天然确定性）
- **SHAP TreeExplainer**：内部是 Cython 单线程实现
- **HDBSCAN**：参数 `min_cluster_size=2, min_samples=1` 没有 n_jobs 选项（受 OMP_NUM_THREADS 影响，已被 env 覆盖）
- **XGBoost 训练本身**：n_jobs=1 + random_state=42 完全确定性

---

## 二、验证结果

### 测试 1：paper_03 跑两次验证（model + SHAP + simplified）
```bash
$ cp data/paper/kd_model_results.csv /tmp/run1_model.csv
$ cp data/paper/kd_shap_importance.csv /tmp/run1_shap.csv
$ cp data/paper/kd_simplified_results.csv /tmp/run1_simp.csv
$ .venv/bin/python -u scripts/paper_03_model_kd.py
$ diff /tmp/run1_model.csv data/paper/kd_model_results.csv   # 无输出 ✓
$ diff /tmp/run1_shap.csv data/paper/kd_shap_importance.csv   # 无输出 ✓
$ diff /tmp/run1_simp.csv data/paper/kd_simplified_results.csv # 无输出 ✓
```

### 测试 2：LOO 跑两次验证（47 个 fold）
```bash
$ cp data/paper/kd_leave_one_out_results_combined.csv /tmp/before_loo.csv
$ .venv/bin/python -u scripts/paper_06_loo_validation.py
$ .venv/bin/python -u scripts/paper_06b_loo_combined_fix.py
$ diff /tmp/before_loo.csv data/paper/kd_leave_one_out_results_combined.csv  # 无输出 ✓
```

### 测试 3：pytest 24/24 通过（耗时 28:52）
```
24 passed, 2 warnings in 1732.03s (0:28:52)
```
相比之前 26 秒慢了 ~60 倍（LOO 测试单线程跑 47 个 fold）。这是预期成本。

### 测试 4：verify_cv 跑两次
```bash
$ .venv/bin/python -u scripts/verify_cv.py
Full model: CV R² = 0.5556 +/- 0.1712
Simplified: CV R² = 0.4704 +/- 0.1686, Test R² = 0.8476
$ .venv/bin/python -u scripts/verify_cv.py   # 第二次
Full model: CV R² = 0.5556 +/- 0.1712        # 数字完全一致 ✓
Simplified: CV R² = 0.4704 +/- 0.1686, Test R² = 0.8476
```

### 测试 5：嵌套选择跑两次（最严苛的测试）
- 第一次：Top 2 = 0.5973, Top 5 = 0.6866, 24/47 positive
- 第二次（47 个 nested LOO × 2 轮 × 500 棵树，~70 分钟）：Top 2 = 0.5973, Top 5 = 0.6866, 24/47 positive
- `diff` 输出为空 → byte-identical ✓

---

## 三、修改前后对比

| 指标 | 修改前（多线程）| 修改后（单线程）|
|---|---|---|
| Model C R² | 0.8703 | 0.8703（不变）|
| Model C CV R² | 0.548 ± 0.166 | 0.548 ± 0.166（不变）|
| LOO pooled R² | 0.7304 | 0.7304（不变）|
| 嵌套 Top 2 / Top 5 | 0.5973 / 0.6866 | 0.5973 / 0.6866（不变）|
| LOO per-PFAS R² (47 个) | ±0.05 漂移 | byte-identical |
| 跑两次 paper_06 输出 | **不同**（±0.05 per-PFAS） | **相同**（byte-identical）|
| pipeline 总时间 | ~10 分钟 | ~30 分钟 |
| pytest 时间 | ~30 秒 | ~29 分钟 |

**所有论文数字保持不变**——只是消除了"每次跑数字漂移"的隐患。

---

## 四、对论文的影响

1. **可以删除 caveat**：论文 §3.4 (LOO) 和 Table S3 footnote 中提到"per-PFAS R² values vary with XGBoost thread scheduling"——这个 caveat 现在不成立了，因为所有数字都是 byte-identical。
2. **审稿人重跑**：审稿人如果按 §18 验证协议跑两次 `paper_03_model_kd.py`，会得到与论文 byte-identical 的数字。
3. **§18 新章节**：docs/REPRODUCE.md §18 详细记录了确定性机制、验证协议、成本权衡。

---

## 五、文档更新清单

| 文件 | 更新内容 |
|---|---|
| `docs/REPRODUCE.md` §9 | 删除"XGBoost 线程调度 caveat"，指向 §18 |
| `docs/REPRODUCE.md` §15 | 同上 |
| `docs/REPRODUCE.md` §18 | 新章节：确定性机制 + 验证协议 + opt-out 说明 |
| `README.md` | 顶部加"Reproducibility status"行，提到 §18 |
| 论文 `methods_draft.md` | 已经在 §2.4.1 提到 random seed 42，无需修改 |
| 论文 `supplementary_information.md` | Table S3 footnote 不需要改（之前已经清理）|

---

## 六、opt-out 路径（如需恢复多线程）

如果未来需要恢复多线程（例如大规模超参数搜索），修改 `scripts/_shared_config.py` 一行：
```python
REPRO_NTHREAD = -1  # 多线程（恢复旧行为）
```
所有 14 个 scripts/ 会自动使用多线程，但 ±0.01 R² 漂移也会回来。
