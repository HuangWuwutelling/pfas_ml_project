"""Tests for paper_18 variance decomposition (REML crossed random effects).

The REML implementation in `paper_18_variance_decomposition.py` is written from
scratch (statsmodels is not available in this environment), so it is validated
here on synthetic data with known variance components before its real-data
output is trusted.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
DATA_PAPER = Path(__file__).resolve().parent.parent / "data" / "paper"
sys.path.insert(0, str(SCRIPTS))

from paper_18_variance_decomposition import (  # noqa: E402
    COMPONENTS,
    design_blocks,
    fit_reml,
    ols_partition,
    reml_objective,
    selftest_multiseed,
    selftest_recovery,
)


def test_reml_recovers_known_variance_components():
    """The hand-written REML must recover synthetic variance components."""
    ok, est, truth = selftest_recovery(seed=0)
    assert ok, f"REML failed to recover {truth}; estimated {est}"
    assert np.allclose(est, truth, rtol=0.30)


def test_reml_recovery_holds_across_replicates():
    """Implementation check across replicates (a single draw is too noisy)."""
    ok, details, mean_rel = selftest_multiseed()
    assert ok, f"multi-seed recovery failed: {details}"
    assert mean_rel < 0.20


def test_reml_ranks_variance_components_correctly():
    """With a dominant compound effect, the compound variance must be largest."""
    ok, est, _ = selftest_recovery(seed=0)
    assert ok
    assert est[0] > est[1] and est[0] > est[2]


def test_design_blocks_have_correct_shape():
    labels = np.array(["a", "b", "a", "c", "b", "a"])
    blocks = design_blocks([labels])
    assert len(blocks) == 1
    g = blocks[0]
    assert g.shape == (6, 6)
    # rows in the same level share an off-diagonal 1
    assert g[0, 2] == 1.0 and g[0, 1] == 0.0


def test_reml_objective_is_finite_and_penalises_wrong_variance():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    blocks = design_blocks([rng.integers(0, 10, 200), rng.integers(0, 20, 200)])
    X = np.ones((200, 1))
    good = reml_objective(np.log([0.5, 0.5, 0.5]), y, X, blocks)
    bad = reml_objective(np.log([1e-8, 1e-8, 1e-8]), y, X, blocks)
    assert np.isfinite(good) and np.isfinite(bad)
    assert bad > good


def test_ols_partition_is_monotonic_and_sums():
    """Sequential R² must increase and partial R² must be in [0, 1]."""
    rng = np.random.default_rng(1)
    n = 400
    compound = rng.integers(0, 8, n)
    soil = rng.integers(0, 20, n)
    study = rng.integers(0, 6, n)
    y = (rng.normal(size=8)[compound] * 2 + rng.normal(size=20)[soil]
         + rng.normal(size=6)[study] + rng.normal(size=n) * 0.5)
    part = ols_partition(y, [compound, soil, study])
    r2 = part["R2"].values
    assert r2[0] < r2[1] < r2[2]
    for pr in part["partial_R2"].dropna():
        assert 0.0 <= pr <= 1.0


def test_real_outputs_exist_and_are_consistent():
    """The committed artefacts must exist and agree with each other."""
    summary = DATA_PAPER / "variance_components.json"
    table = DATA_PAPER / "variance_component_table.csv"
    partition = DATA_PAPER / "variance_ols_partition.csv"
    for p in (summary, table, partition):
        assert p.exists(), f"Missing {p} - run scripts/paper_18_variance_decomposition.py"

    df = pd.read_csv(table)
    assert set(df["component"]) == set(COMPONENTS + ["residual"])
    assert np.isclose(df["share_model1"].sum(), 1.0, atol=1e-6)
    assert (df["variance_model1"] > 0).all()

    part = pd.read_csv(partition)
    # the partition is reported in both orders to expose the nesting effect
    assert set(part["order"]) == {"compound -> soil -> study",
                                  "compound -> study -> soil"}
    for order, grp in part.groupby("order", sort=False):
        r2 = grp["R2"].values
        assert r2[0] < r2[1] < r2[2], f"R2 not monotonic within order '{order}'"
        assert grp["R2"].iloc[-1] == pytest.approx(
            part[part["order"] == "compound -> soil -> study"]["R2"].iloc[-1])
