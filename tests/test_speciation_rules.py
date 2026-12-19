"""Tests for the shared PFAS speciation rule module."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from rdkit import Chem  # noqa: E402

from _speciation_rules import (  # noqa: E402
    CLASS_PKA, GROUP_SMARTS, count_groups, speciation, speciation_class,
)


def test_carboxylic_acid_is_fully_ionised_at_soil_ph():
    counts = count_groups(Chem.MolFromSmiles("CCCC(=O)O"))
    assert counts["carboxyl"] == 1
    sp = speciation(counts, 120.0, 6.5)
    assert sp["f_anion"] > 0.99
    assert sp["f_neutral"] < 0.01


def test_alcohol_is_neutral():
    counts = count_groups(Chem.MolFromSmiles("OCCC(F)(F)F"))
    sp = speciation(counts, 150.0, 6.5)
    assert sp["f_neutral"] > 0.99


def test_quaternary_ammonium_with_carboxylate_is_zwitterionic():
    counts = count_groups(Chem.MolFromSmiles("C[N+](C)(C)CCC(=O)[O-]"))
    assert counts["quat_N"] == 1 and counts["carboxyl"] == 1
    sp = speciation(counts, 200.0, 6.5)
    assert sp["f_zwitter"] > 0.9


def test_deprotonated_sulfonamide_is_detected():
    """The source SMILES encode some sulfonamides as [N-] (two connections)."""
    counts = count_groups(Chem.MolFromSmiles("C[N+](C)(C)CCC[N-]S(=O)(=O)C(F)(F)F"))
    assert counts["sulfonamide_deprot"] == 1


def test_sulfonamide_with_hydrogen_is_pH_sensitive():
    counts = count_groups(Chem.MolFromSmiles("CCNS(=O)(=O)C(F)(F)F"))
    assert counts["sulfonamide_NH"] == 1
    low = speciation(counts, 200.0, 4.0)["f_anion"]
    high = speciation(counts, 200.0, 8.0)["f_anion"]
    assert high > low + 0.5


def test_speciation_class_uses_the_pka_window():
    assert speciation_class([-0.2]) == "UNAMBIGUOUS"
    assert speciation_class([6.2]) == "PH-SENSITIVE"
    assert speciation_class([2.3, 11.1]) == "UNAMBIGUOUS"


def test_group_smarts_all_parse():
    for name, patterns in GROUP_SMARTS.items():
        for pat in patterns:
            assert Chem.MolFromSmarts(pat) is not None, f"bad SMARTS for {name}: {pat}"
    assert "carboxyl" in CLASS_PKA and "sulfonamide_NH" in CLASS_PKA


def test_conformal_q_helper_is_monotone():
    from _shared_config import conformal_q
    import numpy as np
    r = np.arange(1, 101, dtype=float)
    assert conformal_q(r, 0.10) > conformal_q(r, 0.20) > conformal_q(r, 0.50)
    assert conformal_q(np.array([0.5]), 0.10) == 0.5
