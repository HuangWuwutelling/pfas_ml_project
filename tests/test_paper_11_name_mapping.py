"""Tests for Fu 2025 PFAS name mapping."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add scripts dir to path
SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from paper_11_name_mapping import (
    FU_DATA,
    build_name_mapping,
    load_fu_pfas_names,
    load_our_pfas_names,
)

# The Fu 2025 SI is not redistributed with this repository, so these tests can
# only run where the SI has been downloaded and extracted to data/source/fu2025/.
# See README "Data sources" for the download instructions.
requires_fu_si = pytest.mark.skipif(
    not Path(FU_DATA).exists(),
    reason=(
        "Fu 2025 SI is not present. It is not redistributed with this repository; "
        "download it from https://doi.org/10.1021/acs.est.4c11313 and extract it to "
        "data/source/fu2025/ (see README 'Data sources')."
    ),
)


@requires_fu_si
def test_known_equivalences():
    """Verify known Fu↔Our name pairs map correctly."""
    mapping = build_name_mapping()
    # Known equivalences from prior exploration
    assert mapping.get("FOSA") == "PFOSA", "FOSA should map to PFOSA"
    assert mapping.get("PFUnDA") == "PFUnA", "PFUnDA should map to PFUnA"
    assert mapping.get("PFDoDA") == "PFDoA", "PFDoDA should map to PFDoA"
    assert mapping.get("PFTeDA") == "PFTeA", "PFTeDA should map to PFTeA"
    assert mapping.get("PFTrDA") == "PFTrA", "PFTrDA should map to PFTrA"
    assert mapping.get("9Cl-PF3ONS") == "8:2 Cl-PFAES", "9Cl-PF3ONS should map to 8:2 Cl-PFAES"


@requires_fu_si
def test_direct_name_overlap():
    """PFAS names appearing identically in both datasets map to themselves."""
    mapping = build_name_mapping()
    for name in ["PFOA", "PFOS", "PFBA", "PFHxA", "PFDA"]:
        assert mapping.get(name) == name, f"{name} should map to itself"


@requires_fu_si
def test_no_self_contradiction():
    """No PFAS in Our data should be incorrectly mapped to itself in mapping."""
    mapping = build_name_mapping()
    # Inverted check: no Fu name should map to a name not in our data
    our_pfas = set(load_our_pfas_names())
    for fu_name, our_name in mapping.items():
        if our_name is not None:
            assert our_name in our_pfas, f"{fu_name} maps to {our_name} not in our data"