"""
_speciation_rules.py
=====================
Shared PFAS speciation rules.

The rules detect ionisable functional groups from SMILES and assign a *class*
pKa to each group, so that the species fractions of a PFAS can be estimated at
the pH of a given soil without an experimental pKa value.

The class pKa values are taken from the per-subfamily pKa1 values of the
source compilation (Fabregat-Palau et al. 2025 SI), i.e. they are calibrated on
the training compilation rather than chosen ad hoc:

    carboxylic acid (PFCA / PFECA / FOSAA / TFA) : -0.2 .. 3.9  -> class -0.2
    sulfonic acid (PFSA / FTS / PFAES)            :  0.1 .. 0.4  -> class  0.1
    phosphonic acid (PFPA)                        :  2.1 / 4.5 .. 5.6
    sulfonamide N-H (FOSA)                        :  6.2 .. 9.0
    protonatable amine (AmPr / TAmPr-FHxSA)       :  9.2

Validation: the resulting dominant species agrees with the compilation's own
speciation for 47 of 47 characterised PFAS (see `paper_16_rule_speciation.py`).

The module is shared by `paper_16` (rule-based speciation, 47 compounds),
`paper_17` (class stratification) and `paper_21` (11,000-compound inventory)
so that the three cannot drift apart.
"""
import numpy as np

from rdkit import Chem

# ---------------------------------------------------------------------------
# Functional groups
# ---------------------------------------------------------------------------
GROUP_SMARTS = {
    "carboxyl": ("[CX3](=O)[OX2H1]", "[CX3](=O)[OX1-]"),      # acid or carboxylate
    "sulfonic": ("[SX4](=O)(=O)[OX2H1]", "[SX4](=O)(=O)[OX1-]"),
    "phosphonic": ("[PX4](=O)([OX2H1])", "[PX4](=O)([OX1-])", "[PX3](=O)[OX2H1]"),
    "sulfonamide_NH": ("[SX4](=O)(=O)[NX3;H1,H2]",),
    # The source SMILES encode some sulfonamides in their already deprotonated
    # zwitterionic form ([N-]), e.g. TAmPr-FHxSA. The deprotonated N has only
    # two connections (a lone pair takes the third valence), so the pattern
    # must not require NX3.
    "sulfonamide_deprot": ("[SX4](=O)(=O)[N;H0]",),
    "quat_N": ("[NX4+]",),
    "amine": ("[NX3;H0,H1;!$(N-[!#6;!#1]);!$(N-C(=O));!$(N-S(=O)=O)]",),
    "alcohol": ("[OX2H][CX4]",),
}

# class pKa per group (None = permanent / not ionisable in this way)
CLASS_PKA = {
    "carboxyl": -0.2,       # perfluoroalkyl carboxylic acid: fully ionised at soil pH
    "sulfonic": 0.1,        # fully ionised at soil pH
    "phosphonic": (2.4, 4.5),
    "sulfonamide_NH": 6.2,  # ambiguous class (6.2-9.0 in the compilation)
    "amine": 9.2,
}

# pH window of the experimental soils; a compound whose ionisation step falls
# inside it is speciation-sensitive.
SENSITIVE_PKA_WINDOW = (3.0, 9.0)


def count_groups(mol):
    """Count functional groups of each class in a molecule."""
    counts = {}
    for name, patterns in GROUP_SMARTS.items():
        n = 0
        for pat in patterns:
            p = Chem.MolFromSmarts(pat)
            if p is not None:
                n += len(mol.GetSubstructMatches(p))
        counts[name] = n
    return counts


def speciation(counts, mw, ph):
    """Henderson-Hasselbalch species fractions at soil pH (per molecule)."""
    def frac_deprot(pka, ph):
        return 1.0 / (1.0 + 10.0 ** (pka - ph))

    def frac_prot(pka, ph):
        return 1.0 / (1.0 + 10.0 ** (ph - pka))

    n_acid_charge = 0.0
    n_phosphonic = counts.get("phosphonic", 0)
    if n_phosphonic:
        pka1, pka2 = CLASS_PKA["phosphonic"]
        # first dissociation essentially complete; second is pH-dependent
        n_acid_charge += n_phosphonic * frac_deprot(pka1, ph)
        n_acid_charge += n_phosphonic * max(0.0, frac_deprot(pka2, ph) - frac_deprot(pka1, ph))
    if counts.get("carboxyl"):
        n_acid_charge += counts["carboxyl"] * frac_deprot(CLASS_PKA["carboxyl"], ph)
    if counts.get("sulfonic"):
        n_acid_charge += counts["sulfonic"] * frac_deprot(CLASS_PKA["sulfonic"], ph)

    n_sulfonamide = counts.get("sulfonamide_NH", 0)
    n_sulf_deprot = n_sulfonamide * frac_deprot(CLASS_PKA["sulfonamide_NH"], ph)
    n_acid_charge += n_sulf_deprot
    # sulfonamides already written in their deprotonated form contribute -1
    n_acid_charge += counts.get("sulfonamide_deprot", 0)

    n_quat = counts.get("quat_N", 0)
    n_amine = counts.get("amine", 0)
    n_base = n_quat + n_amine * frac_prot(CLASS_PKA["amine"], ph)

    net = n_base - n_acid_charge
    # zwitterionic whenever an acidic and a basic group are both appreciably
    # populated - not only when a permanent quaternary cation is present
    # (AmPr- / TAmPr-FHxSA are acid+base zwitterions without a quaternary N).
    if n_acid_charge > 0.05 and n_base > 0.05:
        zwitter = min(n_acid_charge, n_base)
        f_cation = max(0.0, n_base - zwitter)
        f_anion = max(0.0, n_acid_charge - zwitter)
        f_neutral = max(0.0, 1.0 - zwitter - f_cation - f_anion)
    else:
        zwitter = 0.0
        f_anion = max(0.0, -net)
        f_cation = max(0.0, net)
        f_neutral = max(0.0, 1.0 - f_anion - f_cation)
    f_zwitter = zwitter
    total = f_anion + f_cation + f_zwitter + f_neutral
    if total > 0:
        f_anion, f_cation, f_zwitter, f_neutral = (
            f_anion / total, f_cation / total, f_zwitter / total, f_neutral / total)
    return {
        "f_anion": f_anion, "f_cation": f_cation, "f_zwitter": f_zwitter,
        "f_neutral": f_neutral, "net_charge": net,
        "n_acidic": counts.get("carboxyl", 0) + counts.get("sulfonic", 0)
                    + n_phosphonic + n_sulfonamide,
        "n_basic": n_amine,
        "n_quat": n_quat, "n_sulfonamide": n_sulfonamide,
    }


def speciation_class(pka_values):
    """'UNAMBIGUOUS' or 'PH-SENSITIVE' from one or more pKa values."""
    steps = [p for p in pka_values if p is not None and np.isfinite(p) and p > 0]
    if not steps:
        return "UNAMBIGUOUS"
    lo, hi = SENSITIVE_PKA_WINDOW
    if any(lo <= p <= hi for p in steps):
        return "PH-SENSITIVE"
    return "UNAMBIGUOUS"
