# Hostile review — PFAS soil sorption (v2)

**Date:** 2026-12-20 · **Scope:** manuscript_v2 + supporting analyses · **Tag:** `v2-pre-review`

## HR-01 · B7 · Kd/Koc discrepancy is definitional, not a finding

- **Severity:** fatal-if-true
- **Attack:** "The reported 1.88 log-unit gap between log Kd and log Koc is just the identity
  Kd = Koc x foc. Your 'normalisation failure' section restates the average organic carbon
  fraction of the data set."
- **Manuscript location:** results_draft.md §3.6 ("Organic-carbon normalisation does not transfer
  to PFAS"), including its Figure 5 (`data/paper/fig_v2_koc_normalisation.png`); conclusion_abstract.md
  Results ("Organic-carbon normalisation of *K*d was shown to be inappropriate for PFAS, the paired
  log *K*d and log *K*oc values differing by 1.88 log units on average"). Note: highlights.md bullet 5
  carries no Koc claim (it is the speciation bullet), so nothing has to change there.
- **Can the current evidence block it:** no — see audit
- **Audit result:** `data/paper/review_koc_circularity.json`
- **Audit verdict:** `DEFINITIONAL_ARTIFACT` — mean |log Kd − log Koc| = 1.8817 log units,
  mean |log f_oc| = 1.8817 log units, identity gap = 0.0000; the reported Koc equals
  log Kd − log f_oc for 1,227/1,227 rows (100.0%, also 100.0% when the 83 koc_derived rows are
  excluded), with a maximum |Δ| of 8.9e-16 log units.
- **Fix options:** (a) delete §3.6 and the two dependent sentences; (b) keep it but reframe as a
  statement about the *compilation's* internal consistency and drop the PFNA "inversion" claim;
  (c) keep the PFNA inversion only, with the identity made explicit
- **Recommended: (a), with an explicit replacement sentence.** Delete §3.6 and its Figure 5, delete
  the abstract's Results sentence that quotes 1.88 log units and the claim that organic-carbon
  normalisation "was shown to be inappropriate for PFAS", and drop or re-label the four ledger
  entries that feed the claim (`koc.mean_abs_log_difference`, `koc.n_pairs`,
  `koc.pfna_r_with_corg`, `koc.pfna_r_with_logkoc`). If a statement is wanted in its place, state
  only what the audit verifies: "the compilation's Koc column is computed from its own Kd and
  soil-organic-carbon columns (Kd = Koc·f_oc) and therefore carries no information independent of
  them; any comparison between log Kd and log Koc in these data is an identity and cannot support
  an argument for or against organic-carbon normalisation of PFAS sorption."
  Option (b) does not rescue the section: a "internal consistency" reading is itself circular,
  because the compilation contains no second, independent Koc value to be consistent or
  inconsistent with — the 83 rows whose Kd was itself derived from a reported or calculated Koc
  and the 1,144 rows whose Kd was reported or compiled independently all carry a Koc column
  computed from that same row's Kd and f_oc. Option (c) is untenable for the same reason: the
  PFNA contrast is algebraically guaranteed rather than observed. Within the 33 PFNA rows,
  r(log Kd, log f_oc) = 0.851, so subtracting log f_oc from log Kd cancels exactly the variation
  that carries the r = 0.83 correlation with C_org and leaves r(log Kd, log Koc) = 0.110 by
  construction; the "inversion" therefore cannot be evidence that normalisation removes structure.
- **Status:** open
