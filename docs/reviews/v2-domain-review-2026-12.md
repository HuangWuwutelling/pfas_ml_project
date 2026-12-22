# Domain review — PFAS soil sorption (v2 manuscript)

**Reviewer role:** subject-matter reviewer for a Q2 environmental-science journal
**Date:** 2026-12-20 · **Manuscript tag:** `v2-pre-review`
**Files read:** `manuscript_v2/{introduction,methods,results,discussion,conclusion_abstract,highlights,conclusion_draft}.md`, `data/paper/*`, `scripts/paper_1[4-9]*.py`
**Method:** claim-by-claim audit (A1), literature positioning check (A2/A3, web-verified), application-boundary audit (A4), deliverable sampling audit (A6)

Findings are numbered `HR-D##`. Severity: fatal / major / moderate / wording. Class: F1 (mechanical) / F2 (analysis) / F3 (user decision).

---

## HR-D01 · A6 · The priority list contains compounds that have already been measured

- **Severity:** major (a reviewer sampling the released list would find 178 entries that are duplicates of the characterised PFAS, including 119 in the top reliability tier)
- **Attack:** "Your released priority list includes 178 compounds that are structurally identical (Tanimoto = 1.000) to the 47 PFAS you already measured, 119 of them in tier A. These are not candidates for future measurement."
- **Where:** `data/paper/priority_list_11k.csv`; `manuscript_v2/results_draft.md` §3.8 ("the resulting ranking identifies where a new measurement buys the most information")
- **Can the current evidence block it:** no
- **Audit:** 178 entries with similarity = 1.000; 200 with ≥ 0.90; 207 with ≥ 0.85. After removal the list holds 10,793 compounds and tier A falls from 1,001 to 882.
- **Fix options:** (a) drop entries with similarity = 1.000 from the released list and state the count; (b) keep them but mark them "already characterised" in a separate column
- **Recommended:** (a) — the deliverable is "what to measure next" and must not contain measured compounds
- **Class:** F2

## HR-D02 · A6 · The priority ranking is dominated by compounds that are not plausibly PFAS

- **Severity:** major (the top of the list is the deliverable's most visible feature)
- **Attack:** "Your top 100 entries are all sulfonamides containing azo, indole or dinitroaniline groups — e.g. 4-[(2-chloro-4-nitrophenyl)diazenyl]... and benzenamine, 4-[2-(2,4-dinitrophenyl)diazenyl]... These are dye and pesticide intermediates that PFASMASTER lists as PFAS; none of them is a candidate for a soil-sorption measurement of a legacy or replacement surfactant. Your ranking rewards structural distance, and these are simply the furthest structures in the list."
- **Where:** `data/paper/priority_list_11k.csv` (top-100 all `amino sulfonamide`); `manuscript_v2/results_draft.md` §3.8; `manuscript_v2/methods_draft.md` §2.7 (priority score definition)
- **Can the current evidence block it:** no. Only 40% of the top 20 entries carry a perfluoroalkyl chain at all.
- **Fix options:** (a) add a "PFAS-likeness" term to the priority score (e.g. perfluoroalkyl chain length) and re-rank; (b) publish two independent columns — *information gain* (structural distance from the characterised set) and *environmental relevance* (perfluoroalkyl chain content) — instead of one combined score; (c) restrict the list to entries containing a perfluoroalkyl chain
- **Recommended:** (b) — the combined score is what produced the failure, and two transparent columns let the user (or a regulator) choose the trade-off without re-running the analysis
- **Class:** F2 (design decision → needs user input)

## HR-D03 · A2 · Richards et al. use the same statistical family on the same compilation

- **Severity:** major (a reviewer who knows the concurrent ES&T submission will read our methods as a re-analysis)
- **Attack:** "Richards et al. have already re-analysed this exact 1,227-row compilation with REML linear mixed models, random intercepts per soil, and a mechanism model of CF2, log organic carbon, pH, texture and their interactions. Your variance decomposition is the same model with an extra random effect. What is new here?"
- **Where:** `manuscript_v2/methods_draft.md` §2.3; `manuscript_v2/discussion_draft.md` §4.5
- **Can the current evidence block it:** partly — their random effects are per soil only (943 measurements, 404 soils) and their objective is mechanism attribution, not the predictive ceiling; the laboratory level and the leave-one-laboratory-out experiment are genuinely absent from their analysis
- **Verification:** the Zenodo record (2026-11-06) still describes the manuscript as "submitted to Environmental Science & Technology"; no published version found.
- **Fix options:** (a) state the difference explicitly in both the methods and the comparison paragraph (laboratory random effect; predictive rather than mechanistic objective; full 1,227-row compilation; leave-one-laboratory-out validation); (b) additionally cite their exclusion of back-calculated Kd as an independent precedent for our provenance sensitivity analysis
- **Recommended:** (a) + (b)
- **Class:** F1 (text and citation)

## HR-D04 · A3 · The variance decomposition is not occupied by the adjacent literature

- **Severity:** wording (this is a favourable finding, recorded so the novelty claim can be stated precisely)
- **Attack:** "Is the variance-component decomposition of PFAS sorption data actually new? The nearest work uses ANOVA contrasts, normal mixture models or standard deviations across soils."
- **Where:** `manuscript_v2/introduction_draft.md` (novelty statement); `manuscript_v2/discussion_draft.md` §4.5
- **Can the current evidence block it:** yes
- **Verification:** the closest 2022-2026 treatments are (i) ANOVA on laboratory versus field differences, (ii) normal mixture models on log Kd, (iii) standard deviations of log Kd across ten soils. None partitions the variance into compound, soil and originating-study components.
- **Fix options:** (a) name the three closest approaches in the introduction and state what they do not do
- **Recommended:** (a) — it converts an implicit novelty claim into an explicit, checkable one
- **Class:** F1

## HR-D05 · A4 · Laboratory data are known to understate field values by about one log unit

- **Severity:** moderate (we currently discuss lab-versus-field without a number)
- **Attack:** "Your whole dataset is batch-equilibrium laboratory data, and the paper treats that as a limitation without quantifying it. Independent work finds field Kd about one log unit higher than laboratory Kd for every PFAS examined. Your intervals are therefore optimistic for field use by roughly that amount."
- **Where:** `manuscript_v2/discussion_draft.md` §4.4 ("Laboratory and field values are known to differ, with laboratory determinations generally lower")
- **Can the current evidence block it:** no — the manuscript asserts the direction without a source or a magnitude
- **Fix options:** (a) cite the ANOVA comparison and state the ~1 log-unit offset; (b) keep the general wording and add the magnitude as a parenthetical
- **Recommended:** (a)
- **Class:** F1

## HR-D06 · A4/B9 · The soil variance component may not be homogeneous across compound classes

- **Severity:** major (the model assumes a common soil-level variance; the literature suggests it varies)
- **Attack:** "Your random-effects model assumes the soil-level variance is the same for every compound. Independent measurements of the same PFAS across ten soils report spreads of 1.5-2 log units for zwitterionic compounds. If the soil variance is class-dependent, a single soil component is misspecified and the 72/5/15/8 partition is an artefact of that assumption."
- **Where:** `manuscript_v2/methods_draft.md` §2.3; `manuscript_v2/results_draft.md` §3.1
- **Can the current evidence block it:** no
- **Fix options:** (a) fit class-specific soil variance components (or a compound-level random slope on log organic carbon) and report whether the study share moves; (b) report the model as an approximation and note the homogeneity assumption explicitly
- **Recommended:** (a) — it is cheap, and it is the single most likely statistical objection to the headline partition
- **Class:** F2

## HR-D07 · A1 · "The main source" overstates a 14.7% share

- **Severity:** moderate
- **Attack:** "You call the between-laboratory component 'the main source' of the irreducible error, but compound identity explains 72.3% — five times more. The between-laboratory term is the largest *irreducible* term, not the main term."
- **Where:** `manuscript_v2/conclusion_abstract.md` (Conclusions: "a substantial part of the error of any structure-based PFAS sorption model is a property of the published measurements"); `manuscript_v2/discussion_draft.md` §4.1; `manuscript_v2/highlights.md` bullet 1
- **Can the current evidence block it:** partly — "substantial part" is defensible, "main" is not
- **Fix options:** (a) replace "main" with "largest irreducible component"; (b) keep the wording and drop it from the abstract
- **Recommended:** (a)
- **Class:** F3

## HR-D08 · A1 · "Accuracy ceiling" is an interpretation, not a measurement

- **Severity:** moderate
- **Attack:** "Your title says the between-laboratory heterogeneity 'sets the accuracy ceiling'. Nothing in the analysis estimates a ceiling; you show a variance partition and a three-step validation ladder. A reader could equally conclude that the ceiling is the model, the descriptors or the soil covariates."
- **Where:** `manuscript_v2/title.md`; `manuscript_v2/results_draft.md` §3.2 ("The convergence is therefore not a coincidence of algorithm choice but an expression of the information content of the data")
- **Can the current evidence block it:** partly — the ladder is consistent with the interpretation, but "sets" and "ceiling" assert causation
- **Fix options:** (a) soften to "limits the accuracy achievable from the published data"; (b) keep the title and add an explicit statement that the ceiling is an inference, with the counterfactual that a larger dataset would not remove it
- **Recommended:** (a) plus the explicit inference statement
- **Class:** F3

## HR-D09 · A1 · "Usable for ranking" is asserted, not demonstrated

- **Severity:** moderate
- **Attack:** "You recommend the model for ranking rather than absolute values because laboratory offsets cancel in a comparison. You did not test that: a per-laboratory offset does not cancel between compounds measured in different laboratories, and the ranking error implied by your own intervals (0.80 log units) is larger than the between-compound differences you want to rank."
- **Where:** `manuscript_v2/discussion_draft.md` §4.2 ("The most defensible use of a structure-based Kd model is comparative rather than absolute")
- **Can the current evidence block it:** no
- **Fix options:** (a) demonstrate it: within the leave-one-study-out predictions, compare the rank correlation between predicted and observed log Kd for compounds measured in the same study against compounds measured in different studies; (b) withdraw the recommendation and state only that the intervals are too wide for absolute use
- **Recommended:** (a) if the check supports it, otherwise (b)
- **Class:** F2 (with F3 fallback)

---

## Cross-references

- The Koc-related finding (HR-01, dimension B7) is owned by the statistical audit; the domain review did not re-test it independently.
- The negative-control finding (dimension B8) determines whether §3.5 survives as a mechanistic claim; it is audited separately.
