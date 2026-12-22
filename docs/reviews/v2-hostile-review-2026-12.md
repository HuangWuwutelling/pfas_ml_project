# Hostile review — PFAS soil sorption (v2 manuscript)

**Date:** 2026-12-20 → 2026-12-21 · **Scope:** `manuscript_v2/` + 40 supporting artefacts + 13 new audit scripts
**Manuscript tag:** `v2-pre-review` (commit 716b8a1 on `main`)
**Reviewers:** one statistical/methodological pass (blind, see independence note) and one domain pass

**Companion documents**
- `docs/reviews/v2-domain-review-2026-12.md` — subject-matter review (claims, positioning, application boundaries, deliverable audit)
- `docs/reviews/v2-statistical-review-2026-12.md` — statistical and methodological review, with the recomputation behind every number
- `data/paper/review_*.csv|json` — the audit artefacts each finding rests on

---

## 1. Independence note

The statistical review was meant to be produced by an independent subagent with a
fresh context, blind to the authors' intent. Two dispatch attempts were killed by
an account-level API quota error (429), so the review was executed by the session
that wrote the manuscript, under the discipline set out in the review spec: only
the manuscript, the committed artefacts and the analysis scripts were used as
evidence, and no author notes were consulted while forming the statistical
judgements. **Independence was therefore not achieved.** The counterweight is that
every quantitative claim below was recomputed from the committed data through an
independent code path, and each is reproducible from the audit scripts in this
repository.

---

## 2. Executive summary

**The paper's spine survives. Two supporting claims do not, and several statements need rewording.**

| | Result |
|---|---|
| **Survives** | The variance partition (compound 72.3 %, soil 5.0 %, **study 14.7 %**, residual 8.0 %; between-laboratory SD 0.44 log units, 95 % CI 0.35–0.65) is robust to the compound–study confounding check, and the laboratory effect is independently reproduced by a leave-one-laboratory-out prediction experiment (0.082 versus 0.104). |
| **Survives** | The leakage ladder (0.870 random split → 0.739 unseen compound → 0.652 unseen laboratory) is not inflated by small folds, and the literature check confirms that no study has partitioned PFAS sorption variance at the laboratory level. |
| **Lost** | §3.6, "organic-carbon normalisation does not transfer to PFAS". The 1.88 log-unit gap is the identity *K*<sub>d</sub> = *K*<sub>oc</sub>·f<sub>oc</sub> evaluated on this soil set (mean \|log f<sub>oc</sub>\| = 1.8817 as well; the identity holds in 1,227 of 1,227 rows of the **source compilation**). The PFNA "inversion" is algebraically guaranteed. |
| **Lost** | The negative control. A feature-count-matched control of 32 signal-free columns reproduces the electrostatic arm's ionizable-group *R*² (0.6231 versus 0.6225, baseline 0.6524), so the penalty is a feature-count artefact, not evidence that electrostatic geometry is harmful. |
| **Needs rewording** | "main source" (it is the second-largest term), "accuracy ceiling" (an inference, not a measurement), mean-based class statistics (medians are ≈ 0), the conformal half-width (compound-transfer only), the soil-key justification, the seven duplicate measurements, and the provenance-rule check. |

**Stop criterion (spec §7).** The criterion required *both* that the Koc claim be definitional *and* that the variance decomposition be occupied. The first holds, the second does not — the literature check found no prior study-level variance decomposition of PFAS sorption. **The review therefore continues rather than stopping.**

---

## 3. Finding table

<!-- AUDIT-TABLE-START -->
| id | dim | severity | finding | class | status |
|---|---|---|---|---|---|
| HR-01 | B7 | fatal | The 1.88 log-unit gap between log Kd and log Koc is the identity Kd = Koc x foc (mean /log foc/ = 1.8817 as well; gap 0.0000; the reported Koc equals the def... | F1 | fixed |
| HR-S06 | B12 | fatal | The negative control does not survive a feature-count-matched control: an arm of 32 signal-free (permuted) columns gives ionizable-group R2 = 0.6231, indisti... | F3 | decided |
| HR-D01 | A6 | major | The priority list contains 178 entries that duplicate already-characterised PFAS (fingerprint similarity 1.000), 119 of them in reliability tier A; these are... | F2 | fixed |
| HR-D02 | A6 | major | The priority ranking is dominated by compounds that are not plausibly PFAS: all 100 top entries are sulfonamides containing azo, indole or dinitroaniline gro... | F2 | fixed |
| HR-D03 | A2 | major | Richards et al. re-analysed the same 1,227-row compilation with REML linear mixed models and per-soil random intercepts; their manuscript is still 'submitted... | F1 | fixed |
| HR-S01 | B9 | major | 23 of 47 compounds were measured in only one study and the median study covers three compounds, so compound and study effects are partly confounded; the pape... | F2 | fixed |
| HR-S02 | B9 | major | A single soil variance component assumes a common soil-level variance across compound classes, but the within-compound soil-level residual SD ranges from 0.1... | F2 | fixed |
| HR-S05 | B11 | major | The published 90 % conformal half-width (0.799) is calibrated on leave-one-compound-out residuals and is also used for laboratory transfer, where it covers o... | F1 | fixed |
| HR-S07 | B13 | major | The class statistics are means and are outlier-driven: for the speciation-sensitive class the median per-compound gain is -0.002 (structure-derived) and +0.0... | F1 | fixed |
| HR-S08 | B14 | major | The priority score (100 x (1 - similarity) + 25 + 15 + 20), the similarity thresholds (0.30, 0.55) and the median training soil as reference are arbitrary, a... | F2 | fixed |
| HR-S13 | B18 | major | The headline claim that between-laboratory heterogeneity sets the accuracy ceiling is an interpretation the data do not force: the data show that the laborat... | F3 | decided |
| HR-D05 | A4 | moderate | Laboratory values are known to be about one log unit below field values for every PFAS examined in an independent ANOVA comparison; the manuscript asserts th... | F1 | fixed |
| HR-D07 | A1 | moderate | 'Main source' overstates a 14.7 % share: compound identity explains 72.3 %, five times more. The between-laboratory term is the largest irreducible term, not... | F3 | decided |
| HR-D08 | A1 | moderate | 'Accuracy ceiling' asserts causation. Nothing estimates a ceiling; a reader could equally attribute the limit to the descriptors, the covariates or the compi... | F3 | decided |
| HR-D09 | A1 | moderate | 'Usable for ranking rather than absolute values' is asserted, not demonstrated: a per-laboratory offset does not cancel between compounds measured in differe... | F2 | fixed |
| HR-S03 | B9 | moderate | The compound-residualised study-mean variance is called an upper bound on the study-level variance; it also contains between-study differences in which soils... | F1 | fixed |
| HR-S04 | B10 | moderate | Some held-out studies contribute a single row, and per-study R2 from a handful of points is not interpretable; the paper does not show that the headline numb... | F1 | fixed |
| HR-S09 | B15 | moderate | The exported source sheet carries 622 empty rows (1,849 exported lines, 1,227 with metadata) and seven rows are exact duplicates of another row in (compound,... | F1 | fixed |
| HR-S10 | B15 | moderate | The composite soil key (study + sample tag) is justified in the text but the justification is absent: 54 sample tags are reused across studies, yet only 9 of... | F1 | fixed |
| HR-S11 | B16 | moderate | The provenance rule (83 rows) is a string match and must be shown not to miss rows; the alternative-rule comparison shows a broader rule yields the same 83 r... | F1 | fixed |
| HR-S12 | B17 | moderate | Folds are run in parallel threads while the paper claims byte-level determinism; the claim needs a byte-level check. | F1 | fixed |
| HR-S14 | B19 | moderate | The strongest alternative explanations are not stated in the paper: the study component may reflect which soils each laboratory sampled rather than protocol;... | F1 | fixed |
| HR-D04 | A3 | wording | The variance decomposition is not occupied in the adjacent literature: the closest 2022-2026 treatments use ANOVA contrasts (laboratory versus field), normal... | F1 | fixed |
<!-- AUDIT-TABLE-END -->

---

## 4. The two fatal findings in detail

### HR-01 · B7 · The Kd/Koc discrepancy is definitional, not a finding

- **Severity:** fatal (for the section, not for the paper)
- **Attack:** "The reported 1.88 log-unit gap between log *K*<sub>d</sub> and log *K*<sub>oc</sub> is just the identity *K*<sub>d</sub> = *K*<sub>oc</sub>·f<sub>oc</sub>. Your 'normalisation failure' section restates the average organic-carbon fraction of the data set."
- **Manuscript location:** `results_draft.md` §3.6 and its figure `data/paper/fig_v2_koc_normalisation.png`; `conclusion_abstract.md` (Results); `conclusion_draft.md` (third finding); `discussion_draft.md` §4.3 ("Third, organic-carbon normalisation …"); `cover_letter.md`. `highlights.md` carries no Koc claim (bullet 5 is the speciation bullet) and needs no change.
- **Audit result:** `data/paper/review_koc_circularity.json` — mean \|log *K*<sub>d</sub> − log *K*<sub>oc</sub>\| = 1.8817 log units; mean \|log f<sub>oc</sub>\| = 1.8817 log units; identity gap 0.0000; the reported *K*<sub>oc</sub> equals log *K*<sub>d</sub> − log f<sub>oc</sub> for 1,227 of 1,227 rows (100.0 %, also 100.0 % excluding the 83 *K*<sub>oc</sub>-derived rows), maximum \|Δ\| 8.9 × 10<sup>-16</sup> log units.
- **Where the circularity comes from:** the identity is already present in the **source compilation**. In `data/paper/Final_data.csv` the column `log Koc ([-])` equals `log Kd ([-])` − log10 of that file's own `foc` column to 8.9 × 10<sup>-16</sup> log units over all 1,227 filled rows, and the compilation's linear columns satisfy *K*<sub>d</sub> = *K*<sub>oc</sub>·f<sub>oc</sub> to 1.1 × 10<sup>-15</sup> in relative terms. The audit records this in `review_koc_circularity.json` (`identity_holds_in_source_compilation`, `source_max_abs_deviation`, `source_n_rows_checked`).
- **Why the PFNA contrast cannot be saved:** within the 33 PFNA rows r(log *K*<sub>d</sub>, log f<sub>oc</sub>) = 0.851, so subtracting log f<sub>oc</sub> cancels exactly the variation that carries the *r* = 0.83 correlation with organic carbon and leaves r(log *K*<sub>d</sub>, log *K*<sub>oc</sub>) = 0.110 by construction.
- **Fix options:** (a) replace §3.6 with the verifiable statement and drop its figure; (b) reframe as an internal-consistency caveat — circular, because the compilation contains no second independent *K*<sub>oc</sub> to compare against (for the 1,144 rows whose *K*<sub>d</sub> is primary, the *K*<sub>oc</sub> column is derived from it; for the 83 *K*<sub>oc</sub>-derived rows the reverse holds; either way only one independent quantity exists per row); (c) keep the PFNA inversion only — untenable for the same reason.
- **Replacement text (verifiable, non-circular):** "the compilation's *K*<sub>oc</sub> column is computed from its own *K*<sub>d</sub> and soil-organic-carbon columns (*K*<sub>d</sub> = *K*<sub>oc</sub>·f<sub>oc</sub>) and therefore carries no information independent of them; any comparison between log *K*<sub>d</sub> and log *K*<sub>oc</sub> in these data is an identity and cannot support an argument for or against organic-carbon normalisation of PFAS sorption." The section's surviving observation — that organic carbon is nonetheless the strongest soil predictor in the model — belongs with the feature-importance discussion and is untouched by the identity.
- **Status:** open

### HR-S06 · B12 · The negative control is a feature-count artefact

- **Severity:** fatal (for the mechanism claim)
- **Attack:** "Arm 2 adds 32 features to a 234-feature baseline and comes out worse. Maybe more features is simply worse here, and you have turned that into a claim about electrostatics."
- **Manuscript location:** `results_draft.md` §3.5 ("adding static three-dimensional and electrostatic descriptors lowered the pooled *R*² … from 0.652 to 0.623"; "the reason for the failure of the static three-dimensional arm is visible in the compounds it damages"); `highlights.md` bullet 5; `conclusion_abstract.md` (Results); `conclusion_draft.md` (second finding).
- **Audit result:** `data/paper/review_feature_count_control.csv` — baseline 234 features, ionizable group *R*² 0.6524; electrostatic arm 266 features, 0.6225; **control arm of 32 signal-free (value-permuted) columns, 266 features, 0.6231**; duplicate-of-top-32 arm, 0.6498 (reproduces the baseline, as it must). The penalty is reproduced exactly by columns carrying no information at all.
- **What survives:** the asymmetry that feature count cannot explain in one direction. The pKa arm adds only **nine** features and *improves* the same group to 0.686. So the informative ingredient is pH-dependent speciation, not geometry.
- **Fix options:** (a) downgrade to "adding 32 descriptors of either kind costs about 0.03 *R*² in this group, so the electrostatic arm shows no gain over the baseline, while the nine pKa-based features improve it"; (b) keep the stronger wording — not supported.
- **Status:** open

---

## 5. Repair routing

| Class | Count | Content | Owner |
|---|---:|---|---|
| **F1** mechanical | 8 | Koc removal (9 edit points across 6 files), Richards et al. differentiation, closest-approach naming, the laboratory-versus-field offset, conformal-interval labelling, median-based class statistics, duplicate-measurement disclosure, soil-key justification, provenance-rule statement, determinism statement, held-out-study-size stratification | implemented directly, then re-run the ledger, the number checker and the full test suite |
| **F2** new analyses | 6 | class-specific soil variance components; sensitivity fit on the 24 multi-study compounds; priority-list de-duplication and score restructure; ranking-validity check; reference-soil sensitivity; feature-count-matched controls (done) | new scripts, each with a test and a ledger entry |
| **F3** user decisions | 6 | the replacement text for the removed §3.6; "main source" wording; the "accuracy ceiling" wording and title; the downgraded §3.5 wording; how to restructure the priority score; how explicitly to state the counterfactual | delivered as one batch decision list |

---

## 6. What the review does not question

- The variance partition itself, its REML implementation (validated on synthetic data with known variance components), the profile-likelihood intervals, or the numerical values: all recomputed and confirmed.
- The leave-one-laboratory-out protocol's basic fairness: the held-out-study-size stratification shows the headline value is unchanged when the smallest folds are excluded.
- The provenance rule: a deliberately broader rule yields the same 83 rows, with no borderline row missed.
- The dataset's row alignment and the composite soil key: 448 composite soils is correct (54 sample tags are reused across studies, but only 9 of them are genuinely the same soil, covering 4.0 % of the rows).
