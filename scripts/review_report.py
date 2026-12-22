#!/usr/bin/env python3
"""
review_report.py
================
Build the consolidated hostile-review report and its tracking table.

`FINDINGS` below is the single source of truth for the review. This script
writes it to `docs/reviews/v2-hostile-review-2026-12.csv` and renders the
summary table into `docs/reviews/v2-hostile-review-2026-12.md` between the
markers <!-- AUDIT-TABLE-START --> and <!-- AUDIT-TABLE-END -->.

Severity: fatal | major | moderate | wording
Class:    F1 (mechanical) | F2 (new analysis) | F3 (user decision)
Status:   open | fixed | decided | closed

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/review_report.py
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import PROJECT_ROOT  # noqa: E402

REVIEW_DIR = os.path.join(PROJECT_ROOT, "docs", "reviews")
CSV_PATH = os.path.join(REVIEW_DIR, "v2-hostile-review-2026-12.csv")
MD_PATH = os.path.join(REVIEW_DIR, "v2-hostile-review-2026-12.md")
START = "<!-- AUDIT-TABLE-START -->"
END = "<!-- AUDIT-TABLE-END -->"
SEVERITY_ORDER = ["fatal", "major", "moderate", "wording"]
SEVERITIES = set(SEVERITY_ORDER)
CLASSES = {"F1", "F2", "F3"}
COLUMNS = ["id", "dimension", "severity", "finding", "where", "can_block",
           "options", "recommendation", "class", "status"]

FINDINGS = [
    # ---------------- B7: the Koc claim ---------------------------------
    ("HR-01", "B7", "fatal",
     "The 1.88 log-unit gap between log Kd and log Koc is the identity Kd = Koc x foc "
     "(mean |log foc| = 1.8817 as well; gap 0.0000; the reported Koc equals the "
     "definitional Koc in 1,227 of 1,227 rows, in the source compilation itself). "
     "The PFNA 'inversion' is likewise algebraic (r(log Kd, log foc) = 0.851 for PFNA).",
     "results_draft.md 3.6; conclusion_abstract.md (Results); conclusion_draft.md "
     "(third finding); discussion_draft.md 4.3 ('Third, organic-carbon normalisation'); "
     "cover_letter.md; scripts/paper_20_number_ledger.py; scripts/gen_v2_figures.py; "
     "tests/test_number_ledger.py; tests/test_v2_figures.py",
     "no",
     "(a) delete the section and replace it with the single verifiable statement that "
     "the compilation's Koc column is computed from its own Kd and organic carbon; "
     "(b) reframe as an internal-consistency caveat (circular - no independent Koc exists); "
     "(c) keep the PFNA inversion only (untenable - guaranteed by the identity)",
     "(a) delete, and replace with the verifiable statement", "F1", "open"),
    # ---------------- A6: deliverable ------------------------------------
    ("HR-D01", "A6", "major",
     "The priority list contains 178 entries that duplicate already-characterised PFAS "
     "(fingerprint similarity 1.000), 119 of them in reliability tier A; these are not "
     "candidates for future measurement.",
     "data/paper/priority_list_11k.csv; results_draft.md 3.8",
     "no",
     "(a) drop the 178 duplicates (list becomes 10,793; tier A 882); "
     "(b) keep them with an 'already characterised' flag",
     "(a) drop them", "F2", "open"),
    ("HR-D02", "A6", "major",
     "The priority ranking is dominated by compounds that are not plausibly PFAS: all "
     "100 top entries are sulfonamides containing azo, indole or dinitroaniline groups "
     "(dye and pesticide intermediates in PFASMASTER), and only 40 % of the top 20 carry a "
     "perfluoroalkyl chain. The score rewards structural distance, which these maximise.",
     "methods_draft.md 2.7; results_draft.md 3.8; data/paper/priority_list_11k.csv",
     "no",
     "(a) add a PFAS-likeness term (perfluoroalkyl chain length) to the score; "
     "(b) publish two columns - information gain and environmental relevance - instead of "
     "one combined score; (c) restrict the list to compounds with a perfluoroalkyl chain",
     "(b) two transparent columns", "F2", "open"),
    # ---------------- A2/A3: positioning ---------------------------------
    ("HR-D03", "A2", "major",
     "Richards et al. re-analysed the same 1,227-row compilation with REML linear mixed "
     "models and per-soil random intercepts; their manuscript is still 'submitted to ES&T'. "
     "The differentiation is not stated in the text.",
     "methods_draft.md 2.3; discussion_draft.md 4.5",
     "partly",
     "(a) state the difference explicitly (laboratory random effect, predictive rather "
     "than mechanistic objective, full compilation, leave-one-laboratory-out validation); "
     "(b) cite their exclusion of back-calculated Kd as a precedent for our provenance "
     "sensitivity analysis",
     "(a) and (b)", "F1", "open"),
    ("HR-D04", "A3", "wording",
     "The variance decomposition is not occupied in the adjacent literature: the closest "
     "2022-2026 treatments use ANOVA contrasts (laboratory versus field), normal mixture "
     "models, or standard deviations across ten soils - none partitions the variance into "
     "compound, soil and originating-study components.",
     "introduction_draft.md (novelty statement); discussion_draft.md 4.5",
     "yes",
     "(a) name the three closest approaches and state what they do not do",
     "(a) state it explicitly", "F1", "open"),
    ("HR-D05", "A4", "moderate",
     "Laboratory values are known to be about one log unit below field values for every "
     "PFAS examined in an independent ANOVA comparison; the manuscript asserts the "
     "direction without a source or a magnitude.",
     "discussion_draft.md 4.4",
     "no",
     "(a) cite the comparison and state the ~1 log-unit offset",
     "(a) cite and quantify", "F1", "open"),
    # ---------------- A1: claim strength ---------------------------------
    ("HR-D07", "A1", "moderate",
     "'Main source' overstates a 14.7 % share: compound identity explains 72.3 %, five "
     "times more. The between-laboratory term is the largest irreducible term, not the "
     "main term.",
     "conclusion_abstract.md (Conclusions); discussion_draft.md 4.1; highlights.md",
     "partly",
     "(a) replace 'main' with 'largest irreducible component'; (b) drop it from the abstract",
     "(a) reword", "F3", "open"),
    ("HR-D08", "A1", "moderate",
     "'Accuracy ceiling' asserts causation. Nothing estimates a ceiling; a reader could "
     "equally attribute the limit to the descriptors, the covariates or the compilation.",
     "title.md; results_draft.md 3.2; highlights.md",
     "partly",
     "(a) soften to 'limits the accuracy achievable from the published data'; (b) add an "
     "explicit statement that this is an inference, with the counterfactual",
     "(a) plus the inference statement", "F3", "open"),
    ("HR-D09", "A1", "moderate",
     "'Usable for ranking rather than absolute values' is asserted, not demonstrated: a "
     "per-laboratory offset does not cancel between compounds measured in different "
     "laboratories.",
     "discussion_draft.md 4.2",
     "no",
     "(a) test it - compare rank agreement for compounds measured within one study "
     "against compounds measured in different studies; (b) withdraw the recommendation",
     "(a) if supported, otherwise (b)", "F2", "open"),
    # ---------------- B9: variance model ---------------------------------
    ("HR-S01", "B9", "major",
     "23 of 47 compounds were measured in only one study and the median study covers "
     "three compounds, so compound and study effects are partly confounded; the paper "
     "reports no sensitivity analysis for this.",
     "methods_draft.md 2.3; results_draft.md 3.1",
     "yes",
     "(a) add the sensitivity fit on the 24 multi-study compounds (1,068 rows, 43 studies, "
     "416 soils): compound 72.1 %, soil 4.7 %, study 15.9 %, residual 7.4 % - the study "
     "share is a slight under-estimate, so the confounding does not inflate the compound "
     "share; (b) add the caveat",
     "(a) add the fit and (b) the caveat", "F2", "open"),
    ("HR-S02", "B9", "major",
     "A single soil variance component assumes a common soil-level variance across "
     "compound classes, but the within-compound soil-level residual SD ranges from 0.17 "
     "(PFECA) to 0.70 (cationic), and is 0.240 for the main series against 0.298 for the "
     "ionizable group.",
     "methods_draft.md 2.3; results_draft.md 3.1",
     "no",
     "(a) fit class-specific soil variance components (or a compound-level random slope on "
     "log organic carbon) and report whether the study share moves; (b) state the "
     "homogeneity assumption explicitly",
     "(a) and (b)", "F2", "open"),
    ("HR-S03", "B9", "moderate",
     "The compound-residualised study-mean variance is called an upper bound on the "
     "study-level variance; it also contains between-study differences in which soils each "
     "laboratory sampled.",
     "methods_draft.md 2.3",
     "yes",
     "(a) reword to 'an upper bound on the unlearnable between-study variance'",
     "(a) reword", "F1", "open"),
    # ---------------- B10: protocol fairness ------------------------------
    ("HR-S04", "B10", "moderate",
     "Some held-out studies contribute a single row, and per-study R2 from a handful of "
     "points is not interpretable; the paper does not show that the headline number is "
     "unaffected.",
     "results_draft.md 3.3; supplementary_information.md Table S5",
     "yes",
     "(a) add the stratification: held-out studies with 1-3 rows (9 studies, 11 rows) give "
     "pooled R2 = 0.388, 4-15 rows (21 studies, 165 rows) 0.661, >=16 rows (17 studies, "
     "1,051 rows) 0.647; excluding the smallest leaves 0.652, so the headline is not "
     "inflated by the small folds; (b) state the n < 5 caveat for per-study R2",
     "(a) and (b)", "F1", "open"),
    # ---------------- B11: conformal calibration --------------------------
    ("HR-S05", "B11", "major",
     "The published 90 % conformal half-width (0.799) is calibrated on "
     "leave-one-compound-out residuals and is also used for laboratory transfer, where it "
     "covers only 85.2 % of the leave-one-study-out residuals; laboratory transfer needs "
     "0.889.",
     "methods_draft.md 2.4; results_draft.md 3.8; data_availability.md",
     "yes",
     "(a) label the published half-width as compound-transfer (which is what the "
     "11,000-compound list needs) and report the laboratory-transfer half-width 0.89",
     "(a) label and add the second value", "F1", "open"),
    # ---------------- B12: the negative control ---------------------------
    ("HR-S06", "B12", "fatal",
     "The negative control does not survive a feature-count-matched control: an arm of 32 "
     "signal-free (permuted) columns gives ionizable-group R2 = 0.6231, indistinguishable "
     "from the electrostatic arm's 0.6225, against a baseline of 0.6524; a duplicate-of-top-32 "
     "arm reproduces the baseline (0.6498). The penalty is a feature-count artefact, not "
     "evidence that electrostatic geometry is harmful.",
     "results_draft.md 3.5; highlights.md bullet 5; conclusion_abstract.md (Results); "
     "conclusion_draft.md (second finding)",
     "no",
     "(a) downgrade the claim to 'adding 32 descriptors of either kind costs about 0.03 "
     "R2 in this group, so the electrostatic arm shows no gain over the baseline'; "
     "(b) keep the stronger wording (not supported)",
     "(a) downgrade, and note the asymmetry that survives: the pKa arm adds only nine "
     "features and improves the same group to 0.686, so feature count cannot explain "
     "both results", "F3", "open"),
    # ---------------- B13: class stratification ---------------------------
    ("HR-S07", "B13", "major",
     "The class statistics are means and are outlier-driven: for the speciation-sensitive "
     "class the median per-compound gain is -0.002 (structure-derived) and +0.042 (pKa), "
     "against means of -0.248 and -0.006; for the unambiguous class the medians are "
     "+0.010 and +0.007 against means of +0.554 and +0.451.",
     "results_draft.md 3.5",
     "no",
     "(a) quote the medians and drop 'actively harmful'; (b) keep the means",
     "(a) quote the medians", "F1", "open"),
    # ---------------- B14: priority list ----------------------------------
    ("HR-S08", "B14", "major",
     "The priority score (100 x (1 - similarity) + 25 + 15 + 20), the similarity "
     "thresholds (0.30, 0.55) and the median training soil as reference are arbitrary, "
     "and the reference-soil sensitivity has not been reported.",
     "methods_draft.md 2.7; results_draft.md 3.8",
     "no",
     "(a) report the reference-soil sensitivity and justify the thresholds; "
     "(b) justify the weights",
     "(a) report the sensitivity and justify", "F2", "open"),
    # ---------------- B15/B16/B17: integrity -----------------------------
    ("HR-S09", "B15", "moderate",
     "The exported source sheet carries 622 empty rows (1,849 exported lines, 1,227 with "
     "metadata) and seven rows are exact duplicates of another row in (compound, sample "
     "tag, pH, log Kd); the duplicates are legitimate repeat measurements but are not "
     "disclosed.",
     "methods_draft.md 2.1.1; data_availability.md",
     "yes",
     "(a) disclose the duplicates and state that all values were retained as independent "
     "measurements; (b) keep '1,849' out of the manuscript",
     "(a) disclose", "F1", "open"),
    ("HR-S10", "B15", "moderate",
     "The composite soil key (study + sample tag) is justified in the text but the "
     "justification is absent: 54 sample tags are reused across studies, yet only 9 of "
     "them have identical pH and organic carbon (49 rows, 4.0 % of the data).",
     "methods_draft.md 2.1.1",
     "yes",
     "(a) add the one-sentence justification and the 448 count",
     "(a) add it", "F1", "open"),
    ("HR-S11", "B16", "moderate",
     "The provenance rule (83 rows) is a string match and must be shown not to miss "
     "rows; the alternative-rule comparison shows a broader rule yields the same 83 rows "
     "and no row mentions Koc without being classified as derived.",
     "methods_draft.md 2.6; results_draft.md 3.7",
     "yes",
     "(a) state the check and its result in the methods",
     "(a) state it", "F1", "open"),
    ("HR-S12", "B17", "moderate",
     "Folds are run in parallel threads while the paper claims byte-level determinism; the "
     "claim needs a byte-level check.",
     "methods_draft.md 2.8",
     "yes",
     "(a) add the re-run and SHA-256 comparison to the reproducibility section",
     "(a) add it", "F1", "open"),
    # ---------------- B18/B19: the claim and its alternatives --------------
    ("HR-S13", "B18", "major",
     "The headline claim that between-laboratory heterogeneity sets the accuracy ceiling "
     "is an interpretation the data do not force: the data show that the laboratory "
     "component is unlearnable, that predictions for unseen laboratories degrade by 0.09 "
     "R2 relative to compound extrapolation, and that per-laboratory offsets reach 1.0 log "
     "unit; they do not exclude a larger, more balanced compilation or differences in which "
     "soils each laboratory sampled.",
     "title.md; results_draft.md 3.2; discussion_draft.md 4.1; highlights.md",
     "partly",
     "(a) soften to 'limits the accuracy achievable from the published measurements' and "
     "flag the inference; (b) keep the title as it is",
     "(a) soften and flag", "F3", "open"),
    ("HR-S14", "B19", "moderate",
     "The strongest alternative explanations are not stated in the paper: the study "
     "component may reflect which soils each laboratory sampled rather than protocol; the "
     "second step of the ladder also removes compounds the laboratory was the only source "
     "for; and the negative control carries no information about electrostatics.",
     "results_draft.md 3.1-3.3; discussion_draft.md",
     "partly",
     "(a) add a short paragraph stating the alternatives and how each was tested",
     "(a) add it", "F1", "open"),
]


# Status after the repair wave of 2026-12-22: every F1 item was applied
# mechanically, every F2 item was implemented as a script, and the four F3
# items were decided by the author (title softened, share reworded, negative
# control kept in the conservative wording, the note on the compilation's Koc
# column added).
STATUS_AFTER_REPAIR = {
    "HR-01": "fixed", "HR-D01": "fixed", "HR-D02": "fixed", "HR-D03": "fixed",
    "HR-D04": "fixed", "HR-D05": "fixed", "HR-D06": "fixed", "HR-D07": "decided",
    "HR-D08": "decided", "HR-D09": "fixed", "HR-S01": "fixed", "HR-S02": "fixed",
    "HR-S03": "fixed", "HR-S04": "fixed", "HR-S05": "fixed", "HR-S06": "decided",
    "HR-S07": "fixed", "HR-S08": "fixed", "HR-S09": "fixed", "HR-S10": "fixed",
    "HR-S11": "fixed", "HR-S12": "fixed", "HR-S13": "decided", "HR-S14": "fixed",
}


def write_csv(rows):
    os.makedirs(REVIEW_DIR, exist_ok=True)
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for r in rows:
            r = list(r)
            r[COLUMNS.index("status")] = STATUS_AFTER_REPAIR.get(r[0], r[COLUMNS.index("status")])
            writer.writerow(r)


def read_rows():
    with open(CSV_PATH, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def validate(rows):
    problems = []
    seen = set()
    for r in rows:
        if r["id"] in seen:
            problems.append(f"duplicate id {r['id']}")
        seen.add(r["id"])
        if r["severity"] not in SEVERITIES:
            problems.append(f"{r['id']}: bad severity {r['severity']!r}")
        if r["class"] not in CLASSES:
            problems.append(f"{r['id']}: bad class {r['class']!r}")
        for field in ("dimension", "finding", "where", "options", "recommendation"):
            if not r.get(field, "").strip():
                problems.append(f"{r['id']}: empty field {field}")
    return problems


def render_table(rows):
    ordered = sorted(rows, key=lambda x: (SEVERITY_ORDER.index(x["severity"]), x["id"]))
    lines = ["| id | dim | severity | finding | class | status |",
             "|---|---|---|---|---|---|"]
    for r in ordered:
        finding = r["finding"].replace("|", "/")
        if len(finding) > 160:
            finding = finding[:157] + "..."
        lines.append(f"| {r['id']} | {r['dimension']} | {r['severity']} | {finding} | "
                     f"{r['class']} | {r['status']} |")
    return "\n".join(lines)


def main():
    write_csv(FINDINGS)
    rows = read_rows()
    problems = validate(rows)
    if problems:
        print("[FAIL] tracker problems:")
        for p in problems:
            print("   ", p)
        return 1
    if not os.path.exists(MD_PATH):
        print(f"[FAIL] missing report {MD_PATH}")
        return 1
    text = open(MD_PATH, encoding="utf-8").read()
    if START not in text or END not in text:
        print("[FAIL] the report is missing the audit-table markers")
        return 1
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    with open(MD_PATH, "w", encoding="utf-8") as fh:
        fh.write(head + START + "\n" + render_table(rows) + "\n" + END + tail)
    n_fatal = sum(1 for r in rows if r["severity"] == "fatal")
    n_major = sum(1 for r in rows if r["severity"] == "major")
    n_f1 = sum(1 for r in rows if r["class"] == "F1")
    n_f2 = sum(1 for r in rows if r["class"] == "F2")
    n_f3 = sum(1 for r in rows if r["class"] == "F3")
    print(f"[OK] {len(rows)} findings: {n_fatal} fatal, {n_major} major | "
          f"F1 {n_f1}, F2 {n_f2}, F3 {n_f3}")
    print(f"[DONE] {CSV_PATH}")
    print(f"[DONE] {MD_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
