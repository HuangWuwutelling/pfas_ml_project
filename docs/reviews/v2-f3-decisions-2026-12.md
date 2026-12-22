# F3 decision list — PFAS soil sorption (v2 manuscript)

**Date:** 2026-12-22 · **For:** the author · **Status:** awaiting decisions
Each item states the question, the options with the exact text that would be applied, my
recommendation and the reason, and what it touches. Nothing in this list has been applied;
the manuscript currently carries the conservative version of every item.

---

## F3-1 · How strongly should the paper claim that the laboratory component sets the accuracy ceiling?

**Background.** The title asserts a causal claim — that between-laboratory heterogeneity *sets* the
accuracy ceiling of machine-learned PFAS sorption. The blind review (dimension B18) noted that the
analyses establish that the laboratory component is *not learnable* from molecular or soil features
and that it is large, but that they do not uniquely attribute the limit to it: a larger, more
balanced compilation could reduce the laboratory share, and part of that component may reflect
which soils each laboratory sampled. The results section now states these two alternative readings
explicitly, so the title is the only remaining place where the claim is asserted without a hedge.

**Options**

- **(a)** Keep the title unchanged — *Inter-laboratory heterogeneity sets the accuracy ceiling of
  machine-learned PFAS soil sorption* — on the grounds that the results section carries the hedge.
- **(b)** Soften to ***Inter-laboratory heterogeneity limits the accuracy achievable from published
  PFAS sorption data*** (recommended).
- **(c)** Neutral title: ***A variance decomposition of published PFAS soil sorption measurements:
  where the uncertainty actually lives***.

**Recommendation: (b).** It keeps the claim that makes the paper interesting — that the data limit
the model, not the model limiting itself — while matching the hedge the results already carry. Option
(c) gives up the strongest single sentence in the paper for no scientific gain.

**Touches:** title, the first sentence of the abstract, highlights bullet 2, the cover letter title.

---

## F3-2 · How should the 14.7 % share be described?

**Background.** Compound identity explains 72.3 % of the variance and the originating study 14.7 %.
The study component is therefore the *largest irreducible* term but not the largest term, and
"main source" would misdescribe it. The abstract and discussion currently say "a substantial part
of the error", which is accurate but does not make the distinction the paper's own logic depends on.

**Options**

- **(a)** Use "the largest irreducible component" in the abstract's conclusions, the discussion and
  highlights bullet 1 (recommended).
- **(b)** Keep "a substantial part of the error" throughout.

**Recommendation: (a).** The distinction between "the largest term" and "the largest term that no
model can reach" is exactly what the paper is about, and it is the honest formulation.

**Touches:** abstract (Conclusions), discussion §4.1, highlights bullet 1.

---

## F3-3 · How should the neutralised negative control be worded?

**Background.** The claim that static three-dimensional and electrostatic descriptors *degrade*
prediction for ionizable PFAS was refuted by the feature-count-matched control: a control arm of 32
signal-free columns reproduces the electrostatic arm's ionizable-group *R*² (0.623 against 0.623,
baseline 0.652), while a duplicate control reproduces the baseline (0.650). The manuscript now says
the electrostatic arm "shows no gain over the baseline" and that the apparent penalty is a
feature-count effect, and highlights the asymmetry that survives — the pKa arm adds only nine columns
and improves the same group to 0.686.

**Options**

- **(a)** Keep the current wording: "no gain", with the null control and the pKa asymmetry
  (recommended).
- **(b)** Even more conservative: report only that the electrostatic arm "did not improve the
  ionizable group", without the null-control comparison in the main text (the control moves to the
  supplementary information).
- **(c)** Restore the original wording — *not available*: it is contradicted by the audit.

**Recommendation: (a).** The null control is the evidence that makes the statement safe, and it is
more informative than the original claim. Moving it to the SI would weaken the paragraph without
making it more correct.

**Touches:** results §3.5, highlights bullet 5, abstract (Results), conclusions.

---

## F3-4 · Should a note on the compilation's *K*<sub>oc</sub> column be added back?

**Background.** The section on organic-carbon normalisation has been removed because the headline
number was the identity *K*<sub>d</sub> = *K*<sub>oc</sub>·f<sub>oc</sub> evaluated on this soil set
(mean \|log f<sub>oc</sub>\| = 1.8817 as well). Removing it entirely leaves readers unaware that the
compilation's *K*<sub>oc</sub> column is *derived from* its own *K*<sub>d</sub> and organic-carbon
values and therefore cannot be used to test anything about normalisation.

**Options**

- **(a)** Leave it out — the manuscript does not use *K*<sub>oc</sub> at all, so nothing depends on it
  (recommended if brevity is the priority).
- **(b)** Add a short subsection of three or four sentences, for example under §3.6: *"A note on the
  compilation's* K*<sub>oc</sub> *column. The compilation derives its* K*<sub>oc</sub> *values from the
  same rows' measured* K*<sub>d</sub> *and organic-carbon values; the two columns therefore satisfy*
  K*<sub>d</sub> = *K*<sub>oc</sub>·f<sub>oc</sub> *in every row, and no comparison between log*
  K*<sub>d</sub> *and log* K*<sub>oc</sub> *in these data can bear on the normalisation question."*
- **(c)** Add it only to the supplementary information.

**Recommendation: (b).** It costs one short paragraph, it prevents a reader from making the same
mistake, and it demonstrates that the compilation's internal structure was audited — a reviewer who
runs the same check finds it already addressed. If you prefer a leaner results section, (c) is a
reasonable compromise.

**Touches:** results (new subsection), possibly the supplementary information.

---

## F3-5 · How should the experimental priority list be published?

**Background.** The first version of the list was ranked by a single score that rewarded structural
distance from the characterised set, which put dye and pesticide intermediates at the top. The list now
publishes two components — information gain and environmental relevance, the latter built on the
compound's fluorine-to-carbon ratio — and the top of the list consists of perfluoroalkyl
sulfonamides and morpholines, which are plausible PFAS. The 178 entries that duplicate an
already-characterised PFAS have been removed. The remaining question is whether the released list
should also be restricted further.

**Options**

- **(a)** Publish the full 10,793-compound list with both components as columns (recommended).
- **(b)** Publish the full list *and* a second, restricted list containing only compounds with a
  fluorine-to-carbon ratio above a stated threshold.
- **(c)** Publish only the restricted list.

**Recommendation: (a).** The two-component structure already lets a user filter, and the ranking is
explicitly described as a prioritisation by information need rather than a fixed order, with the
reference-soil sensitivity reported. Option (b) is the natural addition if you expect regulators to
use the list directly, and it is cheap to produce from the same file.

**Touches:** methods §2.7, results §3.7, the released CSV.

---

## F3-6 · Housekeeping: the now-unused figure file

**Background.** `data/paper/fig_v2_koc_normalisation.png` is the figure that supported the removed
section. The figure is no longer generated by the script and is no longer referenced anywhere, but
the file is still in the repository. Deleting it was blocked by the sandbox as an unapproved
deletion, so it needs your explicit instruction.

**Options**

- **(a)** Delete the file (recommended — it is a stale artefact of a retracted claim).
- **(b)** Keep it with a note in the data-availability statement that it documents a claim the paper
  no longer makes.

**Recommendation: (a).**

**Touches:** `data/paper/`.

---

## Decision record

Decided by the author on 2026-12-22 and applied the same day.

| Item | Decision | Date | Applied |
|---|---|---|---|
| F3-1 title strength | **(b)** title softened to *Inter-laboratory heterogeneity limits the accuracy achievable from published PFAS sorption data* | 2026-12-22 | yes — `title.md`, abstract (Conclusions), highlights bullet 1, cover letter |
| F3-2 share wording | **(a)** "the largest irreducible component" | 2026-12-22 | yes — abstract (Conclusions), discussion §4.1, highlights bullet 1 |
| F3-3 negative-control wording | **(a)** keep the conservative wording with the null control and the pKa asymmetry | 2026-12-22 | yes — already in place, results §3.5 |
| F3-4 Koc note | **(b)** add a short subsection | 2026-12-22 | yes — new results §3.6 "A note on the compilation's *K*<sub>oc</sub> column"; provenance moved to §3.7, deliverables to §3.8, cross-references updated |
| F3-5 priority list publication | **(a)** publish the full 10,793-compound list with both components | 2026-12-22 | yes — already in place, methods §2.7, results §3.8 |
| F3-6 stale figure | **(a)** delete the file | 2026-12-22 | yes — `git rm data/paper/fig_v2_koc_normalisation.png` |
