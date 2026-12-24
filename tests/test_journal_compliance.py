"""Journal-compliance tests for the v2 manuscript.

Target journal: Environmental Modelling & Software (Elsevier).

  * abstract: unstructured, at most 150 words, no references
  * highlights: 3-5 bullets, each at most 85 characters including spaces
  * references: author-date (Harvard) style, not numbered
  * data and software availability: names a repository and does not offer
    data "on request"
  * figures: a TIFF exists for every figure used in the manuscript

These are hard submission requirements, so they are enforced by tests rather
than by a reading of the manuscript.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MS = ROOT / "manuscript_v2"
FIG_DIR = ROOT / "data" / "paper"

FIGURES = [
    "fig_v2_variance_components",
    "fig_v2_leakage_staircase",
    "fig_v2_study_bias",
    "fig_v2_feature_arms",
    "fig_v2_priority_map",
]


def _words(text):
    """Word count of the prose, ignoring the markdown heading and italics."""
    body = "\n".join(line for line in text.splitlines()
                     if not line.startswith("#") and not line.startswith("*Target"))
    body = body.replace("*", " ")
    return len([w for w in body.split() if any(ch.isalnum() for ch in w)])


def test_abstract_is_at_most_150_words_and_unstructured():
    text = (MS / "abstract.md").read_text(encoding="utf-8")
    body = "\n".join(line for line in text.splitlines()
                     if not line.startswith("#") and not line.startswith("*Target"))
    n = _words(text)
    assert n <= 150, f"abstract has {n} words, the limit is 150"
    # unstructured: no bold section labels such as Background:/Methods:
    assert not re.search(r"\*\*(Background|Objective|Methods|Results|Conclusions)",
                         body), "the abstract must be unstructured for this journal"
    assert "(" not in body or not re.search(r"\([A-Z][a-z]+ et al", body), \
        "the abstract must not contain references"


def test_highlights_are_short_enough_and_counted():
    text = (MS / "highlights.md").read_text(encoding="utf-8")
    bullets = [l[2:].strip() for l in text.splitlines() if l.startswith("- ")]
    assert 3 <= len(bullets) <= 5, f"expected 3-5 highlights, found {len(bullets)}"
    for b in bullets:
        assert len(b) <= 85, f"highlight is {len(b)} characters (>85): {b!r}"


def test_references_use_author_date_style():
    text = (MS / "references.md").read_text(encoding="utf-8")
    numbered = [l for l in text.splitlines()
                if re.match(r"^\s*\d+\.\s+[A-Z]", l)]
    assert not numbered, ("references must be author-date, not numbered: "
                          f"{numbered[:2]}")


def test_data_availability_names_a_repository_and_forbids_on_request():
    text = (MS / "data_availability.md").read_text(encoding="utf-8").lower()
    assert "github.com" in text or "zenodo" in text or "figshare" in text, \
        "the data availability statement must name a repository"
    assert "available on request" not in text, \
        "'available on request' is not acceptable for this journal"


def test_every_figure_has_a_tiff():
    for fig in FIGURES:
        assert (FIG_DIR / f"{fig}.tif").exists(), \
            f"missing submission-format figure {fig}.tif"


def test_graphical_abstract_has_the_required_pixel_size():
    from PIL import Image
    path = FIG_DIR / "fig_v2_graphical_abstract.png"
    assert path.exists(), "run scripts/gen_v2_graphical_abstract.py"
    with Image.open(path) as im:
        assert im.size == (1328, 531), f"graphical abstract is {im.size}, expected (1328, 531)"
    assert (FIG_DIR / "fig_v2_graphical_abstract.tif").exists()


def test_keywords_count_is_within_the_journal_range():
    text = (MS / "keywords.md").read_text(encoding="utf-8")
    body = "\n".join(l for l in text.splitlines()
                     if l.strip() and not l.startswith("#") and not l.startswith("*Target"))
    kws = [k.strip() for k in body.split(";") if k.strip()]
    assert 3 <= len(kws) <= 6, f"expected 3-6 keywords, found {len(kws)}: {kws}"


def test_declarations_cover_the_required_statements():
    text = (MS / "declarations.md").read_text(encoding="utf-8").lower()
    for statement in ("credit authorship contribution statement",
                      "declaration of competing interest",
                      "funding",
                      "generative artificial intelligence",
                      "ethics statement"):
        assert statement in text, f"declarations.md must contain the {statement!r}"


def test_every_cited_figure_has_a_caption():
    """Each figure referenced in the text must appear in the caption file."""
    captions = (MS / "figure_captions.md").read_text(encoding="utf-8")
    referenced = set()
    for md in MS.glob("*.md"):
        if md.name in ("figure_captions.md", "number_ledger.md"):
            continue
        referenced |= set(re.findall(r"Figure (\d+)", md.read_text(encoding="utf-8")))
    captioned = set(re.findall(r"\*\*Figure (\d+)\.", captions))
    missing = sorted(referenced - captioned, key=int)
    assert not missing, f"figures cited in the text without a caption: {missing}"
    # every figure file must also have a caption
    assert captioned == {"1", "2", "3", "4", "5"}, \
        f"unexpected set of captioned figures: {sorted(captioned)}"


def test_figure_files_and_captions_agree():
    captions = (MS / "figure_captions.md").read_text(encoding="utf-8")
    for fig in FIGURES:
        assert f"{fig}.tif" in captions, f"no caption references {fig}.tif"


def test_software_availability_declares_the_required_fields():
    text = (MS / "data_availability.md").read_text(encoding="utf-8").lower()
    for field in ("first available", "programming language", "repository",
                  "archive size", "hardware"):
        assert field in text, f"software/data availability must state {field!r}"
