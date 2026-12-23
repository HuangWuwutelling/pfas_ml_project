#!/usr/bin/env python3
"""
gen_v2_graphical_abstract.py
=============================
Compose the graphical abstract of the v2 manuscript from two committed
figures: the variance partition and the validation ladder. Elsevier asks for
a raster graphical abstract of 1328 x 531 pixels; a high-resolution TIFF is
written alongside for print use.

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/gen_v2_graphical_abstract.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER  # noqa: E402

WIDTH_PX, HEIGHT_PX = 1328, 531
DPI = 300

LEFT = "fig_v2_variance_components.png"
RIGHT = "fig_v2_leakage_staircase.png"
OUT_PNG = os.path.join(DATA_PAPER, "fig_v2_graphical_abstract.png")
OUT_TIF = os.path.join(DATA_PAPER, "fig_v2_graphical_abstract.tif")


def compose():
    fig = plt.figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, left=0.015, right=0.985, top=0.97, bottom=0.20,
                          wspace=0.04)
    for i, name in enumerate((LEFT, RIGHT)):
        path = os.path.join(DATA_PAPER, name)
        if not os.path.exists(path):
            raise SystemExit(f"missing source figure {path} - run scripts/gen_v2_figures.py")
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
    fig.text(0.5, 0.085,
             "Between-laboratory heterogeneity (SD 0.44 log units) sets the accuracy that",
             ha="center", va="center", fontsize=6.0, color="#2d3748")
    fig.text(0.5, 0.028,
             "published PFAS sorption data can support - and it is not a model failure",
             ha="center", va="center", fontsize=6.0, color="#2d3748")
    fig.savefig(OUT_PNG, dpi=DPI)
    fig.savefig(OUT_TIF, dpi=DPI, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    # the submission system expects exactly 1328 x 531 pixels
    try:
        from PIL import Image
        with Image.open(OUT_PNG) as im:
            if im.size != (WIDTH_PX, HEIGHT_PX):
                im = im.convert("RGB").resize((WIDTH_PX, HEIGHT_PX), Image.LANCZOS)
                im.save(OUT_PNG)
    except Exception as exc:  # pragma: no cover - PIL is optional
        print(f"[WARN] could not normalise the pixel size: {exc}")
    print(f"[DONE] {OUT_PNG}")
    print(f"[DONE] {OUT_TIF}")


if __name__ == "__main__":
    compose()
