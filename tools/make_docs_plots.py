"""The manual's pictures of Plots and summary and of the 3D view colored by a measure (docs/shots/plots_*.png,
brain3d_measure.png), from a brain measured already.

    python tools/make_docs_plots.py ROWS_JSON [--scan SCAN_FOLDER] [--channel 568]

ROWS_JSON: {"atlas": <atlas>, "rows": [...]} - the rows measure_items gives (atlas_regions.csv's rows), measured
with labeled %, cells and positive cells in --channel, hemispheres apart. With --scan (a folder of slot*/ slide
folders, each with its atlas_registration.json) the 3D view is rebuilt from those slides and drawn colored by the
labeled share. Drawn by the real "windows" platform, never put on the screen, on scratch settings.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["QT_QPA_PLATFORM"] = "windows"
TMP = Path(tempfile.mkdtemp(prefix="depth_docs_plots_"))
os.environ["DEPTH_SETTINGS_FILE"] = str(TMP / "settings.ini")   # never the user's settings

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from depth_gui import atlas as A  # noqa: E402
from depth_gui.widgets import build_stylesheet  # noqa: E402

SHOTS = ROOT / "docs" / "shots"
PANEL_SIZE = (1400, 800)
EXPLORER_SIZE = (1680, 1000)


def spin(app, n: int = 30) -> None:
    for _ in range(n):
        app.processEvents()
        time.sleep(0.01)


def save(widget, name: str) -> None:
    pix = widget.grab()
    SHOTS.mkdir(parents=True, exist_ok=True)
    ok = pix.save(str(SHOTS / name))
    print(f"  {'saved' if ok else 'NOT saved'}  docs/shots/{name}  {pix.width()} x {pix.height()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", help="the measured rows (JSON)")
    ap.add_argument("--scan", help="the slides' folder, for the 3D view")
    ap.add_argument("--channel", default="568", help="the marker channel shown")
    ap.add_argument("--spacing", type=float, default=0.0, help="um between sections (0: from the placements)")
    args = ap.parse_args()
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(build_stylesheet())
    from depth_gui import atlas3d as X3                      # noqa: PLC0415
    from depth_gui.results_window import ISOCORTEX, PLOTS, ResultsPanel  # noqa: PLC0415

    doc = json.loads(Path(args.rows).read_text(encoding="utf-8"))
    rows, ch = doc["rows"], args.channel
    name = str(doc.get("atlas") or A.DEFAULT_ATLAS)
    name = Path(name).name.rsplit("_v", 1)[0] if ("/" in name or "\\" in name) else name   # a folder: its atlas
    atlas = A.Atlas.load(name)
    opts = A.MeasureOptions(area=True, intensity=("mean", "labelled"), channels=(ch,), cells=True, cell_channel="385",
                            positive_channels=(ch,), positive_auto=True, hemispheres=True, level="leaf")
    items = []
    if args.scan:
        off = 0
        for i, slot in enumerate(sorted(Path(args.scan).glob("slot*")), 1):
            slide, secs, _at, _d = A.load_registration(slot / "atlas_registration.json")
            its = A.slide_items(slide, secs, slide_index=i, offset=off)
            off += len(secs)
            items += its
    spacing = args.spacing or (A.estimate_spacing([it for it in items if it.section.placement is not None])
                               if items else 100.0)

    p = ResultsPanel(rows, atlas, spacing, "example brain", asdict(opts), measure_again=lambda: None)
    p.setAttribute(Qt.WA_DontShowOnScreen, True)
    p.resize(*PANEL_SIZE)
    p.show()
    spin(app)
    look = {"top": f"{ch}_labelled", "layers": f"{ch}_labelled", "ap": f"{ch}_labelled", "lr": f"pos_{ch}_per_mm2"}
    for i, (_t, k) in enumerate(PLOTS):
        p.cmb_plot.setCurrentIndex(i)
        if k in look:
            p.cmb_measure.setCurrentIndex(max(0, p.cmb_measure.findData(look[k])))
        if k == "top":                                 # the isocortex's areas, not the smallest nuclei anywhere
            p.box_within.set_region(ISOCORTEX)
            p.cmb_level.setCurrentIndex(max(0, p.cmb_level.findData(7)))
            p.spn_n.setValue(20)
        elif k == "lr":
            p.box_within.set_region(None)
            p.cmb_level.setCurrentIndex(0)
        spin(app)
        save(p, f"plots_{k}.png")
    p.close()

    if items:
        ex = X3.BrainExplorer(items, atlas, list(items[0].slide.channels), {"385": (0, 120, 255), "473": (0, 255, 0),
                                                                            "568": (255, 0, 0)},
                              voxel_um=25.0, name="example", auto_build=False,
                              measured=lambda then: then(rows, opts, spacing), plots=lambda: None)
        ex.setAttribute(Qt.WA_DontShowOnScreen, True)
        ex.resize(*EXPLORER_SIZE)
        ex.show()
        ex.rebuild(wait=True)
        ex.chk_atlas.setChecked(True)
        ex.cmb_overlay.setCurrentText(X3.HEAT)
        spin(app)
        ex.cmb_heat.setCurrentIndex(max(0, ex.cmb_heat.findData(f"{ch}_labelled")))
        spin(app)
        ex.render_all()
        spin(app, 60)
        save(ex, "brain3d_measure.png")
        ex.close()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    sys.stdout.flush()
    os._exit(code)
