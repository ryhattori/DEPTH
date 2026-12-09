"""The screenshots in the manual and the README (docs/shots/).

    python tools/make_docs_shots.py                 # the opening dialog alone (made-up files, no real data)
    python tools/make_docs_shots.py SLIDE_FOLDER [--section N] [--region ACRONYM]     # and the windows

SLIDE_FOLDER holds one slide's stitched_ch*.tif (a FathomScan scanned area, or an imported image's _atlas
folder). The real window is opened on it, its sections placed as *Place all sections* places them, and saved:

    open.png            the opening dialog
    atlas.png           the whole window: a section with the atlas's outlines, a region picked out
    slides.png          the left side: the slides and the sections found
    regions.png         the section with the regions filled and named
    step1.png ...       the three steps on the right, as they open; step1_options.png ... with what is folded
                        away under each opened
    atlas3d.png         the brain in 3D  (NOT the one in the manual: that is the 3D explorer panel of the paper, kept by hand - do not commit this one over it)

The windows work in a scratch folder holding hard links to the images (copies where a link cannot be made), so
nothing is written beside them, and on scratch settings. They are drawn by the real "windows" platform (for its
fonts and the 3D view) and never put on the screen.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["QT_QPA_PLATFORM"] = "windows"
TMP = Path(tempfile.mkdtemp(prefix="depth_docs_"))
os.environ["DEPTH_SETTINGS_FILE"] = str(TMP / "settings.ini")   # never the user's settings

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from depth_gui import atlas as A  # noqa: E402
from depth_gui.picker import SlidePicker  # noqa: E402
from depth_gui.widgets import CollapsibleSection, build_stylesheet  # noqa: E402

SHOTS = ROOT / "docs" / "shots"
WINDOW_SIZE = (1680, 1000)


def spin(app, seconds: float = 0.0, n: int = 20) -> None:
    t = time.time()
    while True:
        for _ in range(n):
            app.processEvents()
        if time.time() - t >= seconds:
            return
        time.sleep(0.05)


def save(widget, name: str) -> None:
    pix = widget.grab()
    SHOTS.mkdir(parents=True, exist_ok=True)
    ok = pix.save(str(SHOTS / name))
    print(f"  {'saved' if ok else 'NOT saved'}  docs/shots/{name}  {pix.width()} x {pix.height()}")


def dialog(app) -> None:
    folder = TMP / "mouse_27"
    folder.mkdir()
    files = []
    for k in range(1, 5):
        f = folder / f"mouse_27_slide{k}.ome.tif"
        tifffile.imwrite(str(f), np.zeros((3, 6000, 9000), np.uint16), photometric="minisblack", compression="zlib",
                         metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "EGFP", "tdTomato"]},
                                   "PhysicalSizeX": 0.65, "PhysicalSizeY": 0.65, "PhysicalSizeXUnit": "µm",
                                   "PhysicalSizeYUnit": "µm"})
        files.append(f)
    dlg = SlidePicker(None, "Open images", str(folder), paths=files)
    dlg.setAttribute(Qt.WA_DontShowOnScreen, True)
    dlg.resize(980, 760)
    dlg.show()
    spin(app, 0.3)
    save(dlg, "open.png")
    dlg.close()


def windows(app, scan: Path, section: int, region: str, candidates=None, with_3d: bool = False) -> None:
    from depth_gui.atlas3d import BrainExplorer                 # noqa: PLC0415
    from depth_gui.atlaswindow import AtlasWindow               # noqa: PLC0415
    work = TMP / "brain" / "slide1"
    work.mkdir(parents=True)
    for f in scan.glob("stitched_ch*.tif"):
        try:
            os.link(f, work / f.name)
        except OSError:
            shutil.copy2(f, work / f.name)
    w = AtlasWindow(work)
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(*WINDOW_SIZE)
    w.show()
    spin(app)
    ch = w.cmb_auto_channel.currentText()
    # the whole pipeline, as the Place all sections button runs it (DEPTH, pieces, faces, the outline fit): the
    # pictures show what a user gets (6 Dec 2026 - they were drawn after the plane placement alone, the atlas
    # not yet fitted to the tissue's outline)
    for _n in ("warning", "information", "question", "critical"):
        setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
    w.place_automatically(quiet=True)
    t0 = time.time()
    while time.time() - t0 < 3600:
        spin(app, 0.2)
        worker = getattr(w, "_worker", None)
        if time.time() - t0 > 5 and (worker is None or not worker.isRunning()):
            spin(app, 1.0)
            worker = getattr(w, "_worker", None)
            if worker is None or not worker.isRunning():
                break
    for box in app.topLevelWidgets():                           # the summary left open beside the work
        if isinstance(box, QMessageBox):
            box.close()
    n = sum(1 for s in w.sections if s.placement is not None)
    print(f"  {n} of {len(w.sections)} sections placed ({w._engine()}), {time.time() - t0:.0f} s")   # noqa: SLF001
    for s in w.sections:
        print(f"    {s.number}: {s.note or '-'}")
    w._refresh_list()                                           # noqa: SLF001
    if candidates:                                              # every section's view, to choose the one shown
        Path(candidates).mkdir(parents=True, exist_ok=True)
        for s in w.sections:
            w._select(s)                                        # noqa: SLF001
            spin(app, 0.3)
            w.view.fit()
            spin(app, 0.3)
            w.view.grab().save(str(Path(candidates) / f"section{s.number:02d}.png"))
        w.close()
        return
    w._draw_overview()                                          # noqa: SLF001
    w._select(w.sections[min(section, len(w.sections)) - 1])    # noqa: SLF001
    spin(app)
    w.overview.fit()
    w.view.fit()
    spin(app)
    for _ in range(600):                                        # the section is read off the window thread
        if w._labels is not None:                               # noqa: SLF001
            break
        spin(app, 0.1)
    gh, gw = w._labels.shape                                    # noqa: SLF001
    w._clicked(gw * 0.36, gh * 0.30)                            # noqa: SLF001 - a region picked out
    w._hover(gw * 0.36, gh * 0.42)                              # noqa: SLF001
    spin(app, 0.5)
    save(w, "atlas.png")
    split = w.tabs.widget(0)
    save(split.widget(0), "slides.png")
    # the three steps as they open, then with what is folded away opened
    steps = sorted((g for g in w.findChildren(QGroupBox) if g.title()[:1] in "123" and g.title()[1:3] == "  "),
                   key=lambda g: g.title())
    for g in steps:
        save(g, f"step{g.title()[0]}.png")
    for g in steps:
        folds = g.findChildren(CollapsibleSection)
        if not folds:
            continue
        for s in folds:
            s.set_expanded(True)
        spin(app, 0.3)
        save(g, f"step{g.title()[0]}_options.png")
        for s in folds:
            s.set_expanded(False)
        spin(app, 0.2)
    # the regions filled and named
    w._clicked(-10.0, -10.0)                                    # noqa: SLF001 - the region let go
    w.cmb_overlay.setCurrentText("Regions")
    w.chk_names.setChecked(True)
    spin(app, 1.0)
    w.view.fit()
    spin(app, 0.5)
    save(w.view, "regions.png")
    w.cmb_overlay.setCurrentText("Outlines")
    w.chk_names.setChecked(False)
    spin(app, 0.3)

    ex = BrainExplorer(w.items(placed_only=True), w.atlas, w.entries[0].slide.channels, w.colours(),
                       spacing_um=w.sp_spacing.value(), voxel_um=20.0, fill="nearest",
                       tissue_channel=ch, name=w._series_name(), auto_build=False)   # noqa: SLF001
    ex.setAttribute(Qt.WA_DontShowOnScreen, True)
    ex.resize(*WINDOW_SIZE)
    ex.show()
    ex.rebuild(wait=True)
    spin(app, 1.0)
    idx = next((i for i in range(ex.cmb_region.count())
                if ex.cmb_region.itemText(i).split("  -  ")[0] == region), -1)
    ex._region_chosen(idx)                                      # noqa: SLF001
    ex.chk_names.setChecked(True)
    spin(app, 3.0)
    for p in ex.panels.values():
        p.view.fit()
    ex.render_all()
    spin(app, 2.0)
    if with_3d:                                                 # (the manual's is kept by hand: see the top)
        save(ex, "atlas3d.png")
    print(f"  3D drawn: {ex.view3d.available}")
    ex.close()
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", nargs="?", help="a slide folder (its stitched_ch*.tif); without it, the dialog alone")
    ap.add_argument("--section", type=int, default=6, help="the section to show")
    ap.add_argument("--region", default="CA", help="the region picked out in 3D (an acronym)")
    ap.add_argument("--candidates", help="a folder: write every section's view there, and nothing else")
    ap.add_argument("--with-3d", action="store_true", help="also write atlas3d.png (not the manual's)")
    args = ap.parse_args()
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(build_stylesheet())
    A.DEPTH_WORKERS = 0
    A.FIT_PROCESSES = 0
    dialog(app)
    if args.scan:
        windows(app, Path(args.scan), args.section, args.region, args.candidates, args.with_3d)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        for p in __import__("multiprocessing").active_children():
            p.terminate()
        shutil.rmtree(TMP, ignore_errors=True)
    sys.stdout.flush()
    os._exit(code)
