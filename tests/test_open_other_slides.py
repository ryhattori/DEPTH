"""'Open other slides...': another set of slides opens in a window of its own and this one closes; nothing chosen,
nothing changes.

    python tests/test_open_other_slides.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="depth_open_other_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from depth_gui import atlas as A  # noqa: E402
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 um"

from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from depth_gui import app as APP  # noqa: E402
from depth_gui import atlaswindow as AW  # noqa: E402

qapp = QApplication.instance() or QApplication([])
TRUTH = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (2400.0, 3000.0, 3600.0)]
one, two = TMP / "scan_20261101_101010" / "slot1", TMP / "scan_20261102_101010" / "slot1"
S.make_slide(one, TRUTH, (420, 600))
S.make_slide(two, TRUTH[:2], (420, 600))

print("== the button ==")
w = AW.AtlasWindow(one)
w.show()
buttons = [b for b in w.findChildren(QPushButton) if b.text() == "Open other slides..."]
check("the slides' box has 'Open other slides...'", len(buttons) == 1)

print("\n== nothing chosen: the window stays ==")
asked = []
real_pick = AW.pick_slides
AW.pick_slides = lambda parent, title, start, existing=(), paths=(): (asked.append(parent), [])[1]
buttons[0].click()
check("the picker was shown over this window", asked == [w])
check("and the window is still up, with its slide", w.isVisible() and w.entries[0].folder == one)

print("\n== another slide chosen: a window of its own, this one closed ==")
AW.pick_slides = lambda parent, title, start, existing=(), paths=(): [two]
buttons[0].click()
for _ in range(20):
    qapp.processEvents()
new = APP._OPEN[0] if APP._OPEN else None
check("a new window on the chosen slide", new is not None and new is not w and new.entries[0].folder == two
      and new.isVisible(), str(new))
check("which is not this window's child (it outlives it)", new is not None and new.parentWidget() is not w)
check("and this window is closed", not w.isVisible())
check("the chosen slide's two sections are found", new is not None and len(new.entries[0].sections) == 2)
if new is not None:
    new.close()
AW.pick_slides = real_pick

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All open-other-slides checks passed.")
