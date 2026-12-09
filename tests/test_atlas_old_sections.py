"""A registration saved by an older section finder: it keeps the finder's number; opened again, its sections are
compared with those found now, and when they differ the window offers to find and place them again - once.

    python tests/test_atlas_old_sections.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"     # the rules: drawn slides are no tissue the slide model knows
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


TMP = Path(tempfile.mkdtemp(prefix="depth_old_sections_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from depth_gui import atlas as A  # noqa: E402
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 um"

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from depth_gui import atlaswindow as AW  # noqa: E402

app = QApplication.instance() or QApplication([])


def sec(number, box):
    return A.Section(number, box, 10.0)


print("== how the sections differ, in words ==")
saved = [sec(1, (0, 0, 100, 100)), sec(2, (0, 200, 100, 300)), sec(3, (0, 320, 100, 400))]
same = [sec(1, (2, 1, 99, 101)), sec(2, (0, 198, 100, 301)), sec(3, (1, 322, 100, 399))]
check("the same sections, a little differently boxed: nothing to say", A.sections_differ(saved, same) == "")
joined = [sec(1, (0, 0, 100, 100)), sec(2, (0, 200, 100, 400))]
check("two kept sections that are now one", A.sections_differ(saved, joined)
      == "2 sections instead of 3 (sections 2 and 3 would be one section)", A.sections_differ(saved, joined))
split = saved + [sec(4, (0, 500, 100, 600))]
check("one more found", A.sections_differ(saved, split) == "4 sections instead of 3 (1 more would be found)",
      A.sections_differ(saved, split))
halves = [sec(1, (0, 0, 100, 45)), sec(2, (0, 55, 100, 100)), sec(3, (0, 200, 100, 300)), sec(4, (0, 320, 100, 400))]
check("a kept section that is now two", "section 1 would be 2 sections" in A.sections_differ(saved, halves),
      A.sections_differ(saved, halves))
check("a kept section no longer found", "section 3 would not be found" in A.sections_differ(saved, saved[:2]),
      A.sections_differ(saved, saved[:2]))

print("\n== the finder's number is kept with the registration ==")
TRUTH = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (2400.0, 3000.0, 3600.0)]
folder = TMP / "scan_20261028_101010" / "slot1"
S.make_slide(folder, TRUTH, (420, 600))
slide = A.Slide.from_folder(folder)
ov, step = slide.overview(slide.channels[0], 2400)
now = A.group_pieces(slide, A.find_sections(ov, step, slide.um_per_px), slide.channels[0])
check("the drawn slide's three sections are found", len(now) == 3, str(len(now)))
reg = folder / AW.REGISTRATION_FILE
A.save_registration(reg, slide, now, S.NAME)
check("a registration saved now carries today's number", json.loads(reg.read_text())["finder"] == A.FINDER_VERSION)
A.save_registration(reg, slide, now, S.NAME, {"finder": 1})
check("sections kept from an older one keep theirs", json.loads(reg.read_text())["finder"] == 1)

print("\n== opened: the same sections, nothing is asked ==")
asked = []


class Box(QMessageBox):
    """Stands in for the question: records it, and answers as `Box.answer` says."""
    answer = "Keep as saved"

    def exec(self):
        asked.append(self.text())
        self._clicked = next(b for b in self.buttons() if b.text() == Box.answer)
        return 0

    def clickedButton(self):
        return self._clicked


AW.QMessageBox = Box
doc = json.loads(reg.read_text())
del doc["finder"]                                               # as every registration before 5 Dec 2026
reg.write_text(json.dumps(doc))


def opened():
    w = AW.AtlasWindow(folder)
    w.place_automatically = lambda *a, **k: (placed.append(1), asked_3d.append(k.get("then_explore")))
    return w


def run_check(w):
    w.check_old_sections()
    t = getattr(w, "_old_check", None)
    if t is not None:
        t.wait(60000)
    for _ in range(20):
        app.processEvents()


placed, asked_3d, closed_3d = [], [], []
w = opened()
check("the slide's sections count as an older finder's", w.entries[0].finder == 1 and len(w._old_entries()) == 1)
run_check(w)
check("found the same: no question", not asked, str(asked))
check("and the slide is not checked again", w._old_entries() == [])
w.close()

print("\n== opened: other sections now, the window offers ==")
doc["sections"][1]["box"][3] = doc["sections"][2]["box"][3]    # the older version had kept 2 and 3... as one
doc["sections"] = doc["sections"][:2]
reg.write_text(json.dumps(doc))
AW._settings().remove("atlas/sections_checked")
w = opened()
run_check(w)
check("asked, with what differs", len(asked) == 1 and "3 sections instead of 2" in asked[0]
      and "section 2 would be 2 sections" in asked[0] and "slot1" in asked[0], str(asked))
check("kept as saved: the sections stay, nothing is placed", len(w.entries[0].sections) == 2 and not placed)
run_check(w)
check("and it is asked once only", len(asked) == 1)
w.close()
check("the file still says the older finder", "finder" not in json.loads(reg.read_text())
      or json.loads(reg.read_text())["finder"] == 1)

AW._settings().remove("atlas/sections_checked")
Box.answer = "Find and place"
w = opened()


class Brain:
    """Stands in for the brain in 3D that opened with the registration."""
    def close(self):
        closed_3d.append(1)
        w._explorers.remove(self)


w._explorers.append(Brain())
run_check(w)
check("find and place: today's three sections, and they are placed",
      len(asked) == 2 and len(w.entries[0].sections) == 3 and placed == [1], f"{len(w.entries[0].sections)} {placed}")
check("the brain in 3D of the sections before is closed, and rebuilt once they are placed",
      closed_3d == [1] and asked_3d == [True] and not w._explorers, f"{closed_3d} {asked_3d}")
check("saved with today's number", json.loads(reg.read_text())["finder"] == A.FINDER_VERSION
      and len(json.loads(reg.read_text())["sections"]) == 3)
w.close()

print("\n== a slide found afresh is never asked about ==")
fresh = TMP / "scan_20261029_101010" / "slot1"
S.make_slide(fresh, TRUTH, (420, 600))
w = opened.__globals__["AW"].AtlasWindow(fresh)
check("its sections are today's", w.entries[0].finder == A.FINDER_VERSION and w._old_entries() == [])
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All old-section checks passed.")
