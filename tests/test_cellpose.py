"""Cellpose as a cell finder - without Cellpose: a stand-in package takes its place.

  - a labelled image's cells' centres; what was found is kept (memory, disk) and not found twice; no Cellpose, an
    error that says so; Cellpose 3 is given its model by name, Cellpose 4 its one model
  - the cells' masks are kept with their centres (a label image, cell i labelled i + 1) and come back from disk;
    a marker's mean inside each mask, in the cell-body measure's units; the masks as outlines
  - the measuring options choose it (find_cells); measuring with 'mask' scores each cell inside its mask, gives
    each cell's area, and hands each section's masks on (the export writes them)
  - the install commands: the GPU's PyTorch from PyTorch's index first, DEPTH's numpy pin kept
  - the window: 'Cellpose' in the list shows what to find and the cells' size, hides the threshold, and offers
    'Install Cellpose...' only while it is not installed; the shown section's cells are found off the window's
    thread; 'Cell mask' is offered as the marker's measure with Cellpose only, and the masks are the window's

    python tests/test_cellpose.py
"""
import os
import sys
import tempfile
import time
import types
from pathlib import Path

os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="depth_cellpose_"))
os.environ["DEPTH_CELLPOSE_CACHE"] = str(TMP / "cellpose_cache")
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")

from depth_gui import atlas as A  # noqa: E402
from depth_gui import cellposefinder as CP  # noqa: E402
from depth_gui import cellposeinstall as CI  # noqa: E402

# ------------------------------------------------------------------ a stand-in for the cellpose package
RUNS = []
VERSION = {"v": None}


class _Model:
    def __init__(self, gpu=False, model_type=None):
        self.model_type = model_type

    def eval(self, x, diameter=None, channels=None):
        RUNS.append({"model": self.model_type, "diameter": diameter, "channels": channels, "shape": x.shape})
        masks = np.zeros(x.shape, np.int32)
        masks[2:5, 2:5] = 1                                     # a cell centred on (3, 3)
        masks[10:13, 20:25] = 2                                 # and one on (11, 22)
        return masks, None, None


fake = types.ModuleType("cellpose")
fake.models = types.ModuleType("cellpose.models")
fake.models.CellposeModel = _Model
fake.core = types.ModuleType("cellpose.core")
fake.core.use_gpu = lambda: False
sys.modules.update({"cellpose": fake, "cellpose.models": fake.models, "cellpose.core": fake.core})
CP.installed_version = lambda: VERSION["v"]

print("== the finder ==")
lab = np.zeros((6, 8), int)
lab[1:3, 1:3] = 1
lab[4, 5:8] = 3                                                 # label 2 is absent: no cell of it
c = CP.centres(lab)
check("each labelled cell's centre", c.shape == (2, 2) and np.allclose(c, [[1.5, 1.5], [4.0, 6.0]]), str(c))
check("no cells, no centres", CP.centres(np.zeros((4, 4), int)).shape == (0, 2))

img = np.random.default_rng(1).integers(0, 4000, (40, 60)).astype(np.uint16)
try:
    CP.find(img, 1.0)
    check("without Cellpose: an error that says so", False)
except RuntimeError as exc:
    check("without Cellpose: an error that says so", "not installed" in str(exc))

VERSION["v"] = "3.1.1"
rc = CP.find(img, 0.5, "nuclei", 8.0)
check("Cellpose 3: the nuclei model, the diameter in pixels, one grey channel",
      len(RUNS) == 1 and RUNS[0]["model"] == "nuclei" and RUNS[0]["diameter"] == 16.0 and RUNS[0]["channels"] == [0, 0],
      str(RUNS))
check("the cells' centres come back", np.allclose(rc, [[3, 3], [11, 22]]), str(rc))
CP.find(img, 0.5, "nuclei", 8.0)
check("the same image and settings again: nothing run", len(RUNS) == 1)
CP._MEM.clear()                                                 # noqa: SLF001
CP._MODELS.clear()                                              # noqa: SLF001
rc2 = CP.find(img, 0.5, "nuclei", 8.0)
check("nor after a restart (kept on disk)", len(RUNS) == 1 and np.allclose(rc2, rc)
      and len(list((TMP / "cellpose_cache").glob("*.npz"))) == 1)
CP._MEM.clear()                                                 # noqa: SLF001
CP._LAB.clear()                                                 # noqa: SLF001
rc3, lab = CP.find_masks(img, 0.5, "nuclei", 8.0)
check("the masks come back with the centres, from disk: cell i labelled i + 1",
      len(RUNS) == 1 and lab is not None and lab.shape == img.shape and int(lab.max()) == 2
      and lab[3, 3] == 1 and lab[11, 22] == 2 and lab[0, 0] == 0 and np.allclose(rc3, rc))
check("and by their key", CP.masks(CP.key_of(img, 0.5, "nuclei", 8.0)) is lab)
check("each cell's area", CP.areas(lab, 2).tolist() == [9, 15], str(CP.areas(lab, 2)))
gap = np.zeros((6, 8), int)
gap[1:3, 1:3] = 1
gap[4, 5:8] = 3
rc_g, lab_g = CP.compact(gap)
check("a label left out closes up", len(rc_g) == 2 and int(lab_g.max()) == 2 and lab_g[4, 6] == 2
      and lab_g.dtype == np.uint16)
marker = np.full(img.shape, 100.0, np.float32)
marker[2:5, 2:5] = 500.0                                        # the first cell's mask, lit
means, area = A.mask_means(marker, lab, 2)
check("a marker's mean inside each mask", np.allclose(means, [500.0, 100.0]) and area.tolist() == [9, 15], str(means))
sg = A.mask_signals(means, (None, 50.0, 100.0))
check("in the cell-body measure's units (glass off, over the dim tissue)", np.allclose(sg, [8.0, 0.0]), str(sg))
check("against its surroundings: the mask's mean in the body's place",
      A.local_contrast(marker, rc3, 0.5, 0.0, means)[0] > 3.0)
CP.find(img, 0.5, "cells", 0.0)
check("cell bodies: the cyto3 model, its default size", len(RUNS) == 2 and RUNS[1]["model"] == "cyto3"
      and RUNS[1]["diameter"] == 30.0, str(RUNS[-1]))
CP.find(img, 4.0, "nuclei", 8.0)
check("coarse pixels: the diameter is not asked below its floor", RUNS[-1]["diameter"] == CP.MIN_DIAMETER_PX)

VERSION["v"] = "4.0.6"
CP._MODELS.clear()                                              # noqa: SLF001
CP.find(img, 0.5, "cells", 10.0)
check("Cellpose 4: its one model, no channels argument", RUNS[-1]["model"] is None and RUNS[-1]["channels"] is None
      and RUNS[-1]["diameter"] == 20.0, str(RUNS[-1]))

print("\n== the measuring options choose it ==")
n = len(RUNS)
opts = A.MeasureOptions(cells=True, cell_channel="385", cell_method="cellpose", cellpose_what="cells", nucleus_um=12.0)
rc = A.find_cells(img.astype(np.float32) + 1, opts, 1.0)
check("find_cells runs Cellpose with the options' kind and size", len(RUNS) == n + 1 and RUNS[-1]["diameter"] == 12.0
      and len(rc) == 2)
check("local contrast applies to the mask measure as to the body's",
      A.local_applies(A.MeasureOptions(positive_measure="mask"), 0.5)
      and not A.local_applies(A.MeasureOptions(positive_measure="spot"), 0.5))

print("\n== the install commands ==")
cmds = CI.commands(3, False)
check("Cellpose 3 without a GPU: one command, DEPTH's numpy kept",
      cmds == [["install", "cellpose<4", "numpy<2"]], str(cmds))
cmds = CI.commands(4, True)
check("Cellpose 4 with a GPU: PyTorch from its own index first",
      len(cmds) == 2 and cmds[0][:3] == ["install", "torch", "torchvision"] and "--index-url" in cmds[0]
      and cmds[1] == ["install", "cellpose>=4", "numpy<2"], str(cmds))

print("\n== the window ==")
S.make_atlas(TMP / "brainglobe")
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 um"
from PySide6.QtWidgets import QApplication  # noqa: E402

from depth_gui import atlaswindow as AW  # noqa: E402

qapp = QApplication.instance() or QApplication([])
TRUTH = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (2400.0, 3000.0)]
folder = TMP / "scan_20261101_101010" / "slot1"
S.make_slide(folder, TRUTH, (420, 600))
w = AW.AtlasWindow(folder)
w.show()
check("the list offers Cellpose", w.cmb_cell_method.findData("cellpose") >= 0)
check("its controls are hidden with DEPTH's own finders", w.cmb_cp_what.isHidden() and w.b_cp_install.isHidden()
      and not w.sp_cell_k.isHidden())
check("no 'Cell mask' measure with DEPTH's own finders", w.cmb_pos_measure.findData("mask") < 0)
VERSION["v"] = None
w.cmb_cell_method.setCurrentIndex(w.cmb_cell_method.findData("cellpose"))
check("Cellpose chosen, not installed: what to find, and 'Install Cellpose...'",
      not w.cmb_cp_what.isHidden() and not w.b_cp_install.isHidden() and w.sp_cell_k.isHidden()
      and w.sp_nuc_um.isEnabled())
VERSION["v"] = "3.1.1"
w._cp_refresh()                                                 # noqa: SLF001
check("installed: no install button", w.b_cp_install.isHidden() and not w.cmb_cp_what.isHidden())
check("'Cell mask' is offered, and chosen", w.cmb_pos_measure.currentData() == "mask"
      and w._pos_measure()[0] == "mask" and w.options().positive_measure == "mask")   # noqa: SLF001
w.cmb_cp_what.setCurrentIndex(w.cmb_cp_what.findData("cells"))
w.chk_cells.setChecked(True)
o = w.options()
check("the options carry Cellpose, cell bodies and their size",
      o.cell_method == "cellpose" and o.cellpose_what == "cells" and o.nucleus_um == CP.DEFAULT_UM["cells"],
      f"{o.cell_method} {o.cellpose_what} {o.nucleus_um}")
check("the finder's key names them", w._finder() == ("cellpose", "cells", CP.DEFAULT_UM["cells"]))   # noqa: SLF001

CP._MODELS.clear()                                              # noqa: SLF001
n = len(RUNS)
w._select(w.sections[0])                                        # noqa: SLF001
w.chk_show_cells.setChecked(True)
first = w._cells()                                              # noqa: SLF001
check("the shown section: no cells at once (Cellpose runs off the window's thread)", len(first) == 0)
t0 = time.time()
kc, _ks = w._cell_keys(w.current)                               # noqa: SLF001
while kc not in w._cell_mem and time.time() - t0 < 30:          # noqa: SLF001
    qapp.processEvents()
    time.sleep(0.01)
check("then its cells, found once", kc in w._cell_mem and len(w._cell_mem[kc]) == 2 and len(RUNS) == n + 1,   # noqa: SLF001
      f"{len(RUNS) - n} runs")
check("and they are what the window shows now", len(w._cells()) == 2)   # noqa: SLF001
wl = w._cell_masks()                                            # noqa: SLF001
check("with their masks", wl is not None and int(wl.max()) == 2 and wl[3, 3] == 1)
ol = AW.mask_outlines_rgba(wl[:16, :30], np.array([True, False]))
check("the masks as outlines: the edge only, positive green, the rest magenta",
      ol.shape == (16, 30, 4) and ol[2, 2].tolist() == [60, 230, 90, 255] and ol[3, 3, 3] == 0
      and ol[10, 20].tolist() == [255, 60, 210, 255] and ol[0, 0, 3] == 0, str(ol[2, 2]))
w.chk_pos["473"].setChecked(True)
sg = w._signals()                                               # noqa: SLF001
check("a marker scored inside the masks", "473" in sg and len(sg["473"]) == 2 and np.isfinite(sg["473"]).all())
for s_, p_ in zip(w.sections, TRUTH):
    s_.placement = p_
n = len(RUNS)
cells_out, got_masks = [], []
w.chk_cells.setChecked(True)
o = w.options()
items = A.slide_items(w.slide, w.sections[:1])
A.measure_items(items, A.Atlas.load(S.NAME), o, None, cells_out=cells_out,
                on_masks=lambda it, lab_: got_masks.append(A.write_cell_masks(TMP / "out", it, lab_)))
check("measuring: the window's Cellpose run serves it (nothing run again)", len(RUNS) == n, f"{len(RUNS) - n} runs")
check("each section's masks are handed on and written", len(got_masks) == 1 and got_masks[0].exists()
      and got_masks[0].name == "section_001_cell_masks.tif")
import tifffile  # noqa: E402
check("the written masks are the section's", np.array_equal(tifffile.imread(got_masks[0]), wl))
cols = cells_out[0] if cells_out else {}
check("the cells table has each cell's area, and its signal inside its mask",
      "area_um2" in cols and "473_signal" in cols and len(cols["area_um2"]) == len(cols["473_signal"]),
      str(list(cols)))
w.chk_pos["473"].setChecked(False)
w.cmb_cell_method.setCurrentIndex(w.cmb_cell_method.findData("nuclei"))
check("back to Nuclei: the threshold again, a nucleus's size, no Cellpose controls",
      not w.sp_cell_k.isHidden() and w.cmb_cp_what.isHidden() and w.sp_nuc_um.value() == 8.0)
check("nor 'Cell mask': the cell body's measure again", w.cmb_pos_measure.findData("mask") < 0
      and w.cmb_pos_measure.currentData() == "body")
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All Cellpose checks passed.")
