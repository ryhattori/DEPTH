"""Plots and summary of what was measured by region (results.py, results_window.py) and the 3-D explorer's regions
colored by a measure (atlas3d.HeatAtlas):

  - rows put together as series_totals puts them: counts and areas added, means and labeled shares weighted by
    area, densities and positive shares over the sums - the same numbers as atlas_regions_totals.csv
  - cortical layers read from the regions' names; the layer plot pools an area's layers, the isocortex's over all
    its areas; a region without layers gives its parts
  - the regions ranked (their order, left and right apart, merged up a level, within a region, the smallest area)
  - along the series: a value a section, front to back; left against right: only regions on both sides
  - rows measured with every structure and its subregions ('all') cut to the finest, each pixel once
  - each plot saved as PDF, SVG (text kept as text) and PNG with its numbers as CSV; the Plots tab draws every plot
    and saves them all; an atlas_regions.csv read back gives the same plots
  - the heat atlas: a region's value, or the nearest measured region above it; dark to bright from the 2nd to the
    98th percentile; gray where nothing was measured

    python tests/test_results.py
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401

import numpy as np  # noqa: E402

from depth_gui import atlas as A  # noqa: E402
from depth_gui import results as R  # noqa: E402

FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


class FakeAtlas:
    """An ontology of a few regions: the root, the cortex with two areas in layers, the hippocampus in parts."""
    TREE = {997: (None, "root", "root"), 688: (997, "CTX", "Cerebral cortex"), 315: (688, "Isocortex", "Isocortex"),
            985: (315, "MOp", "Primary motor area"), 320: (985, "MOp1", "Primary motor area, layer 1"),
            943: (985, "MOp2/3", "Primary motor area, layer 2/3"), 648: (985, "MOp5", "Primary motor area, layer 5"),
            322: (315, "SSp", "Primary somatosensory area"), 793: (322, "SSp1", "Primary somatosensory area, layer 1"),
            1047: (322, "SSp4", "Primary somatosensory area, layer4"),
            1070: (322, "SSp5", "Primary somatosensory area, layer 5"),
            1089: (688, "HPF", "Hippocampal formation"), 382: (1089, "CA1", "Field CA1"), 463: (1089, "CA3", "Field CA3")}

    def __init__(self):
        self.structures = {}
        for sid in self.TREE:
            path, x = [], sid
            while x is not None:
                path.insert(0, x)
                x = self.TREE[x][0]
            self.structures[sid] = {"id": sid, "acronym": self.TREE[sid][1], "name": self.TREE[sid][2],
                                    "structure_id_path": path, "rgb_triplet": [sid % 255, 100, 200]}

    def path_of(self, sid):
        s = self.structures.get(int(sid))
        return list(s["structure_id_path"]) if s else []

    def acronym(self, sid):
        return self.structures[int(sid)]["acronym"]

    def shown(self, sid):
        return self.acronym(sid)

    def name_of(self, sid):
        return self.structures[int(sid)]["name"] if int(sid) in self.structures else ""

    def colour(self, sid):
        s = self.structures.get(int(sid))
        return tuple(s["rgb_triplet"]) if s else (0, 0, 0)


LEAVES = [320, 943, 648, 793, 1047, 1070, 382, 463]


def make_rows():
    """measure_items' rows: 4 sections, both sides, each leaf with its own area, cells, positives, mean, labeled %."""
    rng = np.random.default_rng(3)
    rows = []
    for sec in range(1, 5):
        for rid in LEAVES:
            for side in ("left", "right"):
                if rid == 463 and side == "right":
                    continue                                    # CA3 on the left only
                if rid == 382 and sec == 1:
                    continue                                    # CA1 not in the first section
                area = float(rng.uniform(0.05, 0.5))
                cells = int(rng.integers(50, 400))
                pos = int(rng.integers(0, cells))
                rows.append({"slide": 1, "section": sec, "section_on_slide": sec,
                             "section_ap_um": 2000.0 + 400.0 * sec, "section_dv_um": 3000.0, "section_ml_um": 5700.0,
                             "region_id": rid, "acronym": FakeAtlas.TREE[rid][1], "region": FakeAtlas.TREE[rid][2],
                             "hemisphere": side, "area_mm2": area, "568_mean": float(rng.uniform(100, 900)),
                             "568_labelled": float(rng.uniform(0, 60)), "568_labelled_threshold": 1.4,
                             "568_labelled_from": "cells", "cells": cells, "cells_per_mm2": cells / area,
                             "cells_pos_568": pos, "pct_pos_568": 100.0 * pos / cells, "pos_568_per_mm2": pos / area,
                             "pos_568_threshold": 2.0, "pos_568_separated": 1})
    return rows


def main():
    atlas = FakeAtlas()
    regions = R.Regions(atlas)
    rows = make_rows()

    # ---- the same numbers as the series' totals
    tot = {(r["region_id"], r["hemisphere"]): r for r in A.series_totals(rows, 40.0)}
    got = R.by_region(rows, regions, 0, "split", 40.0)
    worst = 0.0
    for (rid, side), t in tot.items():
        g = got[(rid, side)]
        for k in ("area_mm2_summed", "volume_mm3", "cells", "cells_pos_568", "cells_per_mm2", "pct_pos_568",
                  "pos_568_per_mm2", "568_mean", "568_labelled", "568_sum"):
            if k in t:
                worst = max(worst, abs(float(t[k]) - float(g[k])) / max(1e-9, abs(float(t[k]))))
        if t["sections"] != g["sections"]:
            worst = 1.0
    check(worst < 1e-12, f"the regions' numbers are the series totals' (worst relative difference {worst:.1e})")

    # ---- layers from names
    names = {"Primary motor area, layer 2/3": "2/3", "Frontal cortex, area 3, layer5": "5", "x, layer 6a": "6a",
             "x, layer 6b": "6b", "Postpiriform transition area, layers 1": "1", "Field CA1": None,
             "Glomerular layer of the olfactory bulb": None, "x, layer 2": "2/3", "x, layer 4": "4"}
    bad = {n: (R.layer_of(n), v) for n, v in names.items() if R.layer_of(n) != v}
    check(not bad, f"cortical layers read from the names {bad or ''}")

    m = {x.key: x for x in R.measures(rows, 40.0)}
    check(list(m)[:3] == ["pos_568_per_mm2", "pct_pos_568", "cells_per_mm2"] and "volume_mm3" in m
          and "568_labelled" in m and "568_mean" in m, "the measures offered, densities and shares first")

    # ---- layers: pooled over the isocortex's areas
    fig, t = R.layer_profile(rows, regions, m["568_labelled"], 315, "both")
    lay = {r[0]: r[1] for r in t.rows}
    l5 = [r for r in rows if r["region_id"] in (648, 1070)]
    want = sum(r["568_labelled"] * r["area_mm2"] for r in l5) / sum(r["area_mm2"] for r in l5)
    check(list(lay) == ["L1", "L2/3", "L4", "L5"] and abs(lay["L5"] - want) < 1e-9,
          "the isocortex's layers, layer 5 pooled over MOp5 and SSp5 by area")
    fig, t = R.layer_profile(rows, regions, m["cells_per_mm2"], 985, "split")
    check([r[0] for r in t.rows] == ["L1", "L2/3", "L5"] and len(t.columns) == 5, "MOp's own layers, left and right")
    fig, t = R.layer_profile(rows, regions, m["cells"], 1089, "split")
    check([r[0] for r in t.rows] == ["CA1", "CA3"] and t.rows[1][2] is None,
          "a region without layers gives its parts (CA3 on the left only)")

    # ---- ranked
    fig, t = R.top_regions(rows, regions, m["pos_568_per_mm2"], 0, "split", n=5)
    both = R.by_region(rows, regions, 0, "both")
    order = sorted(((v["pos_568_per_mm2"], rid) for (rid, _), v in both.items()), reverse=True)[:5]
    check([r[2] for r in t.rows] == [rid for _, rid in order], "the regions ranked by both sides together")
    fig, t = R.top_regions(rows, regions, m["cells"], 4, "both", n=10)
    want = {985: sum(r["cells"] for r in rows if r["region_id"] in (320, 943, 648))}
    check(any(r[2] == 985 and r[3] == want[985] for r in t.rows) and {r[2] for r in t.rows} == {985, 322, 382, 463},
          "merged up to the areas: MOp's cells are its layers' added up")
    fig, t = R.top_regions(rows, regions, m["cells"], 0, "both", n=10, within=1089)
    check({r[2] for r in t.rows} == {382, 463}, "within the hippocampus, only its regions")
    small = min(v["area_mm2_summed"] for v in both.values())
    fig, t = R.top_regions(rows, regions, m["cells"], 0, "both", n=10, min_area_mm2=small + 1e-9)
    check(len(t.rows) == len(both) - 1, "a region under the smallest area is left out")

    # ---- along the series, left and right
    fig, t = R.ap_profile(rows, regions, m["568_mean"], [382, 315], "both")
    ca1 = [r for r in t.rows if r[3] == "CA1"]
    check([r[1] for r in ca1] == [2, 3, 4] and abs(ca1[0][2] - 2.8) < 1e-9,
          "along the series: CA1 from its first section, front to back, AP in mm")
    fig, t = R.left_right(rows, regions, m["cells_per_mm2"], 0)
    check(463 not in {r[2] for r in t.rows} and len(t.rows) == len(LEAVES) - 1,
          "left against right: only the regions on both sides")
    s = R.summary(rows, 40.0, {"channels": ("568",)})
    d = {r[0]: r for r in s.rows}
    check(d["sections"][1] == 4 and d["regions"][1] == len(LEAVES) and "setting: channels" in d
          and abs(d["Cells (count)"][1] - sum(r["cells"] for r in rows)) < 1e-9, "the summary table")

    # ---- 'all' rows cut to the finest
    from depth_gui.results_window import leaf_rows                     # noqa: PLC0415
    extra = []
    for r in rows:
        if r["region_id"] in (320, 943, 648):
            e = dict(r)
            e["region_id"] = 985
            extra.append(e)
    allrows = rows + extra
    for r in rows:                                              # 'all': every structure up to the root
        for top in (315, 688, 997):
            if top in regions.path(r["region_id"]):
                e = dict(r)
                e["region_id"] = top
                allrows.append(e)
    own = [dict(r, region_id=985) for r in rows if r["region_id"] == 320]  # MOp's own pixels beside its layers
    check(len(leaf_rows(allrows, regions, "all")) == len(rows) and len(leaf_rows(allrows, regions)) == len(rows)
          and len(leaf_rows(rows, regions)) == len(rows),
          "rows of every structure with its subregions cut to the finest (said, or seen from the root's rows)")
    check(len(leaf_rows(rows + own, regions)) == len(rows) + len(own)
          and len(leaf_rows(rows + own, regions, "leaf")) == len(rows) + len(own),
          "a region's own pixels beside its subregions' kept")

    # ---- saving, and the Plots tab
    tmp = Path(tempfile.mkdtemp(prefix="results_"))
    fig, t = R.top_regions(rows, regions, m["cells_per_mm2"], 0, "split")
    for ext in (".pdf", ".svg", ".png"):
        R.save_figure(fig, tmp / ("top" + ext))
    t.write(tmp / "top.csv")
    svg = (tmp / "top.svg").read_text(encoding="utf-8")
    back = list(csv.reader(open(tmp / "top.csv", encoding="utf-8")))
    check(all((tmp / ("top" + e)).stat().st_size > 1000 for e in (".pdf", ".svg", ".png"))
          and "<text" in svg and "MOp5" in svg and len(back) == len(t.rows) + 1,
          "a plot saved as PDF, SVG (its labels as text) and PNG, its numbers as CSV")

    from PySide6.QtWidgets import QApplication                         # noqa: PLC0415
    app = QApplication.instance() or QApplication([])
    from depth_gui.results_window import PLOTS, ResultsPanel           # noqa: PLC0415
    panel = ResultsPanel(rows, atlas, 40.0, "test", {"channels": ["568"]})
    drawn = []
    for i, (_t, k) in enumerate(PLOTS):
        panel.cmb_plot.setCurrentIndex(i)
        app.processEvents()
        drawn.append((k, panel.stack.currentWidget() is (panel.tbl if k == "summary" else panel.canvas_holder),
                      panel._table is not None and len(panel._table.rows) > 0))
    check(all(a and b for _, a, b in drawn), f"the Plots tab draws every plot {[(k) for k, a, b in drawn if not (a and b)]}")
    files = panel.save_all(tmp / "all")
    check(len(files) == 4 * 3 + 5 and all(f.exists() for f in files), f"Save every plot: {len(files)} files")
    A.write_csv(rows, tmp / "atlas_regions.csv")
    again = R.read_rows(tmp / "atlas_regions.csv")
    f1, t1 = R.top_regions(rows, regions, m["568_labelled"], 0, "split")
    f2, t2 = R.top_regions(again, regions, m["568_labelled"], 0, "split")
    check(t1.rows == t2.rows, "an atlas_regions.csv read back gives the same plot")

    # ---- the heat atlas
    from depth_gui.atlas3d import HEAT_NONE, HeatAtlas                 # noqa: PLC0415
    vals = {985: 10.0, 322: 20.0, 382: 0.0}
    h = HeatAtlas(atlas, vals, "cells")
    check(h.value(943) == 10.0 and h.value(1070) == 20.0 and h.value(463) is None and h.colour(463) == HEAT_NONE,
          "the heat atlas: a layer takes its area's value; an unmeasured region is gray")
    lo_c, hi_c = np.array(h.colour(382), float), np.array(h.colour(322), float)
    check(lo_c.sum() < hi_c.sum() and h.name_of(985) == "Primary motor area", "dark to bright; the rest the atlas's")
    panel.close()

    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
