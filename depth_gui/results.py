"""Plots and a summary of what was measured by region (Results > Plots and summary): the regions ranked by a measure,
a region's layers (or parts), the measure along the series from front to back, left against right, and the whole
series in a table - each plot saved as PNG, SVG or PDF with the numbers it shows as CSV.

The numbers are measure_items' rows (one per section x region x hemisphere, atlas_regions.csv) put together as
series_totals puts them together: counts, sums and areas added up, means and labeled shares weighted by area, and
the densities and positive shares taken over the sums - so a plot's numbers are the export's. The rows can come from
the atlas window (measured there and then) or from an atlas_regions.csv written before (read_rows).

This module draws with matplotlib and knows no window: the window is results_window.py."""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

# ------------------------------------------------------------------------------------------- the rows

_TEXT = {"acronym", "region", "hemisphere", "slide_name"}


def read_rows(path) -> list:
    """atlas_regions.csv as measure_items' rows: numbers as numbers, empty cells as ''."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if k in _TEXT or v == "" or v is None:
                    row[k] = "" if v is None else v
                    continue
                try:
                    fv = float(v)
                    row[k] = int(fv) if fv.is_integer() and k in ("slide", "section", "section_on_slide",
                                                                   "region_id", "cells") or k.startswith(
                        "cells_pos_") else fv
                except ValueError:
                    row[k] = v
            out.append(row)
    return out


def _num(v) -> Optional[float]:
    if v == "" or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass
class Measure:
    key: str            # the column in series_totals' rows ("568_labelled", "cells_per_mm2", ...)
    label: str          # as a plot's axis says it
    short: str          # in a list


def measures(rows: list, spacing_um: float = 0.0) -> list:
    """What the rows let a plot show, in a sensible order: densities and shares first, then sums."""
    keys = set()
    for r in rows:
        keys.update(k for k, v in r.items() if _num(v) is not None)
    out = []
    chans = sorted({k[:-len("_labelled")] for k in keys if k.endswith("_labelled") and not k.endswith("threshold")}
                   | {k[:-len("_mean")] for k in keys if k.endswith("_mean")}
                   | {k[:-len("_sum")] for k in keys if k.endswith("_sum")})
    pos = sorted({k[len("cells_pos_"):] for k in keys if k.startswith("cells_pos_")})
    for p in pos:
        out.append(Measure(f"pos_{p}_per_mm2", f"{p}-positive cells (per mm²)", f"{p}-positive cells per mm²"))
        out.append(Measure(f"pct_pos_{p}", f"{p}-positive cells (% of cells)", f"{p}-positive, % of cells"))
    if "cells" in keys:
        out.append(Measure("cells_per_mm2", "Cells (per mm²)", "Cells per mm²"))
    for ch in chans:
        if f"{ch}_labelled" in keys:
            out.append(Measure(f"{ch}_labelled", f"Labeled in {ch} (% of tissue)", f"Labeled % in {ch}"))
        if f"{ch}_mean" in keys:
            out.append(Measure(f"{ch}_mean", f"{ch} mean intensity", f"Mean intensity in {ch}"))
    for p in pos:
        out.append(Measure(f"cells_pos_{p}", f"{p}-positive cells (count)", f"{p}-positive cells, count"))
    if "cells" in keys:
        out.append(Measure("cells", "Cells (count)", "Cells, count"))
    if "area_mm2" in keys:
        if spacing_um > 0:
            out.append(Measure("volume_mm3", "Volume (mm³)", "Volume"))
        out.append(Measure("area_mm2_summed", "Area, summed over sections (mm²)", "Area summed"))
    for ch in chans:
        if f"{ch}_sum" in keys:
            out.append(Measure(f"{ch}_sum", f"{ch} summed intensity", f"Summed intensity in {ch}"))
    return out


def _is_share(key: str) -> bool:
    return key.endswith("_mean") or key.endswith("_labelled")


def combine(rows: list, key_of: Callable[[dict], Optional[tuple]], spacing_um: float = 0.0) -> dict:
    """Rows put together by key_of(row) (None: left out), as series_totals does: areas, counts and sums added,
    means and labeled shares weighted by area, densities and positive shares over the sums; 'sections' is the
    number of sections the group is in. {key: numbers}."""
    acc: dict = {}
    for r in rows:
        k = key_of(r)
        if k is None:
            continue
        g = acc.get(k)
        if g is None:
            g = acc[k] = {"_area": 0.0, "_secs": set()}
        area = _num(r.get("area_mm2")) or 0.0
        g["_area"] += area
        g["_secs"].add((r.get("slide"), r.get("section")))
        for key, v in r.items():
            f = _num(v)
            if f is None or key in ("slide", "section", "section_on_slide", "region_id") \
                    or key.endswith("_threshold") or key.endswith("_separated") or key.endswith("_from"):
                continue
            if _is_share(key):
                g[key] = g.get(key, 0.0) + f * area
                g["_w" + key] = g.get("_w" + key, 0.0) + area
            elif key.endswith("_sum") or key == "cells" or key.startswith("cells_pos_"):
                g[key] = g.get(key, 0.0) + f
            elif key in ("section_ap_um", "section_dv_um", "section_ml_um"):
                g["_" + key] = g.get("_" + key, 0.0) + f
                g["_n" + key] = g.get("_n" + key, 0) + 1
    out = {}
    for k, g in acc.items():
        area = g["_area"]
        row = {"sections": len(g["_secs"]), "area_mm2_summed": area}
        for key, v in g.items():
            if key.startswith("_"):
                continue
            if _is_share(key):
                w = g.get("_w" + key, 0.0)
                row[key] = v / w if w > 0 else None
            else:
                row[key] = v
        for key in ("section_ap_um", "section_dv_um", "section_ml_um"):
            if g.get("_n" + key):
                row[key] = g["_" + key] / g["_n" + key]
        if spacing_um > 0:
            row["volume_mm3"] = area * spacing_um / 1000.0
        if "cells" in row:
            row["cells_per_mm2"] = row["cells"] / area if area > 0 else None
        for key in [key for key in row if key.startswith("cells_pos_")]:
            p = key[len("cells_pos_"):]
            row[f"pct_pos_{p}"] = 100.0 * row[key] / row["cells"] if row.get("cells") else None
            row[f"pos_{p}_per_mm2"] = row[key] / area if area > 0 else None
        out[k] = row
    return out


# --------------------------------------------------------------------------------- regions and layers

LAYERS = ("1", "2/3", "4", "5", "6a", "6b")
_LAYER_RE = re.compile(r"layers?\s*(2/3|6a|6b|1|2|3|4|5|6)(?![0-9/])", re.I)


def layer_of(name: str) -> Optional[str]:
    """A cortical layer from a region's name ('Primary motor cortex, layer 2/3' -> '2/3', 'area 3, layer5' -> '5');
    layers 2 and 3 named apart count as 2/3, a 6 not split as 6a."""
    m = _LAYER_RE.search(name or "")
    if not m:
        return None
    v = m.group(1)
    return {"2": "2/3", "3": "2/3", "6": "6a"}.get(v, v)


class Regions:
    """The atlas's regions as the plots group them. `atlas` is an atlas.Atlas (path_of, acronym, shown, name_of,
    structures, at_depth)."""

    def __init__(self, atlas):
        self.atlas = atlas
        self._paths: dict = {}

    def path(self, rid: int) -> list:
        p = self._paths.get(rid)
        if p is None:
            p = self._paths[rid] = [int(x) for x in self.atlas.path_of(int(rid))]
        return p

    def within(self, rid: int, parent: int) -> bool:
        return int(parent) in self.path(rid)

    def at_level(self, rid: int, level: int) -> int:
        """The region's ancestor at ontology depth `level` (0: the region itself)."""
        if level <= 0:
            return int(rid)
        p = self.path(rid)
        return int(p[min(level, len(p)) - 1]) if p else int(rid)

    def name(self, rid: int) -> str:
        return self.atlas.name_of(int(rid))

    def acronym(self, rid: int) -> str:
        return self.atlas.shown(int(rid))

    def colour(self, rid: int) -> tuple:
        return tuple(c / 255.0 for c in self.atlas.colour(int(rid)))

    def levels(self, rows: list) -> list:
        """(label, depth) for the levels the rows' regions reach: 0 = as measured."""
        depths = sorted({len(self.path(int(r["region_id"]))) for r in rows if _num(r.get("region_id"))})
        top = max(depths) if depths else 0
        out = [("As measured (finest)", 0)]
        for d in range(3, top):
            ex = sorted({self.at_level(int(r["region_id"]), d) for r in rows if _num(r.get("region_id"))})
            sample = ", ".join(self.acronym(x) for x in ex[:4])
            out.append((f"Level {d} ({len(ex)} regions: {sample}{', ...' if len(ex) > 4 else ''})", d))
        return out


def _hemi(r: dict) -> str:
    return r.get("hemisphere", "") or ""


def by_region(rows: list, regions: Regions, level: int, sides: str, spacing_um: float = 0.0) -> dict:
    """{(region, side): numbers} over the series: side '' for both hemispheres together ('both'), or
    'left'/'right' ('split'), or one of them alone ('left'/'right')."""
    def key(r):
        rid = _num(r.get("region_id"))
        if rid is None:
            return None
        h = _hemi(r)
        if sides in ("left", "right"):
            if h != sides:
                return None
            return (regions.at_level(int(rid), level), sides)
        return (regions.at_level(int(rid), level), h if sides == "split" else "")
    return combine(rows, key, spacing_um)


# ----------------------------------------------------------------------------------------- the plots

@dataclass
class Table:
    """What a plot shows, as rows of a CSV."""
    columns: list
    rows: list

    def write(self, path) -> Path:
        path = Path(path)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(self.columns)
            for r in self.rows:
                w.writerow(["" if v is None else (round(v, 6) if isinstance(v, float) else v) for v in r])
        return path


SIDE_COLOURS = {"left": "#0072B2", "right": "#D55E00", "": "#404040"}
STYLE = {"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 9,
         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
         "ps.fonttype": 42, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight"}


def _figure(w_in: float = 6.0, h_in: float = 3.6):
    from matplotlib.figure import Figure                        # noqa: PLC0415 - only when drawn
    import matplotlib                                           # noqa: PLC0415
    matplotlib.rcParams.update(STYLE)
    return Figure(figsize=(w_in, h_in), layout="constrained")


def _val(row: Optional[dict], key: str) -> Optional[float]:
    return None if row is None else _num(row.get(key))


def top_regions(rows: list, regions: Regions, measure: Measure, level: int = 0, sides: str = "split", n: int = 20,
                min_area_mm2: float = 0.0, within: Optional[int] = None, spacing_um: float = 0.0,
                fig=None) -> tuple:
    """Regions ranked by the measure (both hemispheres together decide the order), left and right side by side
    (sides 'split'), or together ('both'). (figure, Table)."""
    both = by_region(rows, regions, level, "both", spacing_um)
    shown = by_region(rows, regions, level, sides, spacing_um) if sides != "both" else both
    cand = []
    for (rid, _), r in both.items():
        if within is not None and not regions.within(rid, within):
            continue
        if (r.get("area_mm2_summed") or 0.0) < min_area_mm2:
            continue
        v = _val(r, measure.key)
        if v is not None:
            cand.append((v, rid))
    cand.sort(reverse=True)
    picked = [rid for _, rid in cand[:max(1, n)]]
    side_list = ["left", "right"] if sides == "split" else [sides if sides in ("left", "right") else ""]
    table = Table(["acronym", "region", "region_id"] + [f"{measure.key}{'_' + s if s else ''}" for s in side_list]
                  + ["sections", "area_mm2_summed"], [])
    for rid in picked:
        vals = [_val(shown.get((rid, s)), measure.key) for s in side_list]
        table.rows.append([regions.acronym(rid), regions.name(rid), rid] + vals
                          + [both[(rid, "")]["sections"], both[(rid, "")]["area_mm2_summed"]])
    fig = fig or _figure(max(4.0, 0.28 * len(picked) + 1.5), 3.4)
    ax = fig.add_subplot(111)
    x = np.arange(len(picked))
    wbar = 0.8 / len(side_list)
    for j, s in enumerate(side_list):
        vals = [np.nan if v is None else v for v in (r_[3 + j] for r_ in table.rows)]
        ax.bar(x + (j - (len(side_list) - 1) / 2) * wbar, vals, wbar * 0.95,
               color=SIDE_COLOURS[s] if s else [regions.colour(rid) for rid in picked],
               edgecolor="none", label=s.capitalize() if s else None)
    ax.set_xticks(x, [regions.acronym(rid) for rid in picked], rotation=60, ha="right", rotation_mode="anchor")
    ax.set_ylabel(measure.label)
    ax.set_xlim(-0.6, len(picked) - 0.4)
    if sides == "split":
        ax.legend(frameon=False)
    if not picked:
        ax.text(0.5, 0.5, "No region has this measure", transform=ax.transAxes, ha="center", va="center")
    return fig, table


def parts_of(rows: list, regions: Regions, parent: int) -> tuple:
    """How a region's measured parts are grouped for the layer plot: ('layers', [layer, ...]) where its parts are
    cortical layers, else ('parts', [child region ids, in the atlas's order])."""
    inside = [int(r["region_id"]) for r in rows if _num(r.get("region_id")) is not None
              and regions.within(int(r["region_id"]), parent)]
    lays = {layer_of(regions.name(rid)) for rid in inside}
    lays.discard(None)
    if len(lays) >= 2:
        return "layers", [lay for lay in LAYERS if lay in lays]
    depth = len(regions.path(parent))
    kids = sorted({regions.at_level(rid, depth + 1) for rid in inside if len(regions.path(rid)) > depth},
                  key=lambda rid: (regions.path(rid), rid))
    return "parts", kids


def layer_profile(rows: list, regions: Regions, measure: Measure, parent: int, sides: str = "split",
                  spacing_um: float = 0.0, fig=None) -> tuple:
    """A region's layers (its cortical layers pooled over all its areas: 'Isocortex' gives every area's layer 5
    together) or, where it has no layers, its parts - each a bar, left and right side by side. (figure, Table)."""
    kind, cats = parts_of(rows, regions, parent)
    side_list = ["left", "right"] if sides == "split" else [sides if sides in ("left", "right") else ""]

    def key(r):
        rid = _num(r.get("region_id"))
        if rid is None or not regions.within(int(rid), parent):
            return None
        h = _hemi(r)
        if sides in ("left", "right") and h != sides:
            return None
        cat = layer_of(regions.name(int(rid))) if kind == "layers" else \
            regions.at_level(int(rid), len(regions.path(parent)) + 1)
        if cat is None or cat not in cats:
            return None
        return (cat, h if sides == "split" else (sides if sides in ("left", "right") else ""))
    got = combine(rows, key, spacing_um)
    names = [f"L{c}" for c in cats] if kind == "layers" else [regions.acronym(c) for c in cats]
    table = Table(["layer" if kind == "layers" else "part"]
                  + [f"{measure.key}{'_' + s if s else ''}" for s in side_list]
                  + [f"area_mm2{'_' + s if s else ''}" for s in side_list], [])
    for c, nm in zip(cats, names):
        table.rows.append([nm] + [_val(got.get((c, s)), measure.key) for s in side_list]
                          + [_val(got.get((c, s)), "area_mm2_summed") for s in side_list])
    fig = fig or _figure(max(3.2, 0.45 * len(cats) + 1.6), 3.2)
    ax = fig.add_subplot(111)
    y = np.arange(len(cats))
    hbar = 0.8 / len(side_list)
    for j, s in enumerate(side_list):
        vals = [np.nan if r_[1 + j] is None else r_[1 + j] for r_ in table.rows]
        ax.barh(y + (j - (len(side_list) - 1) / 2) * hbar, vals, hbar * 0.95, color=SIDE_COLOURS[s],
                edgecolor="none", label=s.capitalize() if s else None)
    ax.set_yticks(y, names)
    ax.invert_yaxis()                                          # layer 1 (or the first part) on top
    ax.set_xlabel(measure.label)
    acr, nm = regions.acronym(parent), regions.name(parent)
    ax.set_title(nm if acr == nm else f"{acr} - {nm}", loc="left")
    if sides == "split":
        ax.legend(frameon=False)
    if not cats:
        ax.text(0.5, 0.5, "Nothing measured in this region", transform=ax.transAxes, ha="center", va="center")
    return fig, table


def ap_profile(rows: list, regions: Regions, measure: Measure, picked: Iterable[int], sides: str = "both",
               spacing_um: float = 0.0, fig=None) -> tuple:
    """The measure section by section along the series, from front to back, for each region picked (with all its
    subregions); left and right as lines of their own (sides 'split'). x: the section's AP in the atlas (mm from
    its front, as the windows give it). (figure, Table)."""
    picked = [int(p) for p in picked]
    side_list = ["left", "right"] if sides == "split" else [sides if sides in ("left", "right") else ""]
    ap = {}
    for r in rows:
        a = _num(r.get("section_ap_um"))
        if a is not None:
            ap[(r.get("slide"), r.get("section"))] = a
    table = Table(["slide", "section", "ap_mm", "acronym", "hemisphere", measure.key, "area_mm2"], [])
    fig = fig or _figure(6.0, 3.2)
    ax = fig.add_subplot(111)
    styles = ["-", "--", ":", "-."]
    import matplotlib                                           # noqa: PLC0415
    cyc = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, rid in enumerate(picked):
        def key(r, rid=rid):
            x = _num(r.get("region_id"))
            if x is None or not regions.within(int(x), rid):
                return None
            h = _hemi(r)
            if sides in ("left", "right") and h != sides:
                return None
            return (r.get("slide"), r.get("section"), h if sides == "split" else "")
        got = combine(rows, key, spacing_um)
        for j, s in enumerate(side_list):
            pts = sorted((ap[(sl, se)] / 1000.0, _val(v, measure.key), sl, se, _val(v, "area_mm2_summed"))
                         for (sl, se, hh), v in got.items() if hh == s and (sl, se) in ap)
            for x, v, sl, se, ar in pts:
                table.rows.append([sl, se, round(x, 3), regions.acronym(rid), s or "both", v, ar])
            xs = [p[0] for p in pts]
            ys = [np.nan if p[1] is None else p[1] for p in pts]
            lab = regions.acronym(rid) + (f" ({s})" if s and sides == "split" else "")
            ax.plot(xs, ys, styles[j % len(styles)], marker="o", ms=2.5, color=cyc[i % len(cyc)], label=lab)
    ax.set_xlabel("AP in the atlas (mm from its front)")
    ax.set_ylabel(measure.label)
    if picked:
        ax.legend(frameon=False, ncol=2 if len(picked) * len(side_list) > 6 else 1)
    else:
        ax.text(0.5, 0.5, "Pick one or more regions", transform=ax.transAxes, ha="center", va="center")
    return fig, table


def left_right(rows: list, regions: Regions, measure: Measure, level: int = 0, min_area_mm2: float = 0.0,
               within: Optional[int] = None, label_top: int = 8, spacing_um: float = 0.0, fig=None) -> tuple:
    """Each region's left against its right (only regions measured on both sides), on equal axes with the line of
    equality; the regions furthest from it named. (figure, Table)."""
    got = by_region(rows, regions, level, "split", spacing_um)
    rids = sorted({rid for rid, _ in got})
    table = Table(["acronym", "region", "region_id", f"{measure.key}_left", f"{measure.key}_right",
                   "area_mm2_left", "area_mm2_right"], [])
    pts = []
    for rid in rids:
        if within is not None and not regions.within(rid, within):
            continue
        L, R = got.get((rid, "left")), got.get((rid, "right"))
        lv, rv = _val(L, measure.key), _val(R, measure.key)
        la, ra = _val(L, "area_mm2_summed") or 0.0, _val(R, "area_mm2_summed") or 0.0
        if lv is None or rv is None or min(la, ra) < min_area_mm2:
            continue
        table.rows.append([regions.acronym(rid), regions.name(rid), rid, lv, rv, la, ra])
        pts.append((lv, rv, rid))
    fig = fig or _figure(3.6, 3.4)
    ax = fig.add_subplot(111)
    if pts:
        a = np.array([[p[0], p[1]] for p in pts], float)
        ax.scatter(a[:, 0], a[:, 1], s=9, c=[regions.colour(p[2]) for p in pts], edgecolors="#303030",
                   linewidths=0.3, zorder=3)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        pad = 0.05 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#909090", lw=0.6, ls="--", zorder=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        far = sorted(pts, key=lambda p: -abs(p[0] - p[1]))[:label_top]
        for lv, rv, rid in far:
            ax.annotate(regions.acronym(rid), (lv, rv), xytext=(3, 2), textcoords="offset points", fontsize=6)
    else:
        ax.text(0.5, 0.5, "No region measured on both sides", transform=ax.transAxes, ha="center", va="center")
    ax.set_xlabel(f"Left: {measure.label}")
    ax.set_ylabel(f"Right: {measure.label}")
    return fig, table


def summary(rows: list, spacing_um: float = 0.0, opts: Optional[dict] = None) -> Table:
    """The whole series in one table: the sections, regions and area measured, and each measure over everything."""
    secs = {(r.get("slide"), r.get("section")) for r in rows}
    regs = {r.get("region_id") for r in rows}
    allv = combine(rows, lambda r: ("all",), spacing_um).get(("all",), {})
    sides = combine(rows, lambda r: (_hemi(r),), spacing_um)
    t = Table(["what", "both", "left", "right"], [])
    t.rows.append(["sections", len(secs), "", ""])
    t.rows.append(["regions", len(regs), "", ""])
    aps = [_num(r.get("section_ap_um")) for r in rows]
    aps = [a for a in aps if a is not None]
    if aps:
        t.rows.append(["AP range (mm, atlas)", f"{min(aps) / 1000:.2f} to {max(aps) / 1000:.2f}", "", ""])
    if spacing_um:
        t.rows.append(["section spacing (µm)", round(spacing_um, 1), "", ""])
    for m in measures(rows, spacing_um):
        t.rows.append([m.label, _val(allv, m.key), _val(sides.get(("left",)), m.key),
                       _val(sides.get(("right",)), m.key)])
    for k, v in (opts or {}).items():
        if isinstance(v, (list, tuple)):
            v = ", ".join(map(str, v))
        t.rows.append([f"setting: {k}", v, "", ""])
    return t


def save_figure(fig, path) -> Path:
    """PNG (300 dpi), SVG (text kept as text) or PDF (fonts embedded as TrueType) by the name's ending."""
    path = Path(path)
    fig.savefig(str(path))
    return path
