"""The Plots tab (Results > Plots and summary...): what was measured by region as plots and a summary table, each
plot saved as PNG, SVG or PDF and its numbers as CSV. The plots themselves are results.py's."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QCompleter, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import results as R

PLOTS = (("Regions ranked", "top"), ("Layers of a region", "layers"), ("Along the series (front to back)", "ap"),
         ("Left against right", "lr"), ("Summary table", "summary"))
SIDES = (("Left and right apart", "split"), ("Both together", "both"), ("Left only", "left"),
         ("Right only", "right"))
ISOCORTEX = 315                       # the Allen/Kim id of the isocortex: the layer plot's first region


def leaf_rows(rows: list, regions: R.Regions, level: Optional[str] = None) -> list:
    """Rows measured with every structure and its subregions (level 'all'): only those of the finest regions, so
    that each pixel counts once when the plots group them. Rows measured otherwise come back as they are - a region
    can hold pixels of its own beside its subregions' (a parent labeled directly in the atlas), each a row of its
    own. `level` unknown (a table without its settings): 'all' where, in every section and side, one region holds
    all the others (the root, or the brain's gray matter, does only in such a table)."""
    by_sec: dict = {}
    for r in rows:
        by_sec.setdefault((r.get("slide"), r.get("section"), r.get("hemisphere", "")), set()).add(
            int(r["region_id"]))
    if level is None:
        level = "all" if by_sec and all(
            any(all(i == top or top in regions.path(i) for i in ids) for top in ids) and len(ids) > 1
            for ids in by_sec.values()) else "leaf"
    if level != "all":
        return rows
    inner = set()
    for ids in by_sec.values():
        for rid in ids:
            for p in regions.path(rid)[:-1]:
                if p in ids:
                    inner.add(p)
    return [r for r in rows if int(r["region_id"]) not in inner]


class RegionBox(QComboBox):
    """A region chosen by acronym or name, typed or picked: the regions measured and the ones they lie in."""

    def __init__(self, regions: R.Regions, rows: list, first: str = "", parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        ids = set()
        for r in rows:
            ids.update(regions.path(int(r["region_id"])))
        entries = sorted(((regions.acronym(i), regions.name(i), i) for i in ids if regions.name(i)),
                         key=lambda t: (len(regions.path(t[2])), t[0].lower()))
        if first:
            self.addItem(first, None)
        for acr, nm, i in entries:
            self.addItem(f"{acr}  -  {nm}", i)
        c = QCompleter([self.itemText(i) for i in range(self.count())], self)
        c.setFilterMode(Qt.MatchContains)
        c.setCaseSensitivity(Qt.CaseInsensitive)
        self.setCompleter(c)
        self.setMinimumContentsLength(18)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

    def region(self) -> Optional[int]:
        i = self.findText(self.currentText())
        return self.itemData(i) if i >= 0 else self.currentData()

    def set_region(self, rid: Optional[int]) -> None:
        i = self.findData(rid)
        if i >= 0:
            self.setCurrentIndex(i)


class ResultsPanel(QWidget):
    """The plots and the summary of measured rows. `measure_again`: called to measure anew (the atlas window's
    measuring with its current settings), None where there is no window to measure in."""
    closed = Signal()

    def __init__(self, rows: list, atlas, spacing_um: float = 0.0, source: str = "", options: Optional[dict] = None,
                 measure_again: Optional[Callable[[], None]] = None, folder: str = "", parent=None):
        super().__init__(parent)
        self.atlas = atlas
        self.regions = R.Regions(atlas)
        self.spacing_um = float(spacing_um or 0.0)
        self.options = options or {}
        self.folder = folder
        self.measure_again = measure_again
        self._fig = None
        self._table: Optional[R.Table] = None
        self._busy = False

        outer = QVBoxLayout(self)
        top = QHBoxLayout()
        self.lbl_source = QLabel("")
        self.lbl_source.setWordWrap(True)
        top.addWidget(self.lbl_source, 1)
        if measure_again is not None:
            b_again = QPushButton("Measure again")
            b_again.setToolTip("Measure the placed sections again with the settings under Measurement options\n"
                               "(after changing what is measured, or correcting a placement).")
            b_again.clicked.connect(lambda: measure_again())
            top.addWidget(b_again)
        b_open = QPushButton("Open a table...")
        b_open.setToolTip("Plot an atlas_regions.csv written by Measure and export before (this series or another).")
        b_open.clicked.connect(self._open_table)
        top.addWidget(b_open)
        b_close = QPushButton("Close")
        b_close.clicked.connect(self.close)
        top.addWidget(b_close)
        outer.addLayout(top)

        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split, 1)
        left = QWidget()
        self.left_lay = QVBoxLayout(left)
        self.left_lay.setContentsMargins(0, 0, 0, 0)
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        rl.addWidget(self.stack, 1)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: PLC0415
        self._Canvas, self._Toolbar = FigureCanvasQTAgg, NavigationToolbar2QT
        self.canvas_holder = QWidget()
        self.canvas_lay = QVBoxLayout(self.canvas_holder)
        self.canvas_lay.setContentsMargins(0, 0, 0, 0)
        self.stack.addWidget(self.canvas_holder)
        self.tbl = QTableWidget()
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.stack.addWidget(self.tbl)
        save = QHBoxLayout()
        self.b_save = QPushButton("Save plot...")
        self.b_save.setToolTip("The plot as PNG (300 dpi), SVG or PDF - text kept as text, for Illustrator or\n"
                               "Inkscape - and its numbers as CSV beside it.")
        self.b_save.clicked.connect(self._save_plot)
        self.b_csv = QPushButton("Save numbers...")
        self.b_csv.setToolTip("The numbers the plot (or the table) shows, as CSV.")
        self.b_csv.clicked.connect(self._save_numbers)
        self.b_all = QPushButton("Save every plot...")
        self.b_all.setToolTip("Into a folder: each plot as it is set now, as PDF, SVG and PNG with its numbers as\n"
                              "CSV, and the summary table.")
        self.b_all.clicked.connect(self._save_all)
        for b in (self.b_save, self.b_csv, self.b_all):
            save.addWidget(b)
        save.addStretch(1)
        rl.addLayout(save)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([300, 900])
        self.set_rows(rows, source)

    # ---- the rows and the controls built for them
    def set_rows(self, rows: list, source: str = "", options: Optional[dict] = None,
                 spacing_um: Optional[float] = None) -> None:
        if options is not None:
            self.options = options
        self.rows = leaf_rows(list(rows), self.regions, (self.options or {}).get("level"))
        if spacing_um is not None:
            self.spacing_um = float(spacing_um or 0.0)
        secs = {(r.get("slide"), r.get("section")) for r in self.rows}
        self.lbl_source.setText(f"{len(secs)} sections, {len({r.get('region_id') for r in self.rows})} regions"
                                f"{' - ' + source if source else ''}")
        self._build_controls()
        self.redraw()

    def _build_controls(self) -> None:
        while self.left_lay.count():
            it = self.left_lay.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
        prev = getattr(self, "_state", {})
        self._busy = True
        g = QGroupBox("Plot")
        f = QFormLayout(g)
        self.left_lay.addWidget(g)
        self.cmb_plot = QComboBox()
        for t, k in PLOTS:
            self.cmb_plot.addItem(t, k)
        f.addRow(self.cmb_plot)
        self.measures = R.measures(self.rows, self.spacing_um)
        self.cmb_measure = QComboBox()
        for m in self.measures:
            self.cmb_measure.addItem(m.short, m.key)
        self.cmb_measure.setToolTip("Counts, areas and sums are added over the sections; means and labeled shares\n"
                                    "are weighted by area; densities and positive shares are taken over the sums.")
        f.addRow("Measure", self.cmb_measure)
        self.cmb_sides = QComboBox()
        for t, k in SIDES:
            self.cmb_sides.addItem(t, k)
        has_sides = any(r.get("hemisphere") for r in self.rows)
        if not has_sides:
            self.cmb_sides.setCurrentIndex(1)
            self.cmb_sides.setEnabled(False)
            self.cmb_sides.setToolTip("Measured with the hemispheres together (Measurement options).")
        self.lbl_sides = QLabel("Hemispheres")
        f.addRow(self.lbl_sides, self.cmb_sides)
        self.cmb_level = QComboBox()
        for t, d in self.regions.levels(self.rows):
            self.cmb_level.addItem(t, d)
        self.cmb_level.setToolTip("The regions as measured, or merged up the atlas's hierarchy to this level.")
        self.lbl_level = QLabel("Regions")
        f.addRow(self.lbl_level, self.cmb_level)
        self.box_within = RegionBox(self.regions, self.rows, "The whole brain")
        self.box_within.setToolTip("Only the regions inside this one.")
        self.lbl_within = QLabel("Within")
        f.addRow(self.lbl_within, self.box_within)
        self.spn_n = QSpinBox()
        self.spn_n.setRange(3, 200)
        self.spn_n.setValue(25)
        self.lbl_n = QLabel("How many")
        f.addRow(self.lbl_n, self.spn_n)
        self.spn_area = QDoubleSpinBox()
        self.spn_area.setRange(0.0, 100.0)
        self.spn_area.setDecimals(3)
        self.spn_area.setSingleStep(0.01)
        self.spn_area.setSuffix(" mm²")
        self.spn_area.setValue(0.05)
        self.spn_area.setToolTip("Regions with less tissue than this over the series are left out (a sliver's\n"
                                 "density or share rests on few pixels).")
        self.lbl_area = QLabel("Smallest area")
        f.addRow(self.lbl_area, self.spn_area)
        self.box_region = RegionBox(self.regions, self.rows)
        self.box_region.setToolTip("Its cortical layers, pooled over all its areas (Isocortex: every area's layer 5\n"
                                   "together) - or, where it has no layers, its parts.")
        self.box_region.set_region(ISOCORTEX)
        self.lbl_region = QLabel("Region")
        f.addRow(self.lbl_region, self.box_region)
        # the regions along the series
        self.w_pick = QWidget()
        pl = QVBoxLayout(self.w_pick)
        pl.setContentsMargins(0, 0, 0, 0)
        add_row = QHBoxLayout()
        self.box_add = RegionBox(self.regions, self.rows)
        b_add = QPushButton("Add")
        b_add.clicked.connect(self._add_region)
        add_row.addWidget(self.box_add, 1)
        add_row.addWidget(b_add)
        pl.addLayout(add_row)
        self.lst_regions = QListWidget()
        self.lst_regions.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.lst_regions.setMaximumHeight(130)
        pl.addWidget(self.lst_regions)
        b_rm = QPushButton("Take out")
        b_rm.clicked.connect(self._remove_regions)
        pl.addWidget(b_rm)
        self.lbl_pick = QLabel("Regions")
        f.addRow(self.lbl_pick, self.w_pick)
        for rid in prev.get("ap", []) or self._default_ap():
            self._add_region(rid)
        self.left_lay.addStretch(1)
        hint = QLabel("The numbers are those Measure and export writes, from the same measuring. The toolbar "
                      "over the plot zooms and pans.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.left_lay.addWidget(hint)
        # what was chosen before, kept through a new measuring
        for cmb, key in ((self.cmb_plot, "plot"), (self.cmb_measure, "measure"), (self.cmb_sides, "sides"),
                         (self.cmb_level, "level")):
            i = cmb.findData(prev.get(key))
            if i >= 0 and cmb.isEnabled():
                cmb.setCurrentIndex(i)
        for w in (self.cmb_plot, self.cmb_measure, self.cmb_sides, self.cmb_level):
            w.currentIndexChanged.connect(lambda _i: self.redraw())
        for w in (self.box_within, self.box_region):
            w.currentIndexChanged.connect(lambda _i: self.redraw())
        self.spn_n.valueChanged.connect(lambda _v: self.redraw())
        self.spn_area.valueChanged.connect(lambda _v: self.redraw())
        self._busy = False
        self._show_controls()

    def _default_ap(self) -> list:
        """The three regions with the most tissue at the level below the brain's major divisions."""
        lv = 5
        got = R.by_region(self.rows, self.regions, lv, "both")
        big = sorted(((v.get("area_mm2_summed") or 0.0, rid) for (rid, _), v in got.items()), reverse=True)
        return [rid for _, rid in big[:3]]

    def _add_region(self, rid=None) -> None:
        rid = self.box_add.region() if rid is None or isinstance(rid, bool) else rid
        if rid is None or any(self.lst_regions.item(i).data(Qt.UserRole) == rid
                              for i in range(self.lst_regions.count())):
            return
        it = QListWidgetItem(f"{self.regions.acronym(rid)}  -  {self.regions.name(rid)}")
        it.setData(Qt.UserRole, int(rid))
        self.lst_regions.addItem(it)
        if not self._busy:
            self.redraw()

    def _remove_regions(self) -> None:
        for it in self.lst_regions.selectedItems():
            self.lst_regions.takeItem(self.lst_regions.row(it))
        self.redraw()

    def _picked(self) -> list:
        return [self.lst_regions.item(i).data(Qt.UserRole) for i in range(self.lst_regions.count())]

    def _show_controls(self) -> None:
        k = self.cmb_plot.currentData()
        show = {"level": k in ("top", "lr"), "within": k in ("top", "lr"), "n": k == "top",
                "area": k in ("top", "lr"), "region": k == "layers", "pick": k == "ap",
                "sides": k in ("top", "layers", "ap"), "measure": k != "summary"}
        for key, pair in {"level": (self.lbl_level, self.cmb_level), "within": (self.lbl_within, self.box_within),
                          "n": (self.lbl_n, self.spn_n), "area": (self.lbl_area, self.spn_area),
                          "region": (self.lbl_region, self.box_region), "pick": (self.lbl_pick, self.w_pick),
                          "sides": (self.lbl_sides, self.cmb_sides)}.items():
            for w in pair:
                w.setVisible(show[key])
        self.cmb_measure.setEnabled(show["measure"])

    def _measure(self) -> Optional[R.Measure]:
        key = self.cmb_measure.currentData()
        return next((m for m in self.measures if m.key == key), None)

    # ---- drawing
    def plot(self, kind: Optional[str] = None, fig=None) -> tuple:
        """(figure or None, Table) of a plot as the controls set it (`kind`: another plot than the one shown)."""
        kind = kind or self.cmb_plot.currentData()
        if kind == "summary":
            return None, R.summary(self.rows, self.spacing_um, self.options)
        m = self._measure()
        if m is None:
            return None, R.Table(["note"], [["nothing measured that can be plotted"]])
        sides = self.cmb_sides.currentData()
        if kind == "top":
            return R.top_regions(self.rows, self.regions, m, self.cmb_level.currentData() or 0, sides,
                                 self.spn_n.value(), self.spn_area.value(), self.box_within.region(),
                                 self.spacing_um, fig=fig)
        if kind == "layers":
            parent = self.box_region.region() or ISOCORTEX
            return R.layer_profile(self.rows, self.regions, m, parent, sides, self.spacing_um, fig=fig)
        if kind == "ap":
            return R.ap_profile(self.rows, self.regions, m, self._picked(), sides, self.spacing_um, fig=fig)
        return R.left_right(self.rows, self.regions, m, self.cmb_level.currentData() or 0, self.spn_area.value(),
                            self.box_within.region(), spacing_um=self.spacing_um, fig=fig)

    def redraw(self) -> None:
        if self._busy:
            return
        self._show_controls()
        self._state = {"plot": self.cmb_plot.currentData(), "measure": self.cmb_measure.currentData(),
                       "sides": self.cmb_sides.currentData(), "level": self.cmb_level.currentData(),
                       "ap": self._picked()}
        fig, table = self.plot()
        self._table = table
        if fig is None:
            self._fill_table(table)
            self.stack.setCurrentWidget(self.tbl)
            self.b_save.setEnabled(False)
            return
        self.b_save.setEnabled(True)
        while self.canvas_lay.count():
            it = self.canvas_lay.takeAt(0)
            if it.widget() is not None:                         # off the screen now, not when deleted
                it.widget().hide()
                it.widget().setParent(None)
                it.widget().deleteLater()
        canvas = self._Canvas(fig)
        self.canvas_lay.addWidget(self._Toolbar(canvas, self))
        self.canvas_lay.addWidget(canvas, 1)
        self._fig = fig
        self.stack.setCurrentWidget(self.canvas_holder)

    def _fill_table(self, t: R.Table) -> None:
        self.tbl.clear()
        self.tbl.setColumnCount(len(t.columns))
        self.tbl.setRowCount(len(t.rows))
        self.tbl.setHorizontalHeaderLabels(t.columns)
        for i, r in enumerate(t.rows):
            for j, v in enumerate(r):
                if isinstance(v, float):
                    v = f"{int(v):,}" if v.is_integer() and abs(v) >= 1000 else f"{v:.4g}"
                elif isinstance(v, int) and not isinstance(v, bool):
                    v = f"{v:,}"
                self.tbl.setItem(i, j, QTableWidgetItem("" if v is None else str(v)))
        self.tbl.resizeColumnsToContents()

    # ---- saving
    def _name(self) -> str:
        k = self.cmb_plot.currentData()
        m = self.cmb_measure.currentData() or ""
        return {"top": f"regions_{m}", "layers": f"layers_{self.regions.acronym(self.box_region.region() or ISOCORTEX)}_{m}",
                "ap": f"along_series_{m}", "lr": f"left_right_{m}", "summary": "summary"}[k].replace("/", "-")

    def _ask(self, title: str, name: str, filters: str) -> Optional[Path]:
        from .atlaswindow import _settings                     # noqa: PLC0415
        st = _settings()
        d = str(st.value("atlas/plots_dir", self.folder or str(Path.home())))
        path, _ = QFileDialog.getSaveFileName(self, title, str(Path(d) / name), filters)
        if not path:
            return None
        st.setValue("atlas/plots_dir", str(Path(path).parent))
        return Path(path)

    def _save_plot(self) -> None:
        if self._fig is None:
            return
        p = self._ask("Save the plot", self._name() + ".pdf", "PDF (*.pdf);;SVG (*.svg);;PNG (*.png)")
        if p is None:
            return
        if p.suffix.lower() not in (".pdf", ".svg", ".png"):
            p = p.with_suffix(".pdf")
        R.save_figure(self._fig, p)
        self._table.write(p.with_suffix(".csv"))
        QMessageBox.information(self, "Saved", f"{p.name} and {p.with_suffix('.csv').name} written to\n{p.parent}")

    def _save_numbers(self) -> None:
        if self._table is None:
            return
        p = self._ask("Save the numbers", self._name() + ".csv", "CSV (*.csv)")
        if p is not None:
            self._table.write(p.with_suffix(".csv"))

    def save_all(self, folder: Path) -> list:
        """Every plot as the controls set it, as PDF, SVG and PNG with its CSV, and the summary: the files."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        keep = self.cmb_plot.currentIndex()
        self._busy = True
        try:
            for _t, k in PLOTS:
                self.cmb_plot.setCurrentIndex(self.cmb_plot.findData(k))
                fig, table = self.plot(k)
                name = self._name()
                if fig is not None:
                    for ext in (".pdf", ".svg", ".png"):
                        files.append(R.save_figure(fig, folder / (name + ext)))
                files.append(table.write(folder / (name + ".csv")))
        finally:
            self.cmb_plot.setCurrentIndex(keep)
            self._busy = False
        return files

    def _save_all(self) -> None:
        from .atlaswindow import _settings                     # noqa: PLC0415
        st = _settings()
        d = QFileDialog.getExistingDirectory(self, "Save every plot into",
                                             str(st.value("atlas/plots_dir", self.folder or str(Path.home()))))
        if not d:
            return
        st.setValue("atlas/plots_dir", d)
        files = self.save_all(Path(d))
        QMessageBox.information(self, "Saved", f"{len(files)} files written to\n{d}")

    def _open_table(self) -> None:
        from .atlaswindow import _settings                     # noqa: PLC0415
        st = _settings()
        path, _ = QFileDialog.getOpenFileName(self, "A table of regions",
                                              str(st.value("atlas/export_dir", self.folder or "")),
                                              "atlas_regions.csv (*.csv)")
        if not path:
            return
        try:
            rows = R.read_rows(path)
            if not rows or "region_id" not in rows[0]:
                raise ValueError("not a table of regions (no region_id column)")
        except Exception as e:                                 # noqa: BLE001 - said, not raised
            QMessageBox.warning(self, "Not opened", f"{Path(path).name}: {e}")
            return
        spacing = 0.0
        reg = Path(path).parent / "atlas_registration.json"
        opts = None
        if reg.exists():
            try:
                import json                                     # noqa: PLC0415
                doc = json.loads(reg.read_text())
                spacing = float(doc.get("spacing_um") or 0.0)
                opts = doc.get("measure_options")
            except Exception:                                  # noqa: BLE001 - the plots without them
                pass
        self.measure_again = None
        self.set_rows(rows, f"from {path}", opts or {}, spacing)

    def closeEvent(self, ev) -> None:
        self.closed.emit()
        super().closeEvent(ev)


def stamp() -> str:
    return time.strftime("measured %d %b %H:%M")
