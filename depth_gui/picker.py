"""The dialog that chooses what to open: scans' folders and image files of any microscope, several at once.

Every scanned area found under the folders added (a whole scan's areas, in the order they were scanned), and image
files - slides scanned elsewhere, sections photographed - each made a slide of its own (importing.import_image); a
file holding several images (a slide scanner's scenes, an acquisition's positions) is listed image by image, and files of one image saved one channel
each (slide1_DAPI.tif, slide1_GFP.tif) are listed as that one image (importing.channel_groups; can be turned off).
For the images it asks what the file cannot say:

  what each image is   a slide with several sections on it, or a single section
  the channels         which to keep and what to call them (the first ticked image's; applied to every image
                       with the same channels)
  the size             whole-slide files are often far finer than needed: each side halved, quartered, ...
  bright field         dark tissue on a bright ground (judged from the image unless said)
  the pixel size       for the images that do not carry it, or in place of a wrong one (scans' too)
"""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGroupBox, QHeaderView,
    QLabel, QListWidget, QListWidgetItem, QMessageBox, QProgressDialog, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from . import atlas as A
from . import atlaswindow as AW
from . import importing, readers
from .widgets import ProgressDialog, row

KEY, KIND, PX, SCENE, INFO, FILES, TEXT, SET = (Qt.UserRole + i for i in range(8))
IMAGES = ("image", "channels")      # the kinds of line made a slide here (a scan's area is one already)
UPDATE_STATES = None                # the last update check's answer in this run (the window's Updates starts from it)
UPDATING = False                    # an update started from here: the program is closing for it
_CHECKS: list = []                  # update checks of pickers gone while they ran (end_without_window waits)


def _remember_update_states(states) -> None:
    global UPDATE_STATES
    UPDATE_STATES = list(states)


def running_check():
    """A picker's update check still running (its QThread), or None."""
    for t in _CHECKS:
        try:
            if t.isRunning():
                return t
        except RuntimeError:                                    # its Qt object already gone: it had finished
            pass
    return None


def end_without_window(code: int = 0) -> int:
    """The program ending before its window was made (the picker canceled, or updating): `code`, or - a picker's
    update check still running after 2 s (git and GitHub can take a minute) - the process ended at once, as Python
    ending with a QThread still running would crash on the way out. There is nothing to save yet."""
    import logging                                              # noqa: PLC0415
    import os                                                   # noqa: PLC0415
    for t in list(_CHECKS):
        try:
            if t.isRunning() and not t.wait(2000):
                logging.shutdown()
                os._exit(code)
        except RuntimeError:                                    # its Qt object already gone: it had finished
            pass
    return code


def natural_key(path) -> list:
    """File names in the order people number them: s2 before s10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(path).name)]


class SlidePicker(QDialog):
    """Choose several slides or section images at once. Ticked ones, in the list's order, are what it gives
    (chosen()). Folders and files can be dropped on it too."""

    def __init__(self, parent, title: str, start_dir, existing=(), paths=()) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 640)
        self.setAcceptDrops(True)
        self._start = str(start_dir or "")
        self._existing = {Path(e).resolve() for e in existing}
        self._unread: list = []
        self._apart: list = []                                  # files named as one image's channels, but not one
        self._added: list = []                                  # every path added, to list again
        s = AW._settings()
        lay = QVBoxLayout(self)
        hint = QLabel("Add image files from your microscope or slide scanner, or folders of them (the folders of "
                      "FathomScan scans too: every scanned area in them is listed). Untick what you do not want and "
                      "put them in the order the sections were cut. You can also drop folders and files here.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        b_dir, b_img = QPushButton("Add a folder..."), QPushButton("Add images...")
        b_dir.clicked.connect(self._pick_folder)
        b_img.clicked.connect(self._pick_images)
        lay.addWidget(row(b_dir, b_img, stretch_last=False))
        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.setTextElideMode(Qt.ElideMiddle)
        lay.addWidget(self.list, 1)
        b_up, b_down, b_all, b_none = (QPushButton("Up"), QPushButton("Down"), QPushButton("Tick all"),
                                       QPushButton("Untick all"))
        b_up.clicked.connect(lambda: self._move(-1))
        b_down.clicked.connect(lambda: self._move(1))
        b_all.clicked.connect(lambda: self._tick_all(True))
        b_none.clicked.connect(lambda: self._tick_all(False))
        lay.addWidget(row(b_up, b_down, b_all, b_none, stretch_last=False))
        self.chk_groups = QCheckBox("Files named alike apart from a channel (slide1_DAPI.tif, slide1_GFP.tif, ...) "
                                    "are the channels of one image")
        self.chk_groups.setToolTip("A slide saved as one file per channel. The part of the name that differs must "
                                   "name a channel:\na stain or fluorescent protein (DAPI, GFP, tdTom, mCherry), a dye "
                                   "(Cy3, AF647), a wavelength (488, 561nm)\nor a channel number (ch1, c2). The "
                                   "files must be images of one size and pixel size.")
        self.chk_groups.setChecked(s.value("atlas/import_channel_files", True, type=bool))
        self.chk_groups.toggled.connect(self._regroup)
        lay.addWidget(self.chk_groups)

        # ---- what the images are (shown once an image is ticked)
        self.box = QGroupBox("The images")
        bl = QVBoxLayout(self.box)
        self.cmb_kind = QComboBox()
        self.cmb_kind.addItem("a slide with several sections", False)
        self.cmb_kind.addItem("one section", True)
        self.cmb_kind.setCurrentIndex(1 if s.value("atlas/import_one_section", False, type=bool) else 0)
        self.cmb_kind.setToolTip("A slide: the sections on it are found, numbered in reading order, and their pieces\n"
                                 "put together. One section: all the tissue in the image is one section, and the\n"
                                 "images' order in this list is the order of the sections.")
        self.cmb_order = QComboBox()
        self.cmb_order.addItem("by rows (left to right, then the next row)", "rows")
        self.cmb_order.addItem("by columns (top to bottom, then the next column)", "columns")
        self.cmb_order.setCurrentIndex(max(0, self.cmb_order.findData(AW.reading_order(s))))
        self.cmb_order.setToolTip("The order the sections were mounted on a slide, which is the order they are\n"
                                  "numbered in: rows from the top, or columns from the left.")
        self.lbl_order = QLabel("numbered")
        bl.addWidget(row(QLabel("Each image is"), self.cmb_kind, self.lbl_order, self.cmb_order, stretch_last=False))
        for w in (self.lbl_order, self.cmb_order):
            w.setVisible(not self.cmb_kind.currentData())
        self.tbl = QTableWidget(0, 2)
        self.tbl.setHorizontalHeaderLabels(["Channel in the file", "Name to give it"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setMaximumHeight(150)
        self.tbl.setToolTip("Untick a channel to leave it out. The channel the sections are found and placed by - a\n"
                            "nuclear stain (DAPI, Hoechst) or the tissue's own glow - is chosen in the window.\n"
                            "A name that is a wavelength (488) is shown in that color's usual composite color.")
        self.lbl_channels = QLabel("")
        self.lbl_channels.setObjectName("hint")
        self.lbl_channels.setWordWrap(True)
        bl.addWidget(self.tbl)
        bl.addWidget(self.lbl_channels)
        self.cmb_reg = QComboBox()
        self.cmb_reg.setToolTip("The channel the sections are found and placed in the atlas by: a nuclear stain (DAPI,\n"
                                "Hoechst, Nissl) or, failing that, the channel showing the most of the tissue. It can be\n"
                                "changed in the window. The other channels are what is measured by region.")
        bl.addWidget(row(QLabel("Find and place the sections by"), self.cmb_reg, stretch_last=False))
        self.tbl.itemChanged.connect(lambda _it: self._fill_reg())
        self.cmb_shrink = QComboBox()
        for k, text in ((1, "as it is"), (2, "each side halved"), (4, "each side quartered"), (8, "each side an eighth")):
            self.cmb_shrink.addItem(text, k)
        self.cmb_shrink.setToolTip("Whole-slide files of a 20x or 40x scanner are far finer than the atlas needs and\n"
                                   "slow to work with at full size. Cells are counted on what is imported.")
        self._shrink_touched = False
        self.cmb_shrink.activated.connect(lambda _i: setattr(self, "_shrink_touched", True))
        self.lbl_size = QLabel("")
        self.lbl_size.setObjectName("hint")
        bl.addWidget(row(QLabel("Import the pixels"), self.cmb_shrink, self.lbl_size))
        self.cmb_bright = QComboBox()
        self.cmb_bright.addItem("judged from each image", None)
        self.cmb_bright.addItem("fluorescence (bright tissue on a dark ground)", False)
        self.cmb_bright.addItem("bright field (dark tissue on a bright ground)", True)
        self.cmb_bright.setToolTip("A bright-field color image is given one more channel, 'tissue': its gray,\n"
                                   "inverted, by which the sections are found and placed.")
        bl.addWidget(row(QLabel("Color images are"), self.cmb_bright, stretch_last=False))
        self.sp_px = AW._spin(0.01, 100.0, 0.05, 3, " µm/pixel",
                              "The pixel size of the images that do not say theirs (most PNG and JPEG files, some "
                              "TIFF).")
        self.sp_px.setValue(float(s.value("atlas/import_um_per_px", 1.0)))
        self.row_px = row(QLabel("Pixel size of the images that do not say it"), self.sp_px, stretch_last=False)
        self.row_px.setVisible(False)
        bl.addWidget(self.row_px)
        self.chk_own = QCheckBox("Use this pixel size instead of the files' own")
        self.chk_own.setToolTip("For files that carry a wrong pixel size (some programs leave the old one when they\n"
                                "stitch or shrink an image) and FathomScan scans made while the calibration was off. It is\n"
                                "used for every ticked line that has one of its own, and remembered for them. The files\n"
                                "themselves are not changed.")
        self.sp_own = AW._spin(0.01, 100.0, 0.05, 4, " µm/pixel", "The pixel size of the image as it is in the file.")
        self.sp_own.setEnabled(False)
        self._own_touched = False                               # until then, each image keeps the one set for it before
        self.chk_own.toggled.connect(self._own_toggled)
        self.sp_own.valueChanged.connect(lambda _v: self._update())
        self.row_own = row(self.chk_own, self.sp_own, stretch_last=False)
        self.box.setVisible(False)
        lay.addWidget(self.box)
        lay.addWidget(self.row_own)                             # below the box: for scanned areas too

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        # Updates beside Manual, as in the window, when this is DEPTH itself (a host program, FathomScan, has its own)
        self.b_updates = None
        if AW.SETTINGS_APP[1] == "DEPTH":
            from .updatesdialog import UpdatesButton             # noqa: PLC0415
            self.b_updates = UpdatesButton(["DEPTH"], AW._settings, parent=self)
            self.buttons.addButton(self.b_updates, QDialogButtonBox.HelpRole)
            self.b_updates.checked.connect(_remember_update_states)
            self.b_updates.install = self._install_update      # (its window calls the button's install)
            if UPDATE_STATES is not None:                       # checked already (this run): shown as found
                self.b_updates.set_states(UPDATE_STATES)       # (else pick_slides starts the daily check)
        b_help = self.buttons.addButton("Manual", QDialogButtonBox.HelpRole)
        b_help.setToolTip("Open the user manual at 'Opening your images' (F1)")
        b_help.clicked.connect(self._manual)                    # not helpRequested: Updates is a help button too
        QShortcut(QKeySequence(Qt.Key_F1), self, activated=self._manual)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.list.itemChanged.connect(lambda _it: self._update())
        self.cmb_kind.currentIndexChanged.connect(lambda _i: self._update())
        self.cmb_kind.currentIndexChanged.connect(
            lambda _i: [w.setVisible(not self.cmb_kind.currentData()) for w in (self.lbl_order, self.cmb_order)])
        self.cmb_shrink.currentIndexChanged.connect(lambda _i: self._update())
        self._table_for: tuple = ()
        self.add_paths(paths)
        self._update()

    def _install_update(self) -> bool:
        """The button's own install (DEPTH closes, updates, starts again), then this dialog closed: the program
        must end, not ask for slides again (app.main reads UPDATING)."""
        global UPDATING
        from .updatesdialog import UpdatesButton                 # noqa: PLC0415
        if not UpdatesButton.install(self.b_updates):
            return False
        UPDATING = True
        self.reject()
        return True

    def done(self, result: int) -> None:
        """A check still running when the dialog goes is handed to the application: a QThread destroyed with its
        button while it runs takes the program down."""
        b = self.b_updates
        thread = getattr(b, "_thread", None) if b is not None else None
        if thread is not None and thread.isRunning():
            thread.setParent(QApplication.instance())
            thread.done.connect(_remember_update_states)
            thread.finished.connect(thread.deleteLater)
            _CHECKS.append(thread)
        super().done(result)

    # ---- what is in the list
    def _manual(self) -> None:
        from .manual import show_manual                          # noqa: PLC0415
        show_manual(self, "opening_images")

    def add_paths(self, paths, remember: bool = True) -> None:
        paths = [Path(p) for p in paths]
        if remember:
            self._added += paths
        for p in paths:
            if p.is_dir():
                # scans under it (not the slide folders made of images before: their images are listed instead)
                for f in A.find_slide_folders(p):
                    if not (f / importing.MARK).exists():
                        self._add(f, "scan")
                if not any(p.glob("stitched_ch*.tif")):         # and the images in it
                    self._add_images(sorted((x for x in p.iterdir() if x.is_file() and readers.supported(x)),
                                            key=natural_key))
            elif p.is_file() and A.is_stitched_file(p):
                self._add(p.parent, "scan")
            elif p.is_file() and readers.supported(p):
                self._add_images([p])
        if self._unread:
            QMessageBox.warning(self, "Images", "Could not read:\n\n" + "\n\n".join(self._unread))
            self._unread = []
        if self._apart:
            QMessageBox.information(self, "Images", "These files are named as the channels of one image, but are "
                                    "listed apart:\n\n" + "\n\n".join(self._apart))
            self._apart = []
        self._update()

    def _add_images(self, files: list) -> None:
        """Image files, in order: those of one image saved a channel each as that image (when so chosen)."""
        if not self.chk_groups.isChecked():
            for f in files:
                self._add(f, "image")
            return
        groups, _rest = importing.channel_groups(files)
        where = {Path(next(iter(g.files.values()))): g for g in groups}
        inside = {Path(f) for g in groups for f in g.files.values()}
        for f in files:
            f = Path(f)
            if f in where:
                g = where[f]
                sc, why = importing.check_channel_group(g)
                if sc is not None:
                    self._add_group(g, sc)
                    continue
                self._apart.append(f"{g.name} ({', '.join(g.files)}): {why}")
                for x in g.files.values():
                    self._add(Path(x), "image")
            elif f not in inside:
                self._add(f, "image")

    def _add_group(self, g, sc) -> None:
        folder = importing.channel_group_folder(g)
        key = f"{folder.resolve()}|channels"
        if self._has(key):
            return
        size = f"{sc.shape[1]} x {sc.shape[0]}"
        px = f"{sc.um_per_px:.3g} µm/pixel" if sc.um_per_px else "pixel size not in the files"
        self._item(f"{g.name}    {size}, {px}, channels {', '.join(sc.channels)}, one file each", key, "channels",
                   sc.um_per_px, 0, sc, folder.resolve() in self._existing,
                   "\n".join(f"{n}: {f}" for n, f in g.files.items()))
        it = self.list.item(self.list.count() - 1)
        it.setData(FILES, {n: str(f) for n, f in g.files.items()})

    def _regroup(self, on: bool) -> None:
        """List everything again, with files of one image's channels together or apart."""
        AW._settings().setValue("atlas/import_channel_files", bool(on))
        unticked = {self.list.item(i).data(KEY) for i in range(self.list.count())
                    if self.list.item(i).checkState() != Qt.Checked}
        self.list.clear()
        self.add_paths(list(self._added), remember=False)
        for i in range(self.list.count()):
            if self.list.item(i).data(KEY) in unticked:
                self.list.item(i).setCheckState(Qt.Unchecked)

    def _has(self, key: str) -> bool:
        return any(self.list.item(i).data(KEY) == key for i in range(self.list.count()))

    def _add(self, path: Path, kind: str) -> None:
        if kind == "scan":
            key = str(path.resolve())
            if self._has(key):
                return
            from .compose import channel_of, pixel_size_of     # noqa: PLC0415
            files = sorted(path.glob("stitched_ch*.tif"))
            chans = [channel_of(x) or A._channel_name(x) for x in files]
            um = pixel_size_of(files[0]) if files else None
            px = f"{um:.3g} µm/pixel" if um else "pixel size not in the files"
            self._item(f"{path.parent.name}/{path.name}    scanned area, {px}, channels {', '.join(chans)}", key, kind, um,
                       0, None, path.resolve() in self._existing, str(path))
            return
        if self._has(f"{path.resolve()}|0"):
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            found = readers.scenes(path)
        except Exception as exc:                                # noqa: BLE001
            self._unread.append(str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        for sc in found:
            name = path.name + (f"  [{sc.name}]" if len(found) > 1 else "")
            size = f"{sc.shape[1]} x {sc.shape[0]}"
            px = f"{sc.um_per_px:.3g} µm/pixel" if sc.um_per_px else "pixel size not in the file"
            stack = f", {sc.planes} planes (projected)" if sc.planes > 1 else ""
            done = importing.slide_folder(path, sc.index).resolve() in self._existing
            self._item(f"{name}    {size}, {px}, channels {', '.join(sc.channels)}{stack}",
                       f"{path.resolve()}|{sc.index}", kind, sc.um_per_px, sc.index, sc, done, str(path))

    def _item(self, text, key, kind, px, scene, info, done, tip) -> None:
        it = QListWidgetItem(text + ("    (already in the series)" if done else ""))
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Unchecked if done else Qt.Checked)
        it.setData(KEY, key)
        it.setData(KIND, kind)
        it.setData(PX, px)
        it.setData(SCENE, scene)
        it.setData(INFO, info)
        it.setData(TEXT, it.text())
        if px:                                                  # set for it before, in place of its own
            it.setData(SET, (importing.corrected_px if kind in IMAGES else importing.scan_px)(self._folder_of(it)))
        it.setToolTip(tip)
        self.list.addItem(it)

    @staticmethod
    def _folder_of(it) -> Path:
        """The folder an image's slide is made in, or a scanned area's own."""
        path = Path(it.data(KEY).rsplit("|", 1)[0])
        return path if it.data(KIND) in ("channels", "scan") else importing.slide_folder(path, int(it.data(SCENE)))

    def _own_toggled(self, on: bool) -> None:
        self._own_touched = True
        self.sp_own.setEnabled(on)
        self._update()

    def _set_px(self, it):
        """The pixel size an image is given in place of its file's own, or None."""
        own = it.data(PX)
        if not own:
            return None
        v = float(self.sp_own.value()) if self.chk_own.isChecked() else None if self._own_touched else it.data(SET)
        return v if v and abs(v - own) > max(1e-4 * own, 5.1e-5) else None      # (the spin box has four decimals)

    def _px(self, it) -> float:
        """The pixel size an image is imported with, before any shrinking."""
        return self._set_px(it) or it.data(PX) or float(self.sp_px.value())

    def _label(self) -> None:
        """Each image's line with the pixel size it will have, and its file's when that is another."""
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i)
            if not it.data(PX):
                continue
            text, v = it.data(TEXT), self._set_px(it) if it.checkState() == Qt.Checked else it.data(SET)
            if v:
                own = f", {it.data(PX):.3g} µm/pixel, channels "
                head, sep, tail = text.rpartition(own)
                if sep:
                    text = f"{head}, {v:.4g} µm/pixel (file says {it.data(PX):.4g}), channels {tail}"
            if text != it.text():
                it.setText(text)
        self.list.blockSignals(False)

    def accept(self) -> None:
        """Opening: asked first when slides were registered at another pixel size, since that work no longer fits."""
        self.sp_own.interpretText()
        self.sp_px.interpretText()
        k = int(self.cmb_shrink.currentData())
        ticked = self._ticked()
        scans = [it for it in ticked if self._corrects_scan(it)]
        # an open window would save its registration, made at the old size, over the new one's
        shown = {Path(e.folder).resolve() for w in QApplication.topLevelWidgets() if w.isVisible()
                 for e in getattr(w, "entries", None) or []}
        busy = [f"{f.parent.name}/{f.name}" for it in scans for f in [self._folder_of(it)] if f.resolve() in shown
                and not self._same_as_set(it)]
        if busy:
            QMessageBox.information(self, "Another pixel size", f"Open in a window now: {', '.join(busy)}.\n\nClose the "
                                    "window, then open the scan again with the new pixel size.")
            return
        old = [it for it in ticked if (it.data(KIND) in IMAGES or it in scans) and importing.outdated_registration(
            self._folder_of(it), self._px(it) * (k if it.data(KIND) in IMAGES else 1)) is not None]
        if old:
            one = len(old) == 1
            if QMessageBox.question(
                    self, "Another pixel size",
                    f"{len(old)} of these slides {'was' if one else 'were'} registered to the atlas at another pixel "
                    f"size.\n\nAt the new size {'its' if one else 'their'} sections are found and placed again. The "
                    "earlier registration is kept in the same folder, under another name.\n\nGo on?") != QMessageBox.Yes:
                return
        super().accept()

    def _corrects_scan(self, it) -> bool:
        """A scanned area whose pixel size is given here, or was before. Any other scan is opened as it is."""
        return it.data(KIND) == "scan" and bool(self._set_px(it) or it.data(SET))

    def _same_as_set(self, it) -> bool:
        v, was = self._set_px(it), it.data(SET)
        return abs((v or 0.0) - (was or 0.0)) < 1e-6

    def _ticked(self) -> list:
        return [self.list.item(i) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _update(self) -> None:
        ticked = self._ticked()
        images = [it for it in ticked if it.data(KIND) in IMAGES]
        self.box.setVisible(bool(images))
        self.row_px.setVisible(any(not it.data(PX) for it in images))
        self.row_own.setVisible(any(it.data(PX) for it in ticked))
        first = next((it for it in ticked if it.data(PX)), None)
        if first is not None and not self.chk_own.isChecked():  # shows the first image's, and starts from it when ticked
            self.sp_own.blockSignals(True)
            self.sp_own.setValue(self._set_px(first) or float(first.data(PX)))
            self.sp_own.blockSignals(False)
        self._label()
        if images:
            first = images[0].data(INFO)
            if tuple(first.channels) != self._table_for:
                self._fill_table(first)
            others = sum(1 for it in images if tuple(it.data(INFO).channels) != self._table_for)
            self.lbl_channels.setText(f"{others} of the images have other channels: all of theirs are kept, as named "
                                      "in the file." if others else "")
            self.lbl_channels.setVisible(bool(others))
            largest = max(images, key=lambda it: it.data(INFO).shape[0] * it.data(INFO).shape[1])
            big, big_px = largest.data(INFO), self._set_px(largest) or largest.data(PX)
            if not self._shrink_touched:
                want = importing.suggest_shrink(big.shape, big_px)
                self.cmb_shrink.blockSignals(True)
                self.cmb_shrink.setCurrentIndex(max(0, self.cmb_shrink.findData(want)))
                self.cmb_shrink.blockSignals(False)
            k = int(self.cmb_shrink.currentData())
            mb = big.shape[0] * big.shape[1] / (k * k) * 2 * max(1, len(big.channels)) / 1e6
            px = f", {big_px * k:.3g} µm/pixel" if big_px else ""
            self.lbl_size.setText(f"the largest: {big.shape[1] // k} x {big.shape[0] // k}{px}, {mb:,.0f} MB on disk")
        ok = self.buttons.button(QDialogButtonBox.Ok)
        one = bool(self.cmb_kind.currentData()) and bool(images)
        noun = "section" if one and len(images) == len(ticked) else "slide"
        ok.setText(f"Open {len(ticked)} {noun}{'s' if len(ticked) != 1 else ''}" if ticked else "Open")
        ok.setEnabled(bool(ticked))

    def _fill_table(self, sc) -> None:
        self._table_for = tuple(sc.channels)
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(sc.channels))
        for r, name in enumerate(sc.channels):
            a = QTableWidgetItem(name)
            a.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            a.setCheckState(Qt.Checked)
            self.tbl.setItem(r, 0, a)
            self.tbl.setItem(r, 1, QTableWidgetItem(name))
        self.tbl.blockSignals(False)
        self._fill_reg()

    def _fill_reg(self) -> None:
        """The kept channels, by their new names, to choose the one the sections are found and placed by."""
        choice = self.channel_choice() or {c: c for c in self._table_for}
        names = list(choice.values())
        was = self.cmb_reg.currentText()
        self.cmb_reg.blockSignals(True)
        self.cmb_reg.clear()
        self.cmb_reg.addItems(names)
        self.cmb_reg.setCurrentText(was if was in names else importing.guess_registration_channel(names))
        self.cmb_reg.blockSignals(False)

    def channel_choice(self):
        """{the file's channel: its new name} for images with the table's channels, or None when nothing was
        changed (all kept, as named)."""
        out, changed = {}, False
        for r in range(self.tbl.rowCount()):
            old = self.tbl.item(r, 0).text()
            new = readers.clean_names([self.tbl.item(r, 1).text()], 1)[0]
            if self.tbl.item(r, 0).checkState() != Qt.Checked:
                changed = True
                continue
            if new in out.values():
                new = f"{new}-{r + 1}"
            out[old] = new
            changed = changed or new != old
        return out if changed and out else None

    def _move(self, d: int) -> None:
        i = self.list.currentRow()
        j = i + d
        if 0 <= i < self.list.count() and 0 <= j < self.list.count():
            it = self.list.takeItem(i)
            self.list.insertItem(j, it)
            self.list.setCurrentRow(j)

    def _tick_all(self, on: bool) -> None:
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def _pick_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "A folder of images or scans", self._start)
        if chosen:
            self._start = chosen
            self.add_paths([chosen])

    def _pick_images(self) -> None:
        files, _f = QFileDialog.getOpenFileNames(
            self, "Images of slides or sections", self._start,
            "Microscope images (" + " ".join("*" + x for x in readers.SUFFIXES) + ");;All files (*)")
        if files:
            self._start = str(Path(files[0]).parent)
            self.add_paths(sorted(files, key=natural_key))

    def dragEnterEvent(self, event) -> None:                    # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:                         # noqa: N802
        self.add_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    # ---- the answer
    def chosen(self) -> list:
        """The ticked slides' folders, in order - an image made a slide first. Reports the ones that could not be
        made."""
        out, failed = [], []
        s = AW._settings()
        one = bool(self.cmb_kind.currentData())
        s.setValue("atlas/import_um_per_px", float(self.sp_px.value()))
        s.setValue("atlas/import_one_section", one)
        if not one:
            s.setValue("atlas/reading_order", self.cmb_order.currentData())
        ticked = self._ticked()
        images = [it for it in ticked if it.data(KIND) in IMAGES]
        choice = self.channel_choice()
        dlg = None
        if images:
            dlg = ProgressDialog("Reading the images...", "Cancel", 0, len(images), self)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(400)
        n = 0
        for it in ticked:
            if it.data(KIND) == "scan":
                if self._corrects_scan(it):
                    try:
                        importing.set_scan_px(self._folder_of(it), self._set_px(it))
                    except OSError as exc:
                        failed.append(f"{it.data(KEY)}: {exc}")
                        continue
                out.append(Path(it.data(KEY)))
                continue
            path = Path(it.data(KEY).rsplit("|", 1)[0])
            sc = it.data(INFO)
            shown = sc.name if it.data(KIND) == "channels" else path.name
            dlg.setLabelText(f"Reading {shown} ({n + 1} of {len(images)})...")
            dlg.setValue(n)
            QApplication.processEvents()
            if dlg.wasCanceled():
                break
            try:
                if it.data(KIND) == "channels":
                    out.append(importing.import_channel_files(
                        it.data(FILES), path, it.data(PX) or float(self.sp_px.value()),
                        shrink=int(self.cmb_shrink.currentData()),
                        channels=choice if tuple(sc.channels) == self._table_for else None, one_section=one,
                        um_per_px_set=self._set_px(it)))
                    n += 1
                    continue
                out.append(A.slide_from_image(
                    path, it.data(PX) or float(self.sp_px.value()), scene=int(it.data(SCENE)),
                    shrink=int(self.cmb_shrink.currentData()),
                    channels=choice if tuple(sc.channels) == self._table_for else None,
                    one_section=one, brightfield=self.cmb_bright.currentData(),
                    um_per_px_set=self._set_px(it)))
            except Exception as exc:                            # noqa: BLE001
                AW.log.exception("import of %s failed", path)
                failed.append(f"{path.name}: {exc}")
            n += 1
        if dlg is not None:
            dlg.setValue(len(images))
        made = [f for f in out if (Path(f) / importing.MARK).exists()]
        if made:                                                # the channel the window finds and places by
            written = importing.read_mark(made[0]).get("written") or []
            reg = importing.TISSUE if importing.TISSUE in written else self.cmb_reg.currentText()
            if reg in written:
                s.setValue("atlas/auto_channel", reg)
        if failed:
            QMessageBox.warning(self, "Images", "Could not make slides of:\n\n" + "\n\n".join(failed))
        return out


def pick_slides(parent, title: str, start_dir, existing=(), paths=()) -> list:
    """SlidePicker shown: the chosen slides' folders, or [] if canceled."""
    dlg = SlidePicker(parent, title, start_dir, existing, paths)
    if dlg.b_updates is not None and UPDATE_STATES is None:    # a newer DEPTH? (at most once a day, in the background)
        dlg.b_updates.schedule_check()
    if dlg.exec() != QDialog.Accepted:
        return []
    return dlg.chosen()
