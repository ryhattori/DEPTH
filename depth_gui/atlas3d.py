"""A brain rebuilt from its registered sections, explored in the atlas's space.

Three slices through the brain - coronal, sagittal and horizontal - meet at one point, the crosshair:
click in any of them to move it, and the other two follow. The view in the plane the series was cut in
shows the original sections themselves, at full resolution as you zoom in, with the atlas's outlines as
they were registered; the other two are cut through the rebuilt volume (atlas.reconstruct), where between
sections the resolution is the series' spacing. The fourth view shows the rebuilt brain in 3-D - drawn by
the graphics card through Qt Graphs (Direct3D on Windows) - with the atlas's outline of the brain and of
any region picked out. Where that cannot be drawn, Open in napari shows it instead.

Hovering names the region under the pointer and reads every channel there; a right-click picks the
region out (in every view, and in 3-D), or a region can be found by name - Ctrl+right-click (or "Pick several")
adds regions to those picked out, together one area (each in a color of its own in 3-D). The volume can be saved for
Fiji, napari or brainrender.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QGuiApplication, QIcon, QImage, QPainter, QPen, QPixmap, QTransform,
                           QVector3D)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QCheckBox, QComboBox, QCompleter, QFileDialog, QFormLayout, QGraphicsItem, QGraphicsSimpleTextItem,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QToolButton,
    QApplication, QDialog, QDialogButtonBox, QDoubleSpinBox, QLineEdit, QSlider, QSplitter, QVBoxLayout, QWidget,
)

from . import atlas as A
from . import atlaswindow as AW
from .atlaswindow import DETAIL_MAX_PX, NameLabels, Worker, _qimage, _settings, composite_rgb8, descendants
from .widgets import ImageView, ProgressDialog, row

log = logging.getLogger("fathomscan")

# For each view: the atlas axis it is cut across, and the axes down its rows and along its columns.
PANELS = {"coronal": (0, 1, 2), "sagittal": (2, 1, 0), "horizontal": (1, 0, 2)}
# The sides of each view, as top, bottom, left, right: dorsal/ventral, anterior/posterior, the animal's
# right/left (the views keep the atlas's own orientation: the animal's left on the right of the screen).
EDGES = {"coronal": ("D", "V", "R", "L"), "sagittal": ("D", "V", "A", "P"), "horizontal": ("A", "P", "R", "L")}
AXIS_NAMES = ("AP", "DV", "ML")
# What the three views show (12 Nov 2026, user): a slice through the crosshair, or the mean or the brightest of
# every slice along the view's axis - where something lies in all three directions at once (an injection's extent).
VIEW_MODES = [("A slice through the crosshair", "slice"), ("Mean along the axis", "mean"),
              ("Brightest along the axis", "max")]
TEXTURE_MAX = 192                 # the 3-D view's volume is at most this many voxels along its longest side
NATIVE_UM = 8.0                   # the original sections' pixels in their view, before zooming in
FULL_MAX_PX = 400_000_000         # Save image at full resolution: the most scan pixels an image is made of (~2 GB to draw)
FULL_OUTLINE_UM = 2.0             # ... its outlines worked out on this grid (finer: lines of millions of steps)


def _block_mean3d(data: np.ndarray, f: int, out: Optional[np.ndarray] = None) -> np.ndarray:
    """A volume shrunk f times along every axis: each f x f x f block's mean over its filled voxels (float32,
    into `out` if given)."""
    nz, ny, nx = data.shape
    oy, ox = -(-ny // f), -(-nx // f)
    if out is None:
        out = np.zeros((-(-nz // f), oy, ox), np.float32)
    if f <= 1:
        out[...] = data
        return out
    kern = A._kernels()
    if kern is not None and data.dtype == np.uint16 and f ** 3 * 65535 < 2 ** 24:
        # whole numbers summed - exactly, as the float32 sums below are while they stay below 2^24
        kern.block_mean3d(np.ascontiguousarray(data), int(f), out)
        return out
    for k, z in enumerate(range(0, nz, f)):
        blk = np.asarray(data[z:z + f], np.float32)
        s = blk.sum(0)
        c = (blk > 0).sum(0).astype(np.float32)
        s = np.pad(s, ((0, oy * f - ny), (0, ox * f - nx)))
        c = np.pad(c, ((0, oy * f - ny), (0, ox * f - nx)))
        s = s.reshape(oy, f, ox, f).sum((1, 3))
        c = c.reshape(oy, f, ox, f).sum((1, 3))
        out[k] = s / np.maximum(c, 1.0)
    return out


PICK_COLOURS = [(255, 220, 0), (255, 64, 200), (0, 220, 255), (255, 140, 0), (120, 255, 60), (170, 110, 255),
                (255, 90, 90), (0, 160, 255)]   # the regions picked out, in the order picked (atlases without colors)
HINT_PICK = "Right-click a region in any view to pick it out; Ctrl+right-click adds more."


class SliceView(ImageView):
    """One slice through the brain, with the crosshair. A click (without dragging) moves the crosshair,
    a right-click picks out the region under it, Page Up/Down or Shift and the wheel step the slice."""
    clicked = Signal(float, float)
    right_clicked = Signal(float, float)
    hovered = Signal(float, float)
    stepped = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._down = None
        pen = QPen(QColor(90, 225, 255, 210))
        pen.setCosmetic(True)
        pen.setWidth(0)
        self._h = self.scene().addLine(0, 0, 0, 0, pen)
        self._v = self.scene().addLine(0, 0, 0, 0, pen)
        for ln in (self._h, self._v):
            ln.setZValue(6)
            ln.setVisible(False)
        # The picture kept as drawn on screen: each slider move redraws the whole view (a crosshair moves), and
        # an original section's large picture was rescaled smoothly every time - 20-30 ms a move (2026-10-15).
        self._item.setCacheMode(QGraphicsItem.DeviceCoordinateCache)
        self.names = NameLabels(self)
        self._edges: list = []
        self._edge_rect = None

    def _unsaved(self) -> list:
        return [self._h, self._v]                               # the crosshair: on screen, not in saved pictures

    def set_cross(self, x: float, y: float) -> None:
        r = self.sceneRect()
        self._h.setLine(r.left(), y, r.right(), y)
        self._v.setLine(x, r.top(), x, r.bottom())
        for ln in (self._h, self._v):
            ln.setVisible(True)

    def set_edges(self, letters: tuple) -> None:
        """Name the image's sides (top, bottom, left, right)."""
        r = self.sceneRect()
        if self._edge_rect == (r, letters):
            return
        self._edge_rect = (r, letters)
        for it in self._edges:
            self.scene().removeItem(it)
        self._edges = []
        font = QFont()
        font.setPointSizeF(9.0)
        font.setBold(True)
        spots = [(r.center().x(), r.top(), 0.5, 0.0), (r.center().x(), r.bottom(), 0.5, 1.0),
                 (r.left(), r.center().y(), 0.0, 0.5), (r.right(), r.center().y(), 1.0, 0.5)]
        for text, (x, y, ax, ay) in zip(letters, spots):
            it = QGraphicsSimpleTextItem(text)
            it.setFont(font)
            it.setBrush(QBrush(QColor(200, 210, 220, 220)))
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            b = it.boundingRect()
            dx = -ax * b.width() + (5 if ax == 0.0 else -5 if ax == 1.0 else 0)
            dy = -ay * b.height() + (3 if ay == 0.0 else -3 if ay == 1.0 else 0)
            it.setTransform(QTransform.fromTranslate(dx, dy))
            it.setPos(x, y)
            it.setZValue(8)
            self.scene().addItem(it)
            self._edges.append(it)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._down = event.position()
        elif event.button() == Qt.RightButton:
            p = self.mapToScene(event.position().toPoint())
            self.right_clicked.emit(p.x(), p.y())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._down is not None:
            moved = (event.position() - self._down).manhattanLength()
            self._down = None
            if moved < 4:
                p = self.mapToScene(event.position().toPoint())
                self.clicked.emit(p.x(), p.y())
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event) -> None:
        p = self.mapToScene(event.position().toPoint())
        self.hovered.emit(p.x(), p.y())
        super().mouseMoveEvent(event)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.ShiftModifier:
            d = event.angleDelta().y() or event.angleDelta().x()
            if d:
                self.stepped.emit(1 if d < 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_PageUp, Qt.Key_PageDown):
            self.stepped.emit(-1 if event.key() == Qt.Key_PageUp else 1)
            event.accept()
            return
        super().keyPressEvent(event)


def _save_button(tip: str, text: str = "Save view...") -> QToolButton:
    """A small save button for a view's title row, drawn as a button (widgets.py: saveImageButton) - a bare 'Save...'
    in the title's text did not look like one (17 Dec 2026, user)."""
    b = QToolButton()
    b.setText(text)
    b.setObjectName("saveImageButton")
    b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def _full_rgb(st: dict, region: tuple, step: int, look: dict, state: dict) -> Optional[tuple]:
    """An original section (st: BrainExplorer._native_read) at the scan's own pixels over `region` (x0, y0, x1, y1 in
    its view's pixels, `step` scan pixels each), as its view draws it (`look`: BrainExplorer._look): (QImage, the
    atlas's labels on a FULL_OUTLINE_UM grid for its outlines, or None) - flipped as shown. Read in strips; state's
    "done" the rows read, its "cancel" polled (None then). Safe on any thread."""
    x0, y0, x1, y1 = region
    it = st["item"]
    slide, sec = it.slide, it.section
    ix0, ix1 = (st["width"] - x1, st["width"] - x0) if st["flip"] else (x0, x1)
    r0, c0 = sec.box[0], sec.box[1]
    R0, C0, R1, C1 = r0 + y0 * step, c0 + ix0 * step, r0 + y1 * step, c0 + ix1 * step
    placement, half, um = sec.placement, (st["hx"], st["hy"]), slide.um_per_px
    H, W = R1 - R0, C1 - C0
    xs = (np.arange(W) + (C0 - c0) + 0.5) * um - half[0]
    rows = max(64, int(8_000_000 // max(W, 1)))
    rgb = np.zeros((H, W, 3), np.uint8)                         # black past the scan's edge (the frame may pass it)
    for a in range(0, H, rows):
        if state.get("cancel"):
            return None
        b = min(H, a + rows)
        crops = [slide.crop(ch, R0 + a, R0 + b, C0, C1, 1) for ch in look["chans"]]
        ys = (np.arange(a, b) + (R0 - r0) + 0.5) * um - half[1]
        labels, _h = A.plane_labels(placement, look["atlas"], xs, ys, half)
        got = composite_rgb8(crops, look["colours"], look["ranges"](st), labels, look["at"], look["rmode"],
                             look["alpha"], look["sel"], None, (b - a, W))
        rgb[a:a + got.shape[0], :got.shape[1]] = got[:b - a, :W]
        state["done"] = state.get("base", 0) + b
    lines = None
    if look["mode"] == "Outlines":
        o = max(1, int(round(FULL_OUTLINE_UM / um)))
        xo = (np.arange(0, W, o) + (C0 - c0) + o / 2.0) * um - half[0]
        yo = (np.arange(0, H, o) + (R0 - r0) + o / 2.0) * um - half[1]
        lines, _h = A.plane_labels(placement, look["atlas"], xo, yo, half)
    if st["flip"]:
        rgb = rgb[:, ::-1]
        lines = None if lines is None else lines[:, ::-1]
    return _qimage(np.ascontiguousarray(rgb)), lines


def save_section(path, st: dict, look: dict, full: bool, caption: str = "", state: Optional[dict] = None) -> Optional[bool]:
    """section_picture into `path` - PNG or TIFF, or a PDF or SVG: the section's picture embedded with its own pixels,
    the atlas's outlines, the caption and the scale bar as lines and text. None if canceled, else whether written."""
    path = str(path)
    ext = path.rsplit(".", 1)[-1].lower()
    if ext not in ("pdf", "svg"):
        img = section_picture(st, look, full, caption, state)
        return None if img is None else img.save(path, None, 85 if (full and ext == "png") else -1)
    got = _section_layers(st, look, full, {} if state is None else state)
    if got is None:
        return None
    img, lines, u, um_px = got
    w, h = img.width() * u, img.height() * u
    if ext == "svg":
        from PySide6.QtCore import QRect, QSize                     # noqa: PLC0415
        from PySide6.QtSvg import QSvgGenerator                     # noqa: PLC0415
        dev = QSvgGenerator()
        dev.setFileName(path)
        dev.setSize(QSize(w, h))
        dev.setViewBox(QRect(0, 0, w, h))
        dev.setResolution(96)
    else:
        from PySide6.QtCore import QMarginsF, QSizeF               # noqa: PLC0415
        from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter  # noqa: PLC0415
        dev = QPdfWriter(path)
        dpi = max(96, int(math.ceil(max(w, h) * 72.0 / 14400.0)))  # a page at most 200 inches (PDF readers' limit)
        dev.setResolution(dpi)
        dev.setPageLayout(QPageLayout(QPageSize(QSizeF(w * 72.0 / dpi, h * 72.0 / dpi), QPageSize.Point),
                                      QPageLayout.Portrait, QMarginsF(0, 0, 0, 0)))
    p = QPainter()
    if not p.begin(dev):
        return False
    try:
        _paint_section(p, w, h, img, lines, look, caption, um_px, _name_labels(st, look))
    finally:
        p.end()
    return True


def _section_layers(st: dict, look: dict, full: bool, state: dict) -> Optional[tuple]:
    """(the section's picture, the labels its outlines are drawn from or None, how many times larger it is drawn, the
    micrometers per pixel drawn): section_picture's and save_section's. None if canceled."""
    um = st["item"].slide.um_per_px
    if full:
        step = max(1, int(round(st["upx"] / um)))
        got = _full_rgb(st, (0, 0, st["width"], st["height"]), step, look, state)
        if got is None:
            return None
        img, lines = got
        return img, lines, 1, um
    chans = look["chans"]
    labels = st["labels"]
    rgb = composite_rgb8([st["imgs"][ch] for ch in chans], look["colours"], look["ranges"](st), labels,
                         look["at"], look["rmode"], look["alpha"], look["sel"], None, labels.shape)
    lines = labels if look["mode"] == "Outlines" else None
    if st["flip"]:
        rgb = rgb[:, ::-1]
        lines = None if lines is None else lines[:, ::-1]
    return _qimage(np.ascontiguousarray(rgb)), lines, 4, st["upx"] / 4.0


def _name_labels(st: dict, look: dict) -> Optional[np.ndarray]:
    """The section's labels the way its picture is drawn (mirrored when mounted face down), for the regions' names -
    None when the names are not wanted or no atlas is drawn."""
    if not look.get("names") or look["mode"] == "Off" or look.get("atlas") is None:
        return None
    labels = st["labels"]
    return labels[:, ::-1] if st["flip"] else labels


def _draw_names(p: QPainter, w: int, h: int, labels: np.ndarray, atlas, size_px: float) -> None:
    """The regions' acronyms over a w x h picture of `labels`, as the views write them (NameLabels): each at the
    point of its region furthest from any border, white with a dark edge, where the region holds it. Drawn as
    outlines of the letters, so a PDF or SVG keeps them as vectors."""
    from PySide6.QtGui import QPainterPath                         # noqa: PLC0415
    sx, sy = w / labels.shape[1], h / labels.shape[0]
    need = (size_px * 3.75) ** 2                                   # as the views: 1600 screen pixels for 8 pt
    f = QFont()
    f.setPixelSize(max(1, int(round(size_px))))
    f.setBold(True)
    fm = None
    edge = QPen(QColor(0, 0, 0, 210))
    edge.setWidthF(max(1.0, size_px / 6.0))
    edge.setJoinStyle(Qt.RoundJoin)
    shown = 0
    for n, sid, r, c in AW.NameLabels.spots(labels):
        if n * sx * sy < need or shown >= 300:
            break
        text = atlas.shown(sid)
        if not text or text == "root":
            continue
        path = QPainterPath()
        path.addText(0, 0, f, text)
        b = path.boundingRect()
        path.translate((c + 0.5) * sx - b.center().x(), (r + 0.5) * sy - b.center().y())
        p.strokePath(path, edge)
        p.fillPath(path, QColor(255, 255, 255))
        shown += 1


def _paint_section(p: QPainter, w: int, h: int, img: QImage, lines, look: dict, caption: str, um_px: float,
                   names: Optional[np.ndarray] = None) -> None:
    """The section's picture over w x h, the outlines, the regions' names, caption and scale bar over it (lines and
    text sized to it)."""
    from .widgets import outline_path, scale_bar_length          # noqa: PLC0415
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)
    p.drawImage(QRectF(0, 0, w, h), img)
    p.setRenderHint(QPainter.Antialiasing, True)
    d = max(1.0, min(w, h) / 1200.0)                         # lines and text for the picture's size
    if lines is not None:
        r, g, b = (int(v) for v in AW.LINE_RGB)
        pen = QPen(QColor(r, g, b, int(round(255 * look["alpha"]))))
        pen.setWidthF(max(1.0, AW.LINE_WIDTH * 2 * d))
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(outline_path(lines, w / lines.shape[1], h / lines.shape[0]))
    if names is not None:
        _draw_names(p, w, h, names, look["atlas"], look.get("name_px", 10.0) * d)
    f = QFont()
    f.setPixelSize(int(round(14 * d)))
    p.setFont(f)
    if caption:
        p.setPen(QColor(255, 255, 255))
        p.drawText(QPointF(10 * d, 24 * d), caption)
    length_um, text, _bar = scale_bar_length(um_px, target_px=w / 6.0, min_px=w / 12.0)   # a sixth of its width
    bar = length_um / um_px
    x1, y = w - 16 * d, h - 16 * d
    p.fillRect(QRectF(x1 - bar, y - 5 * d, bar, 5 * d), QColor(255, 255, 255))
    p.setPen(QColor(255, 255, 255))
    p.drawText(QPointF(x1 - p.fontMetrics().horizontalAdvance(text), y - 9 * d), text)


def parse_sections(text: str, numbers) -> list:
    """The section numbers `text` names among `numbers`, in their order: "" or "all" is every one; otherwise numbers
    and ranges, "1-5, 8 12". Raises ValueError, naming what it could not read or what is not among them."""
    have = list(numbers)
    text = text.strip()
    if not text or text.lower() == "all":
        return have
    want = set()
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*[-\u2013]\s*(\d+)|(\d+)", part)
        if m is None:
            raise ValueError(f"'{part}' is not a section number or a range such as 3-7")
        a, b = (int(m.group(1)), int(m.group(2))) if m.group(3) is None else (int(m.group(3)),) * 2
        want.update(range(min(a, b), max(a, b) + 1))
    got = [n for n in have if n in want]
    if not got:
        span = f"{min(have)}" if min(have) == max(have) else f"{min(have)}-{max(have)}"
        raise ValueError(f"none of the sections named is in this brain (its section{'s are' if len(have) > 1 else ' is'} {span})")
    return got


def section_picture(st: dict, look: dict, full: bool, caption: str = "", state: Optional[dict] = None) -> Optional[QImage]:
    """A whole original section as its view draws it - its channels, the atlas over it, the outlines as lines - with
    `caption` on it and a scale bar: at the scan's own pixels (`full`), or at the view's (NATIVE_UM) drawn 4 times
    larger, its lines smooth. None if canceled. Safe on any thread."""
    state = {} if state is None else state
    got = _section_layers(st, look, full, state)
    if got is None:
        return None
    img, lines, u, um_px = got
    w, h = img.width() * u, img.height() * u
    out = QImage(w, h, QImage.Format_RGB888)
    p = QPainter(out)
    try:
        _paint_section(p, w, h, img, lines, look, caption, um_px, _name_labels(st, look))
    finally:
        p.end()
    dpm = int(round(1e6 / um_px))                               # its pixel size, for programs that read it
    out.setDotsPerMeterX(dpm)
    out.setDotsPerMeterY(dpm)
    return out


class Panel(QWidget):
    """A slice view with its title and the slider that moves it along its axis."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        self.title = QLabel(name.capitalize())
        self.title.setObjectName("readout")
        self.btn_save = _save_button(
            f"Save the {name} view as it is shown - its zoom and position, colors, outlines, names and the regions\n"
            f"picked out - at the pixels it has now (Export's 'Save view...' size): a PNG or TIFF image, or a PDF or SVG with\n"
            f"the outlines, names and scale bar as lines and text.")
        # an original section's: its part on screen read from the scan at its own pixels - only on this button, the
        # reading slow (17 Dec 2026, user)
        self.btn_full = _save_button(
            "Save the original section's part on screen at the scan's full resolution: read from the scan now\n"
            "(some seconds to a minute), one image pixel per scan pixel, the outlines, names and scale bar over\n"
            "it - a PNG or TIFF, or a PDF or SVG with the section embedded and the lines and text as such.",
            "Save full resolution...")
        self.btn_full.setVisible(False)
        self.view = SliceView()
        self.slider = QSlider(Qt.Horizontal)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.title, 1)
        top.addWidget(self.btn_full)
        top.addWidget(self.btn_save)
        lay.addLayout(top)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.slider)
        self.labels = None                 # the atlas's labels at the view's pixels
        self.values = None                 # each channel's values at the view's pixels
        self.look = None                   # what its picture shows: it is drawn again only when this changes



    def set_title(self, text: str) -> None:
        if self.title.text() != text:
            self.title.setText(text)

    def set_slider(self, hi: int, value: int) -> None:
        """Its range 0..hi and its value - touched only when they change: set on every redraw, they had the
        window restyled and laid out again at each slider move (2026-10-15)."""
        sl = self.slider
        if sl.maximum() == hi and sl.minimum() == 0 and sl.value() == value:
            return
        sl.blockSignals(True)
        if sl.maximum() != hi or sl.minimum() != 0:
            sl.setRange(0, hi)
        if sl.value() != value:
            sl.setValue(value)
        sl.blockSignals(False)

class Brain3DView(QWidget):
    """The rebuilt brain drawn in 3-D by the graphics card (Qt Graphs), or a note saying why it cannot be."""

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        self.title = QLabel("3D")
        self.title.setObjectName("readout")
        self.btn_save = _save_button("Save the 3D view as it is shown, as a PNG or TIFF image (Export's 'Save view...' size).")
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.title, 1)
        top.addWidget(self.btn_save)
        lay.addLayout(top)
        self.graph = None
        self.item = None
        self.available = False
        reason = ""
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            reason = "Drawing in 3D needs a screen, and this session has none."
        else:
            try:
                from PySide6.QtGraphs import QtGraphs3D                    # noqa: PLC0415
                from PySide6.QtGraphsWidgets import Q3DScatterWidgetItem    # noqa: PLC0415
                from PySide6.QtQuickWidgets import QQuickWidget              # noqa: PLC0415
                self.quick = QQuickWidget()
                self.quick.setResizeMode(QQuickWidget.SizeRootObjectToView)
                # owned by this view (Qt deletes it with the view, before the widget it draws into): owned by
                # Python, it outlived the application and aborted Python as it exited (2026-10-16)
                self.graph = Q3DScatterWidgetItem(self)
                self.graph.setWidget(self.quick)            # first: the graph cannot be touched before it has one
                theme = self.graph.activeTheme()
                theme.setGridVisible(False)
                theme.setLabelsVisible(False)
                theme.setPlotAreaBackgroundVisible(False)
                theme.setBackgroundVisible(True)
                theme.setBackgroundColor(QColor(13, 17, 23))
                self.graph.setShadowQuality(QtGraphs3D.ShadowQuality.None_)
                self.graph.setSelectionMode(QtGraphs3D.SelectionFlag.None_)
                self.graph.setDragButton(Qt.LeftButton)
                self.graph.setCameraPreset(QtGraphs3D.CameraPreset.IsometricLeftHigh)
                lay.addWidget(self.quick, 1)
                self.available = True
            except Exception as exc:                                        # noqa: BLE001
                log.warning("atlas: no 3-D view: %s", exc)
                reason = f"Drawing in 3D is not available here ({exc})."
        self.btn_save.setEnabled(self.available)
        if not self.available:
            note = QLabel(reason + "\n\n'Open in napari' shows the brain in 3D instead.")
            note.setWordWrap(True)
            note.setAlignment(Qt.AlignCenter)
            note.setObjectName("hint")
            lay.addWidget(note, 1)
        hint = QLabel("Drag to turn it, scroll to zoom. The frames are the three slices.")
        hint.setObjectName("hint")
        lay.addWidget(hint)

    def picture(self, k: float = 1.0) -> Optional[QImage]:
        """The 3D view as drawn now - k times its size on screen, drawn again by the graphics card at that size -
        without the slices' frames (on screen only), or None where it cannot be drawn."""
        if not self.available:
            return None
        frames = self.item is not None and self.item.drawSliceFrames()
        if frames:
            self.item.setDrawSliceFrames(False)
        try:
            return self._picture(k)
        finally:
            if frames:
                self.item.setDrawSliceFrames(True)

    def _picture(self, k: float) -> Optional[QImage]:
        if k == 1.0:
            return self.quick.grabFramebuffer()
        from PySide6.QtCore import QEventLoop, QSize                 # noqa: PLC0415
        size = QSize(int(round(self.quick.width() * k)), int(round(self.quick.height() * k)))
        try:
            res = self.graph.renderToImage(size)
            if res is None:
                raise RuntimeError("nothing rendered")
            loop = QEventLoop()
            res.ready.connect(loop.quit)
            QTimer.singleShot(8000, loop.quit)
            loop.exec()
            img = res.image()
            if img.isNull():
                raise RuntimeError("an empty picture")
            return img
        except Exception as exc:                                    # noqa: BLE001 - the screen's then
            log.warning("atlas: the 3D view not drawn again larger (%s): as on screen", exc)
            return self.quick.grabFramebuffer()

    def set_volume(self, rgba: np.ndarray, extent_mm: tuple) -> None:
        """Show an RGBA volume (z, y, x, 4: along AP, DV, ML) spanning extent_mm (AP, DV, ML)."""
        if not self.available:
            return
        from PySide6.QtGraphs import QCustom3DVolume                        # noqa: PLC0415
        nap, ndv, nml, _ = rgba.shape
        # One texture slice per coronal plane, front to back; its rows dorsal to ventral, its columns the
        # animal's right to left. Qt Graphs' front view then sees the brain as from the animal's front:
        # dorsal up, its left on the right, the back away from the viewer. The volume shader reads the
        # bytes in R, G, B, A order, whatever QImage's ARGB32 means by them, so they go in as they are.
        data = np.ascontiguousarray(rgba)
        images = [QImage(data[k].data, nml, ndv, 4 * nml, QImage.Format_ARGB32).copy() for k in range(nap)]
        if self.item is not None:
            self.graph.removeCustomItem(self.item)
            self.item = None
        item = QCustom3DVolume()
        item.setTextureFormat(QImage.Format_ARGB32)
        item.createTextureData(images)
        d, h, w = extent_mm                                                 # AP, DV, ML
        # Qt Graphs (6.11) crashes drawing an axis shorter than 1: one section's volume, 0.84 mm from front to
        # back, took the program down (17 Dec 2026; anything under 1.0 did, a 0.03 mm one drew once scaled). The
        # axes' units are only this volume's, so all three are scaled alike until the shortest is 1: the same picture.
        k = max(1.0, 1.0 / max(min(d, h, w), 1e-6))
        d, h, w = d * k, h * k, w * k
        self.graph.axisX().setRange(0.0, w)
        self.graph.axisY().setRange(-h, 0.0)
        self.graph.axisZ().setRange(0.0, d)
        item.setScalingAbsolute(False)
        item.setScaling(QVector3D(w, h, d))
        item.setPosition(QVector3D(w / 2, -h / 2, d / 2))
        item.setUseHighDefShader(True)
        item.setPreserveOpacity(True)
        item.setDrawSliceFrames(True)
        item.setSliceFrameColor(QColor(90, 225, 255))
        self.graph.setAspectRatio(max(w, d) / max(h, 1e-6))
        self.graph.setHorizontalAspectRatio(w / max(d, 1e-6))
        self.graph.addCustomItem(item)
        if not getattr(self, "_zoomed", False):                # the first time only: later, the user's view stays
            self._zoomed = True
            self.graph.setCameraZoomLevel(150.0)
        self.item = item

    def set_slices(self, ap: int, dv: int, ml: int) -> None:
        """Frame the slices through voxel (ap, dv, ml) of the volume as given to set_volume."""
        if self.item is not None:
            self.item.setSliceIndices(int(ml), int(dv), int(ap))

    def reset(self) -> None:
        if self.graph is not None:
            from PySide6.QtGraphs import QtGraphs3D                         # noqa: PLC0415
            self.graph.setCameraPreset(QtGraphs3D.CameraPreset.IsometricLeftHigh)
            self.graph.setCameraZoomLevel(150.0)


# How often a rebuild's progress bar is updated, at most (seconds).
PROGRESS_EVERY_S = 0.25


_LAST_VOLUME: dict = {}           # the brain last rebuilt in this process: {key: Volume}, one at most


def _volume_key(items: list, atlas, chans, voxel, fill, spacing, tissue, even) -> Optional[str]:
    """What a rebuild depends on - each section's images (their files' size and time), record (placement, pieces,
    frame) and number, and the settings - as a key: a rebuild from the same reuses the volume (the explorer
    opened again with nothing changed: 2-4 s, 2026-10-18). None if it cannot be told."""
    import hashlib                                              # noqa: PLC0415
    try:
        parts = []
        for it in items:
            src = getattr(it.slide, "source", it.slide)
            stamps = []
            for ch in sorted(src.paths):
                st = Path(src.paths[ch]).stat()
                stamps.append([ch, str(src.paths[ch]), st.st_size, st.st_mtime_ns]
                              + ([src.unmix_of(ch)] if getattr(src, "unmix_of", lambda _c: None)(ch) else []))
            parts.append([it.number, it.slide_index, int(src.turn), float(src.um_per_px), stamps, A.real_section(it.section).to_dict()])
        d = [parts, str(getattr(atlas, "folder", atlas)), list(chans), float(voxel), str(fill), float(spacing or 0.0),
             str(tissue), bool(even)]
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
    except Exception:                                           # noqa: BLE001 - rebuilt, then
        return None


# Each section's cells as measured for the explorer's Positive cells, kept while nothing they depend on changes (the
# section's box and placement, its corrected calls, the measuring options): ticking it again, or a new explorer on the
# same series, reads only what changed.
_CELLS_KEPT: dict = {}
CELL_THREADS = 4                       # sections measured side by side (each finds its cells on threads of its own)


def _cells_key(it, opts) -> tuple:
    sec = it.section
    return (id(sec), tuple(sec.box), sec.placement.signature(), tuple(tuple(c) for c in sec.cell_calls), repr(opts))


def measure_cells(items: list, atlas, opts, progress=None) -> list:
    """measure_items' cells (cells_out) of every section, sections side by side on CELL_THREADS threads (the reading
    and the cell finding let go of the interpreter) and each kept (_CELLS_KEPT): a chunk of columns a section with
    cells, in the order of `items`. 2 s a section one after another on the microscope PC (19 Oct 2026)."""
    keys = [_cells_key(it, opts) for it in items]
    todo = [i for i, k in enumerate(keys) if k not in _CELLS_KEPT]
    done = [len(items) - len(todo)]
    lock = threading.Lock()

    def one(i):
        out: list = []
        A.measure_items([items[i]], atlas, opts, None, cells_out=out, cells_out_positive=True)
        _CELLS_KEPT[keys[i]] = out
        with lock:
            done[0] += 1
            if progress is not None:
                progress(done[0], len(items))
    if todo:
        with ThreadPoolExecutor(max(1, min(CELL_THREADS, len(todo))), thread_name_prefix="explorer-cells") as pool:
            list(pool.map(one, todo))
    if len(_CELLS_KEPT) > 4 * max(1, len(items)):              # an older series' let go
        for k in [k for k in _CELLS_KEPT if k not in set(keys)]:
            _CELLS_KEPT.pop(k, None)
    return [c for k in keys for c in _CELLS_KEPT.get(k, [])]


HEAT = "By a measure"                  # the atlas's regions colored by what was measured in them (12 Dec 2026)
HEAT_CMAP = "viridis"                  # dark to bright, even in lightness, and readable to the color-blind
HEAT_NONE = (96, 96, 96)               # a region not measured


def _heat_lut() -> np.ndarray:
    from matplotlib import colormaps                            # noqa: PLC0415 - only when asked for
    return (np.asarray(colormaps[HEAT_CMAP](np.linspace(0.0, 1.0, 256)))[:, :3] * 255.0).round().astype(np.uint8)


class HeatAtlas:
    """The atlas, its regions' colors those of a measure (`values`: {region id: value}, the regions as measured): a
    region measured itself, or the nearest region above it that was (measured at a coarser level), on HEAT_CMAP from
    the 2nd percentile of the values (dark) to the 98th (bright); HEAT_NONE where neither. Everything else is the
    atlas's own."""

    def __init__(self, atlas, values: dict, measure: str):
        self._atlas = atlas
        self.values = {int(k): float(v) for k, v in values.items()}
        self.measure = measure
        v = np.array(list(self.values.values()), float)
        self.lo, self.hi = (float(np.percentile(v, 2)), float(np.percentile(v, 98))) if v.size else (0.0, 1.0)
        if not self.hi > self.lo:
            self.hi = self.lo + (abs(self.lo) or 1.0)
        self.key = (measure, round(self.lo, 9), round(self.hi, 9), len(self.values))
        self._lut = _heat_lut()
        self._memo: dict = {}

    def __getattr__(self, name):
        return getattr(self._atlas, name)

    def value(self, sid: int):
        sid = int(sid)
        if sid not in self._memo:
            v = None
            for p in reversed(self._atlas.path_of(sid) or [sid]):
                if int(p) in self.values:
                    v = self.values[int(p)]
                    break
            self._memo[sid] = v
        return self._memo[sid]

    def colour(self, sid: int) -> tuple:
        v = self.value(sid)
        if v is None:
            return HEAT_NONE
        t = min(1.0, max(0.0, (v - self.lo) / (self.hi - self.lo)))
        return tuple(int(c) for c in self._lut[int(round(t * 255))])


def heat_bar(lo: float, hi: float, what: str, width: int = 260, text=None) -> QPixmap:
    """The color scale of HEAT: the bar from `lo` to `hi`, its ends' values and what it is."""
    lut = _heat_lut()
    h, bar = 34, 10
    img = QImage(width, h, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    x0, x1 = 4, width - 4
    for x in range(x0, x1):
        c = lut[int(round((x - x0) / max(1, x1 - x0 - 1) * 255))]
        p.setPen(QColor(int(c[0]), int(c[1]), int(c[2])))
        p.drawLine(x, 2, x, 2 + bar)
    p.setPen(text if text is not None else QColor(128, 128, 128))
    p.drawText(QRectF(x0, 3 + bar, (x1 - x0) / 3, h - bar - 3), Qt.AlignLeft | Qt.AlignVCenter, f"{lo:.3g}")
    p.drawText(QRectF(x1 - (x1 - x0) / 3, 3 + bar, (x1 - x0) / 3, h - bar - 3), Qt.AlignRight | Qt.AlignVCenter,
               f"{hi:.3g}")
    p.end()
    return QPixmap.fromImage(img)


class BrainExplorer(QMainWindow):
    """Rebuild a series' placed sections in the atlas's space and explore the brain."""

    _native_ready = Signal()                  # an original section read in the background (while dragging)
    _detail_read = Signal(object)             # (token, crops, labels): _native_detail's part read
    closed = Signal()                         # closed (its tab in the atlas window goes with it)

    def __init__(self, items: list, atlas: A.Atlas, channels: list, colours: dict, spacing_um: float = 0.0,
                 voxel_um: float = 20.0, fill: str = "nearest", tissue_channel: Optional[str] = None,
                 name: str = "brain", parent=None, auto_build: bool = True, cell_options=None,
                 embedded: bool = False, measured=None, plots=None, atlas_name: str = "",
                 switch_atlas=None) -> None:
        super().__init__(parent)
        if embedded:                          # a tab of the atlas window's (AtlasWindow._explore), not a window
            self.setWindowFlags(Qt.Widget)
        self.cell_options = cell_options      # the atlas window's measuring options (a callable), for the cells
        self.measured = measured              # the atlas window's measured_rows(then): the regions colored by a measure
        self.plots = plots                    # the atlas window's Plots and summary (its Plots tab), or None
        self.atlas_name = atlas_name          # the atlas's name (A.ATLASES), for the Atlas box
        self.switch_atlas = switch_atlas      # switch_atlas(name): the atlas window's atlas changed (it rebuilds this)
        self._heat = None                     # HeatAtlas: the atlas with each region in its measure's color
        self._heat_rows = None                # (rows, options, spacing) measured
        self._cells = None                    # the positive cells found: {"ap", "dv", "ml", "slide", "section", ...}
        self.settings = _settings()
        self.items = [it for it in items if it.section.placement is not None]
        self.atlas = atlas
        self.channels = list(channels)
        self.colours = dict(colours)
        self.spacing_um = float(spacing_um or 0.0)
        self.tissue_channel = tissue_channel or self.channels[0]
        self.name = name
        self.plane = self.items[0].section.placement.plane if self.items else "coronal"
        self.volume: Optional[A.Volume] = None
        self.cursor = np.zeros(3)
        self._selected: Optional[int] = None  # the region picked last
        self._picked: list = []                # every region picked out, in the order picked
        self._sel_ids: Optional[set] = None    # they and their subregions
        self._worker: Optional[Worker] = None
        self._cancel: list = []
        self._ranges: dict = {}
        self._label_cache: dict = {}
        self._tex = None                      # (factor, {channel: shrunk volume}, atlas labels on that grid)
        self._tex_flat = None                 # (those channels as one (channels, voxels) array, {channel: row})
        self._shell = None                    # the brain's outline on the texture's grid
        self._region = None                   # (the regions picked out, their voxels there, the outer ring, each's)
        self._vol_gen = 0                     # which volume the views show (one more for each new one)
        self._native_k = 0                    # the original section shown, as an index into self._order
        self._nat = None                      # what the original-section view shows
        self._nat_cache: dict = {}
        self._nat_lock = threading.Lock()
        self._serial = itertools.count(1)
        self._ahead = None                    # (the sections being read ahead, that job)
        self._nat_pending = None              # (the original section being read while its slider is dragged, job)
        self._nat_failed: set = set()         # originals whose background read failed (read as before, its error told)
        self._near = None                     # the sections' planes as arrays, for _nearest_k
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="explorer-read-ahead")
        self._last_export: Optional[Path] = None
        n_ax = A.normal_axis(self.plane)
        self._order = sorted(self.items, key=lambda it: float(it.section.placement.centre[n_ax]))
        self.setWindowTitle(f"The brain in 3D - {name}")
        if not embedded:
            self.resize(1680, 1000)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self.render_all)
        self._native_ready.connect(lambda: self._render_timer.start(0))
        self._detail_read.connect(self._detail_arrived)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.timeout.connect(self._native_detail)
        self._tex_timer = QTimer(self)
        self._tex_timer.setSingleShot(True)
        self._tex_timer.timeout.connect(self._update_3d)
        self._build(voxel_um, fill)
        if auto_build:
            QTimer.singleShot(0, self.rebuild)

    # ================================================================ the window

    def _build(self, voxel_um: float, fill: str) -> None:
        # Built from the window down - each part in its place before it is filled - so that the application's
        # style sheet reaches each widget once: built bottom up, every widget was styled again at each level it
        # was added to, 1 s of the window's 1.2 s (inside the application, 2026-10-16).
        split = QSplitter(Qt.Horizontal)
        self.setCentralWidget(split)
        grid_w = QWidget()
        split.addWidget(grid_w)
        grid = QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        self.panels = {}
        for name, (r, c) in (("coronal", (0, 0)), ("sagittal", (0, 1)), ("horizontal", (1, 0))):
            p = Panel(name)
            p.view.clicked.connect(lambda x, y, n=name: self._clicked(n, x, y))
            p.view.right_clicked.connect(lambda x, y, n=name: self._right_clicked(n, x, y))
            p.view.hovered.connect(lambda x, y, n=name: self._hover(n, x, y))
            p.view.stepped.connect(lambda d, n=name: self._step(n, d))
            p.slider.valueChanged.connect(lambda v, n=name: self._slider(n, v))
            p.slider.sliderReleased.connect(lambda: self._render_timer.start(0))   # the original, if dragged past
            if name == self.plane:
                p.view.view_changed.connect(lambda: self._detail_timer.start(150))
            p.view.view_changed.connect(lambda n=name: self._names_soon(n))
            p.btn_save.clicked.connect(lambda _c=False, n=name: self._save_view(n))
            p.btn_full.clicked.connect(lambda _c=False, n=name: self._save_view(n, full=True))
            grid.addWidget(p, r, c)
            self.panels[name] = p
        self.view3d = Brain3DView()
        self.view3d.btn_save.clicked.connect(lambda _c=False: self._save_view("3d"))
        grid.addWidget(self.view3d, 1, 1)

        scroll = QScrollArea()
        split.addWidget(scroll)
        right = QWidget()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        rl = QVBoxLayout(right)
        g_ch = QGroupBox("Channels")
        rl.addWidget(g_ch)
        cl = QGridLayout(g_ch)
        self.chk_ch, self.sld_ch = {}, {}
        for i, ch in enumerate(self.channels):
            c = QCheckBox(ch)
            c.setChecked(True)
            c.toggled.connect(lambda _: self._changed(texture=True))
            sw = QLabel("  ")
            sw.setFixedWidth(18)
            r_, g_, b_ = self.colours.get(ch, (255, 255, 255))
            sw.setStyleSheet(f"background: rgb({r_},{g_},{b_}); border-radius: 3px;")
            s = QSlider(Qt.Horizontal)
            s.setRange(0, 100)
            s.setValue(50)
            s.setToolTip("Brighter to the right.")
            s.valueChanged.connect(lambda _: self._changed(texture=True))
            cl.addWidget(sw, i, 0)
            cl.addWidget(c, i, 1)
            cl.addWidget(s, i, 2)
            self.chk_ch[ch], self.sld_ch[ch] = c, s
        self.btn_auto = QPushButton("Auto brightness")
        self.btn_auto.setToolTip("Each channel's brightness set from what the slices show now: black at the dimmest "
                                 "tissue, white at its brightest (0.5 and 99.5 %); the sliders back to the middle.")
        self.btn_auto.clicked.connect(self.auto_brightness)
        cl.addWidget(self.btn_auto, len(self.channels), 0, 1, 3)

        g_at = QGroupBox("Atlas")
        rl.addWidget(g_at)
        af = QFormLayout(g_at)
        st = _settings()
        self.cmb_atlas = None
        if self.switch_atlas is not None:       # the atlas window's own choice of atlas, made from here too
            self.cmb_atlas = QComboBox()
            for key, label in A.ATLASES.items():
                self.cmb_atlas.addItem(label, key)
            self.cmb_atlas.setCurrentIndex(max(0, self.cmb_atlas.findData(A.current_atlas(self.atlas_name))))
            self.cmb_atlas.setToolTip("The atlas, as chosen in the Sections tab: another rebuilds the brain with it\n"
                                      "(the placements stay; one not installed is offered for download first).")
            self.cmb_atlas.setMinimumContentsLength(12)
            self.cmb_atlas.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.cmb_atlas.activated.connect(lambda _i: self._atlas_chosen())
        self.chk_atlas = QCheckBox("Show the atlas")
        self.chk_atlas.setChecked(st.value("atlas/3d_show", True, type=bool))
        self.chk_atlas.setToolTip("Draw the atlas over the slices (untick to see the tissue alone).")
        self.chk_atlas.toggled.connect(lambda on: (st.setValue("atlas/3d_show", bool(on)), self._atlas_controls(),
                                                   self._changed()))
        self.cmb_overlay = QComboBox()
        self.cmb_overlay.addItems(["Outlines", "Regions"] + ([HEAT] if self.measured is not None else []))
        self.cmb_overlay.setToolTip("The atlas as outlines, as regions in the atlas's colors, or as regions colored by\n"
                                    "what was measured in them over the whole series (Measurement options).")
        mode0 = str(st.value("atlas/3d_draw", "Outlines"))
        self.cmb_overlay.setCurrentText(mode0 if mode0 in ("Outlines", "Regions") else "Outlines")
        self.cmb_overlay.currentTextChanged.connect(lambda t: (st.setValue("atlas/3d_draw", t), self._heat_mode()))
        # by a measure: which, and its color scale
        self.w_heat = QWidget()
        hl = QVBoxLayout(self.w_heat)
        hl.setContentsMargins(0, 0, 0, 0)
        hrow = QHBoxLayout()
        self.cmb_heat = QComboBox()
        self.cmb_heat.setToolTip("Each region's measure over all the sections, both sides together: counts and areas\n"
                                 "added up, means and labeled shares weighted by area, densities over the sums. The\n"
                                 "regions as measured (Measurement options' level); unmeasured ones gray.")
        self.cmb_heat.currentIndexChanged.connect(lambda _i: self._heat_update())
        b_heat = QPushButton("Measure again")
        b_heat.setToolTip("Measure the sections again with the atlas window's Measurement options as they are now.")
        b_heat.clicked.connect(lambda: self._heat_measure(again=True))
        hrow.addWidget(self.cmb_heat, 1)
        hrow.addWidget(b_heat)
        hl.addLayout(hrow)
        self.lbl_heat = QLabel("")
        self.lbl_heat.setObjectName("hint")
        hl.addWidget(self.lbl_heat)
        self.w_heat.setVisible(False)
        self.btn_line = QPushButton("")
        self.btn_line.setFixedWidth(40)
        self.btn_line.setToolTip("The color of the atlas's outlines (shared with the atlas window).")
        self.btn_line.clicked.connect(self._choose_line_colour)
        AW.set_line_style(colour=st.value("atlas/line_colour", "#ffd700"),
                          width=float(st.value("atlas/line_width", AW.LINE_WIDTH)))
        self.spn_line = QDoubleSpinBox()
        self.spn_line.setRange(0.25, 8.0)
        self.spn_line.setSingleStep(0.25)
        self.spn_line.setDecimals(2)
        self.spn_line.setSuffix(" px")
        self.spn_line.setValue(AW.LINE_WIDTH)
        self.spn_line.setToolTip("How thick the outlines are drawn, in screen pixels (thinner than one too).")
        self.spn_line.valueChanged.connect(lambda v: (AW.set_line_style(width=v), self._changed()))
        self.sld_alpha = QSlider(Qt.Horizontal)
        self.sld_alpha.setRange(10, 100)
        self.sld_alpha.setValue(int(st.value("atlas/3d_opacity", AW.OPACITY_DEFAULT)))
        self.sld_alpha.setToolTip("How opaque the atlas is drawn: its outlines, or its regions' colors.")
        self.sld_alpha.valueChanged.connect(lambda v: (st.setValue("atlas/3d_opacity", int(v)), self._changed()))
        self.chk_names = QCheckBox("Names over the regions")
        self.chk_names.setChecked(True)                         # on from the start (17 Dec 2026, user)
        self.chk_names.toggled.connect(lambda _: self._changed())
        if self.cmb_atlas is not None:
            af.addRow("Atlas", self.cmb_atlas)
        af.addRow(self.chk_atlas)
        af.addRow("Draw", self.cmb_overlay)
        af.addRow(self.w_heat)
        af.addRow("Color", self.btn_line)
        af.addRow("Thickness", self.spn_line)
        af.addRow("Opacity", self.sld_alpha)
        af.addRow(self.chk_names)
        if self.plots is not None:
            b_plots = QPushButton("Plots and summary...")
            b_plots.setToolTip("What is measured (the atlas window's Measurement options) by region, as plots in a\n"
                               "Plots tab: the regions ranked, a region's layers, along the series, left against\n"
                               "right; and a summary table. The numbers By a measure colors with, if measured already.")
            b_plots.clicked.connect(lambda: self.plots())
            af.addRow(b_plots)
        self._atlas_controls()

        g_reg = QGroupBox("Region")
        rl.addWidget(g_reg)
        rf = QVBoxLayout(g_reg)
        self.cmb_region = QComboBox()
        self.cmb_region.setEditable(True)
        self.cmb_region.setInsertPolicy(QComboBox.NoInsert)
        entries = sorted(((self.atlas.shown(sid), s["name"], sid) for sid, s in self.atlas.structures.items()),
                         key=lambda t: t[0].lower())
        for acr, nm, sid in entries:
            self.cmb_region.addItem(f"{acr}  -  {nm}", sid)
        comp = QCompleter([self.cmb_region.itemText(i) for i in range(self.cmb_region.count())], self)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setFilterMode(Qt.MatchContains)
        self.cmb_region.setCompleter(comp)
        self.cmb_region.setCurrentIndex(-1)
        self.cmb_region.lineEdit().setPlaceholderText("Find a region by name or acronym")
        self.chk_several = QCheckBox("Pick several")
        self.chk_several.setToolTip("Right-clicks and names found add regions to those picked out (and take a\n"
                                    "picked one back out), instead of starting again - as Ctrl+right-click does.\n"
                                    "Together they are one area: the layers of a cortical area, say.")
        self.cmb_region.activated.connect(self._region_chosen)
        comp.activated.connect(lambda text: self._region_chosen(self.cmb_region.findText(text)))
        rf.addWidget(self.cmb_region)
        rf.addWidget(self.chk_several)
        self.lbl_sel = QLabel(HINT_PICK)
        self.lbl_sel.setObjectName("hint")
        self.lbl_sel.setWordWrap(True)
        rf.addWidget(self.lbl_sel)
        self.lst_picked = QListWidget()
        self.lst_picked.setMaximumHeight(110)
        self.lst_picked.setToolTip("The regions picked out. Double-click one to go to it; Take out drops the\n"
                                   "ones selected here.")
        self.lst_picked.itemDoubleClicked.connect(lambda it: self._go_to(int(it.data(Qt.UserRole))))
        self.lst_picked.hide()
        rf.addWidget(self.lst_picked)
        pick_row = QHBoxLayout()
        self.b_takeout = QPushButton("Take out")
        self.b_takeout.clicked.connect(self._take_out)
        self.b_takeout.hide()
        b_clear = QPushButton("Let go")
        b_clear.setToolTip("Let go of every region picked out")
        b_clear.clicked.connect(lambda: self._select(None))
        pick_row.addWidget(self.b_takeout)
        pick_row.addWidget(b_clear)
        rf.addLayout(pick_row)

        g_sec = QGroupBox("Sections")
        rl.addWidget(g_sec)
        sf = QVBoxLayout(g_sec)
        self.chk_native = QCheckBox(f"The {self.plane} view shows the original sections")
        self.chk_native.setChecked(True)
        self.chk_native.setToolTip("The sections themselves, at full resolution as you zoom in, with the atlas as\n"
                                   "registered. Untick to see that view cut through the rebuilt volume too.")
        self.chk_native.toggled.connect(lambda _: self._changed())
        sf.addWidget(self.chk_native)
        vrow = QHBoxLayout()
        vrow.addWidget(QLabel("Views"))
        self.cmb_view = QComboBox()
        for text, key in VIEW_MODES:
            self.cmb_view.addItem(text, key)
        self.cmb_view.setToolTip("What the three views show of the rebuilt brain: a slice through the crosshair, or\n"
                                 "every slice along the view's axis at once - their mean (the tissue's only), or their\n"
                                 "brightest. A projection shows where something lies in all three directions; its\n"
                                 "outline is the brain's, and the regions picked out are outlined through it.")
        self.cmb_view.currentIndexChanged.connect(lambda _i: self._changed())
        vrow.addWidget(self.cmb_view, 1)
        sf.addLayout(vrow)
        # the projections' box: a range along each axis, in the atlas's millimeters (whole volume by default)
        self.box_w = QWidget()
        bl = QGridLayout(self.box_w)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setHorizontalSpacing(4)
        self.spn_box = {}
        for i, ax in enumerate(AXIS_NAMES):
            bl.addWidget(QLabel(f"{ax} (mm)"), i, 0)
            pair = []
            for j in range(2):
                sp = QDoubleSpinBox()
                sp.setDecimals(2)
                sp.setSingleStep(0.1)
                sp.setRange(-50.0, 50.0)
                sp.setKeyboardTracking(False)
                sp.setToolTip(f"The projections take only the voxels from this {ax} to the next, in the atlas's\n"
                              "millimeters (as the views' titles give them); outside the range nothing is drawn.")
                sp.valueChanged.connect(lambda _v: self._box_changed())
                bl.addWidget(sp, i, 1 + j)
                pair.append(sp)
            self.spn_box[i] = pair
        b_full = QPushButton("Whole brain")
        b_full.setToolTip("Every range back to the whole of the rebuilt volume.")
        b_full.clicked.connect(lambda: self._box_full())
        bl.addWidget(b_full, 3, 1, 1, 2)
        sf.addWidget(self.box_w)
        self.box_w.setVisible(False)
        self.cmb_view.currentIndexChanged.connect(lambda _i: self.box_w.setVisible(self._view_mode() != "slice"))
        self.chk_cells = QCheckBox("Positive cells")
        self.chk_cells.setToolTip("Every section's cells found and scored as the atlas window measures them (its\n"
                                  "'Cells in' and 'Positive in' settings, corrected calls included), the positive ones\n"
                                  "shown as dots: on the rebuilt slices those within half a section spacing of the\n"
                                  "slice, on an original section its own.")
        self.chk_cells.setEnabled(self.cell_options is not None)
        self.chk_cells.toggled.connect(self._cells_toggled)
        self.cmb_cells = QComboBox()                              # positive in which channel (6 Dec 2026)
        self.cmb_cells.setToolTip("The cells positive in this channel. 'As ticked': in all the channels ticked\n"
                                  "under 'Positive in' in the atlas window (every cell, with none ticked).")
        self.cmb_cells.setEnabled(self.cell_options is not None)
        self._cells_fill()
        self.cmb_cells.currentIndexChanged.connect(lambda _i: self._cells_channel_changed())
        self.lbl_cells = QLabel("")
        self.lbl_cells.setObjectName("hint")
        self.lbl_cells.setWordWrap(True)
        cells_row = QHBoxLayout()
        cells_row.addWidget(self.chk_cells)
        cells_row.addWidget(self.cmb_cells, 1)
        sf.addLayout(cells_row)
        sf.addWidget(self.lbl_cells)

        g_3 = QGroupBox("3D")
        rl.addWidget(g_3)
        tf = QFormLayout(g_3)
        self.chk_shell = QCheckBox("The brain's outline")
        self.chk_shell.setChecked(True)
        self.chk_shell.toggled.connect(lambda _: self._changed(texture=True))
        self.chk_region3d = QCheckBox("The regions picked out")
        self.chk_region3d.setChecked(True)
        self.chk_region3d.toggled.connect(lambda _: self._changed(texture=True))
        self.sld_thr = QSlider(Qt.Horizontal)
        self.sld_thr.setRange(0, 60)
        self.sld_thr.setValue(12)
        self.sld_thr.setToolTip("How bright a voxel must be to be drawn at all (hides the background).")
        self.sld_thr.valueChanged.connect(lambda _: self._changed(texture=True))
        self.sld_op = QSlider(Qt.Horizontal)
        self.sld_op.setRange(5, 100)
        self.sld_op.setValue(55)
        self.sld_op.valueChanged.connect(lambda _: self._changed(texture=True))
        b_reset = QPushButton("Reset the view")
        b_reset.clicked.connect(self.view3d.reset)
        tf.addRow(self.chk_shell)
        tf.addRow(self.chk_region3d)
        tf.addRow("Threshold", self.sld_thr)
        tf.addRow("Opacity", self.sld_op)
        tf.addRow(b_reset)

        g_b = QGroupBox("Rebuild")
        rl.addWidget(g_b)
        bf = QFormLayout(g_b)
        self.cmb_voxel = QComboBox()
        for um in (10, 20, 25, 50):
            self.cmb_voxel.addItem(f"{um} µm", float(um))
        self.cmb_voxel.setCurrentIndex(max(0, self.cmb_voxel.findData(float(voxel_um))))
        self.cmb_fill = QComboBox()
        self.cmb_fill.addItem("Nearest section", "nearest")
        self.cmb_fill.addItem("Blended between sections", "linear")
        self.cmb_fill.setCurrentIndex(max(0, self.cmb_fill.findData(fill)))
        self.cmb_fill.setToolTip("Nearest section: each section fills the space halfway to its neighbors.\n"
                                 "Blended: between two sections their values are mixed by distance -\n"
                                 "smoother, but the space between them is invented.")
        b_rebuild = QPushButton("Rebuild")
        b_rebuild.setToolTip("Rebuild with these settings - and with any placement changed since.")
        b_rebuild.clicked.connect(self.rebuild)
        bf.addRow("Grid", self.cmb_voxel)
        bf.addRow("Between sections", self.cmb_fill)
        self.chk_even = QCheckBox("Even out brightness between sections")
        self.chk_even.setChecked(True)
        self.chk_even.setToolTip("Scale each section to the brightness of its neighbors along the series (the median\n"
                                 "over their tissue): stains and exposures differ from section to section, which the\n"
                                 "sagittal and horizontal views show as stripes. The series' slow changes stay.")
        bf.addRow("", self.chk_even)
        bf.addRow(b_rebuild)
        self.lbl_vol = QLabel("")
        self.lbl_vol.setObjectName("hint")
        self.lbl_vol.setWordWrap(True)
        bf.addRow(self.lbl_vol)

        g_x = QGroupBox("Export")
        rl.addWidget(g_x)
        xl = QVBoxLayout(g_x)
        b_save = QPushButton("Save the volume...")
        b_save.setToolTip("A 16-bit TIFF stack per channel (ImageJ format: front to back, micrometers), the\n"
                          "atlas's labels on the same grid, volume.json and open_in_napari.py.")
        b_save.clicked.connect(self._save_volume)
        b_nap = QPushButton("Open in napari")
        b_nap.setToolTip("Save the volume to a scratch folder and open it in napari (in a Python of its own).")
        b_nap.clicked.connect(self._open_napari)
        b_nap_py = QPushButton("napari's Python...")
        b_nap_py.clicked.connect(self._choose_napari)
        b_sections = QPushButton("Save all sections with atlas overlay...")
        b_sections.setToolTip("Every section of this brain as it was cut, an image each: its original image with the\n"
                              "atlas drawn over it, as the original-section view draws it (these channels, colors and\n"
                              "brightness; the atlas's outlines or regions - none if 'Show the atlas' is unticked) -\n"
                              "at low resolution (quick) or the scan's full resolution (slow).")
        b_sections.clicked.connect(self._save_sections)
        self.cmb_save_scale = QComboBox()
        for k_ in (1, 2, 4, 8):
            self.cmb_save_scale.addItem(f"{k_}× as on screen" if k_ > 1 else "as on screen", float(k_))
        self.cmb_save_scale.setCurrentIndex(max(0, self.cmb_save_scale.findData(
            float(self.settings.value("atlas/view_scale", 4.0)))))
        self.cmb_save_scale.setToolTip("Only for each view's own 'Save view...' button (the slice views and the 3D view),\n"
                                       "not 'Save the volume...' or 'Save all sections with atlas overlay...'.\n\n"
                                       "How large 'Save view...' draws a view: the view drawn\n"
                                       "again that many times larger - its lines, names and scale bar with it - from\n"
                                       "the picture's own pixels (the rebuilt brain's grid; an original section as\n"
                                       "fine as it is zoomed), and the 3D view drawn again at that size. An original\n"
                                       "section at the scan's own pixels: its view's 'Save full resolution...'.")
        self.cmb_save_scale.currentIndexChanged.connect(
            lambda _i: self.settings.setValue("atlas/view_scale", self.cmb_save_scale.currentData()))
        lbl_scale = QLabel("'Save view...' size")
        lbl_scale.setToolTip(self.cmb_save_scale.toolTip())
        xl.addWidget(b_save)
        xl.addWidget(b_sections)
        xl.addWidget(row(b_nap, b_nap_py, stretch_last=False))
        xl.addWidget(row(lbl_scale, self.cmb_save_scale, stretch_last=True))   # (the views' own Save view... buttons)
        rl.addStretch(1)

        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(right.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width() + 4)
        split.setStretchFactor(0, 1)
        split.setSizes([1300, scroll.minimumWidth()])
        self.status = self.statusBar()
        self.readout = QLabel(" ")
        self.readout.setObjectName("readout")
        self.status.addWidget(self.readout, 1)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setVisible(False)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(lambda: self._cancel.append(True))
        self.status.addPermanentWidget(self.progress)
        self.status.addPermanentWidget(self.btn_cancel)

    # ================================================================ rebuilding

    def set_items(self, items: list) -> None:
        """The placed sections to rebuild from - for a window built before they were placed (the atlas window
        builds it while placing, after a scan: its ~3 s of widgets meanwhile, not after)."""
        self.items = [it for it in items if it.section.placement is not None]
        self.plane = self.items[0].section.placement.plane if self.items else "coronal"
        n_ax = A.normal_axis(self.plane)
        self._order = sorted(self.items, key=lambda it: float(it.section.placement.centre[n_ax]))

    def rebuild(self, wait: bool = False) -> None:
        """Rebuild the brain from the sections (with any placement changed since); with `wait`, here and now."""
        if self._worker is not None and self._worker.isRunning():
            return
        voxel, fill = float(self.cmb_voxel.currentData()), self.cmb_fill.currentData()
        items, atlas, chans = list(self.items), self.atlas, list(self.channels)
        even = self.chk_even.isChecked()
        spacing, tissue = self.spacing_um, self.tissue_channel
        self._cancel = []
        cancel = self._cancel

        first, shown_chans = self.volume is None, tuple(self._visible())
        vkey = _volume_key(items, atlas, chans, voxel, fill, spacing, tissue, even)

        def work(progress):
            vol = _LAST_VOLUME.get(vkey) if vkey is not None else None
            if vol is None:                                     # nothing changed since the last: that brain again
                vol = A.reconstruct(items, atlas, chans, voxel, fill, spacing, tissue, progress, lambda: bool(cancel),
                                    even=even, whole_atlas=True)
                _LAST_VOLUME.clear()                            # one kept: a brain is hundreds of MB
                if vkey is not None:
                    _LAST_VOLUME[vkey] = vol
            if first and vol.items:
                # the original section the window will open on (_set_volume: the middle one), read here too -
                # not on the window's thread once the brain is in (1.3 s after a scan, 2026-10-15)
                n_ax = A.normal_axis(vol.plane)
                order = sorted(vol.items, key=lambda it: float(it.section.placement.centre[n_ax]))
                it = order[len(order) // 2]
                try:
                    self._pre_native = (vol, self._nat_key(it, shown_chans), self._native_read(it, shown_chans))
                except Exception as exc:                        # noqa: BLE001 - only a head start
                    log.debug("reading the first section ahead: %s", exc)
            return vol
        if wait:
            self._set_volume(work(lambda a, b: None))
            return
        for p in self.panels.values():
            if p.view.pixmap().isNull():
                p.view.setText("Rebuilding the brain from its sections...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.btn_cancel.setVisible(True)
        w = Worker(work)

        shown = [0.0]

        def prog(a, b):
            # At most PROGRESS_EVERY_S apart (and the last): each step repaints this window, 3-D view and all -
            # 85 ms on the microscope PC, and the rebuild's threads wait on it: 204 steps cost 17 s of a 25 s
            # rebuild (2026-10-12).
            now = time.monotonic()
            if b > 0 and (a >= b or now - shown[0] >= PROGRESS_EVERY_S):
                shown[0] = now
                self.progress.setRange(0, b)
                self.progress.setValue(min(a, b))
        w.progressed.connect(prog)
        w.finished_ok.connect(self._built)
        w.failed.connect(self._build_failed)
        self._worker = w
        w.start()

    def _built(self, vol) -> None:
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        asked = float(self.cmb_voxel.currentData())
        if abs(float(vol.voxel_um) - asked) > 1e-6:
            # rebuilt on a coarser grid for want of memory (atlas.reconstruct): the box says what was built
            i = self.cmb_voxel.findData(float(vol.voxel_um))
            if i < 0:
                self.cmb_voxel.addItem(f"{vol.voxel_um:g} µm", float(vol.voxel_um))
                i = self.cmb_voxel.count() - 1
            self.cmb_voxel.blockSignals(True)
            self.cmb_voxel.setCurrentIndex(i)
            self.cmb_voxel.blockSignals(False)
            log.warning("3D: rebuilt at %g um, not %g um - not enough memory for the finer grid", vol.voxel_um, asked)
        self._set_volume(vol)

    def _build_failed(self, msg: str) -> None:
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        if msg != "cancelled":
            QMessageBox.warning(self, "Could not rebuild the brain", msg)

    def _set_volume(self, vol: A.Volume) -> None:
        first = self.volume is None
        self.volume = vol
        self._vol_gen += 1
        # the sections it was rebuilt from - placements may have changed, sections been left out, since
        n_ax = A.normal_axis(vol.plane)
        self.plane = vol.plane
        self._order = sorted(vol.items, key=lambda it: float(it.section.placement.centre[n_ax]))
        self._native_k = min(self._native_k, len(self._order) - 1)
        self._label_cache.clear()
        self._proj_cache = {}
        if hasattr(self, "spn_box"):
            self._box_full()
        with self._nat_lock:
            self._nat_cache.clear()
        pre, self._pre_native = getattr(self, "_pre_native", None), None
        if pre is not None and pre[0] is vol:                   # read with the brain (rebuild)
            self._keep_native(pre[1], pre[2])
        self._tex = self._tex_flat = self._shell = self._region = None
        def contrast(data):
            sample = data.ravel()[::7]
            pos = sample[sample > 0]
            return tuple(float(x) for x in np.percentile(pos, [1.0, 99.7])) if pos.size else (0., 1.)
        with ThreadPoolExecutor(max(1, len(vol.channels)), thread_name_prefix="explorer-contrast") as pool:
            self._ranges = dict(zip(vol.channels, pool.map(contrast, vol.channels.values())))
        mb = sum(d.nbytes for d in vol.channels.values()) / 1e6
        filled = 100.0 * float((vol.source >= 0).mean())
        self.lbl_vol.setText(f"{' x '.join(str(n) for n in vol.shape)} voxels of {vol.voxel_um:g} µm ({mb:.0f} MB), "
                             f"from {len(vol.items)} sections {vol.spacing_um:.0f} µm apart; {filled:.0f} % "
                             f"of the box filled.")
        if first or not self._inside(self.cursor):
            mid = self._order[len(self._order) // 2]
            self.cursor = mid.section.placement.centre.astype(float)
            self._native_k = len(self._order) // 2
        self.render_all()
        # shown first as Auto brightness makes it (17 Dec 2026, user): its points from the slices just drawn,
        # then drawn again with them, the 3-D view's texture once, with them
        self._auto_ranges()
        self.render_all()
        self._update_3d()
        for p in self.panels.values():
            QTimer.singleShot(0, p.view.fit)

    def _inside(self, pt) -> bool:
        if self.volume is None:
            return False
        idx = self.volume.index_of(pt)
        return all(0 <= i < n for i, n in zip(idx, self.volume.shape))

    # ================================================================ the slices

    def _idx(self) -> tuple:
        return self.volume.clamp(self.volume.index_of(self.cursor))

    def _visible(self) -> list:
        return [ch for ch in self.channels if self.chk_ch[ch].isChecked()]

    def auto_brightness(self) -> None:
        """Each channel's black and white points from the tissue the rebuilt slices show now (its 0.5 and 99.5
        percentiles), the sliders back to the middle - original sections shown with the same (_native_range)."""
        if self.volume is None:
            return
        self._auto_ranges()
        for ch in self.channels:
            s = self.sld_ch[ch]
            s.blockSignals(True)
            s.setValue(50)
            s.blockSignals(False)
        self._changed(texture=True)

    def _auto_ranges(self) -> None:
        """Auto brightness's black and white points, from the slices drawn now (the sliders as they are); the
        views to be drawn again with them."""
        for ch in self.channels:
            vals = [np.asarray(p.values[ch]).ravel() for p in self.panels.values()
                    if not getattr(p, "native", False) and ch in (p.values or {})]
            v = np.concatenate(vals) if vals else np.zeros(0)
            v = v[v > 0]
            if v.size >= 100:
                lo, hi = (float(x) for x in np.percentile(v[::max(1, v.size // 400_000)], [0.5, 99.5]))
                if hi > lo:
                    self._ranges[ch] = (lo, hi)
        for p in self.panels.values():
            p.look = None                      # drawn again, the new ranges in

    # ================================================================ positive cells

    def _cells_fill(self) -> None:
        """The drop-down's channels: every one but the cells' own (as the atlas window has it now); the choice
        is kept while its channel is still offered."""
        own = ""
        if self.cell_options is not None:
            try:
                own = self.cell_options().cell_channel
            except Exception:                                   # noqa: BLE001 - the window not ready: all of them
                own = ""
        was = self.cmb_cells.currentData()
        self.cmb_cells.blockSignals(True)
        self.cmb_cells.clear()
        self.cmb_cells.addItem("As ticked", None)
        for ch in self.channels:
            if ch != own:
                self.cmb_cells.addItem(f"in {ch}", ch)
        i = self.cmb_cells.findData(was) if was is not None else 0
        self.cmb_cells.setCurrentIndex(max(0, i))
        self.cmb_cells.blockSignals(False)

    def _cells_channel_changed(self) -> None:
        self._cells = None                                      # found again (kept sections cost nothing)
        if self.chk_cells.isChecked():
            self._cells_toggled(True)

    def _cells_toggled(self, on: bool) -> None:
        if not on:
            for p in self.panels.values():
                p.view.set_points(None, None)
            self.lbl_cells.setText("")
            return
        if self._cells is not None:
            self.render_all()
            return
        import dataclasses                                     # noqa: PLC0415
        opts = self.cell_options()
        opts = dataclasses.replace(opts, cells=True, area=False, intensity=(), channels=())
        self._cells_fill()                                      # the cells' own channel may have changed
        pick = self.cmb_cells.currentData()
        if pick is not None:                                    # one channel chosen here, whatever is ticked
            opts = dataclasses.replace(opts, positive_channels=(pick,))
        items = list(self.items)
        atlas = self.atlas
        self.lbl_cells.setText(f"Finding the cells of {len(items)} sections...")

        def work(progress):
            return measure_cells(items, atlas, opts, progress), tuple(opts.positive_channels), opts

        w = Worker(work)
        w.progressed.connect(lambda a, b: self.lbl_cells.setText(f"Finding the cells: section {a} of {b}..."))
        w.finished_ok.connect(lambda got, w=w: self._cells_found(got) if self._cells_worker is w else None)
        w.failed.connect(lambda msg: (self.lbl_cells.setText(f"Could not find the cells: {msg}"),
                                      self.chk_cells.setChecked(False)))
        self._cells_worker = w
        w.start()

    def _cells_found(self, got) -> None:
        chunks, pos_chs, opts = got
        if not chunks:
            self._cells = {"ap": np.zeros(0)}
            self.lbl_cells.setText("No cells found.")
            return
        cat = {k: np.concatenate([np.asarray(c[k]) for c in chunks]) for k in chunks[0]}
        if pos_chs:
            yes = np.logical_and.reduce([cat[f"{pc}_positive"].astype(bool) for pc in pos_chs])
        else:
            yes = np.ones(len(cat["atlas_ap_um"]), bool)
        self._cells = {"ap": cat["atlas_ap_um"][yes], "dv": cat["atlas_dv_um"][yes], "ml": cat["atlas_ml_um"][yes],
                       "slide": cat["slide"][yes], "section": cat["section"][yes], "x": cat["x_um"][yes],
                       "y": cat["y_um"][yes]}
        thr = ("each section's threshold from the data" if getattr(opts, "positive_auto", False)
               else f"{opts.positive_threshold:g}x "
               + ("noise" if getattr(opts, "positive_measure", "body") == "spot" else "dim tissue"))
        what = (f"positive in {' and '.join(pos_chs)} ({thr})" if pos_chs
                else f"found in {opts.cell_channel} (no 'Positive in' ticked: every cell)")
        self.lbl_cells.setText(f"{int(yes.sum())} of {len(yes)} cells {what}.")
        self.render_all()

    def _draw_cells(self, name: str, native: bool) -> None:
        p = self.panels[name]
        c = self._cells
        if c is None or not self.chk_cells.isChecked() or not len(c["ap"]):
            p.view.set_points(None, None)
            return
        if native:
            st = getattr(self, "_nat", None)
            if st is None:
                p.view.set_points(None, None)
                return
            it = st["item"]
            m = (c["section"] == it.number) & (c["slide"] == it.slide_index)
            xs = (c["x"][m] + st["hx"]) / st["upx"]
            ys = (c["y"][m] + st["hy"]) / st["upx"]
            if st["flip"]:
                xs = st["width"] - xs
            p.view.set_points(xs, ys)
            return
        vol = self.volume
        if vol is None:
            return
        n_ax, r_ax, c_ax = PANELS[name]
        pts = np.column_stack([c["ap"], c["dv"], c["ml"]])
        slab = max(vol.voxel_um, 0.5 * (vol.spacing_um or 0.0))
        m = np.abs(pts[:, n_ax] - self.cursor[n_ax]) <= slab
        xs = (pts[m, c_ax] - vol.origin_um[c_ax]) / vol.voxel_um
        ys = (pts[m, r_ax] - vol.origin_um[r_ax]) / vol.voxel_um
        p.view.set_points(xs, ys)

    def _mode(self) -> str:
        """How the atlas is drawn over the slices: "Outlines", "Regions", HEAT, or "Off" (Show the atlas unticked)."""
        m = self.cmb_overlay.currentText() if self.chk_atlas.isChecked() else "Off"
        return "Regions" if m == HEAT and self._heat is None else m

    def _draw_with(self, mode: str, cache):
        """(atlas, mode drawn into the picture, cache) for composite_rgb8: by a measure, regions in its colors."""
        if mode == HEAT:
            sub = cache.setdefault(("heat", self._heat.key), {}) if isinstance(cache, dict) else cache
            return self._heat, "Regions", sub
        return self.atlas, AW.raster_mode(mode), cache

    # ---- the regions colored by a measure
    def _heat_mode(self) -> None:
        on = self.cmb_overlay.currentText() == HEAT
        self.w_heat.setVisible(on)
        if on and self._heat_rows is None:
            self._heat_measure()
        self._changed()

    def _heat_measure(self, again: bool = False) -> None:
        if self.measured is None:
            return
        if again:
            par = self.parent()
            while par is not None and not hasattr(par, "_measured"):
                par = par.parent()
            if par is not None:
                par._measured = None

        def got(rows, opts, spacing):
            from . import results as R                            # noqa: PLC0415
            from .results_window import leaf_rows                 # noqa: PLC0415
            regions = R.Regions(self.atlas)
            rows = leaf_rows(list(rows), regions, getattr(opts, "level", None))
            self._heat_rows = (rows, opts, spacing)
            keep = self.cmb_heat.currentData()
            self.cmb_heat.blockSignals(True)
            self.cmb_heat.clear()
            for m in R.measures(rows, spacing):
                self.cmb_heat.addItem(m.short, m.key)
            i = self.cmb_heat.findData(keep)
            self.cmb_heat.setCurrentIndex(max(0, i))
            self.cmb_heat.blockSignals(False)
            self._heat_update()
        self.measured(got)

    def _heat_update(self) -> None:
        if self._heat_rows is None or self.cmb_heat.currentData() is None:
            self._heat = None
            self.lbl_heat.setText("")
            self._changed()
            return
        from . import results as R                                # noqa: PLC0415
        rows, _opts, spacing = self._heat_rows
        key = self.cmb_heat.currentData()
        got = R.combine(rows, lambda r: (int(r["region_id"]),), spacing)
        values = {rid: v.get(key) for (rid,), v in got.items() if v.get(key) is not None}
        self._heat = HeatAtlas(self.atlas, values, key)
        lo, hi = self._heat.lo, self._heat.hi
        self.lbl_heat.setPixmap(heat_bar(lo, hi, self.cmb_heat.currentText(),
                                         text=self.lbl_heat.palette().color(self.lbl_heat.foregroundRole())))
        self.lbl_heat.setToolTip(f"{self.cmb_heat.currentText()}: {lo:.4g} (dark) to {hi:.4g} (bright) - the 2nd to\n"
                                 f"98th percentile of the {len(values)} regions measured; gray: not measured.")
        for p in self.panels.values():
            p.look = None
        self._changed()

    def _atlas_chosen(self) -> None:
        """Another atlas chosen here: the atlas window's (which rebuilds this tab with it, once it is open); this
        box shows this brain's atlas until then (and if the other is not opened after all)."""
        name = self.cmb_atlas.currentData()
        self.cmb_atlas.setCurrentIndex(max(0, self.cmb_atlas.findData(A.current_atlas(self.atlas_name))))
        if name and name != A.current_atlas(self.atlas_name):
            self.switch_atlas(name)

    def _atlas_controls(self) -> None:
        on = self.chk_atlas.isChecked()
        for wdg in (self.cmb_overlay, self.btn_line, self.spn_line, self.sld_alpha, self.chk_names):
            wdg.setEnabled(on)
        self.btn_line.setStyleSheet(f"background-color: {AW.line_colour_name()}; border: 1px solid #888;")

    def _choose_line_colour(self) -> None:
        from PySide6.QtGui import QColor                           # noqa: PLC0415
        from PySide6.QtWidgets import QColorDialog                 # noqa: PLC0415
        c = QColorDialog.getColor(QColor(AW.line_colour_name()), self, "The atlas's outlines")
        if c.isValid():
            AW.set_line_style(colour=c.name())
            self._atlas_controls()
            self._changed()

    def _native_range(self, ch: str, st: dict) -> tuple:
        """An original section's black and white points in a channel: the rebuilt slices' (the volume's, as the
        brightness sliders and Auto brightness set them), so that a channel is as bright on every section. Each
        section's own (its 1 and 99.7 % of tissue) stretched a section without label up to the brightest - the
        olfactory bulb's red background drawn as bright red as the labeled sections' cells (white points 2,400
        to 57,000 along the 7 Dec example brain); its own only where the volume has none."""
        return self._ranges.get(ch) or st["ranges"][ch]

    def _gain_range(self, ch: str, lo: float, hi: float) -> tuple:
        g = 2.0 ** ((50 - self.sld_ch[ch].value()) / 25.0)     # slider right: a lower white point
        return lo, lo + (hi - lo) * g

    def _slice(self, data: np.ndarray, axis: int, index: int, rows: int, cols: int) -> np.ndarray:
        a = np.take(data, index, axis=axis)
        rest = [x for x in range(3) if x != axis]
        return a if rest == [rows, cols] else a.T

    def _slice_labels(self, axis: int, index: int, rows: int, cols: int) -> tuple:
        """The atlas's labels on one slice of the volume, as its view shows them, with the overlay's cache."""
        key = (axis, index)
        if key not in self._label_cache:
            if len(self._label_cache) > 48:
                self._label_cache.clear()
            lab = self.volume.labels_slice(self.atlas, axis, index)
            rest = [x for x in range(3) if x != axis]
            self._label_cache[key] = (lab if rest == [rows, cols] else lab.T, {})
        return self._label_cache[key]

    def _native_on(self) -> bool:
        return self.chk_native.isChecked() and bool(self._order)

    def _view_mode(self) -> str:
        return self.cmb_view.currentData() if hasattr(self, "cmb_view") else "slice"

    def _box_full(self) -> None:
        """Every projection range back to the whole volume."""
        if self.volume is None:
            return
        o, v = self.volume.origin_um, self.volume.voxel_um
        for i, (a, b) in self.spn_box.items():
            lo, hi = o[i] / 1000.0, (o[i] + self.volume.shape[i] * v) / 1000.0
            for sp, val in ((a, lo), (b, hi)):
                sp.blockSignals(True)
                sp.setRange(lo - 1.0, hi + 1.0)
                sp.setValue(val)
                sp.blockSignals(False)
        self._box_changed()

    def _box_changed(self) -> None:
        if self._view_mode() != "slice":
            self._changed()

    def _box(self) -> tuple:
        """The projections' box as voxel index ranges ((i0, i1) along AP, DV, ML; i1 exclusive); the whole volume
        where no range is set."""
        if self.volume is None or not hasattr(self, "spn_box"):
            return tuple((0, n) for n in self.volume.shape) if self.volume is not None else ()
        o, v = self.volume.origin_um, self.volume.voxel_um
        out = []
        for i, n in enumerate(self.volume.shape):
            a, b = sorted(sp.value() * 1000.0 for sp in self.spn_box[i])
            i0 = int(np.clip(np.floor((a - o[i]) / v), 0, n))
            i1 = int(np.clip(np.ceil((b - o[i]) / v), 0, n))
            out.append((i0, max(i1, i0 + 1) if i0 < n else n))
        return tuple(out)

    def _projection(self, ch: str, axis: int, kind: str) -> np.ndarray:
        """A channel's mean (over the voxels a section filled) or brightest along one axis of the volume, within the
        projections' box (_box; nothing outside it), kept."""
        cache = self.__dict__.setdefault("_proj_cache", {})
        box = self._box()
        key = (self._vol_gen, ch, axis, kind, box)
        if key not in cache:
            sl = tuple(slice(a, b) for a, b in box)
            data = self.volume.channels[ch][sl]
            if kind == "max":
                part = data.max(axis=axis) if data.size else None
            else:
                filled = self.volume.source[sl] >= 0
                n = filled.sum(axis=axis)
                tot = np.where(filled, data, 0).sum(axis=axis, dtype=np.float64)
                part = np.where(n > 0, tot / np.maximum(n, 1), 0).astype(np.float32)
            rest = [i for i in range(3) if i != axis]
            out = np.zeros([self.volume.shape[i] for i in rest], np.float32 if kind != "max" else data.dtype)
            if part is not None:
                out[box[rest[0]][0]:box[rest[0]][1], box[rest[1]][0]:box[rest[1]][1]] = part
            if len(cache) > 48:
                cache.clear()
            cache[key] = out
        return cache[key]

    def _projection_labels(self, axis: int) -> np.ndarray:
        """Labels for a projection's outlines: the brain wherever any voxel along the axis is in it (its root's id),
        a region picked out wherever any is in it (the first picked); on the volume's grid, from the 3D view's."""
        cache = self.__dict__.setdefault("_proj_cache", {})
        box = self._box()
        key = (self._vol_gen, "labels", axis, tuple(self._picked), box)
        if key not in cache:
            f, _shrunk, labels = self._texture()
            inside = np.zeros(labels.shape, bool)               # the box on the 3D view's coarser grid
            inside[tuple(slice(a // f, -(-b // f)) for a, b in box)] = True
            labels = np.where(inside, labels, 0)
            brain = (labels > 0).any(axis=axis)
            root = next((sid for sid, st in self.atlas.structures.items() if st.get("acronym") == "root"), 997)
            lab = np.where(brain, root, 0).astype(np.int64)
            if self._sel_ids:
                sel = np.isin(labels, np.fromiter(self._sel_ids, np.int64)).any(axis=axis)
                lab[sel] = int(self._picked[0]) if self._picked else root
            shape = [n for i, n in enumerate(self.volume.shape) if i != axis]
            lab = np.repeat(np.repeat(lab, f, axis=0), f, axis=1)[:shape[0], :shape[1]]
            cache[key] = lab
        return cache[key]

    def render_all(self) -> None:
        if self.volume is None:
            return
        for name in self.panels:
            if name == self.plane and self._native_on() and self._view_mode() == "slice":
                self._render_native()
            else:
                self._render_volume(name)
        for name, p in self.panels.items():
            p.btn_full.setVisible(self._full_possible(name))
        idx = self._idx()
        self.view3d.set_slices(*self._tex_index(idx))

    def _render_volume(self, name: str, keep_slider: bool = False) -> None:
        p = self.panels[name]
        n_ax, r_ax, c_ax = PANELS[name]
        idx = self._idx()
        t = idx[n_ax]
        chans = self._visible()
        ranges = [self._gain_range(ch, *self._ranges[ch]) for ch in chans]
        mode, alpha = self._mode(), self.sld_alpha.value()
        view = self._view_mode()
        look = ("volume", self._vol_gen, t if view == "slice" else (view, self._box()), tuple(chans), tuple(ranges), mode,
                self._heat.key if mode == HEAT else None, alpha,
                tuple(self._picked), self.chk_names.isChecked(), AW.LINE_RGB, AW.LINE_WIDTH)
        changed = p.look != look              # the crosshair moved within the slice: the picture stays
        if changed:
            shape = (self.volume.shape[r_ax], self.volume.shape[c_ax])
            if view == "slice":
                vals = [self._slice(self.volume.channels[ch], n_ax, t, r_ax, c_ax) for ch in chans]
                labels, cache = self._slice_labels(n_ax, t, r_ax, c_ax)
            else:                             # every slice along the axis at once
                rest = [x for x in range(3) if x != n_ax]
                tr = rest != [r_ax, c_ax]
                vals = [self._projection(ch, n_ax, view) for ch in chans]
                vals = [v.T if tr else v for v in vals]
                labels = self._projection_labels(n_ax)
                labels = labels.T if tr else labels
                cache = {}
            at, rmode, cache = self._draw_with(mode, cache)
            rgb = composite_rgb8(vals, [self.colours.get(ch, (255, 255, 255)) for ch in chans], ranges, labels,
                                 at, rmode, alpha / 100.0, self._sel_ids, cache, shape)
            p.view.clear_detail()
            p.view.setPixmap(QPixmap.fromImage(_qimage(rgb)))
            AW.show_outlines(p.view, labels, mode, alpha / 100.0)
        p.view.set_um_per_px(self.volume.voxel_um)
        p.view.set_cross(idx[c_ax] + 0.5, idx[r_ax] + 0.5)
        p.view.set_edges(EDGES[name])
        if changed:
            p.labels = labels
            p.values = dict(zip(chans, vals))
            p.native = False
            p.look = look
            self._names(name)
        self._draw_cells(name, native=False)
        if keep_slider:                       # the original-section slider, being dragged: its range is sections
            return
        if view != "slice":
            b0, b1 = self._box()[n_ax]
            span = ""
            if (b0, b1) != (0, self.volume.shape[n_ax]):              # a range along it: say which
                o_, v_ = self.volume.origin_um[n_ax], self.volume.voxel_um
                span = f" {(o_ + b0 * v_) / 1000:.2f}-{(o_ + b1 * v_) / 1000:.2f} mm"
            p.set_title(f"{name.capitalize()}    {'mean' if view == 'mean' else 'brightest'} along {AXIS_NAMES[n_ax]}{span}")
        else:
            p.set_title(f"{name.capitalize()}    {AXIS_NAMES[n_ax]} {self.cursor[n_ax] / 1000:.2f} mm"
                        + ("    rebuilt" if name == self.plane else ""))
        p.set_slider(self.volume.shape[n_ax] - 1, t)

    # ================================================================ the original sections

    def _nearest_k(self, pt) -> int:
        """The section (index into the series in order) nearest to an atlas point, among those it falls on."""
        if not self._order:
            return 0
        # the planes only (center, angles, scales): what this uses - not the landmarks, which a snapped section has
        # thousands of
        key = tuple((id(it.section), it.section.box, tuple(v for v in vars(it.section.placement).values()
                                                         if isinstance(v, (int, float, str, bool))))
                    for it in self._order)
        if self._near is None or self._near[0] != key:     # the sections' planes, once (a loop cost 16 ms a move)
            C, N, DU, DW, H = [], [], [], [], []
            for it in self._order:
                pl = it.section.placement
                du, dw = pl.dual()
                r0, c0, r1, c1 = it.section.box
                C.append(pl.centre)
                N.append(pl.normal())
                DU.append(du)
                DW.append(dw)
                H.append(((c1 - c0) * it.slide.um_per_px / 2, (r1 - r0) * it.slide.um_per_px / 2))
            self._near = (key, *(np.asarray(a, float) for a in (C, N, DU, DW, H)))
        _key, C, N, DU, DW, H = self._near
        dvec = np.asarray(pt, float)[None, :] - C
        d = np.abs(np.einsum("ij,ij->i", dvec, N))
        inside = ((np.abs(np.einsum("ij,ij->i", dvec, DU)) <= H[:, 0] * 1.05)
                  & (np.abs(np.einsum("ij,ij->i", dvec, DW)) <= H[:, 1] * 1.05))
        return int(np.argmin(d + np.where(inside, 0.0, 1e7)))

    @staticmethod
    def _nat_key(it, chans: tuple) -> tuple:
        return (id(it.section), chans, it.section.placement.signature())

    def _native_state(self, k: int) -> dict:
        it = self._order[k]
        chans = tuple(self._visible())
        key = self._nat_key(it, chans)
        st = self._nat_cache.get(key)
        ahead = self._ahead
        if st is None and ahead is not None and key in ahead[0] and not ahead[1].done():
            ahead[1].result()                 # being read ahead already: wait for it rather than read it twice
            st = self._nat_cache.get(key)
        if st is None:
            st = self._native_read(it, chans)
            self._keep_native(key, st)
        return st

    def _native_cached(self, k: int) -> bool:
        return self._nat_key(self._order[k], tuple(self._visible())) in self._nat_cache

    def _native_later(self, k: int) -> None:
        """Read original section k on the background thread (one at a time: the latest asked for); the view is
        drawn again when it is in."""
        it = self._order[k]
        chans = tuple(self._visible())
        key = self._nat_key(it, chans)
        pend = self._nat_pending
        if pend is not None and not pend[1].done():
            self._nat_pending = (key, pend[1], (it, chans, key))    # read next, once the one being read is in
            return

        def run(it=it, chans=chans, key=key):
            try:
                st = self._native_read(it, chans)
                if self._nat_key(it, chans) == key:
                    self._keep_native(key, st)
            except Exception as exc:                               # noqa: BLE001 - shown when read normally
                log.debug("reading a section while dragging: %s", exc)
                self._nat_failed.add(key)                          # read on the window's thread next: its error told
            nxt = self._nat_pending
            if nxt is not None and len(nxt) > 2 and nxt[2][2] not in self._nat_cache:
                self._nat_pending = (nxt[2][2], self._pool.submit(run, *nxt[2]))
            try:
                self._native_ready.emit()
            except RuntimeError:                                   # the window has closed
                pass
        try:
            self._nat_pending = (key, self._pool.submit(run))
        except RuntimeError:
            pass

    def _keep_native(self, key: tuple, st: dict) -> None:
        with self._nat_lock:
            self._nat_cache[key] = st
            while len(self._nat_cache) > 12:
                self._nat_cache.pop(next(iter(self._nat_cache)))

    def _native_read(self, it, chans: tuple) -> dict:
        """An original section as its view shows it: each channel at NATIVE_UM with its contrast (the channels
        read side by side), and the atlas's labels on the same grid. Safe on any thread."""
        sec, slide = it.section, it.slide

        def one(ch):
            img, upx_ = A.section_image(slide, sec, ch, NATIVE_UM, margin_um=0.0)
            pos = img[img > 0]
            rng = tuple(float(x) for x in np.percentile(pos, [1.0, 99.7])) if pos.size else (0., 1.)
            return img, upx_, rng
        if len(chans) > 1:
            with ThreadPoolExecutor(len(chans), thread_name_prefix="explorer-section") as pool:
                got = list(pool.map(one, chans))
        else:
            got = [one(ch) for ch in chans]
        imgs = {ch: g[0] for ch, g in zip(chans, got)}
        ranges = {ch: g[2] for ch, g in zip(chans, got)}
        upx = got[-1][1] if got else A.section_image(slide, sec, self.channels[0], NATIVE_UM, margin_um=0.0)[1]
        labels, _hemi, _u = A.section_labels(slide, sec, self.atlas, upx)
        r0, c0, r1, c1 = sec.box
        return {"item": it, "imgs": imgs, "ranges": ranges, "labels": labels, "upx": upx,
                "flip": bool(sec.placement.mirrored), "hx": (c1 - c0) * slide.um_per_px / 2.0,
                "hy": (r1 - r0) * slide.um_per_px / 2.0, "width": labels.shape[1], "height": labels.shape[0],
                "serial": next(self._serial), "overlay": {}}

    def _read_ahead(self) -> None:
        """Read the original sections either side of the one shown on a thread of their own, so that stepping
        to them shows them at once."""
        if self._ahead is not None and not self._ahead[1].done():
            return
        chans = tuple(self._visible())
        todo = []
        for k in (self._native_k + 1, self._native_k - 1):
            if 0 <= k < len(self._order):
                key = self._nat_key(self._order[k], chans)
                if key not in self._nat_cache:
                    todo.append((key, self._order[k]))
        if not todo:
            return

        def run():
            for key, it in todo:
                try:
                    st = self._native_read(it, chans)
                    if self._nat_key(it, chans) == key:          # its placement not changed meanwhile
                        self._keep_native(key, st)
                except Exception as exc:                           # noqa: BLE001 - only a head start
                    log.debug("reading ahead: %s", exc)
        try:
            self._ahead = ({key for key, _it in todo}, self._pool.submit(run))
        except RuntimeError:                  # the window has closed
            pass

    def _native_to_atlas(self, x: float, y: float) -> np.ndarray:
        st = self._nat
        xi = st["width"] - x if st["flip"] else x
        xy = np.array([[xi * st["upx"] - st["hx"], y * st["upx"] - st["hy"]]])
        return st["item"].section.placement.atlas_points(xy, (st["hx"], st["hy"]))[0]

    def _atlas_to_native(self, pt) -> tuple:
        st = self._nat
        pl = st["item"].section.placement
        du, dw = pl.dual()
        dvec = np.asarray(pt, float) - pl.centre
        q = pl.unwarp(np.array([[dvec @ du, dvec @ dw]]), (st["hx"], st["hy"]))[0]
        xi = (q[0] + st["hx"]) / st["upx"]
        return (st["width"] - xi if st["flip"] else xi), (q[1] + st["hy"]) / st["upx"]

    def _render_native(self) -> None:
        p = self.panels[self.plane]
        if (not self._native_cached(self._native_k)
                and self._nat_key(self._order[self._native_k], tuple(self._visible())) not in self._nat_failed):
            # A section not read yet: the rebuilt slice through it now, the original as soon as it is read (on the
            # background thread) - dragged or let go. Read here, it cost ~0.2 s and the slider stalled on every
            # one (2026-10-15); let go on one, 0.3-0.65 s off an SSD and seconds off a hard disk or short of
            # memory, the window still each time (7 Dec 2026).
            self._native_later(self._native_k)
            it = self._order[self._native_k]
            if p.native and self._nat is not None and self._nat["item"] is it:
                # The same section, other channels ticked: its picture stays until they are read, as zoomed. The
                # rebuilt slice in between, another size, re-fitted the view - twice (17 Dec 2026).
                x, y = self._atlas_to_native(self.cursor)
                p.view.set_cross(x, y)
                p.set_title(f"{self.plane.capitalize()}    section {it.number} (slide {it.slide_index})    "
                            "the channels ticked are being read")
                return
            self._render_volume(self.plane, keep_slider=True)
            p.set_title(f"{self.plane.capitalize()}    section {it.number} (slide {it.slide_index})    "
                        "rebuilt - the original is being read")
            return
        st = self._native_state(self._native_k)
        self._nat = st
        it = st["item"]
        chans = list(st["imgs"])
        ranges = [self._gain_range(ch, *self._native_range(ch, st)) for ch in chans]
        mode, alpha = self._mode(), self.sld_alpha.value()
        look = ("native", st["serial"], tuple(ranges), mode, self._heat.key if mode == HEAT else None, alpha,
                tuple(self._picked), self.chk_names.isChecked(),
                AW.LINE_RGB, AW.LINE_WIDTH)
        changed = p.look != look              # the same section the same way: only the crosshair moves
        if changed:
            vals = [st["imgs"][ch] for ch in chans]
            labels = st["labels"]
            at, rmode, ov = self._draw_with(mode, st["overlay"])
            rgb = composite_rgb8(vals, [self.colours.get(ch, (255, 255, 255)) for ch in chans], ranges, labels,
                                 at, rmode, alpha / 100.0, self._sel_ids, ov, labels.shape)
            if st["flip"]:                 # mounted face down: shown the atlas's way round, like the other views
                rgb, labels, vals = rgb[:, ::-1], labels[:, ::-1], [v[:, ::-1] for v in vals]
            p.view.setPixmap(QPixmap.fromImage(_qimage(rgb)))
            AW.show_outlines(p.view, labels, mode, alpha / 100.0)
        p.view.set_um_per_px(st["upx"])
        self._draw_cells(self.plane, native=True)
        x, y = self._atlas_to_native(self.cursor)
        p.view.set_cross(x, y)
        p.view.set_edges(EDGES[self.plane])
        if changed:
            p.labels = labels
            p.values = dict(zip(chans, vals))
            p.native = True
            p.look = look
            self._names(self.plane)
        n_ax = A.normal_axis(self.plane)
        pos = it.section.placement.centre[n_ax] / 1000.0
        p.set_title(f"{self.plane.capitalize()}    section {it.number} (slide {it.slide_index})    "
                        f"{AXIS_NAMES[n_ax]} {pos:.2f} mm    original")
        p.set_slider(len(self._order) - 1, self._native_k)
        if changed:
            self._detail_timer.start(0)
            self._read_ahead()

    def _native_detail(self) -> None:
        """Zoomed in on an original section: the part on screen at full resolution, outlines per pixel."""
        if not self._native_on() or self._nat is None:
            return
        p = self.panels[self.plane]
        st = self._nat
        it = st["item"]
        slide, sec = it.slide, it.section
        step = max(1, int(round(st["upx"] / slide.um_per_px)))
        rect = p.view.visible_rect()
        x0, y0 = max(0, int(math.floor(rect.left()))), max(0, int(math.floor(rect.top())))
        x1, y1 = min(st["width"], int(math.ceil(rect.right()))), min(st["height"], int(math.ceil(rect.bottom())))
        if (x1 <= x0 or y1 <= y0 or step == 1 or p.view.scale_factor() < 1.2
                or (x1 - x0) * (y1 - y0) * step * step > DETAIL_MAX_PX):
            p.view.clear_detail()
            return
        ix0, ix1 = (st["width"] - x1, st["width"] - x0) if st["flip"] else (x0, x1)
        r0, c0 = sec.box[0], sec.box[1]
        R0, C0 = r0 + y0 * step, c0 + ix0 * step
        chans = list(st["imgs"])
        # Read (and the atlas's labels worked out) on a thread, the window free meanwhile; drawn when in, if the
        # view still shows that part of that section (on the window's thread it held each zoom and step, 7 Dec 2026).
        token = (st["serial"], (x0, y0, x1, y1), tuple(chans))
        self._detail_token = token
        atlas, placement, half, um = self.atlas, sec.placement, (st["hx"], st["hy"]), slide.um_per_px

        def run():
            try:
                def crop(ch):
                    return slide.crop(ch, R0, r0 + y1 * step, C0, c0 + ix1 * step, 1)
                if len(chans) > 1:            # the channels read side by side
                    with ThreadPoolExecutor(len(chans), thread_name_prefix="explorer-detail") as pool:
                        crops = list(pool.map(crop, chans))
                else:
                    crops = [crop(ch) for ch in chans]
                if not crops:
                    return
                xs = (np.arange(crops[0].shape[1]) + (C0 - c0) + 0.5) * um - half[0]
                ys = (np.arange(crops[0].shape[0]) + (R0 - r0) + 0.5) * um - half[1]
                labels, _hemi = A.plane_labels(placement, atlas, xs, ys, half)
            except Exception as exc:                            # noqa: BLE001 - no detail then
                log.debug("explorer: the detail: %s", exc)
                return
            try:
                self._detail_read.emit((token, crops, labels))
            except RuntimeError:                                # the window closed meanwhile
                pass
        threading.Thread(target=run, name="explorer-detail", daemon=True).start()

    def _detail_arrived(self, msg) -> None:
        token, crops, labels = msg
        st = self._nat
        if (token != getattr(self, "_detail_token", None) or st is None or st["serial"] != token[0]
                or not self._native_on()):
            return                                              # the view moved on meanwhile
        self._detail_token = None
        p = self.panels[self.plane]
        x0, y0, x1, y1 = token[1]
        chans = list(token[2])
        mode = self._mode()
        at, rmode, _c = self._draw_with(mode, None)
        rgb = composite_rgb8(crops, [self.colours.get(ch, (255, 255, 255)) for ch in chans],
                             [self._gain_range(ch, *self._native_range(ch, st)) for ch in chans], labels, at,
                             rmode, self.sld_alpha.value() / 100.0, self._sel_ids)
        if st["flip"]:
            rgb, labels = rgb[:, ::-1], labels[:, ::-1]
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)
        p.view.set_detail(QPixmap.fromImage(_qimage(rgb)), rect)
        p.view.set_detail_outlines(labels if mode == "Outlines" else None, rect)

    # ================================================================ names, readout, moving about

    def _names_soon(self, name: str) -> None:
        if self.chk_names.isChecked():
            QTimer.singleShot(180, self, lambda: self._names(name))   # dropped with the explorer (closed meanwhile)

    def _names(self, name: str) -> None:
        p = self.panels[name]
        if self.chk_names.isChecked() and p.labels is not None:
            p.view.names.show(p.labels, self.atlas)
        else:
            p.view.names.clear()

    def _point_at(self, name: str, x: float, y: float) -> Optional[np.ndarray]:
        """The atlas point under view pixel x, y."""
        p = self.panels[name]
        if p.labels is None:
            return None
        if getattr(p, "native", False):
            return self._native_to_atlas(x, y)
        n_ax, r_ax, c_ax = PANELS[name]
        pt = self.cursor.copy()
        pt[c_ax] = self.volume.origin_um[c_ax] + x * self.volume.voxel_um
        pt[r_ax] = self.volume.origin_um[r_ax] + y * self.volume.voxel_um
        return pt

    def _clicked(self, name: str, x: float, y: float) -> None:
        pt = self._point_at(name, x, y)
        if pt is None:
            return
        self.cursor = pt
        if name != self.plane and self._native_on():
            self._native_k = self._nearest_k(pt)
        self.render_all()
        self._hover(name, x, y)

    def _right_clicked(self, name: str, x: float, y: float) -> None:
        p = self.panels[name]
        r, c = int(y), int(x)
        if p.labels is None or not (0 <= r < p.labels.shape[0] and 0 <= c < p.labels.shape[1]):
            return
        sid = int(p.labels[r, c])
        if self._adding():
            if sid:
                self._select(sid, add=True)
            return
        self._select(None if (sid == 0 or self._picked == [sid]) else sid)

    def _pick_colour(self, sid: int) -> tuple:
        """A region picked out's color in 3-D and in the list: PICK_COLOURS by the order picked."""
        k = self._picked.index(sid) if sid in self._picked else 0
        return PICK_COLOURS[k % len(PICK_COLOURS)]

    def _adding(self) -> bool:
        """Whether a pick adds to those picked out: Pick several ticked, or Ctrl held."""
        return self.chk_several.isChecked() or bool(QGuiApplication.keyboardModifiers() & Qt.ControlModifier)

    def _take_out(self) -> None:
        for it in self.lst_picked.selectedItems():
            sid = int(it.data(Qt.UserRole))
            if sid in self._picked:
                self._select(sid, add=True)                     # picked: taken back out

    def _go_to(self, sid: int) -> None:
        """The crosshair to the middle of a region picked out."""
        if self.volume is None:
            return
        f, _shrunk, labels = self._texture()
        m = np.isin(labels, np.fromiter(descendants(self.atlas, sid), np.int64))
        if not m.any():
            self.status.showMessage(f"{self.atlas.shown(sid)} is outside the part of the brain rebuilt", 8000)
            return
        zz, yy, xx = np.nonzero(m)
        mid = np.array([zz.mean(), yy.mean(), xx.mean()])
        self.cursor = self.volume.origin_um + (mid * f + f / 2.0) * self.volume.voxel_um
        self._native_k = self._nearest_k(self.cursor)
        self.render_all()

    def _region_chosen(self, index: int) -> None:
        if index < 0:
            return
        sid = self.cmb_region.itemData(index)
        if sid is None:
            return
        adding = self._adding()
        self._select(int(sid), add=adding)
        if int(sid) in self._picked:
            self._go_to(int(sid))

    def _select(self, sid: Optional[int], add: bool = False) -> None:
        """Pick a region out (it and its subregions) in every view - the only one, or with `add` one more of
        those picked out (taken back out if it was one); None lets go of them all."""
        if sid is None:
            self._picked = []
        elif add:
            self._picked = [x for x in self._picked if x != sid] if sid in self._picked else self._picked + [sid]
        else:
            self._picked = [sid]
        self._selected = self._picked[-1] if self._picked else None
        ids: set = set()
        for x in self._picked:
            ids |= set(descendants(self.atlas, x))
        self._sel_ids = ids or None
        if not self._picked:
            self.lbl_sel.setText(HINT_PICK)
        elif len(self._picked) == 1:
            self.lbl_sel.setText(f"{self.atlas.shown(self._selected)}  -  {self.atlas.name_of(self._selected)}")
        else:
            self.lbl_sel.setText(f"{len(self._picked)} regions picked out, together one area")
        self.lst_picked.clear()
        for x in self._picked:
            it = QListWidgetItem(f"{self.atlas.shown(x)}  -  {self.atlas.name_of(x)}")
            it.setData(Qt.UserRole, int(x))
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(*self._pick_colour(x)))
            it.setIcon(QIcon(swatch))
            self.lst_picked.addItem(it)
        several = len(self._picked) > 1
        self.lst_picked.setVisible(several)
        self.b_takeout.setVisible(several)
        self.render_all()
        self._tex_timer.start(50)

    def _hover(self, name: str, x: float, y: float) -> None:
        p = self.panels[name]
        if p.labels is None or self.volume is None:
            return
        r, c = int(y), int(x)
        if not (0 <= r < p.labels.shape[0] and 0 <= c < p.labels.shape[1]):
            self.readout.setText(" ")
            return
        pt = self._point_at(name, x, y)
        sid = int(p.labels[r, c])
        side = "left" if pt[2] >= self.atlas.midline_ml_um else "right"
        where = f"AP {pt[0] / 1000:.2f}   DV {pt[1] / 1000:.2f}   ML {pt[2] / 1000:.2f} mm"
        region = f"{self.atlas.shown(sid)}  -  {self.atlas.name_of(sid)}  ({side})" if sid else "outside the brain"
        if sid and self._mode() == HEAT:
            v = self._heat.value(sid)
            region += f"   {self.cmb_heat.currentText()}: " + ("not measured" if v is None else f"{v:.4g}")
        vals = "   ".join(f"{ch} {int(v[r, c])}" for ch, v in (p.values or {}).items())
        if getattr(p, "native", False):
            it = self._nat["item"]
            src = f"section {it.number}, slide {it.slide_index} (original)"
        else:
            idx = self.volume.clamp(self.volume.index_of(pt))
            s = int(self.volume.source[idx])
            src = (f"from section {self.volume.items[s].number}, slide {self.volume.items[s].slide_index}"
                   if s >= 0 else "no section reaches here")
        self.readout.setText(f"{region}      {where}      {vals}      {src}")

    def _step(self, name: str, d: int) -> None:
        p = self.panels[name]
        p.slider.setValue(p.slider.value() + d)

    def _slider(self, name: str, v: int) -> None:
        if self.volume is None:
            return
        if name == self.plane and self._native_on():
            self._native_k = int(v)
            pl = self._order[self._native_k].section.placement
            n = pl.normal()
            self.cursor = self.cursor - float((self.cursor - pl.centre) @ n) * n   # onto that section's plane
        else:
            n_ax = PANELS[name][0]
            self.cursor = self.cursor.copy()
            self.cursor[n_ax] = self.volume.origin_um[n_ax] + (v + 0.5) * self.volume.voxel_um
            if self._native_on():
                self._native_k = self._nearest_k(self.cursor)
        self._render_timer.start(15)

    def _changed(self, texture: bool = False) -> None:
        self._render_timer.start(30)
        if texture:
            self._tex_timer.start(250)

    # ================================================================ 3-D

    def _texture(self) -> tuple:
        """The volume shrunk for the 3-D view (its block factor, each channel, the atlas's labels on it)."""
        if self._tex is None:
            vol = self.volume
            f = max(1, int(math.ceil(max(vol.shape) / TEXTURE_MAX)))
            names = list(vol.channels)
            nz, ny, nx = (-(-n // f) for n in vol.shape)
            stack = np.empty((len(names), nz, ny, nx), np.float32)
            # a channel to a thread (the compiled loop, and numpy's sums, let go of the interpreter)
            with ThreadPoolExecutor(max(1, min(len(names), os.cpu_count() or 1)), thread_name_prefix="texture") as pool:
                list(pool.map(lambda i: _block_mean3d(vol.channels[names[i]], f, stack[i]), range(len(names))))
            cz, cy, cx = (vol.origin_um[a] + (np.arange(n) * f + f / 2.0) * vol.voxel_um
                          for a, n in enumerate((nz, ny, nx)))
            labels = A._grid_labels(self.atlas, {0: cz, 1: cy, 2: cx})
            self._tex = (f, {ch: stack[i] for i, ch in enumerate(names)}, labels)
            self._tex_flat = (stack.reshape(len(names), nz * ny * nx), {ch: i for i, ch in enumerate(names)})
            self._shell = self._region = None
        return self._tex

    def _shell_mask(self) -> np.ndarray:
        """The brain's outline on the texture's grid: its labeled voxels with an unlabeled one beside them."""
        labels = self._texture()[2]
        if self._shell is None:
            brain = labels > 0
            self._shell = brain & ~ndimage.binary_erosion(brain)
        return self._shell

    def _region_mask(self) -> tuple:
        """The regions picked out on the texture's grid, together: their voxels and the outer ring round them
        all - (None, None) if none is there. Each one's own voxels: _region_parts."""
        self._region_masks()
        return self._region[1], self._region[2]

    def _region_parts(self) -> list:
        """[(region, its voxels)] of the regions picked out that are there, in the order picked."""
        self._region_masks()
        return self._region[3]

    def _region_masks(self) -> None:
        labels = self._texture()[2]
        key = tuple(self._picked)
        if self._region is None or self._region[0] != key:
            parts = []
            for x in self._picked:
                mx = np.isin(labels, np.fromiter(descendants(self.atlas, x), np.int64))
                if mx.any():
                    parts.append((x, mx))
            if not parts:
                self._region = (key, None, None, [])
            else:
                m = np.logical_or.reduce([mx for _x, mx in parts])
                self._region = (key, m, m & ~ndimage.binary_erosion(m), parts)

    def _tex_index(self, idx) -> tuple:
        if self._tex is None:
            return (0, 0, 0)
        f = self._tex[0]
        return tuple(int(i // f) for i in idx)

    def rgba(self) -> np.ndarray:
        """The 3-D view's picture: the channels in their colors, each voxel as opaque as it is bright
        (above the threshold), the brain's outline faintly, the region picked out more strongly."""
        f, shrunk, labels = self._texture()
        chans = self._visible()
        shape = labels.shape
        ranges = [self._gain_range(ch, *self._ranges[ch]) for ch in chans]
        cols = [np.asarray(self.colours.get(ch, (255, 255, 255)), np.float32) for ch in chans]
        thr = self.sld_thr.value() / 100.0
        op = self.sld_op.value() / 100.0
        shell = self._shell_mask() if self.chk_shell.isChecked() else None
        m, ring = self._region_mask() if self.chk_region3d.isChecked() and self._sel_ids else (None, None)
        parts = self._region_parts() if m is not None else []
        col = np.asarray(self._pick_colour(int(parts[0][0])), np.float32) if parts else None
        if col is None:
            m = ring = None
        kern = A._kernels()
        if kern is not None:                  # every voxel in one compiled pass, as below
            flat, row = self._tex_flat
            out = np.empty((labels.size, 4), np.uint8)
            none, zero3 = np.zeros(1, bool), np.zeros(3, np.float32)
            kern.rgba_voxels(flat, np.array([row[ch] for ch in chans], np.int64),
                             np.array([lo for lo, _hi in ranges], np.float32),
                             np.array([max(hi - lo, 1e-6) for lo, hi in ranges], np.float32),
                             np.array(cols, np.float32).reshape(len(chans), 3), np.float32(thr),
                             np.float32(max(1.0 - thr, 1e-6)), np.float32(1.2), np.float32(op),
                             shell.ravel() if shell is not None else none, shell is not None,
                             m.ravel() if m is not None else none, ring.ravel() if m is not None else none,
                             m is not None, np.float32(0.6), 0.4 * col if m is not None else zero3,
                             col if m is not None else zero3, out)
            out = out.reshape(shape + (4,))
            self._colour_parts(out, parts, ring, col)
            return out
        rgb = np.zeros(shape + (3,), np.float32)
        inten = np.zeros(shape, np.float32)
        for ch, (lo, hi), c in zip(chans, ranges, cols):
            v = np.clip((shrunk[ch] - lo) / max(hi - lo, 1e-6), 0, 1)
            rgb += v[..., None] * c
            inten = np.maximum(inten, v)
        alpha = np.clip((inten - thr) / max(1.0 - thr, 1e-6), 0, 1) ** 1.2 * op * 255.0
        if shell is not None:
            faint = shell & (alpha < 22)
            rgb[faint] = (150.0, 160.0, 175.0)
            alpha[faint] = 22.0
        if m is not None:
            alpha[~m] *= 0.3                                   # the rest steps back
            rgb[ring] = col
            alpha[ring] = np.maximum(alpha[ring], 120.0)
            inner = m & ~ring
            rgb[inner] = 0.6 * rgb[inner] + 0.4 * col
            alpha[inner] = np.maximum(alpha[inner], 14.0)
        out = np.empty(shape + (4,), np.uint8)
        out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        out[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        self._colour_parts(out, parts, ring, col)
        return out

    def _colour_parts(self, out: np.ndarray, parts: list, ring, col) -> None:
        """Each of several regions picked out in its own color: drawn above in the first one's - the outer ring
        that color, the inside 0.6 of the picture and 0.4 of it - so each other one's share moved to its own."""
        if len(parts) < 2 or ring is None:
            return
        for x, mx in parts[1:]:
            cx = np.asarray(self._pick_colour(int(x)), np.float32)
            rx, ix = mx & ring, mx & ~ring
            out[rx, :3] = np.clip(cx, 0, 255).astype(np.uint8)
            if ix.any():
                v = out[ix, :3].astype(np.float32) + 0.4 * (cx - col)
                out[ix, :3] = np.clip(np.rint(v), 0, 255).astype(np.uint8)

    def _update_3d(self) -> None:
        if self.volume is None:
            return
        if not self.view3d.available:
            return
        f = self._texture()[0]
        rgba = self.rgba()
        ext = tuple(n * f * self.volume.voxel_um / 1000.0 for n in rgba.shape[:3])
        self.view3d.set_volume(rgba, ext)
        self.view3d.set_slices(*self._tex_index(self._idx()))
        self.view3d.title.setText(f"3D    {self.name}")

    # ================================================================ export

    def view_picture(self, name: str) -> Optional[QImage]:
        """A view as it is shown now - its zoom and position, colors, outlines, names, the regions picked out and
        the scale bar - or the 3D view's drawing; not the crosshair or the 3D view's slice frames."""
        k = self._save_scale()
        if name == "3d":
            return self.view3d.picture(k)
        return self.panels[name].view.render_image(k)

    def _save_scale(self) -> float:
        """How many times its size on screen a view is saved at (Export's 'Save view...' size)."""
        return float(self.cmb_save_scale.currentData()) if hasattr(self, "cmb_save_scale") else 4.0

    def _full_possible(self, name: str) -> bool:
        """`name` the view showing an original section (Save full resolution)."""
        return name == self.plane and self._native_on() and self._nat is not None and self._view_mode() == "slice"

    def _full_region(self) -> Optional[tuple]:
        """The original section's part on screen: (x0, y0, x1, y1) in its view's pixels, and the scan pixels in one."""
        st = self._nat
        p = self.panels[self.plane]
        step = max(1, int(round(st["upx"] / st["item"].slide.um_per_px)))
        rect = p.view.visible_rect()
        x0, y0 = max(0, int(math.floor(rect.left()))), max(0, int(math.floor(rect.top())))
        x1, y1 = min(st["width"], int(math.ceil(rect.right()))), min(st["height"], int(math.ceil(rect.bottom())))
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1), step

    def _full_detail(self, parent=None) -> Optional[bool]:
        """Lay the original section's part on screen over its view at the scan's own pixels (its outlines on a
        FULL_OUTLINE_UM grid), read on a thread under a progress window: True when laid (undone by _full_done), False
        if canceled, None if there is nothing to read or it is too large (the user told)."""
        st = self._nat
        got = self._full_region()
        if got is None:
            return None
        (x0, y0, x1, y1), step = got
        n_px = (x1 - x0) * (y1 - y0) * step * step
        if n_px > FULL_MAX_PX:
            QMessageBox.information(parent or self, "Save image", f"The part on screen is {n_px / 1e6:.0f} million "
                                    f"pixels at full resolution, more than {FULL_MAX_PX / 1e6:.0f} million: zoom in "
                                    f"and save it in parts.")
            return None
        look = self._look()
        H, W = (y1 - y0) * step, (x1 - x0) * step
        state = {"done": 0, "out": None, "error": None, "cancel": False}

        def run():
            try:
                state["out"] = _full_rgb(st, (x0, y0, x1, y1), step, look, state)
            except Exception as exc:                            # noqa: BLE001 - told below
                state["error"] = str(exc) or type(exc).__name__
        dlg = ProgressDialog(f"Reading the section at full resolution ({W} x {H} pixels)...", "Cancel", 0, H,
                             parent or self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoReset(False)
        dlg.setAutoClose(False)
        dlg.canceled.connect(lambda: state.update(cancel=True))
        th = threading.Thread(target=run, name="explorer-full", daemon=True)
        th.start()
        while th.is_alive():
            dlg.setValue(min(state["done"], H - 1))
            QApplication.processEvents()
            th.join(0.03)
        dlg.canceled.disconnect()                               # closing it says 'canceled' too
        dlg.close()
        if state["cancel"]:
            return False
        if state["error"] is not None or state["out"] is None:
            QMessageBox.warning(parent or self, "Save full resolution", f"Could not read the section: {state['error']}")
            return None
        pix, lines = QPixmap.fromImage(state["out"][0]), state["out"][1]
        view = self.panels[self.plane].view
        self._detail_token = None                               # a zoom's own detail on its way: not wanted now
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)
        view.set_detail(pix, rect)
        view.set_detail_outlines(lines, rect)
        return True

    def _look(self, chans: Optional[list] = None) -> dict:
        """How the original sections are drawn now, for _full_rgb and section_picture (on another thread): these
        channels (the ones ticked unless given), with their colors and brightness."""
        chans = list(self._visible() if chans is None else chans)
        mode = self._mode()
        at, rmode, _c = self._draw_with(mode, None)
        gains = {ch: self.sld_ch[ch].value() for ch in chans}           # (every channel has its slider)
        ranges_now = dict(self._ranges)

        def ranges(st, chans=chans):
            out = []
            for ch in chans:
                lo, hi = ranges_now.get(ch) or st["ranges"][ch]
                g = 2.0 ** ((50 - gains[ch]) / 25.0)                # as _gain_range
                out.append((lo, lo + (hi - lo) * g))
            return out
        return {"chans": chans, "colours": [self.colours.get(ch, (255, 255, 255)) for ch in chans], "ranges": ranges,
                "mode": mode, "at": at, "rmode": rmode, "alpha": self.sld_alpha.value() / 100.0, "sel": self._sel_ids,
                "atlas": self.atlas}

    def _full_done(self) -> None:
        """The view as before _full_detail (its zoom's own detail read again)."""
        self.panels[self.plane].view.clear_detail()
        self._native_detail()

    def _full_image(self) -> QImage:
        """The original section's view (its full detail laid) at one picture pixel per scan pixel: only the section's
        part on screen, its lines, names and scale bar drawn some times larger (not ~30 times, as the picture: they
        hid it), the scale bar in its corner."""
        view = self.panels[self.plane].view
        (x0, y0, x1, y1), step = self._full_region()
        k = step / max(view.scale_factor() * float(view.devicePixelRatioF()), 1e-9)   # render_image: k x the screen's pixels
        src = view.mapFromScene(QRectF(x0, y0, x1 - x0, y1 - y0)).boundingRect().intersected(view.viewport().rect())
        img = view.render_image(k, deco=max(4.0, k / 4.0), source=src)
        return img.convertToFormat(QImage.Format_RGB888)         # no alpha: a quarter less to write

    def _view_label(self, name: str) -> str:
        """A view's file name part: which view, and what it shows."""
        if name == "3d":
            return "3d"
        kind = self._view_mode()
        if kind != "slice":
            return f"{name}_{kind}"
        n_ax = PANELS[name][0]
        return f"{name}_{AXIS_NAMES[n_ax]}{self.cursor[n_ax] / 1000:.2f}mm"

    # the Save image dialog's formats: PNG, TIFF, and for a slice view PDF and SVG (lines and text kept as such)
    RASTER_FILTERS = "PNG image (*.png);;TIFF image (*.tif *.tiff)"
    VECTOR_FILTERS = ("PDF, outlines, names and scale bar as vectors (*.pdf);;"
                      "SVG, outlines, names and scale bar as vectors (*.svg)")

    def _save_view(self, name: str, full: bool = False) -> None:
        """Save one view as it is shown, as an image file (PNG, TIFF), or a slice view as a PDF or SVG; `full` (an
        original section's view): its part on screen read from the scan at its own pixels first."""
        if name == "3d" and self.volume is None:
            QMessageBox.information(self, "Save the view", "This view has nothing drawn to save.")
            return
        if name != "3d" and self.panels[name].view._item.pixmap().isNull():
            QMessageBox.information(self, "Save the view", "This view has nothing drawn to save.")
            return
        start = Path(str(self.settings.value("atlas/view_dir", str(Path.home()))))
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.name)
        full = full and self._full_possible(name)
        stem = f"{safe}_{self._view_label(name)}{'_full' if full else ''}"
        filters = self.RASTER_FILTERS + ("" if name == "3d" else ";;" + self.VECTOR_FILTERS)
        last = str(self.settings.value("atlas/view_format", "png"))
        chosen = next((f for f in filters.split(";;") if f"*.{last}" in f), None)
        path, flt = QFileDialog.getSaveFileName(self, "Save the view", str(start / f"{stem}.{last if chosen else 'png'}"),
                                                filters, chosen or "")
        if not path:
            return
        ext = Path(path).suffix.lower().lstrip(".")
        if ext not in ("png", "tif", "tiff", "pdf", "svg"):     # none typed: the chosen filter's
            ext = "pdf" if "*.pdf" in flt else "svg" if "*.svg" in flt else "tif" if "*.tif" in flt else "png"
            path += "." + ext
        if name == "3d" and ext in ("pdf", "svg"):
            ext, path = "png", str(Path(path).with_suffix(".png"))
        self.settings.setValue("atlas/view_dir", str(Path(path).parent))
        self.settings.setValue("atlas/view_format", "tif" if ext == "tiff" else ext)
        laid = None
        if full:
            laid = self._full_detail()
            if not laid:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if ext in ("pdf", "svg"):
                ok = self.panels[name].view.save_vector(path)
            else:
                img = self._full_image() if laid else self.view_picture(name)
                # a full-resolution PNG lightly compressed: hundreds of megapixels took half a minute at Qt's default
                ok = img is not None and not img.isNull() and img.save(path, None, 85 if laid else -1)
        finally:
            QApplication.restoreOverrideCursor()
            if laid:
                self._full_done()
        if not ok:
            QMessageBox.warning(self, "Save the view", f"Could not write {path}.")
            return
        self.status.showMessage(f"saved {path}", 10000)

    def save_views(self, out: Path) -> list:
        """Every view as shown (PNG) and each slice view's channels as float32 TIFFs of the values it shows, with
        views.json; the files written."""
        import tifffile                                             # noqa: PLC0415
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.name)
        box_mm = [[round((self.volume.origin_um[i] + a * self.volume.voxel_um) / 1000.0, 3),
                   round((self.volume.origin_um[i] + b * self.volume.voxel_um) / 1000.0, 3)] for i, (a, b) in enumerate(self._box())]
        files, info = [], {"series": self.name, "views": self._view_mode(), "voxel_um": float(self.volume.voxel_um),
                           "projection_box_mm": dict(zip(AXIS_NAMES, box_mm)) if self._view_mode() != "slice" else None,
                           "cursor_um": [float(v) for v in self.cursor],
                           "picked": [self.atlas.shown(x) for x in self._picked], "files": {}}
        if self._mode() == HEAT:
            info["regions_colored_by"] = {"measure": self.cmb_heat.currentText(), "column": self._heat.measure,
                                          "colormap": HEAT_CMAP, "dark": self._heat.lo, "bright": self._heat.hi}
        for name in list(self.panels) + ["3d"]:
            img = self.view_picture(name)
            if img is not None and not img.isNull():
                path = out / f"{safe}_{self._view_label(name)}.png"
                img.save(str(path))
                files.append(path)
                info["files"][path.name] = "the view as shown"
            p = self.panels.get(name)
            if p is not None and p.values and not p.native:       # what a rebuilt view shows, its values
                for ch, v in p.values.items():
                    path = out / f"{safe}_{self._view_label(name)}_ch{ch}.tif"
                    tifffile.imwrite(str(path), np.asarray(v, np.float32), imagej=True,
                                     resolution=(1.0 / self.volume.voxel_um, 1.0 / self.volume.voxel_um),
                                     metadata={"unit": "um"})
                    files.append(path)
                    info["files"][path.name] = f"channel {ch}: {self._view_label(name).replace('_', ' ')}, its values"
        path = out / "views.json"
        path.write_text(json.dumps(info, indent=1), encoding="utf-8")
        files.append(path)
        return files

    def _save_sections(self) -> None:
        """Every section of this brain as an image (section_picture), into a folder: low or full resolution."""
        if self.volume is None or not self._order:
            return
        def span(vals):                                         # "0.64" or "0.32-0.64", from the loaded scans
            lo, hi = min(vals), max(vals)
            return f"{lo:.3g}" if abs(hi - lo) < 1e-6 * hi else f"{lo:.3g}-{hi:.3g}"
        scans = [float(it.slide.um_per_px) for it in self._order]
        views = [u * max(1, int(round(NATIVE_UM / u))) for u in scans]     # the view's pixels (section_image's step)
        dlg = QDialog(self)
        dlg.setWindowTitle("Save all sections with atlas overlay")
        form = QFormLayout(dlg)
        cmb_res = QComboBox()
        cmb_res.addItem(f"Low: the view's {span(views)} µm pixels, drawn 4× larger (quick)", False)
        cmb_res.addItem(f"Full: the scans' own {span(scans)} µm pixels (slow)", True)
        cmb_res.setToolTip("The sizes are those of the images loaded: the view reads every scan at about "
                           f"{NATIVE_UM:g} µm\n(a whole number of the scan's pixels), and Full at the scan's own pixels.")
        cmb_res.setCurrentIndex(1 if self.settings.value("atlas/sections_full", False, type=bool) else 0)
        cmb_fmt = QComboBox()
        cmb_fmt.addItems(["PNG", "TIFF", "PDF (atlas, text and scale bar as vectors)", "SVG (atlas, text and scale bar as vectors)"])
        fmt0 = str(self.settings.value("atlas/sections_format", "PNG"))
        cmb_fmt.setCurrentIndex(max(0, next((i for i in range(cmb_fmt.count()) if cmb_fmt.itemText(i).startswith(fmt0)), 0)))
        numbers = [it.number for it in self._order]
        ed_sec = QLineEdit(str(self.settings.value("atlas/sections_which", "") or ""))
        ed_sec.setPlaceholderText("All sections" if len(numbers) > 1 else "The one section")
        ed_sec.setClearButtonEnabled(True)
        ed_sec.setToolTip("Which sections to save, by their numbers: empty for all of them, or numbers and ranges\n"
                          f"such as 1-5, 8, 12. This brain's sections are {min(numbers)}-{max(numbers)}.")
        sec_note = QLabel("")
        sec_note.setObjectName("hint")
        ch_box = QWidget()
        ch_row = QHBoxLayout(ch_box)
        ch_row.setContentsMargins(0, 0, 0, 0)
        chk_chan = {}
        for ch in self.channels:                                # every channel, each in its color; all by default
            c = QCheckBox(ch)
            c.setChecked(True)
            r_, g_, b_ = self.colours.get(ch, (255, 255, 255))
            c.setStyleSheet(f"QCheckBox {{ color: rgb({r_}, {g_}, {b_}); }}")
            c.setToolTip(f"Save {ch} in the pictures, in its color and brightness as set here.")
            chk_chan[ch] = c
            ch_row.addWidget(c)
        ch_row.addStretch(1)
        chk_names = QCheckBox("Write the regions' names")
        chk_names.setChecked(self.settings.value("atlas/sections_names", True, type=bool))
        chk_names.setToolTip("Each region's acronym on it, as the views write them, where the region is large\n"
                             "enough to hold it (none if 'Show the atlas' is unticked).")
        spn_names = QDoubleSpinBox()
        spn_names.setRange(3.0, 60.0)
        spn_names.setDecimals(0)
        spn_names.setSingleStep(1.0)
        spn_names.setValue(float(self.settings.value("atlas/sections_name_size", 10.0)))
        spn_names.setToolTip("The names' text size, in pixels of a picture 1200 pixels high (a larger picture,\n"
                             "such as a full-resolution one, writes them larger to match: they keep their size\n"
                             "on the section). The caption is 14. Larger names fit in fewer regions.")
        chk_names.toggled.connect(spn_names.setEnabled)
        spn_names.setEnabled(chk_names.isChecked())
        names_box = row(chk_names, QLabel("size"), spn_names, stretch_last=False)
        chk_cap = QCheckBox("Write the section's number, slide and position on it")
        chk_cap.setChecked(self.settings.value("atlas/sections_caption", True, type=bool))
        form.addRow("Sections", ed_sec)
        form.addRow("", sec_note)
        form.addRow("Channels", ch_box)
        form.addRow("", names_box)
        form.addRow("Resolution", cmb_res)
        form.addRow("Format", cmb_fmt)
        form.addRow("", chk_cap)
        mode = self._mode()
        over = ("no atlas over them ('Show the atlas' is unticked)" if mode == "Off" else
                f"the atlas drawn over each as now ({mode.lower()})")
        hint = QLabel(f"Each section as cut ({self.plane}): its original image with the channels "
                      f"ticked above, in their colors and brightness as set, and {over}.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        form.addRow(hint)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Save...")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def channels_changed(*_a) -> None:
            sections_changed(ed_sec.text())

        def sections_changed(text: str) -> None:
            if not any(c.isChecked() for c in chk_chan.values()):
                sec_note.setText("Tick at least one channel.")
                bb.button(QDialogButtonBox.Ok).setEnabled(False)
                return
            try:
                got = parse_sections(text, numbers)
            except ValueError as exc:
                sec_note.setText(str(exc)[:1].upper() + str(exc)[1:] + ".")
                bb.button(QDialogButtonBox.Ok).setEnabled(False)
                return
            sec_note.setText(("The one section." if len(got) == 1 else f"All {len(got)} sections.") if len(got) == len(numbers) else
                             f"{len(got)} of the {len(numbers)} sections: {', '.join(map(str, got[:12]))}"
                             + (" ..." if len(got) > 12 else "") + ".")
            bb.button(QDialogButtonBox.Ok).setEnabled(True)

        ed_sec.textChanged.connect(sections_changed)
        for c in chk_chan.values():
            c.toggled.connect(channels_changed)
        sections_changed(ed_sec.text())
        if dlg.exec() != QDialog.Accepted:
            return
        which = set(parse_sections(ed_sec.text(), numbers))
        self.settings.setValue("atlas/sections_which", ed_sec.text().strip())
        fmt = cmb_fmt.currentText().split()[0]
        full, ext = bool(cmb_res.currentData()), {"TIFF": "tif"}.get(fmt, fmt.lower())
        caption = chk_cap.isChecked()
        self.settings.setValue("atlas/sections_full", full)
        self.settings.setValue("atlas/sections_format", fmt)
        self.settings.setValue("atlas/sections_caption", caption)
        self.settings.setValue("atlas/sections_names", chk_names.isChecked())
        self.settings.setValue("atlas/sections_name_size", spn_names.value())
        save_chans = [ch for ch in self.channels if chk_chan[ch].isChecked()]
        out = QFileDialog.getExistingDirectory(self, "Save the sections into",
                                               str(self.settings.value("atlas/view_dir", str(Path.home()))))
        if not out:
            return
        self.settings.setValue("atlas/view_dir", out)
        out = Path(out)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.name)
        look, chans, order, n_ax = (self._look(save_chans), tuple(save_chans), [it for it in self._order if it.number in which],
                                    A.normal_axis(self.plane))
        look.update(names=chk_names.isChecked(), name_px=spn_names.value())
        state = {"done": 0, "k": 0, "files": [], "error": None, "cancel": False}

        def run():
            try:
                for k, it in enumerate(order):
                    if state["cancel"]:
                        return
                    state["k"], state["done"] = k, 0
                    st = self._native_read(it, chans)
                    c = it.section.placement.centre[n_ax] / 1000.0
                    text = (f"section {it.number}   slide {it.slide_index}   {AXIS_NAMES[n_ax]} {c:.2f} mm   "
                            f"{self.atlas.name}") if caption else ""
                    path = out / f"{safe}_section{it.number:03d}_{AXIS_NAMES[n_ax]}{c:.2f}mm{'_full' if full else ''}.{ext}"
                    ok = save_section(path, st, look, full, text, state)
                    if ok is None:
                        return
                    if not ok:
                        raise OSError(f"could not write {path}")
                    state["files"].append(path)
            except Exception as exc:                            # noqa: BLE001 - told below
                state["error"] = str(exc) or type(exc).__name__
        prog = ProgressDialog("Saving the sections...", "Cancel", 0, len(order) * 1000, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setAutoReset(False)
        prog.setAutoClose(False)
        prog.canceled.connect(lambda: state.update(cancel=True))
        th = threading.Thread(target=run, name="explorer-sections", daemon=True)
        th.start()
        while th.is_alive():
            k = state["k"]
            rows = max(1, int(order[k].section.box[2] - order[k].section.box[0]))
            part = min(999, 1000 * state["done"] // rows) if full else 0
            prog.setLabelText(f"Saving section {k + 1} of {len(order)}{' at full resolution' if full else ''}...")
            prog.setValue(min(len(order) * 1000 - 1, k * 1000 + part))
            QApplication.processEvents()
            th.join(0.05)
        prog.canceled.disconnect()
        prog.close()
        n = len(state["files"])
        if state["error"] is not None:
            QMessageBox.warning(self, "Save all sections with atlas overlay", f"{n} saved, then: {state['error']}")
        self.status.showMessage(f"{n} section{'s' if n != 1 else ''} saved in {out}"
                                + (" (canceled)" if state["cancel"] else ""), 15000)

    def _save_volume(self) -> None:
        if self.volume is None:
            return
        start = str(self.settings.value("atlas/volume_dir", str(Path.home())))
        out = QFileDialog.getExistingDirectory(self, "Save the rebuilt brain into", start)
        if not out:
            return
        self.settings.setValue("atlas/volume_dir", out)
        self.export(Path(out), wait=False)

    def export(self, out: Path, wait: bool = True, then=None):
        """Write the volume (A.export_volume) into `out`; with `wait`, here and now, returning the files."""
        vol, atlas, colours = self.volume, self.atlas, self.colours

        def work(progress):
            return A.export_volume(vol, out, atlas, colours, "brain", True, progress)
        if wait:
            return work(lambda a, b: None)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        w = Worker(work)

        def done(files):
            self.progress.setVisible(False)
            self._last_export = out
            self.status.showMessage(f"{len(files)} files written to {out}", 15000)
            if then:
                then(out)
        w.finished_ok.connect(done)
        w.failed.connect(lambda msg: (self.progress.setVisible(False),
                                      QMessageBox.warning(self, "Could not save the volume", msg)))
        self._worker = w
        w.start()
        return None

    def _napari_python(self) -> Optional[str]:
        py = str(self.settings.value("atlas/napari_python", "") or "") or A.napari_python()
        return py if py and Path(py).exists() else None

    def _choose_napari(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "The Python that has napari installed", "",
                                              "Python (python.exe python python3);;All files (*)")
        if path:
            self.settings.setValue("atlas/napari_python", path)

    def _open_napari(self) -> None:
        if self.volume is None:
            return
        py = self._napari_python()
        if py is None:
            QMessageBox.information(
                self, "napari is not installed",
                "napari runs in a Python of its own. To install it (about 1 GB), in a terminal:\n\n"
                "    python -m venv %USERPROFILE%\\napari-venv\n"
                "    %USERPROFILE%\\napari-venv\\Scripts\\pip install \"napari[all]\" tifffile\n\n"
                "It is found by itself after that (or choose its python.exe with 'napari's Python...').\n\n"
                "'Save the volume...' also writes open_in_napari.py, for a napari installed anywhere else.")
            return
        out = Path(tempfile.mkdtemp(prefix="fathomscan_brain_"))

        def launch(folder):
            A.open_in_napari(folder, py)
            self.status.showMessage(f"napari is starting on {folder}", 15000)
        self.export(out, wait=False, then=launch)

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._cancel.append(True)
            self._worker.wait(10000)
        self._pool.shutdown(wait=False)
        super().closeEvent(event)
        self.closed.emit()
