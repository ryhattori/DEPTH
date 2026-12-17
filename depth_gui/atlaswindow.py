"""The window for registering brain sections - one slide or a series of slides - to a brain atlas, and
measuring by region.

Left, the slides of the series in the order they were cut, and the chosen slide: its sections found and
numbered in reading order (rows from the top, left to right in a row; or by columns), numbers running on from slide to
slide, listed so that any can be left out, dragged into another order, or drawn by hand. Middle, the
chosen section with the atlas's regions over it: hovering names the region under the pointer, a click
picks one out, and the regions' names can be written over them; with Landmarks on, dragging moves the
atlas under the pointer onto the tissue, dragging a landmark moves it, and a right-click removes it.
Right, the section's place in the atlas - every number can be typed - automatic placement of the whole
series, the brain rebuilt in 3-D (atlas3d.py), and what to measure.

The work is in atlas.py; this file is the interaction. Each slide's registration is saved beside its
stitched images (atlas_registration.json), and a series' list of slides beside the slide it was started from
(atlas_series.json), whenever anything changes - so closing the window loses nothing.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut,
                           QTransform)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGraphicsItem,
    QGraphicsSimpleTextItem, QGraphicsView, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QProgressDialog, QPushButton, QScrollArea, QSlider, QSpinBox,
    QSplitter, QTabBar, QTabWidget,
    QVBoxLayout, QWidget,
)

from . import atlas as A
from . import unmix as _unmix
from .colours import display_colour
from .enhance import Enhancement
from .widgets import CollapsibleSection, EnhanceBar, ImageView, ProgressDialog, hline, row

log = logging.getLogger("fathomscan")

SEL_FILL = 0.0                   # a picked-out region: this share of its color over the picture - none, its white ring
                                 # alone marks it (0.45 hid the tissue under white where the atlas gives its regions no
                                 # color; the user, 12 Nov 2026: the outline is enough)
OVERVIEW_PX = 2400               # the slide overview's long side, for finding sections and for the picture
REGISTRATION_FILE = "atlas_registration.json"
GRAB_PX = 8                      # how near (screen pixels) a press must be to take hold of a landmark
DETAIL_MAX_PX = 3.0e6            # zoomed in, the part on screen is drawn at full resolution up to this many pixels
PLANE_NAMES = {"coronal": "Coronal", "sagittal": "Sagittal", "horizontal": "Horizontal"}
# What the two tilts and the position along the series are called, for sections cut in each plane.
TILT_LABELS = {"coronal": ("Tilt, dorsal-ventral", "Tilt, left-right"),
               "sagittal": ("Tilt, dorsal-ventral", "Tilt, front-back"),
               "horizontal": ("Tilt, front-back", "Tilt, left-right")}
FACES_TIP = ("After placing, compare each section with its neighbors, registered onto each other: a section\n"
             "turned over shows its left-right differences reversed (a real brain always has some - the cut a\n"
             "little tilted, the hemispheres not quite alike, an injection, a mark). One that lies the other way\n"
             "round from the rest is turned over; one its neighbors cannot judge is left as it is. Which way\n"
             "round the whole series is, the images cannot tell. Coronal and horizontal series; a sagittal\n"
             "section's face is found with how it lies.")


def _why_short(why) -> str:
    """snap_to_tissue's reason for not snapping, in a few words."""
    w = str(why or "")
    for key, short in (("clean edge", "too little clean edge"), ("no better", "fits no better"),
                       ("bend", "would bend too far"), ("not placed", "not placed"),
                       ("too little", "too little tissue")):
        if key in w:
            return short
    return w[:60]


def spans(numbers) -> str:
    """Section numbers as runs: 1-4, 7, 9-12."""
    out, run = [], []
    for n in sorted(numbers):
        if run and n != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = []
        run.append(n)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


MIRROR_TIPS = {
    "coronal": "Unticked, the section is seen from its anterior face: its right on screen is the animal's\n"
               "left. Tick it if the section was flipped when mounted - the outlines cannot tell (the brain is\n"
               "nearly symmetric), but which hemisphere is called left in the results depends on it.",
    "sagittal": "Unticked, the section is seen from the animal's left side, the front of the brain on the left\n"
                "of the screen. Tick it if the front is on the right (the section was flipped when mounted).",
    "horizontal": "Unticked, the section is seen from below, the front of the brain at the top and the animal's\n"
                  "left on the right of the screen. Tick it if the section was flipped when mounted.",
}


SETTINGS_APP = ("DEPTH", "DEPTH")     # organisation, application: a host program (FathomScan) sets its own


def _settings() -> QSettings:
    """The app's settings store (or the scratch one tests set), so the window remembers its choices."""
    path = os.environ.get("DEPTH_SETTINGS_FILE") or os.environ.get("FATHOMSCAN_SETTINGS_FILE")
    return QSettings(path, QSettings.IniFormat) if path else QSettings(*SETTINGS_APP)


ORDERS = ("rows", "columns")


def reading_order(settings=None) -> str:
    """How sections on a slide are numbered, as last chosen: "rows" (the default) or "columns"."""
    v = str((settings or _settings()).value("atlas/reading_order", "rows"))
    return v if v in ORDERS else "rows"


def stitched_folder(folder) -> Optional[Path]:
    """The folder holding a scan's stitched_ch*.tif: `folder` itself, or its only area subfolder."""
    folder = Path(folder)
    if any(folder.glob("stitched_ch*.tif")):
        return folder
    subs = sorted({p.parent for p in folder.glob("*/stitched_ch*.tif")})
    return subs[0] if len(subs) == 1 else None


def _start_channel(chans: list, remembered="") -> str:
    """The channel a list starts on: the one remembered from before where these images have it, else the one named
    like a nuclear stain (DAPI, Hoechst, Nissl, a 350-409 nm excitation...) or the bright-field tissue channel, else
    the first - not the first whatever it is, when the images come from another microscope than the last ones."""
    from . import importing                                     # noqa: PLC0415
    remembered = str(remembered or "")
    if remembered in chans:
        return remembered
    return importing.guess_registration_channel(list(chans))


_LEFT_RUNNING: list = []           # background checks still running when their window closed: kept until they end


_CP_ALIVE: set = set()                  # Cellpose jobs still running (kept from the collector: see _cellpose_cells)


class Worker(QThread):
    """Run one function off the GUI thread; report its progress, then its result or its error."""
    progressed = Signal(int, int)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            self.finished_ok.emit(self.fn(lambda a, b: self.progressed.emit(int(a), int(b))))
        except A.Cancelled:
            self.failed.emit("cancelled")
        except Exception as exc:                                # noqa: BLE001
            log.exception("atlas: the job failed")
            self.failed.emit(str(exc))


# ------------------------------------------------------------------------------------ drawing helpers

def _spin(lo, hi, step, decimals, suffix="", tip="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(decimals)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    if tip:
        s.setToolTip(tip)
    return s


class SignalHistogram(QWidget):
    """Every cell of the section shown, by its signal in each marker channel (x noise, log axis), with the
    threshold drawn across: drag it to move the threshold. Two humps that the line parts: the marker separates;
    one smear: no threshold will."""

    threshold_dragged = Signal(float)
    LO, HI = 0.25, 100.0

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(86)
        self.setMouseTracking(True)
        self._data: dict = {}
        self._colours: dict = {}
        self._k = 3.0
        self._lines: dict = {}
        self._text = ""
        self._drag = False

    def set_data(self, signals: dict, colours: dict, k: float, text: str, lines: dict = None) -> None:
        """`lines`: each marker's own threshold (from the data), drawn in its color; none: the one at `k`."""
        self._data, self._colours, self._k, self._text = signals, colours, float(k), text
        self._lines = dict(lines or {})
        self.update()

    def set_threshold(self, k: float) -> None:
        self._k = float(k)
        self.update()

    def _x(self, v: float) -> float:
        w = max(1, self.width() - 16)
        t = (math.log10(max(v, self.LO)) - math.log10(self.LO)) / (math.log10(self.HI) - math.log10(self.LO))
        return 8 + min(max(t, 0.0), 1.0) * w

    def _v(self, x: float) -> float:
        w = max(1, self.width() - 16)
        t = min(max((x - 8) / w, 0.0), 1.0)
        return 10 ** (math.log10(self.LO) + t * (math.log10(self.HI) - math.log10(self.LO)))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        h = self.height()
        top, base = 14, h - 14
        p.fillRect(self.rect(), QColor(20, 22, 26))
        edges = np.logspace(math.log10(self.LO), math.log10(self.HI), 61)
        hists = {ch: np.histogram(np.clip(v, self.LO, self.HI * 0.999), edges)[0] for ch, v in self._data.items()}
        peak = max([int(hh.max()) for hh in hists.values() if hh.size] + [1])
        for ch, hh in hists.items():
            c = QColor(*[int(x) for x in self._colours.get(ch, (220, 220, 220))])
            c.setAlpha(150)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            for i, n_ in enumerate(hh):
                if n_:
                    x0, x1 = self._x(edges[i]), self._x(edges[i + 1])
                    y = base - (base - top) * (n_ / peak) ** 0.5            # square root: the few stand out too
                    p.drawRect(QRectF(x0, y, max(1.0, x1 - x0 - 0.5), base - y))
        p.setPen(QPen(QColor(120, 120, 120), 1))
        p.drawLine(QPointF(8, base), QPointF(self.width() - 8, base))
        p.setFont(QFont(self.font().family(), 7))
        for t in (0.5, 1, 2, 5, 10, 20, 50):
            x = self._x(t)
            p.drawText(QPointF(x - 6, h - 2), f"{t:g}")
        if self._lines:                                                  # each marker's from the data
            for ch, t in self._lines.items():
                c = QColor(*[int(v) for v in self._colours.get(ch, (255, 255, 255))]).lighter(130)
                p.setPen(QPen(c, 1.6, Qt.SolidLine if t[1] else Qt.DashLine))
                x = self._x(t[0])
                p.drawLine(QPointF(x, top - 4), QPointF(x, base))
        else:
            x = self._x(self._k)
            p.setPen(QPen(QColor(255, 255, 255), 1.6))
            p.drawLine(QPointF(x, top - 4), QPointF(x, base))
        p.setPen(QColor(220, 220, 220))
        p.drawText(QPointF(8, 11), self._text or "tick 'show' to see each cell's signal")

    def mousePressEvent(self, e) -> None:
        if abs(e.position().x() - self._x(self._k)) < 10 or e.button() == Qt.LeftButton:
            self._drag = True
            self._move(e.position().x())

    def mouseMoveEvent(self, e) -> None:
        self.setCursor(Qt.SizeHorCursor if abs(e.position().x() - self._x(self._k)) < 8 or self._drag
                       else Qt.ArrowCursor)
        if self._drag:
            self._move(e.position().x())

    def mouseReleaseEvent(self, _e) -> None:
        self._drag = False

    def _move(self, x: float) -> None:
        k = round(self._v(x) * 2) / 2.0                                     # halves, as the box steps
        self._k = max(0.5, min(50.0, k))
        self.update()
        self.threshold_dragged.emit(self._k)


def _flow(widgets: list) -> QWidget:
    """Widgets side by side at their own widths, the space left over at the end."""
    holder = QWidget()
    lay = QHBoxLayout(holder)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(8)
    for w in widgets:
        lay.addWidget(w)
    lay.addStretch(1)
    return holder


def _ux(slide) -> str:
    """A slide's bleed-through correction (A.Slide.set_unmix) as part of a key: images and cells kept from before a
    change are not shown after it."""
    return json.dumps(getattr(getattr(slide, "source", slide), "unmix", {}), sort_keys=True)


def _scale(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Gray levels lo..hi to 0..255."""
    return (np.clip((np.asarray(img, np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


# The atlas's outlines' color (RGB 0-255): the window's choice (atlas/line_colour), on screen and in what it
# exports
LINE_RGB = (255.0, 215.0, 0.0)
# ... and their thickness (atlas/line_width): on screen in screen pixels, below 1 too (drawn as lines over the
# picture, ImageView.set_outlines); in exported pictures rounded to whole pixels of the picture
LINE_WIDTH = 0.5                      # thin by default (user, 7 Dec 2026)
# How opaque the atlas is drawn, by default (atlas/opacity, atlas/3d_opacity), percent
OPACITY_DEFAULT = 100                 # opaque: no transparency unless asked for (user, 19 Oct 2026)


def _edges(lab: np.ndarray) -> np.ndarray:
    """The atlas's region borders on a labels picture, LINE_WIDTH (rounded, at least 1) pixels thick."""
    e = A.boundaries(lab)
    k = max(1, int(round(LINE_WIDTH)))
    if k > 1:
        e = ndimage.maximum_filter(e, size=k)
    return e


def raster_mode(mode: str) -> str:
    """What is drawn into the picture itself when the outlines are drawn over it as lines (on screen)."""
    return "Off" if mode == "Outlines" else mode


def show_outlines(view, labels, mode: str, strength: float) -> None:
    """The atlas's outlines over a view's picture as lines (Outlines mode), in LINE_RGB at `strength`, LINE_WIDTH
    screen pixels wide; none otherwise."""
    view.set_outline_style(LINE_RGB, strength, LINE_WIDTH)
    view.set_outlines(labels if (mode == "Outlines" and labels is not None) else None)


def set_line_style(colour=None, width=None) -> None:
    """The outlines' color (anything QColor takes) and thickness (px) for every atlas picture - the atlas window's
    and the 3D explorer's - kept in the settings."""
    global LINE_RGB, LINE_WIDTH
    st = _settings()
    if colour is not None:
        c = QColor(colour)
        if not c.isValid():
            c = QColor("#ffd700")
        LINE_RGB = (float(c.red()), float(c.green()), float(c.blue()))
        st.setValue("atlas/line_colour", c.name())
    if width is not None:
        LINE_WIDTH = max(0.25, min(8.0, float(width)))
        st.setValue("atlas/line_width", LINE_WIDTH)


def line_colour_name() -> str:
    return QColor(*[int(v) for v in LINE_RGB]).name()


def _qimage(rgb: np.ndarray) -> QImage:
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format_RGB888).copy()


def overlay(rgb: np.ndarray, labels: Optional[np.ndarray], atlas: Optional[A.Atlas], mode: str = "Outlines",
            strength: float = 0.7, selected=None) -> np.ndarray:
    """An RGB image (float, 0..255) with the atlas drawn over it - region outlines, or regions filled in the
    atlas's colors (and outlined), or neither - and the `selected` structures (ids) picked out."""
    if labels is None or atlas is None:
        return rgb
    h, w = min(rgb.shape[0], labels.shape[0]), min(rgb.shape[1], labels.shape[1])
    lab = labels[:h, :w]
    view = rgb[:h, :w]
    if mode != "Off":
        edge = _edges(lab)
        if mode == "Regions":
            ids, inv = np.unique(lab, return_inverse=True)
            lut = np.array([atlas.colour(int(i)) if i else (0, 0, 0) for i in ids], np.float32)
            colour = lut[inv.reshape(lab.shape)]
            inside = lab > 0
            a = 0.5 * strength
            view[inside] = (1 - a) * view[inside] + a * colour[inside]
            view[edge] = 0.4 * view[edge] + 0.6 * 255.0
        else:
            view[edge] = (1 - strength) * view[edge] + strength * np.asarray(LINE_RGB, np.float32)
    if selected:
        sel = np.isin(lab, np.fromiter(selected, np.int64))
        if sel.any():
            first = next(iter(selected))
            col = np.array(atlas.colour(int(first)) or (255, 255, 255), np.float32)
            view[sel] = (1 - SEL_FILL) * view[sel] + SEL_FILL * col
            ring = ndimage.binary_dilation(sel, iterations=1) & ~ndimage.binary_erosion(sel, iterations=1)
            view[ring] = np.array([255.0, 255.0, 255.0], np.float32)
    return rgb


def overlay_rgb(grey: np.ndarray, labels: Optional[np.ndarray], atlas: Optional[A.Atlas], mode: str = "Outlines",
                strength: float = 0.7, selected=None) -> np.ndarray:
    """overlay() on a gray image (uint8). Float RGB."""
    return overlay(np.repeat(grey[..., None], 3, -1).astype(np.float32), labels, atlas, mode, strength, selected)


def _overlay_parts(labels: np.ndarray, hh: int, ww: int, atlas: A.Atlas, mode: str, selected,
                   cache: dict) -> tuple:
    """What drawing the atlas over an image's first hh rows and ww columns takes, worked out once: those labels
    (int64, in C order), whether outlines and region colors are drawn - the outlines and colors kept in
    `cache`, a dict the caller keeps for one labels array - and the picked-out pixels with their ring (None if
    none of them is there)."""
    if cache.get("shape") != (hh, ww):
        cache.clear()
        cache["shape"] = (hh, ww)
        cache["lab"] = np.ascontiguousarray(labels[:hh, :ww], dtype=np.int64)
    lab = cache["lab"]
    draw = mode != "Off"
    if draw and cache.get("edge_w") != LINE_WIDTH:
        cache["edge"] = _edges(lab)
        cache["edge_w"] = LINE_WIDTH
    regions = draw and mode == "Regions"
    if regions and "colour" not in cache:
        ids, inv = np.unique(lab, return_inverse=True)
        cache["colour"] = (np.array([atlas.colour(int(i)) if i else (0, 0, 0) for i in ids], np.float32),
                           inv.reshape(lab.shape).astype(np.int32))
    sel = ring = None
    if selected:
        ids = list(selected)
        sel = (lab == ids[0]) if len(ids) == 1 else np.isin(lab, np.asarray(ids, np.int64))
        rows, cols = np.flatnonzero(sel.any(1)), np.flatnonzero(sel.any(0))
        if rows.size:
            r0, r1 = max(0, rows[0] - 2), min(hh, rows[-1] + 3)        # the ring, on the region's own box
            c0, c1 = max(0, cols[0] - 2), min(ww, cols[-1] + 3)
            sub = sel[r0:r1, c0:c1]
            ring = np.zeros(sel.shape, bool)
            ring[r0:r1, c0:c1] = ndimage.binary_dilation(sub, iterations=1) & ~ndimage.binary_erosion(sub, iterations=1)
        else:
            sel = None
    return lab, draw, regions, sel, ring


def _kernel_overlay(lab: np.ndarray, atlas: A.Atlas, strength: float, selected, cache: dict, draw: bool,
                    regions: bool, sel, ring) -> tuple:
    """The atlas's arguments to the compiled loops (overlay_pixels, composite_pixels): its pixels, and
    overlay()'s float32 constants worked out as numpy works them out there."""
    one = np.zeros((1, 1), bool)
    lut, idx = cache["colour"] if regions else (np.zeros((1, 3), np.float32), np.zeros((1, 1), np.int32))
    col = (np.array(atlas.colour(int(next(iter(selected)))) or (255, 255, 255), np.float32)
           if sel is not None else np.zeros(3, np.float32))
    a = 0.5 * strength
    return (cache["edge"] if draw else one, lab, idx, lut, draw, regions, np.float32(1 - strength),
            strength * np.asarray(LINE_RGB, np.float32), np.float32(1 - a), np.float32(a),
            np.float32(0.4), np.float32(0.6 * 255.0), sel if sel is not None else one,
            ring if sel is not None else one, sel is not None, np.float32(1 - SEL_FILL), np.float32(SEL_FILL) * col)


def overlay_rgb8(grey: np.ndarray, labels: Optional[np.ndarray], atlas: Optional[A.Atlas], mode: str = "Outlines",
                 strength: float = 0.7, selected=None, cache: Optional[dict] = None) -> np.ndarray:
    """overlay_rgb() as the uint8 picture it is shown as, pixel for pixel, without a float copy of the whole
    image: the pixels the atlas draws over are worked out in float, in overlay()'s order, and the rest stay
    the gray. `cache` (a dict the caller keeps for one labels array) holds its outlines and region colors."""
    h, w = grey.shape[:2]
    out = np.empty((h, w, 3), np.uint8)
    if labels is None or atlas is None:
        out[...] = grey[..., None]
        return out
    hh, ww = min(h, labels.shape[0]), min(w, labels.shape[1])
    cache = {} if cache is None else cache
    lab, draw, regions, sel, ring = _overlay_parts(labels, hh, ww, atlas, mode, selected, cache)
    kernels = A._kernels()
    if kernels is not None and hh == h and ww == w:
        kernels.overlay_pixels(np.ascontiguousarray(grey, np.uint8), out,
                               *_kernel_overlay(lab, atlas, strength, selected, cache, draw, regions, sel, ring))
        return out
    out[...] = grey[..., None]
    touched = np.zeros(lab.shape, bool)
    if draw:
        touched |= cache["edge"]
        if regions:
            touched |= lab > 0
    if sel is not None:
        touched |= sel | ring
    flat = np.flatnonzero(touched)
    if flat.size == 0:
        return out
    view = out[:hh, :ww].reshape(-1, 3)
    g = np.ascontiguousarray(grey[:hh, :ww]).ravel()[flat]
    v = np.repeat(g[:, None], 3, 1).astype(np.float32)
    if draw:
        edge = cache["edge"].ravel()[flat]
        if regions:
            lut, idx = cache["colour"]
            inside = lab.ravel()[flat] > 0
            a = 0.5 * strength
            v[inside] = (1 - a) * v[inside] + a * lut[idx.ravel()[flat][inside]]
            v[edge] = 0.4 * v[edge] + 0.6 * 255.0
        else:
            v[edge] = (1 - strength) * v[edge] + strength * np.asarray(LINE_RGB, np.float32)
    if sel is not None:
        first = next(iter(selected))
        col = np.array(atlas.colour(int(first)) or (255, 255, 255), np.float32)
        m = sel.ravel()[flat]
        v[m] = (1 - SEL_FILL) * v[m] + SEL_FILL * col
        v[ring.ravel()[flat]] = np.array([255.0, 255.0, 255.0], np.float32)
    if hh == h and ww == w:
        view[flat] = np.clip(v, 0, 255).astype(np.uint8)
    else:
        sub = out[:hh, :ww].copy().reshape(-1, 3)
        sub[flat] = np.clip(v, 0, 255).astype(np.uint8)
        out[:hh, :ww] = sub.reshape(hh, ww, 3)
    return out


def composite(images: list, colours: list, ranges: list) -> np.ndarray:
    """Channels merged in their colors, each scaled from its (black, white) range: float RGB 0..255."""
    out = None
    for img, col, (lo, hi) in zip(images, colours, ranges):
        v = np.clip((np.asarray(img, np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
        c = v[..., None] * np.asarray(col, np.float32)[None, None, :]
        out = c if out is None else out + c
    return np.clip(out, 0, 255) if out is not None else None


def composite_rgb8(images: list, colours: list, ranges: list, labels: Optional[np.ndarray],
                   atlas: Optional[A.Atlas], mode: str = "Outlines", strength: float = 0.7, selected=None,
                   cache: Optional[dict] = None, shape: Optional[tuple] = None) -> np.ndarray:
    """overlay(composite(images, colors, ranges), labels, ...) as the uint8 picture it is shown as, pixel for
    pixel - in one compiled pass where numba is. `shape`: the picture's (h, w) when no channel is shown (it is
    then black); `cache` as for overlay_rgb8()."""
    images = [img for img, _c, _r in zip(images, colours, ranges)]
    if images:
        h, w = images[0].shape[:2]
    else:
        h, w = shape if shape is not None else labels.shape[:2]
    kernels = A._kernels()
    if kernels is None:
        rgb = composite(images, colours, ranges)
        rgb = overlay(np.zeros((h, w, 3), np.float32) if rgb is None else rgb, labels, atlas, mode, strength,
                      selected)
        return np.clip(rgb, 0, 255).astype(np.uint8)
    n = len(images)
    stack = np.empty((n, h, w), np.float32)
    for i, img in enumerate(images):
        stack[i] = img
    lo = np.array([float(r[0]) for r in ranges[:n]], np.float32)
    den = np.array([max(float(r[1]) - float(r[0]), 1e-6) for r in ranges[:n]], np.float32)
    cols = np.array([np.asarray(c, np.float32) for c in colours[:n]], np.float32).reshape(n, 3)
    out = np.empty((h, w, 3), np.uint8)
    if labels is None or atlas is None:
        hh = ww = 0
        args = _kernel_overlay(np.zeros((1, 1), np.int64), atlas, strength, None, {}, False, False, None, None)
    else:
        hh, ww = min(h, labels.shape[0]), min(w, labels.shape[1])
        cache = {} if cache is None else cache
        lab, draw, regions, sel, ring = _overlay_parts(labels, hh, ww, atlas, mode, selected, cache)
        args = _kernel_overlay(lab, atlas, strength, selected, cache, draw, regions, sel, ring)
    kernels.composite_pixels(stack, lo, den, cols, out, hh, ww, *args)
    return out


def descendants(atlas: A.Atlas, sid: int) -> set:
    """A structure and everything under it in the atlas's ontology."""
    sid = int(sid)
    return {i for i, s in atlas.structures.items() if sid in s["structure_id_path"]} | {sid}


class NameLabels:
    """Region acronyms written over an image view - each at the point of its region furthest from any
    border, and only where the region is big enough on screen to hold one."""
    MAX = 90

    def __init__(self, view: ImageView):
        self.view = view
        self.items: list = []
        self._spots = None                     # (labels, [(pixels, id, row, col), ...]) for the last labels shown

    def clear(self) -> None:
        for it in self.items:
            self.view.scene().removeItem(it)
        self.items = []

    def show(self, labels: Optional[np.ndarray], atlas: Optional[A.Atlas], to_scene=None) -> None:
        """labels: structure ids at the view's image pixels; to_scene: (row, col) -> scene point, if the
        labels are not the scene's own pixels."""
        self.clear()
        if labels is None or atlas is None or labels.size == 0:
            return
        scale = max(self.view.scale_factor(), 1e-6)
        if self._spots is None or self._spots[0] is not labels:
            self._spots = (labels, self.spots(labels))
        big = [t for t in self._spots[1] if t[0] * scale * scale >= 1600][:self.MAX]
        if not big:
            return
        index = [t[1] for t in big]
        spots = [(t[2], t[3]) for t in big]
        font = QFont()
        font.setPointSizeF(8.0)
        font.setBold(True)
        for sid, (r, c) in zip(index, spots):
            text = atlas.shown(sid)
            if not text or text == "root":              # the whole brain (a projection's outline) is no region's name
                continue
            it = QGraphicsSimpleTextItem(text)
            it.setFont(font)
            it.setBrush(QBrush(QColor(255, 255, 255)))
            pen = QPen(QColor(0, 0, 0, 210))
            pen.setWidthF(0.7)
            it.setPen(pen)
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            b = it.boundingRect()
            it.setTransform(QTransform.fromTranslate(-b.width() / 2, -b.height() / 2))
            x, y = (c + 0.5, r + 0.5) if to_scene is None else to_scene(r, c)
            it.setPos(x, y)
            it.setZValue(7)
            it.setToolTip(atlas.name_of(sid))
            self.view.scene().addItem(it)
            self.items.append(it)

    @staticmethod
    def spots(labels: np.ndarray) -> list:
        """Every region of a labels image, biggest first: (pixels, id, row, col) - the point of it furthest from
        any border, found on every second pixel of a big image (the names only need to be about there)."""
        f = 2 if labels.size > 400_000 else 1
        lab = labels[::f, ::f]
        dist = ndimage.distance_transform_edt(~A.boundaries(lab)).ravel()
        flat = lab.ravel()
        order = np.argsort(-dist, kind="stable")                 # furthest from a border first
        ids, first = np.unique(flat[order], return_index=True)
        counts = np.bincount(np.searchsorted(ids, flat), minlength=len(ids))
        out = []
        for i, k, n in zip(ids, first, counts):
            if i:
                r, c = divmod(int(order[k]), lab.shape[1])
                out.append((int(n) * f * f, int(i), r * f + (f - 1) / 2.0, c * f + (f - 1) / 2.0))
        out.sort(key=lambda t: (-t[0], t[1]))
        return out


class SectionView(ImageView):
    """The section with the atlas over it. A click (without dragging) reports where. In landmark mode a
    left drag from the atlas to the tissue adds a landmark, a drag that starts on a landmark moves it, and
    a right click removes the one under it."""
    dragged = Signal(float, float, float, float)          # press x, y -> release x, y (image px)
    right_clicked = Signal(float, float)
    hovered = Signal(float, float)
    clicked = Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.landmark_mode = False
        self._press = None
        self._line = None
        self._down = None                                 # where a plain left press started (viewport px)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

    def set_landmark_mode(self, on: bool) -> None:
        self.landmark_mode = bool(on)
        if on:
            self.setDragMode(QGraphicsView.NoDrag)
            self.viewport().setCursor(Qt.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.ScrollHandDrag)

    def mousePressEvent(self, event) -> None:
        if self.landmark_mode and event.button() in (Qt.LeftButton, Qt.RightButton):
            p = self.mapToScene(event.position().toPoint())
            if event.button() == Qt.RightButton:
                self.right_clicked.emit(p.x(), p.y())
            else:
                self._press = p
                pen = QPen(QColor(255, 90, 90))
                pen.setCosmetic(True)
                pen.setWidth(0)
                self._line = self.scene().addLine(p.x(), p.y(), p.x(), p.y(), pen)
                self._line.setZValue(6)
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            self._down = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        p = self.mapToScene(event.position().toPoint())
        self.hovered.emit(p.x(), p.y())
        if self.landmark_mode and self._press is not None:
            self._line.setLine(self._press.x(), self._press.y(), p.x(), p.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.landmark_mode and event.button() == Qt.LeftButton and self._press is not None:
            q = self.mapToScene(event.position().toPoint())
            p, self._press = self._press, None
            self.scene().removeItem(self._line)
            self._line = None
            if math.hypot(q.x() - p.x(), q.y() - p.y()) * self.scale_factor() < 3:
                self.clicked.emit(q.x(), q.y())
            else:
                self.dragged.emit(p.x(), p.y(), q.x(), q.y())
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._down is not None:
            moved = (event.position() - self._down).manhattanLength()
            self._down = None
            if moved < 4:
                q = self.mapToScene(event.position().toPoint())
                self.clicked.emit(q.x(), q.y())
        super().mouseReleaseEvent(event)


class OverviewView(ImageView):
    """The slide; a click (when no box is being drawn) reports where, in image pixels."""
    clicked = Signal(float, float)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and not self.is_drawing():
            p = self.mapToScene(event.position().toPoint())
            self.clicked.emit(p.x(), p.y())
        super().mousePressEvent(event)


# ----------------------------------------------------------------------------------------- the window

def _warm_up() -> None:
    """Modules that take a good part of a second to import, ready before they are first wanted: the landmark
    spline's, and the statistics the face check works with."""
    from scipy import stats  # noqa: F401,PLC0415
    from scipy.interpolate import RBFInterpolator  # noqa: F401,PLC0415


def _download_dialog(text: str, parent) -> "ProgressDialog":
    """A download's progress window, closed only by its caller: Qt's own closes it each time the bar is full - at
    every block of a download whose size was not given (the window flashed open and shut, 17 Dec 2026, user), and
    after the first of a combined atlas's two."""
    dlg = ProgressDialog(text, "Cancel", 0, 1000, parent)
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setAutoReset(False)
    dlg.setAutoClose(False)
    return dlg


def _bytes_progress(progress):
    """A download's progress(done bytes, total bytes) as the window's: thousandths of the total, or - the total not
    known (0) - the megabytes so far with no total (a busy bar)."""
    return lambda a, b: progress(1000 * a // b, 1000) if b > 0 else progress(a >> 20, 0)


def pick_slides(parent, title: str, start_dir, existing=(), paths=()) -> list:
    """The picker of slides and section images shown (picker.py): the chosen slides' folders, or [] if canceled."""
    from . import picker                                        # noqa: PLC0415
    return picker.pick_slides(parent, title, start_dir, existing, paths)


def __getattr__(name: str):                                     # SlidePicker lives in picker.py (which imports this)
    if name == "SlidePicker":
        from .picker import SlidePicker                         # noqa: PLC0415
        return SlidePicker
    raise AttributeError(name)


class OpeningCancelled(Exception):
    """Raised by an opening's progress report when its Cancel was pressed: the window is not made."""


def _wait_ticking(futs: list, tick, every: float = 0.1) -> None:
    """Wait for `futs`, calling tick(number done) every `every` seconds meanwhile (on this thread)."""
    from concurrent.futures import FIRST_COMPLETED, wait     # noqa: PLC0415
    left = set(futs)
    while left:
        _done, left = wait(left, timeout=every, return_when=FIRST_COMPLETED)
        tick(len(futs) - len(left))


class AtlasWindow(QMainWindow):
    """Register a series of slides' sections to a brain atlas, correct them by hand, measure by region,
    and rebuild the brain in 3-D."""

    _section_read = Signal(object)                              # (token, {key: gray}, labels): _show_section
    _detail_read = Signal(object)                               # (token, crops, labels, where): _update_detail
    _overview_read = Signal(object)                             # the overview's key: _draw_overview

    def __init__(self, folder, parent=None, progress=None) -> None:
        """`progress(text, done, total)`: told what the opening is doing (before the window shows, the opening of
        a fresh series - its slides read, turned upright and their sections found - can take minutes); called on
        this thread, often, so it can keep a progress window drawn."""
        super().__init__(parent)
        self._opening = progress or (lambda *_a: None)
        try:
            self._make(folder)
        except BaseException:                                   # (OpeningCancelled, or a failure): not kept
            self.setParent(None)
            self.deleteLater()
            raise
        self._overviews_ahead()

    def _make(self, folder) -> None:
        self.settings = _settings()
        # the fit's processes (if it runs in processes) started while the window is set up and looked at
        threading.Thread(target=A.warm_fit_pool, name="atlas-fit-warm-up", daemon=True).start()
        self.resize(1560, 960)
        self.atlas: Optional[A.Atlas] = None
        self.atlas_name = str(self.settings.value("atlas/name", A.DEFAULT_ATLAS))
        self.plane = "coronal"
        self.entries: list = []                  # A.SlideEntry, in the order the slides were cut
        self.entry: Optional[A.SlideEntry] = None
        self._series_path: Optional[Path] = None
        self.current: Optional[A.Section] = None
        self._depth_flags: dict = {}              # id(section) -> A.DepthFlag of the last automatic placement
        self._worker: Optional[Worker] = None
        self._ov_cache: dict = {}                # (slide, channel, turn) -> (float overview, step)
        self._sec_cache = None                   # (key, gray uint8, um per px, (lo, hi))
        self._cells_cache = None                 # (key, (N, 2) full-resolution positions)
        self._labels = None                      # the current section's labels at the view's pixels
        self._selected: Optional[int] = None     # the structure picked out by a click
        self._lm_items: list = []
        self._explorers: list = []
        self._plots_panel = None                                # the Plots tab (results_window.py), when open
        self._measured = None                                   # (what it was measured with, its rows): the last
        self._save_failed = False
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.timeout.connect(self._redraw_section)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.timeout.connect(self._update_detail)
        self._names_timer = QTimer(self)
        self._names_timer.setSingleShot(True)
        self._names_timer.timeout.connect(self._update_names)
        self._save_timer = QTimer(self)
        self._reading = None                                    # the section being read for the view (_show_section)
        self._section_read.connect(self._section_arrived)
        self._overview_read.connect(lambda _key: self._draw_overview())
        self._ov_reading: set = set()
        self._detail_read.connect(self._detail_arrived)
        self._writer, self._writes, self._writes_lock = None, {}, threading.Lock()
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save)
        # The compiled loops and the landmark spline, loaded meanwhile: the first redraws use numpy until then.
        A.warm_kernels_async(then=_warm_up)
        self._grey_cache: dict = {}              # section images read ahead (the sections either side)
        self._lab_ahead: dict = {}               # their atlas labels, worked out ahead (keyed by the placement)
        self._ov_rgb: dict = {}                  # each channel's slide overview as a picture (its pixels)

        self._open(Path(folder))
        self._opening("Setting up the window...", 0, 0)
        self._build()
        self._opening("Loading the atlas...", 0, 0)
        self._load_atlas(self.atlas_name, ask=False)
        fresh = [e for e in self.entries if not e.sections]
        if fresh:
            n = len(fresh)
            label = (f"Finding the sections on {n} slides..." if n > 1 else "Finding the sections on the slide...")
            self._opening(label, 0, n)
            found = self._find_each(fresh, progress=lambda k, m: self._opening(label, k, m),
                                    tick=lambda: self._opening(None, None, None))
            for e, sections in zip(fresh, found):
                e.sections = sections
        self._opening("Drawing...", 0, 0)
        self._refresh_slides()
        self._apply_plane()
        self._select_entry(self.entries[0])

    # ================================================================ the series

    @property
    def slide(self) -> A.Slide:
        return self.entry.slide

    def _get_sections(self) -> list:
        return self.entry.sections

    def _set_sections(self, value: list) -> None:
        self.entry.sections = value

    sections = property(_get_sections, _set_sections, doc="The chosen slide's sections.")

    @property
    def folder(self) -> Path:
        return self.entry.folder

    def _load_entry(self, folder: Path) -> A.SlideEntry:
        """A slide: as its registration left it, or found afresh (stood upright, its sections not yet found).
        A fresh slide joining a series takes the series' turn: the slides of a series are laid out alike."""
        reg = folder / REGISTRATION_FILE
        if reg.exists():
            slide, sections, name, doc = A.load_registration(reg)
            if not self.entries:
                self.atlas_name = name or self.atlas_name
                self.plane = doc.get("plane", self.plane)
            return A.SlideEntry(folder, slide, sections, int(doc.get("finder", 1)))
        turn = self.settings.value("atlas/turn", None)
        slide = A.Slide.from_folder(folder, turn=int(turn) if turn is not None else 0)
        if turn is None:
            slide.turn = self.entries[0].slide.turn if self.entries else self._upright_turn(slide)
        if self.entries:                                        # the series' bleed-through correction
            slide.set_unmix(self.entries[0].slide.unmix)
        return A.SlideEntry(folder, slide, [])

    def _series_turn(self, fresh: list) -> None:
        """Slides of one series opened afresh all stood up the same way: the turn most of them would take on
        their own (a slide of torn or odd-shaped sections - the frontal ones - can look wrong by itself)."""
        if len(fresh) < 2 or self.settings.value("atlas/turn", None) is not None:
            return
        from concurrent.futures import ThreadPoolExecutor       # noqa: PLC0415 - each slide's on its own thread
        self._opening("Standing the slides upright...", 0, 0)
        pool = ThreadPoolExecutor(min(4, len(fresh)), thread_name_prefix="atlas-turn")
        try:
            futs = [pool.submit(self._upright_turn, e.slide) for e in fresh]
            _wait_ticking(futs, lambda _k: self._opening(None, None, None))
            votes = [f.result() for f in futs]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)      # (stopped: the slides under way finish unseen)
        turn = max(set(votes), key=lambda t: (votes.count(t), t))
        for e in fresh:
            e.slide.turn = turn

    def _open(self, folder: Path) -> None:
        """Open a slide, or the series it belongs to (asking first, if it was opened on its own)."""
        series = folder / A.SERIES_FILE
        reg = folder / REGISTRATION_FILE
        if not series.exists() and reg.exists():
            try:
                linked = json.loads(reg.read_text()).get("series")
            except Exception:                                   # noqa: BLE001
                linked = None
            if linked and Path(linked).exists():
                folders, _ = A.load_series(linked)
                if (folder.resolve() in [Path(f).resolve() for f in folders] and len(folders) > 1 and
                        QMessageBox.question(self, "A series of slides",
                                             f"This slide is one of {len(folders)} in a series.\n\nOpen the whole "
                                             "series?") == QMessageBox.Yes):
                    series = Path(linked)
        if series.exists():
            folders, cfg = A.load_series(series)
            self._series_path = series
            self.plane = cfg.get("plane", self.plane)
            self.atlas_name = cfg.get("atlas", self.atlas_name)
            missing, fresh = [], []
            for k, f in enumerate(folders):
                self._opening(f"Reading slide {k + 1} of {len(folders)} ({Path(f).name})...", k, len(folders))
                if (Path(f) / REGISTRATION_FILE).exists() or any(Path(f).glob("stitched_ch*.tif")):
                    self.entries.append(self._load_entry(Path(f)))
                    if not (Path(f) / REGISTRATION_FILE).exists():
                        fresh.append(self.entries[-1])
                else:
                    missing.append(str(f))
            self._series_turn(fresh)
            if missing:
                QMessageBox.warning(self, "Slides not found", "These slides of the series were not found and "
                                    "are left out:\n\n" + "\n".join(missing))
        if not self.entries:
            self._opening(f"Reading {folder.name}...", 0, 0)
            self.entries.append(self._load_entry(folder))

    def _offset(self, entry: A.SlideEntry) -> int:
        """How many sections the slides before `entry` hold: its first section's number is this + 1."""
        n = 0
        for e in self.entries:
            if e is entry:
                return n
            n += len(e.sections)
        return n

    def _number(self, s: A.Section, entry: Optional[A.SlideEntry] = None) -> int:
        """A section's number in the whole series."""
        return self._offset(entry or self.entry) + s.number

    def _view_of(self, s: A.Section, slide: Optional[A.Slide] = None) -> tuple:
        """(slide, section) to read a section's pixels from: as they are, or a section made of pieces as its
        frame shows it (A.section_view)."""
        return A.section_view(slide or self.slide, s)

    def items(self, placed_only: bool = False) -> list:
        """The ticked sections of every slide, numbered through the series."""
        out = A.series_items(self.entries)
        return [it for it in out if it.section.placement is not None] if placed_only else out

    def _series_name(self) -> str:
        if len(self.entries) == 1:
            return self.entries[0].name
        return f"{len(self.entries)} slides from {self.entries[0].name}"

    def _refresh_slides(self) -> None:
        self.slides_list.blockSignals(True)
        self.slides_list.clear()
        for k, e in enumerate(self.entries, 1):
            first = self._offset(e) + 1
            span = f"{first}-{first + len(e.sections) - 1}" if e.sections else "none"
            it = QListWidgetItem(f"{k}   {span}   {e.name}")
            it.setToolTip(f"Slide {k}: sections {span}\n{e.folder}")
            self.slides_list.addItem(it)
        if self.entry in self.entries:
            self.slides_list.setCurrentRow(self.entries.index(self.entry))
        self.slides_list.blockSignals(False)
        self.setWindowTitle(f"Atlas registration - {self._series_name()}")

    def _slide_selected(self, i: int) -> None:
        if 0 <= i < len(self.entries) and self.entries[i] is not self.entry:
            self._select_entry(self.entries[i])

    def _select_entry(self, e: A.SlideEntry, section: Optional[A.Section] = None) -> None:
        self.entry = e
        self.current = None
        if hasattr(self, "chk_pos_local"):
            self._pos_local_enable()                            # offered by the slide's pixels
        self.slides_list.blockSignals(True)
        self.slides_list.setCurrentRow(self.entries.index(e))
        self.slides_list.blockSignals(False)
        self._refresh_list()
        self._draw_overview()
        QTimer.singleShot(0, self.overview.fit)
        if e.sections:
            self._select(section or e.sections[0])
        else:
            self.view.setText("No sections found. Draw one on the slide ('Draw one...').")

    def _add_slide(self, paths=()) -> None:
        """Add slides to the series: the picker (several at once; scans' folders or image files), at the end."""
        start = str(self.settings.value("atlas/slide_dir", str(self.entries[-1].folder.parent)))
        chosen = pick_slides(self, "Add slides to the series", start, [e.folder for e in self.entries], paths)
        self.cmb_order.setCurrentIndex(max(0, self.cmb_order.findData(A.order_by())))   # as chosen there
        for folder in chosen:
            self.add_slide(Path(folder))

    def dragEnterEvent(self, event) -> None:                    # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:                         # noqa: N802
        """Folders or image files dropped on the window: added as slides (through the picker, to confirm)."""
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self._add_slide(paths)

    def add_slide(self, chosen: Path) -> Optional[A.SlideEntry]:
        """Add a slide (the folder of a scanned area) at the end of the series."""
        folder = stitched_folder(chosen)
        if folder is None:
            QMessageBox.warning(self, "Add a slide", f"No stitched images (stitched_ch*.tif) in\n{chosen}")
            return None
        self.settings.setValue("atlas/slide_dir", str(folder.parent))
        if any(folder.resolve() == e.folder.resolve() for e in self.entries):
            QMessageBox.information(self, "Add a slide", "That slide is already in the series.")
            return None
        e = self._load_entry(folder)
        if sorted(e.slide.channels) != sorted(self.entries[0].slide.channels):
            QMessageBox.warning(self, "Add a slide", f"Its channels ({', '.join(e.slide.channels)}) are not the "
                                f"first slide's ({', '.join(self.entries[0].slide.channels)}).")
            return None
        if not e.sections:
            e.sections = self._find_on(e)
        for s in e.sections:                                   # a slide joining a series takes its plane
            if s.placement is not None and s.placement.plane != self.plane:
                s.placement = s.placement.in_plane(self.plane)
        self.entries.append(e)
        if self._series_path is None:
            self._series_path = self.entries[0].folder / A.SERIES_FILE
        self._refresh_slides()
        self._select_entry(e)
        self._save()
        self.status.showMessage(f"slide {len(self.entries)} added: {len(e.sections)} sections, numbered "
                                f"{self._offset(e) + 1}-{self._offset(e) + len(e.sections)}", 10000)
        return e

    def _open_other_slides(self) -> None:
        """Another set of slides: chosen as at the start, opened in a window of their own, and this window
        closed (its series saved, as on closing). Nothing happens if none is chosen."""
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Open other slides", "Wait for the work going on to finish.")
            return
        from . import app                                       # noqa: PLC0415 - the program's own opening
        w = app.open_window((), self, owner=self.parentWidget())
        if w is not None and w is not self:
            self.close()

    def _remove_slide(self) -> None:
        if len(self.entries) < 2:
            QMessageBox.information(self, "Remove the slide", "A series needs at least one slide.")
            return
        e = self.entry
        if QMessageBox.question(self, "Remove the slide?", f"Leave {e.name} out of the series?\n\nIts images and "
                                "its own registration are kept.") != QMessageBox.Yes:
            return
        i = self.entries.index(e)
        self.entries.remove(e)
        self._refresh_slides()
        self._select_entry(self.entries[min(i, len(self.entries) - 1)])
        self._save()

    def _move_slide(self, d: int) -> None:
        i = self.entries.index(self.entry)
        j = i + d
        if 0 <= j < len(self.entries):
            self.entries[i], self.entries[j] = self.entries[j], self.entries[i]
            self._refresh_slides()
            self._refresh_list()
            self._draw_overview()
            self._save()

    # ================================================================ building the window

    def _build(self) -> None:
        chans = self.entries[0].slide.channels
        self.setAcceptDrops(True)                               # folders and images dropped: slides
        split = QSplitter(Qt.Horizontal)

        # ---- left: the slides, the chosen slide and its sections
        left = QWidget()
        ll = QVBoxLayout(left)
        g_slides = QGroupBox("Slides, in the order they were cut")
        sv = QVBoxLayout(g_slides)
        self.slides_list = QListWidget()
        self.slides_list.setMaximumHeight(92)
        self.slides_list.setTextElideMode(Qt.ElideMiddle)        # long scan names lose their middle, not their end
        self.slides_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.slides_list.currentRowChanged.connect(self._slide_selected)
        sv.addWidget(self.slides_list)
        b_add_slide = QPushButton("Add slides...")
        b_add_slide.setToolTip("Add slides to the end of the series - several at once: the folders of scans (every\n"
                               "scanned area in them) or image files. Their sections are numbered on from the last\n"
                               "slide's. Folders and files can also be dropped on the window.")
        b_add_slide.clicked.connect(lambda: self._add_slide())
        b_rm_slide = QPushButton("Remove")
        b_rm_slide.clicked.connect(self._remove_slide)
        b_up, b_down = QPushButton("Up"), QPushButton("Down")
        b_up.setToolTip("Move this slide earlier in the series.")
        b_down.setToolTip("Move this slide later in the series.")
        b_up.clicked.connect(lambda: self._move_slide(-1))
        b_down.clicked.connect(lambda: self._move_slide(1))
        sv.addWidget(row(b_add_slide, b_rm_slide, b_up, b_down, stretch_last=False))
        b_other = QPushButton("Open other slides...")
        b_other.setToolTip("Leave these slides and open others: choose the scans' folders or image files, as\n"
                           "when DEPTH starts. This series is saved as it is, and opens again when its\n"
                           "slides are chosen.")
        b_other.clicked.connect(self._open_other_slides)
        sv.addWidget(b_other)
        ll.addWidget(g_slides)
        self.overview = OverviewView()
        self.overview.clicked.connect(self._overview_clicked)
        self.overview.region_drawn.connect(self._box_drawn)
        ll.addWidget(self.overview, 3)
        b_ccw, b_cw = QPushButton("Turn left"), QPushButton("Turn right")
        for b, d in ((b_ccw, -1), (b_cw, 1)):
            b.setToolTip("Turn the slide a quarter turn on screen (the files are not changed). The sections\n"
                         "may lie at any angle when 'Find how each section lies' is ticked; otherwise they\n"
                         "should stand upright, dorsal side up, before they are placed.")
            b.clicked.connect(lambda _=False, d=d: self._turn(d))
        b_find = QPushButton("Find again")
        b_find.setToolTip("Find the sections on this slide again (their placements are discarded). For every\n"
                          "slide of the series at once: 'Find sections again...' under 1 Place the sections.")
        b_find.clicked.connect(lambda: self._find_sections(confirm=True))
        b_add = QPushButton("Draw one...")
        b_add.setToolTip("Draw a box around a section that was missed or wrongly joined to another\n"
                         "(untick the wrong one in the list).")
        b_add.clicked.connect(self.overview.start_region)
        ll.addWidget(row(b_ccw, b_cw, b_find, b_add, stretch_last=False))
        self.chk_pieces = QCheckBox("Put sections that came apart back together")
        self.chk_pieces.setChecked(self.settings.value("atlas/pieces", True, type=bool))
        self.chk_pieces.setToolTip(
            "When the sections are found: two halves lying side by side (the hemispheres of a frontal section,\n"
            "the olfactory bulbs) become one section, the second half turned - or turned over - to match the\n"
            "first across its straight cut edge; a smaller piece just above or below joins them as it lies.\n"
            "Check the result: 'Join' makes the selected pieces one section, 'Split' takes one apart.")
        self.chk_pieces.toggled.connect(lambda on: self.settings.setValue("atlas/pieces", on))
        ll.addWidget(self.chk_pieces)
        hint = QLabel("Untick a section to leave it out; drag to change the order.")
        hint.setObjectName("hint")
        ll.addWidget(hint)
        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)     # Ctrl/Shift-click to join several
        self.list.currentRowChanged.connect(self._list_selected)
        self.list.itemChanged.connect(self._item_changed)
        self.list.model().rowsMoved.connect(self._rows_moved)
        ll.addWidget(self.list, 2)
        b_order, b_rev = QPushButton("Reading order"), QPushButton("Reverse")
        b_order.setToolTip("Number this slide's sections in reading order: by rows from the top, left to right\n"
                           "within a row, or by columns from the left, top to bottom within a column (as chosen\n"
                           "beside it).")
        self.cmb_order = QComboBox()
        self.cmb_order.addItem("by rows", "rows")
        self.cmb_order.addItem("by columns", "columns")
        self.cmb_order.setCurrentIndex(max(0, self.cmb_order.findData(A.order_by())))
        self.cmb_order.setToolTip("How sections on a slide are numbered when found: rows from the top (left to\n"
                                  "right within a row), or columns from the left (top to bottom within a column).\n"
                                  "Changing it numbers this slide's sections again.")
        self.cmb_order.activated.connect(lambda _i: self._order_by(self.cmb_order.currentData()))
        b_rev.setToolTip("Number this slide's sections the other way round (last first).")
        b_order.clicked.connect(self._reading_order)
        b_rev.clicked.connect(self._reverse_order)
        b_join, b_split = QPushButton("Join"), QPushButton("Split")
        b_join.setToolTip("Make the selected sections (Ctrl- or Shift-click them in the list) one section: pieces of a\n"
                          "section that came apart. The two largest are matched as its halves, whichever way each\n"
                          "lies; the rest are set in as they lie. Their placements are discarded.")
        b_split.setToolTip("Take the selected section apart into the pieces it was made of.")
        b_join.clicked.connect(self._join_selected)
        b_split.clicked.connect(self._split_selected)
        ll.addWidget(row(b_order, self.cmb_order, b_rev, stretch_last=False))
        ll.addWidget(row(b_join, b_split, stretch_last=False))
        split.addWidget(left)

        # ---- middle: the section with the atlas over it
        mid = QWidget()
        ml = QVBoxLayout(mid)
        self.cmb_channel = QComboBox()
        self.cmb_channel.addItems(chans)
        self.cmb_channel.setCurrentText(str(self.settings.value("atlas/display_channel", chans[0])))
        self.cmb_channel.currentTextChanged.connect(self._channel_changed)
        self.cmb_overlay = QComboBox()
        self.cmb_overlay.addItems(["Outlines", "Regions", "Off"])
        self.cmb_overlay.currentTextChanged.connect(lambda _: self._redraw_section())
        self.sld_alpha = QSlider(Qt.Horizontal)
        self.sld_alpha.setRange(10, 100)
        self.sld_alpha.setValue(int(self.settings.value("atlas/opacity", OPACITY_DEFAULT)))
        self.sld_alpha.setFixedWidth(80)
        self.sld_alpha.setToolTip("How opaque the atlas is drawn (outlines, or regions' colors).")
        self.sld_alpha.valueChanged.connect(lambda v: (self.settings.setValue("atlas/opacity", int(v)),
                                                       self._redraw_timer.start(60)))
        self.b_line = QPushButton("")
        self.b_line.setFixedWidth(34)
        self.b_line.setToolTip("The color of the atlas's outlines (on screen and in exported images).")
        self.b_line.clicked.connect(self._choose_line_colour)
        self._set_line_colour(self.settings.value("atlas/line_colour", "#ffd700"), redraw=False)
        self.spn_line = QDoubleSpinBox()
        self.spn_line.setRange(0.25, 8.0)
        self.spn_line.setSingleStep(0.25)
        self.spn_line.setDecimals(2)
        self.spn_line.setSuffix(" px")
        self.spn_line.setToolTip("How thick the atlas's outlines are drawn, in screen pixels (thinner than one too);\n"
                                 "exported images: rounded to whole pixels.")
        set_line_style(width=float(self.settings.value("atlas/line_width", LINE_WIDTH)))
        self.spn_line.setValue(LINE_WIDTH)
        self.spn_line.valueChanged.connect(lambda v: (set_line_style(width=v), self._redraw_timer.start(60)))
        self.chk_names = QCheckBox("Names")
        self.chk_names.setToolTip("Write each region's acronym over it, where the region is big enough on screen\n"
                                  "(zoom in for the smaller ones). Hover over a name for the full one.")
        self.chk_names.toggled.connect(lambda _: self._update_names())
        self.cmb_detail = QComboBox()
        self.cmb_detail.addItem("8 µm pixels", 8.0)
        self.cmb_detail.addItem("4 µm pixels", 4.0)
        self.cmb_detail.setToolTip("The section view's resolution: 8 µm redraws in a fifth of a second, 4 µm\n"
                                   "in about a second. Zoomed in, the part on screen is drawn at full\n"
                                   "resolution either way.")
        self.cmb_detail.currentIndexChanged.connect(lambda _: self._show_section())
        self.chk_landmarks = QCheckBox("Landmarks")
        self.chk_landmarks.setToolTip(
            "Drag from a feature of the atlas to where it lies in the tissue: the atlas bends there,\n"
            "and stays put at the section's border. Drag a landmark (red dot) to move it; right-click\n"
            "it to remove it. Shortcut L.")
        self.chk_landmarks.toggled.connect(self._landmark_mode)
        bar = row(QLabel("Show"), self.cmb_channel, QLabel("Atlas"), self.cmb_overlay, QLabel("Opacity"),
                  self.sld_alpha, self.b_line, self.spn_line,
                  self.chk_names, self.cmb_detail, self.chk_landmarks, stretch_last=False)
        ml.addWidget(bar)
        self.view = SectionView()
        self.view.view_changed.connect(lambda: self._detail_timer.start(150))
        self.view.view_changed.connect(lambda: self._names_timer.start(200))
        self.view.dragged.connect(self._dragged)
        self.view.right_clicked.connect(self._remove_landmark)
        self.view.hovered.connect(self._hover)
        self.view.clicked.connect(self._clicked)
        self.names = NameLabels(self.view)
        ml.addWidget(self.view, 1)
        self.lbl_selected = QLabel(" ")
        self.lbl_selected.setObjectName("readout")
        self.lbl_selected.setToolTip("Click a region to pick it out; click it again, or outside the brain, to let go.")
        self.lbl_region = QLabel(" ")
        self.lbl_region.setObjectName("readout")
        readouts = QHBoxLayout()                                # the region picked out | the one under the mouse
        readouts.setContentsMargins(0, 0, 0, 0)
        readouts.addWidget(self.lbl_selected, 1)
        readouts.addWidget(self.lbl_region, 1)
        ml.addLayout(readouts)
        split.addWidget(mid)

        # ---- right: the work in three steps - place every section, check each one, then the results - each
        # with its one main button; what is set once, or rarely, folded away (2026-10-17: the panel opened on a
        # section's nine placement numbers, its main button below them and the 3D and measuring out of sight)
        right = QWidget()
        rl = QVBoxLayout(right)

        def folding(key: str, title: str, expanded: bool = False) -> CollapsibleSection:
            sec = CollapsibleSection(title, self.settings.value(f"atlas/open_{key}", expanded, type=bool))
            sec.toggled_by_user.connect(lambda on, k=key: self.settings.setValue(f"atlas/open_{k}", on))
            return sec

        # 1. Place
        g_auto = QGroupBox("1  Place the sections")
        pl1 = QVBoxLayout(g_auto)
        aul = QFormLayout()
        aul.setContentsMargins(0, 0, 0, 0)
        self.cmb_atlas = QComboBox()
        for name, label in A.ATLASES.items():
            self.cmb_atlas.addItem(label, name)
        self.cmb_atlas.setCurrentIndex(max(0, self.cmb_atlas.findData(self.atlas_name)))
        self.cmb_atlas.activated.connect(lambda _: self._load_atlas(self.cmb_atlas.currentData(), ask=True))
        self.lbl_atlas = QLabel("")
        self.lbl_atlas.setObjectName("hint")
        self.lbl_atlas.setWordWrap(True)
        self.lbl_atlas.setVisible(False)                        # its description: the combo box's tooltip
        self.cmb_plane = QComboBox()
        for key, label in PLANE_NAMES.items():
            self.cmb_plane.addItem(label, key)
        self.cmb_plane.setToolTip("The plane the series was cut in. Changing it keeps every placement where it\n"
                                  "is and describes it in the new plane's terms.")
        self.cmb_plane.activated.connect(lambda _: self._plane_changed(self.cmb_plane.currentData()))
        self.cmb_series = QComboBox()
        self.cmb_series.addItem("In section order", "order")
        self.cmb_series.addItem("In order, evenly spaced", "spacing")
        self.cmb_series.addItem("Each section on its own", "none")
        self.cmb_series.setToolTip("In section order: positions along the series follow the section numbers.\n"
                                   "Evenly spaced: also a fixed distance apart per number. On its own: each\n"
                                   "section placed independently.")
        self.cmb_series.setCurrentIndex(max(0, self.cmb_series.findData(
            str(self.settings.value("atlas/series", "order")))))
        self.sp_spacing = _spin(0, 2000, 10, 0, " µm", "The distance between consecutive section numbers\n"
                                                       "(e.g. 160 µm for every fourth 40-µm section). 0: taken\n"
                                                       "from the placements wherever it is needed.")
        self.sp_spacing.setValue(float(self.settings.value("atlas/spacing", 0.0)))
        self.cmb_direction = QComboBox()
        self.cmb_direction.setToolTip(
            "Which way the section numbers run, if you know it. Known, the sections are placed each on its own\n"
            "and then made to follow their numbers that way - a few misplaced sections (torn ones, the frontal\n"
            "pole) cannot turn the whole series round. Found from the sections: the placement decides.")
        self._fill_directions()
        self.cmb_auto_channel = QComboBox()
        self.cmb_auto_channel.addItems(chans)
        self.cmb_auto_channel.setCurrentText(_start_channel(chans, self.settings.value("atlas/auto_channel", "")))
        self.cmb_auto_channel.setToolTip("The channel the sections are found and placed by - a nuclear or\n"
                                         "autofluorescence channel that shows the whole section works best.")
        self.chk_orient = QCheckBox("Find how each section lies (any angle)")
        self.chk_orient.setChecked(self.settings.value("atlas/orient", True, type=bool))
        self.chk_orient.setToolTip(
            "Stand each section upright before placing it, whatever its angle on the slide: its mirror axis\n"
            "gives the angle; registered onto its neighbors, the series agrees which way up each one\n"
            "stands; the atlas says which way up the series stands. Untick it if every section is already\n"
            "upright, dorsal side up.")
        self.chk_faces = QCheckBox("Find sections mounted face down")
        self.chk_faces.setChecked(self.settings.value("atlas/faces", True, type=bool))
        self.chk_faces.setToolTip(FACES_TIP)
        self.chk_snap = QCheckBox("Snap the outlines to the tissue")
        self.chk_snap.setChecked(self.settings.value("atlas/snap", True, type=bool))
        self.chk_snap.setToolTip("After placing, bend each section's atlas outline onto its tissue's edge (as Snap all\n"
                                 "sections), its inside following; where it would not fit better, a section is left\n"
                                 "as placed.")
        self.cmb_face_channel = QComboBox()
        self.cmb_face_channel.addItem("All channels", "")
        for ch in chans:
            self.cmb_face_channel.addItem(ch, ch)
        self.cmb_face_channel.setCurrentIndex(max(0, self.cmb_face_channel.findData(
            str(self.settings.value("atlas/face_channel", "")))))
        self.cmb_face_channel.setToolTip("The channels the sections are compared in to tell their faces: all of them,\n"
                                         "or the one that shows something one-sided best (an injection, a label).")
        aul.addRow("Atlas", self.cmb_atlas)
        aul.addRow("Sections cut", self.cmb_plane)
        aul.addRow("Channel", self.cmb_auto_channel)
        pl1.addLayout(aul)
        self.lbl_engine = QLabel("")
        self.lbl_engine.setObjectName("hint")
        self.lbl_engine.setWordWrap(True)
        pl1.addWidget(self.lbl_engine)
        self.b_get_depth = QPushButton("Download DEPTH...")
        self.b_get_depth.setToolTip("Download DEPTH's network (about 39 MB, once) from its GitHub release.")
        self.b_get_depth.clicked.connect(self._download_depth)
        b_auto = QPushButton("Place all sections")
        b_auto.setProperty("accent", True)
        b_auto.clicked.connect(self._auto_place)
        b_auto.setToolTip("Place the ticked sections of every slide in the atlas, then find the ones mounted\n"
                          "face down and snap the outlines to the tissue (Options). Sections placed by hand are\n"
                          "placed again.")
        b_refind = QPushButton("Find sections again...")
        b_refind.setToolTip("Find the sections on every slide of the series again - after the finding has changed\n"
                            "(a new version) or the slides were turned - and place them again. Their\n"
                            "placements, landmarks and Joins and Splits made by hand are discarded.")
        b_refind.clicked.connect(self._find_all_sections)
        pl1.addWidget(row(self.b_get_depth, b_refind, b_auto))
        self.lbl_summary = QLabel("")
        self.lbl_summary.setObjectName("hint")
        self.lbl_summary.setWordWrap(True)
        pl1.addWidget(self.lbl_summary)
        opts = folding("place_options", "Options")
        of = QFormLayout()
        of.setContentsMargins(0, 0, 0, 0)
        of.addRow("Series", self.cmb_series)
        of.addRow("Spacing", self.sp_spacing)
        of.addRow("Numbers run", self.cmb_direction)
        of.addRow("", self.chk_orient)
        of.addRow("", self.chk_faces)
        of.addRow("Faces judged in", self.cmb_face_channel)
        of.addRow("", self.chk_snap)
        opts.add_layout(of)
        self.b_faces = QPushButton("Check faces")
        self.b_faces.setToolTip("Compare the placed sections with their neighbors and say which lie the other way\n"
                                "round from the rest (and offer to turn them over).\n\n" + FACES_TIP)
        self.b_faces.clicked.connect(self._check_faces)
        b_swap = QPushButton("Swap left and right")
        b_swap.setToolTip("Turn every placed section over at once: each one's left becomes its right, its fit\n"
                          "kept. For a series the right way round in itself but the wrong way round as a\n"
                          "whole - which only an injection or a mark on a known side can tell (a brain is\n"
                          "symmetric: the images cannot).")
        b_swap.clicked.connect(self._swap_sides)
        opts.add_widget(row(self.b_faces, b_swap))
        pl1.addWidget(opts)
        rl.addWidget(g_auto)
        self._update_engine_label()

        # 2. Check each section
        g_place = QGroupBox("2  Check each section")
        cl = QVBoxLayout(g_place)
        self.lbl_section = QLabel("")
        self.lbl_section.setObjectName("hint")
        self.lbl_section.setWordWrap(True)
        cl.addWidget(self.lbl_section)
        b_prev, b_next = QPushButton("Previous"), QPushButton("Next")
        b_prev.setToolTip("The previous section of the series (Page Up).")
        b_next.setToolTip("The next section of the series (Page Down).")
        b_prev.clicked.connect(lambda: self._step(-1))
        b_next.clicked.connect(lambda: self._step(1))
        b_clear = QPushButton("Clear landmarks")
        b_clear.clicked.connect(self._clear_landmarks)
        self.chk_mirror = QCheckBox("Mounted face down")
        cl.addWidget(row(b_prev, b_next, self.chk_mirror))
        cl.addWidget(self._display_box(folding))
        b_snap = QPushButton("Snap to tissue")
        b_snap.setToolTip(
            "Bend the atlas's outline onto this section's own: its outer edge to the tissue's edge and, where the\n"
            "hemispheres lie apart on the slide, the midline to each hemisphere's inner edge (each side then\n"
            "bent on its own, the gap left empty). Inner structures follow smoothly.\n\n"
            "Safeguards: a point moves only to a clean edge within 0.2 mm, and as its neighbors do; outline\n"
            "where no clean edge is (a tear, debris, the scan's border) stays put; the snap is kept only if the\n"
            "atlas then fits the tissue better and nothing is squeezed or stretched more than 2x.\n\n"
            "Its points are landmarks: drag or right-click them to correct; 'Clear landmarks' undoes it.")
        b_snap.clicked.connect(lambda: self._snap(all_sections=False))
        b_snap_all = QPushButton("Snap all sections")
        b_snap_all.setToolTip("Snap every placed section (their own landmarks replaced). Each is kept only where it\n"
                              "fits better, as for one.")
        b_snap_all.clicked.connect(lambda: self._snap(all_sections=True))
        cl.addWidget(row(b_snap, b_snap_all))
        self.b_other = QPushButton("DEPTH's other reading")
        self.b_other.setToolTip(
            "For a section DEPTH read far from the line the rest of the series lies on: switch between the\n"
            "series line's placement and the section's own reading (mounted out of order, a piece that came\n"
            "off another section - or a misreading). Pressed again, it switches back.")
        self.b_other.clicked.connect(self._other_reading)
        self.b_other.setVisible(False)
        cl.addWidget(self.b_other)
        hand = folding("adjust", "Adjust by hand")
        fl = QFormLayout()
        fl.setContentsMargins(0, 0, 0, 0)
        self._place_form = fl
        self.sp_ap = _spin(0, 14000, 25, 0, " µm", "Where the section's center lies along the anterior-posterior\n"
                                                    "axis, from the atlas's front edge (CCFv3 coordinates).")
        self.sl_pos = QSlider(Qt.Horizontal)
        self.sl_pos.setRange(0, 14000)
        self.sl_pos.setToolTip("Move the section along the axis the series runs along.")
        self.sl_pos.valueChanged.connect(self._pos_slider)
        self.sp_dv = _spin(-3000, 11000, 25, 0, " µm", "The atlas's dorsal-ventral position under the center of\n"
                                                       "the section's box (from the atlas's top edge).")
        self.sp_ml = _spin(-3000, 14000, 25, 0, " µm", "The atlas's left-right position under the center of the\n"
                                                       "section's box (from the atlas's right edge).")
        self.sp_tdv = _spin(-45, 45, 0.5, 1, "°", "The cutting plane tilted about the section's horizontal axis.")
        self.sp_tml = _spin(-45, 45, 0.5, 1, "°", "The cutting plane tilted about the section's vertical axis.")
        self.sp_rot = _spin(-180, 180, 0.5, 1, "°", "The section turned in its own plane.")
        self.sp_sx = _spin(50, 200, 1, 1, " %", "The atlas's width relative to the section's\n"
                                                "(above 100 % when the tissue has shrunk).")
        self.sp_sy = _spin(50, 200, 1, 1, " %", "The atlas's height relative to the section's.")
        for label, w in (("Along the series", self.sl_pos), ("Anterior-posterior", self.sp_ap),
                         ("Dorsal-ventral", self.sp_dv), ("Left-right", self.sp_ml),
                         ("Tilt, dorsal-ventral", self.sp_tdv), ("Tilt, left-right", self.sp_tml),
                         ("Rotation", self.sp_rot), ("Width", self.sp_sx), ("Height", self.sp_sy)):
            fl.addRow(label, w)
        self._place_widgets = (self.sp_ap, self.sp_dv, self.sp_ml, self.sp_tdv, self.sp_tml, self.sp_rot,
                               self.sp_sx, self.sp_sy)
        for w in self._place_widgets:
            w.valueChanged.connect(self._placement_edited)
        self.chk_mirror.toggled.connect(self._mirror_toggled)
        hand.add_layout(fl)
        hint_lm = QLabel("Or bend the atlas: tick Landmarks above the section (L) and drag from a feature of the "
                         "atlas to where it lies in the tissue.")
        hint_lm.setObjectName("hint")
        hint_lm.setWordWrap(True)
        hand.add_widget(hint_lm)
        b_tilts = QPushButton("Tilts and size to every section")
        b_tilts.setToolTip("Give every placed section this one's tilts, width and height - sections cut\n"
                           "in one series share their cutting angle and their shrinkage.")
        b_tilts.clicked.connect(self._tilts_to_all)
        hand.add_widget(row(b_clear, b_tilts))
        cl.addWidget(hand)
        rl.addWidget(g_place)

        # 3. Results
        g_res = QGroupBox("3  Results")
        rv = QVBoxLayout(g_res)
        b_explore = QPushButton("Explore in 3D...")
        b_explore.setProperty("accent", True)
        b_explore.setToolTip("Rebuild the brain from the placed sections in the atlas's space and explore it:\n"
                             "coronal, sagittal and horizontal views and a 3D view.")
        b_explore.clicked.connect(lambda: self._explore())        # (clicked would hand it its checked state)
        b_export = QPushButton("Measure and export...")
        b_export.setProperty("accent", True)
        b_export.clicked.connect(self._export)
        b_images = QPushButton("Export images...")
        b_images.setToolTip("Save each section with the atlas over it as an image (PNG or TIFF): this one or every\n"
                            "placed section, the atlas drawn as on screen, at the pixel size you choose.")
        b_images.clicked.connect(self._export_images)
        b_plots = QPushButton("Plots and summary...")
        b_plots.setToolTip("What is measured (as under Measurement options) by region, as plots: the regions\n"
                           "ranked, a region's layers, along the series from front to back, left against right;\n"
                           "and a summary table. Each plot saved as PDF, SVG or PNG with its numbers as CSV.")
        b_plots.clicked.connect(lambda: self._plots())
        both = row(b_explore, b_export, b_plots, b_images, stretch_last=False)
        for i in range(4):
            both.layout().setStretch(i, 1)
        rv.addWidget(both)
        g_3d = folding("3d", "3D options")
        f3 = QFormLayout()
        f3.setContentsMargins(0, 0, 0, 0)
        self.cmb_voxel = QComboBox()
        for um in (10, 20, 25, 50):
            self.cmb_voxel.addItem(f"{um} µm", float(um))
        self.cmb_voxel.setCurrentIndex(max(0, self.cmb_voxel.findData(float(self.settings.value("atlas/voxel", 20.0)))))
        self.cmb_voxel.setToolTip("The size of the 3D grid's cubes. Between sections the resolution is the\n"
                                  "section spacing whatever this is; 10 µm needs a lot of memory for a whole brain.")
        self.cmb_fill = QComboBox()
        self.cmb_fill.addItem("Nearest section", "nearest")
        self.cmb_fill.addItem("Blended between sections", "linear")
        self.cmb_fill.setToolTip("Nearest section: each section fills the space halfway to its neighbors -\n"
                                 "nothing is made up. Blended: between two sections their values are mixed\n"
                                 "by distance - smoother, but the space between them is invented.")
        f3.addRow("Grid", self.cmb_voxel)
        f3.addRow("Between sections", self.cmb_fill)
        g_3d.add_layout(f3)
        rv.addWidget(g_3d)
        g_meas = folding("measure", "Measurement options")
        mv = QVBoxLayout()
        mv.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        self.chk_area = QCheckBox("Region areas")
        self.chk_area.setChecked(True)
        grid.addWidget(self.chk_area, 0, 0, 1, 2)
        self.chk_stat = {}
        for stat, label in (("mean", "mean"), ("median", "median"), ("sum", "sum"), ("p95", "95th pct"),
                            ("labelled", "labeled %")):
            c = QCheckBox(label)
            c.setChecked(stat == "mean")
            if stat == "labelled":
                c.setToolTip("The share of each region's tissue labeled in the channel: the channel over a cell\n"
                             "body (12 µm) at each pixel, over the section's dimmest tissue, past the threshold\n"
                             "where the pixels part in two (labeled and unlabeled tissue; else the 'Positive\n"
                             "in' threshold). Reliable at 4x too - for a reporter in many cells (mRuby in\n"
                             "Camk2a cells), where single cells cannot be told apart.")
            self.chk_stat[stat] = c
        grid.addWidget(QLabel("Intensity"), 1, 0)
        grid.addWidget(_flow(list(self.chk_stat.values())), 1, 1)
        self.chk_channel = {}
        for ch in chans:
            c = QCheckBox(ch)
            c.setChecked(True)
            self.chk_channel[ch] = c
        grid.addWidget(QLabel("in"), 2, 0, Qt.AlignRight)
        grid.addWidget(_flow(list(self.chk_channel.values())), 2, 1)
        self.chk_cells = QCheckBox("Cells in")
        self.chk_cells.setToolTip("Count cells per region (per mm2 too).")
        self.cmb_cell_channel = QComboBox()
        self.cmb_cell_channel.addItems(chans)
        self.cmb_cell_channel.setCurrentText(_start_channel([c for c in chans if c != "tissue"] or chans))
        self.cmb_cell_channel.currentTextChanged.connect(lambda _: self._cells_changed())
        self.cmb_cell_method = QComboBox()
        self.cmb_cell_method.addItem("Nuclei", "nuclei")
        self.cmb_cell_method.addItem("Spots", "spots")
        self.cmb_cell_method.addItem("Cellpose", "cellpose")
        self.cmb_cell_method.setToolTip(
            "Nuclei: blobs of a nucleus's size that stand out from the tissue's own texture at that\n"
            "size (the size beside). Spots: every local maximum above the pixel noise - finds\n"
            "texture as cells in dim or evenly stained tissue (as before 20 Oct 2026).\n"
            "Cellpose: single cells found by Cellpose's neural network, for images in which cells are\n"
            "resolved (10x, 20x and finer). A separate program: installed from here when first chosen.\n"
            "Seconds a section with a GPU, minutes without; what it finds is kept.")
        self.cmb_cp_what = QComboBox()                          # Cellpose: what to find
        self.cmb_cp_what.addItem("nuclei", "nuclei")
        self.cmb_cp_what.addItem("cell bodies", "cells")
        self.cmb_cp_what.setToolTip("Cellpose: nuclei (a nuclear stain) or cell bodies (a marker that fills\n"
                                    "the cell). The size beside is their typical diameter.")
        self.cmb_cp_what.currentIndexChanged.connect(lambda _: self._cp_what_changed())
        self.b_cp_install = QPushButton("Install Cellpose...")
        self.b_cp_install.setToolTip("Cellpose is not part of DEPTH's install. This shows what would be fetched\n"
                                     "(Cellpose and PyTorch) and installs it into DEPTH's Python.")
        self.b_cp_install.clicked.connect(lambda: self._cp_install())
        self.cmb_cp_what.setVisible(False)
        self.b_cp_install.setVisible(False)
        self.sp_nuc_um = _spin(3.0, 40.0, 1.0, 0, " µm", "A nucleus's diameter (Nuclei).")
        self.sp_nuc_um.setValue(8.0)
        self.sp_nuc_um.valueChanged.connect(lambda _: self._cells_changed())
        self.sp_cell_k = _spin(1.0, 50.0, 0.5, 1, " x texture",
                               "Nuclei: a cell stands this many times the tissue's own variation at a\n"
                               "nucleus's size above its surroundings. Spots: this many times the pixel\n"
                               "noise. Tick 'show' to see what is counted.")
        self.sp_cell_k.setValue(4.0)
        self.sp_cell_k.valueChanged.connect(lambda _: self._cells_changed())
        self.cmb_cell_method.currentIndexChanged.connect(lambda _: self._cell_method_changed())
        self.chk_show_cells = QCheckBox("show")
        self.chk_show_cells.setToolTip("Mark the cells found in the section shown.")
        self.chk_show_cells.toggled.connect(lambda _: self._redraw_section())
        grid.addWidget(self.chk_cells, 3, 0)
        grid.addWidget(_flow([self.cmb_cell_channel, self.cmb_cell_method, self.cmb_cp_what, self.sp_nuc_um,
                              self.sp_cell_k, self.b_cp_install, self.chk_show_cells]), 3, 1)
        # co-labeling: each cell found scored in other channels (a marker in a nuclear stain's cells)
        self.chk_pos = {}
        for ch in chans:
            c = QCheckBox(ch)
            c.setToolTip(f"Count the cells that are positive in {ch} too (per region: the number, their share of\n"
                         "the cells in %, and per mm2). With several ticked, also those positive in all of them.")
            c.toggled.connect(lambda _: self._cells_changed())
            self.chk_pos[ch] = c
        self.sp_pos_k = _spin(0.5, 50.0, 0.5, 1, " x dim tissue",
                              "A cell is positive in a channel at this many times the measure beside (Cell body:\n"
                              "the section's dimmest tissue; At nucleus: the pixel noise), where the data do not\n"
                              "set it. Tick 'show': positive cells are ringed green, the rest magenta.")
        self.sp_pos_k.setValue(3.0)
        self.sp_pos_k.valueChanged.connect(lambda _: self._cells_changed())
        self.cmb_pos_measure = QComboBox()
        self.cmb_pos_measure.addItem("Cell body", "body")
        self.cmb_pos_measure.addItem("At nucleus", "spot")
        self.cmb_pos_measure.setToolTip(
            "Cell body: the marker's mean over a cell body (12 µm) round each cell, glass taken off, in\n"
            "units of the section's dimmest tissue (x 1: unlabeled) - for markers that fill the cell\n"
            "(mRuby, GCaMP, tdTomato). At nucleus: how far the marker stands above its surroundings\n"
            "within a pixel of the nucleus, in pixel noise - for a nuclear marker (c-Fos).\n"
            "Cell mask (Cellpose's cells): the marker's mean inside each cell's own mask, in Cell body's units.")
        self.cmb_pos_measure.currentIndexChanged.connect(lambda _: self._pos_measure_changed())
        self.chk_pos_local = QCheckBox("brighter than surroundings")
        self.chk_pos_local.setChecked(True)
        self.chk_pos_local.toggled.connect(lambda _: self._cells_changed())
        self.chk_pos_auto = QCheckBox("from the data")
        self.chk_pos_auto.setChecked(True)
        self.chk_pos_auto.setToolTip(
            "Each section's threshold in each marker where its cells' signals part in two (the dip\n"
            "between the two humps of the histogram). Where they form one hump there is no positive\n"
            "group to find: the window says so, and the threshold beside is used. Dragging the line\n"
            "sets that threshold by hand.")
        self.chk_pos_auto.toggled.connect(lambda _: self._cells_changed())
        self.cmb_cell_channel.currentTextChanged.connect(lambda _: self._pos_enable())
        grid.addWidget(QLabel("Positive in"), 4, 0)
        pos_box = QWidget()
        pbl = QVBoxLayout(pos_box)
        pbl.setContentsMargins(0, 0, 0, 0)
        pbl.setSpacing(4)
        self.btn_review = QPushButton("Review cells...")
        self.btn_review.setToolTip("The cells of the section shown, one picture each - nearest the threshold first:\n"
                                   "click one to correct its call (kept, and counted so).")
        self.btn_review.clicked.connect(self._review_cells)
        pbl.addWidget(_flow(list(self.chk_pos.values()) + [self.cmb_pos_measure, self.chk_pos_local, self.chk_pos_auto,
                                                            self.sp_pos_k, self.btn_review]))
        self._pos_local_enable()
        self.hist = SignalHistogram()
        self.hist.setToolTip("Each cell of the section shown, by its signal in each marker channel (x noise), and\n"
                             "the threshold (white): drag it. Two humps the line parts - the marker separates.")
        self.hist.threshold_dragged.connect(self._threshold_dragged)
        self.sp_pos_k.valueChanged.connect(lambda v: self.hist.set_threshold(v))
        pbl.addWidget(self.hist)
        grid.addWidget(pos_box, 4, 1)
        self._pos_enable()
        self.cmb_level = QComboBox()
        self.cmb_level.setToolTip("Finest regions: each pixel counted once, in the finest region the atlas\n"
                                  "draws there. Merged to a depth: regions merged up to that level of the\n"
                                  "ontology. Every structure: each with all its subregions included (so a\n"
                                  "pixel counts toward each of its ancestors).")
        grid.addWidget(QLabel("Regions"), 5, 0)
        grid.addWidget(self.cmb_level, 5, 1)
        grid.setColumnStretch(1, 1)
        mv.addLayout(grid)
        self.chk_hemi = QCheckBox("Left and right hemispheres separately")
        self.chk_hemi.setChecked(True)
        mv.addWidget(self.chk_hemi)
        self.chk_tissue = QCheckBox("Only pixels with tissue")
        self.chk_tissue.setChecked(True)
        self.chk_tissue.setToolTip("Leave out tears, empty ventricles and bare glass inside the atlas's outline.")
        mv.addWidget(self.chk_tissue)
        mv.addWidget(hline())
        self.chk_out_csv = QCheckBox("Tables")
        self.chk_out_csv.setToolTip("atlas_regions.csv: a row per section and region (and hemisphere); and\n"
                                    "atlas_regions_totals.csv: each region over the whole series (summed\n"
                                    "areas, the volume from the spacing, cells, mean intensities).")
        self.chk_out_csv.setChecked(True)
        self.chk_out_labels = QCheckBox("Label maps")
        self.chk_out_labels.setToolTip("A 32-bit image of structure ids per section, 5 µm pixels.")
        self.chk_out_qc = QCheckBox("Overlays")
        self.chk_out_qc.setChecked(True)
        self.chk_out_qc.setToolTip("Each section with the atlas outlines over it, for checking.")
        self.chk_out_cells = QCheckBox("Cells table")
        self.chk_out_cells.setToolTip("atlas_cells.csv: every cell counted - its section, its place on the section and\n"
                                      "in the atlas, its region and side, and its signal in each 'Positive in'\n"
                                      "channel and whether it is positive.")
        mv.addWidget(_flow([QLabel("Write"), self.chk_out_csv, self.chk_out_labels, self.chk_out_qc,
                            self.chk_out_cells]))
        g_meas.add_layout(mv)
        rv.addWidget(g_meas)
        rl.addWidget(g_res)
        rl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(right.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width() + 4)
        split.addWidget(scroll)
        split.setStretchFactor(1, 1)
        split.setSizes([330, 870, scroll.minimumWidth()])
        # The sections, and the brain in 3D beside them as a tab of its own (_explore): one window, not two
        # (28 Oct 2026, user)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(split, "Sections")
        self.tabs.setTabsClosable(True)
        for side in (QTabBar.RightSide, QTabBar.LeftSide):     # the sections' tab stays
            self.tabs.tabBar().setTabButton(0, side, None)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        # the manual, at the tabs' right-hand end (F1): DEPTH's built docs, in the web browser (manual.py)
        self.b_manual = QPushButton("Manual")
        self.b_manual.setToolTip("Open the user manual (F1)")
        self.b_manual.clicked.connect(lambda: self._manual())
        # and Updates beside it, when this is DEPTH itself (a host program, FathomScan, has its own)
        self.b_updates = None
        corner = self._corner = QWidget()           # kept: Qt alone would let Python drop it
        corner_lay = QHBoxLayout(corner)
        corner_lay.setContentsMargins(0, 0, 0, 0)
        corner_lay.setSpacing(4)
        if SETTINGS_APP[1] == "DEPTH":
            from .updatesdialog import UpdatesButton             # noqa: PLC0415
            self.b_updates = UpdatesButton(["DEPTH"], _settings, self._busy_for_update, corner)
            corner_lay.addWidget(self.b_updates)
        corner_lay.addWidget(self.b_manual)
        self.tabs.setCornerWidget(corner, Qt.TopRightCorner)
        QShortcut(QKeySequence(Qt.Key_F1), self, activated=self._manual)
        self.setCentralWidget(self.tabs)
        self.status = self.statusBar()
        # A 3-D view added to a window already on screen makes Windows destroy and recreate the window (as for
        # the main window, gui.main): an empty one, made before the first show, gives it that surface from the start
        try:
            from PySide6.QtQuickWidgets import QQuickWidget          # noqa: PLC0415
            surface = QWidget(self)
            QVBoxLayout(surface).addWidget(QQuickWidget())
            surface.hide()
        except Exception as exc:  # noqa: BLE001 - without it the window is only recreated once
            log.debug("3-D surface: %s", exc)

        # the keys for the sections, only while they are shown (the 3-D view has keys of its own)
        for key, fn in ((QKeySequence(Qt.Key_PageUp), lambda: self._step(-1)),
                        (QKeySequence(Qt.Key_PageDown), lambda: self._step(1)),
                        (QKeySequence("L"), self.chk_landmarks.toggle), (QKeySequence("F"), self._flicker)):
            QShortcut(key, split, activated=fn, context=Qt.WidgetWithChildrenShortcut)

    def _busy_for_update(self) -> str:
        """Why the program cannot close for an update just now, or ''."""
        worker = getattr(self, "_worker", None)
        return "DEPTH is still working (placing, measuring or rebuilding)." if worker is not None and worker.isRunning() else ""

    def _manual(self, page: str = "") -> None:
        """The user manual, at a page (a file name of docs/ without its ending) or its front page."""
        from .manual import show_manual                          # noqa: PLC0415
        show_manual(self, page if isinstance(page, str) else "")

    # ================================================================ the cutting plane

    def _normal_spin(self) -> QDoubleSpinBox:
        return {0: self.sp_ap, 1: self.sp_dv, 2: self.sp_ml}[A.normal_axis(self.plane)]

    def _apply_plane(self) -> None:
        """Name the controls for the plane the series was cut in."""
        self.cmb_plane.setCurrentIndex(max(0, self.cmb_plane.findData(self.plane)))
        a, b = TILT_LABELS[self.plane]
        for w, text in ((self.sp_tdv, a), (self.sp_tml, b)):
            lab = self._place_form.labelForField(w)
            if lab is not None:
                lab.setText(text)
        self.chk_mirror.setToolTip(MIRROR_TIPS[self.plane])
        for w in (self.chk_faces, self.cmb_face_channel, self.b_faces):
            w.setEnabled(self.plane != "sagittal")
        if self.atlas is not None:
            self.sl_pos.setRange(0, int(self.atlas.extent_um[A.normal_axis(self.plane)]))
        self._fill_directions()
        self._update_engine_label()
        self._show_placement()

    DIRECTIONS = {"coronal": ("1 is the front (anterior)", "1 is the back (posterior)"),
                  "horizontal": ("1 is the top (dorsal)", "1 is the bottom (ventral)"),
                  "sagittal": ("1 is the animal's right", "1 is the animal's left")}

    def _fill_directions(self) -> None:
        """The ways the numbers can run, named for the plane: +1 the way the atlas's axis rises (asr: toward
        the back, the bottom, the animal's left)."""
        keep = int(self.settings.value("atlas/direction", 0))
        first, second = self.DIRECTIONS.get(self.plane, self.DIRECTIONS["coronal"])
        self.cmb_direction.blockSignals(True)
        self.cmb_direction.clear()
        self.cmb_direction.addItem("Found from the sections", 0)
        self.cmb_direction.addItem(first, 1)
        self.cmb_direction.addItem(second, -1)
        self.cmb_direction.setCurrentIndex(max(0, self.cmb_direction.findData(keep)))
        self.cmb_direction.blockSignals(False)

    def _plane_changed(self, plane: str) -> None:
        if plane == self.plane:
            return
        for it in A.series_items(self.entries, enabled_only=False):
            if it.section.placement is not None:
                it.section.placement = it.section.placement.in_plane(plane)
        self.plane = plane
        self._apply_plane()
        self._redraw_section()
        self._save()
        self.status.showMessage(f"the series is cut {plane}ly: placements kept, described in its terms", 8000)

    # ================================================================ the atlas

    def _load_atlas(self, name: str, ask: bool, remember: Optional[bool] = None) -> None:
        """Open atlas `name` (asking to download it if `ask` and it is not installed). Kept as the atlas new slides
        are placed with only when chosen (`remember`, by default `ask`): a series registered with another atlas,
        opened, made that every later scan's atlas (29 Oct 2026: the plain Allen atlas in place of the default)."""
        remember = ask if remember is None else remember
        name = A.current_atlas(name)                            # a retired atlas: the one offered for it
        folder = A.installed_atlas(name)
        if folder is not None and A.combined_needs_update(name) and all(
                A.installed_atlas(p) is not None for p in A.COMBINED_ATLASES[name]):
            # an older build of a combined atlas: made again from its two, already here (no download; the old
            # folder kept) - 1.1 relabels the Kim labels' stray cortex in the hypothalamus (12 Nov 2026)
            dlg = ProgressDialog(f"Updating {A.ATLASES.get(name, name)} to version {A.COMBINED_VERSION} "
                                  "(once; from the atlases already installed)...", None, 0, 0, self)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)

            def work(_progress):
                return A.build_combined_atlas(name)
            self._run(work, lambda _f: (dlg.close(), self._load_atlas(name, ask=ask, remember=remember)), dlg,
                      lambda msg: (dlg.close(), log.warning("atlas: %s not updated (%s)", name, msg),
                                   self._open_atlas_folder(name, folder, remember)))
            return
        if folder is None:
            label = A.ATLASES.get(name, name)
            if not ask:
                self.atlas = None
                self.lbl_atlas.setText(f"{label} is not installed - choose it above to download it.")
                self.lbl_atlas.setVisible(True)
                self._fill_levels()
                return
            parts = A.COMBINED_ATLASES.get(name)
            text = (f"{label} is not installed.\n\nMake it here from {parts[0]} and {parts[1]}, downloading "
                    f"whichever is not installed from BrainGlobe's atlas repository (gin.g-node.org) into\n"
                    f"{A.brainglobe_dir()}?" if parts else
                    f"{label} is not installed.\n\nDownload it from BrainGlobe's atlas repository "
                    f"(gin.g-node.org) into\n{A.brainglobe_dir()}?\n\nThe 20- and 25-µm atlases are a few "
                    "hundred MB; the 10-µm ones several times that.")
            if QMessageBox.question(self, "Download the atlas?", text) != QMessageBox.Yes:
                self.cmb_atlas.setCurrentIndex(max(0, self.cmb_atlas.findData(self.atlas_name)))
                return
            dlg = _download_dialog(f"Downloading {label}...", self)
            cancelled = []
            dlg.canceled.connect(lambda: cancelled.append(True))

            def work(progress):
                return A.download_atlas(name, _bytes_progress(progress), lambda: bool(cancelled))

            def step(a, b):                                     # the size not known: what has come so far
                if b <= 0 and a >= 0:
                    dlg.setLabelText(f"Downloading {label}... {a} MB so far")
            self._run(work, lambda _folder: (dlg.close(), self._load_atlas(name, ask=False, remember=True)), dlg,
                      lambda msg: (dlg.close(), QMessageBox.warning(self, "Download failed", msg)), step)
            return
        self._open_atlas_folder(name, folder, remember)

    def _open_atlas_folder(self, name: str, folder, remember: bool) -> None:
        """Open the installed atlas in `folder` as atlas `name` (_load_atlas)."""
        try:
            self.atlas = A.Atlas(folder)
        except Exception as exc:                                # noqa: BLE001
            QMessageBox.warning(self, "Could not open the atlas", str(exc))
            self.atlas = None
            return
        self.atlas_name = name
        if remember:
            self.settings.setValue("atlas/name", name)
        self.cmb_atlas.setCurrentIndex(max(0, self.cmb_atlas.findData(name)))
        res = self.atlas.resolution[0]
        self.lbl_atlas.setText(f"{folder.name}: {' x '.join(str(int(v)) for v in self.atlas.shape)} voxels of "
                               f"{res:g} µm. {self.atlas.metadata.get('citation', '')}")
        self.cmb_atlas.setToolTip(self.lbl_atlas.text())        # its description: the box's tooltip
        self.lbl_atlas.setVisible(False)
        e = self.atlas.extent_um
        # past the box too: a series' bulb tips lie in front of it, and an edit would otherwise set them at 0
        self.sp_ap.setRange(-A.BEYOND_ATLAS_UM, float(e[0]) + A.BEYOND_ATLAS_UM)
        self.sp_dv.setRange(-0.25 * float(e[1]), 1.25 * float(e[1]))
        self.sp_ml.setRange(-0.25 * float(e[2]), 1.25 * float(e[2]))
        self.sl_pos.setRange(0, int(e[A.normal_axis(self.plane)]))
        self._fill_levels()
        self._show_placement()
        self._redraw_section()
        # the brain in 3D, if one is open, rebuilt with this atlas (chosen in its tab or here): its outlines, names
        # and measures are this window's atlas's
        if any(w.atlas is not self.atlas for w in self._explorers) and self.items(placed_only=True):
            QTimer.singleShot(0, self._explore)

    def _fill_levels(self) -> None:
        keep = self.cmb_level.currentData()
        self.cmb_level.clear()
        self.cmb_level.addItem("Finest regions", "leaf")
        if self.atlas is not None:
            for d in range(3, min(self.atlas.max_depth(), 12) + 1):
                self.cmb_level.addItem(f"Merged to ontology depth {d}", f"depth:{d}")
        self.cmb_level.addItem("Every structure, subregions included", "all")
        self.cmb_level.setCurrentIndex(max(0, self.cmb_level.findData(keep)))

    # ================================================================ the sections

    def _overview(self, channel: str, slide: Optional[A.Slide] = None) -> tuple:
        slide = slide or self.slide
        key = (id(slide), channel, slide.turn, _ux(slide))
        if key not in self._ov_cache:
            self._ov_cache[key] = slide.overview(channel, OVERVIEW_PX)
        return self._ov_cache[key]

    def _upright_turn(self, slide: A.Slide) -> int:
        """Stand the sections up: sections are wider than tall, so a slide whose sections come out taller
        than wide is turned a quarter turn (A.upright_turn; a series takes its slides' majority, _series_turn);
        dorsal up is the user's to check. Judged on the slide as stored, whatever its turn now."""
        kept = A.kept_turn(slide, OVERVIEW_PX)                    # found while the slide was scanned
        if kept is not None:
            return kept
        was = slide.turn
        slide.turn = 0
        try:
            ov, step = self._overview(slide.channels[0], slide)
            return A.upright_turn(A.find_sections(ov, step, slide.um_per_px), slide.um_per_px)
        finally:
            slide.turn = was

    def _find_each(self, entries: list, ch: Optional[str] = None, pieces: Optional[bool] = None,
                   progress=None, tick=None) -> list:
        """_find_on for each of several slides, each on its own thread (a slide's own work: the same sections as
        one after another - 29 Oct scan, 4 slides found and grouped afresh: 34 s one after another); in their order.
        progress(done, total) as slides are done; tick() every tenth of a second meanwhile (on the calling thread:
        a window's progress kept drawn while the window opens)."""
        if ch is None:
            ch = self.cmb_auto_channel.currentText() if hasattr(self, "cmb_auto_channel") else None
        if pieces is None:
            pieces = self.chk_pieces.isChecked() if hasattr(self, "chk_pieces") else                 self.settings.value("atlas/pieces", True, type=bool)
        if len(entries) < 2 and tick is None:
            return [self._find_on(e, ch, pieces) for e in entries]
        from concurrent.futures import ThreadPoolExecutor, as_completed   # noqa: PLC0415
        pool = ThreadPoolExecutor(max(1, min(4, len(entries))), thread_name_prefix="atlas-find")
        try:
            futs = [pool.submit(self._find_on, e, ch, pieces) for e in entries]
            if tick is not None:
                _wait_ticking(futs, lambda k: (progress and progress(k, len(entries)), tick()))
            elif progress:
                for k, _f in enumerate(as_completed(futs), 1):
                    progress(k, len(entries))
            return [f.result() for f in futs]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)      # (a stopped opening: slides under way finish unseen)

    def _find_on(self, e: A.SlideEntry, ch: Optional[str] = None, pieces: Optional[bool] = None) -> list:
        """A slide's sections, found (or as kept from the scan); `ch` and `pieces` given when run off the window's
        thread (_find_all_sections), else read from the window."""
        if ch is None:
            ch = self.cmb_auto_channel.currentText() if hasattr(self, "cmb_auto_channel") else e.slide.channels[0]
        if pieces is None:
            pieces = self.chk_pieces.isChecked() if hasattr(self, "chk_pieces") else             self.settings.value("atlas/pieces", True, type=bool)
        from . import importing                                 # noqa: PLC0415
        if importing.is_one_section(e.folder):                  # an image of a single section: all found is it
            ov, step = self._overview(ch, e.slide)
            return importing.as_one_section(e.slide, A.use_rims(A.find_sections(ov, step, e.slide.um_per_px)))
        kept = A.kept_sections(e.slide, ch, pieces, OVERVIEW_PX)    # found while the slide was scanned
        if kept is not None:
            return kept
        ov, step = self._overview(ch, e.slide)
        found = A.find_sections(ov, step, e.slide.um_per_px)
        return A.group_pieces(e.slide, found, ch) if pieces else A.use_rims(found)

    def _selected_sections(self) -> list:
        return [s for s in (self._section_of_item(it) for it in self.list.selectedItems()) if s is not None]

    def _join_selected(self) -> None:
        chosen = self._selected_sections()
        if len(chosen) < 2:
            QMessageBox.information(self, "Join", "Select the pieces of one section in the list first\n"
                                    "(Ctrl- or Shift-click them).")
            return
        ch = self.cmb_auto_channel.currentText()
        joined = A.join_sections(self.slide, chosen, ch)
        ids = {id(s) for s in chosen}
        at = min(k for k, s in enumerate(self.sections) if id(s) in ids)
        rest = [s for s in self.sections if id(s) not in ids]
        rest.insert(at, joined)
        self.sections = rest
        for i, s in enumerate(self.sections, 1):
            s.number = i
        self._refresh_slides()
        self._refresh_list()
        self._select(joined)
        self._save()
        self.status.showMessage(f"{len(chosen)} sections joined into section {self._number(joined)}: {joined.note}",
                                10000)

    def _split_selected(self) -> None:
        chosen = [s for s in self._selected_sections() if s.pieces] or             ([self.current] if self.current is not None and self.current.pieces else [])
        if not chosen:
            QMessageBox.information(self, "Split", "Select a section made of pieces first.")
            return
        ids, out = {id(s) for s in chosen}, []
        for s in self.sections:
            out.extend(A.split_section(s) if id(s) in ids else [s])
        self.sections = out
        for i, s in enumerate(self.sections, 1):
            s.number = i
        self._refresh_slides()
        self._refresh_list()
        self._select(self.sections[0])
        self._save()

    def _find_sections(self, confirm: bool = False) -> None:
        if confirm and any(s.placement for s in self.sections):
            if QMessageBox.question(self, "Find the sections again?",
                                    "Their placements and landmarks will be discarded.") != QMessageBox.Yes:
                return
        self.sections = self._find_on(self.entry)
        self.entry.finder = A.FINDER_VERSION
        self._close_explorers()
        self.current = None
        self.status.showMessage(f"{len(self.sections)} sections found, numbered in reading order", 8000)
        self._refresh_slides()
        self._refresh_list()
        self._draw_overview()
        if self.sections:
            self._select(self.sections[0])
        else:
            self.view.setText("No sections found. Draw one on the slide ('Draw one...').")
        self._save()

    def _find_all_sections(self) -> None:
        """'Find sections again...': every slide's sections found afresh, then (if asked) placed."""
        n = len(self.entries)
        box = QMessageBox(QMessageBox.Question, "Find sections again",
                          f"Find the sections again on {'all ' + str(n) + ' slides' if n > 1 else 'the slide'}?\n\n"
                          "Their placements, landmarks, and Joins and Splits made by hand are discarded.",
                          QMessageBox.NoButton, self)
        b_place = box.addButton("Find and place", QMessageBox.AcceptRole)
        b_only = box.addButton("Find only", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(b_place)
        box.exec()
        if box.clickedButton() not in (b_place, b_only):
            return
        place = box.clickedButton() is b_place
        entries, ch, pieces = list(self.entries), self.cmb_auto_channel.currentText(), self.chk_pieces.isChecked()
        dlg = ProgressDialog("Finding the sections on every slide...", "", 0, n, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setCancelButton(None)

        def work(progress):
            progress(0, n)
            found = self._find_each(entries, ch, pieces, progress)
            progress(n, n)
            return found

        def done(found):
            dlg.close()
            for e, sections in zip(entries, found):
                e.sections = sections
                e.finder = A.FINDER_VERSION
            self._close_explorers()
            total = sum(len(f) for f in found)
            self.status.showMessage(f"{total} sections found on {n} slide{'s' if n > 1 else ''}", 8000)
            self._refresh_slides()
            self._select_entry(self.entry)
            self._save()
            if place and total:
                self._auto_place()
        self._run(work, done, dlg, lambda msg: (dlg.close(), QMessageBox.warning(self, "Find sections again", msg)))

    # ---- registrations saved by an older version: are the sections still the ones found now?
    def _old_entries(self) -> list:
        """The slides whose sections were found by an older finder, and not yet checked or kept as they are."""
        kept = set(self.settings.value("atlas/sections_checked", [], type=list) or [])
        return [e for e in self.entries if e.sections and e.finder < A.FINDER_VERSION
                and f"{e.folder.resolve()}|{A.FINDER_VERSION}" not in kept]

    def _remember_checked(self, entries: list) -> None:
        """These slides' kept sections stand: not asked about again (until the finder changes again)."""
        kept = list(self.settings.value("atlas/sections_checked", [], type=list) or [])
        for e in entries:
            key = f"{e.folder.resolve()}|{A.FINDER_VERSION}"
            if key not in kept:
                kept.append(key)
        self.settings.setValue("atlas/sections_checked", kept[-300:])

    def check_old_sections(self) -> None:
        """A registration from an older version, opened: its slides' sections are found again in the
        background (nothing is changed), and if today's are others - pieces of one section that were kept as
        two, say - the window offers to find and place them again (scan of 28 Oct 2026, opened 5 Dec: a
        section's loose cortex was still its own section 6, and could not be placed)."""
        old = self._old_entries()
        if not old or getattr(self, "_old_check", None) is not None:
            return
        ch = self.cmb_auto_channel.currentText() if hasattr(self, "cmb_auto_channel") else None
        pieces = self.chk_pieces.isChecked() if hasattr(self, "chk_pieces") else True
        w = self._old_check = Worker(lambda _progress: self._find_each(old, ch, pieces))
        w.finished_ok.connect(lambda found: self._old_sections_found(old, found))
        w.failed.connect(lambda msg: log.info("atlas: the saved sections could not be checked: %s", msg))
        w.finished.connect(lambda: setattr(self, "_old_check", None))
        w.start()

    def _old_sections_found(self, old: list, found: list) -> None:
        changed = [(e, f, A.sections_differ(e.sections, f)) for e, f in zip(old, found) if e in self.entries]
        self._remember_checked([e for e, _f, how in changed if not how])
        changed = [(e, f, how) for e, f, how in changed if how]
        if not changed:
            return
        if self._worker is not None and self._worker.isRunning():   # a job is running: ask when it is done
            QTimer.singleShot(2000, lambda: self._old_sections_found([e for e, _f, _h in changed],
                                                                     [f for _e, f, _h in changed]))
            return
        lines = "\n".join(f"    {e.name}: {how}" for e, _f, how in changed)
        hand = any(s.placement is not None and s.placement.source == "hand" for e, _f, _h in changed
                   for s in e.sections)
        box = QMessageBox(QMessageBox.Question, "Sections found differently now",
                          "This registration was saved by an older version. Today's version finds the "
                          f"sections differently:\n\n{lines}\n\nFind the sections again on "
                          f"{'these slides' if len(changed) > 1 else 'this slide'} and place them?\n\n"
                          "Their placements, landmarks, and Joins and Splits made by hand are discarded"
                          + (" - some of these sections were placed by hand." if hand else "."),
                          QMessageBox.NoButton, self)
        b_find = box.addButton("Find and place", QMessageBox.AcceptRole)
        b_keep = box.addButton("Keep as saved", QMessageBox.RejectRole)
        box.setDefaultButton(b_keep)
        box.exec()
        self._remember_checked([e for e, _f, _h in changed])     # asked once, either way
        if box.clickedButton() is not b_find:
            return
        for e, sections, _how in changed:
            e.sections = sections
            e.finder = A.FINDER_VERSION
        # the brain in 3D opened with the registration shows the sections as they were kept (6 Dec 2026: it
        # stayed up, a loose cortex still a section of its own): closed, and rebuilt once they are placed
        had_brain = bool(self._explorers)
        self._close_explorers()
        self.current = None
        self._refresh_slides()
        self._select_entry(self.entry)
        self._save()
        if any(e.sections for e, _f, _h in changed):
            self.place_automatically(then_explore=had_brain)

    def _turn(self, d: int) -> None:
        if any(s.placement for s in self.sections):
            if QMessageBox.question(self, "Turn the slide?", "Turning finds the sections again and discards "
                                    "their placements.") != QMessageBox.Yes:
                return
        self.slide.turn = (self.slide.turn + d) % 4
        self.settings.setValue("atlas/turn", self.slide.turn)
        self._find_sections()

    def _box_drawn(self, x0: float, y0: float, x1: float, y1: float) -> None:
        _ov, step = self._overview(self.cmb_channel.currentText())
        vh, vw = self.slide.shape
        c0, c1 = int(max(0, min(x0, x1) * step)), int(min(vw, max(x0, x1) * step))
        r0, r1 = int(max(0, min(y0, y1) * step)), int(min(vh, max(y0, y1) * step))
        if min(r1 - r0, c1 - c0) * self.slide.um_per_px < 500:
            self.status.showMessage("That box is too small for a section (under 0.5 mm)", 6000)
            return
        numbers = [s.number for s in self.sections]
        in_reading_order = [id(s) for s in A.order_sections(list(self.sections))] == [id(s) for s in self.sections]
        for s, n in zip(self.sections, numbers):                # order_sections renumbers: undo that
            s.number = n
        s = A.Section(len(self.sections) + 1, (r0, c0, r1, c1),
                      (r1 - r0) * (c1 - c0) * (self.slide.um_per_px / 1000.0) ** 2, note="drawn")
        self.sections.append(s)
        if in_reading_order:
            self.sections = A.order_sections(self.sections)
        self._refresh_slides()
        self._refresh_list()
        self._select(s)
        self._save()

    def _item_text(self, s: A.Section) -> str:
        p = s.placement
        if p is None:
            where = "not placed"
        else:
            k = A.normal_axis(p.plane)
            where = f"{('AP', 'DV', 'ML')[k]} {p.centre[k] / 1000:.2f} mm, {p.source}"
        if p is not None and p.landmarks:
            where += f", {len(p.landmarks)} landmark{'s' if len(p.landmarks) > 1 else ''}"
        if p is not None and p.mirrored:
            where += ", face down"
        if s.pieces:
            where += f", {len(s.pieces)} pieces"
        if self._to_check(s):
            where += "   - check"
        return f"{self._number(s):>3}    {where}"

    def _to_check(self, s: A.Section) -> bool:
        """A section to look at: DEPTH unsure of it (or of a piece), or read far off the series' line."""
        sec = A.real_section(s)
        return (id(sec) in self._depth_flags or "check it" in sec.note or "read unsure" in sec.note
                or "placed by its outline" in sec.note)

    def _update_summary(self) -> None:
        """Step 1's line: how many sections are placed, face down, and which to check."""
        if not hasattr(self, "lbl_summary"):
            return
        secs = [(e, x) for e in self.entries for x in e.sections if x.enabled]
        if not secs:
            self.lbl_summary.setText("")
            return
        placed = [x for _e, x in secs if x.placement is not None]
        down = sum(1 for x in placed if x.placement.mirrored)
        check = [self._number(x) for _e, x in secs if x.placement is not None and self._to_check(x)]
        if not placed:
            text = f"{len(secs)} sections on {len(self.entries)} slide{'s' if len(self.entries) > 1 else ''}, " \
                   "none placed yet."
        else:
            text = f"{len(placed)} of {len(secs)} sections placed, {down} face down."
            if check:
                shown = ", ".join(str(n) for n in check[:8]) + (", ..." if len(check) > 8 else "")
                text += f" To check: {shown} (marked in the list)."
        self.lbl_summary.setText(text)

    def _refresh_list(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for s in self.sections:
            it = QListWidgetItem(self._item_text(s))
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled) & ~Qt.ItemIsDropEnabled)
            it.setCheckState(Qt.Checked if s.enabled else Qt.Unchecked)
            it.setData(Qt.UserRole, id(s))
            note = A.real_section(s).note
            if note:
                it.setToolTip(note)
            if self._to_check(s):
                it.setForeground(QColor(255, 196, 64))
            self.list.addItem(it)
        if self.current in self.sections:
            self.list.setCurrentRow(self.sections.index(self.current))
        self.list.blockSignals(False)
        self._update_summary()

    def _section_of_item(self, it) -> Optional[A.Section]:
        key = it.data(Qt.UserRole) if it is not None else None
        return next((s for s in self.sections if id(s) == key), None)

    def _rows_moved(self, *_args) -> None:
        order = [self._section_of_item(self.list.item(i)) for i in range(self.list.count())]
        if len([s for s in order if s is not None]) != len(self.sections):
            return
        self.sections = order
        for i, s in enumerate(self.sections, 1):
            s.number = i
        QTimer.singleShot(0, self._refresh_list)
        self._draw_overview()
        self._save()

    def _reading_order(self) -> None:
        self.sections = A.order_sections(self.sections)
        self._refresh_list()
        self._draw_overview()
        self._save()

    def _order_by(self, by: str) -> None:
        """Number sections found from now on by rows or by columns, and this slide's sections so too."""
        by = by if by in ORDERS else "rows"
        self.settings.setValue("atlas/reading_order", by)
        self._reading_order()
        self.status.showMessage(f"Sections numbered by {by}: this slide now, other slides when found or "
                                "with Reading order", 8000)

    def _reverse_order(self) -> None:
        self.sections = self.sections[::-1]
        for i, s in enumerate(self.sections, 1):
            s.number = i
        self._refresh_list()
        self._draw_overview()
        self._save()

    def _item_changed(self, it) -> None:
        s = self._section_of_item(it)
        if s is not None and s.enabled != (it.checkState() == Qt.Checked):
            s.enabled = it.checkState() == Qt.Checked
            self._draw_overview()
            self._save()

    def _list_selected(self, i: int) -> None:
        if 0 <= i < len(self.sections) and self.sections[i] is not self.current:
            self._select(self.sections[i])

    def _overview_clicked(self, x: float, y: float) -> None:
        _ov, step = self._overview(self.cmb_channel.currentText())
        for s in self.sections:
            r0, c0, r1, c1 = s.box
            if c0 <= x * step <= c1 and r0 <= y * step <= r1:
                self._select(s)
                return

    def _step(self, d: int) -> None:
        """The next or previous section of the whole series, across slides."""
        if self.current not in self.sections:
            return
        flat = [(e, s) for e in self.entries for s in e.sections]
        i = next(k for k, (e, s) in enumerate(flat) if s is self.current)
        e, s = flat[(i + d) % len(flat)]
        if e is self.entry:
            self._select(s)
        else:
            self._select_entry(e, s)

    def _select(self, s: A.Section) -> None:
        self.current = s
        self.list.blockSignals(True)
        self.list.setCurrentRow(self.sections.index(s))
        self.list.blockSignals(False)
        self._show_placement()
        self._show_section()
        self._draw_overview()
        self._read_ahead()

    # ================================================================ the placement

    def _suggested(self, s: A.Section) -> A.Placement:
        """What an unplaced section's controls start from: the placement of the nearest placed section in the
        series (without landmarks), or the middle of the atlas."""
        n = self._number(s)
        placed = [it for it in A.series_items(self.entries, enabled_only=False)
                  if it.section.placement is not None and A.real_section(it.section) is not s]
        if placed:
            near = min(placed, key=lambda it: abs(it.number - n))
            d = near.section.placement.to_dict()
            d["landmarks"], d["source"] = [], "hand"
            return A.Placement.from_dict(d)
        if self.atlas is not None:
            e = self.atlas.extent_um
            return A.Placement(float(e[0] / 2), float(e[1] / 2), float(e[2] / 2), source="hand", plane=self.plane)
        return A.Placement(6600.0, 4000.0, 5700.0, source="hand", plane=self.plane)

    def _show_placement(self) -> None:
        s = self.current
        if s is None:
            return
        p = s.placement or self._suggested(s)
        widgets = self._place_widgets + (self.chk_mirror, self.sl_pos)
        for w in widgets:
            w.blockSignals(True)
        self.sp_ap.setValue(p.ap_um)
        self.sp_dv.setValue(p.dv_um)
        self.sp_ml.setValue(p.ml_um)
        self.sl_pos.setValue(int(round(p.centre[A.normal_axis(self.plane)])))
        self.sp_tdv.setValue(p.tilt_dv_deg)
        self.sp_tml.setValue(p.tilt_ml_deg)
        self.sp_rot.setValue(p.rotation_deg)
        self.sp_sx.setValue(100.0 * p.scale_x)
        self.sp_sy.setValue(100.0 * p.scale_y)
        self.chk_mirror.setChecked(p.mirrored)
        for w in widgets:
            w.blockSignals(False)
        self._section_label()

    def _section_label(self) -> None:
        s = self.current
        r0, c0, r1, c1 = self._view_of(s)[1].box
        mm = self.slide.um_per_px / 1000.0
        state = "not placed yet: place it automatically, or set its place here" if s.placement is None else \
            f"placed by {s.placement.source}"
        where = f" (slide {self.entries.index(self.entry) + 1}, its {s.number})" if len(self.entries) > 1 else ""
        flag = self._depth_flags.get(id(s))
        note = ""
        if flag is not None and s.placement is not None:
            note = (f". DEPTH read it at AP {flag.own_ap_um / 1000:.2f} mm, far from where the rest of the series puts "
                    "it - check it; 'DEPTH's other reading' switches between the two")
        self.lbl_section.setText(f"Section {self._number(s)}{where}, {(c1 - c0) * mm:.1f} x {(r1 - r0) * mm:.1f} mm"
                                 f" - {state}{note}")
        self.b_other.setVisible(flag is not None and s.placement is not None)

    def _pos_slider(self, v: int) -> None:
        self._normal_spin().setValue(float(v))

    def _placement_edited(self, *_args) -> None:
        s = self.current
        if s is None:
            return
        if s.placement is None:
            s.placement = self._suggested(s)
        p = s.placement
        p.ap_um = self.sp_ap.value()
        p.dv_um = self.sp_dv.value()
        p.ml_um = self.sp_ml.value()
        p.tilt_dv_deg = self.sp_tdv.value()
        p.tilt_ml_deg = self.sp_tml.value()
        p.rotation_deg = self.sp_rot.value()
        p.scale_x = self.sp_sx.value() / 100.0
        p.scale_y = self.sp_sy.value() / 100.0
        p.plane = self.plane
        p.source = "hand"
        self.sl_pos.blockSignals(True)
        self.sl_pos.setValue(int(round(p.centre[A.normal_axis(self.plane)])))
        self.sl_pos.blockSignals(False)
        self._section_label()
        self._redraw_timer.start(100)
        self._changed()

    def _mirror_toggled(self, checked: bool) -> None:
        """Mounted face down, or not: the section turned over - its sides swapped across the atlas's midline,
        so that the atlas fits it as before but its left is now the animal's right (Placement.swapped_sides)."""
        s = self.current
        if s is None:
            return
        if s.placement is None:
            s.placement = self._suggested(s)
        p = s.placement
        if p.mirrored != checked:
            if self.atlas is not None:
                s.placement = p.swapped_sides(self.atlas.midline_ml_um)
            else:
                p.mirrored = checked
            s.placement.source = "hand"
        self._show_placement()
        self._refresh_list()
        self._redraw_timer.start(100)
        self._changed()

    def _tilts_to_all(self) -> None:
        p = self.current.placement if self.current else None
        if p is None:
            return
        n = 0
        for it in A.series_items(self.entries, enabled_only=False):
            q = it.section.placement
            if q is not None and A.real_section(it.section) is not self.current:
                q.tilt_dv_deg, q.tilt_ml_deg = p.tilt_dv_deg, p.tilt_ml_deg
                q.scale_x, q.scale_y = p.scale_x, p.scale_y
                n += 1
        self._changed()
        self.status.showMessage(f"tilts, width and height copied to {n} sections", 6000)

    # ================================================================ landmarks

    def _half(self) -> tuple:
        r0, c0, r1, c1 = self._view_of(self.current)[1].box
        return ((c1 - c0) * self.slide.um_per_px / 2.0, (r1 - r0) * self.slide.um_per_px / 2.0)

    def _px_to_um(self, x: float, y: float) -> tuple:
        """Section view pixels -> section micrometers from the box's center."""
        hx, hy = self._half()
        upx = self._sec_cache[2]
        return (x * upx - hx, y * upx - hy)

    def _um_to_px(self, x: float, y: float) -> tuple:
        hx, hy = self._half()
        upx = self._sec_cache[2]
        return ((x + hx) / upx, (y + hy) / upx)

    def _landmark_near(self, x: float, y: float) -> Optional[int]:
        p = self.current.placement if self.current else None
        if p is None or not p.landmarks or self._sec_cache is None:
            return None
        d = [math.hypot(*np.subtract(self._um_to_px(lm[0], lm[1]), (x, y))) for lm in p.landmarks]
        i = int(np.argmin(d))
        return i if d[i] * self.view.scale_factor() <= GRAB_PX else None

    def _landmark_mode(self, on: bool) -> None:
        self.view.set_landmark_mode(on)
        if on and (self.current is None or self.current.placement is None):
            self.status.showMessage("Place the section first: landmarks correct a placement", 6000)

    def _dragged(self, px: float, py: float, qx: float, qy: float) -> None:
        s = self.current
        if s is None or s.placement is None or self._sec_cache is None:
            return
        pl = s.placement
        grab = self._landmark_near(px, py)
        q = self._px_to_um(qx, qy)
        if grab is not None:                                    # moving a landmark: same content, new place
            pl.landmarks[grab][0:2] = [float(q[0]), float(q[1])]
        else:
            if math.hypot(qx - px, qy - py) * self.view.scale_factor() < 3:
                return                                          # a click, not a drag
            # The atlas content now drawn at the press comes from W(press): pin it to the release point.
            src = pl.warp(np.array([self._px_to_um(px, py)]), self._half())[0]
            lm = [float(q[0]), float(q[1]), float(src[0]), float(src[1])]
            near = self._landmark_near(qx, qy)
            if near is not None:
                pl.landmarks[near] = lm                         # dropped onto a landmark: replace it
            else:
                pl.landmarks.append(lm)
        pl.source = "hand"
        self._section_label()
        self._redraw_section()
        self._changed()

    def _remove_landmark(self, x: float, y: float) -> None:
        if self._reading is not None:                           # the section not drawn yet
            return
        i = self._landmark_near(x, y)
        if i is not None:
            self.current.placement.landmarks.pop(i)
            self._redraw_section()
            self._changed()

    def _snap(self, all_sections: bool) -> None:
        """Snap to tissue (atlas.snap_to_tissue): this section, or every placed one (on the window's worker)."""
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        if all_sections:
            use = self.items(placed_only=True)
        else:
            use = [it for it in self.items(placed_only=True)
                   if self.current is not None and A.real_section(it.section) is A.real_section(self.current)]
        if not use:
            QMessageBox.information(self, "Snap to tissue", "Place the section first.")
            return
        hand = [it.number for it in use if it.section.placement.landmarks and it.section.placement.source == "hand"]
        if all_sections and hand and QMessageBox.question(
                self, "Snap all sections", f"Replace the landmarks set by hand on {spans(hand)}?") != QMessageBox.Yes:
            return
        atlas, ch = self.atlas, self.cmb_auto_channel.currentText()
        # the series' spacing from all its placed sections (a torn piece's atlas tried a section or two either side)
        spacing = A._snap_spacing(self.items(placed_only=True))
        dlg = ProgressDialog("Snapping the outlines to the tissue...", "", 0, len(use), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setCancelButton(None)

        def work(progress):                                     # several at once, in the fit's processes
            return list(zip(use, A.snap_all(use, atlas, ch, progress=progress, spacing_um=spacing)))

        def done(results):
            dlg.close()
            for it, rep in results:
                if rep.get("snapped"):
                    it.section.placement.source = "snapped"
            self._placements_changed()
            snapped = [it.number for it, r in results if r.get("snapped")]
            if len(results) == 1:
                it, r = results[0]
                msg = (f"Section {it.number} snapped: {r.get('points')} outline points"
                       + (f", the hemispheres' gap at {r.get('gap_points')}" if r.get("gap_points") else "")
                       + (f", a torn piece fitted by itself ({r.get('piece_um')} um, {r.get('piece_deg'):.0f} deg "
                          "from where it belongs)" if r.get("piece") else "")
                       + f" (fit {r['dice_before']:.3f} -> {r['dice_after']:.3f})") if r.get("snapped") \
                    else f"Section {it.number} not snapped: {r.get('why')}"
                self.status.showMessage(msg, 12000)
            else:
                self.status.showMessage(f"{len(snapped)} of {len(results)} sections snapped", 12000)
                why: dict = {}
                for it, r in results:
                    if not r.get("snapped"):
                        why.setdefault(_why_short(r.get("why")), []).append(it.number)
                if why:
                    self._tell("Snap to tissue", f"{len(snapped)} of {len(results)} snapped. Left as placed:\n"
                               + "\n".join(f"{spans(ns)} - {w}" for w, ns in why.items()), False)
        self._run(work, done, dlg, lambda msg: (dlg.close(), QMessageBox.warning(self, "Snap to tissue", msg)))

    def _clear_landmarks(self) -> None:
        if self.current is not None and self.current.placement is not None and self.current.placement.landmarks:
            self.current.placement.landmarks.clear()
            self.current.placement.divide, self.current.placement.gap, self.current.placement.pieces = [], [], []
            self.current.placement.divide_left = 0
            self._redraw_section()
            self._changed()

    # ================================================================ picking a region out

    def _clicked(self, x: float, y: float) -> None:
        """A click picks out the region under it (and names it); a click on it again, or outside the brain,
        lets it go."""
        if self._labels is None or self.atlas is None:
            return
        r, c = int(y), int(x)
        sid = int(self._labels[r, c]) if 0 <= r < self._labels.shape[0] and 0 <= c < self._labels.shape[1] else 0
        self._selected = None if (sid == 0 or sid == self._selected) else sid
        self._redraw_section()

    def _selected_text(self) -> str:
        sid = self._selected
        if sid is None or self.atlas is None or self._labels is None:
            return " "
        upx = self._sec_cache[2]
        here = self._labels == sid
        area = float(here.sum()) * (upx / 1000.0) ** 2
        side = ""
        if here.any() and self.current.placement is not None:
            rr, cc = np.nonzero(here)
            pt = self.current.placement.atlas_points(np.array([self._px_to_um(cc.mean() + 0.5, rr.mean() + 0.5)]),
                                                     self._half())[0]
            side = "  (left)" if pt[2] >= self.atlas.midline_ml_um else "  (right)"
        return (f"Picked out: {self.atlas.shown(sid)}  -  {self.atlas.name_of(sid)}{side}      "
                f"{area:.3f} mm² in this section")

    def _update_names(self) -> None:
        if self.chk_names.isChecked() and self._labels is not None:
            self.names.show(self._labels, self.atlas)
        else:
            self.names.clear()

    # ================================================================ drawing

    def _overviews_ahead(self) -> None:
        """Every slide's overview in each channel made now, on a thread, where not kept yet: a slide's first
        showing read its whole files on the window's thread (12-40 s a slide off a hard disk, 2026-12-07)."""
        todo = [(e.slide, ch) for e in self.entries for ch in e.slide.channels]

        def run():
            for slide, ch in todo:
                try:
                    self._overview(ch, slide)
                except Exception as exc:                        # noqa: BLE001 - made when shown, then
                    log.debug("atlas: overview ahead: %s", exc)
        threading.Thread(target=run, name="atlas-overviews", daemon=True).start()

    def _draw_overview(self) -> None:
        ch = self.cmb_channel.currentText()
        slide = self.slide
        key = (id(slide), ch, slide.turn, _ux(slide))
        if key not in self._ov_cache:                           # read on a thread; drawn when in
            if key not in self._ov_reading:
                self._ov_reading.add(key)

                def run():
                    try:
                        self._overview(ch, slide)
                    except Exception as exc:                    # noqa: BLE001 - tried again when next drawn
                        log.warning("atlas: the slide's overview: %s", exc)
                        return
                    finally:
                        self._ov_reading.discard(key)
                    try:
                        self._overview_read.emit(key)
                    except RuntimeError:                                # the window closed meanwhile
                        pass
                threading.Thread(target=run, name="atlas-overview", daemon=True).start()
            self._ov_picture = None
            self.overview.setText("Reading the slide...")
            return
        ov, step = self._overview(ch)
        key = (id(ov), ch)
        if getattr(self, "_ov_picture", None) is None or self._ov_picture[0] != key:
            rgb = self._ov_rgb.get(key)                         # made ahead (_read_ahead), or for an earlier look
            if rgb is None:
                rgb = self._ov_rgb[key] = np.repeat(A.to_uint8(ov)[..., None], 3, -1)
            self._ov_picture = (key, _qimage(rgb))
        img = self._ov_picture[1].copy()
        p = QPainter(img)
        f = QFont()
        f.setPixelSize(max(16, img.height() // 28))
        f.setBold(True)
        p.setFont(f)
        for s in self.sections:
            r0, c0, r1, c1 = (v / step for v in s.box)
            if s is self.current:
                col, width = QColor(255, 200, 0), 4
            elif s.enabled:
                col, width = (QColor(90, 200, 255) if s.placement else QColor(170, 170, 190)), 2
            else:
                col, width = QColor(110, 110, 110), 1
            p.setPen(QPen(col, width, Qt.SolidLine if s.enabled else Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(int(c0), int(r0), int(c1 - c0), int(r1 - r0))
            if s.pieces:                                        # each piece, thinly, within the section's box
                p.setPen(QPen(col, 1, Qt.DotLine))
                for pc in s.pieces:
                    q0, d0, q1, d1 = (v / step for v in pc.box)
                    p.drawRect(int(d0), int(q0), int(d1 - d0), int(q1 - q0))
            p.drawText(int(c0) + 6, int(r0) + f.pixelSize() + 4, str(self._number(s)))
        p.end()
        self.overview.setPixmap(QPixmap.fromImage(img))
        self._fit_overview_height()

    def _fit_overview_height(self) -> None:
        """The overview no taller than its slide needs at its width: the room left to the sections' list (a wide
        slide's overview filled a band of a tall box, 2026-10-18)."""
        pic = getattr(self, "_ov_picture", None)
        if pic is None or pic[1].width() <= 0:
            return
        need = int(self.overview.width() * pic[1].height() / pic[1].width()) + 8
        self.overview.setMaximumHeight(max(120, need))

    def resizeEvent(self, event) -> None:                        # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._fit_overview_height()

    @staticmethod
    def _grey_of(slide: A.Slide, section: A.Section, ch: str, um: float) -> tuple:
        """A section's image as the view shows it: (key, gray uint8, um per pixel, its (black, white))."""
        img, upx = A.section_image(*A.section_view(slide, section), ch, um, margin_um=0.0)
        pos = img[img > 0]
        pos = pos[::max(1, pos.size // 250_000)]                           # a sample does for the contrast
        lo, hi = np.percentile(pos, [1.0, 99.7]) if pos.size else (0.0, 1.0)
        return (id(section), section.box, ch, um, _ux(slide)), _scale(img, lo, hi), upx, (lo, hi)

    def _section_grey(self) -> tuple:
        ch = self.cmb_channel.currentText()
        um = float(self.cmb_detail.currentData())
        key = (id(self.current), self.current.box, ch, um, _ux(self.slide))
        if self._sec_cache is None or self._sec_cache[0] != key:
            ahead = self._grey_cache.pop(key, None)
            self._sec_cache = ahead if ahead is not None else self._grey_of(self.slide, self.current, ch, um)
        return self._sec_cache[1], self._sec_cache[2]

    def _read_ahead(self) -> None:
        """Read ahead on a thread of their own, while you look: the sections either side of the one shown (in the
        series) - their part of the slide off disk, and the atlas's labels under them worked out (0.2-0.4 s a
        section bent by landmarks, a snapped one) - so that stepping to them shows them at once; then the shown
        section in its other channels, so that switching channel does too."""
        flat = [(e, s) for e in self.entries for s in e.sections]
        here = next((k for k, (_e, s) in enumerate(flat) if s is self.current), None)
        if here is None:
            return
        ch, um = self.cmb_channel.currentText(), float(self.cmb_detail.currentData())
        atlas = self.atlas
        near = [(flat[k][0].slide, flat[k][1]) for k in (here + 1, here - 1) if 0 <= k < len(flat)]
        others = [(self.slide, self.current, c) for c in self.slide.channels if c != ch
                  and (id(self.current), self.current.box, c, um, _ux(self.slide)) not in self._grey_cache]
        if len(self._grey_cache) > 12:
            self._grey_cache.clear()
        if len(self._lab_ahead) > 6:
            self._lab_ahead.clear()

        cells_too = self.chk_show_cells.isChecked() if hasattr(self, "chk_show_cells") else False
        cell_params = ((self.cmb_cell_channel.currentText(), self._finder(), self._pos_channels(),
                        self._pos_measure())
                       if cells_too and self._finder()[0] != "cellpose" else None)   # Cellpose: none ahead

        def run():
            for slide, s in near:                               # Next and Previous first
                try:
                    key = (id(s), s.box, ch, um, _ux(slide))
                    got = self._grey_cache.get(key)
                    if got is None:
                        got = self._grey_of(slide, s, ch, um)
                        self._grey_cache[got[0]] = got
                    if atlas is not None and s.placement is not None:
                        lkey = (id(s), s.box, got[2], id(atlas), s.placement.signature())
                        if lkey not in self._lab_ahead:
                            self._lab_ahead[lkey] = A.section_labels(*A.section_view(slide, s), atlas, got[2])[0]
                except Exception as exc:  # noqa: BLE001 - only a head start
                    log.debug("reading ahead: %s", exc)
            if cell_params is not None:                         # their cells too, when cells are shown
                for slide, s in near:
                    try:
                        self._cells_ahead(slide, s, cell_params)
                    except Exception as exc:  # noqa: BLE001
                        log.debug("reading cells ahead: %s", exc)
            for slide, s, c in others:                          # then this section's other channels, and the
                try:                                            # slide's overview in them
                    got = self._grey_of(slide, s, c, um)
                    self._grey_cache[got[0]] = got
                    ov, _st = self._overview(c, slide)
                    if (id(ov), c) not in self._ov_rgb:
                        if len(self._ov_rgb) > 8:
                            self._ov_rgb.clear()
                        self._ov_rgb[(id(ov), c)] = np.repeat(A.to_uint8(ov)[..., None], 3, -1)
                except Exception as exc:  # noqa: BLE001
                    log.debug("reading ahead: %s", exc)
        threading.Thread(target=run, name="atlas-read-ahead", daemon=True).start()

    def _finder(self) -> tuple:
        """How cells are found: (method, threshold, nucleus diameter in µm); with Cellpose, ("cellpose", what it
        finds - "nuclei" or "cells" -, their diameter in µm)."""
        method = self.cmb_cell_method.currentData() or "nuclei"
        if method == "cellpose":
            return (method, self.cmb_cp_what.currentData() or "nuclei", self.sp_nuc_um.value())
        return (method, self.sp_cell_k.value(), self.sp_nuc_um.value())

    def _find(self, img, fk) -> np.ndarray:
        method, k, d = fk
        if method == "cellpose":
            from . import cellposefinder  # noqa: PLC0415
            return cellposefinder.find(img, self.slide.um_per_px, k, d)
        if method == "spots":
            return A.detect_cells(img, k)
        return A.detect_nuclei(img, self.slide.um_per_px, d, k)

    def _cp_refresh(self) -> None:
        """The Cellpose controls: shown with Cellpose chosen; the install button while it is not installed."""
        from . import cellposefinder as CP  # noqa: PLC0415
        cp = (self.cmb_cell_method.currentData() or "nuclei") == "cellpose"
        have = CP.installed_version() is not None if cp else False
        self.cmb_cp_what.setVisible(cp)
        self.sp_cell_k.setVisible(not cp)
        at = self.cmb_pos_measure.findData("mask")              # 'Cell mask': with Cellpose's cells, and then first
        if cp != (at >= 0):
            self.cmb_pos_measure.blockSignals(True)
            if cp:
                self.cmb_pos_measure.insertItem(0, "Cell mask", "mask")
                self.cmb_pos_measure.setCurrentIndex(0)
            else:
                self.cmb_pos_measure.removeItem(at)
                self.cmb_pos_measure.setCurrentIndex(self.cmb_pos_measure.findData("body"))
            self.cmb_pos_measure.blockSignals(False)
            self.sp_pos_k.setSuffix(" x dim tissue" if (self.cmb_pos_measure.currentData() or "body") != "spot"
                                    else " x noise")
            self._pos_local_enable()
        self.b_cp_install.setVisible(cp and not have)
        if cp:
            self.status.showMessage(CP.describe() + ("" if have else ": 'Install Cellpose...' beside the list"), 10000)

    def _cp_what_changed(self) -> None:
        from . import cellposefinder as CP  # noqa: PLC0415
        self.sp_nuc_um.blockSignals(True)
        self.sp_nuc_um.setValue(CP.DEFAULT_UM[self.cmb_cp_what.currentData() or "nuclei"])
        self.sp_nuc_um.blockSignals(False)
        self._cells_changed()

    def _cp_install(self) -> None:
        from . import cellposeinstall  # noqa: PLC0415
        cellposeinstall.offer(self)
        self._cp_refresh()
        self._cells_changed()

    def _cellpose_cells(self, s, kc, ks) -> None:
        """The current section's cells by Cellpose, off the window's thread (seconds with a GPU, minutes without):
        the section is drawn without cells meanwhile, and again when they are found."""
        from . import cellposefinder as CP  # noqa: PLC0415
        jobs = getattr(self, "_cp_jobs", None)
        if jobs is None:
            jobs = self._cp_jobs = {}
        if kc in jobs:
            return
        if CP.installed_version() is None:
            self.status.showMessage("Cellpose is not installed: 'Install Cellpose...' beside the list", 10000)
            return
        slide = self.slide
        params = (self.cmb_cell_channel.currentText(), self._finder(), self._pos_channels(), self._pos_measure())
        want_sig = bool(params[2])
        number = self._number(s)
        w = Worker(lambda _progress: self._work_cells(slide, s, True, want_sig, None, params))

        def done(got) -> None:
            _CP_ALIVE.discard(w)
            try:
                jobs.pop(kc, None)
                rc, sig, loc = got
                mem = self._cell_mem
                mem[kc] = rc
                if want_sig:
                    mem[ks] = sig
                    mem[ks + ("local",)] = loc
                else:
                    mem.pop(ks, None)
                self.status.showMessage(f"Cellpose: {len(rc)} cells in section {number}'s box", 10000)
                if self.current is s and self.chk_show_cells.isChecked():
                    self._redraw_section()
            except RuntimeError:                                # the window closed meanwhile
                pass

        def failed(msg: str) -> None:
            _CP_ALIVE.discard(w)
            try:
                jobs.pop(kc, None)
                self.status.showMessage(f"Cellpose could not find the cells: {msg}", 15000)
            except RuntimeError:
                pass

        w.finished_ok.connect(done)
        w.failed.connect(failed)
        jobs[kc] = w
        _CP_ALIVE.add(w)                                        # outlives the window: Cellpose cannot be stopped
        self.status.showMessage(f"Cellpose is finding the cells of section {number} (seconds with a GPU, "
                                "minutes without; kept afterwards)...")
        w.start()

    def _cell_method_changed(self) -> None:
        self._cp_refresh()
        if (self.cmb_cell_method.currentData() or "nuclei") == "cellpose":
            self.sp_nuc_um.setEnabled(True)
            self._cp_was = True
            self._cp_what_changed()
            return
        nuclei = (self.cmb_cell_method.currentData() or "nuclei") == "nuclei"
        self.sp_nuc_um.setEnabled(nuclei)
        if getattr(self, "_cp_was", False):                     # back from Cellpose's size (a cell body's, perhaps)
            self._cp_was = False
            self.sp_nuc_um.blockSignals(True)
            self.sp_nuc_um.setValue(8.0)
            self.sp_nuc_um.blockSignals(False)
        self.sp_cell_k.blockSignals(True)
        self.sp_cell_k.setSuffix(" x texture" if nuclei else " x noise")
        self.sp_cell_k.setValue(4.0)
        self.sp_cell_k.blockSignals(False)
        self._cells_changed()

    def _pos_measure_changed(self) -> None:
        body = (self.cmb_pos_measure.currentData() or "body") != "spot"
        self.sp_pos_k.setSuffix(" x dim tissue" if body else " x noise")
        self._pos_local_enable()
        self._cells_changed()

    def _pos_local_enable(self) -> None:
        """'brighter than surroundings': offered with the cell-body measure where cell bodies are resolved (pixels of
        A.LOCAL_MAX_UM_PX or finer)."""
        body = (self.cmb_pos_measure.currentData() or "body") != "spot"
        if getattr(self, "entry", None) is None:              # no slide yet (_select_entry asks again)
            return
        fine = self.slide.um_per_px <= A.LOCAL_MAX_UM_PX
        self.chk_pos_local.setEnabled(body and fine)
        self.chk_pos_local.setToolTip(
            "A positive cell's body must also be at least as bright as the tissue 9-18 µm round it - so\n"
            "an unlabeled cell among labeled ones is negative." + (
                "" if fine else "\n\nNot at this scan's pixels (%.2f µm, 4x): each pixel holds the whole section's "
                "depth,\nso other cells' bodies fill the surroundings; against 20x the calls agreed on\n"
                "only 63-69 %% of the same cells. Here 'positive' means: in labeled tissue." % self.slide.um_per_px))

    def _threshold_dragged(self, k: float) -> None:
        """The histogram's line dragged: the threshold set by hand, the data's off."""
        self.chk_pos_auto.blockSignals(True)
        self.chk_pos_auto.setChecked(False)
        self.chk_pos_auto.blockSignals(False)
        if self.sp_pos_k.value() != k:
            self.sp_pos_k.setValue(k)
        else:
            self._cells_changed()

    def _thresholds(self) -> dict:
        """Each 'Positive in' channel's threshold for the current section: {channel: (threshold, from the data)} -
        the data's (A.auto_threshold) where asked and the cells part in two, else the box's."""
        manual = self.sp_pos_k.value()
        sig = self._signals()
        if not self.chk_pos_auto.isChecked():
            return {ch: (manual, False) for ch in sig}
        _kc, ks = self._cell_keys(self.current)
        mem = self._cell_mem
        key = ks + ("auto",)
        if key not in mem:
            mem[key] = {ch: A.auto_threshold(v) for ch, v in sig.items()}
        return {ch: ((t, True) if sep else (manual, False)) for ch, (t, sep) in mem[key].items()}

    def _cell_keys(self, s) -> tuple:
        ch, k = self.cmb_cell_channel.currentText(), self._finder()
        u = _ux(self.slide)
        return (id(s), s.box, ch, k, u), (id(s), s.box, ch, k, u, self._pos_channels(), self._pos_measure())

    def _pos_measure(self) -> tuple:
        """How a marker is measured at each cell: ("body", diameter, against the surroundings too) or ("spot", 0,
        False)."""
        m = self.cmb_pos_measure.currentData() or "body"
        local = (m != "spot" and self.chk_pos_local.isChecked() and self.chk_pos_local.isEnabled())
        return (m, 12.0 if m != "spot" else 0.0, local)

    def _work_cells(self, slide, s, need_cells: bool, need_sig: bool, rc=None, params=None) -> tuple:
        """A section's cells and/or their signals in the 'Positive in' channels: every channel needed read in one
        pass (a section in pieces: where each pixel comes from worked out once for all of them). Any thread, with
        `params` (cell channel, threshold, positive channels) read on the window's."""
        ch, k, pos, meas = params if params is not None else (self.cmb_cell_channel.currentText(), self._finder(),
                                                               self._pos_channels(), self._pos_measure())
        vs, vsec = self._view_of(s, slide)
        r0, c0, r1, c1 = vsec.box
        body = meas[0] != "spot"                               # "body", or "mask" (Cellpose's cells' own masks)
        want = ([ch] if need_cells or (need_sig and body) else []) + (list(pos) if need_sig else [])
        um = slide.um_per_px

        def mmap(c):
            return A.body_map(imgs[c], um, imgs.get(ch), meas[1]) if body else A.signal_map(imgs[c])
        if hasattr(vs, "crop_many") and len(want) > 1:
            imgs = vs.crop_many(want, r0, r1, c0, c1, 1)
        else:
            imgs = {c: vs.crop(c, r0, r1, c0, c1, 1) for c in want}
        sig = None
        if need_cells and need_sig and pos:
            # the markers' maps while the cells are found (A.signal_map / body_map), looked up at the cells after
            from concurrent.futures import ThreadPoolExecutor   # noqa: PLC0415
            with ThreadPoolExecutor(1 + len(pos), thread_name_prefix="cells-and-markers") as pool:
                f_rc = pool.submit(self._find, imgs[ch], k)
                f_maps = {c: pool.submit(mmap, c) for c in pos}
                rc = f_rc.result()
                maps = {c: f.result() for c, f in f_maps.items()}
        else:
            if need_cells:
                rc = self._find(imgs[ch], k)
            maps = {c: mmap(c) for c in pos} if need_sig and len(rc) else {}
        loc = None
        lab = None
        if k[0] == "cellpose" and ch in imgs:                   # Cellpose's cells: where their masks are kept
            from . import cellposefinder as CP  # noqa: PLC0415
            key = CP.key_of(imgs[ch], um, k[1], k[2])
            self._cp_keys[(id(s), s.box, ch, k, _ux(slide))] = key
            if need_sig and meas[0] == "mask" and len(rc):
                lab = CP.masks(key)
        if need_sig:
            inside = {c: (A.mask_means(imgs[c], lab, len(rc))[0] if lab is not None else None) for c in pos}
            sig = ({c: (A.mask_signals(inside[c], maps[c]) if lab is not None else A.signals_at(maps[c], rc)[0])
                    for c in pos} if len(rc) else {c: np.zeros(0) for c in pos})
            if body and meas[2]:                                # the body against the tissue round it
                loc = ({c: A.local_contrast(imgs[c], rc, um, maps[c][2], inside[c]) for c in pos} if len(rc)
                       else {c: np.zeros(0) for c in pos})
        return rc, sig, loc

    def _cells_ahead(self, slide, s, params) -> None:
        """Read ahead (_read_ahead's thread): a neighboring section's cells and signals, kept for when it is shown.
        `params`: (cell channel, finder, positive channels, measure), read on the window's thread."""
        ch, k, pos, meas = params
        u = _ux(slide)
        kc, ks = (id(s), s.box, ch, k, u), (id(s), s.box, ch, k, u, pos, meas)
        mem = self._cell_mem
        need_cells, need_sig = kc not in mem, bool(pos) and ks not in mem
        if not (need_cells or need_sig):
            return
        rc, sig, loc = self._work_cells(slide, s, need_cells, need_sig, None if need_cells else mem[kc], params)
        if need_cells:
            mem[kc] = rc
        if need_sig:
            mem[ks] = sig
            mem[ks + ("local",)] = loc

    @property
    def _cp_keys(self) -> dict:
        """Where each section's Cellpose masks are kept (cellposefinder.key_of), by its cells' key."""
        m = getattr(self, "_cp_keys_", None)
        if m is None:
            m = self._cp_keys_ = {}
        if len(m) > 200:
            m.clear()
        return m

    def _cell_masks(self) -> Optional[np.ndarray]:
        """The current section's cells' masks, where Cellpose found them (a label image over the section's box,
        cell i of _cells() labeled i + 1); else None."""
        kc, _ks = self._cell_keys(self.current)
        if kc[3][0] != "cellpose" or kc not in self._cell_mem:
            return None
        key = self._cp_keys.get(kc)
        if not key:
            return None
        from . import cellposefinder as CP  # noqa: PLC0415
        return CP.masks(key)

    @property
    def _cell_mem(self) -> dict:
        """Cells (and their signals) of the sections shown and read ahead, a few of them."""
        m = getattr(self, "_cell_mem_", None)
        if m is None:
            m = self._cell_mem_ = {}
        if len(m) > 12:
            m.clear()
        return m

    def _cells(self) -> np.ndarray:
        """The cells the detector finds in the current section: (N, 2) full-resolution positions in its box."""
        s = self.current
        kc, ks = self._cell_keys(s)
        mem = self._cell_mem
        if kc not in mem and kc[3][0] == "cellpose":           # found off this thread; none shown meanwhile
            self._cellpose_cells(s, kc, ks)
            return np.zeros((0, 2))
        if kc not in mem:
            want_sig = bool(self._pos_channels()) and ks not in mem
            rc, sig, loc = self._work_cells(self.slide, s, True, want_sig)   # its markers read in the same pass
            mem[kc] = rc
            if want_sig:
                mem[ks] = sig
                mem[ks + ("local",)] = loc
            vs, vsec = self._view_of(s)
            r0, c0, r1, c1 = vsec.box
            area = (r1 - r0) * (c1 - c0) * (self.slide.um_per_px / 1000.0) ** 2
            m_, k_, d_ = kc[3]
            how = f"nuclei {d_:g} µm, {k_:g} x texture" if m_ == "nuclei" else f"spots, {k_:g} x noise"
            self.status.showMessage(f"{len(rc)} cells in section {self._number(s)}'s box ({kc[2]}, {how}; "
                                    f"{len(rc) / max(area, 1e-9):.0f} per mm2) - zoom in to see each one", 10000)
        return mem[kc]

    def _signals(self) -> dict:
        """Each of the current section's cells' signal (x noise) in each 'Positive in' channel - kept apart from the
        threshold, so moving it redraws at once."""
        cells = self._cells()
        s = self.current
        _kc, ks = self._cell_keys(s)
        mem = self._cell_mem
        if ks not in mem:
            _rc, mem[ks], mem[ks + ("local",)] = self._work_cells(self.slide, s, False, True, cells)
        return mem[ks]

    def _locals(self) -> Optional[dict]:
        """Each 'Positive in' channel's cells' bodies against the tissue round them (A.local_contrast), where that
        test is on; else None."""
        self._signals()
        _kc, ks = self._cell_keys(self.current)
        return self._cell_mem.get(ks + ("local",))

    def _positive_in(self) -> dict:
        """Each 'Positive in' channel's calls for the current section's cells: the threshold's, with those corrected
        by eye (Section.cell_calls) put in."""
        cells, s, thr, loc = self._cells(), self.current, self._thresholds(), self._locals()
        lm = A.MeasureOptions.local_min
        return {ch: A.apply_cell_calls(cells, (v >= thr[ch][0]) & ((loc[ch] >= lm) if loc else True), s.cell_calls, ch)
                for ch, v in self._signals().items()}

    def _positive(self) -> np.ndarray:
        """Which of the current section's cells (_cells) are positive in every 'Positive in' channel (all False with
        none ticked)."""
        cells = self._cells()
        chans = self._pos_channels()
        if not chans or not len(cells):
            return np.zeros(len(cells), bool)
        yes = np.logical_and.reduce(list(self._positive_in().values()))
        msg = (f"{int(yes.sum())} of {len(cells)} cells positive in {' and '.join(chans)} "
               f"({100.0 * yes.sum() / len(cells):.0f} %)")
        if getattr(self, "_pos_msg", None) != msg:
            self._pos_msg = msg
            self.status.showMessage(msg, 10000)
        return yes

    def _update_histogram(self) -> None:
        chans = self._pos_channels()
        if not chans or self.current is None:
            self.hist.set_data({}, {}, self.sp_pos_k.value(), "tick a 'Positive in' channel")
            return
        if not self.chk_show_cells.isChecked():
            self.hist.set_data({}, {}, self.sp_pos_k.value(), "tick 'show' (Cells in) to see each cell's signal")
            return
        sig = self._signals()
        yes = self._positive()
        n = len(yes)
        txt = (f"section {self._number(self.current)}: {int(yes.sum())} of {n} positive "
               f"({100.0 * yes.sum() / max(n, 1):.0f} %)")
        lines = None
        if self.chk_pos_auto.isChecked():
            lines = self._thresholds()
            one = [ch for ch, (_t, sep) in lines.items() if not sep]
            txt += "  - " + ", ".join(f"{ch} {t:.1g}x" if t < 10 else f"{ch} {t:.0f}x"
                                       for ch, (t, sep) in lines.items() if sep)
            if one:
                txt += (("; " if len(one) < len(lines) else "") +
                        f"{', '.join(one)}: one group, no positives to tell apart ({self.sp_pos_k.value():g}x used)")
        self.hist.set_data(sig, self.colours(), self.sp_pos_k.value(), txt, lines)

    def _sel_ids(self):
        return {self._selected} if self._selected is not None else None

    def _update_detail(self) -> None:
        """Zoomed in, the part of the section on screen at full resolution: the image, the atlas's outlines
        worked out for every pixel, and each cell found ringed."""
        if self.current is None or self._sec_cache is None:
            return
        grey, upx = self._sec_cache[1], self._sec_cache[2]
        step = max(1, int(round(upx / self.slide.um_per_px)))
        rect = self.view.visible_rect()
        x0, y0 = max(0, int(math.floor(rect.left()))), max(0, int(math.floor(rect.top())))
        x1, y1 = min(grey.shape[1], int(math.ceil(rect.right()))), min(grey.shape[0], int(math.ceil(rect.bottom())))
        if (x1 <= x0 or y1 <= y0 or step == 1 or self.view.scale_factor() < 1.2
                or (x1 - x0) * (y1 - y0) * step * step > DETAIL_MAX_PX):
            self.view.clear_detail()
            return
        # The part on screen read at full resolution on a thread (with the atlas's labels over it), the window free
        # meanwhile; drawn when in, if the view still shows that part of that section (7-10 s on this thread on a
        # computer short of memory, 2026-12-07).
        s = self.current
        vs, vsec = self._view_of(s)
        r0, c0 = vsec.box[0], vsec.box[1]
        R0, C0 = r0 + y0 * step, c0 + x0 * step
        main = self.cmb_channel.currentText()
        plain = self._plain_display()
        chs = [] if plain else [ch for ch in self._display_channels() if ch != main]
        mode = self.cmb_overlay.currentText()
        want_labels = self.atlas is not None and s.placement is not None and (mode != "Off" or self._selected is not None)
        atlas, placement, um, half = self.atlas, s.placement, self.slide.um_per_px, self._half()
        token = (id(s), self._sec_cache[0], (x0, y0, x1, y1), main, tuple(chs), want_labels,
                 placement.signature() if placement is not None else None)
        self._detail_token = token

        def run():
            try:
                img = vs.crop(main, R0, r0 + y1 * step, C0, c0 + x1 * step, 1)
                crops = {main: img}
                for ch in chs:
                    crops[ch] = vs.crop(ch, R0, r0 + y1 * step, C0, c0 + x1 * step, 1)
                labels = None
                if want_labels:
                    xs = (np.arange(img.shape[1]) + (C0 - c0) + 0.5) * um - half[0]
                    ys = (np.arange(img.shape[0]) + (R0 - r0) + 0.5) * um - half[1]
                    labels, _hemi = A.plane_labels(placement, atlas, xs, ys, half)
                try:
                    self._detail_read.emit((token, crops, labels, (x0, y0, x1, y1, R0, C0, r0, c0)))
                except RuntimeError:                                # the window closed meanwhile
                    pass
            except Exception as exc:                            # noqa: BLE001 - no detail then
                log.debug("atlas: the detail: %s", exc)
        threading.Thread(target=run, name="atlas-detail", daemon=True).start()

    def _detail_arrived(self, msg) -> None:
        token, crops, labels, (x0, y0, x1, y1, R0, C0, r0, c0) = msg
        if token != getattr(self, "_detail_token", None) or self.current is None or self._sec_cache is None:
            return                                              # the view moved on meanwhile
        self._detail_token = None
        main = self.cmb_channel.currentText()
        if main not in crops or (not self._plain_display() and any(ch not in crops for ch in self._display_channels())):
            return
        img = crops[main]
        upx = self._sec_cache[2]
        patch = _scale(img, *self._sec_cache[3])
        plain = self._plain_display()
        mode = self.cmb_overlay.currentText()
        if plain:
            q = _qimage(overlay_rgb8(patch, labels, self.atlas, raster_mode(mode), self.sld_alpha.value() / 100.0,
                                     self._sel_ids()))
        else:
            planes, colours, ranges = self._display_planes(upx, {ch: _scale(crops[ch], *self._disp_range(ch))
                                                                 for ch in self._display_channels()})
            q = _qimage(composite_rgb8(planes, colours, ranges, labels, self.atlas, raster_mode(mode),
                                       self.sld_alpha.value() / 100.0, self._sel_ids(), None, patch.shape))
        if self.chk_show_cells.isChecked():
            cells = self._cells() - (R0 - r0, C0 - c0)
            pos = self._positive()
            inside = (cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < img.shape[0]) & (cells[:, 1] < img.shape[1])
            p = QPainter(q)
            lab = self._cell_masks()
            if lab is not None and len(cells) == len(pos):         # Cellpose's cells: each by its own outline
                sub = lab[R0 - r0:R0 - r0 + img.shape[0], C0 - c0:C0 - c0 + img.shape[1]]
                p.drawImage(0, 0, _qimage_rgba(mask_outlines_rgba(sub, pos)))
            else:
                p.setRenderHint(QPainter.Antialiasing, True)
                p.setBrush(Qt.NoBrush)
                for (r, c), yes in zip(cells[inside], pos[inside]):     # positive in every marker ticked: green
                    p.setPen(QPen(QColor(60, 230, 90) if yes else QColor(255, 60, 210), 1.4 if yes else 1.2))
                    p.drawEllipse(QPointF(c + 0.5, r + 0.5), 3.2, 3.2)
            p.end()
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)
        self.view.set_detail(QPixmap.fromImage(q), rect)
        self.view.set_detail_outlines(labels if mode == "Outlines" else None, rect)

    def _channel_changed(self, _name: str) -> None:
        self._draw_overview()
        self._show_section()
        self._read_ahead()                                      # the neighbors in this channel

    def _cells_changed(self) -> None:
        if self.chk_show_cells.isChecked():
            self._redraw_timer.start(300)

    def _show_section(self) -> None:
        """The selected section drawn afresh (_redraw_section(new_image=True)) - at once where its image (in each
        channel shown) and the atlas's labels over it are in (read ahead, or before); else they are read on a
        thread while the window stays free ("Reading section n..."), and the section drawn when they are in, if
        it is still the one chosen. Reading a section off the disk on the window's own thread held the window
        2-12 s at each click on a computer short of memory (2026-12-07)."""
        s, slide, atlas = self.current, self.slide, self.atlas
        if s is None:
            return
        um = float(self.cmb_detail.currentData())
        main = self.cmb_channel.currentText()
        chans = [main] if self._plain_display() else list(dict.fromkeys([main] + self._display_channels()))
        keys = [(id(s), s.box, ch, um, _ux(slide)) for ch in chans]
        have = {k: self._grey_cache.get(k) for k in keys}
        if self._sec_cache is not None and self._sec_cache[0] in have and have[self._sec_cache[0]] is None:
            have[self._sec_cache[0]] = self._sec_cache            # the one shown now (popped from the cache)
        lkey = None
        if atlas is not None and s.placement is not None:
            got = next((g for g in have.values() if g is not None), None)
            if got is not None:
                lkey = (id(s), s.box, got[2], id(atlas), s.placement.signature())
            labels_in = got is not None and (lkey in self._lab_ahead or (
                getattr(self, "_lab_cache", None) is not None and self._lab_cache[0] == lkey))
        else:
            labels_in = True
        if all(g is not None for g in have.values()) and labels_in:
            self._reading = None
            for k, g in have.items():
                self._grey_cache[k] = g
            self._redraw_section(new_image=True)
            return
        token = object()
        self._reading = token
        self._sec_cache, self._selected, self._labels = None, None, None
        self.view.clear_detail()
        show_outlines(self.view, None, "Off", 0.0)
        for it in self._lm_items:
            self.view.scene().removeItem(it)
        self._lm_items = []
        self.view.setText(f"Reading section {self._number(s)}...")
        self.status.showMessage(f"Reading section {self._number(s)}...", 3000)
        placement = s.placement

        def run():
            out, lab = {}, None
            try:
                for k, ch in zip(keys, chans):
                    g = have.get(k) or self._grey_of(slide, s, ch, um)
                    out[k] = g
                if atlas is not None and placement is not None:
                    upx = next(iter(out.values()))[2]
                    k2 = (id(s), s.box, upx, id(atlas), placement.signature())
                    if k2 not in self._lab_ahead:
                        lab = (k2, A.section_labels(*A.section_view(slide, s), atlas, upx)[0])
            except Exception as exc:                            # noqa: BLE001 - drawn on the window's thread, which
                out = exc                                       # tells what went wrong as before
            try:
                self._section_read.emit((token, out, lab))
            except RuntimeError:                                # the window closed meanwhile
                pass
        threading.Thread(target=run, name="atlas-section", daemon=True).start()

    def wait_drawn(self, timeout: float = 60.0) -> bool:
        """Wait (the window's events going on) until the chosen section is drawn, and its zoomed-in detail - for
        scripts and tests: both are read on threads (_show_section, _update_detail). False if not within `timeout`."""
        from PySide6.QtWidgets import QApplication             # noqa: PLC0415
        end = time.monotonic() + timeout
        while ((self._reading is not None or getattr(self, "_detail_token", None) is not None)
               and time.monotonic() < end):
            QApplication.processEvents()
            time.sleep(0.005)
        QApplication.processEvents()
        return self._reading is None and getattr(self, "_detail_token", None) is None

    def _section_arrived(self, msg) -> None:
        token, out, lab = msg
        if not isinstance(out, Exception):                      # kept, also for a section left meanwhile
            if len(self._grey_cache) > 12:
                self._grey_cache.clear()
            self._grey_cache.update(out)
            if lab is not None:
                self._lab_ahead[lab[0]] = lab[1]
        else:
            log.warning("atlas: reading the section: %s", out)
        if token is not self._reading or self.current is None:
            return                                              # another section chosen meanwhile
        self._reading = None
        self._redraw_section(new_image=True)

    def _redraw_section(self, new_image: bool = False) -> None:
        if self.current is None:
            return
        if new_image:
            self._sec_cache = None
            self._selected = None
        grey, upx = self._section_grey()
        self._labels = None
        overlay_cache = None
        if self.atlas is not None and self.current.placement is not None:
            s = self.current
            # The labels follow the placement only: kept while it stays put, so picking a region out, the
            # atlas's strength or style redraw at once.
            key = (id(s), s.box, upx, id(self.atlas), s.placement.signature())
            if getattr(self, "_lab_cache", None) is None or self._lab_cache[0] != key:
                ahead = self._lab_ahead.pop(key, None)          # worked out ahead (_read_ahead), else now
                self._lab_cache = (key, ahead if ahead is not None else
                                   A.section_labels(*self._view_of(s), self.atlas, upx)[0], {})
            self._labels, overlay_cache = self._lab_cache[1], self._lab_cache[2]
        mode = self.cmb_overlay.currentText()
        if self._plain_display():
            rgb = overlay_rgb8(grey, self._labels, self.atlas, raster_mode(mode), self.sld_alpha.value() / 100.0,
                               self._sel_ids(), overlay_cache)
        else:
            planes, colours, ranges = self._display_planes(upx)
            rgb = composite_rgb8(planes, colours, ranges, self._labels, self.atlas, raster_mode(mode),
                                 self.sld_alpha.value() / 100.0, self._sel_ids(), overlay_cache, grey.shape)
        show_outlines(self.view, self._labels, mode, self.sld_alpha.value() / 100.0)
        if self.chk_show_cells.isChecked():
            self._mark_cells(rgb, upx)
        self.view.setPixmap(QPixmap.fromImage(_qimage(rgb)))
        self._update_histogram()
        self.view.set_um_per_px(upx)
        self._draw_landmarks()
        self._detail_timer.start(0)
        self._update_names()
        self.lbl_selected.setText(self._selected_text())
        if self.current in self.sections:
            it = self.list.item(self.sections.index(self.current))
            if it is not None:
                self.list.blockSignals(True)
                it.setText(self._item_text(self.current))
                self.list.blockSignals(False)

    def _mark_cells(self, rgb: np.ndarray, upx: float) -> None:
        """Tint the view's pixels that hold cells (positive ones green); zoomed in, the full-resolution view rings
        each one."""
        cells = self._cells()
        if len(cells):
            f = self.slide.um_per_px / upx
            rr = np.clip((cells[:, 0] * f).astype(int), 0, rgb.shape[0] - 1)
            cc = np.clip((cells[:, 1] * f).astype(int), 0, rgb.shape[1] - 1)
            col = np.where(self._positive()[:, None], np.array([[60.0, 230.0, 90.0]], np.float32),
                           np.array([[255.0, 60.0, 210.0]], np.float32))     # positive: green
            rgb[rr, cc] = (0.55 * rgb[rr, cc] + 0.45 * col).astype(rgb.dtype)

    def _draw_landmarks(self) -> None:
        scene = self.view.scene()
        for it in self._lm_items:
            scene.removeItem(it)
        self._lm_items = []
        p = self.current.placement if self.current else None
        if p is None:
            return
        pen = QPen(QColor(255, 255, 255))
        pen.setCosmetic(True)
        if p.divide:                                            # the divide between the hemispheres lying apart
            dpen = QPen(QColor(235, 80, 235))
            dpen.setCosmetic(True)
            dpen.setStyle(Qt.DashLine)
            pts = [self._um_to_px(x_, y_) for x_, y_ in p.divide]
            for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                ln = scene.addLine(x1, y1, x2, y2, dpen)
                ln.setZValue(4)
                self._lm_items.append(ln)
        for lm in p.landmarks:
            qx, qy = lm[0], lm[1]
            x, y = self._um_to_px(qx, qy)
            colour = QColor(235, 50, 50) if (len(lm) < 5 or lm[4] != 1) else QColor(60, 150, 255)
            it = scene.addEllipse(-4, -4, 8, 8, pen, QBrush(colour))
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)   # the same size at any zoom
            it.setPos(x, y)
            it.setZValue(5)
            self._lm_items.append(it)

    # ================================================================ display: channels merged, enhanced, flicker

    def _display_box(self, folding) -> QWidget:
        """Display: the channels shown merged (each its color and brightness), the image processing of the main
        window's viewer (background, gamma, denoise, deblur), and F to hide or show the marker channels."""
        chans = self.entries[0].slide.channels
        box = folding("display", "Display")
        main = self.cmb_channel.currentText()
        self.chk_disp, self.sld_disp = {}, {}
        cols = self.colours()
        for ch in chans:
            c = QCheckBox(ch)
            c.setChecked(self.settings.value(f"atlas/disp_{ch}", ch == main, type=bool))
            r_, g_, b_ = cols[ch]
            c.setStyleSheet(f"QCheckBox {{ color: rgb({r_},{g_},{b_}); font-weight:600; }}")
            c.toggled.connect(lambda on, ch=ch: (self.settings.setValue(f"atlas/disp_{ch}", bool(on)),
                                                 self._redraw_timer.start(30)))
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(int(self.settings.value(f"atlas/gain_{ch}", 50)))
            sl.setToolTip("Brightness: right, brighter (the white point lower).")
            sl.valueChanged.connect(lambda v, ch=ch: (self.settings.setValue(f"atlas/gain_{ch}", int(v)),
                                                      self._redraw_timer.start(30)))
            self.chk_disp[ch], self.sld_disp[ch] = c, sl
            box.add_widget(row(c, sl))
        self.enhance_bar = EnhanceBar()
        self._enh = Enhancement()
        self.enhance_bar.changed.connect(self._set_enhancement)
        box.add_widget(self.enhance_bar)
        hint = QLabel("Ticked channels are shown merged. F: hide or show the marker channels ('Positive in'),\n"
                      "to see what they add.")
        hint.setObjectName("hint")
        box.add_widget(hint)
        self.btn_unmix = QPushButton("Bleed-through...")
        self.btn_unmix.setToolTip("Take a fixed fraction of one channel off another, for the whole series - for a\n"
                                  "fluorophore that also shows in another channel (tdTomato in the 473 channel\n"
                                  "through this microscope's multiband filter). Everything then sees the corrected\n"
                                  "channel: the view, measurements, cells, exported images and the 3D brain.")
        self.btn_unmix.clicked.connect(self._unmix_dialog)
        self.lbl_unmix = QLabel("")
        self.lbl_unmix.setObjectName("hint")
        self.lbl_unmix.setWordWrap(True)
        box.add_widget(row(self.btn_unmix, self.lbl_unmix, stretch_last=True))
        self._show_unmix()
        self._flicker_off = False
        return box

    def _show_unmix(self) -> None:
        text = _unmix.describe(self.entries[0].slide.unmix if self.entries else {})
        if hasattr(self, "lbl_unmix"):
            self.lbl_unmix.setText(f"corrected: {text}" if text else "")

    def _unmix_dialog(self) -> None:
        """Bleed-through (unmixdialog): which channel, from which, how much - measured from the series' slides (the
        one where the source is brightest decides), or typed."""
        from .unmixdialog import ask_rule                       # noqa: PLC0415
        chans = self.entries[0].slide.channels
        if len(chans) < 2:
            QMessageBox.information(self, "Bleed-through", "These slides have one channel.")
            return

        def measure(t, s):
            got = []
            for k, e in enumerate(self.entries, 1):
                frac, n = A.estimate_unmix(e.slide, t, s)
                got.append((_unmix.brightness(e.slide.overview(s)[0]), frac, n, k))
            good = [g for g in got if g[1] > 0]
            if not good:
                return 0.0, f"Nothing in {s} bright enough to measure by on these slides."
            _top, frac, n, k = max(good)
            others = ", ".join(f"{100 * g[1]:.0f}%" for g in got if g[3] != k)
            return frac, (f"{100 * frac:.1f}% - from slide {k}, where {s} is brightest ({n} of its overview's "
                          f"pixels)." + (f" The other slides: {others} (dimmer, less sure)." if others else ""))
        got = ask_rule(self, chans, self.entries[0].slide.unmix, measure,
                       what=f"For every slide of this series ({len(self.entries)}).")
        if got is not None:
            self.set_unmix(got[0])

    def set_unmix(self, rules: dict) -> None:
        """The series' bleed-through correction (A.Slide.set_unmix on every slide, and kept beside each slide's
        images - bleedthrough.json, which the scan window and the image window read too), everything shown again."""
        for e in self.entries:
            e.slide.set_unmix(rules)
            try:
                _unmix.write(e.folder, e.slide.unmix)
            except OSError as exc:
                log.warning("bleed-through: not kept beside %s (%s)", e.folder, exc)
        self._ov_cache.clear()
        self._ov_rgb.clear()
        self._ov_picture = None
        self._grey_cache.clear()
        self._sec_cache = None
        self._disp_cache = {}
        self._cells_cache = None
        self._show_unmix()
        self._draw_overview()
        self._redraw_section(new_image=True)
        self._save()
        self.status.showMessage("bleed-through: " + (self.lbl_unmix.text() or "no correction"), 8000)

    def _set_enhancement(self, enh) -> None:
        self._enh = enh
        self._disp_cache = {}
        self._redraw_timer.start(30)

    def _display_channels(self) -> list:
        chans = [ch for ch, c in getattr(self, "chk_disp", {}).items() if c.isChecked()]
        if self._flicker_off:
            hide = set(self._pos_channels()) or (set(chans) - {self.cmb_channel.currentText()})
            chans = [ch for ch in chans if ch not in hide]
        return chans or [self.cmb_channel.currentText()]

    def _plain_display(self) -> bool:
        """The section as it always was: the main channel alone, in gray, unprocessed."""
        chans = self._display_channels()
        main = self.cmb_channel.currentText()
        return (chans == [main] and getattr(self, "_enh", Enhancement()).is_identity()
                and self.sld_disp.get(main) is not None and self.sld_disp[main].value() == 50
                if hasattr(self, "sld_disp") else True)

    def _disp_range(self, ch: str) -> tuple:
        """The (black, white) a channel's section image is scaled by (its 1-99.7 % of tissue)."""
        main = self.cmb_channel.currentText()
        if ch == main and self._sec_cache is not None:
            return self._sec_cache[3]
        return self._disp_grey(ch)[3]

    def _disp_grey(self, ch: str) -> tuple:
        um = float(self.cmb_detail.currentData())
        s = self.current
        key = (id(s), s.box, ch, um, _ux(self.slide))
        if self._sec_cache is not None and self._sec_cache[0] == key:
            return self._sec_cache
        got = self._grey_cache.get(key)
        if got is None:
            got = self._grey_of(self.slide, s, ch, um)
            if len(self._grey_cache) > 12:
                self._grey_cache.clear()
            self._grey_cache[key] = got
        return got

    def _display_planes(self, upx: float, greys: Optional[dict] = None) -> tuple:
        """The displayed channels as planes for composite_rgb8: each its gray (0-255; `grays`, else the section's),
        processed (the Enhance bar's), with its color and its brightness as its range."""
        chans = self._display_channels()
        cols = self.colours()
        enh = getattr(self, "_enh", Enhancement())
        planes, colours, ranges = [], [], []
        for ch in chans:
            g = greys[ch] if greys is not None else self._disp_grey(ch)[1]
            a = g.astype(np.float32)
            if enh.is_spatial():
                ck = (id(g), g.shape, ch, enh.key()) if greys is None else None
                cache = getattr(self, "_disp_cache", None)
                if cache is None:
                    cache = self._disp_cache = {}
                if ck is not None and ck in cache:
                    a = cache[ck]
                else:
                    a = enh.apply((g.astype(np.uint16) * 257)).astype(np.float32) / 257.0
                    if ck is not None:
                        if len(cache) > 12:
                            cache.clear()
                        cache[ck] = a
            if abs(enh.gamma - 1.0) > 1e-6:
                a = 255.0 * np.power(np.clip(a / 255.0, 0, 1), 1.0 / max(enh.gamma, 1e-3))
            gain = 2.0 ** ((50 - self.sld_disp[ch].value()) / 25.0)
            planes.append(a)
            colours.append(cols.get(ch, (255, 255, 255)))
            ranges.append((0.0, 255.0 * gain))
        return planes, colours, ranges

    def _flicker(self) -> None:
        """F: the marker channels ('Positive in'; else every displayed one but the main) hidden, then shown again."""
        self._flicker_off = not self._flicker_off
        self.status.showMessage("Marker channels hidden (F to show them)" if self._flicker_off
                                else "Marker channels shown", 3000)
        self._redraw_section()

    def _cell_readout(self, x: float, y: float) -> str:
        """The cell under the pointer (within 3 screen pixels' worth), its signal in each marker channel."""
        if not self.chk_show_cells.isChecked() or self._sec_cache is None:
            return ""
        cells = self._cells()
        if not len(cells):
            return ""
        f = self.slide.um_per_px / self._sec_cache[2]                     # view px per full-resolution px
        d2 = (cells[:, 0] * f - y) ** 2 + (cells[:, 1] * f - x) ** 2
        j = int(np.argmin(d2))
        reach = max(1.5, 3.0 / max(self.view.scale_factor(), 1e-6))
        if d2[j] > reach ** 2:
            return ""
        parts = []
        calls = self._positive_in() if self._pos_channels() else {}
        thr = self._thresholds() if calls else {}
        loc = self._locals() if calls else None
        lm = A.MeasureOptions.local_min
        for ch, v in self._signals().items():
            auto_call = bool(v[j] >= thr[ch][0]) and (bool(loc[ch][j] >= lm) if loc else True)
            corrected = bool(calls[ch][j]) != auto_call
            parts.append(f"{ch} {v[j]:.1f}x ({'positive' if calls[ch][j] else 'negative'}"
                         f"{', corrected' if corrected else ''}; threshold {thr[ch][0]:.2g}x"
                         f"{' from the data' if thr[ch][1] else ''}"
                         f"{'; body %.2fx its surroundings' % loc[ch][j] if loc else ''})")
        return "      cell: " + ("  ".join(parts) if parts else f"{self.cmb_cell_channel.currentText()} nucleus")

    def _review_cells(self) -> None:
        if self.current is None or not self._pos_channels():
            QMessageBox.information(self, "Review cells", "Tick 'Cells in' and a 'Positive in' channel first.")
            return
        if not self.chk_show_cells.isChecked():
            self.chk_show_cells.setChecked(True)
        dlg = CellReview(self)
        dlg.show()
        self._review = dlg

    def _hover(self, x: float, y: float) -> None:
        s = self.current
        if self.atlas is None or s is None or s.placement is None or self._sec_cache is None or self._labels is None:
            return
        r, c = int(y), int(x)
        if not (0 <= r < self._labels.shape[0] and 0 <= c < self._labels.shape[1]):
            self.lbl_region.setText(" ")
            return
        sid = int(self._labels[r, c])
        pt = s.placement.atlas_points(np.array([self._px_to_um(x, y)]), self._half())[0]
        side = "left" if pt[2] >= self.atlas.midline_ml_um else "right"
        where = f"AP {pt[0] / 1000:.2f}   DV {pt[1] / 1000:.2f}   ML {pt[2] / 1000:.2f} mm"
        cell = self._cell_readout(x, y)
        if sid:
            self.lbl_region.setText(f"{self.atlas.shown(sid)}  -  {self.atlas.name_of(sid)}  ({side})      {where}"
                                    + cell)
        else:
            self.lbl_region.setText(f"outside the brain      {where}" + cell)

    # ================================================================ automatic placement

    def _engine(self) -> str:
        """How 'Place automatically' places the sections: "depth" or "builtin"."""
        return "depth" if self.plane == "coronal" and A.depth_status() == "ready" else "builtin"

    def _update_engine_label(self) -> None:
        status = A.depth_status()
        self.b_get_depth.setVisible(status == "no-model")
        rough = "(untilted, and rougher: check every section)"
        if self.plane != "coronal":
            self.lbl_engine.setText(f"DEPTH places coronal sections, so these {self.plane} ones are placed by searching "
                                    f"the atlas's {self.plane} planes {rough[:-1]}"
                                    + (", and which hemisphere: the search keeps to the left one)."
                                       if self.plane == "sagittal" else ")."))
        elif status == "ready":
            self.lbl_engine.setText("By DEPTH: each section placed whatever its angle, pieces or damage, the series on "
                                    "one cutting angle.")
        elif status == "no-model":
            self.lbl_engine.setText(f"DEPTH's network is not downloaded yet ({A.depth_download_mb():.0f} MB, once): "
                                    f"until it is, the atlas's coronal planes are searched instead {rough}.")
        else:
            self.lbl_engine.setText("DEPTH is not installed (pip install depth-registration), so the atlas's coronal "
                                    f"planes are searched instead {rough}.")
        # DEPTH stands each section upright itself; the search needs them stood up first
        self.chk_orient.setEnabled(self._engine() == "builtin")

    def _download_depth(self) -> None:
        dlg = _download_dialog("Downloading DEPTH's network...", self)
        cancelled = []
        dlg.canceled.connect(lambda: cancelled.append(True))

        def work(progress):
            return A.download_depth(_bytes_progress(progress), lambda: bool(cancelled))
        self._run(work, lambda _folder: (dlg.close(), self._update_engine_label()), dlg,
                  lambda msg: (dlg.close(), self._update_engine_label(),
                               QMessageBox.warning(self, "Download failed", msg)))

    def _other_reading(self) -> None:
        s = self.current
        flag = self._depth_flags.get(id(s)) if s is not None else None
        if flag is None or s.placement is None:
            return
        s.placement, flag.alternative = flag.alternative, s.placement
        self._placements_changed()
        self._changed()

    def _auto_place(self) -> None:
        self.place_automatically()

    def _tell(self, title: str, text: str, quiet: bool) -> None:
        """A message: waited for (the button), or left open beside the work going on (after a scan)."""
        if not quiet:
            QMessageBox.information(self, title, text)
            return
        box = QMessageBox(QMessageBox.Information, title, text, QMessageBox.Ok, self)
        box.setModal(False)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()

    def read_depth_ahead(self, folders) -> None:
        """While the last slide of a scan is still read with DEPTH (the main window waits for it to place): the kept
        readings of the slides in `folders`, prepared already, loaded on a thread (atlas.load_depth_readings), so that
        placing finds them in memory (a 47-section series: 0.7 s of reading them, 2026-10-21). Each slide once."""
        done = getattr(self, "_depth_ahead", None)
        if done is None:
            done = self._depth_ahead = set()
        want = {str(Path(f).resolve()) for f in folders} - done
        if not want:
            return
        done |= want
        ch = self.cmb_auto_channel.currentText()
        items = [it for it in self.items() if str(Path(self.entries[it.slide_index - 1].folder).resolve()) in want]

        def run():
            try:
                A.load_depth_readings(items, ch)
            except Exception as exc:                            # noqa: BLE001 - placing reads them itself
                log.debug("atlas: DEPTH readings not loaded ahead: %s", exc)
        threading.Thread(target=run, name="atlas-depth-ahead", daemon=True).start()

    def place_automatically(self, quiet: bool = False, then_explore: bool = False, report=None) -> None:
        """'Place automatically' - also run by the main window after a scan (quiet: its messages do not wait
        for a click; then_explore: the brain is rebuilt in 3D once the sections are placed; report(text, done,
        total): each step as it goes, for the main window's progress window - this window then shows none of its
        own)."""
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        use = self.items()
        if not use:
            QMessageBox.information(self, "No sections", "Tick the sections to place.")
            return
        if any(it.section.placement is not None and it.section.placement.source == "hand" for it in use):
            if QMessageBox.question(self, "Place automatically?", "The ticked sections of every slide are placed "
                                    "afresh: corrections made to them by hand are lost.") != QMessageBox.Yes:
                return
        ch = self.cmb_auto_channel.currentText()
        series, spacing = self.cmb_series.currentData(), self.sp_spacing.value()
        if series == "spacing" and spacing <= 0:
            QMessageBox.information(self, "Spacing", "Set the distance between consecutive sections.")
            return
        self.settings.setValue("atlas/series", series)
        self.settings.setValue("atlas/spacing", spacing)
        self.settings.setValue("atlas/auto_channel", ch)
        direction = int(self.cmb_direction.currentData() or 0)
        self.settings.setValue("atlas/direction", direction)
        orient = self.chk_orient.isChecked()
        faces = self.chk_faces.isChecked() and self.plane != "sagittal"
        face_channels = self._face_channels()
        self.settings.setValue("atlas/orient", orient)
        self.settings.setValue("atlas/faces", self.chk_faces.isChecked())
        snap = self.chk_snap.isChecked()
        self.settings.setValue("atlas/snap", snap)
        self.settings.setValue("atlas/face_channel", self.cmb_face_channel.currentData())
        depth = self._engine() == "depth"
        atlas, plane = self.atlas, self.plane
        t_start = time.monotonic()
        # The 3-D explorer's window built while the sections are placed - not after, on the user's time: once the fit
        # begins (its work in the fit's processes, this thread idle), not before the placing starts (0.25 s, 2026-10-21)
        ahead, placed = None, [False]

        def build_ahead():
            nonlocal ahead
            if ahead is not None or not then_explore or placed[0]:   # (placed: the explorer opened without it)
                return
            try:
                ahead = self._explorer_window([], auto_build=False)
            except Exception as exc:                            # noqa: BLE001
                log.debug("atlas: the explorer could not be built ahead: %s", exc)
        # Each step says what it is: placing, then the faces, then the snap each count from 0 again, and the
        # dialog closed itself at the first one's end (a QProgressDialog's autoClose), so for the 100 s of DEPTH's
        # fits that followed nothing was on the screen (2026-10-20).
        steps = {"place": "Placing the sections" + (" with DEPTH" if depth else ""),
                 "read": "Reading the sections with DEPTH",
                 "series": "Lining the sections up as a series",
                 "fit": "Fitting each section's pieces to the atlas",
                 "unsure": "Placing the sections DEPTH was unsure of from their neighbors",
                 "faces": "Checking which sections lie face down",
                 "snap": "Snapping the atlas outlines to the tissue"}
        keys = list(steps)
        phase = ["place"]
        dlg = None
        # Cancel: the job stops at its next report (a section done, a step begun) and every section is put back as
        # it was - its placement and, for a section in pieces, where its pieces lay (the fit moves them)
        stop = threading.Event()
        import copy                                             # noqa: PLC0415
        before = {id(s): (s, copy.deepcopy({k: v for k, v in vars(s).items() if k != "cell_calls"}))
                  for s in (A.real_section(it.section) for it in use)}
        if report is None:
            dlg = ProgressDialog(steps["place"] + "...", "Cancel", 0, 0, self)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)
            dlg.setAutoClose(False)
            dlg.setAutoReset(False)

            def stopping():
                stop.set()
                dlg.setLabelText("Stopping: the sections are put back as they were...")
                dlg.setRange(0, 0)
                btn = dlg.findChild(QPushButton)
                if btn is not None:
                    btn.setEnabled(False)
                dlg.show()                                      # (Qt hides it on Cancel)
            dlg.canceled.connect(stopping)

        def shown_step(a, b):
            if a < 0:                                           # a step begins (set_step): in order with the counts
                phase[0] = keys[b]
                b = 0
                if phase[0] in ("fit", "faces", "snap"):
                    QTimer.singleShot(0, build_ahead)
            text = steps[phase[0]] + (f": {min(a, b)} of {b}..." if b > 0 else "...")
            if report is not None:
                report(text, a, b)
            else:
                dlg.setLabelText(text)

        # The 3-D rebuild's first part read ahead: each section shrunk to its voxels (atlas._section_mean, kept) once
        # its pieces are set - the faces and the snap change only where it lies, not its image - while the faces
        # and the snap run in the fit's processes (this process mostly waits on them). Only a head start: the
        # rebuild reads any it does not find (another voxel size, a coarser grid for want of memory).
        voxel3d = float(self.cmb_voxel.currentData() or 20.0)
        chans3d = list(self.entries[0].slide.channels)
        tissue3d = self.cmb_auto_channel.currentText()

        def read_3d_ahead(items):
            chans_ = chans3d + ([tissue3d] if tissue3d and tissue3d not in chans3d else [])
            placed = [it_ for it_ in items if it_.section.placement is not None]
            pieced = [it_ for it_ in placed if isinstance(it_.slide, A.PiecedSlide)]
            whole = [it_ for it_ in placed if not isinstance(it_.slide, A.PiecedSlide)]

            def mean(it_, c_):
                A._section_mean(it_.slide, it_.section, c_, max(1, int(round(voxel3d / it_.slide.um_per_px))))
            # first what the snap reads of the sections in pieces (atlas.snap_image, kept: its workers find it), not
            # taken during the scan where the fit has moved their pieces; then the sections' means - those taken during
            # the scan (a file each, read back), then the pieced ones (read afresh, mostly waiting on the disk: several
            # at once; one after another, half of run E's were still unread when the rebuild began, 2026-10-20)
            jobs = ([(A.snap_image, (it_.slide, it_.section, ch)) for it_ in pieced] if snap else []) \
                + [(mean, (it_, c_)) for it_ in whole + pieced for c_ in chans_]

            def one(job):
                fn, args = job
                try:
                    fn(*args)
                except Exception as exc:                        # noqa: BLE001 - the snap or the rebuild reads it
                    log.debug("atlas: a section not read ahead: %s", exc)
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
            pool = ThreadPoolExecutor(3, thread_name_prefix="atlas-3d-ahead")
            for job in jobs:
                pool.submit(one, job)
            pool.shutdown(wait=False)

        # and where on each snapped section the rebuild reads its plane points (atlas.rebuild_warp, kept), as each
        # section's snap comes back: the snap's processes leave this process's threads idle
        warp_pool = []

        def warp_ahead(it_):
            if it_.section.placement is None or not it_.section.placement.landmarks:
                return
            if not warp_pool:
                from concurrent.futures import ThreadPoolExecutor   # noqa: PLC0415
                warp_pool.append(ThreadPoolExecutor(3, thread_name_prefix="atlas-3d-warp"))

            def one():
                try:
                    A.rebuild_warp(it_)
                except Exception as exc:                        # noqa: BLE001 - the rebuild works it out itself
                    log.debug("atlas: a section's warp not worked out ahead for 3D: %s", exc)
            warp_pool[0].submit(one)

        def work(report_progress):
            def progress(a, b):
                if stop.is_set():
                    raise A.Cancelled("placing canceled")
                report_progress(a, b)

            def set_step(key):                                  # through the same signal as the counts, so in order
                progress(-1, keys.index(key))
            flags = []
            if depth and series != "none":
                # pieces taken for sections of their own that DEPTH reads off the series beside their section:
                # joined to it first (atlas.stray_joins), then everything placed afresh
                set_step("read")
                joins = A.stray_joins(use, ch, series, spacing, direction)
                if joins:
                    return "joins", joins
            if depth:
                n, flags = A.place_items_depth(use, ch, series, spacing, progress=progress, direction=direction,
                                               atlas=atlas, step=set_step)
            else:
                n = A.place_items_builtin(use, ch, atlas, plane, progress=progress, orient=orient,
                                          direction=direction)
            if then_explore:
                read_3d_ahead([it for it in use if it.section.placement is not None])
            found = None
            ahead = None
            if faces:
                set_step("faces")
                if snap:                                        # the snap begun in the processes the check leaves idle
                    ahead = A.SnapAhead(use, atlas, ch)
                found = A.detect_face_down(use, atlas, face_channels, mask_channel=ch, progress=progress)
                flipped = [f.item for f in found if f.flip]
                A.turn_over(use, atlas, flipped)
                for fl in flags:                                # a turned-over section's other reading too
                    if any(fl.item.section is it.section for it in flipped):
                        fl.alternative = fl.alternative.swapped_sides(atlas.midline_ml_um)
            snapped = []
            if snap:                                            # the outlines onto the tissue, as they lie now
                set_step("snap")
                reps = A.snap_all(use, atlas, ch, progress=progress, then=warp_ahead if then_explore else None,
                                  ahead=ahead)
                snapped = [it for it, r in zip(use, reps) if r.get("snapped")]
                if warp_pool:
                    warp_pool[0].shutdown(wait=False)           # those left finish while the explorer opens
            return n, found, flags, snapped

        def done(result):
            if result[0] == "joins":
                if dlg is not None:
                    dlg.close()
                self._join_strays(result[1], ch)
                if self._worker is not None:                    # (its result is sent before its thread ends)
                    self._worker.wait()
                self.place_automatically(quiet, then_explore, report)
                return
            n, found, flags, snapped = result
            placed[0] = True
            if dlg is not None:
                dlg.close()                                     # (a snap in placing: still DEPTH's placement)
            # by the section itself: a section made of pieces was placed through its frame, a SectionInFrame made
            # anew each time it is viewed, while the window shows (and looks flags up by) the section
            for it in use:
                self._depth_flags.pop(id(A.real_section(it.section)), None)
            self._depth_flags.update({id(A.real_section(fl.item.section)): fl for fl in flags})
            self.status.showMessage(f"{n} of {len(use)} sections placed"
                                    + (f", {len(snapped)} snapped to the tissue" if snap else ""), 10000)

            def refresh():
                self._placements_changed()
                log.info("atlas: %d of %d sections placed%s in %.1f s", n, len(use), " with DEPTH" if depth else "",
                         time.monotonic() - t_start)
                msg = self._placed_message(found, flags)
                if msg:                                         # only what needs a look; the rest in the status
                    self._tell("Placed", msg, quiet)
            if then_explore:
                # the rebuild first - it starts as this returns, on a thread of its own - and the window's own views
                # and its saved registration meanwhile, not ahead of it (0.6 s, 2026-10-20)
                self._explore(built=ahead, popup=not quiet)
                QTimer.singleShot(0, refresh)
            else:
                refresh()
        def failed(msg):
            placed[0] = True
            if dlg is not None:
                dlg.close()
            if ahead is not None:
                ahead.deleteLater()
            if msg == "cancelled" or stop.is_set():
                for s, state in before.values():
                    for k, v in state.items():
                        setattr(s, k, v)
                self._placements_changed()
                self.status.showMessage("Placing canceled: the sections are as they were", 10000)
                log.info("atlas: placing canceled after %.1f s", time.monotonic() - t_start)
                return
            QMessageBox.warning(self, "Placement failed", msg)
        self._run(work, done, dlg, failed, step=shown_step)

    def _join_strays(self, joins: list, channel: str) -> None:
        """atlas.stray_joins' pieces joined to the sections beside them, as the Join button would (the joined
        section in the place of the one it joined); each slide renumbered, the joins told in the status bar."""
        told = []
        # each pair's joined section worked out at once, on threads (join_sections: its halves matched in the
        # slide's images - 0.3-1.1 s each), then taken in turn as before
        from concurrent.futures import ThreadPoolExecutor   # noqa: PLC0415
        with ThreadPoolExecutor(max(1, min(4, len(joins))), thread_name_prefix="atlas-join") as pool:
            made = [pool.submit(A.join_sections, self.entries[st.slide_index - 1].slide,
                                [A.real_section(tg.section), A.real_section(st.section)], channel)
                    for st, tg in joins]
        for (stray, target), fut in zip(joins, made):
            e = self.entries[stray.slide_index - 1]
            a, b = A.real_section(stray.section), A.real_section(target.section)
            if not any(s is a for s in e.sections) or not any(s is b for s in e.sections):
                continue
            joined = fut.result()
            joined.note = joined.note.replace("joined by hand", "a piece off the series beside it joined")
            at = next(k for k, s in enumerate(e.sections) if s is b)
            e.sections[at] = joined
            e.sections.remove(a)
            if self.current is not None and any(A.real_section(self.current) is x for x in (a, b)):
                self.current = None
            for i, s in enumerate(e.sections, 1):
                s.number = i
            told.append(f"{stray.number} into {target.number}")
            log.info("atlas: section %d (small, read off the series) joined to section %d beside it",
                     stray.number, target.number)
        self._refresh_slides()
        self._refresh_list()
        self._draw_overview()
        self._save()
        if told:
            self.status.showMessage("Pieces read off the series joined to the section beside them: "
                                    + ", ".join(told), 15000)

    def _placements_changed(self) -> None:
        self._refresh_list()
        self._draw_overview()
        if self.current is not None:
            self._show_placement()
            self._redraw_section()
        self._save()

    def _face_channels(self) -> list:
        ch = self.cmb_face_channel.currentData()
        return [ch] if ch else list(self.entries[0].slide.channels)

    def _placed_message(self, found, flags: list) -> str:
        """After placing: what needs a look - sections turned over, faces left unclear, positions DEPTH doubted - in
        a line each; '' if nothing does."""
        lines = []
        if found:
            lines.append(self._faces_message(found, True, quiet_if_none=True))
        if flags:
            lines.append(f"Check the position of {spans(fl.item.number for fl in flags)}: read off the series line "
                         "(the section's 'DEPTH's other reading' switches).")
        return "\n".join(ln for ln in lines if ln)

    def _faces_message(self, found: list, applied: bool, quiet_if_none: bool = False) -> str:
        """Which sections lie the other way round from their neighbors (turned over, if `applied`), and which
        could not be told - a line each."""
        turned = [f.item.number for f in found if f.flip]
        unsure = [f.item.number for f in found if f.status in ("unsure", "nothing to judge by")]
        lines = []
        if turned:
            lines.append(("Turned over (mounted face down)" if applied else "The other way round from the rest")
                         + f": {spans(turned)}.")
        elif not quiet_if_none:
            lines.append("None lies the other way round from the rest.")
        if unsure:
            lines.append(f"Face unclear, left as {'placed' if applied else 'it is'}: {spans(unsure)}.")
        return "\n".join(lines)

    def _check_faces(self) -> None:
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        use = self.items(placed_only=True)
        if len(use) < 2:
            QMessageBox.information(self, "Faces", "Place at least two sections first: a section's face is told "
                                    "by its neighbors.")
            return
        atlas, chans, ch = self.atlas, self._face_channels(), self.cmb_auto_channel.currentText()
        dlg = ProgressDialog("Comparing each section with its neighbors...", "", 0, 0, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setCancelButton(None)

        def work(progress):
            return A.detect_face_down(use, atlas, chans, mask_channel=ch, progress=progress)

        def done(found):
            dlg.close()
            turned = [f.item for f in found if f.flip]
            msg = self._faces_message(found, False)
            if not turned:
                QMessageBox.information(self, "Faces", msg)
            elif QMessageBox.question(self, "Faces", msg + "\nTurn them over?") == QMessageBox.Yes:
                for it in turned:
                    it.section.placement.source = "hand"
                A.turn_over(use, atlas, turned)
                self._placements_changed()
        self._run(work, done, dlg, lambda msg: (dlg.close(), QMessageBox.warning(self, "Check failed", msg)))

    def _swap_sides(self) -> None:
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        placed = [it for it in A.series_items(self.entries, enabled_only=False) if it.section.placement is not None]
        if not placed:
            QMessageBox.information(self, "Nothing placed", "Place the sections first.")
            return
        if QMessageBox.question(self, "Swap left and right?",
                                f"Turn all {len(placed)} placed sections over?") != QMessageBox.Yes:
            return
        A.turn_over(placed, self.atlas, placed)
        self._placements_changed()
        self.status.showMessage(f"left and right swapped in {len(placed)} sections", 8000)

    # ================================================================ the brain in 3D

    def colours(self) -> dict:
        chans = self.entries[0].slide.channels
        return {ch: display_colour(ch, i) for i, ch in enumerate(chans)}

    def _explorer_window(self, items: list, auto_build: bool = True):
        from .atlas3d import BrainExplorer                       # noqa: PLC0415 - only when asked for
        return BrainExplorer(items, self.atlas, self.entries[0].slide.channels, self.colours(),
                             spacing_um=self.sp_spacing.value(), voxel_um=float(self.cmb_voxel.currentData()),
                             fill=self.cmb_fill.currentData(), tissue_channel=self.cmb_auto_channel.currentText(),
                             name=self._series_name(), parent=self, auto_build=auto_build,
                             cell_options=self.options, embedded=True, measured=self.measured_rows,
                             plots=self._plots, atlas_name=self.atlas_name,
                             switch_atlas=lambda name: self._load_atlas(name, ask=True))

    def _explore(self, built=None, popup: bool = True) -> None:
        """Explore in 3D: a new explorer, in the window's 3-D tab (shown; the one there before closed) - or
        `built`, one made ahead (place_automatically), given the placed sections now. `popup`: a progress window
        until the brain is shown (not after a scan, where the main window shows its own)."""
        if self.atlas is None or not self.items(placed_only=True):
            if built is not None:
                built.deleteLater()
            QMessageBox.information(self, "No atlas" if self.atlas is None else "Nothing placed",
                                    "Choose an atlas first." if self.atlas is None else "Place the sections first.")
            return
        items = self.items(placed_only=True)
        self.settings.setValue("atlas/voxel", self.cmb_voxel.currentData())
        dlg = self._wait_3d_popup() if popup else None
        if built is not None:
            w = built
            w.set_items(items)
            QTimer.singleShot(0, w.rebuild)
        else:
            # the rebuild started now, on its own thread, not once the tab is up: the 3-D view's first showing
            # (~1 s on the window's thread) went before it (29 Oct 2026)
            w = self._explorer_window(items, auto_build=False)
            w.rebuild()
        for old in list(self._explorers):                       # one brain at a time: the last placing's
            old.close()
        self.tabs.addTab(w, "Brain in 3D")
        self.tabs.setCurrentWidget(w)
        self._explorers.append(w)
        w.closed.connect(lambda w_=w: self._explorer_closed(w_))
        if dlg is not None:
            t0 = time.monotonic()
            QTimer.singleShot(250, lambda: self._watch_3d(w, dlg, t0))
        return w

    def explore_if_placed(self) -> None:
        """The brain in 3D, as Explore in 3D, when every ticked section of the series is placed (a series opened
        again: 29 Oct 2026, user - with its sections kept from the last rebuild it takes a few seconds)."""
        items = self.items()
        if self.atlas is not None and items and all(it.section.placement is not None for it in items):
            self._explore()

    def _wait_3d_popup(self) -> QProgressDialog:
        """The progress window from Explore in 3D to the brain shown (29 Oct 2026, user: a series opened again
        took half a minute to rebuild, its stitched images read from the disk, with only the 3-D tab's small bar
        to show it): shown, and painted, before the explorer is made (~1 s on the window's thread)."""
        dlg = ProgressDialog("Rebuilding the brain in 3D...", "", 0, 0, self)
        dlg.setWindowTitle("Brain in 3D")
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.NonModal)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(420)
        dlg.show()
        QApplication.processEvents()
        return dlg

    # How long the popup waits for a rebuild to start (the explorer starts it as soon as it is made).
    WAIT_3D_START_S = 10.0

    def _watch_3d(self, w, dlg: QProgressDialog, t0: float) -> None:
        """Keep the popup in step with the explorer's own bar, and close it once the brain is shown, the rebuild
        failed or was canceled, or the explorer closed (or no rebuild started within WAIT_3D_START_S)."""
        try:
            done = w.volume is not None or w not in self._explorers
            worker = w._worker
            stopped = ((worker is not None and not worker.isRunning() and w.volume is None)
                       or (worker is None and time.monotonic() - t0 > self.WAIT_3D_START_S))
            n, v = w.progress.maximum(), w.progress.value()
        except RuntimeError:                                    # the explorer deleted meanwhile
            done, stopped, n, v = True, False, 0, 0
        if done or stopped:
            dlg.close()
            dlg.deleteLater()
            return
        text = "Rebuilding the brain in 3D" + (f": {max(0, v)} of {n}..." if n > 0 else "...")
        if dlg.labelText() != text:
            dlg.setLabelText(text)
        if n > 0:
            if dlg.maximum() != n:
                dlg.setRange(0, n)
            dlg.setValue(min(max(0, v), n))
        elif dlg.maximum() != 0:
            dlg.setRange(0, 0)
        QTimer.singleShot(250, lambda: self._watch_3d(w, dlg, t0))

    def _close_explorers(self) -> None:
        """The sections were found again: a brain in 3D built from the ones before is closed (Explore in 3D
        makes it anew)."""
        for w in list(self._explorers):
            w.close()

    def _explorer_closed(self, w) -> None:
        """An explorer closed (its tab's close button, a new one, or the window): its tab goes too."""
        if w in self._explorers:
            self._explorers.remove(w)
        i = self.tabs.indexOf(w)
        if i > 0:
            self.tabs.removeTab(i)
            w.deleteLater()

    def _close_tab(self, i: int) -> None:
        if i > 0:
            self.tabs.widget(i).close()                         # its rebuild stopped, its reading pool shut

    # ================================================================ measuring and export

    def options(self) -> A.MeasureOptions:
        return A.MeasureOptions(
            area=self.chk_area.isChecked(),
            intensity=tuple(k for k, c in self.chk_stat.items() if c.isChecked()),
            channels=tuple(k for k, c in self.chk_channel.items() if c.isChecked()),
            cells=self.chk_cells.isChecked(), cell_channel=self.cmb_cell_channel.currentText(),
            cell_threshold=self.sp_cell_k.value(), cell_method=self.cmb_cell_method.currentData() or "nuclei",
            cellpose_what=self.cmb_cp_what.currentData() or "nuclei",
            nucleus_um=self.sp_nuc_um.value(), hemispheres=self.chk_hemi.isChecked(),
            positive_channels=self._pos_channels(), positive_threshold=self.sp_pos_k.value(),
            positive_auto=self.chk_pos_auto.isChecked(), positive_measure=self._pos_measure()[0],
            positive_local=None if self.chk_pos_local.isChecked() else False,
            level=self.cmb_level.currentData() or "leaf", tissue_only=self.chk_tissue.isChecked(),
            tissue_channel=self.cmb_auto_channel.currentText())

    def _pos_channels(self) -> tuple:
        """The channels ticked under 'Positive in', but the cells' own."""
        own = self.cmb_cell_channel.currentText()
        return tuple(ch for ch, c in self.chk_pos.items() if c.isChecked() and ch != own)

    def _pos_enable(self) -> None:
        own = self.cmb_cell_channel.currentText()
        for ch, c in self.chk_pos.items():
            c.setEnabled(ch != own)                             # the cells' own channel is not a marker

    # ---- the atlas's look, and its pictures
    def _set_line_colour(self, colour, redraw: bool = True) -> None:
        set_line_style(colour=colour)
        c = QColor(line_colour_name())
        self.b_line.setStyleSheet(f"background-color: {c.name()}; border: 1px solid #888;")
        if redraw and self.current is not None:
            self._redraw_section()

    def _choose_line_colour(self) -> None:
        from PySide6.QtWidgets import QColorDialog                 # noqa: PLC0415
        c = QColorDialog.getColor(QColor(*[int(v) for v in LINE_RGB]), self, "The atlas's outlines")
        if c.isValid():
            self._set_line_colour(c.name())

    def _export_images(self) -> None:
        """Each section (this one, or every placed one) with the atlas over it, saved as an image."""
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        placed = self.items(placed_only=True)
        if not placed:
            QMessageBox.information(self, "Nothing placed", "Place the sections first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Export images")
        form = QFormLayout(dlg)
        cmb_which = QComboBox()
        cmb_which.addItem(f"Every placed section ({len(placed)})", "all")
        cmb_which.addItem("This section", "this")
        cmb_px = QComboBox()
        for um in (1.0, 2.0, 5.0, 10.0, 20.0):
            cmb_px.addItem(f"{um:g} µm per pixel", um)
        cmb_px.setCurrentIndex(max(0, cmb_px.findData(float(self.settings.value("atlas/image_um", 5.0)))))
        cmb_fmt = QComboBox()
        cmb_fmt.addItems(["PNG", "TIFF"])
        cmb_fmt.setCurrentText(str(self.settings.value("atlas/image_format", "PNG")))
        cmb_look = QComboBox()
        shown = self._display_channels()
        cmb_look.addItem(f"As shown: {' + '.join(shown)}, in their colors", "shown")
        cmb_look.addItem(f"The {self.cmb_channel.currentText()} channel alone, in gray", "grey")
        cmb_look.setCurrentIndex(0 if len(shown) > 1 else 1)
        chk_caption = QCheckBox("Write the section's number and position on it")
        chk_caption.setChecked(self.settings.value("atlas/image_caption", True, type=bool))
        form.addRow("Sections", cmb_which)
        form.addRow("Pixel size", cmb_px)
        form.addRow("Format", cmb_fmt)
        form.addRow("Channels", cmb_look)
        form.addRow("", chk_caption)
        look = QLabel(f"The atlas as on screen: {self.cmb_overlay.currentText().lower()}, "
                      f"{self.sld_alpha.value()} % opaque, in the outlines' color; the {self.cmb_channel.currentText()} "
                      "channel.")
        look.setObjectName("hint")
        look.setWordWrap(True)
        form.addRow(look)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export...")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        um, fmt = float(cmb_px.currentData()), cmb_fmt.currentText()
        self.settings.setValue("atlas/image_um", um)
        self.settings.setValue("atlas/image_format", fmt)
        self.settings.setValue("atlas/image_caption", chk_caption.isChecked())
        items = placed if cmb_which.currentData() == "all" else \
            [it for it in placed if A.real_section(it.section) is A.real_section(self.current)]
        if not items:
            QMessageBox.information(self, "Export images", "This section is not placed.")
            return
        out = QFileDialog.getExistingDirectory(self, "Save the images into",
                                               str(self.settings.value("atlas/export_dir", str(self.folder))))
        if not out:
            return
        self.settings.setValue("atlas/export_dir", out)
        atlas, ch = self.atlas, self.cmb_channel.currentText()
        mode, strength, caption = self.cmb_overlay.currentText(), self.sld_alpha.value() / 100.0, chk_caption.isChecked()
        prog = ProgressDialog("Saving the images...", "", 0, len(items), self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setCancelButton(None)

        display = None
        if cmb_look.currentData() == "shown":
            cols = self.colours()
            display = [(c, cols.get(c, (255, 255, 255)), 2.0 ** ((50 - self.sld_disp[c].value()) / 25.0)
                        if c in getattr(self, "sld_disp", {}) else 1.0) for c in self._display_channels()]

        def work(progress):
            return export_overlays_items(Path(out), items, atlas, ch, um, mode=mode, strength=strength,
                                         caption=caption, fmt=fmt.lower(), progress=progress, display=display)

        def done(files):
            prog.close()
            self.status.showMessage(f"{len(files)} image{'s' if len(files) != 1 else ''} saved in {out}", 10000)
        self._run(work, done, prog, lambda msg: (prog.close(), QMessageBox.warning(self, "Export images", msg)))

    def _export(self) -> None:
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        placed = self.items(placed_only=True)
        if not placed:
            QMessageBox.information(self, "Nothing placed", "Place the sections first.")
            return
        unplaced = [it.number for it in self.items() if it.section.placement is None]
        if unplaced and QMessageBox.question(
                self, "Some sections are not placed",
                f"Section{'s' if len(unplaced) > 1 else ''} {', '.join(map(str, unplaced))} "
                "ticked but not placed will be left out. Go on?") != QMessageBox.Yes:
            return
        out = QFileDialog.getExistingDirectory(self, "Export into",
                                               str(self.settings.value("atlas/export_dir", str(self.folder))))
        if out:
            self.settings.setValue("atlas/export_dir", out)
            self.export(Path(out), placed, wait=False)

    def export(self, out: Path, placed: Optional[list] = None, wait: bool = True):
        """Measure and write what is ticked into `out` (every slide's placed sections, or the items given).
        With `wait`, here and now, returning the files."""
        placed = placed if placed is not None else self.items(placed_only=True)
        opts = self.options()
        want = (self.chk_out_csv.isChecked(), self.chk_out_labels.isChecked(), self.chk_out_qc.isChecked(),
                self.chk_out_cells.isChecked() and opts.cells)
        ch = self.cmb_channel.currentText()
        atlas, name = self.atlas, self.atlas_name
        entries = list(self.entries)
        spacing = self.sp_spacing.value() or A.estimate_spacing(placed)
        settings = self._series_settings()
        measured_key = self._measure_key(placed, opts)

        def work(progress):
            out.mkdir(parents=True, exist_ok=True)
            files = []
            if want[0] or want[3]:
                cells_out = [] if want[3] else None
                masks = []                                      # Cellpose's cells: each section's masks, with the table
                rows = A.measure_items(placed, atlas, opts, progress, cells_out=cells_out,
                                       on_masks=(lambda it, lab: masks.append(A.write_cell_masks(out, it, lab)))
                                       if cells_out is not None else None, stop=stop.is_set)
                self._measured = (measured_key, rows)           # the Plots tab takes them as they are
                if want[0]:
                    files.append(A.write_csv(rows, out / "atlas_regions.csv"))
                    if len(placed) > 1:
                        files.append(A.write_csv(A.series_totals(rows, spacing), out / "atlas_regions_totals.csv"))
                if cells_out is not None:
                    files.append(A.write_cells_csv(cells_out, out / "atlas_cells.csv"))
                    files += masks
            if want[1]:
                files += A.export_label_maps_items(out, placed, atlas, opts.label_um)
            if want[2]:
                files += export_overlays_items(out, placed, atlas, ch)
            extra = {"measure_options": asdict(opts), "plane": settings["plane"], "spacing_um": spacing}
            if len(entries) == 1:
                files.append(A.save_registration(out / REGISTRATION_FILE, entries[0].slide, entries[0].sections,
                                                 name, extra))
            else:
                for k, e in enumerate(entries, 1):
                    files.append(A.save_registration(out / f"slide{k}_{REGISTRATION_FILE}", e.slide, e.sections,
                                                     name, extra))
                files.append(A.save_series(out / A.SERIES_FILE, [e.folder for e in entries],
                                           {**settings, "measure_options": asdict(opts)},
                                           A.series_items(entries)))
            return files
        stop = threading.Event()
        if wait:
            return work(lambda a, b: None)
        dlg = self._measuring_dialog(len(placed), stop)

        def done(files):
            dlg.close()
            self.status.showMessage(f"{len(files)} files written to {out}", 15000)
            QMessageBox.information(self, "Exported", f"{len(files)} files written to\n{out}")

        def failed(msg):
            dlg.close()
            if msg == "cancelled" or stop.is_set():
                self.status.showMessage("Measuring canceled: nothing more was written", 10000)
                return
            QMessageBox.warning(self, "Export failed", msg)
        self._run(work, done, dlg, failed)
        return None

    def _measuring_dialog(self, n: int, stop: threading.Event) -> ProgressDialog:
        """The progress window of a measuring, with Cancel: `stop` set, the measuring ends at its next step (the
        sections under way finish the step they are in)."""
        dlg = ProgressDialog("Measuring the sections...", "Cancel", 0, n, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)

        def stopping():
            stop.set()
            dlg.setProperty("stopping", True)
            dlg.setLabelText("Stopping: the sections under way finish the step they are in...")
            dlg.setRange(0, 0)
            btn = dlg.findChild(QPushButton)
            if btn is not None:
                btn.setEnabled(False)
            dlg.show()                                          # (Qt hides it on Cancel)
        dlg.canceled.connect(stopping)
        return dlg

    # ---- the plots
    @staticmethod
    def _measure_key(placed: list, opts: A.MeasureOptions) -> str:
        """What a measuring depends on: the settings and each section's placement (changed: measured again)."""
        return repr((asdict(opts), [(it.slide_index, it.number, it.section.to_dict()) for it in placed]))

    def _plots(self) -> None:
        """Plots and summary: the measuring as Measure and export does it (or the last one, where nothing it
        depends on has changed since), shown in a Plots tab."""
        self.measured_rows(self._show_plots)

    def measured_rows(self, then) -> None:
        """then(rows, options, spacing) with the placed sections measured as Measure and export measures them -
        the last measuring where nothing it depends on has changed since, else measured now (a progress window).
        The Plots tab's and the 3-D explorer's coloring by a measure."""
        if self.atlas is None:
            QMessageBox.information(self, "No atlas", "Choose an atlas first.")
            return
        placed = self.items(placed_only=True)
        if not placed:
            QMessageBox.information(self, "Nothing placed", "Place the sections first.")
            return
        opts = self.options()
        key = self._measure_key(placed, opts)
        spacing = self.sp_spacing.value() or A.estimate_spacing(placed)
        if self._measured is not None and self._measured[0] == key:
            then(self._measured[1], opts, spacing)
            return
        atlas = self.atlas
        stop = threading.Event()
        dlg = self._measuring_dialog(len(placed), stop)

        def work(progress):
            return A.measure_items(placed, atlas, opts, progress, stop=stop.is_set)

        def done(rows):
            dlg.close()
            self._measured = (key, rows)
            then(rows, opts, spacing)

        def failed(msg):
            dlg.close()
            if msg == "cancelled" or stop.is_set():
                self.status.showMessage("Measuring canceled", 10000)
                return
            QMessageBox.warning(self, "Measuring failed", msg)
        self._run(work, done, dlg, failed)

    def _show_plots(self, rows: list, opts: A.MeasureOptions, spacing: float) -> None:
        from .results_window import ResultsPanel, stamp           # noqa: PLC0415 - matplotlib only when asked for
        source = stamp() + f", {self._series_name() or 'this series'}"
        if self._plots_panel is not None and self.tabs.indexOf(self._plots_panel) >= 0:
            self._plots_panel.measure_again = self._plots_again
            self._plots_panel.set_rows(rows, source, asdict(opts), spacing)
        else:
            self._plots_panel = ResultsPanel(rows, self.atlas, spacing, source, asdict(opts),
                                             measure_again=self._plots_again, folder=str(self.folder), parent=self)
            self.tabs.addTab(self._plots_panel, "Plots")
            self._plots_panel.closed.connect(self._plots_closed)
        self.tabs.setCurrentWidget(self._plots_panel)

    def _plots_again(self) -> None:
        self._measured = None
        self._plots()

    def _plots_closed(self) -> None:
        w, self._plots_panel = self._plots_panel, None
        if w is not None:
            i = self.tabs.indexOf(w)
            if i > 0:
                self.tabs.removeTab(i)
            w.deleteLater()

    # ================================================================ plumbing

    def _run(self, fn, on_done, dlg=None, on_fail=None, step=None) -> None:
        """`fn(progress)` on a worker thread; its progress shown in `dlg` and/or given to step(done, total) - at
        most every quarter second, and at each new step (total 0: a step begins, its count not yet known)."""
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Busy", "Wait for the job in progress to finish.")
            return
        w = Worker(fn)
        if dlg is not None or step is not None:
            shown = [0.0]

            def prog(a, b):
                # At most every quarter second (and the last): a window repaint per step holds up the job's
                # threads (the 3-D explorer's: 85 ms a step, see atlas3d.PROGRESS_EVERY_S).
                now = time.monotonic()
                if a < 0:                                       # a step begins (place_automatically): always shown
                    if step is not None:
                        step(a, b)
                    return
                if b <= 0 or a >= b or now - shown[0] >= 0.25:
                    shown[0] = now
                    if dlg is not None and not dlg.property("stopping"):   # (stopping: kept busy)
                        if b > 0:
                            dlg.setMaximum(b)
                            dlg.setValue(min(a, b))
                        else:
                            dlg.setRange(0, 0)
                    if step is not None:
                        step(a, b)
            w.progressed.connect(prog)
            if dlg is not None:
                dlg.show()
        w.finished_ok.connect(on_done)
        w.failed.connect(on_fail or (lambda msg: QMessageBox.warning(self, "Failed", msg)))
        self._worker = w
        w.start()

    def _changed(self) -> None:
        self._save_timer.start(1000)

    def _series_settings(self) -> dict:
        return {"plane": self.plane, "atlas": self.atlas_name, "spacing_um": self.sp_spacing.value()}

    def _save(self) -> None:
        """Each slide's registration beside its images; with more than one slide, the series beside the
        first slide's."""
        exc, self._write_error = getattr(self, "_write_error", None), None
        if exc is not None and not self._save_failed:            # the last writing failed (on its thread)
            self.status.showMessage(f"Could not save the registration beside the images: {exc}", 15000)
            self._save_failed = True
        try:
            series = len(self.entries) > 1 and self._series_path is not None
            for e in self.entries:
                extra = {"plane": self.plane, "finder": e.finder}
                if series:
                    extra["series"] = str(self._series_path)
                A.save_registration(e.folder / REGISTRATION_FILE, e.slide, e.sections, self.atlas_name, extra,
                                    writer=self._write_later)
            if self._series_path is not None:
                A.save_series(self._series_path, [e.folder for e in self.entries], self._series_settings(),
                              A.series_items(self.entries), writer=self._write_later)
        except Exception as exc:                                # noqa: BLE001
            if not self._save_failed:
                self.status.showMessage(f"Could not save the registration beside the images: {exc}", 15000)
            self._save_failed = True
            log.warning("atlas: could not save the registration: %s", exc)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_shown", False):
            self._shown = True
            # The pictures were fitted to views that had no size yet; fit them to the real ones.
            QTimer.singleShot(0, self.overview.fit)
            QTimer.singleShot(0, self.view.fit)
            QTimer.singleShot(1500, self.check_old_sections)    # a registration from an older version

    def _write_later(self, path: Path, obj) -> None:
        """Write the file on the window's writer thread, in turn (the last one asked for written last); a file
        asked for again before its turn is written once, as last asked."""
        with self._writes_lock:
            fresh = path not in self._writes
            self._writes[path] = obj
        if fresh:
            if self._writer is None:
                from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
                self._writer = ThreadPoolExecutor(1, thread_name_prefix="atlas-save")
            self._writer.submit(self._write_one, path)

    def _write_one(self, path: Path) -> None:
        with self._writes_lock:
            obj = self._writes.pop(path, None)
        if obj is None:
            return
        try:
            path.write_text(json.dumps(obj, indent=1))
        except Exception as exc:                                # noqa: BLE001 - told at the next save
            log.warning("atlas: could not save %s: %s", path, exc)
            self._write_error = exc

    def flush_saves(self) -> None:
        """Wait for the files asked to be written."""
        if self._writer is not None:
            self._writer.submit(lambda: None).result()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.status.showMessage("Wait for the job in progress to finish before closing", 6000)
            event.ignore()
            return
        check = getattr(self, "_old_check", None)
        if check is not None and check.isRunning():             # the check of the saved sections: let it end by
            for signal in (check.finished_ok, check.failed):    # itself, its answer no longer wanted
                try:
                    signal.disconnect()
                except (RuntimeError, TypeError):
                    pass
            _LEFT_RUNNING.append(check)
            check.finished.connect(lambda c=check: _LEFT_RUNNING.remove(c) if c in _LEFT_RUNNING else None)
        self._save_timer.stop()
        self._save()
        self.flush_saves()
        self.settings.setValue("atlas/display_channel", self.cmb_channel.currentText())
        for w in list(self._explorers):
            w.close()
        super().closeEvent(event)


def mask_outlines_rgba(lab: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Cells' masks (a label image, cell i labeled i + 1) as their outlines: (h, w, 4) 8-bit RGBA, clear but
    for each mask's edge pixels - green where `positive[i]`, else magenta (the rings' colors)."""
    lab = np.asarray(lab)
    edge = np.zeros(lab.shape, bool)
    if lab.shape[0] > 1:
        d = lab[:-1] != lab[1:]
        edge[:-1] |= d
        edge[1:] |= d
    if lab.shape[1] > 1:
        d = lab[:, :-1] != lab[:, 1:]
        edge[:, :-1] |= d
        edge[:, 1:] |= d
    edge &= lab > 0
    out = np.zeros(lab.shape + (4,), np.uint8)
    if edge.any():
        i = lab[edge].astype(np.int64) - 1
        yes = np.asarray(positive, bool)[np.minimum(i, max(len(positive) - 1, 0))] if len(positive) else np.zeros(len(i), bool)
        out[edge] = np.where(yes[:, None], np.array([[60, 230, 90, 255]], np.uint8),
                             np.array([[255, 60, 210, 255]], np.uint8))
    return out


def _qimage_rgba(rgba: np.ndarray) -> QImage:
    rgba = np.ascontiguousarray(rgba)
    return QImage(rgba.data, rgba.shape[1], rgba.shape[0], 4 * rgba.shape[1], QImage.Format_RGBA8888).copy()


def export_overlays(folder, slide: A.Slide, sections, atlas: A.Atlas, channel: str, um_per_px: float = 5.0) -> list:
    """export_overlays_items() for one slide's sections."""
    return export_overlays_items(folder, A.slide_items(slide, list(sections)), atlas, channel, um_per_px)


def export_overlays_items(folder, items: list, atlas: A.Atlas, channel: str, um_per_px: float = 5.0,
                          mode: str = "Outlines", strength: float = 1.0, caption: bool = True, fmt: str = "png",
                          progress=None, display: Optional[list] = None) -> list:
    """An image per section - the channel, the atlas over it (`mode` Outlines or Regions, `strength` its opacity,
    the outlines in LINE_RGB) - named by the section's number in the series; `fmt` png or tif(f); `caption`: the
    section's number, slide, position and the atlas written on it. `display` [(channel, color, gain), ...]: those
    channels merged in their colors instead, each from its 1-99.7 % of the section's tissue as the window shows it,
    its brightness slider's gain applied."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ext = "tif" if fmt.lower().startswith("tif") else "png"
    out = []
    todo = [it for it in items if it.section.enabled and it.section.placement is not None]
    for n, it in enumerate(todo, 1):
        s = it.section
        img, upx = A.section_image(it.slide, s, channel, um_per_px, margin_um=0.0)
        labels, _h, _u = A.section_labels(it.slide, s, atlas, upx)
        if display:
            planes, colours, ranges = [], [], []
            for ch, col, gain in display:
                im = img if ch == channel else A.section_image(it.slide, s, ch, um_per_px, margin_um=0.0)[0]
                pos = im[im > 0]
                pos = pos[::max(1, pos.size // 250_000)]
                lo, hi = np.percentile(pos, [1.0, 99.7]) if pos.size else (0.0, 1.0)
                planes.append(_scale(im, lo, hi).astype(np.float32))
                colours.append(col)
                ranges.append((0.0, 255.0 * gain))
            q = _qimage(composite_rgb8(planes, colours, ranges, labels, atlas, mode, strength, None, None,
                                       img.shape))                     # outlines drawn into the image, as in gray
        else:
            q = _qimage(overlay_rgb(A.to_uint8(img), labels, atlas, mode, strength))
        if caption:
            p = QPainter(q)
            f = QFont()
            f.setPixelSize(max(18, q.height() // 25))
            p.setFont(f)
            p.setPen(QColor(255, 255, 255))
            k = A.normal_axis(s.placement.plane)
            where = f"{('AP', 'DV', 'ML')[k]} {s.placement.centre[k] / 1000:.2f} mm"
            p.drawText(12, f.pixelSize() + 10, f"{it.number}    slide {it.slide_index}    {where}    {atlas.name}")
            p.end()
        path = folder / f"section_{it.number:03d}_overlay.{ext}"
        if ext == "tif":
            import tifffile                                     # noqa: PLC0415
            q = q.convertToFormat(QImage.Format_RGB888)
            arr = np.frombuffer(q.constBits(), np.uint8, q.sizeInBytes()).reshape(q.height(), q.bytesPerLine())
            arr = arr[:, :3 * q.width()].reshape(q.height(), q.width(), 3)
            px_per_cm = 1e4 / float(upx)
            tifffile.imwrite(str(path), arr, photometric="rgb", resolution=(px_per_cm, px_per_cm),
                             resolutionunit="CENTIMETER")
        else:
            q.save(str(path))
        out.append(path)
        if progress:
            progress(n, len(todo))
    return out


class _Tile(QLabel):
    """One cell's picture in the review: click to correct its call, double-click to go to it."""

    def __init__(self, on_click, on_double) -> None:
        super().__init__()
        self._click, self._double = on_click, on_double
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._click()

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._double()


class CellReview(QDialog):
    """The cells of the section shown, one small picture each, ringed green (positive) or magenta: nearest the
    threshold first, or the positives (weakest first), the negatives (strongest first), or those corrected. A click
    corrects a cell's call (kept in the registration, Section.cell_calls, and counted so in the tables); a click
    again puts it back to the threshold's. Double-click: the section view goes to the cell."""

    COLS, ROWS = 8, 5
    HALF_PX = 20                     # each picture: this many full-resolution pixels either side of the cell
    TILE = 112

    def __init__(self, win) -> None:
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Review cells")
        lay = QVBoxLayout(self)
        self.cmb_ch = QComboBox()
        self.cmb_ch.addItems(list(win._pos_channels()))
        self.cmb_order = QComboBox()
        self.cmb_order.addItems(["Nearest the threshold", "Positive, weakest first", "Negative, strongest first",
                                 "Corrected"])
        self.lbl = QLabel("")
        self.lbl.setObjectName("hint")
        b_prev, b_next = QPushButton("< Previous"), QPushButton("Next >")
        b_prev.clicked.connect(lambda: self._page_by(-1))
        b_next.clicked.connect(lambda: self._page_by(1))
        self.cmb_look = QComboBox()
        self.cmb_look.addItems(["Marker alone", "As displayed"])
        self.cmb_look.setToolTip("Marker alone: the marker channel in gray, every cell at the section's one brightness "
                                 "scale - faint and bright cells compare. As displayed: the section view's channels.")
        self.cmb_look.currentIndexChanged.connect(lambda _: self.refresh())
        lay.addWidget(row(QLabel("Marker"), self.cmb_ch, QLabel("Show"), self.cmb_order, self.cmb_look, b_prev,
                          b_next, stretch_last=False))
        grid = QGridLayout()
        grid.setSpacing(4)
        self.tiles = []
        for i in range(self.COLS * self.ROWS):
            t = _Tile(lambda i=i: self._toggle(i), lambda i=i: self._go_to(i))
            t.setFixedSize(self.TILE, self.TILE + 14)
            grid.addWidget(t, i // self.COLS, i % self.COLS)
            self.tiles.append(t)
        lay.addLayout(grid)
        lay.addWidget(self.lbl)
        hint = QLabel("Click a cell to correct its call (green: positive, magenta: not; a yellow corner: corrected "
                      "by eye); click again to give it back to the threshold. Double-click: go to it.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.page = 0
        self.cmb_ch.currentTextChanged.connect(lambda _: self._reset())
        self.cmb_order.currentIndexChanged.connect(lambda _: self._reset())
        self._reset()

    def _reset(self) -> None:
        self.page = 0
        self.refresh()

    def _page_by(self, d: int) -> None:
        n = len(self._order())
        last = max(0, (n - 1) // (self.COLS * self.ROWS))
        self.page = min(max(0, self.page + d), last)
        self.refresh()

    def _data(self):
        w = self.win
        ch = self.cmb_ch.currentText()
        cells = w._cells()
        sig = w._signals().get(ch, np.zeros(len(cells)))
        calls = w._positive_in().get(ch, np.zeros(len(cells), bool))
        k = w._thresholds().get(ch, (w.sp_pos_k.value(), False))[0] if len(cells) else w.sp_pos_k.value()
        return ch, cells, sig, calls, k

    def _order(self) -> np.ndarray:
        ch, cells, sig, calls, k = self._data()
        if not len(cells):
            return np.zeros(0, int)
        mode = self.cmb_order.currentIndex()
        if mode == 0:
            return np.argsort(np.abs(np.log(np.maximum(sig, 1e-3) / k)))
        if mode == 1:
            idx = np.flatnonzero(calls)
            return idx[np.argsort(sig[idx])]
        if mode == 2:
            idx = np.flatnonzero(~calls)
            return idx[np.argsort(-sig[idx])]
        idx = np.flatnonzero(calls != (sig >= k))
        return idx[np.argsort(sig[idx])]

    def _picture(self, j: int, ch: str, cells, sig, calls, k) -> QPixmap:
        w = self.win
        vs, vsec = w._view_of(w.current)
        r0, c0 = vsec.box[0], vsec.box[1]
        r, c = int(round(cells[j, 0])), int(round(cells[j, 1]))
        hp = self.HALF_PX
        if self.cmb_look.currentIndex() == 0:                          # the marker alone, gray, one scale
            crop = vs.crop(ch, r0 + r - hp, r0 + r + hp + 1, c0 + c - hp, c0 + c + hp + 1, 1)
            g = _scale(crop, *w._disp_range(ch))
            rgb = np.repeat(g[..., None], 3, -1)
        else:
            greys = {}
            for dch in w._display_channels():
                crop = vs.crop(dch, r0 + r - hp, r0 + r + hp + 1, c0 + c - hp, c0 + c + hp + 1, 1)
                greys[dch] = _scale(crop, *w._disp_range(dch))
            planes, colours, ranges = w._display_planes(w._sec_cache[2], greys)
            rgb = composite_rgb8(planes, colours, ranges, None, None, "Off", 0.0, None, None,
                                 next(iter(greys.values())).shape)
        q = _qimage(rgb).scaled(self.TILE, self.TILE, Qt.KeepAspectRatio, Qt.FastTransformation)
        pnt = QPainter(q)
        pnt.setRenderHint(QPainter.Antialiasing, True)
        f = q.width() / (2 * hp + 1)
        pnt.setPen(QPen(QColor(60, 230, 90) if calls[j] else QColor(255, 60, 210), 2.0))
        pnt.setBrush(Qt.NoBrush)
        pnt.drawEllipse(QPointF((hp + 0.5) * f, (hp + 0.5) * f), 4.2 * f, 4.2 * f)
        if bool(calls[j]) != bool(sig[j] >= k):                       # corrected by eye
            pnt.setPen(Qt.NoPen)
            pnt.setBrush(QColor(255, 215, 0))
            pnt.drawPolygon([QPointF(q.width() - 14, 0), QPointF(q.width(), 0), QPointF(q.width(), 14)])
        pnt.setPen(QColor(235, 235, 235))
        pnt.drawText(QPointF(4, q.height() - 4), f"{sig[j]:.1f}x")
        pnt.end()
        return QPixmap.fromImage(q)

    def refresh(self) -> None:
        ch, cells, sig, calls, k = self._data()
        order = self._order()
        per = self.COLS * self.ROWS
        self._shown = order[self.page * per:(self.page + 1) * per]
        for t in self.tiles:
            t.clear()
        for i, j in enumerate(self._shown):
            try:
                self.tiles[i].setPixmap(self._picture(int(j), ch, cells, sig, calls, k))
            except Exception as exc:  # noqa: BLE001 - a cell at the slide's edge
                log.debug("review: cell %d not drawn: %s", j, exc)
        n_pos = int(np.asarray(calls).sum())
        n_fix = int((np.asarray(calls) != (sig >= k)).sum()) if len(cells) else 0
        pages = max(1, -(-len(order) // per))
        self.lbl.setText(f"Section {self.win._number(self.win.current)}, {ch}: {n_pos} of {len(cells)} positive "
                         f"at {k:g}x noise; {n_fix} corrected by eye.   Page {self.page + 1} of {pages}.")

    def _toggle(self, i: int) -> None:
        if i >= len(getattr(self, "_shown", [])):
            return
        j = int(self._shown[i])
        ch, cells, sig, calls, k = self._data()
        r, c = float(cells[j, 0]), float(cells[j, 1])
        sec = self.win.current
        keep = [e for e in sec.cell_calls if not (e[2] == ch and (e[0] - r) ** 2 + (e[1] - c) ** 2
                                                  <= A.CALL_MATCH_PX ** 2)]
        want = not bool(calls[j])
        if want != bool(sig[j] >= k):                                  # differs from the threshold's: kept
            keep.append([r, c, ch, int(want)])
        sec.cell_calls = keep
        self.win._save()
        self.win._redraw_section()
        self.refresh()

    def _go_to(self, i: int) -> None:
        if i >= len(getattr(self, "_shown", [])):
            return
        j = int(self._shown[i])
        cells = self.win._cells()
        f = self.win.slide.um_per_px / self.win._sec_cache[2]
        v = self.win.view
        want = 4.0
        v.zoom_by(want / max(v.scale_factor(), 1e-6))
        v.centerOn(cells[j, 1] * f, cells[j, 0] * f)
        self.win._detail_timer.start(0)


def open_atlas_window(parent, folder, explore: bool = True) -> Optional[AtlasWindow]:
    """Open the atlas window on the scan in `folder`, reporting any problem to the user. `explore`: a series
    opened again with every section placed shows the brain in 3D too (explore_if_placed) - not after a scan,
    which places the sections and rebuilds the brain itself."""
    found = stitched_folder(folder)
    if found is None:
        QMessageBox.warning(parent, "Register sections to an atlas",
                            f"No stitched images (stitched_ch*.tif) in\n{folder}\n\nChoose the folder of one "
                            "scanned area.")
        return None
    try:
        w = AtlasWindow(found, parent)
    except Exception as exc:                                    # noqa: BLE001
        log.exception("atlas: could not open the window")
        QMessageBox.warning(parent, "Could not open", str(exc))
        return None
    w.show()
    if explore:
        QTimer.singleShot(0, w.explore_if_placed)
    return w
