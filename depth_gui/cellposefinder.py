"""Cells found by Cellpose (Stringer, Pachitariu et al.), where the user has installed it: an alternative to the
window's own Nuclei and Spots finders, for images in which single cells are resolved (10x, 20x and finer).

Cellpose is no part of DEPTH's install (it brings PyTorch, some gigabytes with a GPU's): the window offers to install
it when it is first chosen (cellposeinstall.py). Either line works here - Cellpose 3 (the `nuclei` and `cyto3`
models; light, usable without a GPU) or Cellpose 4 (Cellpose-SAM, one model for nuclei and cell bodies; wants a GPU) -
whichever is found. Nothing of Cellpose or PyTorch is imported until cells are asked for.

A section costs seconds with a GPU and minutes without, so what Cellpose found is kept: in memory, and on disk
(~/.depth/cellpose_cache) under the image's own content and the settings - asked again, nothing is run.

What is kept is each cell's centre and the cells' masks - a label image, cell i of the centres labelled i + 1 -
so that a cell can be drawn by its outline and a marker measured inside it (find_masks, masks).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

WHATS = ("nuclei", "cells")             # what to find: nuclei (a nuclear stain), or cell bodies (a marker filling the cell)
DEFAULT_UM = {"nuclei": 8.0, "cells": 15.0}     # a typical diameter of each, the window's starting value
MIN_DIAMETER_PX = 4.0                   # Cellpose is given no diameter under this: the image is enlarged no further
CACHE_MAX_FILES = 4000                  # the disk cache's size: the oldest go beyond this

_LOCK = threading.Lock()                # one Cellpose run at a time (a model's memory, and every core, is its own)
_MODELS: dict = {}
_MEM: dict = {}                        # key -> centres
_LAB: OrderedDict = OrderedDict()       # key -> label image, the last few only (a 10x section's is 100s of MB)
LAB_KEPT = 2


def installed_version() -> Optional[str]:
    """Cellpose's version where it is installed, else None - without importing it."""
    try:
        if importlib.util.find_spec("cellpose") is None:
            return None
        return importlib.metadata.version("cellpose")
    except Exception:  # noqa: BLE001 - a broken install is no install
        return None


def major() -> int:
    v = installed_version() or "0"
    try:
        return int(v.split(".")[0])
    except ValueError:
        return 0


def describe() -> str:
    """One line on what is installed, for the window."""
    v = installed_version()
    if v is None:
        return "Cellpose is not installed"
    return f"Cellpose {v}" + (" (Cellpose-SAM)" if major() >= 4 else " (nuclei and cyto3 models)")


def cache_dir() -> Path:
    return Path(os.environ.get("DEPTH_CELLPOSE_CACHE") or Path.home() / ".depth" / "cellpose_cache")


def _key(img: np.ndarray, um_per_px: float, what: str, diameter_um: float) -> str:
    h = hashlib.blake2b(digest_size=16)
    a = np.ascontiguousarray(img)
    h.update(repr((a.shape, str(a.dtype), round(float(um_per_px), 4), what, round(float(diameter_um), 2),
                   installed_version(), "masks")).encode())
    h.update(a.data)
    return h.hexdigest()


def kept(img: np.ndarray, um_per_px: float, what: str, diameter_um: float) -> Optional[np.ndarray]:
    """What Cellpose found in this image with these settings, if it is kept (memory, disk); else None."""
    what, diameter_um = _settings(what, diameter_um)
    return _kept(_key(img, um_per_px, what, diameter_um))


def _kept(key: str) -> Optional[np.ndarray]:
    if key in _MEM:
        return _MEM[key]
    f = cache_dir() / f"{key}.npz"
    if f.exists():
        try:
            with np.load(f) as z:
                rc = z["rc"]
            _MEM[key] = rc
            return rc
        except Exception as exc:  # noqa: BLE001 - a torn file: found again
            log.debug("cellpose cache %s: %s", f.name, exc)
    return None


def _settings(what: str, diameter_um: float) -> tuple:
    what = what if what in WHATS else "nuclei"
    return what, float(diameter_um) or DEFAULT_UM[what]


def key_of(img: np.ndarray, um_per_px: float, what: str = "nuclei", diameter_um: float = 0.0) -> str:
    """The name under which this image's cells with these settings are kept: for masks()."""
    what, diameter_um = _settings(what, diameter_um)
    return _key(np.asarray(img), um_per_px, what, diameter_um)


def _remember(key: str, lab: np.ndarray) -> None:
    _LAB[key] = lab
    _LAB.move_to_end(key)
    while len(_LAB) > LAB_KEPT:
        _LAB.popitem(last=False)


def masks(key: str) -> Optional[np.ndarray]:
    """The kept label image under `key` (key_of): 0 no cell, i + 1 the cell at row i of the centres. None where
    it is not kept."""
    lab = _LAB.get(key)
    if lab is not None:
        _LAB.move_to_end(key)
        return lab
    f = cache_dir() / f"{key}.npz"
    if not f.exists():
        return None
    try:
        with np.load(f) as z:
            lab = z["masks"]
    except Exception as exc:  # noqa: BLE001
        log.debug("cellpose cache %s: %s", f.name, exc)
        return None
    _remember(key, lab)
    return lab


def _keep(key: str, rc: np.ndarray, lab: np.ndarray) -> None:
    if len(_MEM) > 400:
        _MEM.clear()
    _MEM[key] = rc
    _remember(key, lab)
    try:
        d = cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.tmp.npz"
        np.savez_compressed(tmp, rc=rc, masks=lab)
        os.replace(tmp, d / f"{key}.npz")
        files = sorted(d.glob("*.npz"), key=lambda p: p.stat().st_mtime)
        for old in files[:max(0, len(files) - CACHE_MAX_FILES)]:
            old.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001 - kept in memory all the same
        log.debug("cellpose cache: %s", exc)


def gpu_available() -> bool:
    """Whether Cellpose would run on a GPU here (imports PyTorch)."""
    try:
        from cellpose import core  # noqa: PLC0415
        return bool(core.use_gpu())
    except Exception:  # noqa: BLE001
        return False


def _model(what: str):
    """The model for `what`, made once: Cellpose 4's one model for both; Cellpose 3's nuclei or cyto3."""
    from cellpose import models  # noqa: PLC0415
    gpu = gpu_available()
    if major() >= 4:
        key = ("sam", gpu)
        if key not in _MODELS:
            _MODELS[key] = models.CellposeModel(gpu=gpu)
    else:
        key = ("nuclei" if what == "nuclei" else "cyto3", gpu)
        if key not in _MODELS:
            _MODELS[key] = models.CellposeModel(gpu=gpu, model_type=key[0])
    return _MODELS[key]


def centres(masks: np.ndarray) -> np.ndarray:
    """Each labelled cell's centre of mass: (N, 2) row, column."""
    masks = np.asarray(masks)
    n = int(masks.max()) if masks.size else 0
    if n == 0:
        return np.zeros((0, 2))
    flat = masks.ravel()
    count = np.bincount(flat, minlength=n + 1).astype(float)
    rows, cols = np.divmod(np.arange(flat.size), masks.shape[1])
    r = np.bincount(flat, weights=rows, minlength=n + 1)
    c = np.bincount(flat, weights=cols, minlength=n + 1)
    ok = count[1:] > 0
    return np.stack([r[1:][ok] / count[1:][ok], c[1:][ok] / count[1:][ok]], axis=1)


def compact(masks_: np.ndarray) -> tuple:
    """Cellpose's label image as it is kept: (centres (N, 2), labels) with cell i of the centres labelled i + 1
    (a label Cellpose left out closes up), in the smallest whole-number type that holds them."""
    masks_ = np.asarray(masks_)
    n = int(masks_.max()) if masks_.size else 0
    rc = centres(masks_)
    if n == 0:
        return rc, np.zeros(masks_.shape, np.uint16)
    present = np.bincount(masks_.ravel(), minlength=n + 1)[1:] > 0
    lut = np.zeros(n + 1, np.uint16 if len(rc) < 65535 else np.uint32)
    lut[1:][present] = np.arange(1, int(present.sum()) + 1)
    return rc, lut[masks_]


def areas(lab: np.ndarray, n: int) -> np.ndarray:
    """Each of the n cells' area in a label image, in pixels."""
    return np.bincount(np.asarray(lab).ravel(), minlength=n + 1)[1:n + 1]


def find(img: np.ndarray, um_per_px: float, what: str = "nuclei", diameter_um: float = 0.0) -> np.ndarray:
    """The cells Cellpose finds in `img` (one channel): (N, 2) row, column centres. `what`: "nuclei" or "cells";
    `diameter_um` their typical diameter (0: the default for `what`). Kept: the same image and settings again cost
    nothing. Raises RuntimeError where Cellpose is not installed."""
    return _found(img, um_per_px, what, diameter_um)[1]


def find_masks(img: np.ndarray, um_per_px: float, what: str = "nuclei", diameter_um: float = 0.0) -> tuple:
    """find(), and the cells' masks: (centres (N, 2), label image - cell i labelled i + 1; None where it could
    not be kept and is no longer in memory)."""
    key, rc = _found(img, um_per_px, what, diameter_um)
    return rc, (masks(key) if key else np.zeros(np.shape(img)[:2], np.uint16))


def _found(img: np.ndarray, um_per_px: float, what: str, diameter_um: float) -> tuple:
    what, diameter_um = _settings(what, diameter_um)
    img = np.asarray(img)
    if img.ndim != 2 or img.shape[0] < 2 or img.shape[1] < 2:
        return "", np.zeros((0, 2))
    if installed_version() is None:
        raise RuntimeError("Cellpose is not installed")
    key = _key(img, um_per_px, what, diameter_um)
    got = _kept(key)
    if got is not None:
        return key, got
    with _LOCK:
        if key in _MEM:                                         # found while this call waited its turn
            return key, _MEM[key]
        model = _model(what)
        d_px = max(MIN_DIAMETER_PX, diameter_um / max(float(um_per_px), 1e-6))
        x = np.asarray(img, np.float32)
        if major() >= 4:
            out = model.eval(x, diameter=d_px)
        else:
            out = model.eval(x, diameter=d_px, channels=[0, 0])
        rc, lab = compact(out[0])
    _keep(key, rc, lab)
    return key, rc
