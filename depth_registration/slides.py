"""Which pieces on a slide belong to which section: one network reads a whole slide overview and gives each tissue
pixel its section, however far apart a section's pieces lie (slide_seg.onnx; centre voting as Panoptic-DeepLab).

Input: a slide overview (one channel, nuclear stain, any units; glass darker than tissue) and its pixel size. Output:
a section map on the same grid, -1 for glass and 0, 1, ... for the sections. Trained on synthetic slides of split,
torn and damaged sections and on lab slides with their true grouping; two different sections never touch on the
glass, so a connected piece of tissue goes wholly to one section (except sections touching on the slide).
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from .models import models_dir

PX_UM = 25.0                     # the network's pixel size
OFFSET_SCALE = 100.0             # offsets are in units of this many pixels

_SESS: dict = {}
_LOCK = threading.Lock()


def _session(threads: int = 0, device: Optional[str] = None):
    """One session per device ("cpu" / "cuda"; None: place.DEVICE, i.e. $DEPTH_DEVICE or "cpu")."""
    from . import device as dev
    if device is None:
        from . import place
        device = place.DEVICE
    device = dev.resolve(device)
    with _LOCK:
        if device not in _SESS:
            _SESS[device] = dev.session(models_dir() / "slide_seg.onnx", threads, device, fixed_shape=False)
        return _SESS[device]


def normalise(img: np.ndarray) -> np.ndarray:
    """Glass (the median) at 0, the bright tissue's level (99.5th percentile) at 1, clipped to [-0.5, 3]."""
    img = np.asarray(img, np.float32)
    sub = img[::4, ::4]
    lo, hi = np.percentile(sub, 50), np.percentile(sub, 99.5)
    return np.clip((img - lo) / max(hi - lo, 1e-6), -0.5, 3.0).astype(np.float32)


def _outline_contacts(sec: np.ndarray) -> np.ndarray:
    """(section, neighbour + 1) counts over 4-neighbour pixel pairs along each section's outline; column 0 = glass."""
    pairs = []
    for a, b in ((sec[1:], sec[:-1]), (sec[:-1], sec[1:]), (sec[:, 1:], sec[:, :-1]), (sec[:, :-1], sec[:, 1:])):
        d = (a >= 0) & (a != b)
        pairs.append(np.stack([a[d], b[d]], 1))
    p = np.concatenate(pairs).astype(np.int64)
    n = int(sec.max()) + 1
    cnt = np.zeros((n, n + 1), np.int64)
    np.add.at(cnt, (p[:, 0], p[:, 1] + 1), 1)
    return cnt


def instances(pred: np.ndarray, tissue_thr: float = 0.5, heat_thr: float = 0.2, nms_px: int = 41,
              min_px: int = 600, max_vote_px: float = 60.0, piece_erode: Optional[int] = 1, split_share: float = 0.2,
              split_border: float = 0.5, enclosed: Optional[float] = 0.5) -> np.ndarray:
    """The section map (int16, -1 glass) from the network's output (4, H, W: tissue logit, centre-heatmap logit, row
    and column offset to the section's centre): centres = heatmap peaks; each tissue pixel goes to the centre nearest
    where it votes; tissue whose vote is far from every centre becomes a section of its own per connected piece. Each
    connected piece (the mask shrunk by piece_erode px) then goes wholly to the section most of it went to - except a
    piece several sections each hold >= split_share of, every two with a border between them shorter than
    split_border x sqrt(the smaller one's px): sections touching on the slide. Sections never lie inside one
    another, so (unless enclosed is None) a section whose outline borders another section for >= enclosed of its
    length joins it, smallest first; sections under min_px are debris (glass). (The section-registration package's
    slide_model.instances.)"""
    tis = pred[0] >= np.log(tissue_thr / (1 - tissue_thr))
    tis = ndi.binary_opening(tis, iterations=1)
    heat = 1 / (1 + np.exp(-np.clip(pred[1], -50, 50)))
    peaks = (heat == ndi.maximum_filter(heat, size=nms_px)) & (heat >= heat_thr)
    cy, cx = np.nonzero(peaks)
    out = np.full(tis.shape, -1, np.int16)
    ys, xs = np.nonzero(tis)
    if len(ys) == 0:
        return out
    vy = ys + pred[2][ys, xs] * OFFSET_SCALE
    vx = xs + pred[3][ys, xs] * OFFSET_SCALE
    n = 0
    if len(cy):
        j = np.empty(len(ys), np.int64)
        dmin = np.empty(len(ys))
        for s in range(0, len(ys), 200000):
            dd = (vy[s:s + 200000, None] - cy[None]) ** 2 + (vx[s:s + 200000, None] - cx[None]) ** 2
            j[s:s + 200000], dmin[s:s + 200000] = dd.argmin(1), dd.min(1)
        near = dmin <= max_vote_px ** 2
        out[ys[near], xs[near]] = j[near]
        n = len(cy)
    rest = tis & (out < 0)
    lab, k = ndi.label(rest)
    out[rest] = lab[rest] - 1 + n
    if piece_erode is not None:
        core = ndi.binary_erosion(tis, iterations=piece_erode) if piece_erode else tis
        lab, k = ndi.label(core)
        if k:
            o = out[core].astype(np.int64)
            cnt = np.zeros((k + 1, int(o.max()) + 1), np.int64)
            np.add.at(cnt, (lab[core], o), 1)
            sec_of = cnt.argmax(1)
            core_sec = np.where(core, sec_of[lab], -1)
            for i, sl in enumerate(ndi.find_objects(lab), 1):
                many = np.nonzero(cnt[i] >= split_share * cnt[i].sum())[0]
                if len(many) < 2:                                   # (one section on the slide, or in the piece)
                    continue
                m = lab[sl] == i
                o = out[sl]
                parts = [m & (o == s) for s in many]
                short = True
                for x in range(len(many)):
                    for y in range(x + 1, len(many)):
                        a, b = parts[x], parts[y]
                        border = (a[1:] & b[:-1]).sum() + (a[:-1] & b[1:]).sum() + (a[:, 1:] & b[:, :-1]).sum() +                             (a[:, :-1] & b[:, 1:]).sum()
                        short &= bool(border < split_border * np.sqrt(min(cnt[i, many[x]], cnt[i, many[y]])))
                if short:
                    cs = core_sec[sl]
                    for s, p in zip(many, parts):
                        cs[p] = s
            d, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
            near = tis & (d <= piece_erode + 1)
            out[near] = core_sec[iy[near], ix[near]]
    if enclosed is not None:
        while out.max() >= 1:
            cnt = _outline_contacts(out)
            size = np.bincount(out[out >= 0], minlength=cnt.shape[0])
            frac = cnt[:, 1:] / np.maximum(cnt.sum(1, keepdims=True), 1)
            np.fill_diagonal(frac, 0)
            t = frac.argmax(1)
            cand = [s for s in np.argsort(size) if size[s] and frac[s, t[s]] >= enclosed and size[s] < size[t[s]]]
            if not cand:
                break
            out[out == cand[0]] = t[cand[0]]
    ids, counts = np.unique(out[out >= 0], return_counts=True)
    keep = ids[counts >= min_px]
    lut = np.full(int(out.max()) + 2, -1, np.int16)
    lut[keep] = np.arange(len(keep))
    return lut[out]


def section_map(overview: np.ndarray, um_per_px: float, threads: int = 0, device: Optional[str] = None) -> np.ndarray:
    """The section of each pixel of a slide overview (int16, its shape; -1 glass). `um_per_px`: the overview's
    pixel size (the network reads it at 25 um/px; the map is taken back to the overview's grid). `device`: "cpu",
    "cuda" or "auto" (None: place.DEVICE)."""
    img = np.asarray(overview, np.float32)
    z = um_per_px / PX_UM
    x = normalise(ndi.zoom(img, z, order=1) if abs(z - 1) > 1e-3 else img)
    h, w = x.shape
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    xp = np.pad(x, ((0, H - h), (0, W - w)))[None, None]
    pred = _session(threads, device).run(None, {"image": xp})[0][0, :, :h, :w]
    sec = instances(pred)
    if sec.shape == img.shape:
        return sec
    rows = np.minimum((np.arange(img.shape[0]) + 0.5) * h / img.shape[0], h - 1).astype(int)
    cols = np.minimum((np.arange(img.shape[1]) + 0.5) * w / img.shape[1], w - 1).astype(int)
    return sec[np.ix_(rows, cols)]
