"""Microscope image files read into channels: what the import (importing.py) turns into slides.

One call lists what a file holds (`scenes`: a file can carry several images - the scenes of a slide scanner's file,
the positions of an acquisition), another reads one of them (`read`) as {channel name: 2-D array} with its pixel
size. Z-stacks are projected (the brightest value through the stack), a time series gives its first frame, and an
RGB image its red, green and blue.

Formats, and the package that reads each (all optional but tifffile and Pillow; a missing one is named in the error):

  TIFF, OME-TIFF, ImageJ, BigTIFF, Zeiss LSM, Hamamatsu NDPI, Aperio SVS, Leica SCN, PerkinElmer QPTIFF   tifffile
  PNG, JPEG, BMP                                                                                           Pillow
  Zeiss CZI                                                                                    pylibCZIrw, or czifile
  Nikon ND2                                                                                                 nd2
  Leica LIF                                                                                                 readlif
  Olympus/Evident VSI, Zeiss ZVI, and the slide scanners' formats again                                     slideio
  anything else Bio-Formats reads (Olympus OIR/OIB, Imaris IMS, DeltaVision, ...)             bioio + its plugins
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("depth")

TIFF_SUFFIXES = (".tif", ".tiff", ".btf", ".tf8", ".lsm", ".ndpi", ".svs", ".scn", ".qptiff")
PLAIN_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
OTHER_SUFFIXES = (".czi", ".nd2", ".lif", ".vsi", ".zvi", ".oir", ".oib", ".ims", ".dv", ".mrxs", ".afi")
SUFFIXES = TIFF_SUFFIXES + PLAIN_SUFFIXES + OTHER_SUFFIXES

RGB_NAMES = ("red", "green", "blue")
_NOT_SLIDES = ("thumbnail", "label", "macro", "overview", "map")     # a scanner file's extra pictures


class NoReader(Exception):
    """No installed package reads this file; the message says which to install."""


@dataclass
class Scene:
    """One image in a file."""
    index: int
    name: str
    shape: tuple                                  # (rows, columns) at full resolution
    channels: list = field(default_factory=list)  # names, in the file's order
    um_per_px: Optional[float] = None
    rgb: bool = False
    planes: int = 1                               # the z-stack's depth (projected when read)
    reader: str = ""


def suffix_of(path) -> str:
    """The file's kind: its suffix in lower case (.ome.tif counts as .tif)."""
    return Path(path).suffix.lower()


def supported(path) -> bool:
    return suffix_of(path) in SUFFIXES


# ---------------------------------------------------------------------------------------------- shared pieces

def clean_names(names, n: int) -> list:
    """`n` channel names fit for file names, none twice: the file's own where it gives them, c1, c2, ... where not."""
    out = []
    for i in range(n):
        raw = str(names[i]).strip() if names is not None and i < len(names) and names[i] is not None else ""
        name = re.sub(r"[^0-9A-Za-z+\-]+", "-", raw).strip("-")[:24] or f"c{i + 1}"
        base, k = name, 2
        while name in out:
            name = f"{base}-{k}"
            k += 1
        out.append(name)
    return out


def shrink_mean(a: np.ndarray, k: int) -> np.ndarray:
    """A 2-D image at 1/k of its size: the mean of each k x k block (the ragged edge left off)."""
    k = int(k)
    if k <= 1:
        return a
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    if h == 0 or w == 0:
        return a
    m = a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3), dtype=np.float64)
    return np.rint(m).astype(a.dtype) if np.issubdtype(a.dtype, np.integer) else m.astype(a.dtype)


def to_channels(arr: np.ndarray, axes: str, names=None) -> tuple:
    """An array with named axes as ({channel: 2-D array}, rgb?): the first time point, the brightest value through
    Z, colour samples as red, green and blue; an axis of no known meaning is read as the channels if there are
    none, else its first entry is taken."""
    arr = np.asarray(arr)
    axes = list(axes.upper())
    if len(axes) != arr.ndim:
        raise ValueError(f"an image of shape {arr.shape} with axes {''.join(axes)}")

    def drop(ax, how):
        nonlocal arr
        i = axes.index(ax)
        arr = arr.max(axis=i) if how == "max" else np.take(arr, 0, axis=i)
        axes.pop(i)

    for ax in list(axes):                                       # axes of length 1 first: nothing to decide
        if ax not in "YX" and arr.shape[axes.index(ax)] == 1:
            drop(ax, "first")
    if "T" in axes:
        drop("T", "first")
    if "Z" in axes:
        drop("Z", "max")
    if "S" in axes and arr.shape[axes.index("S")] not in (3, 4):   # not colour samples after all
        axes[axes.index("S")] = "C" if "C" not in axes else "Q"
    for ax in [a for a in axes if a not in "YXCS"]:
        if "C" not in axes and "S" not in axes and arr.shape[axes.index(ax)] <= 16:
            axes[axes.index(ax)] = "C"
        else:
            drop(ax, "first")
    if "S" in axes and "C" in axes:                             # colour images in channels: each channel's grey
        i = axes.index("S")
        arr = arr[..., :3].mean(axis=i) if i == arr.ndim - 1 else np.take(arr, [0, 1, 2], axis=i).mean(axis=i)
        arr = np.rint(arr).astype(np.uint16)
        axes.pop(i)
    if "S" in axes:
        arr = np.moveaxis(arr, [axes.index("Y"), axes.index("X"), axes.index("S")], [0, 1, 2])
        return {n: arr[..., i] for i, n in enumerate(RGB_NAMES)}, True
    if "C" in axes:
        arr = np.moveaxis(arr, [axes.index("C"), axes.index("Y"), axes.index("X")], [0, 1, 2])
        names = clean_names(names, arr.shape[0])
        return {n: arr[i] for i, n in enumerate(names)}, False
    arr = np.moveaxis(arr, [axes.index("Y"), axes.index("X")], [0, 1])
    return {clean_names(names, 1)[0] if names else "gray": arr}, False


def _counts(axes: str, shape, names=None) -> tuple:
    """(channel names, rgb?, planes) an image of these axes will give - to_channels' answer without the pixels."""
    size = dict(zip(axes.upper(), shape))
    planes = int(size.get("Z", 1))
    if size.get("S", 0) in (3, 4) and size.get("C", 1) == 1:
        return list(RGB_NAMES), True, planes
    n = size.get("C", 0)
    if not n and size.get("S", 0) not in (0, 3, 4):
        n = size["S"]
    if not n:
        other = [v for k, v in size.items() if k not in "YXCSTZ" and v > 1]
        n = other[0] if other and other[0] <= 16 else 1
    if n == 1 and not names:
        return ["gray"], False, planes
    return clean_names(names, int(n)), False, planes


# ---------------------------------------------------------------------------------------------- TIFF and its kin

def _series_index(tf, series) -> int:
    """Which of the file's images this is (the OME description lists them in the same order)."""
    for i, s in enumerate(tf.series):
        if s is series:
            return i
    return 0


def _tiff_pixel_size(tf, series) -> Optional[float]:
    """Micrometres per pixel a TIFF says it has: OME, our own description, ImageJ, Aperio, then the resolution tags."""
    page = series.pages[0] if len(series.pages) else tf.pages[0]
    desc = ""
    try:
        desc = page.description or ""
    except Exception:                                           # noqa: BLE001
        pass
    try:
        if tf.is_ome and tf.ome_metadata:
            images = re.findall(r"<Pixels\b[^>]*>", tf.ome_metadata)
            tag = images[min(_series_index(tf, series), len(images) - 1)] if images else ""
            m = re.search(r'PhysicalSizeX="([0-9.eE+\-]+)"', tag)
            if m:
                unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', tag)
                scale = {"nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}.get(unit.group(1) if unit else "µm", 1.0)
                return float(m.group(1)) * scale
    except Exception as exc:                                    # noqa: BLE001
        log.debug("OME pixel size: %s", exc)
    for key in ("fathomscan", "depth"):
        if f'"{key}"' in desc:
            try:
                import json                                     # noqa: PLC0415
                v = json.loads(desc)[key].get("um_per_px")
                if v:
                    return float(v)
            except Exception:                                   # noqa: BLE001
                pass
    m = re.search(r"MPP\s*=\s*([0-9.]+)", desc)                 # Aperio
    if m:
        return float(m.group(1))
    try:
        tags = page.tags
        if "XResolution" in tags:
            num, den = tags["XResolution"].value
            if num and den:
                per_unit = den / num
                unit = int(tags["ResolutionUnit"].value) if "ResolutionUnit" in tags else 1
                ij = tf.imagej_metadata or {}
                if tf.is_imagej and str(ij.get("unit", "")).lower() in ("micron", "um", "µm", "\\u00b5m"):
                    return float(per_unit)
                if unit == 3:
                    return float(per_unit * 1e4)
                if unit == 2 and per_unit * 25400.0 < 100.0:    # 72 or 96 dpi says nothing of the specimen
                    return float(per_unit * 25400.0)
    except Exception as exc:                                    # noqa: BLE001
        log.debug("TIFF pixel size: %s", exc)
    return None


def _tiff_names(tf, series, n: int):
    try:
        if tf.is_ome and tf.ome_metadata:
            blocks = re.split(r"<Image\b", tf.ome_metadata)[1:]
            if blocks:
                block = blocks[min(_series_index(tf, series), len(blocks) - 1)]
                names = re.findall(r'<Channel\b[^>]*?\bName="([^"]*)"', block)
                if len(names) == n:
                    return names
        pages = list(series.pages)[:n] if len(series.pages) >= n else []
        own = [re.search(r"<Name>([^<]+)</Name>", getattr(pg, "description", "") or "") if pg is not None else None
               for pg in pages]                                 # PerkinElmer/Akoya QPTIFF: a name on each page
        if n and len(own) == n and all(own) and "PerkinElmer-QPI" in (pages[0].description or ""):
            return [m.group(1) for m in own]
        scn = getattr(tf, "scn_metadata", None) if getattr(tf, "is_scn", False) else None
        if scn:                                                 # Leica SCN: the channels of this image
            for block in re.split(r"<image\b", scn)[1:]:
                found = re.findall(r'<channel\b[^>]*?\bname="([^"]*)"', block)
                if len(found) == n and str(getattr(series, "name", "")) in block:
                    return found
        ij = tf.imagej_metadata or {}
        labels = ij.get("Labels")
        if labels and len(labels) >= n and len(set(labels[:n])) == n:
            return list(labels[:n])
    except Exception as exc:                                    # noqa: BLE001
        log.debug("TIFF channel names: %s", exc)
    return None


def _tiff_series(tf) -> list:
    """The file's images, a scanner's thumbnail, label and macro pictures left out."""
    keep = [s for s in tf.series if not any(w in str(getattr(s, "name", "")).lower() for w in _NOT_SLIDES)]
    return keep or list(tf.series)


def _tiff_scenes(path) -> list:
    import tifffile                                             # noqa: PLC0415
    out = []
    with tifffile.TiffFile(str(path)) as tf:
        for k, s in enumerate(_tiff_series(tf)):
            axes = s.axes
            size = dict(zip(axes, s.shape))
            names, rgb, planes = _counts(axes, s.shape, None)
            if not rgb:
                names = clean_names(_tiff_names(tf, s, len(names)), len(names)) if len(names) > 1 or \
                    _tiff_names(tf, s, 1) else names
            out.append(Scene(k, str(getattr(s, "name", "") or f"image {k + 1}"), (size["Y"], size["X"]), names,
                             _tiff_pixel_size(tf, s), rgb, planes, "tifffile"))
    return out


def _tiff_read(path, scene: int, shrink: int) -> tuple:
    import tifffile                                             # noqa: PLC0415
    with tifffile.TiffFile(str(path)) as tf:
        s = _tiff_series(tf)[scene]
        um = _tiff_pixel_size(tf, s)
        names = _tiff_names(tf, s, len(_counts(s.axes, s.shape)[0]))
        level, left = s, int(shrink)
        if shrink > 1 and len(getattr(s, "levels", [])) > 1:    # a pyramid: the level nearest above what is asked
            full = dict(zip(s.axes, s.shape))["X"]
            for lv in s.levels:
                f = full / dict(zip(lv.axes, lv.shape))["X"]
                if f <= shrink * 1.01 and abs(f - round(f)) < 0.02:
                    level, left = lv, max(1, int(round(shrink / f)))
        chans, rgb = to_channels(level.asarray(), level.axes, names)
    return {n: shrink_mean(a, left) for n, a in chans.items()}, um, rgb


# ---------------------------------------------------------------------------------------------- plain pictures

def _plain_open(path):
    from PIL import Image                                       # noqa: PLC0415
    Image.MAX_IMAGE_PIXELS = None                               # whole slides are large, on purpose
    return Image.open(path)


def _plain_scenes(path) -> list:
    with _plain_open(path) as im:
        rgb = im.mode not in ("L", "I;16", "I", "F", "1")
        return [Scene(0, Path(path).name, (im.height, im.width), list(RGB_NAMES) if rgb else ["gray"], None, rgb, 1,
                      "Pillow")]


def _plain_read(path, scene: int, shrink: int) -> tuple:
    with _plain_open(path) as im:
        img = np.asarray(im.convert("RGB") if im.mode not in ("L", "I;16", "I", "F", "RGB") else im)
    if img.ndim == 3:
        return {n: shrink_mean(img[..., i], shrink) for i, n in enumerate(RGB_NAMES)}, None, True
    return {"gray": shrink_mean(img, shrink)}, None, False


# ---------------------------------------------------------------------------------------------- Zeiss CZI

def _czi_scale_um(meta: dict) -> Optional[float]:
    try:
        items = meta["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
        for d in items if isinstance(items, list) else [items]:
            if d.get("@Id") == "X":
                return float(d["Value"]) * 1e6
    except Exception as exc:                                    # noqa: BLE001
        log.debug("CZI pixel size: %s", exc)
    return None


def _czi_names(meta: dict, n: int):
    try:
        ch = meta["ImageDocument"]["Metadata"]["Information"]["Image"]["Dimensions"]["Channels"]["Channel"]
        ch = ch if isinstance(ch, list) else [ch]
        shown = {}
        try:                                                    # the name is often only in the display settings
            d = meta["ImageDocument"]["Metadata"]["DisplaySetting"]["Channels"]["Channel"]
            shown = {c.get("@Id"): c.get("@Name") or c.get("DyeName") for c in (d if isinstance(d, list) else [d])}
        except Exception:                                       # noqa: BLE001
            pass
        names = [c.get("@Name") or shown.get(c.get("@Id")) or c.get("Fluor") or c.get("@Id") for c in ch]
        return names if len(names) == n else None
    except Exception as exc:                                    # noqa: BLE001
        log.debug("CZI channel names: %s", exc)
    return None


def _czi_rects(doc) -> list:
    """[(scene index or None, (x, y, w, h))]: the file's scenes, or its whole image when it has none."""
    rects = doc.scenes_bounding_rectangle or {}
    if rects:
        return [(k, (r.x, r.y, r.w, r.h)) for k, r in sorted(rects.items())]
    r = doc.total_bounding_rectangle
    return [(None, (r.x, r.y, r.w, r.h))]


def _czi_scenes(path) -> list:
    from pylibCZIrw import czi as pyczi                         # noqa: PLC0415
    out = []
    with pyczi.open_czi(str(path)) as doc:
        meta = doc.metadata
        box = doc.total_bounding_box
        n = int(box.get("C", (0, 1))[1] - box.get("C", (0, 1))[0])
        planes = int(box.get("Z", (0, 1))[1] - box.get("Z", (0, 1))[0])
        rgb = "bgr" in str(doc.get_channel_pixel_type(0)).lower()
        names = list(RGB_NAMES) if rgb and n == 1 else clean_names(_czi_names(meta, n), n)
        um = _czi_scale_um(meta)
        for k, (idx, (_x, _y, w, h)) in enumerate(_czi_rects(doc)):
            out.append(Scene(k, f"scene {idx + 1}" if idx is not None else Path(path).name, (int(h), int(w)), names,
                             um, rgb and n == 1, planes, "pylibCZIrw"))
    return out


def _czi_read(path, scene: int, shrink: int) -> tuple:
    from pylibCZIrw import czi as pyczi                         # noqa: PLC0415
    with pyczi.open_czi(str(path)) as doc:
        meta = doc.metadata
        box = doc.total_bounding_box
        c0, c1 = box.get("C", (0, 1))
        z0, z1 = box.get("Z", (0, 1))
        t0 = box.get("T", (0, 1))[0]
        idx, roi = _czi_rects(doc)[scene]
        names = clean_names(_czi_names(meta, c1 - c0), c1 - c0)
        chans, rgb = {}, False
        for c in range(c0, c1):
            best = None
            for z in range(z0, z1):
                kw = {"roi": roi, "plane": {"C": c, "Z": z, "T": t0}, "zoom": 1.0 / max(1, int(shrink))}
                if idx is not None:
                    kw["scene"] = idx
                a = np.asarray(doc.read(**kw))
                best = a if best is None else np.maximum(best, a)
            if best.ndim == 3 and best.shape[-1] == 3:          # a colour camera: stored blue, green, red
                if c1 - c0 == 1:
                    chans, rgb = {"red": best[..., 2], "green": best[..., 1], "blue": best[..., 0]}, True
                    break
                best = best.mean(axis=-1)
            chans[names[c - c0]] = np.squeeze(best)
        return chans, _czi_scale_um(meta), rgb


def _czifile_scenes(path) -> list:
    import czifile                                              # noqa: PLC0415
    with czifile.CziFile(str(path)) as cz:
        axes = list(cz.axes)
        scenes = int(cz.shape[axes.index("S")]) if "S" in axes[:-1] else 1
        if "S" in axes[:-1]:                                    # czifile calls the scene axis S, a pixel's samples 0
            axes[axes.index("S")] = "P"
        axes[-1] = "S" if axes[-1] == "0" else axes[-1]
        size = dict(zip(axes, cz.shape))
        keep = [a for a in axes if a in "CZYXS"]
        names, rgb, planes = _counts("".join(keep), [size[a] for a in keep])
        um = None
        try:
            m = re.search(r'<Distance Id="X">\s*<Value>([0-9.eE+\-]+)</Value>', cz.metadata())
            um = float(m.group(1)) * 1e6 if m else None
        except Exception as exc:                                # noqa: BLE001
            log.debug("CZI pixel size: %s", exc)
        return [Scene(k, f"scene {k + 1}" if scenes > 1 else Path(path).name, (size["Y"], size["X"]), names, um, rgb,
                      planes, "czifile") for k in range(max(1, scenes))]


def _czifile_read(path, scene: int, shrink: int) -> tuple:
    import czifile                                              # noqa: PLC0415
    with czifile.CziFile(str(path)) as cz:
        arr = cz.asarray()
        axes = list(cz.axes)
        axes[-1] = "S" if axes[-1] == "0" else axes[-1]         # czifile's last axis: the samples of a pixel
        for i, a in enumerate(axes[:-1]):                       # its scene axis is also called S
            if a == "S":
                arr = np.take(arr, min(scene, arr.shape[i] - 1), axis=i)
                axes.pop(i)
                break
        um = None
        try:
            m = re.search(r'<Distance Id="X">\s*<Value>([0-9.eE+\-]+)</Value>', cz.metadata())
            um = float(m.group(1)) * 1e6 if m else None
        except Exception as exc:                                # noqa: BLE001
            log.debug("CZI pixel size: %s", exc)
    chans, rgb = to_channels(arr, "".join(axes))
    return {n: shrink_mean(a, shrink) for n, a in chans.items()}, um, rgb


# ---------------------------------------------------------------------------------------------- Nikon ND2

def _nd2_names(f, n: int):
    try:
        names = [c.channel.name for c in f.metadata.channels]
        return names if len(names) == n else None
    except Exception as exc:                                    # noqa: BLE001
        log.debug("ND2 channel names: %s", exc)
    return None


def _nd2_scenes(path) -> list:
    import nd2                                                  # noqa: PLC0415
    with nd2.ND2File(str(path)) as f:
        sizes = dict(f.sizes)
        axes = "".join(k for k in sizes if k != "P")
        names, rgb, planes = _counts(axes, [sizes[k] for k in axes])
        if not rgb:
            names = clean_names(_nd2_names(f, len(names)), len(names)) if _nd2_names(f, len(names)) else names
        try:
            um = float(f.voxel_size().x) or None
        except Exception:                                       # noqa: BLE001
            um = None
        n = int(sizes.get("P", 1))
        return [Scene(k, f"position {k + 1}" if n > 1 else Path(path).name, (sizes["Y"], sizes["X"]), names, um, rgb,
                      planes, "nd2") for k in range(n)]


def _nd2_read(path, scene: int, shrink: int) -> tuple:
    import nd2                                                  # noqa: PLC0415
    with nd2.ND2File(str(path)) as f:
        sizes = dict(f.sizes)
        axes = list(sizes)
        if "P" in axes:                                         # only this position is read from the file
            arr = np.asarray(f.to_dask()[(slice(None),) * axes.index("P") + (scene,)])
            axes.remove("P")
        else:
            arr = f.asarray()
        try:
            um = float(f.voxel_size().x) or None
        except Exception:                                       # noqa: BLE001
            um = None
        names = _nd2_names(f, sizes.get("C", 1))
    chans, rgb = to_channels(arr, "".join(axes), names)
    return {n: shrink_mean(a, shrink) for n, a in chans.items()}, um, rgb


# ---------------------------------------------------------------------------------------------- Leica LIF

def _lif_names(lif, k: int, n: int):
    """The names a LIF has for image k's channels: the colour each is shown in (it stores no other)."""
    try:
        per = [[c.get("LUTName") for c in e.findall("./Data/Image/ImageDescription/Channels/ChannelDescription")]
               for e in lif.xml_root.iter("Element")]
        per = [p for p in per if p]
        if len(per) == len(lif.image_list) and len(per[k]) == n and all(per[k]) and len(set(per[k])) == n:
            return per[k]
    except Exception as exc:                                    # noqa: BLE001
        log.debug("LIF channel names: %s", exc)
    return None


def _lif_scenes(path) -> list:
    from readlif.reader import LifFile                          # noqa: PLC0415
    out = []
    lif = LifFile(str(path))
    for k, im in enumerate(lif.get_iter_image()):
        x, y, z = im.dims[0], im.dims[1], im.dims[2]
        um = 1.0 / im.scale[0] if im.scale and im.scale[0] else None
        n = int(im.channels)
        out.append(Scene(k, str(im.name), (int(y), int(x)), clean_names(_lif_names(lif, k, n), n), um, False,
                         int(z), "readlif"))
    return out


def _lif_read(path, scene: int, shrink: int) -> tuple:
    from readlif.reader import LifFile                          # noqa: PLC0415
    lif = LifFile(str(path))
    im = lif.get_image(scene)
    names = clean_names(_lif_names(lif, scene, int(im.channels)), int(im.channels))
    chans = {}
    for c, name in enumerate(names):
        best = None
        for z in range(int(im.dims[2])):
            a = np.asarray(im.get_frame(z=z, t=0, c=c))
            best = a if best is None else np.maximum(best, a)
        chans[name] = shrink_mean(best, shrink)
    return chans, (1.0 / im.scale[0] if im.scale and im.scale[0] else None), False


# ---------------------------------------------------------------------------------------------- slideio (VSI, ...)

def _slideio_open(path):
    import slideio                                              # noqa: PLC0415
    try:
        return slideio.open_slide(str(path), "AUTO")
    except Exception:                                           # noqa: BLE001 - older versions: the driver by name
        driver = {".vsi": "VSI", ".czi": "CZI", ".svs": "SVS", ".scn": "SCN", ".ndpi": "NDPI", ".zvi": "ZVI",
                  ".afi": "AFI", ".qptiff": "QPTIFF", ".tif": "OMETIFF", ".tiff": "OMETIFF"}.get(suffix_of(path))
        if driver is None:
            raise
        return slideio.open_slide(str(path), driver)


def _slideio_scene_list(slide) -> list:
    keep = []
    for i in range(slide.num_scenes):
        sc = slide.get_scene(i)
        if not any(w in str(sc.name).lower() for w in _NOT_SLIDES):
            keep.append(i)
    return keep or list(range(slide.num_scenes))


def _slideio_names(sc):
    try:
        names = [sc.get_channel_name(c) for c in range(sc.num_channels)]
        return names if any(names) else None
    except Exception:                                           # noqa: BLE001
        return None


def _slideio_rgb(sc) -> bool:
    return sc.num_channels == 3 and str(sc.get_channel_data_type(0)).lower().endswith("uint8") and \
        not any(_slideio_names(sc) or [])


def _slideio_scenes(path) -> list:
    slide = _slideio_open(path)
    out = []
    for k, i in enumerate(_slideio_scene_list(slide)):
        sc = slide.get_scene(i)
        _x, _y, w, h = sc.rect
        res = sc.resolution[0] if sc.resolution else 0.0
        rgb = _slideio_rgb(sc)
        out.append(Scene(k, str(sc.name) or f"scene {k + 1}", (int(h), int(w)),
                         list(RGB_NAMES) if rgb else clean_names(_slideio_names(sc), sc.num_channels),
                         float(res) * 1e6 if res else None, rgb, int(getattr(sc, "num_z_slices", 1) or 1), "slideio"))
    return out


def _slideio_read(path, scene: int, shrink: int) -> tuple:
    slide = _slideio_open(path)
    sc = slide.get_scene(_slideio_scene_list(slide)[scene])
    _x, _y, w, h = sc.rect
    k = max(1, int(shrink))
    rgb = _slideio_rgb(sc)
    names = list(RGB_NAMES) if rgb else clean_names(_slideio_names(sc), sc.num_channels)
    chans = {}
    nz = int(getattr(sc, "num_z_slices", 1) or 1)
    for c, name in enumerate(names):                            # a channel at a time: a whole slide is large
        best = None
        for z in range(nz):
            a = np.squeeze(np.asarray(sc.read_block((0, 0, w, h), size=(w // k, h // k), channel_indices=[c],
                                                    slices=(z, z + 1)) if nz > 1 else
                                      sc.read_block((0, 0, w, h), size=(w // k, h // k), channel_indices=[c])))
            best = a if best is None else np.maximum(best, a)
        chans[name] = best
    res = sc.resolution[0] if sc.resolution else 0.0
    return chans, (float(res) * 1e6 if res else None), rgb


# ---------------------------------------------------------------------------------------------- bioio (the rest)

def _bioio_scenes(path) -> list:
    from bioio import BioImage                                  # noqa: PLC0415
    img = BioImage(str(path))
    out = []
    for k, sid in enumerate(img.scenes):
        img.set_scene(sid)
        d = img.dims
        rgb = "S" in d.order and getattr(d, "S", 1) in (3, 4) and d.C == 1
        um = getattr(img.physical_pixel_sizes, "X", None)
        out.append(Scene(k, str(sid), (int(d.Y), int(d.X)),
                         list(RGB_NAMES) if rgb else clean_names(list(img.channel_names or []), int(d.C)),
                         float(um) if um else None, rgb, int(d.Z), "bioio"))
    return out


def _bioio_read(path, scene: int, shrink: int) -> tuple:
    from bioio import BioImage                                  # noqa: PLC0415
    img = BioImage(str(path))
    img.set_scene(img.scenes[scene])
    d = img.dims
    order = "CZYXS" if "S" in d.order else "CZYX"
    arr = img.get_image_data(order, T=0)
    um = getattr(img.physical_pixel_sizes, "X", None)
    chans, rgb = to_channels(arr, order, list(img.channel_names or []))
    return {n: shrink_mean(a, shrink) for n, a in chans.items()}, (float(um) if um else None), rgb


# ---------------------------------------------------------------------------------------------- which reads what

_TIFF = ("tifffile", _tiff_scenes, _tiff_read)
_PLAIN = ("Pillow", _plain_scenes, _plain_read)
_CZI = ("pylibCZIrw", _czi_scenes, _czi_read)
_CZIFILE = ("czifile", _czifile_scenes, _czifile_read)
_ND2 = ("nd2", _nd2_scenes, _nd2_read)
_LIF = ("readlif", _lif_scenes, _lif_read)
_SLIDEIO = ("slideio", _slideio_scenes, _slideio_read)
_BIOIO = ("bioio", _bioio_scenes, _bioio_read)

_INSTALL = {"pylibCZIrw": "pip install pylibCZIrw", "czifile": "pip install czifile", "nd2": "pip install nd2",
            "readlif": "pip install readlif", "slideio": "pip install slideio",
            "bioio": "pip install bioio bioio-bioformats   (Bio-Formats; it needs Java)"}


def backends(path) -> list:
    """The readers to try for this file, the best first."""
    s = suffix_of(path)
    if s in PLAIN_SUFFIXES:
        return [_PLAIN]
    if s in (".tif", ".tiff", ".btf", ".tf8", ".lsm", ".qptiff"):
        return [_TIFF, _BIOIO]
    if s in (".ndpi", ".svs", ".scn"):
        return [_TIFF, _SLIDEIO, _BIOIO]
    if s == ".czi":
        return [_CZI, _CZIFILE, _SLIDEIO, _BIOIO]
    if s == ".nd2":
        return [_ND2, _BIOIO]
    if s == ".lif":
        return [_LIF, _BIOIO]
    if s in (".vsi", ".zvi", ".afi"):
        return [_SLIDEIO, _BIOIO]
    return [_BIOIO, _SLIDEIO]


def _try(path, pick: Callable, what: str):
    missing, errors = [], []
    for name, scenes_fn, read_fn in backends(path):
        try:
            return pick(scenes_fn, read_fn)
        except ImportError:
            missing.append(name)
        except Exception as exc:                                # noqa: BLE001 - the next reader may manage
            log.debug("%s could not %s %s: %s", name, what, path, exc)
            errors.append(f"{name}: {exc}")
    if errors:
        raise ValueError(f"{Path(path).name} could not be read ({'; '.join(errors)})")
    raise NoReader(f"{Path(path).name}: reading {suffix_of(path)} files needs a package that is not installed - "
                   + "  or  ".join(_INSTALL.get(m, f"pip install {m}") for m in missing))


def scenes(path) -> list:
    """The images in a file (Scene), without reading their pixels."""
    return _try(path, lambda scenes_fn, _read: scenes_fn(path), "list")


def read(path, scene: int = 0, shrink: int = 1) -> tuple:
    """One image of a file as ({channel: 2-D array}, micrometres per pixel of the file or None, rgb?), each side
    1/`shrink` of the file's (the pixel size given is still the file's own)."""
    chans, um, rgb = _try(path, lambda _scenes, read_fn: read_fn(path, int(scene), max(1, int(shrink))), "read")
    return {n: np.ascontiguousarray(a) for n, a in chans.items()}, um, rgb
