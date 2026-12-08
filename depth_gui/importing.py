"""Image files made slides the atlas window opens.

A slide, to the window, is a folder of stitched_ch<channel>.tif files (16-bit, with the pixel size) - what a
FathomScan scan leaves. An image from any other microscope is made one here: read by readers.py, its channels
written into a folder beside it (<image name>_atlas; a file of several scenes: one folder per scene). What the
import was told is kept in the folder's imported.json:

  one_section   the image holds a single section (a photographed or cropped section), not a slide of several:
                whatever tissue is found in it is one section, and the image's place in the series is its number.
  brightfield   dark tissue on a bright ground: a channel "tissue" (the inverted grey) is added and put first,
                since the sections are found, and placed, by what is bright.
  channels      which of the file's channels were kept, and what each is called.
  shrink        each side 1/shrink of the file's (a 40x whole-slide file is far finer than the atlas needs).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import readers

log = logging.getLogger("depth")

IMPORTED_SUFFIX = "_atlas"          # an image's slide folder: beside it, its name and this
MARK = "imported.json"
TISSUE = "tissue"                   # the channel made of a bright-field image: its grey, inverted
VERSION = 2                         # of what an import writes: older slide folders are made again
MAX_PIXELS = 400e6                  # above this an import is offered smaller (suggest_shrink)


def slide_folder(path, scene: int = 0) -> Path:
    """Where an image's slide is made: a folder beside it (the first scene's without a number, as before)."""
    path = Path(path)
    tag = "" if int(scene) == 0 else f"_scene{int(scene) + 1}"
    return path.parent / f"{path.stem}{tag}{IMPORTED_SUFFIX}"


def read_mark(folder) -> dict:
    try:
        return dict(json.loads((Path(folder) / MARK).read_text()))
    except (OSError, ValueError):
        return {}


def is_one_section(folder) -> bool:
    """The slide in `folder` was imported as an image of a single section."""
    return bool(read_mark(folder).get("one_section"))


def guess_registration_channel(names: list) -> str:
    """The channel sections are most likely found and placed by: the bright-field tissue channel, else one named
    like a nuclear stain (or its excitation), else the first."""
    import re                                                   # noqa: PLC0415
    if TISSUE in names:
        return TISSUE
    for pattern in (r"dapi|hoechst|nucle|nissl|neurotrace|draq|topro|to-pro", r"(?<!\d)(3[5-9]\d|40[0-9])(?!\d)"):
        for n in names:
            if re.search(pattern, str(n), re.IGNORECASE):
                return n
    return names[0] if names else ""


def suggest_shrink(shape, um_per_px: Optional[float]) -> int:
    """How much smaller to import an image of this size by default: 1 unless it is very large, then the least
    power of two that brings it under MAX_PIXELS without going coarser than 2 um per pixel."""
    k = 1
    while shape[0] * shape[1] / (k * k) > MAX_PIXELS and (um_per_px or 0.5) * k * 2 <= 2.0:
        k *= 2
    return k


def looks_brightfield(chans: dict) -> bool:
    """A colour image whose ground is bright: most of it lighter than the middle of its range."""
    if not all(n in chans for n in readers.RGB_NAMES):
        return False
    g = chans["green"]
    step = max(1, min(g.shape) // 512)
    small = g[::step, ::step].astype(np.float64)
    blank = sum(chans[n][::step, ::step].astype(np.float64) for n in readers.RGB_NAMES) == 0
    if blank.all():
        return False
    small = small[~blank]                                       # a scanner leaves what it did not image black
    top = float(small.max(initial=0.0))
    return top > 0 and float(np.median(small)) > 0.6 * top


def _uint16(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return a
    if a.dtype == bool:
        return a.astype(np.uint16) * 65535
    if np.issubdtype(a.dtype, np.integer) and a.max(initial=0) <= 65535 and a.min(initial=0) >= 0:
        return a.astype(np.uint16)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))          # floats, or out of range: scaled into uint16
    return np.clip((a.astype(np.float64) - lo) / max(hi - lo, 1e-12) * 65535.0, 0, 65535).astype(np.uint16)


def inverted_grey(chans: dict) -> np.ndarray:
    """A bright-field image's tissue as brightness: the grey of its colours, taken from its ground's level (the
    99th percentile), at least 1 wherever there is image (0 means 'no image here' to the section finder: what a
    scanner did not image, which it leaves pure black)."""
    grey = sum(chans[n].astype(np.float32) for n in readers.RGB_NAMES) / 3.0
    blank = grey == 0
    step = max(1, min(grey.shape) // 1024)
    seen = grey[::step, ::step][~blank[::step, ::step]]
    ground = float(np.percentile(seen, 99.0)) if seen.size else 1.0
    scale = 60000.0 / max(ground, 1.0)
    out = (np.clip((ground - grey) * scale, 0.0, 65534.0) + 1.0).astype(np.uint16)
    out[blank] = 0
    return out


def import_image(path, um_per_px: Optional[float] = None, scene: int = 0, shrink: int = 1,
                 channels: Optional[dict] = None, one_section: bool = False, brightfield: Optional[bool] = None,
                 progress: Optional[Callable[[str], None]] = None) -> Path:
    """Make a slide of one image of a file; returns its folder.

    um_per_px    the file's pixel size, used when the file does not say its own (a file's own always wins).
    scene        which of the file's images (readers.scenes).
    shrink       each side this many times smaller.
    channels     {the file's channel name: the name to give it}; channels not named are left out. None: all, as named.
    one_section  the image is a single section.
    brightfield  dark tissue on a bright ground (None: judged from the image).

    Kept: made again only when the image or any of these changes."""
    import tifffile                                            # noqa: PLC0415
    path = Path(path)
    out = slide_folder(path, scene)
    st = path.stat()
    stamp = {"version": VERSION, "source": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "scene": int(scene),
             "shrink": int(shrink), "channels": channels, "one_section": bool(one_section),
             "brightfield": brightfield, "um_per_px_given": round(float(um_per_px), 6) if um_per_px else None}
    was = read_mark(out)
    same = ("version", "size", "mtime_ns", "scene", "shrink", "channels", "brightfield", "um_per_px_given")
    if was and all(was.get(k) == stamp[k] for k in same) and any(out.glob("stitched_ch*.tif")):
        if bool(was.get("one_section")) != bool(one_section):   # only how it is read changed: no pixels to rewrite
            was["one_section"] = bool(one_section)
            (out / MARK).write_text(json.dumps(was))
        return out
    if progress:
        progress(f"reading {path.name}")
    chans, um_file, rgb = readers.read(path, scene, shrink)
    um = (um_file or um_per_px or 1.0) * max(1, int(shrink))
    if channels is not None:
        chans = {str(new): chans[old] for old, new in channels.items() if old in chans}
        if not chans:
            raise ValueError(f"{path.name}: none of the chosen channels is in the image")
    bright = looks_brightfield(chans) if brightfield is None else (bool(brightfield) and rgb and channels is None)
    if bright:
        chans = {TISSUE: inverted_grey(chans), **chans}
    shapes = {a.shape for a in chans.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"{path.name}: its channels are not images of one size ({sorted(shapes)})")
    out.mkdir(exist_ok=True)
    for old in out.glob("stitched_ch*.tif"):
        old.unlink()
    px_per_cm = 1e4 / float(um)
    for name, a in chans.items():
        if progress:
            progress(f"writing {path.name}, channel {name}")
        # the pixel size twice, as in a scan's files: exact in the description (the resolution tags are rationals,
        # good to 7 figures - enough to tip a fit between two near-equal answers), and in the tags for other programs
        tifffile.imwrite(str(out / f"stitched_ch{name}.tif"), _uint16(a), resolution=(px_per_cm, px_per_cm),
                         resolutionunit="CENTIMETER", metadata=None,
                         description=json.dumps({"fathomscan": {"um_per_px": float(um), "channel": str(name),
                                                                "imported_by": "DEPTH", "source": path.name}}))
    stamp.update(um_per_px=round(float(um), 6), written=list(chans), made_brightfield=bool(bright))
    (out / MARK).write_text(json.dumps(stamp))
    return out


def as_one_section(slide, sections: list) -> list:
    """What was found on an image of a single section, as that one section: everything found, as it lies (the
    box round all of it); the whole image if nothing was found."""
    from . import atlas as A                                    # noqa: PLC0415
    real = [A.real_section(s) for s in sections]
    if len(real) == 1 and not real[0].pieces:
        real[0].number = 1
        return real
    if not real:
        h, w = slide.shape
        return [A.Section(1, (0, 0, int(h), int(w)), h * w * (slide.um_per_px / 1000.0) ** 2,
                          note="the whole image (no tissue was told from its ground)")]
    boxes = [p.box for s in real for p in (s.pieces or [s])]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    return [A.Section(1, tuple(int(v) for v in box), float(sum(s.area_mm2 for s in real)),
                      note=f"one section per image ({len(boxes)} pieces of tissue, as they lie)")]
