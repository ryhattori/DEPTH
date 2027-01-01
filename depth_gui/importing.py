"""Image files made slides the atlas window opens.

A slide, to the window, is a folder of stitched_ch<channel>.tif files (16-bit, with the pixel size) - what a
FathomScan scan leaves. An image from any other microscope is made one here: read by readers.py, its channels
written into a folder beside it (<image name>_atlas; a file of several scenes: one folder per scene). What the
import was told is kept in the folder's imported.json:

  one_section   the image holds a single section (a photographed or cropped section), not a slide of several:
                whatever tissue is found in it is one section, and the image's place in the series is its number.
  brightfield   dark tissue on a bright ground: a channel "tissue" (the inverted gray) is added and put first,
                since the sections are found, and placed, by what is bright.
  channels      which of the file's channels were kept, and what each is called.
  shrink        each side 1/shrink of the file's (a 40x whole-slide file is far finer than the atlas needs).
  um_per_px_set the pixel size the user gave in place of the file's own (a stitching program can leave a wrong one).

A slide saved as one file per channel (slide1_DAPI.tif, slide1_GFP.tif, slide1_tdTom.tif) is made one slide too:
channel_groups() finds the files named alike apart from a part that names a channel, check_channel_group() that
they are images of one size and pixel size, and import_channel_files() writes them as the channels of one slide
(<name>_channels_atlas beside them).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import readers

log = logging.getLogger("depth")

IMPORTED_SUFFIX = "_atlas"          # an image's slide folder: beside it, its name and this
MARK = "imported.json"
TISSUE = "tissue"                   # the channel made of a bright-field image: its gray, inverted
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


def corrected_px(folder) -> Optional[float]:
    """The pixel size the slide in `folder` was imported with in place of its file's own, or None."""
    v = read_mark(folder).get("um_per_px_set")
    return float(v) if v else None


def _set_px(um_per_px_set: Optional[float]) -> dict:
    """The mark's entry for a pixel size given in place of the file's: none, as in older marks, when none is."""
    return {"um_per_px_set": round(float(um_per_px_set), 6)} if um_per_px_set else {}


REGISTRATION = "atlas_registration.json"    # (atlaswindow.REGISTRATION_FILE)
SCAN_PX = "pixel_size.json"                 # in a scanned area's folder: the pixel size given in place of its files'


def _same_px(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-4 * max(a, b)


def scan_px(folder) -> Optional[float]:
    """The pixel size given for a scanned area in place of its stitched files' own (set_scan_px), or None. It holds
    only while the files say what they said then: stitched again with the calibration put right, they are believed."""
    from .compose import pixel_size_of                          # noqa: PLC0415
    try:
        d = json.loads((Path(folder) / SCAN_PX).read_text())
        um, was = float(d["um_per_px"]), float(d["file_um_per_px"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    files = sorted(Path(folder).glob("stitched_ch*.tif"))
    own = pixel_size_of(files[0]) if files else None
    return um if um > 0 and own and _same_px(own, was) else None


def set_scan_px(folder, um_per_px: Optional[float]) -> None:
    """Give a scanned area a pixel size in place of its stitched files' own (None: theirs again). The files are not
    changed; a registration made at another pixel size is kept under another name."""
    from .compose import pixel_size_of                          # noqa: PLC0415
    folder = Path(folder)
    own = pixel_size_of(sorted(folder.glob("stitched_ch*.tif"))[0])
    _set_registration_aside(folder, float(um_per_px or own))
    f = folder / SCAN_PX
    if um_per_px:
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps({"um_per_px": round(float(um_per_px), 6), "file_um_per_px": own}))
        tmp.replace(f)
    else:
        f.unlink(missing_ok=True)


def outdated_registration(folder, um_per_px: float) -> Optional[float]:
    """The pixel size of the registration kept in a slide's folder when it is not `um_per_px`, else None. Its
    sections' boxes are in pixels and its placements in micrometers: neither holds for the image at another size."""
    try:
        was = float(json.loads((Path(folder) / REGISTRATION).read_text()).get("um_per_px") or 0.0)
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return was if was > 0 and abs(was - um_per_px) > 1e-4 * max(was, um_per_px) else None


def _set_registration_aside(folder, um_per_px: float) -> None:
    """A registration made at another pixel size renamed, so that the slide opens afresh; never deleted."""
    was = outdated_registration(folder, um_per_px)
    if was is None:
        return
    reg = Path(folder) / REGISTRATION
    stem, k = f"{reg.stem}_at_{was:.4g}um", 1
    to = reg.with_name(f"{stem}.json")
    while to.exists():
        k += 1
        to = reg.with_name(f"{stem}_{k}.json")
    reg.rename(to)
    log.info("import: %s was registered at %.4g um/px, now %.4g: kept as %s", Path(folder).name, was, um_per_px, to.name)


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
    """A color image whose ground is bright: most of it lighter than the middle of its range."""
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
    """A bright-field image's tissue as brightness: the gray of its colors, taken from its ground's level (the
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
                 progress: Optional[Callable[[str], None]] = None, um_per_px_set: Optional[float] = None) -> Path:
    """Make a slide of one image of a file; returns its folder.

    um_per_px    the file's pixel size, used when the file does not say its own.
    um_per_px_set  the pixel size to use whatever the file says (a file's own can be wrong).
    scene        which of the file's images (readers.scenes).
    shrink       each side this many times smaller.
    channels     {the file's channel name: the name to give it}; channels not named are left out. None: all, as named.
    one_section  the image is a single section.
    brightfield  dark tissue on a bright ground (None: judged from the image).

    Kept: made again only when the image or any of these changes."""
    path = Path(path)
    out = slide_folder(path, scene)
    st = path.stat()
    stamp = {"version": VERSION, "source": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "scene": int(scene),
             "shrink": int(shrink), "channels": channels, "one_section": bool(one_section),
             "brightfield": brightfield, "um_per_px_given": round(float(um_per_px), 6) if um_per_px else None,
             **_set_px(um_per_px_set)}
    was = read_mark(out)
    same = ("version", "size", "mtime_ns", "scene", "shrink", "channels", "brightfield", "um_per_px_given",
            "um_per_px_set")
    if was and all(was.get(k) == stamp.get(k) for k in same) and any(out.glob("stitched_ch*.tif")):
        if bool(was.get("one_section")) != bool(one_section):   # only how it is read changed: no pixels to rewrite
            was["one_section"] = bool(one_section)
            (out / MARK).write_text(json.dumps(was))
        if was.get("um_per_px"):
            _set_registration_aside(out, float(was["um_per_px"]))
        return out
    if progress:
        progress(f"reading {path.name}")
    chans, um_file, rgb = readers.read(path, scene, shrink)
    um = (um_per_px_set or um_file or um_per_px or 1.0) * max(1, int(shrink))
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
    _write_channels(out, chans, um, path.name, progress)
    stamp.update(um_per_px=round(float(um), 6), written=list(chans), made_brightfield=bool(bright))
    (out / MARK).write_text(json.dumps(stamp))
    _set_registration_aside(out, um)
    return out


def _write_channels(out: Path, chans: dict, um: float, source: str, progress=None) -> None:
    """A slide's channels written into its folder as stitched_ch<name>.tif (uint16), replacing what was there."""
    import tifffile                                            # noqa: PLC0415
    out.mkdir(exist_ok=True)
    moved = []
    try:                                                        # all of them or none: one open in a window cannot go
        for old in sorted(out.glob("stitched_ch*.tif")):
            moved.append((old.replace(old.with_name(old.name + ".old")), old))
    except OSError as exc:
        for now, old in moved:
            now.replace(old)
        raise ValueError("it is open in DEPTH. Close its window, then open the image again") from exc
    for now, _old in moved:
        now.unlink()
    px_per_cm = 1e4 / float(um)
    for name, a in chans.items():
        if progress:
            progress(f"writing {source}, channel {name}")
        # the pixel size twice, as in a scan's files: exact in the description (the resolution tags are rationals,
        # good to 7 figures - enough to tip a fit between two near-equal answers), and in the tags for other programs
        tifffile.imwrite(str(out / f"stitched_ch{name}.tif"), _uint16(a), resolution=(px_per_cm, px_per_cm),
                         resolutionunit="CENTIMETER", metadata=None,
                         description=json.dumps({"fathomscan": {"um_per_px": float(um), "channel": str(name),
                                                                "imported_by": "DEPTH", "source": source}}))


# ---------------------------------------------------------------------------------------- one file per channel

# A part of a file name that names a channel: a stain or fluorescent protein, a dye (with its wavelength or not), a
# wavelength, or a channel number. Matched against the whole part, case aside.
_CHANNEL_PART = re.compile(
    r"(?:dapi|hoechst|nissl|neurotrace|draq\d*|topro\d*|"
    r"e?[gyc]fp|[bt]?rfp|tdtom(?:ato)?|tomato|m(?:cherry|scarlet|kate\d*|ruby\d*|neongreen|clover\d*|orange\d*)|dsred|"
    r"venus|citrine|j?gcamp\w*|j?r(?:camp|geco)\w*|fitc|tritc|txred|texasred|"
    r"cy[2357](?:\.5)?|(?:alexa|af|dylight|atto|ex|em)?\d{3}(?:nm)?|"
    r"red|green|blue|farred|nir|uv|ch\d{1,2}|c\d{1,2}|channel\d{1,2}|w\d)",
    re.IGNORECASE)
_WAVELENGTH = re.compile(r"(?:alexa|af|dylight|atto|ex|em)?(\d{3})(?:nm)?", re.IGNORECASE)
_SEPARATORS = r"((?:[_\s\-]|\.(?!\d)|(?<!\d)\.)+)"     # a dot between digits (Cy5.5) is not one


def channel_part(path) -> Optional[tuple]:
    """(the file's name with its channel part replaced by '*', the channel part) when a part of its name, between
    _ - . or spaces, names a channel (the last such part); None when none does. A bare number names a channel only
    as a wavelength (350-799), so slide_s01 and slide_s02 are not taken for two channels."""
    stem = Path(path).name
    for suffix in sorted(readers.SUFFIXES, key=len, reverse=True):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if stem.lower().endswith(".ome"):
        stem = stem[:-4]
    stem = re.sub(r"(?i)far[-_ ]red", lambda m: m.group(0).replace(m.group(0)[3], ""), stem)   # far-red: one part
    parts = re.split(_SEPARATORS, stem)
    for i in range(len(parts) - 1, -1, -2):                     # the name's parts sit at the even places
        tok = parts[i]
        if not tok or not _CHANNEL_PART.fullmatch(tok):
            continue
        w = _WAVELENGTH.fullmatch(tok)
        if w and not 350 <= int(w.group(1)) <= 799:
            continue
        return "".join(parts[:i]) + "*" + "".join(parts[i + 1:]), tok
    return None


@dataclass
class ChannelGroup:
    """Files of one image, one channel each: {the channel's name: file}, in the order the files were given."""
    name: str                                                   # the image's name: the files' without the channel
    files: dict = field(default_factory=dict)

    @property
    def folder(self) -> Path:
        return channel_group_folder(self)


def _group_name(key: str, parent: Path) -> str:
    name = re.sub(r"^\*[_\s.\-]*|[_\s.\-]*\*", "", key, count=1).strip("_ .-")
    return name or parent.name or "channels"


def channel_groups(paths) -> tuple:
    """Image files named alike apart from a part naming a channel, in the same folder, as ChannelGroups (two files
    or more, each naming a different channel); and the files that are not in any group, in the order given.
    Returns (groups, the rest); a group sits where its first file was."""
    paths = [Path(p) for p in paths]
    by_key: dict = {}
    for p in paths:
        cp = channel_part(p)
        if cp:
            by_key.setdefault((str(p.parent.resolve()).lower(), cp[0].lower()), []).append((p, cp))
    grouped: dict = {}
    for (_parent, _key), members in by_key.items():
        names = [readers.clean_names([cp[1]], 1)[0] for _p, cp in members]
        if len(members) < 2 or len({n.lower() for n in names}) != len(names):
            continue
        g = ChannelGroup(_group_name(members[0][1][0], members[0][0].parent),
                         {n: p for n, (p, _cp) in zip(names, members)})
        for p, _cp in members:
            grouped[p] = g
    groups, rest, seen = [], [], set()
    for p in paths:
        g = grouped.get(p)
        if g is None:
            rest.append(p)
        elif id(g) not in seen:
            seen.add(id(g))
            groups.append(g)
    return groups, rest


def channel_group_folder(group: ChannelGroup) -> Path:
    """Where a slide made of one file per channel is made: a folder beside the files."""
    first = Path(next(iter(group.files.values())))
    return first.parent / f"{group.name}_channels{IMPORTED_SUFFIX}"


def check_channel_group(group: ChannelGroup) -> tuple:
    """(a readers.Scene for the group as one image, None) when its files are images of one size and pixel size with
    one channel each (a color file counts as one channel: a channel saved in color); else (None, why not)."""
    first = None
    for name, path in group.files.items():
        try:
            found = readers.scenes(path)
        except Exception as exc:                                # noqa: BLE001
            return None, f"{Path(path).name} could not be read ({exc})"
        if len(found) != 1:
            return None, f"{Path(path).name} holds {len(found)} images"
        sc = found[0]
        if len(sc.channels) != 1 and not sc.rgb:
            return None, f"{Path(path).name} has {len(sc.channels)} channels"
        if first is None:
            first = sc
            continue
        if tuple(sc.shape) != tuple(first.shape):
            return None, (f"{Path(path).name} is {sc.shape[1]} x {sc.shape[0]} pixels, "
                          f"{Path(next(iter(group.files.values()))).name} {first.shape[1]} x {first.shape[0]}")
        a, b = sc.um_per_px, first.um_per_px
        if (a is None) != (b is None) or (a and b and abs(a - b) > 1e-3 * max(a, b)):
            return None, f"{Path(path).name} has another pixel size"
    return readers.Scene(0, group.name, tuple(first.shape), list(group.files), first.um_per_px, False,
                         max(1, first.planes), first.reader), None


def import_channel_files(files: dict, folder, um_per_px: Optional[float] = None, shrink: int = 1,
                         channels: Optional[dict] = None, one_section: bool = False,
                         progress: Optional[Callable[[str], None]] = None,
                         um_per_px_set: Optional[float] = None) -> Path:
    """Make one slide of files holding one channel each ({the channel's name: file}); returns its folder.
    A color file is taken as one channel saved in color: its brightest color at each pixel. The other arguments
    are import_image's. Kept: made again only when a file or any of these changes."""
    out = Path(folder)
    files = {str(n): Path(p) for n, p in files.items()}
    sources = []
    for n, p in files.items():
        st = p.stat()
        sources.append([n, str(p), st.st_size, st.st_mtime_ns])
    stamp = {"version": VERSION, "source": [s[1] for s in sources], "files": sources, "shrink": int(shrink),
             "channels": channels, "one_section": bool(one_section), "brightfield": False,
             "um_per_px_given": round(float(um_per_px), 6) if um_per_px else None,
             **_set_px(um_per_px_set)}
    was = read_mark(out)
    same = ("version", "files", "shrink", "channels", "um_per_px_given", "um_per_px_set")
    if was and all(was.get(k) == stamp.get(k) for k in same) and any(out.glob("stitched_ch*.tif")):
        if bool(was.get("one_section")) != bool(one_section):
            was["one_section"] = bool(one_section)
            (out / MARK).write_text(json.dumps(was))
        if was.get("um_per_px"):
            _set_registration_aside(out, float(was["um_per_px"]))
        return out
    chans, um_file = {}, None
    for n, p in files.items():
        if channels is not None and n not in channels:
            continue
        if progress:
            progress(f"reading {p.name}")
        got, um, rgb = readers.read(p, 0, shrink)
        if len(got) == 1:
            a = next(iter(got.values()))
        elif rgb:
            a = np.maximum.reduce([np.asarray(got[c]) for c in readers.RGB_NAMES if c in got])
        else:
            raise ValueError(f"{p.name}: {len(got)} channels in a file of one channel")
        chans[str(channels[n]) if channels is not None else n] = a
        um_file = um_file or um
    if not chans:
        raise ValueError("none of the chosen channels is in the files")
    shapes = {a.shape for a in chans.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"the files are not images of one size ({sorted(shapes)})")
    um = (um_per_px_set or um_file or um_per_px or 1.0) * max(1, int(shrink))
    _write_channels(out, chans, um, ", ".join(p.name for p in files.values()), progress)
    stamp.update(um_per_px=round(float(um), 6), written=list(chans), made_brightfield=False, channel_files=True)
    (out / MARK).write_text(json.dumps(stamp))
    _set_registration_aside(out, um)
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
