"""Register brain sections on a stitched slide to a 3-D brain atlas, after the scan.

The pieces, in the order a user meets them:

  Slide        the stitched channels of one scan, read lazily from disk and seen in a chosen orientation
               (quarter turns, so the sections can be stood upright on screen)
  Section      one section found on the slide: its box, its number in the series, and its Placement
  Placement    where the section lies in the atlas: the atlas point under the section's center, how the
               cutting plane is tilted, how the section is turned and scaled in that plane, whether it was
               mounted mirrored - and the landmarks a user has dragged to correct what is left
  Atlas        a BrainGlobe atlas read straight from its files (annotation, reference, structures): the
               Kim lab's unified atlas by default, Allen CCFv3 alternatively - both in CCFv3 space
  measure()    region areas, per-channel intensities and cell counts per region, whichever are asked for

Sections may lie on the slide at any angle and either face up: orient_items() stands them upright (a
section's mirror axis, its neighbors registered onto it, the atlas for which way up the series stands)
and detect_face_down() finds those mounted face down, by their neighbors' left-right differences.

Placement is automatic first - DEPTH (place_items_depth: a network that reads where in the atlas every part of
a coronal section lies, whatever its angle and damage; its weights downloaded once, like the atlases), otherwise a
built-in search of the atlas's planes - and manual after:
every parameter can be set by hand and landmarks bend the atlas onto the tissue locally (a thin-plate
spline that is pinned at the section's border, so a correction in one place does not move another).

Atlas coordinates here are BrainGlobe's "asr" frame in micrometers: axis 0 anterior -> posterior, axis 1
superior -> inferior, axis 2 right -> left. Section coordinates are micrometers on the slide, x to the
right and y down the screen, measured from the center of the section's box.

Nothing here needs Qt; the window is atlaswindow.py.
"""
from __future__ import annotations

import csv
import json
import logging
import base64
import math
import re
import os
import subprocess
import sys
import tarfile
import threading
from collections import OrderedDict
import weakref
import urllib.request
from dataclasses import asdict, dataclass, field
from dataclasses import fields as _dc_fields
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional, Sequence

import numpy as np
from scipy import ndimage

from . import unmix as _unmix
from .unmix import glass_level, tissue_level  # noqa: F401 - the slide's levels, as before

from .accel import available_memory  # noqa: F401  (used below; shared with the stitcher)
log = logging.getLogger(__name__)

KERNELS = True                    # the compiled loops (_atlas_kernel) where numba has them; tests switch them off
_kernel_mod = None
_kernel_failed = False
_kernel_ready = False             # warmed: every loop compiled or read back from numba's cache
_warming: Optional[threading.Thread] = None
_kernel_lock = threading.Lock()


def _kernels():
    """The compiled loops (_atlas_kernel), or None where numba is unavailable or KERNELS is off - or while
    warm_kernels_async() is still loading them on its thread: numpy meanwhile, rather than wait for it."""
    global _kernel_mod, _kernel_failed
    if not KERNELS:
        return None
    if _kernel_ready:
        return _kernel_mod
    w = _warming
    if w is not None and w is not threading.current_thread() and w.is_alive():
        return None
    if _kernel_mod is None and not _kernel_failed:
        with _kernel_lock:
            if _kernel_mod is None and not _kernel_failed:
                try:
                    from . import _atlas_kernel                    # noqa: PLC0415
                    _kernel_mod = _atlas_kernel
                except Exception as exc:                           # noqa: BLE001
                    _kernel_failed = True
                    log.info("compiled atlas loops unavailable (%s) - numpy instead", exc)
    return _kernel_mod


GPU = True                        # an NVIDIA GPU's loops (_atlas_cuda) where accel finds a card; tests switch them off


def _gpu():
    """CuPy where there is a usable NVIDIA GPU (accel decides, once) and GPU is on, else None."""
    if not GPU:
        return None
    try:
        from . import accel                                     # noqa: PLC0415
        dev = accel.device()
        return dev.xp if dev.is_gpu else None
    except Exception:                                           # noqa: BLE001
        return None


def warm_kernels() -> bool:
    """Compile (or load from numba's cache) the atlas loops now, off any hot path, for the kinds of array they
    are given in use: the first call of a numba function for a kind of array compiles it - seconds the first
    time on a machine, a fraction of one after."""
    global _kernel_ready
    k = _kernels()
    if k is None:
        _kernel_ready = not KERNELS or _kernel_failed
        return False

    def readonly(a):
        a.setflags(write=False)
        return a
    try:
        xs = np.array([-5.0, 5.0])
        for ann in (np.zeros((2, 2, 2), dt) if ro is None else readonly(np.zeros((2, 2, 2), dt))
                    for dt in (np.uint32, np.uint16) for ro in (None, True)):     # 32- or 16-bit; loaded, mapped
            atlas = type("_A", (), {"annotation": ann, "resolution": np.array([20.0, 20.0, 20.0]),
                                    "midline_ml_um": 20.0})()
            pl = Placement(10.0, 10.0, 10.0)
            plane_labels(pl, atlas, xs, xs, (10.0, 10.0))
            pl.landmarks = [[0.0, 0.0, 1.0, 1.0]]
            plane_labels(pl, atlas, xs, xs, (10.0, 10.0))
            plane_labels(pl, atlas, np.array([-5.0]), xs, (10.0, 10.0))   # the warp at every point
        for block in (readonly(np.zeros((2, 4), np.uint16))[:, ::2], readonly(np.zeros((2, 2), np.uint16)),
                      np.zeros((2, 4), np.uint16)[:, ::2], np.zeros((2, 2), np.uint16)):   # mapped; read whole
            k.turned_copy(block, 1, np.zeros((2, 2), np.float32))          # a stitched file's block, turned
            k.view_block_sums(block, 1, 2, 2, 1, 2, np.zeros((1, 1), np.int64))   # and its block means
            f32 = np.float32(0.5)                                          # a channel's bleed-through taken off
            for out in (np.zeros((2, 2), np.float32), np.zeros((2, 4), np.float32)[:, :2]):   # whole, or a band
                k.unmix_view(block, block, 1, 2, 2, 1, f32, f32, out)
            k.unmix_view_block_sums(block, block, 1, 2, 2, 1, 2, f32, f32, np.zeros((1, 1), np.int64))
        vals, grouped, starts = np.zeros(4, np.float32), np.zeros(4, np.float32), np.array([0, 4], np.int64)
        for keys in (np.zeros(4, np.uint16), np.zeros(4, np.int64)):       # measuring
            k.key_sums(keys, vals, np.zeros(1, np.int64), np.zeros(1))
            k.group_values(keys, vals, starts, grouped)
            k.expand_blocks(keys.reshape(2, 2), 2, np.zeros((3, 3), keys.dtype))
        k.count_top16(vals.view(np.uint32), np.zeros(65536, np.int64))
        k.take_top16(vals.view(np.uint32), vals, 0, np.zeros(4, np.float32), 0)
        k.local_max3(np.zeros((3, 3), np.float32), 1, 2, np.zeros((1, 3), bool))
        k.box_opening(np.zeros((3, 3), np.float32), 1, np.zeros((3, 3), np.float32))
        k.nuclei_strip(np.zeros((3, 3), np.float32), np.ones(3), np.ones(3), np.float32(0), 1, 1,
                       np.zeros((3, 3), np.float32), np.zeros((3, 3), bool), np.zeros((3, 3), bool))
        k.group_percentiles(grouped, starts, np.array([0.5]), np.zeros((1, 1)))
        k.sort_runs_u16(grouped, starts)
        k.union_percentiles(grouped, starts, np.zeros(1, np.int64), np.array([0, 1], np.int64), np.array([0.5]),
                            np.zeros((1, 1)))
        one, i1 = np.zeros(1), np.zeros(1, np.int64)                       # rebuilding a slice (of no section)
        k.rebuild_slice(0.0, 0, 1, 2, one, one, np.zeros(0, np.int64), *(np.zeros((1, 3)),) * 4, *(one,) * 7,
                        np.zeros((1, 1), np.float32), i1, i1 + 1, i1 + 1, np.zeros(1, np.uint8), np.zeros(1, bool),
                        one, one, one + 1, i1, i1 + 1, i1 + 1, one, one, False, np.zeros((1, 1, 1), np.uint16),
                        np.zeros((1, 1), np.int16))
        img2, f2 = np.zeros((2, 2), np.float32), np.zeros(1, np.float32)       # the registration's fits
        k.rotate_pixels(img2, 1.0, 0.0, 1, 0.0, np.zeros((2, 2), np.float32))
        k.rigid_samples(img2, img2, img2, img2, np.zeros(1), np.zeros(1), f2, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0,
                        1, np.zeros(1, np.float32), np.zeros((1, 3)))
        k.rigid_overlap(img2, np.zeros((2, 2), bool), img2, img2, img2, img2, np.zeros(4, np.float32),
                        np.zeros(4, np.float32))
        k.mirror_samples(np.zeros((1, 2, 2), np.float32), np.zeros((1, 2, 2), np.float32),
                         np.zeros((1, 2, 2), np.float32), np.zeros((1, 2)), np.zeros(1), np.ones(2), np.ones(2),
                         np.zeros(1), np.zeros(1, np.float32), np.zeros((1, 2)))
        k.closing_taxicab(np.zeros((2, 2), bool), 1, np.zeros((2, 2), bool))   # sections found, cut out
        pts, ij, band = np.zeros(1), np.zeros(1, np.int64), np.zeros((2, 2), np.float32)   # sections in pieces
        k.pieced_points(np.ones(2), np.ones(2), 0, 1, 0, 1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                        1.0, np.zeros((1, 1), bool), 1.0, np.zeros((2, 2), bool), ij, ij, pts, pts)
        k.pieced_values(img2, ij, ij, pts, pts, 1, 0.0, 0.0, 1.0, band[:1], np.zeros((2, 2), bool))
        i2_ = np.zeros(2, np.int64)
        for dt in (np.uint16, np.float32):                                # a bank plane's reference
            k.plane_reference(np.zeros((1, 1), dt), 1.0, True, np.zeros((1, 1), dt), 0.0, False, i2_, i2_,
                              np.ones(2), np.zeros(2), i2_, i2_, np.ones(2), np.zeros(2),
                              np.zeros((2, 2), np.float32, order="F"))         # column-major, as numpy's
        b, f32 = np.zeros((2, 2), bool), np.float32(0.5)
        three = np.zeros(3, np.float32)
        atlas_args = (b, np.zeros((2, 2), np.int64), np.zeros((2, 2), np.int32), np.zeros((1, 3), np.float32), True,
                      True, f32, three, f32, f32, f32, f32, b, b, True, f32, three)
        k.overlay_pixels(np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), np.uint8), *atlas_args)
        k.composite_pixels(np.zeros((1, 2, 2), np.float32), np.zeros(1, np.float32), np.ones(1, np.float32),
                           np.zeros((1, 3), np.float32), np.zeros((2, 2, 3), np.uint8), 2, 2, *atlas_args)
        k.block_mean3d(np.zeros((2, 2, 2), np.uint16), 2, np.zeros((1, 1, 1), np.float32))
        flags = np.zeros(2, bool)
        k.rgba_voxels(np.zeros((1, 2), np.float32), np.zeros(1, np.int64), np.zeros(1, np.float32),
                      np.ones(1, np.float32), np.zeros((1, 3), np.float32), f32, f32, f32, f32, flags, True, flags,
                      flags, True, f32, three, three, np.zeros((2, 4), np.uint8))
        _kernel_ready = True
        return True
    except Exception as exc:                                       # noqa: BLE001
        log.info("could not warm the atlas loops: %s", exc)
        return False


def warm_gpu() -> bool:
    """With an NVIDIA GPU in use, what its first use would wait for, done now: CUDA's libraries loaded and DEPTH's
    two networks ready on the card (DEPTH_DEVICE cuda or auto: ~2 s, once a process), and the rebuild's loop compiled
    (CuPy keeps it on disk after the first time). Nothing without a card. True if anything was warmed."""
    did = False
    if _depth_device() == "cuda":
        import depth_registration as D                          # noqa: PLC0415, N812
        from depth_registration import place, slides            # noqa: PLC0415
        if D.model_installed():
            place.stage_a(D.models_dir(), DEPTH_THREADS or max(1, (os.cpu_count() or 2) // max(1, min(8, os.cpu_count() or 1))))
            if (D.models_dir() / "slide_seg.onnx").exists():
                slides._session()
            did = True
    cp = _gpu()
    if cp is not None:
        from . import _atlas_cuda                               # noqa: PLC0415
        _atlas_cuda.warm(cp)
        did = True
    return did


def warm_kernels_async(then: Optional[Callable[[], None]] = None) -> threading.Thread:
    """warm_kernels() on a thread of its own (then `then`, if given); until it is done, _kernels() hands the
    work to numpy instead of waiting."""
    global _warming

    def run():
        try:
            warm_kernels()
            if then is not None:
                then()
        except Exception as exc:                                   # noqa: BLE001
            log.debug("warming up: %s", exc)
        try:
            warm_gpu()
        except Exception as exc:                                   # noqa: BLE001
            log.debug("warming up the GPU: %s", exc)
    t = threading.Thread(target=run, name="atlas-warm-up", daemon=True)
    _warming = t
    t.start()
    return t


MEAN_THREADS = 0                  # crop_mean's bands of a large crop at once (0: half the cores, at most four)
MEAN_BAND_PX = 4_000_000          # ... a crop of more pixels than this split into bands


def _banded_block_sums(kern, m, H: int, W: int, k: int, rr0: int, rr1: int, cc0: int, cc1: int, step: int,
                       f: int, unmix: Optional[tuple] = None) -> np.ndarray:
    """crop_mean's block sums (int64) of the view's [rr0, rr1) x [cc0, cc1), a large one in bands of whole blocks
    on threads (the compiled loop lets go of the interpreter): along the view's rows where a file row is one of
    them (turns 0, 2), along its columns otherwise, so each band still reads its file rows once along their
    length. Whole numbers added: the same sums to the last bit however they are split (a whole slide for the
    slide model, 2.8-4.6 -> 0.2-0.3 s on 4 threads: the bands' sums stay in the cache; 2026-11-05). `unmix`
    (the source's file, fraction, background): a corrected channel's sums (Slide.set_unmix)."""
    def one(a0, a1, b0, b1):
        src = _file_block(m, H, W, k, a0, a1, b0, b1)
        h, w = a1 - a0, b1 - b0
        nr, nc = -(-h // step), -(-w // step)
        s = np.zeros((-(-nr // f), -(-nc // f)), np.int64)
        if unmix is None:
            kern.view_block_sums(np.asarray(src), k, h, w, step, f, s)
        else:
            ms, frac, bg = unmix
            kern.unmix_view_block_sums(np.asarray(src), np.asarray(_file_block(ms, H, W, k, a0, a1, b0, b1)), k, h, w,
                                       step, f, frac, bg, s)
        return s
    h, w = rr1 - rr0, cc1 - cc0
    threads = MEAN_THREADS or max(1, min(4, (os.cpu_count() or 2) // 2))
    if threads < 2 or (-(-h // step)) * (-(-w // step)) <= MEAN_BAND_PX:
        return one(rr0, rr1, cc0, cc1)
    along_rows = k in (0, 2)
    n = h if along_rows else w
    unit = step * f                                             # a band starts on a block's first view pixel
    per = max(unit, -(-n // (threads * 2) // unit) * unit)
    cuts = list(range(0, n, per)) + [n]
    from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415
    with ThreadPoolExecutor(threads, thread_name_prefix="atlas-mean") as pool:
        if along_rows:
            parts = list(pool.map(lambda ab: one(rr0 + ab[0], rr0 + ab[1], cc0, cc1), zip(cuts, cuts[1:])))
        else:
            parts = list(pool.map(lambda ab: one(rr0, rr1, cc0 + ab[0], cc0 + ab[1]), zip(cuts, cuts[1:])))
    return np.concatenate(parts, axis=0 if along_rows else 1)


def _file_block(m, H: int, W: int, k: int, a0: int, a1: int, b0: int, b1: int):
    """The block of a file (H, W) under the view's rows a0:a1, columns b0:b1, the view turned k quarter turns."""
    return (m[a0:a1, b0:b1] if k == 0 else m[H - b1:H - b0, a0:a1] if k == 1
            else m[H - a1:H - a0, W - b1:W - b0] if k == 2 else m[b0:b1, W - a1:W - a0])


def _banded_unmix_view(kern, mt, ms, H: int, W: int, k: int, rr0: int, rr1: int, cc0: int, cc1: int, step: int,
                       frac, bg) -> np.ndarray:
    """Slide.crop()'s image of a corrected channel (the compiled unmix_view), a large one in bands on threads as
    _banded_block_sums: bands of whole steps, along the file's rows."""
    h, w = rr1 - rr0, cc1 - cc0
    out = np.empty((-(-h // step), -(-w // step)), np.float32)

    def one(a0, a1, b0, b1):
        o = out[(a0 - rr0) // step:-(-(a1 - rr0) // step), (b0 - cc0) // step:-(-(b1 - cc0) // step)]
        kern.unmix_view(np.asarray(_file_block(mt, H, W, k, a0, a1, b0, b1)),
                        np.asarray(_file_block(ms, H, W, k, a0, a1, b0, b1)), k, a1 - a0, b1 - b0, step, frac, bg, o)
    threads = MEAN_THREADS or max(1, min(4, (os.cpu_count() or 2) // 2))
    if threads < 2 or out.size <= MEAN_BAND_PX // 4:
        one(rr0, rr1, cc0, cc1)
        return out
    along_rows = k in (0, 2)
    n = h if along_rows else w
    per = max(step, -(-n // (threads * 2) // step) * step)
    cuts = list(range(0, n, per)) + [n]
    from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415
    with ThreadPoolExecutor(threads, thread_name_prefix="atlas-unmix") as pool:
        if along_rows:
            list(pool.map(lambda ab: one(rr0 + ab[0], rr0 + ab[1], cc0, cc1), zip(cuts, cuts[1:])))
        else:
            list(pool.map(lambda ab: one(rr0, rr1, cc0 + ab[0], cc0 + ab[1]), zip(cuts, cuts[1:])))
    return out


def _pool(name: str):
    """Threads for a job's independent parts (a section each, a pair of sections each): half the cores, at
    most six - scipy and numpy let go of the interpreter for the work itself."""
    from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415
    return ThreadPoolExecutor(max(1, min(6, (os.cpu_count() or 2) // 2)), thread_name_prefix=name)


class Cancelled(RuntimeError):
    """A long job stopped because the user asked it to."""


# ------------------------------------------------------------------------------------------- atlases

# BrainGlobe atlases worth offering for coronal mouse sections. All share the CCFv3 reference space, so a
# Placement made against one is valid in another.
# The Kim lab's unified atlas (Chon et al. 2019) is the Franklin-Paxinos labels brought into the Allen CCFv3 space
# (unified with Allen's where Paxinos has none): its regions are named as in Paxinos. The Allen atlas names them
# as Allen does. Both share the Allen reference brain, so placements carry over between them.
ATLASES = {
    "kim_ccfbulb_mouse_20um": "Franklin-Paxinos labels (Kim lab unified atlas v2), the olfactory bulb's front from "
                              "Allen CCFv3, 20 µm",
    "kim_ccfbulb_mouse_10um": "Franklin-Paxinos labels (Kim lab unified atlas v1), the olfactory bulb's front from "
                              "Allen CCFv3, 10 µm",
    "kim_ccfbulb_mouse_25um": "Franklin-Paxinos labels (Kim lab unified atlas v1), the olfactory bulb's front from "
                              "Allen CCFv3, 25 µm",
    "allen_mouse_10um": "Allen labels (Allen mouse brain atlas, CCFv3), 10 µm",
    "allen_mouse_25um": "Allen labels (Allen mouse brain atlas, CCFv3), 25 µm",
}
# Atlases no longer offered, each with the one that has all its labels and more: a registration, series or setting
# that names one opens with the other. The Kim lab's labels alone (v2 at 20 µm, the default until 23 Oct 2026; v1
# at 10 and 25 µm) leave the front of the bulbs bare; each combined atlas has them, unchanged, and the bulbs' front
# besides (they stay installed: the combined ones are made from them).
RETIRED_ATLASES = {"kim_mouse_isotropic_20um": "kim_ccfbulb_mouse_20um", "kim_mouse_10um": "kim_ccfbulb_mouse_10um",
                   "kim_mouse_25um": "kim_ccfbulb_mouse_25um"}


def current_atlas(name: str) -> str:
    """`name`, or the atlas offered in place of a retired one (RETIRED_ATLASES)."""
    return RETIRED_ATLASES.get(name, name)


# Atlases made here from two BrainGlobe atlases: {name: (labels, labels for the planes in front of the first's)}.
# The Kim lab's Franklin-Paxinos labels begin ~1 mm into the box, at the middle of the olfactory bulb (where the
# Paxinos plates begin); Allen's CCFv3 labels the bulb from the box's front plane, coarsely (main olfactory bulb,
# its nerve layer, olfactory areas - the same ids in both). Both are on Allen's reference brain (their brain
# masks agree, Dice 0.98, with no shift), so the planes in front of the Kim labels take the Allen labels there.
COMBINED_ATLASES = {"kim_ccfbulb_mouse_20um": ("kim_mouse_isotropic_20um", "allen_mouse_25um"),
                    "kim_ccfbulb_mouse_10um": ("kim_mouse_10um", "allen_mouse_10um"),
                    "kim_ccfbulb_mouse_25um": ("kim_mouse_25um", "allen_mouse_25um")}
COMBINED_VERSION = "1.1"         # 1.1: stray cortical labels in subcortical tissue relabelled (clean_cortex_islands)
# The default: the Kim labels with the bulbs' front from the CCF - the same regions as the Kim labels behind it, and
# outlines on the bulb tips that begin a whole-brain series, which the Kim labels leave bare (2026-10-23)
DEFAULT_ATLAS = "kim_ccfbulb_mouse_20um"
GIN = "https://gin.g-node.org/BrainGlobe/atlases/raw/master"


def brainglobe_dir() -> Path:
    """Where BrainGlobe keeps atlases (shared with brainglobe-atlasapi, so either can download them)."""
    env = os.environ.get("BRAINGLOBE_DIR")
    return Path(env) if env else Path.home() / ".brainglobe"


def installed_atlas(name: str) -> Optional[Path]:
    """The folder of the newest installed version of `name`, or None."""
    root = brainglobe_dir()
    if not root.exists():
        return None
    found = [p for p in root.glob(f"{name}_v*") if (p / "metadata.json").exists()]
    if not found:
        return None

    def version(p: Path):
        try:
            return tuple(int(x) for x in p.name.rsplit("_v", 1)[1].split("."))
        except ValueError:
            return (0,)
    return max(found, key=version)


def latest_version(name: str, timeout: float = 60.0) -> str:
    """The newest version of `name` BrainGlobe lists (its last_versions.conf)."""
    with urllib.request.urlopen(f"{GIN}/last_versions.conf", timeout=timeout) as r:
        for line in r.read().decode("utf-8", "replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip()
    raise ValueError(f"BrainGlobe does not list an atlas called {name}")


def download_atlas(name: str, progress: Optional[Callable[[int, int], None]] = None,
                   cancelled: Optional[Callable[[], bool]] = None) -> Path:
    """Download and unpack `name` into the BrainGlobe folder; return the unpacked folder.

    Resumes a partial download. `progress(done_bytes, total_bytes)` is called as data arrive (total_bytes 0
    when the server does not say) and
    `cancelled()` is polled between blocks. A combined atlas (COMBINED_ATLASES) is built from its two, each
    downloaded first if it is not installed."""
    if name in COMBINED_ATLASES:
        for part in COMBINED_ATLASES[name]:
            if installed_atlas(part) is None:
                download_atlas(part, progress, cancelled)
        return build_combined_atlas(name)
    version = latest_version(name)
    root = brainglobe_dir()
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_v{version}"
    archive = root / f"{stem}.tar.gz"
    url = f"{GIN}/{stem}.tar.gz"
    done = archive.stat().st_size if archive.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        # 0: the server did not say how much (GIN sends no Content-Length for allen_mouse_25um_v1.2: 17 Dec 2026)
        length = r.headers.get("Content-Length")
        total = int(length) + done if length else 0
        if done and r.status != 206:                      # the server ignored the range: start again
            done, total = 0, int(length or 0)
        with open(archive, "ab" if done else "wb") as f:
            while True:
                if cancelled and cancelled():
                    raise Cancelled("download canceled")
                block = r.read(1 << 20)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if progress:
                    progress(done, total)
    with tarfile.open(archive) as tar:
        tar.extractall(root)
    folder = root / stem
    if not (folder / "metadata.json").exists():
        raise RuntimeError(f"{archive.name} did not unpack into {folder}")
    archive.unlink(missing_ok=True)
    return folder


def build_combined_atlas(name: str, root: Optional[Path] = None) -> Path:
    """Make the combined atlas `name` (COMBINED_ATLASES) in the BrainGlobe folder (or `root`) from its two installed
    atlases and return its folder: the first's labels, reference brain and structures, and in the planes in front of
    its first labeled one the second's labels (nearest voxel), each as its own id where the first has that id, else
    as its nearest ancestor the first has. The volumes go through a few planes at a time (a 10-um annotation is
    4.8 GB)."""
    import shutil                                               # noqa: PLC0415
    import tifffile                                             # noqa: PLC0415
    base_name, front_name = COMBINED_ATLASES[name]
    base, front = Atlas.load(base_name), Atlas.load(front_name)
    if not np.allclose(base.extent_um, front.extent_um, atol=max(base.resolution.max(), front.resolution.max())):
        raise ValueError(f"{base_name} and {front_name} are not on the same reference space")
    ann = base.annotation                                       # memory-mapped
    shape = tuple(int(n) for n in ann.shape)
    first = next((k for k in range(shape[0]) if np.asarray(ann[k]).any()), shape[0])
    root = Path(root) if root is not None else brainglobe_dir()
    folder = root / f"{name}_v{COMBINED_VERSION}"
    tmp = root / f"{name}_v{COMBINED_VERSION}.building"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    out = tifffile.memmap(str(tmp / "annotation.tiff"), shape=shape, dtype=ann.dtype)   # uncompressed, as BrainGlobe
    chunk = max(1, int(2e8 // max(1, int(np.prod(shape[1:])) * ann.dtype.itemsize)))
    for k in range(first, shape[0], chunk):
        out[k:k + chunk] = ann[k:k + chunk]
    if first > 0:
        # the second's voxel under each of the first's voxel centers in those planes
        idx = [np.minimum(((np.arange(n) + 0.5) * base.resolution[a] / front.resolution[a]).astype(np.int64),
                          front.shape[a] - 1) for a, n in enumerate((first, shape[1], shape[2]))]
        known = set(base.structures)
        mapping = {}
        for k in range(0, first, chunk):
            lab = np.asarray(front.annotation[np.ix_(idx[0][k:k + chunk], idx[1], idx[2])]).astype(np.int64)
            for sid in np.unique(lab):
                sid = int(sid)
                if sid in mapping:
                    continue
                if sid == 0 or sid in known:
                    mapping[sid] = sid
                    continue
                path = front.structures.get(sid, {}).get("structure_id_path", [])
                mapping[sid] = next((int(p) for p in reversed(path[:-1]) if int(p) in known), 0)
            keys = np.array(sorted(mapping))
            out[k:min(k + chunk, first)] = np.array([mapping[s] for s in keys])[np.searchsorted(keys, lab)].astype(
                ann.dtype)
    out.flush()
    fixed = clean_cortex_islands(out, base.structures, float(base.resolution[0]))
    out.flush()
    del out
    for f in ("reference.tiff", "structures.json", "structures.csv"):
        if (base.folder / f).exists():
            shutil.copyfile(base.folder / f, tmp / f)
    meta = dict(base.metadata)
    meta.update({"name": name.rsplit("_", 1)[0], "version": COMBINED_VERSION,
                 "citation": f"{base.metadata.get('citation', base_name)}; olfactory bulb front: "
                             f"{front.metadata.get('citation', front_name)}",
                 "additional_references": list(base.metadata.get("additional_references") or [])
                 + [front.metadata.get("citation", front_name)],
                 "combined_from": {"labels": base.folder.name, "front_planes": front.folder.name,
                                   "front_planes_um": [0.0, first * float(base.resolution[0])]},
                 "relabelled": fixed})
    (tmp / "metadata.json").write_text(json.dumps(meta))
    (tmp / "README.txt").write_text(
        f"Made by FathomScan from {base.folder.name} and {front.folder.name}: the labels of the first, and in its\n"
        f"planes 0-{first - 1} (in front of its first labeled plane, AP < {first * base.resolution[0]:g} um) the\n"
        "labels of the second at the nearest voxel. Reference brain and structures: the first's.\n")
    shutil.rmtree(folder, ignore_errors=True)
    tmp.rename(folder)
    return folder


ISLAND_SHARE = 0.01               # a piece of cortex this small next to the cortex's largest ...
ISLAND_ROUND = 0.05               # ... with no more than this of what lies round it cortex, or outside the brain, is a
                                  # stray label: given the label most of what lies round it is


def clean_cortex_islands(ann, structures: dict, res_um: float) -> list:
    """Stray cortical labels in an annotation volume (in place; a memory map will do): every piece of isocortex -
    its labels together - that is a small part of it (ISLAND_SHARE of its largest piece) and lies inside other tissue
    (ISLAND_ROUND: neither cortex nor the outside round it) takes the label that most of what lies round it has. The
    Kim lab atlas labels two such islands in the lateral hypothalamus as Cg2 layer 2/3 (12 Nov 2026). Found on a
    grid of about 25 um (the 10-um atlas's in blocks), relabelled at full resolution. Returns what was done:
    [{label, became, voxels, at_um}]."""
    iso = np.array(sorted(sid for sid, st in structures.items()
                          if any(structures.get(int(p), {}).get("acronym") == "Isocortex"
                                 for p in st.get("structure_id_path", []))), np.int64)
    if not iso.size:
        return []
    f = max(1, int(round(25.0 / max(res_um, 1e-6))))
    shape = tuple(int(n) for n in ann.shape)
    cs = tuple(-(-n // f) for n in shape)
    cortex = np.zeros(cs, bool)
    brain = np.zeros(cs, bool)
    step = max(f, (int(4e7 // max(1, shape[1] * shape[2])) // f) * f)
    for k in range(0, shape[0], step):                          # a few planes at a time
        a = np.asarray(ann[k:k + step])
        c = np.isin(a, iso)
        b = a > 0
        if f > 1:
            pad = [(0, (-n) % f) for n in a.shape]
            c = np.pad(c, pad).reshape(-1, f, cs[1], f, cs[2], f).any(axis=(1, 3, 5))
            b = np.pad(b, pad).reshape(-1, f, cs[1], f, cs[2], f).any(axis=(1, 3, 5))
        cortex[k // f:k // f + c.shape[0]] |= c
        brain[k // f:k // f + b.shape[0]] |= b
    lab, n = ndimage.label(cortex)
    if n < 2:
        return []
    sizes = ndimage.sum(cortex, lab, range(1, n + 1))
    done = []
    for j, sl in enumerate(ndimage.find_objects(lab)):
        if sl is None or sizes[j] >= ISLAND_SHARE * sizes.max():
            continue
        grow = tuple(slice(max(0, q.start - 3), q.stop + 3) for q in sl)
        piece = lab[grow] == j + 1
        ring = ndimage.binary_dilation(piece, iterations=2) & ~piece
        if not ring.any():
            continue
        if cortex[grow][ring].mean() > ISLAND_ROUND or (~brain[grow][ring]).mean() > ISLAND_ROUND:
            continue
        # at full resolution: its cortical voxels, and the label most of what lies round them has
        fine = tuple(slice(q.start * f, min(nn, q.stop * f)) for q, nn in zip(grow, shape))
        sub = np.asarray(ann[fine])
        inside = np.repeat(np.repeat(np.repeat(piece, f, 0), f, 1), f, 2)[:sub.shape[0], :sub.shape[1], :sub.shape[2]]
        mine = inside & np.isin(sub, iso)
        if not mine.any():
            continue
        around = ndimage.binary_dilation(mine, iterations=2 * f) & ~mine
        vals, counts = np.unique(sub[around], return_counts=True)
        keep = (vals > 0) & ~np.isin(vals, iso)
        if not keep.any():
            continue
        new = int(vals[keep][np.argmax(counts[keep])])
        olds, ocounts = np.unique(sub[mine], return_counts=True)
        sub[mine] = new
        ann[fine] = sub
        zz, yy, xx = np.nonzero(mine)
        done.append({"label": structures.get(int(olds[np.argmax(ocounts)]), {}).get("acronym", ""),
                     "became": structures.get(new, {}).get("acronym", ""), "voxels": int(mine.sum()),
                     "at_um": [round(float((zz.mean() + fine[0].start) * res_um)),
                               round(float((yy.mean() + fine[1].start) * res_um)),
                               round(float((xx.mean() + fine[2].start) * res_um))]})
        log.info("atlas: %d voxels labeled %s inside %s relabelled", done[-1]["voxels"], done[-1]["label"],
                 done[-1]["became"])
    return done


def combined_needs_update(name: str) -> bool:
    """Whether a combined atlas is installed only as an older build than COMBINED_VERSION (made again from its two,
    already installed: update_combined_atlas)."""
    if name not in COMBINED_ATLASES:
        return False
    folder = installed_atlas(name)
    if folder is None:
        return False
    try:
        have = tuple(int(x) for x in folder.name.rsplit("_v", 1)[1].split("."))
    except ValueError:
        return False
    return have < tuple(int(x) for x in COMBINED_VERSION.split("."))


_PAX = re.compile(r"^(A\d[^ ]*) \(([^)]+)\)(-.+)?$")


def paxinos_first(acr: str) -> str:
    """An acronym of the Franklin-Paxinos labels (Kim lab atlas) with the familiar name first and the area's number
    after it in brackets - "A24b (Cg1)" as "Cg1 (A24b)", a layer's "A24b (Cg1)-5" as "Cg1-5 (A24b)" (user, 12 Nov
    2026); any other acronym as it is."""
    m = _PAX.match(acr or "")
    if not m:
        return acr
    return f"{m.group(2)}{m.group(3) or ''} ({m.group(1)})"


class Atlas:
    """A BrainGlobe atlas read from its folder: annotation and reference volumes, structures, metadata.

    The volumes are memory-mapped where the TIFFs allow it (BrainGlobe writes them uncompressed), so a
    10-µm atlas costs nothing until planes are sampled from it."""

    def __init__(self, folder):
        import tifffile                                        # noqa: PLC0415
        self.folder = Path(folder)
        self.metadata = json.loads((self.folder / "metadata.json").read_text())
        self.name = self.metadata.get("name", self.folder.name)
        if self.metadata.get("orientation", "asr") != "asr":
            raise ValueError(f"{self.folder.name}: orientation {self.metadata.get('orientation')} - "
                             "only BrainGlobe's standard 'asr' is supported")
        self.resolution = np.array(self.metadata["resolution"], float)      # um per voxel, (ap, dv, ml)

        def volume(fname):
            path = self.folder / fname
            try:
                return tifffile.memmap(str(path), mode="r")
            except Exception:                                  # noqa: BLE001 - compressed: read it
                return tifffile.imread(str(path))
        self.annotation = volume("annotation.tiff")
        self.reference = volume("reference.tiff")
        self.shape = np.array(self.annotation.shape)
        self.extent_um = self.shape * self.resolution
        self.structures = {int(s["id"]): s for s in json.loads((self.folder / "structures.json").read_text())}
        self._ref_scale = None

    @classmethod
    def load(cls, name: str = DEFAULT_ATLAS) -> "Atlas":
        folder = installed_atlas(name)
        if folder is None:
            raise FileNotFoundError(f"atlas {name} is not installed in {brainglobe_dir()}")
        return cls(folder)

    @property
    def midline_ml_um(self) -> float:
        return float(self.extent_um[2] / 2.0)

    def sample(self, pts_um: np.ndarray, which: str = "annotation") -> np.ndarray:
        """Values at atlas points (..., 3) in um: the voxel's label, or the reference interpolated linearly.
        Voxel i spans i to i + 1 voxels (BrainGlobe's convention, as its structure_from_coords: a point's
        voxel is floor(um / resolution)). Points outside the volume give 0."""
        pts = np.asarray(pts_um, float)
        idx = pts / self.resolution
        flat = idx.reshape(-1, 3).T
        if which == "annotation":
            ijk = np.floor(flat).astype(np.int64)
            ok = np.all((ijk >= 0) & (ijk < self.shape[:, None]), axis=0)
            out = np.zeros(flat.shape[1], np.int64)
            if ok.any():
                out[ok] = np.asarray(self.annotation[ijk[0, ok], ijk[1, ok], ijk[2, ok]])
            return out.reshape(pts.shape[:-1])
        vol = self.reference
        out = ndimage.map_coordinates(vol, flat - 0.5, order=1, mode="constant", cval=0.0)   # centers at i + 0.5
        return out.reshape(pts.shape[:-1]).astype(np.float32)

    # ---- the ontology
    def path_of(self, sid: int) -> list:
        s = self.structures.get(int(sid))
        return list(s["structure_id_path"]) if s else []

    def acronym(self, sid: int) -> str:
        s = self.structures.get(int(sid))
        return s["acronym"] if s else ""

    def shown(self, sid: int) -> str:
        """A region's acronym as people read it (paxinos_first): what the windows show; files keep acronym()."""
        return paxinos_first(self.acronym(sid))

    def name_of(self, sid: int) -> str:
        s = self.structures.get(int(sid))
        return s["name"] if s else ""

    def colour(self, sid: int) -> tuple:
        s = self.structures.get(int(sid))
        return tuple(s.get("rgb_triplet", (200, 200, 200))) if s else (0, 0, 0)

    def max_depth(self) -> int:
        return max(len(s["structure_id_path"]) for s in self.structures.values())

    def at_depth(self, sid: int, depth: int) -> int:
        """The ancestor of `sid` at ontology depth `depth` (1 = root), or `sid` if it is shallower."""
        p = self.path_of(sid)
        if not p:
            return 0
        return int(p[min(depth, len(p)) - 1])


# --------------------------------------------------------------------------------------------- slide

def _channel_name(path: Path) -> str:
    """A stitched file's channel when it is not a wavelength: what follows stitched_ch (an imported image's gray,
    red, green, blue, c1, ...)."""
    stem = Path(path).stem
    return stem[len("stitched_ch"):] if stem.lower().startswith("stitched_ch") and len(stem) > 11 else stem


from .readers import SUFFIXES as IMAGE_SUFFIXES  # noqa: E402 - every format readers.py reads
IMPORTED_SUFFIX = "_atlas"          # an image's slide folder: beside it, its name and this


def is_stitched_file(path) -> bool:
    """A scan's own stitched image (its folder is the slide), not an image to import."""
    return Path(path).name.lower().startswith("stitched_ch") and Path(path).suffix.lower() in (".tif", ".tiff")


def image_slide_folder(path) -> Path:
    """Where an image's slide is made (slide_from_image): a folder beside it."""
    path = Path(path)
    return path.parent / f"{path.stem}{IMPORTED_SUFFIX}"


def image_pixel_size(path) -> Optional[float]:
    """Micrometers per pixel an image file says it has (TIFF resolution tags or our own description), if any."""
    from . import readers                                      # noqa: PLC0415
    try:
        return readers.scenes(path)[0].um_per_px
    except Exception:                                          # noqa: BLE001
        return None


def slide_from_image(path, um_per_px: float, **how) -> Path:
    """A slide made from an image file of any microscope - a slide scanned elsewhere, or sections photographed: its
    channels written as stitched_ch<name>.tif (uint16, with the pixel size) into a folder beside it, so that it
    opens, is found and placed like a scan's (importing.import_image, which reads the file with readers.py;
    `how`: its scene, shrink, channels, one_section, brightfield, um_per_px_set). `um_per_px` is used when the file does not
    say its own. Kept: made again only when the image changes. Returns the folder."""
    from .importing import import_image                         # noqa: PLC0415
    return import_image(path, um_per_px, **how)


def find_slide_folders(root, depth: int = 4) -> list:
    """The folders under `root` (itself included) holding a scan's stitched images, in path order (a scan's areas
    in the order they were scanned) - not the slide folders made from images."""
    root = Path(root)
    out = []

    def walk(d: Path, left: int) -> None:
        try:
            if any(d.glob("stitched_ch*.tif")):
                out.append(d)
                return
            if left <= 0:
                return
            for sub in sorted(x for x in d.iterdir() if x.is_dir() and not x.name.startswith(".")
                              and x.name not in (DEPTH_CACHE, "__pycache__")):
                walk(sub, left - 1)
        except OSError:
            return
    walk(root, depth)
    return out


class Slide:
    """The stitched channels of one scan, read lazily, seen turned `turn` quarter turns clockwise.

    The stitched files keep the stage's orientation, in which sections can lie on their side; turning the
    view changes nothing on disk. All section boxes are in the turned view's full-resolution pixels."""

    def __init__(self, paths: dict, um_per_px: Optional[float] = None, turn: int = 0):
        import tifffile                                        # noqa: PLC0415
        from .compose import pixel_size_of                     # noqa: PLC0415
        if not paths:
            raise ValueError("no stitched images were given")
        self.paths = {k: str(v) for k, v in paths.items()}
        self.maps = {}
        for name, p in self.paths.items():
            try:
                self.maps[name] = tifffile.memmap(p, mode="r")
            except Exception:                                  # noqa: BLE001
                self.maps[name] = tifffile.imread(p)
        shapes = {m.shape for m in self.maps.values()}
        if len(shapes) != 1:
            raise ValueError(f"the channels differ in size: {sorted(shapes)}")
        self.file_shape = next(iter(shapes))
        self.um_per_px = um_per_px or pixel_size_of(next(iter(self.paths.values()))) or 1.0
        self.turn = int(turn) % 4
        self.unmix: dict = {}                                  # {target: {source: fraction}} - set_unmix
        self._unmix_bg: dict = {}

    # ---- bleed-through: a fixed fraction of one channel taken off another (12 Nov 2026: tdTomato in the 473 channel)

    def set_unmix(self, rules: Optional[dict]) -> None:
        """Take `fraction` x the source's rise above the tissue at large (unmix_background; nothing where it is
        below that) off a target channel wherever this slide's pixels are read: {target: {source: fraction}}. A
        fluorophore that shows in another channel (tdTomato, excited a little at 473 nm, through the multiband
        cube's red band) shows there as a fixed fraction of its own channel's signal; measured from the tissue at
        large, not the glass, the tissue's own glow in the source (not the fluorophore's) takes nothing off the
        target. One step only: a channel that is itself corrected is no source (the first target named keeps its
        rule). Channels the slide does not have, fractions of 0 or less, are left out."""
        clean: dict = {}
        for t, srcs in (rules or {}).items():
            for s, k in (srcs or {}).items():
                try:
                    k = float(k)
                except (TypeError, ValueError):
                    continue
                if str(t) in self.maps and str(s) in self.maps and str(t) != str(s) and k > 0:
                    clean.setdefault(str(t), {})[str(s)] = round(k, 6)
        kept: dict = {}
        for t, srcs in clean.items():
            if any(t in v for v in kept.values()):              # a source of a rule already kept
                continue
            srcs = {s: k for s, k in srcs.items() if s not in kept}
            if srcs:
                kept[t] = srcs
        self.unmix = kept
        self._unmix_bg = {}

    def unmix_of(self, name: str) -> Optional[list]:
        """A channel's correction as [[source, fraction], ...] (what caches are keyed by), or None."""
        u = self.unmix.get(name)
        return [[s, k] for s, k in sorted(u.items())] if u else None

    def unmix_background(self, source: str) -> float:
        """The source channel's level in the tissue at large on this slide (tissue_level of its overview): above
        it, the fluorophore."""
        if source not in self._unmix_bg:
            ov, _step = self.overview(source)
            self._unmix_bg[source] = tissue_level(ov)
        return self._unmix_bg[source]

    def _unmixed(self, name: str, img: np.ndarray, sources: dict) -> np.ndarray:
        """`img` of channel `name` with its correction applied, `sources` the same pixels of each source: whole
        counts, 1 to 65535 where the slide was scanned (0 stays 0: no image there)."""
        out = np.asarray(img, np.float32).copy()
        for s, k in self.unmix[name].items():
            out -= np.float32(k) * np.maximum(np.asarray(sources[s], np.float32) - np.float32(self.unmix_background(s)),
                                              np.float32(0.0))
        return np.where(img > 0, np.clip(np.rint(out), 1.0, 65535.0), 0.0).astype(np.float32)

    @classmethod
    def from_folder(cls, folder, turn: int = 0) -> "Slide":
        from .compose import channel_of                        # noqa: PLC0415
        files = sorted(Path(folder).glob("stitched_ch*.tif"))
        if not files:
            raise FileNotFoundError(f"no stitched_ch*.tif in {folder}")
        from .importing import scan_px                         # noqa: PLC0415 - given in place of a wrong one
        slide = cls({channel_of(p) or _channel_name(p): p for p in files}, scan_px(folder), turn=turn)
        slide.set_unmix(_unmix.read(folder))                   # the scan's bleed-through rule, if it has one
        return slide

    @property
    def channels(self) -> list:
        return list(self.maps)

    @property
    def shape(self) -> tuple:
        h, w = self.file_shape
        return (w, h) if self.turn % 2 else (h, w)

    def crop(self, name: str, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> np.ndarray:
        """Rows r0:r1, columns c0:c1 of the turned view (clipped to the slide), every `step`th pixel - with the
        channel's bleed-through taken off (set_unmix)."""
        if name not in self.unmix:
            return self._crop_raw(name, r0, r1, c0, c1, step)
        fast = self._unmix_fast(name)
        if fast is not None:
            vh, vw = self.shape
            rr0, rr1 = max(0, int(r0)), min(vh, int(r1))
            cc0, cc1 = max(0, int(c0)), min(vw, int(c1))
            if rr1 <= rr0 or cc1 <= cc0:
                return np.zeros((0, 0), np.float32)
            kern, ms, frac, bg = fast
            H, W = self.file_shape
            return _banded_unmix_view(kern, self.maps[name], ms, H, W, self.turn, rr0, rr1, cc0, cc1,
                                      max(1, int(step)), frac, bg)
        img = self._crop_raw(name, r0, r1, c0, c1, step)
        if img.size:
            img = self._unmixed(name, img, {s: self._crop_raw(s, r0, r1, c0, c1, step) for s in self.unmix[name]})
        return img

    def _unmix_fast(self, name: str):
        """(kernels, the source's file, fraction, background) for the compiled path of a corrected channel - one
        source, both files of whole numbers - else None (the numpy path; the same pixels)."""
        u = self.unmix.get(name)
        kern = _kernels()
        if kern is None or not u or len(u) != 1:
            return None
        (src, frac), = u.items()
        mt, ms = self.maps[name], self.maps[src]
        if mt.dtype.kind != "u" or ms.dtype.kind != "u":
            return None
        return kern, ms, np.float32(frac), np.float32(self.unmix_background(src))

    def _crop_raw(self, name: str, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> np.ndarray:
        """crop() as the file has it. A file mapped into memory is read with plain reads (_FileRows): the same
        pixels, but the reading lets the other threads run - copying out of the map held them all, the window
        among them, while the disk was read (2-12 s a section on a computer short of memory, 2026-12-07)."""
        H, W = self.file_shape
        vh, vw = self.shape
        r0, r1 = max(0, int(r0)), min(vh, int(r1))
        c0, c1 = max(0, int(c0)), min(vw, int(c1))
        if r1 <= r0 or c1 <= c0:
            return np.zeros((0, 0), np.float32)
        m = _FileRows.of(self.maps[name])
        k = self.turn
        kern = _kernels() if (k and step == 1) else None
        if kern is not None:
            # Whole rows of the file, turned in tiles: numpy would copy the turned view an element at a time,
            # across the file's rows - a quarter of a second for a section's channel, a tenth of that so.
            src = m[H - c1:H - c0, r0:r1] if k == 1 else (m[H - r1:H - r0, W - c1:W - c0] if k == 2
                                                           else m[c0:c1, W - r1:W - r0])
            out = np.empty((r1 - r0, c1 - c0), np.float32)
            kern.turned_copy(np.asarray(src), k, out)
            return out
        # Every `step`th row and column of the turned view, picked out of the file itself: only those rows are
        # read off the disk (a 20-um crop of a 1.7-um file reads a twelfth of it), not the whole block before
        # striding. The same pixels as striding the block (counting from the view's first row and column, which
        # is the file's last one where the turn reverses it - hence the offsets).
        if k == 0:
            a = m[r0:r1:step, c0:c1:step]
        elif k == 1:                                           # view[i, j] = file[H-1-j, i]
            a = np.rot90(np.asarray(m[H - c1 + (c1 - c0 - 1) % step:H - c0:step, r0:r1:step]), -1)
        elif k == 2:                                           # view[i, j] = file[H-1-i, W-1-j]
            a = np.asarray(m[H - r1 + (r1 - r0 - 1) % step:H - r0:step,
                             W - c1 + (c1 - c0 - 1) % step:W - c0:step])[::-1, ::-1]
        else:                                                  # view[i, j] = file[j, W-1-i]
            a = np.rot90(np.asarray(m[c0:c1:step, W - r1 + (r1 - r0 - 1) % step:W - r0:step]), 1)
        return np.ascontiguousarray(a, dtype=np.float32)      # one copy, in the view's own order

    def crop_mean(self, name: str, r0: int, r1: int, c0: int, c1: int, step: int = 1, f: int = 1) -> np.ndarray:
        """_block_mean(self.crop(name, r0, r1, c0, c1, step), f): the crop shrunk f times by averaging f x f
        blocks - summed straight off the file by the compiled loop, without the full-size crop in between,
        where that gives the same to the last bit: a file of whole numbers (unsigned), every block's sum below
        2^24 (float32 adds those exactly, in any order). A corrected channel (set_unmix): the means of its
        corrected crop."""
        if name in self.unmix:
            fast = self._unmix_fast(name) if f > 1 else None
            if fast is not None:
                vh, vw = self.shape
                rr0, rr1 = max(0, int(r0)), min(vh, int(r1))
                cc0, cc1 = max(0, int(c0)), min(vw, int(c1))
                if rr1 > rr0 and cc1 > cc0:
                    kern, ms, frac, bg = fast
                    H, W = self.file_shape
                    sums = _banded_block_sums(kern, self.maps[name], H, W, self.turn, rr0, rr1, cc0, cc1, int(step),
                                              int(f), (ms, frac, bg))
                    if sums.max() < 2 ** 24:
                        return sums.astype(np.float32) / np.float32(f * f)
            return _block_mean(self.crop(name, r0, r1, c0, c1, step), f)
        kern = _kernels() if f > 1 else None
        m = self.maps[name]
        if kern is not None and m.dtype.kind == "u":
            H, W = self.file_shape
            vh, vw = self.shape
            rr0, rr1 = max(0, int(r0)), min(vh, int(r1))
            cc0, cc1 = max(0, int(c0)), min(vw, int(c1))
            if rr1 > rr0 and cc1 > cc0:
                sums = _banded_block_sums(kern, m, H, W, self.turn, rr0, rr1, cc0, cc1, int(step), int(f))
                if sums.max() < 2 ** 24:
                    return sums.astype(np.float32) / np.float32(f * f)
        return _block_mean(self.crop(name, r0, r1, c0, c1, step), f)

    def overview(self, name: str, max_px: int = 2400) -> tuple:
        """The whole turned slide in one channel, decimated to at most `max_px` on its long side - kept in the
        slide folder's DEPTH_CACHE once made (fathomscan.atlasprep makes them during the scan), so that opening
        the atlas window does not read every file across again (0.5 s a channel, seconds just after a scan)."""
        vh, vw = self.shape
        step = max(1, int(math.ceil(max(vh, vw) / max_px)))
        f = self._overview_file(name, step)
        if f is not None and f.exists():
            try:
                got = np.load(f, allow_pickle=False)
                if got.shape == (-(-vh // step), -(-vw // step)):
                    return got.astype(np.float32, copy=False), step
            except (OSError, ValueError) as exc:
                log.debug("atlas: a kept overview could not be read (%s): %s", f.name, exc)
        ov = self.crop(name, 0, vh, 0, vw, step)
        if f is not None:
            try:
                f.parent.mkdir(exist_ok=True)
                whole = self.maps[name].dtype == np.uint16              # its values a file's, as they are
                tmp = f.with_name(f.stem + f".{os.getpid()}.{threading.get_ident()}.tmp.npy")
                np.save(tmp, ov.astype(np.uint16) if whole else ov, allow_pickle=False)
                os.replace(tmp, f)
            except OSError as exc:
                log.debug("atlas: overview not kept: %s", exc)
        return ov, step

    def _overview_file(self, name: str, step: int) -> Optional[Path]:
        """Where overview() keeps a channel's overview: by its file (name, size, time), the turn and the step."""
        import hashlib                                          # noqa: PLC0415
        try:
            path = Path(self.paths[name])
            st = path.stat()
        except (KeyError, OSError):
            return None
        what = [path.name, st.st_size, st.st_mtime_ns, int(self.turn), int(step), str(self.maps[name].dtype)]
        if self.unmix_of(name):                                # a corrected channel: by its correction too
            what.append([self.unmix_of(name), [self.unmix_background(s) for s, _k in self.unmix_of(name)]])
        key = hashlib.sha1(json.dumps(what).encode()).hexdigest()[:20]
        return path.parent / DEPTH_CACHE / f"overview_{key}.npy"


def estimate_unmix(slide: Slide, target: str, source: str) -> tuple:
    """How much of `source`'s signal shows in `target` on this slide (unmix.estimate on its overviews, the target
    uncorrected): (fraction, pixels used)."""
    s, step = slide.overview(source)
    vh, vw = slide.shape
    t = slide._crop_raw(target, 0, vh, 0, vw, step)             # the file's own target, uncorrected
    return _unmix.estimate(t, s)


# ------------------------------------------------------------------------------------------ sections

@dataclass
class Section:
    """One section on the slide: its box in the turned view's full-resolution pixels and its number.

    A section that came apart on the slide (its hemispheres, its olfactory bulbs lying apart, each perhaps turned
    or face down) holds its `pieces` and the size of the `frame` (rows, columns) they are set back together in;
    its box is then the box round all of them, and everything that reads its pixels sees the frame instead
    (section_view)."""
    number: int
    box: tuple                                   # (r0, c0, r1, c1)
    area_mm2: float = 0.0
    enabled: bool = True
    placement: Optional["Placement"] = None
    note: str = ""
    pieces: list = field(default_factory=list)   # Piece, the first the one the others are set against
    frame: tuple = ()                            # (rows, columns) of the frame the pieces are set into
    # Cells whose call someone corrected by eye (the atlas window's Review cells): [row, col, channel, 1 or 0] -
    # the cell's full-resolution position in the section's box (as detect_cells gives it), the marker channel, and
    # positive (1) or not (0) there. They override the threshold wherever cells are counted.
    cell_calls: list = field(default_factory=list)
    # Tissue in the box that find_sections gave to another section: a point inside each such piece ([row, col],
    # full resolution) - what reads the section for the fit leaves those pieces out (_drop_apart)
    apart: list = field(default_factory=list)

    @property
    def centre_px(self) -> tuple:
        r0, c0, r1, c1 = self.box
        return ((r0 + r1) / 2.0, (c0 + c1) / 2.0)

    def to_dict(self) -> dict:
        d = {"number": self.number, "box": list(self.box), "area_mm2": self.area_mm2,
             "enabled": self.enabled, "note": self.note}
        d["placement"] = self.placement.to_dict() if self.placement else None
        if self.pieces:
            d["pieces"] = [p.to_dict() for p in self.pieces]
            d["frame"] = [int(v) for v in self.frame]
        if self.cell_calls:
            d["cell_calls"] = [[float(r), float(c), str(ch), int(v)] for r, c, ch, v in self.cell_calls]
        if self.apart:
            d["apart"] = [[int(r), int(c)] for r, c in self.apart]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Section":
        s = cls(int(d["number"]), tuple(int(v) for v in d["box"]), float(d.get("area_mm2", 0.0)),
                bool(d.get("enabled", True)), None, d.get("note", ""))
        if d.get("placement"):
            s.placement = Placement.from_dict(d["placement"])
        if d.get("pieces"):
            s.pieces = [Piece.from_dict(p) for p in d["pieces"]]
            s.frame = tuple(int(v) for v in d["frame"])
        s.cell_calls = [[float(r), float(c), str(ch), int(v)] for r, c, ch, v in d.get("cell_calls", [])]
        s.apart = [[int(r), int(c)] for r, c in d.get("apart", [])]
        return s


CROP_MANY_THREADS = 4           # PiecedSlide.crop_many: bands read side by side
CALL_MATCH_PX = 1.5            # a corrected call holds for the cell found within this of where it was made


def apply_cell_calls(rc: np.ndarray, positive: np.ndarray, calls: list, channel: str) -> np.ndarray:
    """`positive` (one per cell at rc, (N, 2) full-resolution row, col) with the calls corrected by eye for
    `channel` (Section.cell_calls) put in: each held by the cell found nearest it, within CALL_MATCH_PX."""
    out = np.asarray(positive, bool).copy()
    mine = [(r, c, v) for r, c, ch, v in calls if ch == channel]
    if not mine or not len(rc):
        return out
    rc = np.asarray(rc, float).reshape(-1, 2)
    for r, c, v in mine:
        d2 = (rc[:, 0] - r) ** 2 + (rc[:, 1] - c) ** 2
        j = int(np.argmin(d2))
        if d2[j] <= CALL_MATCH_PX ** 2:
            out[j] = bool(v)
    return out


# Which sections a slide has: raised whenever find_sections or group_pieces would make other sections of the
# same slide. A registration keeps the number its sections were found with (save_registration), and one
# from before is checked when it is opened (sections_differ; the window then offers to find them again).
# 1: registrations saved before the number was kept (to 5 Dec 2026). 2: pieces of one section grouped by
# DEPTH's slide model, the lone-cortex and stray-join rules.
FINDER_VERSION = 2


def sections_differ(saved: list, found: list) -> str:
    """How the sections found now differ from those a registration kept, in words for the user ('' if they
    are the same sections): their number, and which kept sections are now one, or are now several."""
    def centre(s):
        r0, c0, r1, c1 = s.box
        return (r0 + r1) / 2.0, (c0 + c1) / 2.0

    def inside(p, s):
        r0, c0, r1, c1 = s.box
        return r0 <= p[0] <= r1 and c0 <= p[1] <= c1

    def spans(numbers):
        numbers = [str(n) for n in numbers]
        return numbers[0] if len(numbers) == 1 else ", ".join(numbers[:-1]) + " and " + numbers[-1]

    notes = []
    for f in found:                                             # kept sections that are now one
        was = [s.number for s in saved if inside(centre(s), f)]
        if len(was) > 1:
            notes.append(f"sections {spans(was)} would be one section")
    for s in saved:                                             # a kept section that is now several
        now = [f for f in found if inside(centre(f), s)]
        if len(now) > 1:
            notes.append(f"section {s.number} would be {len(now)} sections")
    lone = [s.number for s in saved if not any(inside(centre(s), f) or inside(centre(f), s) for f in found)]
    if lone:
        notes.append(f"section{'s' if len(lone) > 1 else ''} {spans(lone)} would not be found")
    new = sum(1 for f in found if not any(inside(centre(s), f) or inside(centre(f), s) for s in saved))
    if new:
        notes.append(f"{new} more would be found")
    if not notes and len(saved) == len(found):
        return ""
    head = f"{len(found)} section{'s' if len(found) != 1 else ''} instead of {len(saved)}"
    return head + (f" ({'; '.join(notes)})" if notes else "")


def find_sections(overview: np.ndarray, step: int, um_per_px: float, min_area_mm2: float = 2.0,
                  join_um: float = 300.0, threshold: Optional[float] = None, min_side_mm: float = 1.0,
                  max_aspect: float = 4.0) -> list:
    """Sections on a decimated overview: tissue brighter than a level found between glass and tissue
    (Otsu on the log of the smoothed image, unless `threshold` is given), holes filled, pieces closer than
    `join_um` joined (a torn section stays one), regions smaller than `min_area_mm2` dropped unless they are
    tissue (grained and compact, down to SMALL_MIN_MM2: the tips of the olfactory bulbs) - and so are
    shapes no section has: narrower than `min_side_mm`, or longer than `max_aspect` times their width
    (the bright edge of a coverslip or of the scanned area, a scratch).
    Boxes are returned in full-resolution pixels, numbered in the default reading order (see
    order_sections)."""
    px_um = um_per_px * step
    img = ndimage.gaussian_filter(np.asarray(overview, np.float32), max(1.0, 20.0 / px_um))
    pos = img[img > 0]
    if pos.size == 0:
        return []
    raw_valid = ~_padding(np.asarray(overview))
    if threshold is None:
        threshold = float(np.expm1(otsu(np.log1p(pos))))
        label_end = _label_end(img, threshold, raw_valid)
        if label_end.any():                                    # the level found again without the label's glare
            pos = img[(img > 0) & ~label_end]
            threshold = float(np.expm1(otsu(np.log1p(pos))))
    else:
        label_end = _label_end(img, threshold, raw_valid)
    raw = np.asarray(overview, np.float32)
    fine = raw - ndimage.gaussian_filter(raw, 2.0)
    clear = ndimage.binary_erosion((img > 0) & (img <= threshold) & ~label_end, iterations=3)
    noise = float(np.std(fine[clear])) if clear.sum() >= 50 else 0.0     # the glass's own grain
    bright = (img > threshold) & ~label_end
    if label_end.any() and noise > 0:
        bright &= ~_label_glow(bright, label_end, fine, noise, raw_valid)
    rim_band = np.zeros(img.shape, bool)
    if noise > 0:                                              # a coverslip's rim and its glow along a side
        glow_, rim_band = _edge_glow(img, fine, threshold, noise, raw_valid, label_end, px_um)
        bright &= ~glow_
    print_ = _print_end(bright, raw, fine, px_um)               # the maker's mark printed at a slide's end
    tissue = _fill_holes(bright)
    joined = _closing(tissue, max(1, int(round(join_um / px_um / 2))))
    lab, n = ndimage.label(joined)
    px_mm2 = (px_um / 1000.0) ** 2

    def texture(sl, sub):
        """The grain of a region's tissue: its fine detail over its brightness."""
        inner = ndimage.binary_erosion(sub, iterations=2)
        if inner.sum() < 10:
            return 0.0
        return float(np.std(fine[sl][inner]) / max(float(np.median(raw[sl][inner])), 1e-6))

    found = []                                                 # (slice, its tissue in the slice, area mm2)
    small = []                                                 # below min_area_mm2: a section's tip, or junk
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        sub = tissue[sl] & (lab[sl] == i)
        area = float(np.sum(sub)) * px_mm2
        if area < SMALL_MIN_MM2:
            continue
        # Haze, the glow along a coverslip's or the mountant's edge: only just above the tissue level. Sections
        # stand well clear of it - their median 1.23-3 x the level on the lab's slides, haze 1.03-1.09 x
        # (2026-10-13: an empty box at a slide's top edge). But a section stained faintly, or unstained in
        # brightfield, sits as low (1.13-1.15 x): haze is also smooth - its fine detail 1.1-1.4 x the glass's,
        # every lab section's 3.8 x or more (79 slides, 2026-10-29) - so a grained region of a section's size
        # stays (a smaller one, as low, was a bubble at a slide's edge).
        if float(np.median(img[sl][sub])) < HAZE_LEVEL * threshold:
            inner = ndimage.binary_erosion(sub, iterations=2)
            if area < min_area_mm2 or not (noise > 0 and inner.sum() >= 10
                                           and float(np.std(fine[sl][inner])) >= HAZE_GRAIN * noise):
                continue
        (found if area >= min_area_mm2 else small).append((sl, sub, area))
    # A region under min_area_mm2 is kept when it is tissue - the tip of an olfactory bulb, a small frontal
    # piece: grained like the slide's sections (fluorescent blobs, bleached squares and haze are smooth: 0.1-0.4
    # x their grain, tissue 0.65-1.3 x) and filling its box (torn shreds, as grained, fill 31-37% of it; tissue
    # 49-78%) - 2026-10-13, the anterior bulb tips of a whole-brain series were left out.
    grain = float(np.median([texture(sl, sub) for sl, sub, _a in found])) if found else 0.0
    kept_small = set()
    for sl, sub, area in small:
        if area < EDGE_DEBRIS_MM2 and rim_band[sl][sub].mean() > 0.5:
            continue                                           # a speck left in a rim's glow (EDGE_DEBRIS_MM2)
        box = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
        if grain > 0 and texture(sl, sub) >= SMALL_GRAIN * grain and sub.sum() >= SMALL_FILL * box:
            kept_small.add((sl[0].start, sl[1].start))
            found.append((sl, sub, area))
    # Sections lying close or touching come out as one region: one much larger than the slide's usual section
    # is cut into the sections it holds (_split_region) - slides packed in columns (2026-10-13). "Usual": the
    # upper quartile of the regions, not their median - on a slide of many bulb pieces and fewer whole frontal
    # sections the median is a piece, and a two-lobed section was cut at its neck.
    if len(found) >= 3:
        med = float(np.percentile([a for _sl, _sub, a in found if a >= min_area_mm2] or [0.0], 75))
        split = []
        for sl, sub, area in found:
            parts = _split_region(sub, med / px_mm2) if area > SPLIT_AREA * med else None
            if not parts:
                split.append((sl, sub, area))
                continue
            for part in parts:
                rows, cols = np.nonzero(part)
                psl = (slice(sl[0].start + rows.min(), sl[0].start + rows.max() + 1),
                       slice(sl[1].start + cols.min(), sl[1].start + cols.max() + 1))
                split.append((psl, part[rows.min():rows.max() + 1, cols.min():cols.max() + 1],
                              float(part.sum()) * px_mm2))
        found = split
    # ... the print's regions left out only now: as the regions the usual section's size is judged from, they kept
    # it at a single section's on a slide whose sections touch in threes and fours (2 Dec 2026 brain, slide 2: 36-44
    # mm2, three regions of 127-160 mm2 - without them the upper quartile was one of those, and they stayed whole)
    found = [(sl, sub, a) for sl, sub, a in found if not print_[sl][sub].mean() > 0.5]
    # The box round a section's faint rim too: the tissue the threshold found stops short of the cortex's surface,
    # the cerebellum's folia, a bulb's edge - the box cut them off, and the views showed the sections cropped
    # (2026-10-15). Grown into pixels between the glass and the threshold, up to RIM_UM out: the rim, not glass,
    # and not a neighbor's tissue (only pixels under the threshold are added).
    below = img[(img > 0) & (img <= threshold)]
    glass = float(np.median(below)) if below.size else 0.0
    rim_level = glass + RIM_LEVEL * (threshold - glass)
    rim_px = max(1, int(round(RIM_UM / px_um)))
    kept = []
    for sl, _sub, area in found:
        tip = (sl[0].start, sl[1].start) in kept_small
        if area < min_area_mm2 and not tip:
            continue
        h_mm = (sl[0].stop - sl[0].start) * px_um / 1000.0
        w_mm = (sl[1].stop - sl[1].start) * px_um / 1000.0
        if min(h_mm, w_mm) < (SMALL_SIDE_MM if tip else min_side_mm) or \
                max(h_mm, w_mm) > max_aspect * min(h_mm, w_mm):
            continue
        kept.append((sl, _sub, area))
    # whose each piece of tissue is: a section's box can take in a neighbor's (a torn hemisphere's outer cortex
    # 176 um from the next section, inside its box - 2 Dec 2026 brain, slide 4), and the fit joins tissue that close
    owner = np.zeros(img.shape, np.int32)
    for k, (sl, _sub, _a) in enumerate(kept, 1):
        owner[sl][_sub] = k
    apart_px = max(1.0, APART_MIN_MM2 / px_mm2)
    out = []
    for k, (sl, _sub, area) in enumerate(kept, 1):
        r0, r1 = int(sl[0].start) * step, int(sl[0].stop) * step      # plain ints: a split part's come from
        c0, c1 = int(sl[1].start) * step, int(sl[1].stop) * step      # numpy, and JSON cannot save those
        sec = Section(0, (r0, c0, r1, c1), float(area))
        g0, g1, h0, h1 = _rim_box(img, sl, _sub, rim_level, rim_px)
        # the box with the rim - taken up once the pieces are grouped (use_rims): the grouping judges the boxes
        # of the tissue the threshold found, as it always has
        sec.rim_box = (int(g0) * step, int(h0) * step, int(g1) * step, int(h1) * step)
        other = owner[g0:g1, h0:h1]
        other = (other > 0) & (other != k)
        if other.any():
            olab, _on = ndimage.label(other)
            depth = ndimage.distance_transform_edt(other)
            for j, osl in enumerate(ndimage.find_objects(olab), 1):
                if osl is None:
                    continue
                m = olab[osl] == j
                if m.sum() < apart_px:
                    continue
                d = np.where(m, depth[osl], -1.0)
                a, b = np.unravel_index(int(np.argmax(d)), d.shape)
                sec.apart.append([int((g0 + osl[0].start + a + 0.5) * step),
                                  int((h0 + osl[1].start + b + 0.5) * step)])
        out.append(sec)
    return order_sections(out)


# A coverslip's rim along a side of the stitched slide, and its glow into the mountant (25 Nov 2026: a brain mounted
# close to both long edges - slide 1's lines 0.1-0.25 mm from its edge 93-100 % above the tissue level, fading over
# 0.6 mm, slide 4's 60-75 %; the sections next to it, closer than join_um, came out as one region with it, their boxes
# to the image's edge). Where lines that near a side are bright over EDGE_RIM_SHARE of their length (a section's lines
# are at most ~60 %, and a section that long is not one), those lines are the rim, and within EDGE_GLOW_UM of that side
# the bright pixels as smooth as glass (HAZE_GRAIN, as haze: the glow's fine detail ~1.1-1.4 x the glass's, a section's
# 3.8 x or more) are its glow. The label end is _label_end's.
EDGE_RIM_UM = 1200.0              # _edge_glow: a rim's line within this of the side ...
EDGE_RIM_SHARE = 0.6              # ... bright over this much of its length (26 Nov: 0.8 left slide 4's fainter glow, 60-75 %)
EDGE_RIM_START_UM = 300.0         # ... the rim starting within this of the side: a rim is at the edge, its glow fading
                                  # inward (a line bright that far only deeper in is sections: 14 Oct slides lost 2 of 7)
EDGE_GLOW_UM = 1600.0             # its smooth glow taken off up to this far from the side
EDGE_GLOW_PAD = 2                 # and this many lines past the rim's last bright one
EDGE_THIN_UM = 300.0              # in that band, bright things thinner than this that no section's body holds go
EDGE_RIM_SMOOTH = 0.6             # a rim's line: at least this share of its bright pixels smooth (glow, not sections)
EDGE_RIM_LONG_SHARE = 0.85        # ... or, a line bright over this much of its length ...
EDGE_RIM_LONG_RUN = 0.35          # ... in one unbroken stretch this long (sections lie in pieces: 0.05-0.27 of a line
                                  # at the 29 Sep, 2 Oct and 9 Oct slides' edges) ...
EDGE_RIM_LONG_SMOOTH = 0.45       # ... smooth over this share is rim too (27 Nov: one rim 0.70-0.73 smooth at a 5 ms
                                  # DAPI exposure, 0.54-0.59 at 4 ms in stretches of 0.39-0.62 - missed at 0.6 alone)
EDGE_DEBRIS_MM2 = 0.5             # in that band, a region under this is no section's tip but what the glow leaves: dust,
                                  # mountant (26 Nov: 0.36 and 0.42 mm2 specks at a corner and the label end kept as
                                  # sections, one joined to a section by DEPTH's slide model)


def _longest_run(b: np.ndarray) -> int:
    """The longest unbroken run of True in a line of pixels."""
    if not b.any():
        return 0
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0])))
    return int((np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]).max())


def _edge_glow(img: np.ndarray, fine: np.ndarray, threshold: float, noise: float, valid: np.ndarray,
               label_end: np.ndarray, px_um: float) -> tuple:
    """(the rim and glow along the overview's sides, the EDGE_GLOW_UM band along the sides with a rim) - bool, the
    overview's shape; see EDGE_RIM_SHARE."""
    out = np.zeros(img.shape, bool)
    reach = max(1, int(round(EDGE_RIM_UM / px_um)))
    band = max(1, int(round(EDGE_GLOW_UM / px_um)))
    grain = np.sqrt(ndimage.gaussian_filter(fine * fine, 2.0))
    smooth = grain < HAZE_GRAIN * noise
    bright = (img > threshold) & valid & ~label_end
    H, W = img.shape
    in_band = np.zeros(img.shape, bool)
    for side in ("top", "bottom", "left", "right"):
        def line(i):                                       # the i-th line from this side (its pixels' indices)
            if side == "top":
                return (i, slice(None))
            if side == "bottom":
                return (H - 1 - i, slice(None))
            if side == "left":
                return (slice(None), i)
            return (slice(None), W - 1 - i)
        n_lines = H if side in ("top", "bottom") else W
        last = -1
        start = int(round(EDGE_RIM_START_UM / px_um))
        at_edge = False
        for i in range(min(reach, n_lines)):
            if not at_edge and i > start:
                break                                      # nothing bright at the edge: no rim on this side
            v = valid[line(i)]
            if v.sum() < 0.5 * v.size or label_end[line(i)].mean() > 0.5:
                continue                                   # padding, or the label end (_label_end's)
            b_ = bright[line(i)] & v
            share = float(b_[v].mean())
            if share >= EDGE_RIM_SHARE:                    # the rim itself may be grained (its sharp line); its
                at_edge = True                             # glow, further in, is smooth
            # a rim's line is glow, smooth: sections cut by the image's own edge cover a line as far, grained
            sm = float(smooth[line(i)][b_].mean()) if b_.any() else 0.0
            if share >= EDGE_RIM_SHARE and (sm >= EDGE_RIM_SMOOTH or (
                    share >= EDGE_RIM_LONG_SHARE and sm >= EDGE_RIM_LONG_SMOOTH
                    and _longest_run(b_) >= EDGE_RIM_LONG_RUN * int(v.sum()))):
                last = i
            elif last >= 0:
                break
        if last < 0:
            continue
        core = np.zeros(img.shape, bool)
        for i in range(min(last + 1 + EDGE_GLOW_PAD, n_lines)):
            core[line(i)] = True                           # the rim's lines
        for i in range(min(band, n_lines)):
            out[line(i)] |= bright[line(i)] & smooth[line(i)]
        # in the rim's lines all goes but a section reaching into them: across each line of pixels at right angles
        # to the side, walked out from the first pixel past the rim's lines while it stays grained tissue (a
        # section's edge; the glow is smooth, and the rim's own sharp border, grained along its step, is kept only
        # where a section runs into it)
        grained = bright & ~smooth
        n_core = min(last + 1 + EDGE_GLOW_PAD, n_lines)
        g = grained if side in ("top", "left") else grained[::-1, ::-1]
        if side in ("left", "right"):
            g = g.T
        keep = np.zeros(g.shape, bool)                    # in the side's frame: lines are rows from the side
        if n_core < g.shape[0]:
            run = g[n_core].copy()                         # tissue just past the rim's lines, per position
            for i in range(n_core - 1, -1, -1):
                run &= g[i]
                if not run.any():
                    break
                keep[i] = run
        if side in ("left", "right"):
            keep = keep.T
        if side in ("bottom", "right"):
            keep = keep[::-1, ::-1]
        out |= core & ~keep
        for i in range(min(band, n_lines)):
            in_band[line(i)] = True
    # and in the band, what is left that no section's body holds - bubbles' rings, streaks along the rim, thinner than
    # EDGE_THIN_UM (28 Oct slide 2: rings near the edge kept as small sections, a streak joining a section to the rim)
    if in_band.any():
        r = max(1, int(round(EDGE_THIN_UM / 2 / px_um)))
        left_ = bright & in_band & ~out
        bodies = ndimage.binary_dilation(ndimage.binary_opening(bright & ~out, iterations=r), iterations=r + 1)
        out |= left_ & ~bodies
    return out, in_band


def _padding(overview: np.ndarray) -> np.ndarray:
    """The overview's padding: its exact 0s, where the mosaic has no field - unless the 0s are the glass. A
    FathomScan overview is under 1% 0s (33 slides of 2 Oct-23 Oct 2026: 0.3-1.0%), its glass never 0; an image
    whose glass reads exactly 0 (background-subtracted, inverted bright field: the DEPTH damage benchmark, 43-78%
    0s) is more than ZERO_GLASS_SHARE 0s, as tissue_mask judges a box. Taken for padding there, the 0s left every
    line's lit pixels all tissue, and _label_end cut the whole image away as the label end (5 Nov 2026). Returns
    the padding (bool)."""
    zero = overview <= 0
    if zero.mean() > ZERO_GLASS_SHARE:
        return np.zeros(overview.shape, bool)              # the 0s are glass
    return zero


# The maker's mark printed on the glass at a slide's end ("MAS-GP": 2 Dec 2026 brain, all four slides - its letters
# found as sections and given atlas fits, or joined to the section beside them; user, 3 Dec 2026). The print is as
# bright as tissue but flat: its fine detail 0.17-0.33 x the slide's sections' (median, so specks of dust on a letter
# do not count), the sections' own 0.83 x or more; its letters lay within 3.0 mm of the slide's end, the nearest
# section from 4.1 mm.
APART_MIN_MM2 = 0.05              # a neighbor's piece of tissue in a section's box this large is marked (Section.apart)
PRINT_REACH_UM = 4000.0           # _print_end: bright regions lying wholly within this of a slide's end ...
PRINT_GRAIN = 0.5                 # ... as flat as this x the slide's sections or flatter ...
PRINT_MIN_MM2 = 2.0               # ... this much of them together: print - the end cut off just past it
PRINT_PAD_UM = 300.0              # ... and this further


def _print_end(bright: np.ndarray, raw: np.ndarray, fine: np.ndarray, px_um: float) -> np.ndarray:
    """What a slide's end shows of the maker's mark printed on its glass: at either end of the overview (its short
    sides; the slide's long axis is the longer), the flat bright regions lying wholly within PRINT_REACH_UM of it -
    PRINT_MIN_MM2 of them or more - mark the print, and the end is cut off PRINT_PAD_UM past its furthest letter:
    every bright region lying wholly in that strip (the letters, dust on them) is returned. A region reaching past
    the strip (a section) is left whole."""
    out = np.zeros(bright.shape, bool)
    h, w = bright.shape
    lab, n = ndimage.label(bright)
    if n == 0:
        return out
    objs = ndimage.find_objects(lab)
    px_mm2 = (px_um / 1000.0) ** 2
    reach = int(round(PRINT_REACH_UM / px_um))
    pad = int(round(PRINT_PAD_UM / px_um))
    along = 1 if w >= h else 0                                  # the axis the slide's ends lie across

    def grain(i):
        sl = objs[i - 1]
        inner = ndimage.binary_erosion(lab[sl] == i, iterations=2)
        if inner.sum() < 10:
            return None
        return float(np.median(np.abs(fine[sl][inner]))) / max(float(np.median(raw[sl][inner])), 1e-6)
    # the slide's sections: the regions of a section's size away from both ends
    ref = [grain(i) for i, sl in enumerate(objs, 1) if sl is not None
           and np.sum(lab[sl] == i) * px_mm2 >= 10.0 and sl[along].start >= reach
           and sl[along].stop <= bright.shape[along] - reach]
    ref = [g for g in ref if g is not None]
    if not ref:
        return out
    level = PRINT_GRAIN * float(np.median(ref))
    size = bright.shape[along]
    for low in (True, False):                                   # the end at 0, then the far one
        def depth(sl):                                          # how far into the slide the region reaches
            return sl[along].stop if low else size - sl[along].start
        inside = [i for i, sl in enumerate(objs, 1) if sl is not None and depth(sl) <= reach]
        flat = [i for i in inside if (g := grain(i)) is not None and g <= level]
        if sum(np.sum(lab[objs[i - 1]] == i) for i in flat) * px_mm2 < PRINT_MIN_MM2:
            continue
        cut = max(depth(objs[i - 1]) for i in flat) + pad
        gone = [i for i, sl in enumerate(objs, 1) if sl is not None and depth(sl) <= cut]
        out |= np.isin(lab, gone)
        log.info("atlas: the slide's %s end: a mark printed on the glass, %.1f mm2 - cut off %.1f mm in",
                 "first" if low else "last", sum(np.sum(lab[objs[i - 1]] == i) for i in flat) * px_mm2,
                 cut * px_um / 1000.0)
    return out


LABEL_LEVEL = 1.5                 # _label_end: lines along an edge this x the tissue level or brighter ...
LABEL_SHARE = 0.9                 # ... over this much of their length are the slide's label end (frosted glass),
LABEL_EDGE_PX = 4                 # ... starting within this many overview lines of the edge


def _label_end(img: np.ndarray, threshold: float, valid: np.ndarray) -> np.ndarray:
    """The slide's label end where the scan took it in: a band along an edge of the overview, every line of it
    (row or column) glaring - LABEL_LEVEL x the tissue level or more over LABEL_SHARE of its length - out to where
    its glow falls under the tissue level. No section is that: rows of sections have glass between them. It was
    joined to the sections beside it into one box over a third of the slide (2026-11-02, Round 11: runE slot 4,
    19oct_1656 slot 4). The lines' padding (`valid` False: zeros in the overview before smoothing) is left out.
    Returns the band's pixels (bool, img's shape)."""
    out = np.zeros(img.shape, bool)
    for axis in (0, 1):                                        # columns (left / right end), then rows
        a = img if axis == 0 else img.T
        v = valid if axis == 0 else valid.T
        n = a.shape[1]
        p = np.full(n, -np.inf)
        rows = v.any(axis=1)                                   # the padding is whole lines: the lines that are whole
        whole = v[rows].all(axis=0) & (rows.sum() >= 0.5 * a.shape[0])     # between them in one call
        if whole.any():
            p[whole] = np.percentile(a[rows][:, whole], 100 * (1 - LABEL_SHARE), axis=0)
        for j in np.flatnonzero(~whole):
            col = a[:, j][v[:, j]]
            if col.size >= 0.5 * a.shape[0]:
                p[j] = np.percentile(col, 100 * (1 - LABEL_SHARE))
        for order in (range(n), range(n - 1, -1, -1)):
            order = list(order)
            k = 0
            while k < n and p[order[k]] == -np.inf:            # the padding
                k += 1
            start = k
            while k < min(n, start + LABEL_EDGE_PX) and p[order[k]] < LABEL_LEVEL * threshold:
                k += 1                                         # the mosaic's blurred last lines
            if k >= min(n, start + LABEL_EDGE_PX):
                continue
            while k < n and p[order[k]] >= threshold:          # the band and its glow
                k += 1
            cols = order[:k + LABEL_EDGE_PX]                   # and its steep edge (a bright line of its own)
            if axis == 0:
                out[:, cols] = True
            else:
                out[cols, :] = True
    return out


GLOW_GRAIN = 1.5                  # _label_glow: the label's glow is smoother than this x the glass's grain
GLOW_WINDOW_PX = 9                # ... measured over this many overview pixels square
GLOW_SPECK_FRAC = 0.01            # ... with the bright bits beside it under this share of the slide's bright pixels


def _label_glow(bright: np.ndarray, label_end: np.ndarray, fine: np.ndarray, noise: float,
                valid: np.ndarray) -> np.ndarray:
    """The label end's glow spreading over the glass along the slide's edges, above the tissue level: the smooth
    (GLOW_GRAIN) part of the bright pixels joined to the label band or to the overview's edges (`valid`: the
    overview's pixels, not its padding). It carried the sections near it into the label's box (19oct_1656 slot 4:
    along the top edge, 0.7 x the glass's grain; sections 3.8 x or more). A section's own smooth middle (deep
    tissue) is ringed by its grained edge, so joined to neither."""
    grain = np.sqrt(ndimage.uniform_filter(fine * fine, GLOW_WINDOW_PX)) / noise
    smooth = bright & (grain < GLOW_GRAIN)
    lab, n = ndimage.label(smooth, structure=np.ones((3, 3)))
    if n == 0:
        return smooth
    edge = label_end | ~valid
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    near = ndimage.binary_dilation(edge, iterations=GLOW_WINDOW_PX + 3)      # past the band's own steep edge
    touch = np.unique(lab[near & smooth])
    glow = np.isin(lab, touch[touch > 0])
    if not glow.any():
        return glow
    # dust, fibers and the mountant's edge lying in the glow are grained but no tissue: the small bright bits
    # within GLOW_WINDOW_PX of it go with it (they joined the glow's remains to a section: runE slot 4)
    rest, m = ndimage.label(bright & ~glow, structure=np.ones((3, 3)))
    if m:
        size = ndimage.sum(np.ones_like(rest), rest, range(1, m + 1))
        by = np.unique(rest[ndimage.binary_dilation(glow, iterations=GLOW_WINDOW_PX) & (rest > 0)])
        small = [k for k in by if size[k - 1] < GLOW_SPECK_FRAC * bright.sum()]
        glow |= np.isin(rest, small)
    # and the thin lines there - the mosaic's last row, fibers - that still tied what was left together
    rest = bright & ~glow
    thin = rest & ~ndimage.binary_opening(rest, iterations=2)
    glow |= thin & ndimage.binary_dilation(glow, iterations=GLOW_WINDOW_PX)
    return glow


RIM_UM = 200.0                    # find_sections: a section's box takes in its faint rim up to this far out ...
RIM_LEVEL = 0.3                   # ... where brighter than this far from the glass's level to the tissue's


def use_rims(sections: list) -> list:
    """Found sections' boxes from now on the boxes round their faint rims too (find_sections' rim_box), once
    whatever judges their tight boxes - group_pieces - is done. Returns the sections."""
    for s in sections:
        rim = getattr(s, "rim_box", None)
        if rim is not None:
            s.box = tuple(int(v) for v in rim)
            del s.rim_box
    return sections


def _rim_box(img: np.ndarray, sl: tuple, sub: np.ndarray, level: float, px: int) -> tuple:
    """The rows and columns (r0, r1, c0, c1; overview pixels, end exclusive) round a found region `sub` (its mask
    in the slice `sl`) and the pixels brighter than `level` within `px` of it."""
    H, W = img.shape
    w0, w1 = max(0, sl[0].start - px), min(H, sl[0].stop + px)
    v0, v1 = max(0, sl[1].start - px), min(W, sl[1].stop + px)
    m = np.zeros((w1 - w0, v1 - v0), bool)
    m[sl[0].start - w0:sl[0].stop - w0, sl[1].start - v0:sl[1].stop - v0] = sub
    grown = (ndimage.binary_dilation(m, iterations=px) & (img[w0:w1, v0:v1] > level)) | m
    rows, cols = np.flatnonzero(grown.any(axis=1)), np.flatnonzero(grown.any(axis=0))
    return w0 + int(rows[0]), w0 + int(rows[-1]) + 1, v0 + int(cols[0]), v0 + int(cols[-1]) + 1


HAZE_LEVEL = 1.15                 # a found region whose median is below this x the tissue level is haze, not tissue
HAZE_GRAIN = 2.5                  # ... unless grained: its fine detail at least this x the glass's
SMALL_MIN_MM2 = 0.3               # a region this large but under find_sections' min_area_mm2 is kept if it is tissue:
SMALL_GRAIN = 0.5                 # ... grained at least this x the slide's sections
SMALL_FILL = 0.45                 # ... filling at least this much of its box
SMALL_SIDE_MM = 0.5               # ... and no narrower than this
EDGE_UM = 200.0                   # _pair_groups: a box this close to the image's edge was cut short by it
TIP_MM2 = 2.0                     # group_pieces: a piece smaller than this is a tip, joined after the grouping
TIP_GAP_UM = 1000.0               # ... to the group it lies under, this close (the lab's bulbs: 0.70 mm below)
SPLIT_AREA = 1.6                  # a found region this many times the slide's usual one (upper quartile) may hold
                                  # several sections
SPLIT_PART = 0.4                  # ... each part it is cut into at least this many times the usual one


def _split_region(sub: np.ndarray, med_px: float) -> Optional[list]:
    """A found region (its tissue mask) that holds several sections: its parts, each a mask of the region's
    shape - the pieces of tissue it was joined from, where two or more are section-sized (at least SPLIT_PART x
    the median `med_px` pixels; the small ones go with the nearest), else - sections that touch - a watershed on
    the tissue's distance from the glass, from its section-sized cores. None if it cannot be cut into parts
    all at least SPLIT_PART x the median (a large or torn section stays whole)."""
    lab, k = ndimage.label(sub)
    if k > 1:
        sizes = ndimage.sum(sub, lab, range(1, k + 1))
        big = [j + 1 for j in range(k) if sizes[j] >= SPLIT_PART * med_px]
        if len(big) >= 2:
            seeds = np.isin(lab, big)
            _d, (ri, ci) = ndimage.distance_transform_edt(~seeds, return_indices=True)
            near = np.where(sub, lab[ri, ci], 0)
            # each small piece whole to the section most of it lies nearest, not cut pixel by pixel between
            # two: a torn hemisphere between its own section and the next lost its outer cortex to the next
            # (2 Dec 2026 brain, slide 4: 5 of a 16 mm2 hemisphere)
            owner = lab.copy()
            for j in range(1, k + 1):
                if j not in big:
                    votes = np.bincount(near[lab == j], minlength=k + 1)
                    owner[lab == j] = int(np.argmax(votes[1:])) + 1
            return [sub & (owner == j) for j in big]
    dist = ndimage.distance_transform_edt(sub)
    if dist.max() <= 0:
        return None
    # cores: where the tissue is deeper than half its deepest - two touching sections have one each
    cores, m = ndimage.label(dist > 0.5 * dist.max())
    if m < 2:
        return None
    csize = ndimage.sum(np.ones_like(dist), cores, range(1, m + 1))
    keep = [j + 1 for j in np.argsort(-csize)[:8]]
    # each pixel to its nearest core: between two touching sections the cut runs through the neck that joins
    # them (scipy's watershed_ift split two touching ellipses 1:4)
    seeds = np.isin(cores, keep)
    _d, (ri, ci) = ndimage.distance_transform_edt(~seeds, return_indices=True)
    owner = cores[ri, ci]
    parts = [sub & (owner == j) for j in keep]
    parts = [p for p in parts if p.any()]
    if len(parts) < 2 or min(int(p.sum()) for p in parts) < SPLIT_PART * med_px:
        return None
    return parts


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """ndimage.binary_fill_holes(mask) (2-D): the background that is not joined (4-connected) to the image's
    edge filled in - found by labeling the background once, not by growing it from the edge step by step."""
    lab, n = ndimage.label(~mask)
    outside = np.zeros(n + 1, bool)
    for edge in (lab[0], lab[-1], lab[:, 0], lab[:, -1]):
        outside[edge] = True
    outside[0] = False                                         # 0: the mask itself
    return ~outside[lab]


def _closing(mask: np.ndarray, n: int) -> np.ndarray:
    """ndimage.binary_closing(mask, iterations=n) (2-D, the 4-neighbor cross, beyond the edge empty), n >= 1,
    from taxicab distances: n steps out reach exactly the pixels within n of the mask along rows and columns,
    and n steps back in keep exactly those whose nearest pixel outside that - or outside the image - is
    further than n."""
    if not mask.any():
        return np.zeros(mask.shape, bool)
    kern = _kernels()
    if kern is not None:
        out = np.empty(mask.shape, bool)
        kern.closing_taxicab(np.ascontiguousarray(mask, bool), int(n), out)
        return out
    grown = ndimage.distance_transform_cdt(~mask, metric="taxicab") <= n
    h, w = mask.shape
    rows, cols = np.arange(h), np.arange(w)
    edge = np.minimum.outer(np.minimum(rows, h - 1 - rows), np.minimum(cols, w - 1 - cols)) + 1
    if grown.all():
        return edge > n
    return np.minimum(ndimage.distance_transform_cdt(grown, metric="taxicab"), edge) > n


def otsu(values: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist)
    m = np.cumsum(hist * centres)
    total = w[-1]
    w1 = total - w
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / total - m) ** 2 / (w * w1 / total)
    between[~np.isfinite(between)] = 0
    return float(centres[int(np.argmax(between))])


ORDER_BY: Optional[str] = None    # "rows" or "columns" to number sections so whatever was chosen (tests); None: as chosen


def order_by() -> str:
    """How sections on a slide are numbered: "rows" or "columns", as last chosen in the window, the opening dialog or
    FathomScan (the setting atlas/reading_order of the program running), unless ORDER_BY says. Read each time, so
    a process of its own (FathomScan's atlasprep, finding sections during a scan) numbers them as chosen too."""
    if ORDER_BY in ("rows", "columns"):
        return ORDER_BY
    try:
        from .atlaswindow import reading_order                  # noqa: PLC0415 - Qt's settings; not where there is none
        return reading_order()
    except Exception:                                           # noqa: BLE001
        return "rows"


def order_sections(sections: list, by: Optional[str] = None) -> list:
    """Number sections in reading order: rows from the top, left to right within a row - the default
    order of a series laid out on a slide - or, by columns, columns from the left, top to bottom within a
    column (`by`; order_by() when not given). A section belongs to the current row while its center lies
    within half the median section height of the row's center (to a column: width, and the column's)."""
    if not sections:
        return sections
    across = 1 if (by or order_by()) == "columns" else 0        # the axis the lines are stacked along
    sizes = [s.box[2 + across] - s.box[across] for s in sections]
    tol = 0.5 * float(np.median(sizes))
    rows: list = []
    for s in sorted(sections, key=lambda s: s.centre_px[across]):
        if rows and abs(s.centre_px[across] - np.mean([t.centre_px[across] for t in rows[-1]])) <= tol:
            rows[-1].append(s)
        else:
            rows.append([s])
    ordered = [s for row in rows for s in sorted(row, key=lambda s: s.centre_px[1 - across])]
    for i, s in enumerate(ordered, 1):
        s.number = i
    return ordered


# ---------------------------------------------------------------- sections that came apart in pieces

PIECE_UM = 20.0                   # the pixels pieces are outlined and matched at
PIECE_GAP_UM = 1500.0             # two halves of one section lie closer than this
STACK_GAP_UM = 700.0              # a smaller group of pieces this close below a larger one belongs to it ...
STACK_SHARE = 0.7                 # ... if under this x its area (a frontal section's bulb: up to 0.65 x its pair
                                  # of hemispheres; a column of whole sections ~0.95 x each other)
STACK_SMALL_MM2 = 5.0             # ... or, under a group this small (one frontal cap; whole sections are 10 mm2 and
STACK_SMALL_SHARE = 1.0           # more), under this x its area: a cap of 2.9 mm2 had its bulb of 2.5 under it
                                  # (2026-10-17, lab 9 and 10, registered apart)
STACK_BESIDE = 0.95               # ... unless it reaches up past its edge and is this x the piece above it or more
PAIR_TRUST = 0.3                  # below this correlation a half is not turned to match its partner
BULB_HALF_MM2 = 6.0               # two pieces under this, each no wider than BULB_HALF_WIDE x its height, may be the
BULB_HALF_WIDE = 1.25             # two bulbs of one section (the back of the bulbs, cut short: as wide as tall)
PAIR_OF_WHOLE = 1.4               # the halves rule judged on slides whose usual section is this x the pieces or more ...
PAIR_HALF_MAX = 0.5               # ... where a half is no more than this x the usual section
STRAIGHT = 0.7                    # a cut edge: this fraction of the piece's length along one straight line (0.42
                                  # joined neighboring bulb sections at 0.44-0.51, 29 Oct 2026; 0.7 on the grouping
                                  # truth's tuning slides: 3 false joins fewer, no join lost)


def pack_own(mask: np.ndarray) -> tuple:
    """A piece's own cells (bool, its box on the outline grid) as Piece.own: (h, w, packed bits)."""
    mask = np.asarray(mask, bool)
    return (int(mask.shape[0]), int(mask.shape[1]), np.packbits(mask.ravel()).tobytes())


def own_mask(own: tuple, shape: Optional[tuple] = None) -> np.ndarray:
    """Piece.own as a bool mask - cut or padded (False) to `shape` if given."""
    h, w, bits = own
    m = np.unpackbits(np.frombuffer(bits, np.uint8), count=h * w).astype(bool).reshape(h, w)
    if shape is not None and tuple(shape) != (h, w):
        out = np.zeros(shape, bool)
        hh, ww = min(h, shape[0]), min(w, shape[1])
        out[:hh, :ww] = m[:hh, :ww]
        m = out
    return m


def cut_lines(cut) -> list:
    """A Piece's cut as a list of lines (row, column, normal row, normal column): [] for none."""
    if cut is None:
        return []
    return [tuple(cut)] if not isinstance(cut[0], (list, tuple)) else [tuple(ln) for ln in cut]


@dataclass
class Piece:
    """One piece of a section that came apart on the slide: its box (the slide's turned view, full-resolution
    pixels), and how it is set into the section's frame - turned `turn_deg` clockwise about its box's center,
    then mirrored left-right, its box's center at `at` (row, column of the frame, full-resolution pixels). A
    piece not `used` stays with its section but is not drawn into it. `cut` (row, column, normal row, normal
    column; the slide's turned view): of the tissue in its box only what lies on the normal's side of that straight
    line is the piece - one of two touching pieces (split_touching_pieces); or several such lines, a tuple of them
    (each of them so: one of several islands of tissue in one box, split_islands). Read so from files written before
    8 Dec 2026; since then those pieces carry `own` instead. `own` (h, w, packed bits): of the tissue in its box only
    the cells of this mask are the piece - the box on the grid its outline is found on (every PIECE_UM, as
    PiecedSlide._outline), one bit a cell (own_mask) - the tissue shared out along where the pieces part, not by a
    straight line (8 Dec 2026: a line between a hemisphere and the middle piece cut the hemisphere's crescent tip
    off onto the middle's side, and that tip was set apart from its hemisphere)."""
    box: tuple
    turn_deg: float = 0.0
    mirror: bool = False
    at: tuple = (0.0, 0.0)
    used: bool = True
    area_mm2: float = 0.0
    cut: Optional[tuple] = None
    own: Optional[tuple] = None

    def to_dict(self) -> dict:
        d = {"box": [int(v) for v in self.box], "turn_deg": float(self.turn_deg), "mirror": bool(self.mirror),
             "at": [float(v) for v in self.at], "used": bool(self.used), "area_mm2": float(self.area_mm2)}
        if self.cut is not None:
            lines = cut_lines(self.cut)
            d["cut"] = [float(v) for v in lines[0]] if len(lines) == 1 else [[float(v) for v in ln] for ln in lines]
        if self.own is not None:
            h, w, bits = self.own
            d["own"] = {"h": int(h), "w": int(w), "bits": base64.b64encode(bits).decode("ascii")}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Piece":
        c = d.get("cut")
        if c:
            c = (tuple(float(v) for v in c) if not isinstance(c[0], (list, tuple))
                 else tuple(tuple(float(v) for v in ln) for ln in c))
        o = d.get("own")
        own = (int(o["h"]), int(o["w"]), base64.b64decode(o["bits"])) if o else None
        return cls(tuple(int(v) for v in d["box"]), float(d.get("turn_deg", 0.0)), bool(d.get("mirror", False)),
                   tuple(float(v) for v in d.get("at", (0.0, 0.0))), bool(d.get("used", True)),
                   float(d.get("area_mm2", 0.0)), c or None, own)

    @property
    def centre(self) -> tuple:
        r0, c0, r1, c1 = self.box
        return ((r0 + r1) / 2.0, (c0 + c1) / 2.0)

    def matrix(self) -> np.ndarray:
        """The 2 x 2 map from frame offsets (x, y) about `at` to slide offsets about the box's center."""
        t = math.radians(self.turn_deg)
        c, s_ = math.cos(t), math.sin(t)
        m = np.array([[c, s_], [-s_, c]])                     # a clockwise turn undone
        return m @ np.diag([-1.0, 1.0]) if self.mirror else m

    def to_source(self, rows: np.ndarray, cols: np.ndarray) -> tuple:
        """Where on the slide (rows, columns: continuous, full-resolution) frame points (rows, cols) come from."""
        m = self.matrix()
        dy, dx = rows - self.at[0], cols - self.at[1]
        cy, cx = self.centre
        return cy + m[1, 0] * dx + m[1, 1] * dy, cx + m[0, 0] * dx + m[0, 1] * dy

    def footprint(self) -> tuple:
        """The frame's rows and columns (r0, c0, r1, c1) the piece's box covers."""
        r0, c0, r1, c1 = self.box
        h, w = r1 - r0, c1 - c0
        m = np.linalg.inv(self.matrix())
        pts = np.array([[sx * w / 2.0, sy * h / 2.0] for sx in (-1, 1) for sy in (-1, 1)]) @ m.T
        return (self.at[0] + pts[:, 1].min(), self.at[1] + pts[:, 0].min(),
                self.at[0] + pts[:, 1].max(), self.at[1] + pts[:, 0].max())


# A coverslip's rim lying across a section's box: its glow is bright enough to pass for tissue, and the outline fit
# was pulled onto it (25 Nov brain, slide 2; 2 Dec 2026). It differs from tissue in two ways: it spans the box from
# side to side (a section's box has glass beside it), and it is smooth - no nuclei (fine texture 0.009-0.034 against
# tissue's 0.04-0.15, 5-um pixels). Taken off: rows (columns) of the image from near its edge where tissue spans
# GLOW_FULL of the width and GLOW_SMOOTH_ROW of it is smooth (over gaps of the rim's own sharp line), less textured
# tissue that runs on out of them as a section (>= GLOW_SECTION_MM2), then dim smooth pixels joined to it (its fringe)
# and thin lines left in it.
GLOW_TEX = 0.03                   # smooth: fine detail under this x the local brightness (5-um pixels)
GLOW_FULL = 0.95
GLOW_SMOOTH_ROW = 0.5
GLOW_EDGE_UM = 1200.0             # the band begins within this of the image's edge ...
GLOW_GAP_UM = 300.0               # ... carried over the rim's sharp line (rows full, not smooth) this wide
GLOW_SECTION_MM2 = 0.5
GLOW_THICK_UM = 100.0     # in a rim's band, a section's own tissue: thicker than twice this, or as near the section beyond
GLOW_DIM = 0.85                   # the fringe: dimmer than this x the section's interior, smooth ...
GLOW_GROW_UM = 400.0              # ... within this of the band
GLOW_CONTEXT_UM = 600.0           # a piece's box judged with this much of the slide round it


def fine_texture(view, channel: str, r0: float, c0: float, step: int, shape: tuple) -> np.ndarray:
    """Fine texture on a crop's grid (pixel (i, j) the block of full-resolution pixels from (r0 + i step, c0 + j step)):
    the RMS of the image's 5-um detail over its local brightness, averaged over the block; inf off the image."""
    su = view.um_per_px
    s5 = max(1, int(round(5.0 / su)))
    f = max(1, int(round(step / s5)))
    H5, W5 = shape[0] * f, shape[1] * f
    R0, C0 = int(round(r0)), int(round(c0))
    vh, vw = view.shape
    a0, b0 = max(0, R0), max(0, C0)
    a1, b1 = min(vh, R0 + H5 * s5), min(vw, C0 + W5 * s5)
    im5 = np.zeros((H5, W5), np.float64)
    if a1 > a0 and b1 > b0:
        got = np.asarray(view.crop_mean(channel, a0, a1, b0, b1, 1, s5), np.float64)
        oi, oj = (a0 - R0) // s5, (b0 - C0) // s5
        hh, ww = min(got.shape[0], H5 - oi), min(got.shape[1], W5 - oj)
        im5[oi:oi + hh, oj:oj + ww] = got[:hh, :ww]
    fine = im5 - ndimage.gaussian_filter(im5, 2.0)
    loc = ndimage.gaussian_filter(im5, 4.0)
    tex = np.sqrt(ndimage.gaussian_filter(fine * fine, 2.0)) / np.maximum(loc, 1e-6)
    tex[im5 <= 0] = np.inf
    return tex.reshape(shape[0], f, shape[1], f).mean((1, 3))


def _edge_runs(q: np.ndarray, a: int, b: int, slack: int, gap: int, ok: np.ndarray) -> np.ndarray:
    """Runs of `q` beginning within `slack` of line a or of line b - 1, carried over up to `gap` lines where `ok`."""
    out = np.zeros_like(q)
    for start, step_, stop in ((a, 1, b), (b - 1, -1, a - 1)):
        i = start
        lim = start + step_ * (slack + 1)
        while i != stop and i != lim and not q[i]:
            i += step_
        if i == stop or i == lim:
            continue
        miss = 0
        while i != stop and ok[i] and miss <= gap:
            miss = 0 if q[i] else miss + 1
            out[i] = True
            i += step_
    return out


def _grow_runs(sel: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """`sel` extended along `ok` from each of its lines, both ways, while `ok` holds."""
    out = sel.copy()
    for i in np.flatnonzero(sel):
        for step_ in (1, -1):
            j = i + step_
            while 0 <= j < len(ok) and ok[j] and not out[j]:
                out[j] = True
                j += step_
    return out


def may_glow(tissue: np.ndarray, img: np.ndarray, px_um: float, margin_px: int = 0) -> bool:
    """Whether rim_glow could find anything: tissue spanning the image from near its edge. The same test on a wider
    crop round it can only pass where it passes here, at the cover a row full over the wider crop (`margin_px` more on
    each side) has over this one at least - so a section's wider look (GLOW_CONTEXT_UM) is read only where this says
    so, and finds the same."""
    on = np.asarray(img) > 0
    rr, cc = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    if len(rr) < 5 or len(cc) < 5:
        return False
    r0e, r1e, c0e, c1e = int(rr[0]), int(rr[-1]) + 1, int(cc[0]), int(cc[-1]) + 1
    w_, h_ = c1e - c0e, r1e - r0e
    need_r = (GLOW_FULL * (w_ + 2 * margin_px) - 2 * margin_px) / w_
    need_c = (GLOW_FULL * (h_ + 2 * margin_px) - 2 * margin_px) / h_
    fr = tissue[:, c0e:c1e].mean(1) >= need_r
    fc = tissue[r0e:r1e, :].mean(0) >= need_c
    slack = max(1, int(round(GLOW_EDGE_UM / px_um))) + margin_px
    gap = max(1, int(round(GLOW_GAP_UM / px_um)))
    return bool(_edge_runs(fr, r0e, r1e, slack, gap, fr).any() or _edge_runs(fc, c0e, c1e, slack, gap, fc).any())


def rim_glow(tissue: np.ndarray, tex, img: np.ndarray, px_um: float) -> np.ndarray:
    """The pixels of `tissue` that are a coverslip rim's glow (see GLOW_TEX); all False where there is none. `tex`: the
    fine texture on the grid, or a function giving it - called only where the tissue spans the image from near an
    edge (most sections: never; the texture is the costly part)."""
    out = np.zeros(tissue.shape, bool)
    on = np.asarray(img) > 0
    rr, cc = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    if len(rr) < 5 or len(cc) < 5:
        return out
    r0e, r1e, c0e, c1e = int(rr[0]), int(rr[-1]) + 1, int(cc[0]), int(cc[-1]) + 1
    fr = tissue[:, c0e:c1e].mean(1) >= GLOW_FULL
    fc = tissue[r0e:r1e, :].mean(0) >= GLOW_FULL
    slack = max(1, int(round(GLOW_EDGE_UM / px_um)))
    gap = max(1, int(round(GLOW_GAP_UM / px_um)))
    if not _edge_runs(fr, r0e, r1e, slack, gap, fr).any() and not _edge_runs(fc, c0e, c1e, slack, gap, fc).any():
        return out                                              # nothing spans the image from near its edge
    if callable(tex):
        tex = tex()
    sm = tissue & (tex < GLOW_TEX)
    rows = _edge_runs(fr & (sm[:, c0e:c1e].mean(1) >= GLOW_SMOOTH_ROW), r0e, r1e, slack, gap, fr)
    cols = _edge_runs(fc & (sm[r0e:r1e, :].mean(0) >= GLOW_SMOOTH_ROW), c0e, c1e, slack, gap, fc)
    if not rows.any() and not cols.any():
        return out
    core_band = np.zeros(tissue.shape, bool)
    core_band[rows, :] = True
    core_band[:, cols] = True
    # on from there through every full row (column) next to it: the glow's fringe is grained in places, but a row is
    # full only where the band crosses the box (what of it is a section's own tissue is protected below)
    rows_x = _grow_runs(rows, fr)
    cols_x = _grow_runs(cols, fc)
    band = np.zeros(tissue.shape, bool)
    band[rows_x, :] = True
    band[:, cols_x] = True
    eight = np.ones((3, 3), bool)
    textured = tissue & (tex >= GLOW_TEX)
    lab, n = ndimage.label(textured, structure=eight)
    protect = np.zeros(tissue.shape, bool)
    if n:
        beyond = (lab > 0) & ~ndimage.binary_dilation(band, iterations=2)
        cnt = np.bincount(lab[beyond], minlength=n + 1)
        cnt[0] = 0
        protect = np.isin(lab, np.flatnonzero(cnt * (px_um / 1000.0) ** 2 >= GLOW_SECTION_MM2))
        # in the band, of a section's tissue there only what is thick, or next to the section beyond it: the rim's
        # bright line along the band, joined to a section by a strand, is none of it (25 Nov 2026 brain, slide 4 #1:
        # the line kept, then set apart as a piece of its own and fitted)
        if protect.any():
            r = max(1, int(round(GLOW_THICK_UM / px_um)))
            inside = protect & ~beyond
            if inside.any():
                held = ndimage.binary_opening(inside, eight, iterations=r) | ndimage.binary_dilation(protect & beyond,
                                                                                            iterations=r)
                protect = (protect & beyond) | (inside & held)
    out = tissue & band & ~protect
    lab, n = ndimage.label(out, structure=eight)                # only what is joined to the band's smooth core
    if n:
        t_ = np.unique(lab[core_band & (lab > 0)])
        out = np.isin(lab, t_[t_ > 0])
    if not out.any():
        return out
    # ... and out to the edge the band lies along: the rim itself is there, a bright line too patchy to fill its rows
    # (25 Nov 2026 brain, slide 4 #1: the line 0.2-0.8 of its rows above the tissue level, set apart as a piece of its
    # own) - not a section's tissue there (protect, judged on the band without it)
    edge = np.zeros(tissue.shape, bool)
    for sel, a, b, axis in ((rows_x, r0e, r1e, 0), (cols_x, c0e, c1e, 1)):
        on_ = np.flatnonzero(sel)
        for lo, hi in (((a, on_[0]) if on_.size and on_[0] - a <= slack else (0, 0)),
                       ((on_[-1] + 1, b) if on_.size and b - 1 - on_[-1] <= slack else (0, 0))):
            if hi > lo:
                if axis == 0:
                    edge[lo:hi, :] = True
                else:
                    edge[:, lo:hi] = True
    out |= tissue & edge & ~protect
    left = tissue & ~out
    core = ndimage.binary_erosion(left, iterations=max(1, int(round(300.0 / px_um))))
    pool = img[core] if core.any() else img[left] if left.any() else None
    if pool is not None and pool.size:
        med = float(np.median(pool))
        dim = left & (img < GLOW_DIM * med) & ndimage.binary_dilation(       # (grained in places: brightness only)
            out, iterations=max(1, int(round(GLOW_GROW_UM / px_um))))
        lab, n = ndimage.label(dim, structure=eight)
        if n:
            t_ = np.unique(lab[ndimage.binary_dilation(out) & (lab > 0)])
            out |= np.isin(lab, t_[t_ > 0])
    left = tissue & ~out                                        # thin lines left in it, joined to it
    thin = left & ~ndimage.binary_opening(left, iterations=max(1, int(round(40.0 / px_um))))
    lab, n = ndimage.label(thin, structure=eight)
    if n:
        t_ = np.unique(lab[ndimage.binary_dilation(out) & (lab > 0)])
        out |= np.isin(lab, t_[t_ > 0])
    return out


def _piece_mask(img: np.ndarray, upx: float, frac: float = 0.3, level: Optional[float] = None,
                exclude: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """A piece's tissue in its box: the pieces of tissue at least `frac` of the largest (a neighbor reaching
    into the box, dust, left out), slightly widened; None if there is none. `level`: the slide's tissue level
    (slide_tissue_level), passed on to tissue_mask. `exclude`: no tissue there whatever its brightness (rim_glow)."""
    t = tissue_mask(img, upx, level=level)
    if t is not None and exclude is not None:
        t = t & ~exclude
    if t is None or not t.any():
        return None
    joined = _closing(t, max(1, int(round(150.0 / upx))))
    lab, n = ndimage.label(joined)
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        joined = np.isin(lab, 1 + np.nonzero(sizes >= frac * sizes.max())[0])
    keep = ndimage.binary_dilation(joined & t, iterations=2) & joined
    return ndimage.binary_dilation(keep, iterations=1)


def slide_tissue_level(slide, channel: str) -> Optional[float]:
    """The level find_sections finds the slide's sections at in a channel - Otsu between glass and tissue on its
    whole overview, where glass is plentiful; kept on the slide. None if it cannot be had (an empty slide)."""
    kept = slide.__dict__.setdefault("_tissue_levels", {})
    if channel not in kept:
        level = None
        try:
            ov, step = slide.overview(channel, 2400)
            img = ndimage.gaussian_filter(np.asarray(ov, np.float32), max(1.0, 20.0 / (slide.um_per_px * step)))
            pos = img[img > 0]
            if pos.size:
                level = float(np.expm1(otsu(np.log1p(pos))))
        except Exception as exc:                                # noqa: BLE001 - each box's own level then
            log.debug("atlas: no slide tissue level for %s: %s", channel, exc)
        kept[channel] = level
    return kept[channel]


_OUTLINES: dict = {}               # (slide, piece box, cut, step) -> (the slide, weakly; the piece's tissue mask)
_OUTLINES_LOCK = threading.Lock()
_GLOWS: dict = {}                  # (file, turn, piece box, step, level) -> a piece's rim glow (rim_glow), or None


class PiecedSlide:
    """A section made of pieces seen as a slide of its own: its frame (Section.frame), each used piece drawn in
    from the slide where its tissue is (outlined at PIECE_UM), the slide's glass level elsewhere. It reads like
    a Slide - crop, crop_mean, overview, channels, um_per_px, shape - so whatever works on a section's box works
    on the frame (SectionInFrame). Values between pixels are interpolated, so not whole numbers."""

    BAND = 512                                                  # frame rows worked out at a time

    def __init__(self, slide: "Slide", section: Section):
        self.source, self.section = slide, section
        self.um_per_px = slide.um_per_px
        self.turn = 0
        self.paths = slide.paths
        self.file_shape = tuple(int(v) for v in section.frame)
        self.maps = {ch: np.zeros(0, np.float32) for ch in slide.channels}
        self._outlines: dict = {}
        self._glass: dict = {}
        self._lock = threading.Lock()

    @property
    def channels(self) -> list:
        return self.source.channels

    @property
    def shape(self) -> tuple:
        return self.file_shape

    def _outline(self, k: int) -> tuple:
        with self._lock:
            if k not in self._outlines:
                p = self.section.pieces[k]
                step = max(1, int(round(PIECE_UM / self.um_per_px)))
                # the same piece of the same slide in any frame (the pieces set afresh, fitted - each arrangement
                # a frame of its own): its outline found once (2026-10-16: 600 times over for a whole brain)
                key = (id(self.source), tuple(int(v) for v in p.box), p.cut, p.own, step)
                with _OUTLINES_LOCK:
                    got = _OUTLINES.get(key)
                    if got is not None and got[0]() is not self.source:
                        got = None
                if got is None:
                    r0, c0, r1, c1 = p.box
                    img = self.source.crop(self.source.channels[0], r0, r1, c0, c1, step)
                    ch0 = self.source.channels[0]
                    level = slide_tissue_level(self.source, ch0)
                    t0 = tissue_mask(img, self.um_per_px * step, level=level)
                    glow = None
                    if t0 is not None and t0.any():
                        gkey = (str(self.source.paths.get(ch0, "")), int(self.source.turn), tuple(int(v) for v in p.box),
                                int(step), float(level or 0.0))
                        with _OUTLINES_LOCK:
                            glow = _GLOWS.get(gkey, False)
                        # this piece's glow, once per process (the same file, box and level: the same glow) - judged
                        # on the box with GLOW_CONTEXT_UM of slide round it (a piece's box is tight, its own rows span
                        # it; a rim's band spans the slide beyond it too), read only where the box itself may_glow
                        mp = max(1, int(round(GLOW_CONTEXT_UM / (self.um_per_px * step))))
                        if glow is False and not may_glow(t0, img, self.um_per_px * step, mp):
                            glow = None
                            with _OUTLINES_LOCK:
                                _GLOWS[gkey] = None
                        if glow is False:
                            mp = max(1, int(round(GLOW_CONTEXT_UM / (self.um_per_px * step))))
                            R0, C0 = r0 - mp * step, c0 - mp * step
                            big = self.source.crop(ch0, R0, r1 + mp * step, C0, c1 + mp * step, step)
                            tb = tissue_mask(big, self.um_per_px * step, level=level)
                            glow = None
                            if tb is not None and tb.any() and big.shape[0] >= img.shape[0] + mp                                     and big.shape[1] >= img.shape[1] + mp:
                                # texture from where the crop starts (clipped at the slide's edge, as the snap's):
                                # from R0, C0 a box at the edge read it 30 px off, inf over a rim's glow, and kept
                                # the glow as tissue (25 Nov 2026 brain, slide 4 #1)
                                gb = rim_glow(tb, lambda: fine_texture(self.source, ch0, max(0, R0), max(0, C0), step,
                                                                       big.shape),
                                              big, self.um_per_px * step)
                                oi, oj = (max(0, R0) - R0) // step, (max(0, C0) - C0) // step   # the crop clipped at
                                gb = gb[mp - oi:mp - oi + img.shape[0], mp - oj:mp - oj + img.shape[1]]   # the slide
                                if gb.shape == img.shape and gb.any():
                                    glow = gb
                            with _OUTLINES_LOCK:
                                _GLOWS[gkey] = glow
                                while len(_GLOWS) > 4096:
                                    _GLOWS.pop(next(iter(_GLOWS)))
                    keep = _piece_mask(img, self.um_per_px * step, level=level, exclude=glow)
                    keep = keep if keep is not None else np.ones(img.shape, bool)
                    if p.own is not None:                       # its own cells (Piece.own)
                        keep = keep & own_mask(p.own, keep.shape)
                    for cy, cx, ny, nx in cut_lines(p.cut):     # one of touching pieces, or of islands: its side
                        yy = r0 + (np.arange(keep.shape[0]) + 0.5) * step
                        xx = c0 + (np.arange(keep.shape[1]) + 0.5) * step
                        keep = keep & ((yy[:, None] - cy) * ny + (xx[None, :] - cx) * nx >= 0)
                    got = (weakref.ref(self.source), keep)
                    with _OUTLINES_LOCK:
                        _OUTLINES[key] = got
                        while len(_OUTLINES) > 2048:
                            _OUTLINES.pop(next(iter(_OUTLINES)))
                self._outlines[k] = (got[1], step)
            return self._outlines[k]

    def glass(self, name: str) -> float:
        """The glass level of the pieces' boxes in a channel (their median outside the tissue): outside every
        piece's tissue, not only the piece's own - pieces of one torn section share its box, and the others' tissue
        counted as glass (2 Dec 2026 brain, slide 4: a section in four pieces drawn on 3606 for glass at 976, its
        tissue at 5898)."""
        if name not in self._glass:
            vals = []
            level = slide_tissue_level(self.source, name)
            for k, p in enumerate(self.section.pieces):
                keep, step = self._outline(k)
                r0, c0, r1, c1 = p.box
                img = self.source.crop(name, r0, r1, c0, c1, step)[:keep.shape[0], :keep.shape[1]]
                out = ~keep[:img.shape[0], :img.shape[1]]
                t = tissue_mask(img, self.source.um_per_px * step, level=level)
                if t is not None and (out & ~t).any():
                    out &= ~t
                vals.append(img[out])
            v = np.concatenate(vals) if vals else np.zeros(0)
            self._glass[name] = float(np.median(v)) if v.size else 0.0
        return self._glass[name]

    def crop(self, name: str, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> np.ndarray:
        """Rows r0:r1, columns c0:c1 of the frame (clipped to it), every `step`th pixel, as Slide.crop."""
        vh, vw = self.shape
        r0, r1 = max(0, int(r0)), min(vh, int(r1))
        c0, c1 = max(0, int(c0)), min(vw, int(c1))
        if r1 <= r0 or c1 <= c0:
            return np.zeros((0, 0), np.float32)
        step = max(1, int(step))
        rows = np.arange(r0, r1, step) + 0.5
        cols = np.arange(c0, c1, step) + 0.5
        out = np.full((len(rows), len(cols)), self.glass(name), np.float32)
        for b0 in range(0, len(rows), self.BAND):                 # a band at a time: the grids stay small
            self._fill(name, rows[b0:b0 + self.BAND], cols, step, out[b0:b0 + self.BAND])
        return out

    def crop_many(self, names, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> dict:
        """crop() of several channels at once: where each frame point lies on the slide worked out once for all of
        them (the compiled loops; channel by channel it was worked out again for each - most of the time of
        measuring a section in pieces). The same values to the last bit as crop() of each."""
        names = list(dict.fromkeys(names))
        kern = _kernels()
        if kern is None or len(names) < 2:
            return {n: self.crop(n, r0, r1, c0, c1, step) for n in names}
        vh, vw = self.shape
        r0, r1 = max(0, int(r0)), min(vh, int(r1))
        c0, c1 = max(0, int(c0)), min(vw, int(c1))
        if r1 <= r0 or c1 <= c0:
            return {n: np.zeros((0, 0), np.float32) for n in names}
        step = max(1, int(step))
        rows = np.arange(r0, r1, step) + 0.5
        cols = np.arange(c0, c1, step) + 0.5
        outs = {n: np.full((len(rows), len(cols)), self.glass(n), np.float32) for n in names}

        def band(b0):
            rb = rows[b0:b0 + self.BAND]
            bands = {n: outs[n][b0:b0 + self.BAND] for n in names}
            filled = np.zeros((len(rb), len(cols)), bool)
            for k, piece in enumerate(self.section.pieces):
                if not piece.used:
                    continue
                f0, g0, f1, g1 = piece.footprint()
                ri = np.nonzero((rb >= f0) & (rb <= f1))[0]
                ci = np.nonzero((cols >= g0) & (cols <= g1))[0]
                if not len(ri) or not len(ci):
                    continue
                got = self._piece_points(kern, k, piece, rb, cols, ri, ci, filled)
                if got is None:
                    continue
                I, J, SY, SX, n = got
                ys, xs = SY[:n], SX[:n]
                pr0, pc0, pr1, pc1 = piece.box
                a0, a1 = max(pr0, int(math.floor(ys.min())) - step), min(pr1, int(math.ceil(ys.max())) + 2 * step)
                q0, q1 = max(pc0, int(math.floor(xs.min())) - step), min(pc1, int(math.ceil(xs.max())) + 2 * step)
                for name in names:                              # each channel's values at the same points
                    src = self.source.crop(name, a0, a1, q0, q1, step)
                    if src.size == 0:
                        continue
                    kern.pieced_values(np.ascontiguousarray(src, np.float32), I, J, SY, SX, n, float(a0), float(q0),
                                       float(step), bands[name], filled)
        starts = list(range(0, len(rows), self.BAND))
        n_threads = max(1, min(CROP_MANY_THREADS, len(starts)))
        if n_threads == 1:
            for b0 in starts:
                band(b0)
        else:
            # the bands side by side: each its own rows of the outputs and its own `filled`; the compiled loops let
            # go of the interpreter
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
            with ThreadPoolExecutor(n_threads, thread_name_prefix="pieced-crop") as pool:
                list(pool.map(band, starts))
        return outs

    def _piece_points(self, kern, k: int, p: "Piece", rows: np.ndarray, cols: np.ndarray, ri: np.ndarray,
                      ci: np.ndarray, filled: np.ndarray):
        """_fill_piece_fast's points: (I, J, SY, SX, n), or None when there are none."""
        m = p.matrix()
        cy, cx = p.centre
        pr0, pc0, pr1, pc1 = p.box
        keep, ms = self._outline(k)
        size = len(ri) * len(ci)
        I, J = np.empty(size, np.int64), np.empty(size, np.int64)
        SY, SX = np.empty(size), np.empty(size)
        n = kern.pieced_points(np.ascontiguousarray(rows, np.float64), np.ascontiguousarray(cols, np.float64),
                               int(ri[0]), int(ri[-1]) + 1, int(ci[0]), int(ci[-1]) + 1,
                               float(m[0, 0]), float(m[0, 1]), float(m[1, 0]), float(m[1, 1]),
                               float(p.at[0]), float(p.at[1]), float(cy), float(cx),
                               float(pr0), float(pc0), float(pr1), float(pc1),
                               np.ascontiguousarray(keep, np.bool_), float(ms), filled, I, J, SY, SX)
        return None if n == 0 else (I, J, SY, SX, n)

    def _fill(self, name: str, rows: np.ndarray, cols: np.ndarray, step: int, out: np.ndarray) -> None:
        filled = np.zeros(out.shape, bool)
        kern = _kernels() if out.dtype == np.float32 else None
        for k, p in enumerate(self.section.pieces):
            if not p.used:
                continue
            f0, g0, f1, g1 = p.footprint()
            ri = np.nonzero((rows >= f0) & (rows <= f1))[0]
            ci = np.nonzero((cols >= g0) & (cols <= g1))[0]
            if not len(ri) or not len(ci):
                continue
            if kern is not None:                                # the same, point by point, compiled
                self._fill_piece_fast(kern, k, p, name, rows, cols, ri, ci, step, out, filled)
                continue
            Y, X = np.meshgrid(rows[ri], cols[ci], indexing="ij")
            sy, sx = p.to_source(Y, X)
            pr0, pc0, pr1, pc1 = p.box
            inside = (sy >= pr0) & (sy < pr1) & (sx >= pc0) & (sx < pc1)
            keep, ms = self._outline(k)
            mi = np.clip(((sy - pr0) // ms).astype(np.int64), 0, keep.shape[0] - 1)
            mj = np.clip(((sx - pc0) // ms).astype(np.int64), 0, keep.shape[1] - 1)
            inside &= keep[mi, mj]
            sub_f = filled[np.ix_(ri, ci)]
            m = inside & ~sub_f
            if not m.any():
                continue
            ys, xs = sy[m], sx[m]
            a0, a1 = max(pr0, int(math.floor(ys.min())) - step), min(pr1, int(math.ceil(ys.max())) + 2 * step)
            b0, b1 = max(pc0, int(math.floor(xs.min())) - step), min(pc1, int(math.ceil(xs.max())) + 2 * step)
            src = self.source.crop(name, a0, a1, b0, b1, step)
            if src.size == 0:
                continue
            vals = ndimage.map_coordinates(src, [(ys - 0.5 - a0) / step, (xs - 0.5 - b0) / step], order=1,
                                           mode="nearest")
            sub = out[np.ix_(ri, ci)]
            sub[m] = vals
            sub_f[m] = True
            out[np.ix_(ri, ci)] = sub
            filled[np.ix_(ri, ci)] = sub_f

    def piece_cover(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """(pieces, points) bool: whether each used piece's tissue is at each frame point (rows, cols: continuous,
        full-resolution) - all pieces, also where another lies over it."""
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        out = np.zeros((len(self.section.pieces),) + rows.shape, bool)
        for k, p in enumerate(self.section.pieces):
            if not p.used:
                continue
            sy, sx = p.to_source(rows, cols)
            pr0, pc0, pr1, pc1 = p.box
            inside = (sy >= pr0) & (sy < pr1) & (sx >= pc0) & (sx < pc1)
            keep, ms = self._outline(k)
            mi = np.clip(((sy - pr0) // ms).astype(np.int64), 0, keep.shape[0] - 1)
            mj = np.clip(((sx - pc0) // ms).astype(np.int64), 0, keep.shape[1] - 1)
            out[k] = inside & keep[mi, mj]
        return out

    def _fill_piece_fast(self, kern, k: int, p: "Piece", name: str, rows: np.ndarray, cols: np.ndarray,
                         ri: np.ndarray, ci: np.ndarray, step: int, out: np.ndarray, filled: np.ndarray) -> None:
        """_fill()'s work for one piece with the compiled loops (_atlas_kernel.pieced_points/pieced_values): the
        same points, the same source crop, the same values to the last bit."""
        m = p.matrix()
        cy, cx = p.centre
        pr0, pc0, pr1, pc1 = p.box
        keep, ms = self._outline(k)
        size = len(ri) * len(ci)
        I, J = np.empty(size, np.int64), np.empty(size, np.int64)
        SY, SX = np.empty(size), np.empty(size)
        n = kern.pieced_points(np.ascontiguousarray(rows, np.float64), np.ascontiguousarray(cols, np.float64),
                               int(ri[0]), int(ri[-1]) + 1, int(ci[0]), int(ci[-1]) + 1,
                               float(m[0, 0]), float(m[0, 1]), float(m[1, 0]), float(m[1, 1]),
                               float(p.at[0]), float(p.at[1]), float(cy), float(cx),
                               float(pr0), float(pc0), float(pr1), float(pc1),
                               np.ascontiguousarray(keep, np.bool_), float(ms), filled, I, J, SY, SX)
        if n == 0:
            return
        ys, xs = SY[:n], SX[:n]
        a0, a1 = max(pr0, int(math.floor(ys.min())) - step), min(pr1, int(math.ceil(ys.max())) + 2 * step)
        b0, b1 = max(pc0, int(math.floor(xs.min())) - step), min(pc1, int(math.ceil(xs.max())) + 2 * step)
        src = self.source.crop(name, a0, a1, b0, b1, step)
        if src.size == 0:
            return
        kern.pieced_values(np.ascontiguousarray(src, np.float32), I, J, SY, SX, n, float(a0), float(b0),
                           float(step), out, filled)

    def piece_index(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Which piece shows each frame point (rows, cols: continuous, full-resolution), as crop draws them:
        the first used piece whose tissue is there; -1 where none is."""
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        out = np.full(rows.shape, -1, np.int64)
        for k, p in enumerate(self.section.pieces):
            if not p.used:
                continue
            sy, sx = p.to_source(rows, cols)
            pr0, pc0, pr1, pc1 = p.box
            inside = (sy >= pr0) & (sy < pr1) & (sx >= pc0) & (sx < pc1) & (out < 0)
            keep, ms = self._outline(k)
            mi = np.clip(((sy - pr0) // ms).astype(np.int64), 0, keep.shape[0] - 1)
            mj = np.clip(((sx - pc0) // ms).astype(np.int64), 0, keep.shape[1] - 1)
            out[inside & keep[mi, mj]] = k
        return out

    def crop_mean(self, name: str, r0: int, r1: int, c0: int, c1: int, step: int = 1, f: int = 1) -> np.ndarray:
        """Slide.crop_mean's f x f block means - of every third pixel of each block's rows and columns for large
        blocks: the frame is drawn pixel by pixel, and a fraction of the reading does for a coarse image."""
        k = max(1, f // 3)
        while f % k:
            k -= 1
        o = (k - 1) // 2 * step
        return _block_mean(self.crop(name, r0 + o, r1, c0 + o, c1, step * k), f // k)

    def overview(self, name: str, max_px: int = 2400) -> tuple:
        vh, vw = self.shape
        step = max(1, int(math.ceil(max(vh, vw) / max_px)))
        return self.crop(name, 0, vh, 0, vw, step), step


class SectionInFrame:
    """A section made of pieces as the frame shows it: the section itself in everything (what is set on this
    is set on it), but its box is the whole frame."""
    __slots__ = ("_s",)

    def __init__(self, section: Section):
        object.__setattr__(self, "_s", section)

    def __getattr__(self, name):
        return getattr(self._s, name)

    def __setattr__(self, name, value):
        setattr(self._s, name, value)

    @property
    def box(self) -> tuple:
        h, w = self._s.frame
        return (0, 0, int(h), int(w))

    @property
    def centre_px(self) -> tuple:
        h, w = self._s.frame
        return (h / 2.0, w / 2.0)

    @property
    def real(self) -> Section:
        return self._s

    def to_dict(self) -> dict:
        return self._s.to_dict()


def real_section(s) -> Section:
    """The Section behind a SectionInFrame (or the section itself)."""
    return s.real if isinstance(s, SectionInFrame) else s


def section_view(slide: "Slide", section: Section) -> tuple:
    """(slide, section) as everything that reads a section's pixels should see them: as they are, or for a
    section made of pieces, its frame (PiecedSlide, SectionInFrame) - one frame kept per section while its
    pieces stay as they are."""
    section = real_section(section)
    if not section.pieces or not section.frame:
        return slide, section
    key = (id(slide), slide.turn, json.dumps([p.to_dict() for p in section.pieces]), tuple(section.frame))
    with _VIEWS_LOCK:
        got = _VIEWS.get(id(section))
        if got is None or got[0]() is not section or got[1] != key:
            for k in [k for k, v in _VIEWS.items() if v[0]() is None]:      # sections gone
                del _VIEWS[k]
            got = (weakref.ref(section), key, PiecedSlide(slide, section))
            _VIEWS[id(section)] = got
    return got[2], SectionInFrame(section)


_VIEWS: dict = {}                 # id(section) -> (its weak reference, its pieces' key, its PiecedSlide)
_VIEWS_LOCK = threading.Lock()



def _medial_line(keep: np.ndarray, tol_px: float = 2.0, toward: Optional[np.ndarray] = None) -> tuple:
    """A half section's straight cut edge (where it came away from its other half): the tangent line along
    which most of its outline runs straight - facing `toward` (x, y; within 60 degrees), if given: the side the
    other half lay on. (Its outward unit normal (x, y), its offset - n . p = d on the line, < d inside -, in
    pixel coordinates, and how straight: the outline pixels on it over the piece's length along it.)"""
    edge = keep & ~ndimage.binary_erosion(keep)
    ys, xs = np.nonzero(edge)
    best = None
    for deg in np.arange(0.0, 360.0, 2.0):
        n = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        if toward is not None and n @ toward < 0.5 * np.linalg.norm(toward):
            continue
        p = xs * n[0] + ys * n[1]
        d = p.max()
        count = int(np.sum(np.abs(p - d) <= tol_px))
        if best is None or count > best[0]:
            along = xs * -n[1] + ys * n[0]
            best = (count, n, d, count / max(1.0, float(np.ptp(along))))
    return best[1], best[2], best[3]


def _affine_of(at: tuple, shape: tuple) -> tuple:
    """The affine map (x, y) -> (x', y') that _rigid_fit's `at` (where each pixel of a lands in b, rows and
    columns) is: (2 x 2, 2), by least squares over a sample of the pixels."""
    h, w = shape
    yy, xx = np.mgrid[0:h:max(1, h // 24), 0:w:max(1, w // 24)]
    A_ = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], 1).astype(float)
    bx, by = at[1][yy, xx].ravel(), at[0][yy, xx].ravel()
    cx = np.linalg.lstsq(A_, bx, rcond=None)[0]
    cy = np.linalg.lstsq(A_, by, rcond=None)[0]
    return np.array([[cx[0], cx[1]], [cy[0], cy[1]]]), np.array([cx[2], cy[2]])


def assemble_pair(slide: "Slide", box_a: tuple, box_b: tuple, channel: str, um: float = PIECE_UM) -> tuple:
    """Two halves of one section set back together, whichever way each lies (turned, or face down): `a` stays
    as it lies; `b` is registered (a turn and a shift, mirrored or not, _rigid_fit on the structure of both)
    onto `a`'s mirror image across `a`'s straight cut edge - where the other half of a section lies. Returns
    ([Piece a, Piece b], the frame (rows, columns), how well b matched: its correlation, below PAIR_TRUST b
    is left where it lay relative to a)."""
    sec_a, sec_b = Section(0, tuple(box_a)), Section(0, tuple(box_b))
    ia, upx = section_image(slide, sec_a, channel, um, margin_um=0.0, average=True, sub=3)
    ib, _ = section_image(slide, sec_b, channel, um, margin_um=0.0, average=True, sub=3)
    S = upx / slide.um_per_px                                       # full-resolution pixels per image pixel
    level = slide_tissue_level(slide, channel)
    ka, kb = _piece_mask(ia, upx, level=level), _piece_mask(ib, upx, level=level)
    ha_, wa_ = box_a[2] - box_a[0], box_a[3] - box_a[1]
    hb_, wb_ = box_b[2] - box_b[0], box_b[3] - box_b[1]
    score, G, g = -2.0, None, None
    if ka is not None and kb is not None and ka.sum() > 50 and kb.sum() > 50:
        toward = np.array([(box_b[1] + box_b[3]) - (box_a[1] + box_a[3]), (box_b[0] + box_b[2]) - (box_a[0] + box_a[2])],
                          float)
        n, d, _straight = _medial_line(ka, toward=toward)
        h, w = ia.shape
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
        refl = corners - 2.0 * ((corners @ n) - d)[:, None] * n
        lo = np.floor(np.minimum(corners.min(0), refl.min(0))).astype(int)
        hi = np.ceil(np.maximum(corners.max(0), refl.max(0))).astype(int)
        off = -lo                                                   # canvas pixel = a's pixel + off
        ch_, cw_ = int(hi[1] - lo[1]), int(hi[0] - lo[0])
        qy, qx = np.mgrid[0:ch_, 0:cw_].astype(float)
        px, py = qx - off[0], qy - off[1]
        t = px * n[0] + py * n[1] - d
        sx, sy = px - 2.0 * t * n[0], py - 2.0 * t * n[1]
        am = ndimage.map_coordinates(np.where(ka, ia, 0.0).astype(np.float32), [sy, sx], order=1, cval=0.0)
        akm = ndimage.map_coordinates(ka.astype(np.float32), [sy, sx], order=0, cval=0.0) > 0.5
        ca = _contrast(am.astype(np.float32), akm, upx)
        cb = _contrast(np.where(kb, ib, 0.0).astype(np.float32), kb, upx)
        moving = {False: (cb, kb), True: (np.ascontiguousarray(cb[:, ::-1]), np.ascontiguousarray(kb[:, ::-1]))}
        starts = [(flip, deg) for flip in (False, True) for deg in range(0, 360, 30)]
        rough = {st: _rigid_fit(ca, akm, *moving[st[0]], float(st[1]), 1.0, refine=False)[0] for st in starts}
        best = None
        for st in sorted(starts, key=lambda st: -rough[st])[:4]:
            r, _th, at = _rigid_fit(ca, akm, *moving[st[0]], float(st[1]), 1.0)
            if at is not None and (best is None or r > best[0]):
                best = (r, st[0], at)
        if best is not None:
            score = float(best[0])
            M, v = _affine_of(best[2], ca.shape)                    # canvas pixel -> b's pixel (flipped or not)
            if best[1]:
                F = np.diag([-1.0, 1.0])
                M, v = F @ M, F @ v + np.array([ib.shape[1] - 1.0, 0.0])
            # in full-resolution frame coordinates P (canvas pixel q's center at (q + 0.5) S): b's slide offset
            # from its box's center is M P + hb
            hb = S * (v + 0.5 - M @ np.array([0.5, 0.5])) - np.array([wb_ / 2.0, hb_ / 2.0])
            G, g = M, hb
            at_a = off * S + np.array([wa_ / 2.0, ha_ / 2.0])
    if G is None or score < PAIR_TRUST:
        # not matched: b as it lay beside a, but moved across up to it (the gap between them closed: halves of
        # one section met at its midline)
        at_a = np.array([wa_ / 2.0, ha_ / 2.0])
        ca_, cb_ = np.array([(box_a[1] + box_a[3]) / 2.0, (box_a[0] + box_a[2]) / 2.0]), \
            np.array([(box_b[1] + box_b[3]) / 2.0, (box_b[0] + box_b[2]) / 2.0])
        gap = max(box_b[1] - box_a[3], box_a[1] - box_b[3], 0)
        close = -np.sign(cb_[0] - ca_[0]) * gap
        pa = Piece(tuple(box_a), 0.0, False, (at_a[1], at_a[0]))
        pb = Piece(tuple(box_b), 0.0, False, (at_a[1] + cb_[1] - ca_[1], at_a[0] + cb_[0] - ca_[0] + close))
    else:
        L = G
        at_b = -np.linalg.solve(L, g)
        mirror = bool(np.linalg.det(L) < 0)
        theta = math.degrees(math.atan2(L[0, 1], -L[0, 0] if mirror else L[0, 0]))
        pa = Piece(tuple(box_a), 0.0, False, (at_a[1], at_a[0]))
        pb = Piece(tuple(box_b), theta % 360.0, mirror, (at_b[1], at_b[0]))
    pieces = _fit_frame([pa, pb])
    return pieces, _frame_size(pieces), score


def _frame_size(pieces: list) -> tuple:
    fp = [p.footprint() for p in pieces if p.used]
    return (int(math.ceil(max(f[2] for f in fp))), int(math.ceil(max(f[3] for f in fp))))


def _fit_frame(pieces: list, margin_px: float = 0.0) -> list:
    """The pieces moved together so that the frame starts at (0, 0) round all their footprints."""
    fp = [p.footprint() for p in pieces if p.used] or [p.footprint() for p in pieces]
    r_min, c_min = min(f[0] for f in fp) - margin_px, min(f[1] for f in fp) - margin_px
    for p in pieces:
        p.at = (p.at[0] - r_min, p.at[1] - c_min)
    return pieces


def _half_pairs(sections: list, um_per_px: float, gap_um: float = PIECE_GAP_UM, masks: Optional[dict] = None) -> list:
    """Pairs (i, j) of found pieces that are two halves of one section: side by side in a row (centers level
    within a third of their height), alike in size (areas within 1.6 x, heights within 1.35 x), less than
    `gap_um` apart, the two together wider than tall, and each taller than wide - a coronal section is wider
    than tall, a hemisphere is not - or, with their `masks` ({i: (tissue mask in its box, pixels per mask
    pixel)}), each with a straight edge facing the other (STRAIGHT; a frontal hemisphere can be wider than
    tall). The closest first; each piece in one pair at most."""
    cand = []
    # On a slide of whole sections, a half is well under half of one - a third (the lab's frontal halves), a
    # fifth (bulbs); two whole sections side by side (a medulla is taller than wide, as a hemisphere is) are not
    # (2026-10-13). "One" is the slide's usual section, the upper quartile; judged only where it is clearly
    # larger than the pieces - not on a slide of halves and bulbs alone.
    areas = [s.area_mm2 for s in sections]
    med = float(np.median(areas)) if len(sections) >= 4 else 0.0          # judged at all: the slide's middle
    ref = float(np.percentile(areas, 75)) if len(sections) >= 4 else 0.0  # the usual whole section
    for i, a in enumerate(sections):
        for j in range(i + 1, len(sections)):
            b = sections[j]
            (ar0, ac0, ar1, ac1), (br0, bc0, br1, bc1) = a.box, b.box
            ha, hb, wa, wb = ar1 - ar0, br1 - br0, ac1 - ac0, bc1 - bc0
            if abs((ar0 + ar1) - (br0 + br1)) / 2.0 > min(ha, hb) / 3.0:
                continue
            if max(a.area_mm2, b.area_mm2) > 1.6 * min(a.area_mm2, b.area_mm2):
                continue
            big_piece = max(a.area_mm2, b.area_mm2)
            if med and med >= PAIR_OF_WHOLE * big_piece and big_piece > PAIR_HALF_MAX * ref:
                continue
            if max(ha, hb) > 1.35 * min(ha, hb):
                continue
            gap = (max(ac0, bc0) - min(ac1, bc1)) * um_per_px
            if gap > gap_um:
                continue
            if (max(ac1, bc1) - min(ac0, bc0)) <= (max(ar1, br1) - min(ar0, br0)):
                continue
            # the two bulbs of a section near their back end are cut as wide as tall (2026-10-23, run F's slide 1: a
            # pair 1.03 and 1.18 times as wide as tall was left as two sections of one bulb, each then fitted to the
            # atlas's whole brain)
            bulbs = (max(a.area_mm2, b.area_mm2) < BULB_HALF_MM2 and wa <= BULB_HALF_WIDE * ha
                     and wb <= BULB_HALF_WIDE * hb)
            if (wa > ha or wb > hb) and not bulbs:
                if not masks or i not in masks or j not in masks:
                    continue
                d = np.array([(bc0 + bc1) - (ac0 + ac1), (br0 + br1) - (ar0 + ar1)], float)
                if min(_medial_line(masks[i], toward=d)[2], _medial_line(masks[j], toward=-d)[2]) < STRAIGHT:
                    continue
            cand.append((gap, i, j))
    return _most_pairs(cand)


def _most_pairs(cand: list) -> list:
    """From candidate pairs (gap, i, j), each piece in one pair at most: as many pairs as can be made, and of
    those the smallest total gap. Not the closest first - in a row of bulb pairs the gap between two sections
    can be smaller than the one inside a section, and taking it shifted the row's pairs by one, leaving a
    piece alone at each end of the shift (2026-10-13). Solved exactly for each set of candidates that share
    pieces (a row: a chain); the closest first where such a set is too large."""
    adj: dict = {}
    for gap, i, j in cand:
        adj.setdefault(i, []).append((j, gap))
        adj.setdefault(j, []).append((i, gap))
    pairs, seen = [], set()
    for start in sorted(adj):
        if start in seen:
            continue
        comp, todo = [], [start]
        seen.add(start)
        while todo:
            n = todo.pop()
            comp.append(n)
            for m, _g in adj[n]:
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        comp.sort()
        edges = sorted((g, i, j) for g, i, j in cand if i in comp)
        if len(comp) > 24:
            used = set()
            for _g, i, j in edges:
                if i not in used and j not in used:
                    used |= {i, j}
                    pairs.append((i, j))
            continue
        pos = {n: k for k, n in enumerate(comp)}
        memo: dict = {}

        def best(k, used):
            """(pairs made, -total gap, pairs) for comp[k:], with the pieces in `used` taken."""
            while k < len(comp) and used >> k & 1:
                k += 1
            if k == len(comp):
                return (0, 0.0, ())
            key = (k, used)
            if key in memo:
                return memo[key]
            n = comp[k]
            out = best(k + 1, used | 1 << k)                    # n alone
            for m, g in adj[n]:
                b = pos[m]
                if b > k and not used >> b & 1:
                    c, ng, ps = best(k + 1, used | 1 << k | 1 << b)
                    cand_ = (c + 1, ng - g, ps + ((n, m),))
                    if cand_[:2] > out[:2]:
                        out = cand_
            memo[key] = out
            return out
        pairs += list(best(0, 0)[2])
    return pairs


def upright_turn(sections: list, um_per_px: float) -> int:
    """The quarter turn (0 or 1) that stands a slide's found sections up: a coronal section is wider than tall,
    so a slide whose sections come out taller than wide (their median) is turned. A slide of halves of sections
    that came apart (the frontal pole) looks the other way round by itself - in a series it takes the series'
    turn (the registration window's majority of its slides)."""
    if not sections:
        return 0
    # The median by area, not by count: a slide of a few whole sections and many small pieces - the olfactory
    # bulbs, which lie wider than tall whichever way the slide is - goes by its whole sections (2026-10-13: a
    # front slide of ~16 sections and ~40 bulb pieces came out unturned, and its sideways sections were then
    # taken for hemispheres and joined in columns).
    tall = np.array([(s.box[2] - s.box[0]) / max(s.box[3] - s.box[1], 1) for s in sections], float)
    area = np.array([max(float(getattr(s, "area_mm2", 0.0) or 0.0), 1e-6) for s in sections])
    order = np.argsort(tall)
    cum = np.cumsum(area[order])
    median = float(tall[order][np.searchsorted(cum, 0.5 * cum[-1])])
    return 1 if median > 1.0 else 0


def _union_box(boxes) -> tuple:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _pair_groups(slide: "Slide", secs: list, groups: list, halves: list, um: float, gap_um: float) -> list:
    """group_pieces' last step: two groups side by side that are each one hemisphere of a section become one -
    a hemisphere that came off the slide with its bulb under it, or that the scan's edge cut short, was too unlike
    its other half for the halves rule (_half_pairs), which judges the bare pieces (2026-10-14: four frontal
    sections of one slide found as eight). The halves rule's tests on the groups' boxes and areas - each group
    taller than wide (a hemisphere with its bulb; a whole coronal section is wider than tall), level, alike in
    height and area (not in area where one is cut short by the edge), close, together wider than tall (unless
    both carry their bulbs), and not
    two of the slide's smaller whole sections - and at least one of the two already more than one piece, or cut
    short: two single pieces were judged by the halves rule already. As many pairs as can be made (_most_pairs)."""
    if len(groups) < 4:
        return groups
    H, W = slide.shape

    def gbox(g):
        return _union_box(secs[i].box for i in g)

    def garea(g):
        return sum(secs[i].area_mm2 for i in g)

    tol = EDGE_UM / um                                          # boxes are found on the overview: a few of its
    def at_edge(b):                                             # pixels short of the image's edge
        return b[0] <= tol or b[1] <= tol or b[2] >= H - tol or b[3] >= W - tol
    areas = [garea(g) for g in groups]
    med, ref = float(np.median(areas)), float(np.percentile(areas, 75))
    free = [k for k, g in enumerate(groups) if not (len(g) >= 2 and (g[0], g[1]) in halves)]
    cand = []
    for x_, x in enumerate(free):
        for y in free[x_ + 1:]:
            a, b = gbox(groups[x]), gbox(groups[y])
            edge = at_edge(a) or at_edge(b)
            if len(groups[x]) < 2 and len(groups[y]) < 2 and not edge:
                continue
            ha, hb, wa, wb = a[2] - a[0], b[2] - b[0], a[3] - a[1], b[3] - b[1]
            if ha <= wa or hb <= wb:
                continue
            if abs((a[0] + a[2]) - (b[0] + b[2])) / 2.0 > min(ha, hb) / 3.0 or max(ha, hb) > 1.35 * min(ha, hb):
                continue
            aa, ab = areas[x], areas[y]
            big = max(aa, ab)
            if not edge and big > 1.6 * min(aa, ab):
                continue
            if med >= PAIR_OF_WHOLE * big and big > PAIR_HALF_MAX * ref:
                continue
            gap = (max(a[1], b[1]) - min(a[3], b[3])) * um
            if gap > gap_um or gap < -0.2 * min(wa, wb) * um:
                continue
            # together wider than tall - unless both carry their bulbs under them, which makes a section so set
            # out taller than wide
            both = len(groups[x]) >= 2 and len(groups[y]) >= 2
            if not both and max(a[3], b[3]) - min(a[1], b[1]) <= max(a[2], b[2]) - min(a[0], b[0]):
                continue
            cand.append((max(gap, 0.0), x, y))
    pairs = _most_pairs(cand)
    if not pairs:
        return groups
    joined = {x for p in pairs for x in p}
    out = [g for k, g in enumerate(groups) if k not in joined]
    for x, y in pairs:
        out.append(groups[x] + groups[y])
    return out


BESIDE_MIN_MM2 = 4.0              # a curved piece this large or more (solidity under BESIDE_SOLIDITY) ...
BESIDE_SOLIDITY = 0.95            # ... lying level beside a section over BESIDE_SHARE x larger, less than ...
BESIDE_SHARE = 0.5                # ... BESIDE_GAP_UM from it across, is a flap of it - cortex or cerebellum torn
BESIDE_GAP_UM = 1000.0            # off and laid beside it. (The pieces beside larger ones on the grouping
                                  # truth's slides are 3.4 mm2 or less, all of solidity 0.94 or more. 0.45 left
                                  # run F's slide 4 #8, a cerebellar flap 0.455 x its medulla, a section of its
                                  # own; 0.45-0.6 alike on the tuning slides.)


def _solidity(mask) -> Optional[float]:
    """A piece's tissue (its largest island) over its convex hull's area: 1 for a round piece, less for a crescent."""
    m = mask[0] if isinstance(mask, tuple) else mask
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    if n > 1:
        m = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    ys, xs = np.nonzero(m)
    if len(ys) < 10:
        return None
    from scipy.spatial import ConvexHull                        # noqa: PLC0415
    try:
        hull = ConvexHull(np.column_stack([ys, xs]).astype(float))
    except Exception:                                           # noqa: BLE001 - a line of pixels
        return None
    return float(len(ys) / max(hull.volume, 1.0))


def _beside_larger(secs: list, masks: dict, um_per_px: float) -> set:
    """The found pieces that are flaps lying beside a larger piece (_join_flaps' rules, judged piece by piece): curved
    (BESIDE_SOLIDITY), BESIDE_MIN_MM2 or more and under BESIDE_SHARE x the slide's usual section, level beside a
    piece over 1 / BESIDE_SHARE x larger less than BESIDE_GAP_UM away across."""
    usual = float(np.percentile([x.area_mm2 for x in secs], 75)) if len(secs) >= 4 else float("inf")
    out = set()
    for i, f in enumerate(secs):
        if i not in masks or not BESIDE_MIN_MM2 <= f.area_mm2 < BESIDE_SHARE * usual:
            continue
        sol = _solidity(masks[i])
        if sol is None or sol >= BESIDE_SOLIDITY:
            continue
        fr0, fc0, fr1, fc1 = f.box
        for j, g in enumerate(secs):
            if j == i or f.area_mm2 >= BESIDE_SHARE * g.area_mm2:
                continue
            br0, bc0, br1, bc1 = g.box
            if min(fr1, br1) - max(fr0, br0) < 0.5 * (fr1 - fr0):
                continue
            if (max(fc0, bc0) - min(fc1, bc1)) * um_per_px < BESIDE_GAP_UM:
                out.add(i)
                break
    return out


def _join_flaps(secs: list, groups: list, masks: dict, um_per_px: float) -> None:
    """Flaps joined to the sections they came off (group_pieces' groups, in place): a single curved piece
    (BESIDE_MIN_MM2, BESIDE_SOLIDITY) level beside a larger group (overlapping half its height or more, BESIDE_SHARE,
    BESIDE_GAP_UM) goes into the nearest such group. A coronal section's cortex, or a hindbrain section's cerebellum,
    tears away along the ventricles and lies beside it as a crescent (29 Oct 2026, slides 3 and 4: three flaps,
    and four cerebellar halves beside their brainstems, each placed as a section of its own)."""
    def box(g):
        return _union_box(secs[i].box for i in g)
    # under BESIDE_SHARE x the slide's usual section too (its upper quartile): two whole sections that touch,
    # found as one, are no section that whole ones beside it came off (run E's slide 4)
    usual = float(np.percentile([x.area_mm2 for x in secs], 75)) if len(secs) >= 4 else float("inf")
    own = {id(g): sum(secs[i].area_mm2 for i in g) for g in groups}
    flaps = []
    for g in groups:
        if len(g) != 1 or g[0] not in masks or not BESIDE_MIN_MM2 <= secs[g[0]].area_mm2 < BESIDE_SHARE * usual:
            continue
        sol = _solidity(masks[g[0]])
        if sol is not None and sol < BESIDE_SOLIDITY:
            flaps.append(g)
    # the smallest first; a section that took a flap is a flap of nothing (whole sections are curved too)
    for f in sorted(flaps, key=lambda g: secs[g[0]].area_mm2):
        if len(f) != 1 or not any(g is f for g in groups):
            continue
        fr0, fc0, fr1, fc1 = secs[f[0]].box
        best = None
        for g in groups:
            if g is f or secs[f[0]].area_mm2 >= BESIDE_SHARE * own[id(g)]:
                continue
            br0, bc0, br1, bc1 = box(g)
            if min(fr1, br1) - max(fr0, br0) < 0.5 * (fr1 - fr0):
                continue
            gap = (max(fc0, bc0) - min(fc1, bc1)) * um_per_px
            if gap < BESIDE_GAP_UM and (best is None or gap < best[0]):
                best = (gap, g)
        if best is not None:
            log.debug("atlas: piece %s (%.1f mm2) joined as a flap to %s", f[0], secs[f[0]].area_mm2, best[1])
            best[1].append(f[0])
            groups[:] = [g for g in groups if g is not f]


# group the pieces with DEPTH's slide model where it is installed, else by the rules (FATHOMSCAN_GROUP_BY_MODEL=0: the
# rules always - the tests of the rules, whose drawn slides are no tissue the model knows)
GROUP_BY_MODEL = os.environ.get("FATHOMSCAN_GROUP_BY_MODEL", "1") != "0"
# The finder's pieces checked against the slide model's sections (_model_split; 12 Nov 2026): on slides whose
# sections lie close, two whole sections touching by a frayed edge or a speck (or less than find_sections' join_um
# apart) were found as one piece - grouping only joins pieces, so they stayed one box (slide 2: 3 boxes of 2, slide 1:
# 2 of 2 and 1 of 3, where the slide model saw 15 and 36 sections); and the glow of mountant along a slide's edge,
# brighter than the threshold, joined two sections into one long piece that the finder dropped as a coverslip's edge
# (slide 4: 1 of 3 sections found).
MODEL_SPLIT_SHARE = 0.7           # a slide-model section is in a found piece's box when this much of it lies there
MODEL_MIN_MM2 = 2.0               # and counts from this large (smaller: tips and slivers, left to the finder)
MODEL_ADD_SHARE = 0.25            # one no found piece holds is added from this share of the found sections' median area
MODEL_ADD_ASPECT = 4.0            # and no longer than this times its width (find_sections' max_aspect)
MODEL_ADD_END_UM = 500.0          # and not within this of an end of the slide (the label there, frosted and written on)
MODEL_OVERVIEW_UM = 10.0          # the slide model's input: block means of about this size (as it was trained on)


def slide_section_map(slide: "Slide", channel: str) -> Optional[tuple]:
    """DEPTH's slide model on the whole slide: (the section of each overview pixel, -1 glass; overview pixels per
    slide pixel's inverse - the block size f). Kept on the slide. None without DEPTH or its slide model."""
    kept = slide.__dict__.setdefault("_section_maps", {})
    if channel not in kept:
        out = None
        try:
            from depth_registration import models as DM                 # noqa: PLC0415, N812
            from depth_registration import slides as DS                 # noqa: PLC0415, N812
            if (DM.models_dir() / "slide_seg.onnx").exists():
                f = max(1, int(round(MODEL_OVERVIEW_UM / slide.um_per_px)))
                vh, vw = slide.shape
                ov = slide.crop_mean(channel, 0, vh, 0, vw, 1, f)
                out = (DS.section_map(ov, slide.um_per_px * f), f)
        except Exception as exc:                                    # noqa: BLE001 - the rules then
            log.warning("atlas: pieces not grouped by DEPTH's slide model: %s", exc)
        kept[channel] = out
    return kept[channel]


def _model_groups(slide: "Slide", secs: list, channel: str, masks: dict, gap_um: float) -> Optional[tuple]:
    """group_pieces' grouping by DEPTH's slide model (slide_section_map): each found piece goes to the section most
    of its tissue lies in; a piece with no tissue in the map is a section of its own. (groups, halves) as
    _rule_groups: within a group, its pair of halves (_half_pairs among the group's pieces) comes first, assembled
    as halves; the rest by size. None where the model cannot be had."""
    got = slide_section_map(slide, channel)
    if got is None:
        return None
    smap, f = got
    um = slide.um_per_px
    of = {}
    for i, s in enumerate(secs):
        r0, c0, r1, c1 = s.box
        sub = smap[max(0, r0 // f):-(-r1 // f), max(0, c0 // f):-(-c1 // f)]
        if sub.size == 0:
            continue
        lab = sub
        m = masks.get(i)
        if m is not None and m.any():                               # the piece's own tissue, not its neighbors'
            rows = np.minimum((np.arange(m.shape[0]) + 0.5) * sub.shape[0] / m.shape[0], sub.shape[0] - 1)
            cols = np.minimum((np.arange(m.shape[1]) + 0.5) * sub.shape[1] / m.shape[1], sub.shape[1] - 1)
            lab = sub[np.ix_(rows.astype(int), cols.astype(int))][m]
        lab = lab[lab >= 0]
        if lab.size:
            of[i] = int(np.bincount(lab.astype(np.int64)).argmax())
    by = {}
    for i in range(len(secs)):
        by.setdefault(of.get(i, -1 - i), []).append(i)
    # A tip wholly above the largest piece of its group is not that section's: bulbs lie under their hemispheres,
    # not over (as _rule_groups). The model's reading of a small piece in a row of bulb sections flipped from scan
    # to scan of one slide - joined to the frontal pair below in two of three (27 Nov 2026).
    for key, g in list(by.items()):
        if len(g) < 2:
            continue
        big = max(g, key=lambda i: secs[i].area_mm2)
        over = [i for i in g if i != big and secs[i].area_mm2 < TIP_MM2 and secs[i].box[2] <= secs[big].box[0]]
        for i in over:
            g.remove(i)
            by[-1 - i] = [i]
    groups, halves = [], []
    for g in by.values():
        g = sorted(g, key=lambda i: -secs[i].area_mm2)
        if len(g) > 1:
            pairs = _half_pairs([secs[i] for i in g], um, gap_um, {k: masks[i] for k, i in enumerate(g) if i in masks})
            if pairs:
                a, b = max(((g[x], g[y]) for x, y in pairs), key=lambda p: secs[p[0]].area_mm2 + secs[p[1]].area_mm2)
                halves.append((a, b))
                g = [a, b] + [i for i in g if i not in (a, b)]
        groups.append(g)
    log.info("atlas: %d pieces grouped into %d sections by DEPTH's slide model", len(secs), len(groups))
    return groups, halves


def _rule_groups(slide: "Slide", secs: list, masks: dict, um: float, gap_um: float, stack_um: float) -> tuple:
    """group_pieces' grouping by rules (without DEPTH's slide model): (groups of piece indices, halves - the pairs
    of halves, each group starting with its pair if it has one)."""
    halves = _half_pairs(secs, um, gap_um, masks)
    # two crescents side by side, each beside a larger section, are the flaps of those two - not halves of one
    # (oct19a's slide 4 #3: the cerebellar flaps of the medullas either side, paired as halves and so neither joined)
    beside = _beside_larger(secs, masks, um)
    halves = [(i, j) for i, j in halves if not (i in beside and j in beside)]
    groups = [[i, j] for i, j in halves]
    paired = {i for g in groups for i in g}
    # Tips - pieces under the size of a section (find_sections keeps them when they are tissue) - are left out
    # of the grouping below, which would let one take a section's only place for a smaller group; they join
    # afterwards (2026-10-13).
    tips = [i for i in range(len(secs)) if i not in paired and secs[i].area_mm2 < TIP_MM2]
    groups += [[i] for i in range(len(secs)) if i not in paired and i not in tips]

    def gbox(g):
        return _union_box(secs[i].box for i in g)

    def garea(g):
        return sum(secs[i].area_mm2 for i in g)
    _join_flaps(secs, groups, masks, um)
    # Each group takes in one smaller group at most, judged by its own size before it took any: a group that
    # grew by taking one would otherwise go on to take the next, and a column of close-packed sections became
    # one (2026-10-13).
    own = {id(g): garea(g) for g in groups}
    took = set()
    merged = True
    while merged:
        merged = False
        for small in sorted(groups, key=garea):
            if id(small) in took:
                continue
            best = None
            for big in groups:
                limit = STACK_SMALL_SHARE if own[id(big)] < STACK_SMALL_MM2 else STACK_SHARE
                if big is small or id(big) in took or garea(small) >= limit * own[id(big)]:
                    continue
                (sr0, sc0, sr1, sc1), (br0, bc0, br1, bc1) = gbox(small), gbox(big)
                if sr0 + sr1 < br0 + br1:
                    continue        # below it: the bulbs lie under their hemispheres, not over (a row of bulb
                                    # pieces above a pair of bulbs was joined to it, 2026-10-13)
                across = min(sc1, bc1) - max(sc0, bc0)
                if across < 0.5 * min(sc1 - sc0, bc1 - bc0):
                    continue
                gap = (max(sr0, br0) - min(sr1, br1)) * um
                # A group reaching up past the larger one's lower edge that is no smaller than the piece above it
                # lies in the row beside it, not under it (2026-10-23, run F's slide 1: a frontal hemisphere, its
                # top 0.3 mm above a pair of bulbs' lower edge and as large as the bulb above it, was taken for
                # their section's piece); a bulb is smaller than the cap it lies under, and reaches up past the
                # group's edge where its other bulb hangs lower from the other cap (19 Oct, slide 1)
                if gap < 0.0:
                    above = [secs[i].area_mm2 for i in big
                             if min(sc1, secs[i].box[3]) - max(sc0, secs[i].box[1]) > 0]
                    if above and garea(small) >= STACK_BESIDE * max(above):
                        continue
                if gap < stack_um and (best is None or gap < best[0]):
                    best = (gap, big)
            if best is not None:
                best[1].extend(small)
                took.add(id(best[1]))
                groups.remove(small)
                merged = True
                break
    # Each tip joins the group it lies under, as many as there are (a frontal section's two bulbs); one under
    # none is a section of its own (the bulb tips at the front of a series).
    for t in tips:
        tr0, tc0, tr1, tc1 = secs[t].box
        best = None
        for g in groups:
            if len(g) == 1 and secs[g[0]].area_mm2 < TIP_MM2:
                continue
            br0, bc0, br1, bc1 = gbox(g)
            if tr0 + tr1 < br0 + br1:
                continue
            if min(tc1, bc1) - max(tc0, bc0) < 0.5 * min(tc1 - tc0, bc1 - bc0):
                continue
            gap = (max(tr0, br0) - min(tr1, br1)) * um
            if gap < TIP_GAP_UM and (best is None or gap < best[0]):
                best = (gap, g)
        if best is not None:
            best[1].append(t)
        else:
            groups.append([t])
    groups = _pair_groups(slide, secs, groups, halves, um, gap_um)
    return groups, halves


def group_pieces(slide: "Slide", sections: list, channel: Optional[str] = None,
                 gap_um: float = PIECE_GAP_UM, stack_um: float = STACK_GAP_UM) -> list:
    """Sections that came apart on the slide, put back together. Which pieces make a section: DEPTH's slide model
    where it is installed (_model_groups), else the rules (_rule_groups): two halves side by side (_half_pairs)
    become one section; a smaller group of pieces directly below a larger one (less than `stack_um` apart,
    overlapping it across, under STACK_SHARE x its area - the olfactory bulbs under the frontal hemispheres) joins
    it. A group's pair of halves is assembled (assemble_pair), its other pieces set in as they lie beside the first.
    Renumbered in reading order."""
    channel = channel or slide.channels[0]
    secs = _model_split(slide, list(sections), channel) if GROUP_BY_MODEL else list(sections)
    if len(secs) < 2:
        return use_rims(secs)
    um = slide.um_per_px
    masks = {}
    step = max(1, int(round(PIECE_UM * 2 / um)))
    for i, s in enumerate(secs):
        r0, c0, r1, c1 = s.box
        m = _piece_mask(slide.crop(channel, r0, r1, c0, c1, step), um * step,
                        level=slide_tissue_level(slide, channel))
        if m is not None:
            masks[i] = m
    found = _model_groups(slide, secs, channel, masks, gap_um) if GROUP_BY_MODEL else None
    if found is not None:
        groups, halves = found
    else:
        groups, halves = _rule_groups(slide, secs, masks, um, gap_um, stack_um)
    use_rims(secs)                                              # grouped: the boxes now take in the rims

    def build(g, pairs=True):
        if len(g) == 1:
            return secs[g[0]]
        # the group's pair of halves (a group starts with its pair, if it has one), else its two largest pieces
        is_pair = pairs and (g[0], g[1]) in halves
        main = g[:2] if is_pair else sorted(g, key=lambda i: -secs[i].area_mm2)[:2]
        main = sorted(main, key=lambda i: secs[i].box[1])
        a, b = secs[main[0]], secs[main[1]]
        if is_pair:
            pieces, _frame, score = assemble_pair(slide, a.box, b.box, channel)
            pieces[0].area_mm2, pieces[1].area_mm2 = a.area_mm2, b.area_mm2
        else:
            pieces, score = [Piece(a.box, area_mm2=a.area_mm2), Piece(b.box, area_mm2=b.area_mm2)], -2.0
            ra, rb = pieces[0].centre, pieces[1].centre
            pieces[0].at = ((a.box[2] - a.box[0]) / 2.0, (a.box[3] - a.box[1]) / 2.0)
            pieces[1].at = (pieces[0].at[0] + rb[0] - ra[0], pieces[0].at[1] + rb[1] - ra[1])
        first = pieces[0]
        for i in g:
            if i in main:
                continue
            s = secs[i]
            c, c0 = Piece(s.box).centre, first.centre
            pieces.append(Piece(s.box, 0.0, False, (first.at[0] + c[0] - c0[0], first.at[1] + c[1] - c0[1]),
                                True, s.area_mm2))
        pieces = _fit_frame(pieces)
        note = f"{len(pieces)} pieces" + (f", halves matched (r {score:.2f})" if score >= PAIR_TRUST else
                                          ", set as they lay" if is_pair else "")
        return Section(0, _union_box(p.box for p in pieces), sum(p.area_mm2 for p in pieces), note=note,
                       pieces=pieces, frame=_frame_size(pieces))
    built = [build(g) for g in groups]
    # Two whole sections side by side are taken for halves where nothing in their outlines tells them apart (a
    # medulla is taller than wide, as a hemisphere is): DEPTH's reading does - each half of a section lies on one
    # side of the midline, each of two whole sections across it (30 Oct 2026, slide 4: two medullas joined)
    pairs = [k for k, g in enumerate(groups) if len(g) > 1 and (g[0], g[1]) in halves]
    whole = _read_whole(slide, [built[k] for k in pairs], channel) if pairs else set()
    out = []
    for k, (g, sec) in enumerate(zip(groups, built)):
        if k not in {pairs[w] for w in whole}:
            out.append(sec)
            continue
        apart = {g[0]: [g[0]], g[1]: [g[1]]}                    # the rest with the nearer of the two
        for i in g[2:]:
            apart[min(g[:2], key=lambda m: _box_gap(secs[i].box, secs[m].box))].append(i)
        out += [build(h, pairs=False) for h in apart.values()]
    # A tip on its own is a section only at the front or the back of the slide - the bulb tips that begin (or,
    # cut the other way, end) a series; one among whole sections is a scrap. "Among whole sections": both its
    # neighbors in reading order whole - next to a small section it is in the row of bulb sections, whose
    # pieces some grouping joined (27 Nov 2026: one join knocked out a bulb pair beside it, in two runs of three).
    out = order_sections(out)
    alone = [not s.pieces and s.area_mm2 < TIP_MM2 for s in out]
    small = [s.area_mm2 < STACK_SMALL_MM2 and not a for s, a in zip(out, alone)]   # a small section, not a scrap
    keep = [not a or all(alone[:k]) or all(alone[k + 1:]) or (k > 0 and small[k - 1])
            or (k + 1 < len(out) and small[k + 1]) for k, a in enumerate(alone)]
    return order_sections([s for s, k in zip(out, keep) if k]) if not all(keep) else out


def _model_split(slide: "Slide", secs: list, channel: str) -> list:
    """The found pieces checked against DEPTH's slide model (slide_section_map): a piece whose box holds two or more
    of its sections (each MODEL_SPLIT_SHARE inside, from MODEL_MIN_MM2) is those sections instead, and a section of
    it that no piece holds - section-sized (MODEL_ADD_SHARE of the pieces' median area, MODEL_ADD_ASPECT) - is added.
    As found where the slide model is not installed or sees nothing; renumbered in reading order where changed."""
    if not secs:
        return secs
    got = slide_section_map(slide, channel)
    if got is None:
        return secs
    m, f = got
    ids, counts = np.unique(m[m >= 0], return_counts=True)
    if not ids.size:
        return secs
    total = dict(zip(ids.tolist(), counts.tolist()))
    mm2 = (slide.um_per_px * f / 1000.0) ** 2
    H, W = slide.shape

    def model_section(i: int) -> Section:
        rr, cc = np.nonzero(m == i)
        box = (int(rr.min() * f), int(cc.min() * f), int(min(H, (rr.max() + 1) * f)), int(min(W, (cc.max() + 1) * f)))
        return Section(0, box, round(float(total[i] * mm2), 3), note="parted by the slide model")

    out, held, changed = [], set(), False
    for s in secs:
        r0, c0, r1, c1 = s.box
        sub = m[int(r0 // f):int(-(-r1 // f)), int(c0 // f):int(-(-c1 // f))]
        inside, n = np.unique(sub[sub >= 0], return_counts=True)
        held.update(int(i) for i, c in zip(inside, n) if c >= 0.5 * total[int(i)])
        mine = [int(i) for i, c in zip(inside, n) if c >= MODEL_SPLIT_SHARE * total[int(i)]
                and total[int(i)] * mm2 >= MODEL_MIN_MM2]
        if len(mine) < 2:
            out.append(s)
            continue
        out += [model_section(i) for i in mine]
        changed = True
        log.info("atlas: a found piece (%.1f mm2) is %d sections by the slide model: parted", s.area_mm2, len(mine))
    med = float(np.median([s.area_mm2 for s in secs]))
    for i in ids.tolist():
        if i in held or total[i] * mm2 < max(MODEL_MIN_MM2, MODEL_ADD_SHARE * med):
            continue
        rr, cc = np.nonzero(m == i)
        h, w = rr.max() - rr.min() + 1, cc.max() - cc.min() + 1
        if max(h, w) > MODEL_ADD_ASPECT * min(h, w):
            continue
        end = MODEL_ADD_END_UM / (slide.um_per_px * f)          # not at a slide's end: its label (21 Oct 2026, slide 2)
        lo, hi = (cc.min(), W / f - 1 - cc.max()) if W >= H else (rr.min(), H / f - 1 - rr.max())
        if min(lo, hi) < end:
            continue
        out.append(model_section(i))
        changed = True
        log.info("atlas: a section the finder missed (%.1f mm2) added from the slide model", total[i] * mm2)
    return order_sections(out) if changed else secs


WHOLE_PAIR_SHARE = 0.3            # each of a pair's two pieces with this much of its tissue across the midline (as
                                  # DEPTH reads it) is a whole section: true halves 0.00-0.11 (one 0.32, its partner
                                  # 0.03) on the grouping truth's tuning slides, two medullas 0.47 and 0.49


def _box_gap(a, b) -> float:
    """The gap between two boxes (pixels; 0 where they overlap)."""
    return math.hypot(max(0, max(a[0], b[0]) - min(a[2], b[2])), max(0, max(a[1], b[1]) - min(a[3], b[3])))


def _read_whole(slide: "Slide", sections: list, channel: str) -> set:
    """Of sections made of a pair of halves, those whose two largest pieces DEPTH reads as each crossing the midline
    (WHOLE_PAIR_SHARE): two whole sections, not halves. Their indices; none without DEPTH. The readings are kept
    (depth_readings), so placing the sections reads none of them again."""
    try:
        import depth_registration as D                          # noqa: PLC0415, N812
        steps = _depth_steps(D)
    except Exception:                                           # noqa: BLE001 - no DEPTH: the halves as found
        return set()
    if steps is None:
        return set()
    items = [Item(*section_view(slide, s), k + 1) for k, s in enumerate(sections)]
    try:
        reads = depth_readings(items, channel)
        res = steps["place"]({it.number: r for it, (r, _u) in zip(items, reads)}, series="none", direction=0,
                             spacing_um=0.0, debug=True)
    except Exception as exc:                                    # noqa: BLE001 - the halves as found
        log.warning("atlas: pairs of halves not read with DEPTH: %s", exc)
        return set()
    finally:
        with _VIEWS_LOCK:                                       # their frames let go of (each holds the slide's files
            for s in sections:                                  # open, and its section alive): made again when needed
                _VIEWS.pop(id(s), None)
    found = {x["nr"]: x for x in res["slices"]}
    out = set()
    for k, it in enumerate(items):
        e = found.get(it.number)
        if e is None or "_debug" not in e or len(e.get("pieces", [])) < 2:
            continue
        pts = _depth_piece_points(e)
        total = sum(len(P) for P in pts.values())
        big = sorted((j for j, P in pts.items() if len(P) >= max(8, SPREAD_MIN_SHARE * total)),
                     key=lambda j: -len(pts[j]))[:2]
        if len(big) < 2:
            continue                                            # read as one piece: one section
        shares = []
        for j in big:
            X = np.column_stack([pts[j], np.ones(len(pts[j]))])
            ml = (X @ _qn_affine(e["pieces"][j]["anchoring"], e["width"], e["height"]))[:, 0] * QUICKNII_UM
            left = float(np.mean(ml < DEPTH_MIDLINE_UM))
            shares.append(min(left, 1.0 - left))
        if min(shares) >= WHOLE_PAIR_SHARE:
            out.add(k)
            log.info("atlas: a pair of halves read as two whole sections (%.2f and %.2f of each across the "
                     "midline): taken apart", shares[0], shares[1])
    return out


def join_sections(slide: "Slide", sections: list, channel: Optional[str] = None) -> Section:
    """Several found sections (or pieces of them) made one: the two largest pieces assembled as halves
    (assemble_pair), the others set in as they lie beside the first."""
    pieces_in = []
    for s in sections:
        s = real_section(s)
        if s.pieces:
            pieces_in += [Piece(p.box, area_mm2=p.area_mm2, cut=p.cut, own=p.own) for p in s.pieces]
        else:
            pieces_in.append(Piece(s.box, area_mm2=s.area_mm2))
    pieces_in.sort(key=lambda p: -p.area_mm2)
    channel = channel or slide.channels[0]
    a, b = sorted(pieces_in[:2], key=lambda p: p.box[1])
    pieces, _frame, score = assemble_pair(slide, a.box, b.box, channel)
    pieces[0].area_mm2, pieces[1].area_mm2 = a.area_mm2, b.area_mm2
    pieces[0].cut, pieces[1].cut = a.cut, b.cut
    pieces[0].own, pieces[1].own = a.own, b.own
    first = pieces[0]
    for p in pieces_in[2:]:
        c, c0 = p.centre, first.centre
        pieces.append(Piece(p.box, 0.0, False, (first.at[0] + c[0] - c0[0], first.at[1] + c[1] - c0[1]), True,
                            p.area_mm2, p.cut, p.own))
    pieces = _fit_frame(pieces)
    note = f"{len(pieces)} pieces, joined by hand" + (f", halves matched (r {score:.2f})" if score >= PAIR_TRUST
                                                      else "")
    return Section(0, _union_box(p.box for p in pieces), sum(p.area_mm2 for p in pieces), note=note,
                   pieces=pieces, frame=_frame_size(pieces))


def split_section(section: Section) -> list:
    """A section made of pieces taken apart again: a section per piece, as found."""
    section = real_section(section)
    return [Section(0, p.box, p.area_mm2) for p in section.pieces] if section.pieces else [section]


# ----------------------------------------------------------------------------------------- placement

def _rot_ml(a):                                    # about the ML axis: AP <-> DV
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_dv(b):                                    # about the DV axis: AP <-> ML
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


# The planes a series of sections can be cut in: for each, the atlas axes (asr) of an untilted, unmirrored
# section's normal, its screen y (down) and its screen x (to the right):
#   coronal     seen from the front: x toward the animal's left, y down; the series runs front to back
#   sagittal    seen from the animal's left: x toward the back (the front on the left), y down; runs side to side
#   horizontal  seen from below: x toward the animal's left, y toward the back (the front at the top); runs up-down
# The tilts and rotation work in this frame, so they mean the same for every plane: tilt_dv turns the
# section about its x axis, tilt_ml about its y axis, rotation about its normal.
PLANES = {"coronal": (0, 1, 2), "sagittal": (2, 1, 0), "horizontal": (1, 0, 2)}


def plane_matrix(plane: str) -> np.ndarray:
    """The matrix taking a section's own frame (normal, y, x) to the atlas's axes."""
    n, y, x = PLANES[plane]
    m = np.zeros((3, 3))
    m[n, 0] = m[y, 1] = m[x, 2] = 1.0
    return m


def normal_axis(plane: str) -> int:
    """The atlas axis a series cut in `plane` runs along (0 anterior-posterior, 1 dorsal-ventral, 2 left-right)."""
    return PLANES[plane][0]


AFFINE_PINS_FROM = 12             # a warp of this many landmarks moves its border pins with them (Placement._spline)


class _Spline:
    """A fitted thin-plate spline (scipy's RBFInterpolator), evaluated by the compiled loop (_atlas_kernel.tps_eval:
    3-4 x faster, no m x n matrix) where it is there and the interpolator's parts are as this scipy keeps them;
    by scipy's own evaluation otherwise."""
    __slots__ = ("rbf", "_parts")

    def __init__(self, rbf):
        self.rbf = rbf
        try:
            self._parts = (np.ascontiguousarray(rbf.y, np.float64), float(rbf.epsilon),
                           np.ascontiguousarray(rbf._shift, np.float64), np.ascontiguousarray(rbf._scale, np.float64),
                           np.ascontiguousarray(rbf.powers, np.int64), np.ascontiguousarray(rbf._coeffs, np.float64))
            if rbf.kernel != "thin_plate_spline" or self._parts[0].shape[1] != 2:
                self._parts = None
        except AttributeError:                                  # another scipy's insides
            self._parts = None

    def __call__(self, x):
        k = _kernels()
        if k is None or self._parts is None:
            return self.rbf(x)
        x = np.ascontiguousarray(x, np.float64)
        out = np.empty((x.shape[0], self._parts[5].shape[1]))
        k.tps_eval(x, *self._parts, out)
        return out


_SPLINES: "OrderedDict" = OrderedDict()     # Placement._spline's fits in this process, by what they are fitted from
_SPLINES_LOCK = threading.Lock()
_SPLINES_MAX = 256


def _plain_copy(v):
    """A deep copy of a dataclass field's value as dataclasses.asdict makes it, quicker for the plain values a
    placement holds (lists and tuples of numbers); anything else as asdict copies it."""
    t = type(v)
    if t is float or t is int or t is str or t is bool or v is None:
        return v
    if t is list:
        return [_plain_copy(x) for x in v]
    if t is tuple:
        return tuple(_plain_copy(x) for x in v)
    return asdict(_AsDict(v))["v"]


@dataclass
class _AsDict:
    v: object


@dataclass
class Placement:
    """Where a section lies in the atlas.

    ap/dv/ml_um       the atlas point under the center of the section's box
    tilt_dv_deg       the cutting plane turned about the section's x axis, its vertical leaning along the
                      series (coronal: the dorsal edge further anterior > 0)
    tilt_ml_deg       turned about the section's y axis, its horizontal leaning along the series (coronal:
                      one side further anterior > 0)
    rotation_deg      the section turned in its plane, clockwise on screen
    scale_x/y         atlas micrometers per section micrometer (shrinkage) along the section's own left-right
                      and dorsal-ventral axes - whichever way it lies on the slide - or along axes turned
                      scale_axis_deg from them (any in-plane map is a turn and a stretch)
    mirrored          the section was mounted face down (its screen x reversed)
    landmarks         [[qx, qy, px, py], ...] in section um: the atlas content that the plane puts at p is
                      shown at q (a user dragged it there). Bends the atlas locally, pinned at the border.
                      A fifth value, -1 or +1, puts one on a side of the divide (snap_to_tissue); without it,
                      its side is where q is.
    divide            [[x, y], ...] in section um, top to bottom: the gap between the hemispheres where they lie
                      apart on the slide. With it, each side of it is warped by its own landmarks only, and what
                      the warp brings from the atlas's other hemisphere is left out (the gap stays empty).
    divide_left       the animal's hemisphere shown left of the divide (+1 left, -1 right, as plane_labels)
    gap               [[y, x0, x1, dy], ...] in section um: the glass between the hemispheres lying apart (or a torn
                      piece's cracks), as rows of runs (dy high): nothing of the atlas drawn there
    pieces            [[[y, x0, x1, dy], ...], ...] in section um, as rows of runs: pieces of tissue torn partly off
                      the rest and bent where they lie (a cortex torn from the midline and from below) - each warped
                      by its own landmarks only (those with a seventh value k + 1, the k-th piece's), the atlas there
                      its warp's alone; the rest's landmarks have none (snap_to_tissue: _snap_piece)
    piece_ap          [um, ...]: each torn piece's atlas from this far along AP from the plane's (a piece cut at
                      another depth than the rest; _snap_piece) - 0 or missing for one from the plane
    plane             the plane the series was cut in (PLANES): what x, y and the tilts are relative to
    """
    ap_um: float
    dv_um: float
    ml_um: float
    tilt_dv_deg: float = 0.0
    tilt_ml_deg: float = 0.0
    rotation_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    mirrored: bool = False
    landmarks: list = field(default_factory=list)
    source: str = "manual"
    plane: str = "coronal"
    scale_axis_deg: float = 0.0
    divide: list = field(default_factory=list)
    divide_left: int = 0
    gap: list = field(default_factory=list)
    pieces: list = field(default_factory=list)
    fill: list = field(default_factory=list)     # rows of runs (as gap): where no atlas brain falls, its nearest drawn
    piece_ap: list = field(default_factory=list)

    @staticmethod
    def _lm_piece(m) -> int:
        """The piece (Placement.pieces) a landmark is: k + 1 for the k-th, 0 for the rest's."""
        return int(m[6]) if len(m) > 6 else 0

    def piece_of(self, xy_um: np.ndarray) -> np.ndarray:
        """For section points (..., 2), the piece (Placement.pieces) each lies in: k + 1 for the k-th, 0 for none."""
        xy = np.asarray(xy_um, float)
        out = np.zeros(xy.shape[:-1], np.int16).reshape(-1)
        if not self.pieces:
            return out.reshape(xy.shape[:-1])
        fx, fy = xy[..., 0].reshape(-1), xy[..., 1].reshape(-1)
        for k, runs in enumerate(self.pieces):
            R = np.asarray(runs, float).reshape(-1, 4)
            if not len(R):
                continue
            dy, y0 = float(R[0, 3]), float(R[:, 0].min())
            rr = np.rint((R[:, 0] - y0) / dy).astype(np.int64)
            rp = np.rint((fy - y0) / dy).astype(np.int64)
            order = np.argsort(rp, kind="stable")
            rs = rp[order]
            for j in range(len(R)):
                a, b = np.searchsorted(rs, rr[j], "left"), np.searchsorted(rs, rr[j], "right")
                if a == b:
                    continue
                idx = order[a:b]
                x = fx[idx]
                sel = idx[(x >= R[j, 1]) & (x <= R[j, 2]) & (out[idx] == 0)]
                out[sel] = k + 1
        return out.reshape(xy.shape[:-1])

    def side_of(self, xy_um: np.ndarray) -> np.ndarray:
        """-1 for section points left of the divide, +1 right of it (0 for all with no divide)."""
        xy = np.asarray(xy_um, float)
        if not self.divide:
            return np.zeros(xy.shape[:-1], np.int8)
        d = np.asarray(self.divide, float)
        d = d[np.argsort(d[:, 1])]
        xd = np.interp(xy[..., 1], d[:, 1], d[:, 0])
        return np.where(xy[..., 0] < xd, -1, 1).astype(np.int8)

    def _landmark_sides(self) -> np.ndarray:
        lm = self.landmarks
        if not self.divide:
            return np.zeros(len(lm), np.int8)
        q = np.array([[m[0], m[1]] for m in lm], float).reshape(-1, 2)
        by_q = self.side_of(q)
        return np.array([int(m[4]) if len(m) > 4 and m[4] else int(by_q[i]) for i, m in enumerate(lm)], np.int8)

    def _spline(self, half_size_um: tuple, side: int = 0, inverse: bool = False, piece: int = 0):
        """The thin-plate spline of the landmarks (of one side of the divide; or a piece's, `piece` k + 1), pinned
        outside the section's box: section point -> its displacement (inverse: from p to q instead); None if it has
        none. Kept with the placement while its landmarks and divide are as they were (a rebuild warps each
        section a dozen times: 2.5 s of fitting the same splines again, 2026-10-18)."""
        key = (tuple(float(v) for v in half_size_um), int(side), bool(inverse), int(piece),
               tuple(tuple(m) for m in self.landmarks), tuple(tuple(d) for d in self.divide))
        kept = self.__dict__.get("_splines")
        if kept is not None and key in kept:
            return kept[key]
        # and in this process, for a copy of the placement (Placement.from_dict(pl.to_dict()): the snap fits a copy's
        # splines afresh, 1.8 s of a series' 62, 2026-11-04) - the fit is of these alone (_spline_fit)
        with _SPLINES_LOCK:
            f = _SPLINES.get(key, _SPLINES)
            if f is not _SPLINES:
                _SPLINES.move_to_end(key)
        if f is _SPLINES:
            f = self._spline_fit(half_size_um, side, inverse, piece)
            with _SPLINES_LOCK:
                _SPLINES[key] = f
                while len(_SPLINES) > _SPLINES_MAX:
                    _SPLINES.popitem(last=False)
        if kept is None or len(kept) > 16:
            kept = self.__dict__["_splines"] = {}
        kept[key] = f
        return f

    def _spline_fit(self, half_size_um: tuple, side: int = 0, inverse: bool = False, piece: int = 0):
        lm = [m for m, sd in zip(self.landmarks, self._landmark_sides())
              if self._lm_piece(m) == piece and (piece or not side or sd == side)]
        if not lm:
            return None
        arr = np.array([m[:4] for m in lm], float)
        q, p = arr[:, :2], arr[:, 2:4]
        hx, hy = half_size_um
        # Pinned points around (outside) the section's box hold the border still.
        border = np.array([[sx * hx * 1.15, sy * hy * 1.15] for sx in (-1, 0, 1) for sy in (-1, 0, 1)
                           if (sx, sy) != (0, 0)])
        at, dv = (p, q - p) if inverse else (q, p - q)
        pin = np.zeros_like(border)
        if len(at) >= AFFINE_PINS_FROM:
            # many landmarks round the section (snap_to_tissue's): the border pins follow their overall (affine)
            # move, so a brain shrunk all round shrinks inside too - held at zero, they fought it and bent the inside
            # (2026-10-17); a few landmarks dragged by hand bend the atlas locally, the border held still
            X = np.column_stack([at, np.ones(len(at))])
            coef, *_r = np.linalg.lstsq(X, dv, rcond=None)
            pin = np.column_stack([border, np.ones(len(border))]) @ coef
            # and the inside, away from every landmark, held to that overall move: an outline's points move along
            # its normals only, and left to itself the spline bent the inside by their small differences (a
            # uniformly shrunk brain's core set 90 um off, 2026-10-17)
            from scipy.spatial import Delaunay, cKDTree         # noqa: PLC0415
            lo, hi = at.min(0), at.max(0)
            step = max(float((hi - lo).max()) / 8.0, 1.0)
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step))
            grid = np.column_stack([gx.ravel(), gy.ravel()])
            try:
                inside = Delaunay(at).find_simplex(grid) >= 0
            except Exception:                                   # noqa: BLE001 - landmarks in a line
                inside = np.zeros(len(grid), bool)
            far = cKDTree(at).query(grid)[0] >= 1.5 * step
            anchors = grid[inside & far]
            if len(anchors):
                border = np.vstack([border, anchors])
                pin = np.vstack([pin, np.column_stack([anchors, np.ones(len(anchors))]) @ coef])
        src = np.vstack([at, border])
        disp = np.vstack([dv, pin])
        from scipy.interpolate import RBFInterpolator           # noqa: PLC0415
        try:
            return _Spline(RBFInterpolator(src, disp, kernel="thin_plate_spline", degree=1))
        except np.linalg.LinAlgError:                           # two landmarks on one point
            return _Spline(RBFInterpolator(src, disp, kernel="thin_plate_spline", degree=1, smoothing=1e-3))

    def basis(self) -> tuple:
        """Unit atlas vectors (asr) of the section's own axes before it is turned: the cutting plane's x and y
        after the tilts, x reversed if the section was mounted face down."""
        R = _rot_dv(math.radians(self.tilt_ml_deg)) @ _rot_ml(math.radians(self.tilt_dv_deg))
        bx = R @ np.array([0.0, 0.0, 1.0])               # the section's x in its own frame (normal, y, x)
        by = R @ np.array([0.0, 1.0, 0.0])               # its y (down)
        if self.mirrored:
            bx = -bx
        m = plane_matrix(self.plane)
        return m @ bx, m @ by

    def in_plane_matrix(self) -> np.ndarray:
        """The 2 x 2 map from section micrometers (x, y on the slide) to atlas micrometers along the section's
        own axes (basis()): turned by the rotation, then stretched by scale_x and scale_y along axes turned
        scale_axis_deg from them."""
        def turn(deg):
            c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            return np.array([[c, -s_], [s_, c]])
        return (turn(self.scale_axis_deg) @ np.diag([self.scale_x, self.scale_y]) @ turn(-self.scale_axis_deg)
                @ turn(self.rotation_deg))

    def vectors(self) -> tuple:
        """The atlas vectors (asr) of one micrometer along the section's +x and along its +y."""
        bx, by = self.basis()
        M = self.in_plane_matrix()
        return M[0, 0] * bx + M[1, 0] * by, M[0, 1] * bx + M[1, 1] * by

    def dual(self) -> tuple:
        """The atlas vectors (u, w) whose products with (an atlas point on the cutting plane - the center) are its
        section micrometers x and y: plane_points() undone (before any landmark warp)."""
        U, V = self.vectors()
        G = np.linalg.inv(np.array([[U @ U, U @ V], [U @ V, V @ V]]))
        return G[0, 0] * U + G[0, 1] * V, G[1, 0] * U + G[1, 1] * V

    def axes(self) -> tuple:
        """Unit atlas vectors (asr) along the section's +x and +y."""
        U, V = self.vectors()
        return U / np.linalg.norm(U), V / np.linalg.norm(V)

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.ap_um, self.dv_um, self.ml_um])

    def normal(self) -> np.ndarray:
        """The cutting plane's unit normal, pointing the way the series' axis increases."""
        ux, uy = self.axes()
        n = np.cross(ux, uy)
        n /= np.linalg.norm(n)
        return -n if n[normal_axis(self.plane)] < 0 else n

    def plane_points(self, xy_um: np.ndarray) -> np.ndarray:
        """Atlas points (..., 3) for section points (..., 2), before any landmark warp."""
        U, V = self.vectors()
        xy = np.asarray(xy_um, float)
        c = np.array([self.ap_um, self.dv_um, self.ml_um])
        return c + xy[..., 0][..., None] * U + xy[..., 1][..., None] * V

    def warp(self, xy_um: np.ndarray, half_size_um: tuple) -> np.ndarray:
        """Where, before the warp, the atlas content now drawn at section points xy came from (each side of
        the divide by its own landmarks)."""
        xy = np.asarray(xy_um, float)
        if not self.landmarks:
            return xy
        flat = xy.reshape(-1, 2)
        if not self.divide:
            f = self._spline(half_size_um)
            out = flat + f(flat) if f is not None else flat.copy()
        else:
            out = flat.copy()
            side = self.side_of(flat)
            for sd in (-1, 1):
                sel = side == sd
                f = self._spline(half_size_um, sd)
                if f is not None and sel.any():
                    out[sel] = flat[sel] + f(flat[sel])
        if self.pieces:                                         # a torn piece's points: by its own warp
            which = self.piece_of(flat)
            for k in range(len(self.pieces)):
                sel = which == k + 1
                f = self._spline(half_size_um, piece=k + 1)
                if f is not None and sel.any():
                    out[sel] = flat[sel] + f(flat[sel])
        return out.reshape(xy.shape)

    def warp_grid(self, xs_um: np.ndarray, ys_um: np.ndarray, half_size_um: tuple,
                  spacing_um: float = 40.0) -> np.ndarray:
        """warp() over the grid of section points xs x ys (evenly spaced), (len(ys), len(xs), 2).

        The spline is smooth, so it is evaluated on a grid about `spacing_um` apart and interpolated
        linearly between - a fraction of a micrometer from the exact value, and many times faster."""
        xs, ys = np.asarray(xs_um, float), np.asarray(ys_um, float)
        if self.pieces and self.landmarks:                      # the rest's grid, then each torn piece's over it
            gx, gy = np.meshgrid(xs, ys)
            which = self.piece_of(np.stack([gx, gy], -1))
            rest = Placement.from_dict(self.to_dict())
            rest.pieces = []
            rest.landmarks = [list(m) for m in self.landmarks if not self._lm_piece(m)]
            out = rest.warp_grid(xs, ys, half_size_um, spacing_um) if rest.landmarks else np.stack([gx, gy], -1)
            for k in range(len(self.pieces)):
                sel = which == k + 1
                if not sel.any():
                    continue
                one = Placement.from_dict(self.to_dict())
                one.pieces, one.divide, one.divide_left, one.gap = [], [], 0, []
                one.landmarks = [list(m[:4]) for m in self.landmarks if self._lm_piece(m) == k + 1]
                if not one.landmarks:
                    continue
                rws, cls_ = np.flatnonzero(sel.any(1)), np.flatnonzero(sel.any(0))
                r0_, r1_, c0_, c1_ = rws[0], rws[-1] + 1, cls_[0], cls_[-1] + 1
                g = one.warp_grid(xs[c0_:c1_], ys[r0_:r1_], half_size_um, spacing_um)
                sub = sel[r0_:r1_, c0_:c1_]
                blk = out[r0_:r1_, c0_:c1_]
                blk[sub] = g[sub]
            return out
        if self.divide and self.landmarks:                      # each side by its own landmarks' grid, then chosen
            gx, gy = np.meshgrid(xs, ys)
            side = self.side_of(np.stack([gx, gy], -1))
            out = np.stack([gx, gy], -1)
            sides = self._landmark_sides()
            for sd in (-1, 1):
                if not (side == sd).any():
                    continue
                one = Placement.from_dict(self.to_dict())
                one.divide, one.gap = [], []
                one.landmarks = [list(m[:4]) for m, k in zip(self.landmarks, sides) if k == sd]
                if one.landmarks:
                    g = one.warp_grid(xs, ys, half_size_um, spacing_um)
                    out[side == sd] = g[side == sd]
            return out
        nodes = self.warp_nodes(xs, ys, half_size_um, spacing_um)
        if nodes is None:
            gx, gy = np.meshgrid(xs, ys)
            return self.warp(np.stack([gx, gy], -1), half_size_um)
        coarse, kx, ky = nodes
        (y0, ty), (x0, tx) = (_linear_nodes(len(ys), ky, coarse.shape[0]),
                              _linear_nodes(len(xs), kx, coarse.shape[1]))
        out = np.empty((len(ys), len(xs), 2))
        for k in range(2):                                      # between the two nodes either side, each way
            c = coarse[..., k]
            rows = c[y0] * (1.0 - ty)[:, None] + c[y0 + 1] * ty[:, None]
            out[..., k] = rows[:, x0] * (1.0 - tx) + rows[:, x0 + 1] * tx
        return out

    def warp_nodes(self, xs_um: np.ndarray, ys_um: np.ndarray, half_size_um: tuple,
                   spacing_um: float = 40.0) -> Optional[tuple]:
        """warp_grid()'s nodes: the warp evaluated every kx-th of the grid's columns and ky-th of its rows,
        past the last: (warped points (rows, columns, 2), kx, ky); None where warp_grid() evaluates every
        point instead (no landmarks, or a grid of one row or column)."""
        xs, ys = np.asarray(xs_um, float), np.asarray(ys_um, float)
        if not self.landmarks or len(xs) < 2 or len(ys) < 2 or self.divide or self.pieces:
            return None                                         # split at the divide: no interpolating across it
        dx, dy = xs[1] - xs[0], ys[1] - ys[0]
        kx = max(1, int(round(spacing_um / abs(dx))))
        ky = max(1, int(round(spacing_um / abs(dy))))
        ix = np.arange(0, len(xs) - 1 + kx, kx)                 # coarse nodes, past the last point
        iy = np.arange(0, len(ys) - 1 + ky, ky)
        cx, cy = np.meshgrid(xs[0] + ix * dx, ys[0] + iy * dy)
        return self.warp(np.stack([cx, cy], -1), half_size_um), kx, ky

    def atlas_points(self, xy_um: np.ndarray, half_size_um: tuple) -> np.ndarray:
        out = self.plane_points(self.warp(xy_um, half_size_um))
        if self.pieces and any(self.piece_ap):                  # a torn piece cut at another depth: from there
            which = self.piece_of(np.asarray(xy_um, float))
            for k, off in enumerate(self.piece_ap[:len(self.pieces)]):
                if off:
                    out[..., 0] = np.where(which == k + 1, out[..., 0] + off, out[..., 0])
        return out

    def unwarp(self, xy_um: np.ndarray, half_size_um: tuple) -> np.ndarray:
        """Where on the section the atlas content of plane points xy (before the warp) is drawn: the inverse
        of warp(), closely - the same landmarks the other way round, exact at them and at the border."""
        xy = np.asarray(xy_um, float)
        if not self.landmarks:
            return xy
        flat = xy.reshape(-1, 2)
        if self.divide or self.pieces:                          # from the warp itself, side by side
            out = flat.copy()
            for _ in range(6):
                out = out - (self.warp(out, half_size_um) - flat)
            return out.reshape(xy.shape)
        out = flat + self._spline(half_size_um, inverse=True)(flat)
        for _ in range(3):                                      # refine: warp(out) should give back xy
            out = out - (self.warp(out, half_size_um) - flat)
        return out.reshape(xy.shape)

    def unwarp_grid(self, xs_um: np.ndarray, ys_um: np.ndarray, half_size_um: tuple,
                    spacing_um: float = 40.0) -> np.ndarray:
        """unwarp() of the grid of plane points xs x ys, (len(ys), len(xs), 2): the same iterations, each through
        the warp as warp_grid evaluates it - on nodes `spacing_um` apart, linearly between (as the atlas's labels
        are drawn) - rather than the splines at every point each time (a rebuild of 47 snapped sections: 16 of its
        21 s, 2026-10-18). Within a micrometer or so of unwarp() (where the warp is smooth)."""
        from scipy import ndimage as ndi                         # noqa: PLC0415
        xs, ys = np.asarray(xs_um, float), np.asarray(ys_um, float)
        gx, gy = np.meshgrid(xs, ys)
        target = np.stack([gx, gy], -1)
        if not self.landmarks:
            return target
        reach = 1000.0                                          # the warp moves a point no further than this
        fx = np.arange(xs.min() - reach, xs.max() + reach + spacing_um, spacing_um)
        fy = np.arange(ys.min() - reach, ys.max() + reach + spacing_um, spacing_um)
        F = self.warp_grid(fx, fy, half_size_um, spacing_um)    # section point -> plane point, on the nodes

        def forward(q):
            rc = [(q[..., 1] - fy[0]) / spacing_um, (q[..., 0] - fx[0]) / spacing_um]
            return np.stack([ndi.map_coordinates(F[..., k], rc, order=1, mode="nearest") for k in (0, 1)], -1)
        if self.divide or self.pieces:                          # as unwarp(): from the warp itself, side by side
            out = target.copy()
            for _ in range(6):
                out = out - (forward(out) - target)
            return out
        flat = target.reshape(-1, 2)
        out = (flat + self._spline(half_size_um, inverse=True)(flat)).reshape(target.shape)
        for _ in range(3):                                      # refine: the warp of out should give back xy
            out = out - (forward(out) - target)
        return out

    def to_dict(self) -> dict:
        """asdict(self), the same dict, without its generic deep copy (4 ms a snapped placement: 3.4 s of a series'
        snap went copying landmarks, 2026-11-04)."""
        return {f_.name: _plain_copy(getattr(self, f_.name)) for f_ in _dc_fields(self)}

    def signature(self) -> tuple:
        """What the placement is now, as a cheap key for caches: any change to any field changes it. (The caches
        used repr(to_dict()), which deep-copies every landmark: 4 ms a snapped section, 0.23 s a slider step in the
        3D explorer for a series of 47 - 19 Oct 2026.)"""
        def arr(v):
            try:
                a = np.asarray(v, np.float64)
                return (a.shape, a.tobytes())
            except (ValueError, TypeError):                 # ragged (pieces' runs of different lengths)
                return tuple(arr(x) for x in v) if isinstance(v, (list, tuple)) else repr(v)
        out = []
        for f_ in _dc_fields(self):
            v = getattr(self, f_.name)
            out.append(arr(v) if isinstance(v, (list, tuple, np.ndarray)) else v)
        return tuple(out)

    @classmethod
    def from_dict(cls, d: dict) -> "Placement":
        keys = cls.__dataclass_fields__.keys()
        d = {k: v for k, v in d.items() if k in keys}
        if "scale_axis_deg" not in d:                  # written before it existed: stretched along the slide's x, y
            d["scale_axis_deg"] = d.get("rotation_deg", 0.0)
        d["landmarks"] = [list(m) for m in d.get("landmarks", [])]
        d["divide"] = [list(m) for m in d.get("divide", [])]
        d["gap"] = [list(m) for m in d.get("gap", [])]
        d["pieces"] = [[list(r) for r in runs] for runs in d.get("pieces", [])]
        d["fill"] = [list(m) for m in d.get("fill", [])]
        d["piece_ap"] = [float(v) for v in d.get("piece_ap", [])]
        return cls(**d)

    @classmethod
    def from_vectors(cls, centre: np.ndarray, ex: np.ndarray, ey: np.ndarray, source: str = "",
                     plane: str = "coronal") -> "Placement":
        """The Placement (cut in `plane`) whose section +x/+y map to atlas vectors ex/ey (um per section um)
        at `center` - exactly, whatever they are (the turn and stretch from a polar decomposition)."""
        m = plane_matrix(plane)
        ux, uy = m.T @ np.asarray(ex, float), m.T @ np.asarray(ey, float)   # in the plane's frame
        n = np.cross(ux, uy)
        n /= np.linalg.norm(n)
        # bx x by = -R e_n, so ux x uy = -m R e_n; the plane faces its normal axis, which fixes m.
        mir = -1.0 if n[0] > 0 else 1.0
        r_n = -mir * n
        a = math.asin(max(-1.0, min(1.0, r_n[1])))
        b = math.atan2(r_n[2], r_n[0])
        R = _rot_dv(b) @ _rot_ml(a)
        bx, by = R @ np.array([0.0, 0.0, 1.0]), R @ np.array([0.0, 1.0, 0.0])
        if mir < 0:
            bx = -bx
        M = np.array([[ux @ bx, uy @ bx], [ux @ by, uy @ by]])  # section um -> along its own axes
        W, sig, Vt = np.linalg.svd(M)
        Q = W @ Vt                                              # M = (W sig W') Q: a stretch after a turn
        t = math.degrees(math.atan2(Q[1, 0], Q[0, 0]))
        sx, sy = float(sig[0]), float(sig[1])
        ax = math.degrees(math.atan2(W[1, 0], W[0, 0])) if sx - sy > 1e-9 * sx else 0.0
        ax = (ax + 90.0) % 180.0 - 90.0                         # the stretch's axes: nearest the own axes
        if ax > 45.0:
            ax, sx, sy = ax - 90.0, sy, sx
        elif ax <= -45.0:
            ax, sx, sy = ax + 90.0, sy, sx
        return cls(float(centre[0]), float(centre[1]), float(centre[2]), math.degrees(a), math.degrees(b),
                   t, sx, sy, mir < 0, [], source, plane, ax)

    def swapped_sides(self, midline_ml_um: float) -> "Placement":
        """The same fit with the animal's left and right swapped - every atlas point reflected across the
        midline: what turning a section over does to its placement, the brain being symmetric. Twice is
        no change; the landmarks, in the section's own terms, stay as they are."""
        U, V = self.vectors()
        m = np.diag([1.0, 1.0, -1.0])
        c = self.centre.copy()
        c[2] = 2.0 * midline_ml_um - c[2]
        q = Placement.from_vectors(c, m @ U, m @ V, self.source, self.plane)
        _keep_warp(self, q)
        q.divide_left = -self.divide_left                     # the hemispheres swapped
        return q

    def in_plane(self, plane: str) -> "Placement":
        """The same placement described in another cutting plane's frame (the same atlas points)."""
        U, V = self.vectors()
        q = Placement.from_vectors(self.centre, U, V, self.source, plane)
        _keep_warp(self, q)
        return q


def _keep_warp(src: Placement, dst: Placement) -> None:
    """dst takes src's landmarks and divide (in the section's own terms, as they are)."""
    dst.landmarks = [list(lm) for lm in src.landmarks]
    dst.divide = [list(d) for d in src.divide]
    dst.divide_left = int(src.divide_left)
    dst.gap = [list(g) for g in src.gap]
    dst.pieces = [[list(r) for r in runs] for runs in src.pieces]
    dst.fill = [list(g) for g in src.fill]
    dst.piece_ap = [float(v) for v in src.piece_ap]


def _linear_nodes(n_fine: int, k: int, n_coarse: int) -> tuple:
    """For interpolating linearly from nodes k fine points apart: each fine point's node before it, and how
    far it is on to the next (0-1)."""
    f = np.arange(n_fine) / k
    i0 = np.clip(np.floor(f).astype(int), 0, n_coarse - 2)
    return i0, f - i0


# QuickNII coordinates (as DEPTH, DeepSlice and VisuAlign use them): voxels of the 25-um CCFv3 with x along ML, y along AP and z along DV
# (volume 456 x 528 x 320). Their directions relative to BrainGlobe's asr frame:
QUICKNII_SHAPE = np.array([456.0, 528.0, 320.0])
QUICKNII_UM = 25.0


def quicknii_to_asr(p: np.ndarray, vector: bool = False) -> np.ndarray:
    """A QuickNII point (or, with `vector`, a direction) in BrainGlobe asr micrometers.

    QuickNII's x increases toward the animal's right, y toward anterior and z toward superior; asr's axes
    increase toward posterior, inferior and left - every axis is reversed."""
    p = np.asarray(p, float)
    if vector:
        return QUICKNII_UM * np.array([-p[1], -p[2], -p[0]])
    return QUICKNII_UM * np.array([QUICKNII_SHAPE[1] - p[1], QUICKNII_SHAPE[2] - p[2], QUICKNII_SHAPE[0] - p[0]])


def asr_to_quicknii(p: np.ndarray, vector: bool = False) -> np.ndarray:
    p = np.asarray(p, float) / QUICKNII_UM
    if vector:
        return np.array([-p[2], -p[0], -p[1]])
    return np.array([QUICKNII_SHAPE[0] - p[2], QUICKNII_SHAPE[1] - p[0], QUICKNII_SHAPE[2] - p[1]])


def placement_from_quicknii(anchoring: Sequence[float], width_px: float, height_px: float,
                            um_per_px: float, source: str = "DEPTH", plane: str = "coronal") -> Placement:
    """A Placement from a QuickNII anchoring (o, u, v) for an image of width x height pixels that shows the
    section's box at `um_per_px` - its center is the box's center."""
    a = np.asarray(anchoring, float)
    o, u, v = a[0:3], a[3:6], a[6:9]
    centre = quicknii_to_asr(o + u / 2 + v / 2)
    ex = quicknii_to_asr(u, vector=True) / (width_px * um_per_px)
    ey = quicknii_to_asr(v, vector=True) / (height_px * um_per_px)
    return Placement.from_vectors(centre, ex, ey, source, plane)


def placement_to_quicknii(pl: Placement, width_px: float, height_px: float, um_per_px: float) -> list:
    """The QuickNII anchoring of a Placement (landmarks are not part of an anchoring)."""
    half = np.array([width_px, height_px]) * um_per_px / 2
    o = pl.plane_points(np.array([-half[0], -half[1]]))
    U, V = pl.vectors()
    u = U * width_px * um_per_px
    v = V * height_px * um_per_px
    return list(asr_to_quicknii(o)) + list(asr_to_quicknii(u, True)) + list(asr_to_quicknii(v, True))


# --------------------------------------------------------------------------------- automatic placement

DEPTH_UM = 10.0                   # the pixels sections are given to DEPTH at (it works at 25 um)


def depth_status() -> str:
    """Whether DEPTH can place sections: "ready", "no-model" (its weights are not downloaded yet) or "missing"
    (the depth-registration package is not installed)."""
    try:
        import depth_registration as D                          # noqa: PLC0415, N812
    except ImportError:
        return "missing"
    return "ready" if D.model_installed() else "no-model"


def depth_download_mb() -> float:
    import depth_registration as D                              # noqa: PLC0415, N812
    return D.download_size() / 1e6


def download_depth(progress: Optional[Callable[[int, int], None]] = None,
                   cancelled: Optional[Callable[[], bool]] = None) -> Path:
    """Download DEPTH's model files once (about 39 MB, from its GitHub release, checked against their checksums)
    into ~/.depth/models; resumes a partial download, as download_atlas."""
    import depth_registration as D                              # noqa: PLC0415, N812
    try:
        return D.download_model(progress, cancelled)
    except D.DownloadCancelled as exc:
        raise Cancelled(str(exc)) from exc



def section_image(slide: Slide, section: Section, channel: str, um_per_px: float,
                  margin_um: float = 200.0, average: bool = False, sub: int = 1) -> tuple:
    """One channel of a section's box (plus a margin) at about `um_per_px`, as float32, with the
    micrometers per pixel actually used. Each pixel k stands for the box's pixels k*step to (k+1)*step:
    with `average` it is their mean (no aliasing: slower, it reads every pixel - or with `sub`, every
    sub-th pixel of every sub-th row, a fraction of the reading for an image that is to be coarse anyway),
    otherwise the one in their middle - so its center is where the atlas's labels (section_labels) are
    worked out."""
    step = max(1, int(round(um_per_px / slide.um_per_px)))
    m = int(round(margin_um / slide.um_per_px))
    r0, c0, r1, c1 = section.box
    if average and step > 1:
        k = max(1, min(int(sub), step // 2))
        f = max(1, int(round(step / k)))
        o = (k - 1) // 2
        img = slide.crop_mean(channel, r0 - m + o, r1 + m, c0 - m + o, c1 + m, k, f)
        return img, slide.um_per_px * k * f
    else:
        o = (step - 1) // 2
        img = slide.crop(channel, r0 - m + o, r1 + m, c0 - m + o, c1 + m, step)
    return img, slide.um_per_px * step


def to_uint8(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.7) -> np.ndarray:
    pos = img[img > 0]
    if pos.size == 0:
        return np.zeros(img.shape, np.uint8)
    lo, hi = np.percentile(pos, [lo_pct, hi_pct])
    return (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


@dataclass
class Item:
    """One section of a series: its slide, itself, its number in the whole series, and which slide it is on
    (1, 2, ...). Numbers run on from slide to slide, in the order the slides were cut."""
    slide: Slide
    section: Section
    number: int
    slide_index: int = 1


def slide_items(slide: Slide, sections: list, slide_index: int = 1, offset: int = 0) -> list:
    """A single slide's sections as series items, numbered from `offset` + 1 (a section made of pieces as its
    frame shows it, section_view)."""
    return [Item(*section_view(slide, sec), offset + sec.number, slide_index) for sec in sections]


# ------------------------------------------------------------------- how a section lies on the slide

ORIENT_UM = 30.0                  # the pixels a section's orientation is found at
_BANKS: dict = {}
_BANK_LOCK = threading.Lock()     # one bank (or its grid) built at a time: two jobs wanting it share it


def rotate_image(img: np.ndarray, deg: float, order: int = 1, cval: float = 0.0) -> np.ndarray:
    """An image turned clockwise on screen by `deg` about its center, on a canvas just big enough to hold all
    of it, whose center is the same point."""
    a = np.asarray(img, np.float32)
    h, w = a.shape
    t = math.radians(deg)
    c, s_ = math.cos(t), math.sin(t)
    width = max(1, int(math.ceil(abs(w * c) + abs(h * s_) - 1e-6)))
    height = max(1, int(math.ceil(abs(w * s_) + abs(h * c) - 1e-6)))
    kern = _kernels()
    if kern is not None and order in (0, 1):                      # each pixel as below, without the grids
        out = np.empty((height, width), np.float32)
        kern.rotate_pixels(np.ascontiguousarray(a), c, s_, int(order), float(cval), out)
        return out
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xo, yo = xx + 0.5 - width / 2.0, yy + 0.5 - height / 2.0
    xs, ys = c * xo + s_ * yo, -s_ * xo + c * yo                    # back through the turn
    return ndimage.map_coordinates(a, [ys + h / 2.0 - 0.5, xs + w / 2.0 - 0.5], order=order, mode="constant",
                                   cval=cval)


def turned(pl: Placement, deg: float, flip_x: bool = False) -> Placement:
    """The placement of a section image which, turned clockwise by `deg` about its center (and then mirrored
    left-right, with flip_x), is the image `pl` was found for."""
    ex1, ey1 = pl.vectors()
    t = math.radians(deg)
    c, s_ = math.cos(t), math.sin(t)
    f = -1.0 if flip_x else 1.0
    ex, ey = f * c * ex1 + s_ * ey1, -f * s_ * ex1 + c * ey1
    q = Placement.from_vectors(pl.centre, ex, ey, pl.source, pl.plane)
    _keep_warp(pl, q)
    return q


def _drop_apart(slide, section, channel: str, img: np.ndarray, upx: float) -> np.ndarray:
    """A section's box image (no margin) with the pieces of tissue find_sections gave to other sections
    (Section.apart) set to 0, as glass - never the box's largest piece. As it is for a section in pieces (its frame
    draws only its pieces' own tissue) or with none marked."""
    pts = getattr(real_section(section), "apart", None)
    if not pts or _frame_glass(slide, channel) is not None:
        return img
    t = tissue_mask(img, upx, level=slide_tissue_level(slide, channel))
    if t is None or not t.any():
        return img
    lab, n = ndimage.label(t)
    if n < 2:
        return img
    S = upx / slide.um_per_px
    r0, c0 = section.box[0], section.box[1]
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    main = int(np.argmax(sizes))
    drop = set()
    for r, c in pts:
        i, j = int((r - r0) / S), int((c - c0) / S)
        if not (0 <= i < lab.shape[0] and 0 <= j < lab.shape[1]):
            continue
        near = lab[max(0, i - 2):i + 3, max(0, j - 2):j + 3]            # the point's piece, within 2 px
        ids = near[near > 0]
        if ids.size:
            v = int(np.bincount(ids).argmax())
            if v != main:
                drop.add(v)
    if not drop:
        return img
    gone = ndimage.binary_dilation(np.isin(lab, sorted(drop)), iterations=1)
    return np.where(gone, np.float32(0.0), img).astype(img.dtype)


def section_cutout(slide: Slide, section: Section, channel: str, um_per_px: float, sub: int = 1) -> tuple:
    """A section's image at about `um_per_px` with only the section itself in it: its tissue (the pieces
    find_sections would join), slightly widened; everything else in its box - a neighbor reaching in,
    dust - set to 0. With the micrometers per pixel used. `sub`: as for section_image."""
    img, upx = section_image(slide, section, channel, um_per_px, margin_um=0.0, average=True, sub=sub)
    img = _drop_apart(slide, section, channel, img, upx)
    keep = _cutout_mask(img, upx, _frame_glass(slide, channel))
    if keep is None:
        return img, upx
    return np.where(keep, img, 0.0).astype(np.float32), upx


def _frame_glass(slide, channel: str) -> Optional[np.float32]:
    """The glass level a section's frame (PiecedSlide) draws wherever none of its pieces is; None for a slide."""
    return np.float32(slide.glass(channel)) if isinstance(slide, PiecedSlide) else None


def _cutout_mask(img: np.ndarray, upx: float, frame_glass: Optional[float] = None) -> Optional[np.ndarray]:
    """section_cutout()'s mask: the image's largest joined piece of tissue, slightly widened; None if none. (Every
    island of a frontal section - its cortex caps and its bulbs - was tried: DEPTH then read section 8 of the lab
    series at a bulb's plane, its cortex with no cortex to go to; from its largest island, the caps, at the right
    one. The other islands are its pieces' to set - split_islands, fit_pieces_to_atlas. 2026-10-16.)
    `frame_glass`: the image is a section's frame (PiecedSlide), drawn with that glass level wherever none of its
    pieces is - its tissue is every pixel drawn from a piece: each piece's tissue as found in its own box, against
    the glass beside it. (Found again in the frame, against a glass of one level, the threshold fell above dim
    tissue, and a section kept only its bright rim - 16 Oct 2026.) Blocks averaged across a piece's edge count
    as drawn."""
    if frame_glass is not None:
        keep = img != np.float32(frame_glass)
        return keep if keep.any() else None
    t = tissue_mask(img, upx)
    if t is None or not t.any():
        return None
    joined = _closing(t, max(1, int(round(150.0 / upx))))
    pieces, n = ndimage.label(joined)
    if n > 1:
        joined = pieces == (1 + int(np.argmax(np.bincount(pieces.ravel())[1:])))
    keep = ndimage.binary_dilation(joined & t, iterations=2) & joined
    return ndimage.binary_dilation(keep, iterations=1)


def symmetry_angles(img: np.ndarray, step_deg: float = 3.0, count: int = 2) -> list:
    """The clockwise turns (degrees, 0-180) that stand a section's best left-right mirror axes upright, best
    first, each with how symmetric the section then is (0-1: its overlap with its own mirror image at the
    best offset). For coronal and horizontal sections, mirror images of themselves across the midline; an
    oval outline is nearly as symmetric about its other axis, hence more than one (at least 30 degrees
    apart). Which end is up is left open (the turn or the turn plus 180)."""
    a = np.asarray(img, np.float32)
    pos = a[a > 0]
    if pos.size < 50:
        return [(0.0, 0.0)]
    lo, hi = np.percentile(pos, [2.0, 99.5])
    a = np.where(a > 0, np.clip((a - lo) / max(hi - lo, 1e-6), 0.05, 1.0), 0.0).astype(np.float32)

    def score(deg):
        r = rotate_image(a, deg)
        n = 2 * r.shape[1]
        fr = np.fft.rfft(r, n=n, axis=1)
        fm = np.fft.rfft(r[:, ::-1], n=n, axis=1)
        cc = np.fft.irfft(fr * np.conj(fm), n=n, axis=1).sum(0)      # overlap at each sideways offset
        return float(cc.max() / max(float((r * r).sum()), 1e-9))

    full = a
    if max(full.shape) > 100:                                    # the coarse search on a small copy
        a = _block_mean(full, int(math.ceil(max(full.shape) / 100)))
    angles = np.arange(0.0, 180.0, step_deg)
    sc = np.array([score(x) for x in angles])
    a = full if max(full.shape) <= 200 else _block_mean(full, int(math.ceil(max(full.shape) / 200)))
    peaks = [i for i in range(len(sc)) if sc[i] >= sc[i - 1] and sc[i] >= sc[(i + 1) % len(sc)]]
    out = []
    for i in sorted(peaks, key=lambda i: -sc[i]):
        x = float(angles[i])
        if any(abs((x - y + 90.0) % 180.0 - 90.0) < 30.0 for y, _v in out):
            continue
        best = x
        for half in (step_deg / 2.0, step_deg / 6.0):             # finer, around it
            trial = [best - 2 * half, best - half, best, best + half, best + 2 * half]
            vals = [score(t) for t in trial]
            best = float(trial[int(np.argmax(vals))])
        out.append((best % 180.0, score(best)))
        if len(out) >= count:
            break
    return out


def _plane_bank(atlas: "Atlas", plane: str, step_um: float = 50.0, res: float = 25.0) -> dict:
    """The atlas's planes parallel to `plane`, every `step_um` along the series' axis (sagittal ones in one
    hemisphere), to match sections against: each one's reference image and brain mask at `res`."""
    key = (str(atlas.folder), plane, float(step_um), float(res))
    with _BANK_LOCK:
        if key in _BANKS:
            return _BANKS[key]
        if len(_BANKS) > 6:
            _BANKS.clear()
        n_ax, y_ax, x_ax = PLANES[plane]
        ext = atlas.extent_um
        lo = atlas.midline_ml_um if plane == "sagittal" else ext[n_ax] * 0.08
        positions = np.arange(lo, ext[n_ax] * 0.92, step_um)
        ys, xs = np.arange(0, ext[y_ax], res), np.arange(0, ext[x_ax], res)

        def one(t):
            mask = _axis_labels(atlas, {n_ax: np.array([t]), y_ax: ys, x_ax: xs}, n_ax, y_ax, x_ax) > 0
            if mask.sum() < 50:
                return None
            ra, ca = np.nonzero(mask)
            return (_axis_reference(atlas, n_ax, y_ax, x_ax, t, ys, xs), mask, (ra.min(), ra.max(), ca.min(), ca.max()))
        with _pool("bank") as pool:
            planes = list(pool.map(one, positions))
        bank = {"plane": plane, "positions": positions, "planes": planes, "res": res}
        _BANKS[key] = bank
        return bank


def _grid_labels(atlas: "Atlas", coords: dict) -> np.ndarray:
    """The labels (int64) at the grid of points along the atlas's three axes {axis: coordinates (um)}, in the
    axes' order: what sample() gives there, read straight off the volume."""
    idx, ok = [], []
    for a in range(3):
        f = np.asarray(coords[a], float) / atlas.resolution[a]
        good = (f >= 0) & (f < atlas.shape[a])
        idx.append(np.where(good, f, 0).astype(np.int64))
        ok.append(good)
    lab = np.asarray(atlas.annotation[np.ix_(*idx)]).astype(np.int64)
    lab[~(ok[0][:, None, None] & ok[1][None, :, None] & ok[2][None, None, :])] = 0
    return lab


def _axis_labels(atlas: "Atlas", coords: dict, n_ax: int, y_ax: int, x_ax: int) -> np.ndarray:
    """_grid_labels() with one coordinate along n_ax: (len along y_ax, len along x_ax)."""
    lab = np.take(_grid_labels(atlas, coords), 0, axis=n_ax)   # the other two axes, in the volume's order
    return lab.T if y_ax > x_ax else lab


def _linear_axis(c: np.ndarray, n: int) -> tuple:
    """For linear interpolation at voxel coordinates c (centers at integers) along an axis of n voxels, as
    map_coordinates' "constant" mode does it (nothing beyond the edge voxels' centers): each point's voxel
    before it, the one after, and their weights."""
    i0 = np.floor(c).astype(np.int64)
    w1 = c - i0
    inside = (c >= 0) & (c <= n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    return np.where(inside, i0, 0), np.where(inside, i1, 0), np.where(inside, 1.0 - w1, 0.0), np.where(inside, w1, 0.0)


def _axis_reference(atlas: "Atlas", n_ax: int, y_ax: int, x_ax: int, t: float, ys: np.ndarray,
                    xs: np.ndarray) -> np.ndarray:
    """The reference image on the plane at t along n_ax, at the grid ys x xs (um): what sample("reference")
    gives there - linear between voxel centers - read off the two volume slices either side."""
    res, shape = atlas.resolution, atlas.shape
    a0, a1, w0, w1 = _linear_axis(np.array([t / res[n_ax] - 0.5]), shape[n_ax])
    kern = _kernels()
    if kern is not None:                                         # the plane's values only where they are read
        r0, r1, v0, v1 = _linear_axis(ys / res[y_ax] - 0.5, shape[y_ax])
        c0, c1, u0, u1 = _linear_axis(xs / res[x_ax] - 0.5, shape[x_ax])
        slices = []
        for i, w in ((a0[0], w0[0]), (a1[0], w1[0])):
            sl = np.take(atlas.reference, i, axis=n_ax) if w else np.zeros((1, 1), atlas.reference.dtype)
            slices.append(np.ascontiguousarray(sl.T if (w and y_ax > x_ax) else sl))
        out = np.empty((len(ys), len(xs)), np.float32, order="F")     # numpy's column-gathered result is so
        kern.plane_reference(slices[0], float(w0[0]), bool(w0[0]), slices[1], float(w1[0]), bool(w1[0]),
                             r0, r1, v0, v1, c0, c1, u0, u1, out)
        return out
    plane = np.zeros((shape[y_ax], shape[x_ax]))
    for i, w in ((a0[0], w0[0]), (a1[0], w1[0])):
        if w:
            sl = np.asarray(np.take(atlas.reference, i, axis=n_ax), float)
            plane += w * (sl.T if y_ax > x_ax else sl)
    r0, r1, v0, v1 = _linear_axis(ys / res[y_ax] - 0.5, shape[y_ax])
    c0, c1, u0, u1 = _linear_axis(xs / res[x_ax] - 0.5, shape[x_ax])
    rows = plane[r0] * v0[:, None] + plane[r1] * v1[:, None]
    return (rows[:, c0] * u0 + rows[:, c1] * u1).astype(np.float32)


BANK_GRID = (128, 160)            # the grid a section and every bank plane are brought to, to be compared


def _to_grid(img: np.ndarray) -> np.ndarray:
    """An image resized (linearly) to BANK_GRID."""
    img = np.asarray(img, np.float32)
    return ndimage.zoom(img, (BANK_GRID[0] / img.shape[0], BANK_GRID[1] / img.shape[1]), order=1)[
        :BANK_GRID[0], :BANK_GRID[1]]


def _bank_grid(bank: dict) -> dict:
    """The bank's planes on BANK_GRID, ready to be compared with a section all at once: each one's brain
    (M), its reference less its mean there (B, zero outside), how many pixels, the spread, its box."""
    if "grid" in bank:
        return bank["grid"]
    with _BANK_LOCK:
        if "grid" in bank:
            return bank["grid"]
        n_pix = BANK_GRID[0] * BANK_GRID[1]
        P = len(bank["planes"])
        M, B = np.zeros((P, n_pix), np.float32), np.zeros((P, n_pix), np.float32)
        n, var, boxes = np.zeros(P), np.zeros(P), np.zeros((P, 4), np.int64)
        valid = np.zeros(P, bool)

        def one(j):                                            # each plane's own rows: side by side
            entry = bank["planes"][j]
            if entry is None:
                return
            ref, mask, abox = entry
            sl = (slice(abox[0], abox[1] + 1), slice(abox[2], abox[3] + 1))
            m = (_to_grid(mask[sl].astype(np.float32)) > 0.5).ravel()
            if m.sum() < 50:
                return
            r = _to_grid(ref[sl]).ravel().astype(float)
            mean = r[m].mean()
            M[j, m] = 1.0
            B[j, m] = r[m] - mean
            n[j], var[j], boxes[j], valid[j] = m.sum(), ((r[m] - mean) ** 2).mean(), abox, True
        with _pool("bank-grid") as pool:
            list(pool.map(one, range(P)))
        bank["grid"] = {"M": M, "B": B, "n": np.maximum(n, 1.0), "sd": np.sqrt(var), "box": boxes, "valid": valid}
        return bank["grid"]


def _tissue_box(img: np.ndarray, upx: float) -> Optional[tuple]:
    """The box (r0, r1, c0, c1) of a section image's largest piece of tissue - a speck of dust or a bright
    pixel of noise elsewhere would stretch a box of all of it - or None. In a cutout (section_cutout: all
    but the section set to 0) the tissue is what is not 0; in a plain image, what is brighter than glass."""
    smask = (img > 0) if np.any(img == 0) else tissue_mask(img, upx)
    if smask is None or smask.sum() < 50:
        return None
    pieces, n = ndimage.label(smask)
    if n > 1:
        smask = pieces == (1 + int(np.argmax(np.bincount(pieces.ravel())[1:])))
    rs, cs = np.nonzero(smask)
    return (rs.min(), rs.max(), cs.min(), cs.max())


def _match_planes(img, upx: float, bank: dict, shape: bool = False) -> Optional[tuple]:
    """How well an upright section image - or several, its channels, the first showing the tissue - matches
    each of the bank's planes, after fitting the section's tissue box onto the atlas brain's box in each:
    (scores, {plane index: (sx, sy, section box, atlas box)}, section box). The score is the correlation with
    the atlas's reference image over its brain (the mean over the channels: whichever is stained most like
    it says most), plus with `shape` the overlap of the tissue with the atlas brain's outline; the box fit
    and the comparison are made on one grid (BANK_GRID) for all the planes at once. None if no tissue."""
    imgs = list(img) if isinstance(img, (list, tuple)) else [img]
    box = _tissue_box(imgs[0], upx)
    if box is None:
        return None
    g = _bank_grid(bank)
    P = len(bank["planes"])
    ab = g["box"]
    sy_ = (ab[:, 1] - ab[:, 0] + 1) / max(box[1] - box[0] + 1, 1)
    sx_ = (ab[:, 3] - ab[:, 2] + 1) / max(box[3] - box[2] + 1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        usable = g["valid"] & (sx_ / sy_ > 0.6) & (sx_ / sy_ < 1.6)
    scores = np.full(P, -1.0)
    if not usable.any():
        return scores, {}, box
    sl = (slice(box[0], box[1] + 1), slice(box[2], box[3] + 1))
    M, B, n = g["M"], g["B"], g["n"]
    total = np.zeros(P)
    for im in imgs:
        v = _to_grid(im[sl]).ravel()
        v = v - np.float32(v.mean())                            # centered: the sums keep their digits
        sa, saa, sab = M @ v, M @ (v * v), B @ v
        mean = sa / n
        sd = np.sqrt(np.maximum(saa / n - mean * mean, 0.0))
        total += (sab / n) / ((sd + 1e-6) * (g["sd"] + 1e-6))
    sc = total / len(imgs)
    if shape:
        t = (_to_grid((np.asarray(imgs[0][sl]) > 0).astype(np.float32)) > 0.5).ravel().astype(np.float32)
        inter = M @ t
        sc = sc + inter / np.maximum(n + t.sum() - inter, 1.0)
    scores[usable] = sc[usable]
    fits = {int(j): (float(sx_[j]), float(sy_[j]), box, tuple(int(x) for x in ab[j])) for j in np.flatnonzero(usable)}
    return scores, fits, box


def find_orientation(img: np.ndarray, upx: float, bank: dict) -> dict:
    """How a section lies on the slide: the clockwise turn (degrees, 0-360) that stands it upright - dorsal side
    up, or for a horizontal section its front - and, for a sagittal section, whose two faces are not mirror
    images, whether it lies face down (the turn first, then the mirror). A coronal or horizontal section's
    left-right mirror axis gives the angle, to a fraction of a degree, and matching the atlas which end is
    up; a sagittal one is matched at every angle, both faces. `margin`: how much better the choice matched
    than the next best."""
    cands, sym = _orientation_candidates(img[0] if isinstance(img, (list, tuple)) else img, upx, bank)

    def score(deg, mir):
        return _orientation_score(img, upx, bank, deg, mir)
    results = sorted(((score(x, m), x, m) for x, m in cands), reverse=True)
    best, deg, mir = results[0]
    if bank["plane"] == "sagittal":                                 # finer, around the best
        for step in (5.0, 2.0):
            trial = [(score(deg + k * step, mir), deg + k * step) for k in (-2, -1, 1, 2)]
            top = max(trial)
            if top[0] > best:
                best, deg = top
    second = results[1][0] if len(results) > 1 else -1.0
    return {"angle": float(deg % 360.0), "mirrored": bool(mir), "score": best, "margin": best - second,
            "symmetry": sym}


def _orientation_candidates(img: np.ndarray, upx: float, bank: dict) -> tuple:
    """The ways a section might stand upright, [(clockwise turn, mirrored)], and how symmetric it is: for a
    coronal or horizontal section its best two mirror axes, each either way up; for a sagittal one every 15
    degrees, both faces."""
    if bank["plane"] in ("coronal", "horizontal"):
        axes = symmetry_angles(img)
        return [(x, False) for a, _v in axes for x in (a, (a + 180.0) % 360.0)], axes[0][1]
    return [(float(x), m) for x in range(0, 360, 15) for m in (False, True)], 0.0


def _orientation_score(imgs, upx: float, bank: dict, deg: float, mir: bool) -> float:
    """How well a section (an image, or its channels' images) turned by `deg` (and then mirrored) matches its
    best atlas plane, outline included."""
    ims = [rotate_image(im, deg) for im in (imgs if isinstance(imgs, (list, tuple)) else [imgs])]
    if mir:
        ims = [im[:, ::-1] for im in ims]
    m = _match_planes(ims, upx, bank, shape=True)
    return float(np.max(m[0])) if m is not None else -1.0


def release_mapped(slides) -> None:
    """Let go of the stitched images' pages this process has read (Windows: VirtualUnlock on each mapped file,
    which takes unlocked pages out of the working set). They stay in the system's file cache - read again, they
    come back from memory - but count as available again: a 4-slide series read through its maps held ~6 GB of
    a 12 GB PC as this process's own, and the 3-D rebuild then refused for want of memory (2026-10-12)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes                                           # noqa: PLC0415
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        seen = set()
        for slide in slides:
            slide = getattr(slide, "source", slide)
            for m in getattr(slide, "maps", {}).values():
                if not isinstance(m, np.memmap) or id(m) in seen or m.nbytes == 0:
                    continue
                seen.add(id(m))
                k32.VirtualUnlock(ctypes.c_void_p(int(m.ctypes.data)), ctypes.c_size_t(int(m.nbytes)))
    except Exception as exc:                                    # noqa: BLE001
        log.debug("atlas: could not let go of mapped pages: %s", exc)


def _release_items(items) -> None:
    release_mapped({id(getattr(it.slide, "source", it.slide)): getattr(it.slide, "source", it.slide)
                    for it in items}.values())


# ------------------------------------------------------------------- a section's own arrays, kept

# Arrays computed from a section's pixels alone - not from where it is placed - are kept (in this process, and in
# the slide's atlas_cache/ folder) so that the slides prepared during a scan (fathomscan.atlasprep) need not be
# read again afterwards: the face-down step's section images (_section_stack) and the 3-D rebuild's shrunk ones
# (_section_mean). Kept by what they depend on - the files, how the slide is turned, the section's box, pieces and
# frame, the parameters, and this module - and the same to the last bit either way (np.save keeps the dtype).
_KEPT: dict = {}                       # key -> {name: array}, this process's own (KEPT_MAX_BYTES at most)
_KEPT_LOCK = threading.Lock()
KEPT_MAX_BYTES = 600_000_000
# The 3-D rebuild's shrunk sections (_section_mean: block means of the file's pixels) are kept by this, not by this
# module's own file: keyed by the module, every code update threw every series' kept sections away, and the next
# Explore in 3D read each slide's stitched files across again (a series reopened: 12.6 s against 2.3 s, 29 Oct 2026).
# Raise it whenever _section_mean, Slide.crop_mean or _block_mean would give other values.
KEPT_MEAN_VERSION = 1


def _kept_key(slide, section, what: dict) -> tuple:
    import hashlib                                              # noqa: PLC0415
    base = getattr(slide, "source", slide)
    sec = real_section(section)
    stamps = {}
    for ch in what["channels"]:
        try:
            st = Path(base.paths[ch]).stat()
            stamps[ch] = [Path(base.paths[ch]).name, st.st_size, st.st_mtime_ns]
            if getattr(base, "unmix_of", lambda _c: None)(ch):
                stamps[ch].append(base.unmix_of(ch))
        except (OSError, KeyError):
            stamps[ch] = None
    try:
        me = Path(__file__).stat()
        mine = [me.st_size, me.st_mtime_ns] if what["kind"] != "mean" else ["mean", KEPT_MEAN_VERSION]
    except OSError:
        mine = None
    d = {"stamps": stamps, "turn": int(base.turn), "um_per_px": float(base.um_per_px),
         "box": [int(v) for v in sec.box], "pieces": [p.to_dict() for p in (sec.pieces or [])],
         "frame": [int(v) for v in (sec.frame or [])], "what": what, "module": mine}
    key = hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:20]
    folder = Path(base.paths[what["channels"][0]]).parent / DEPTH_CACHE
    return f"{what['kind']}_{key}", folder


def _kept_get(slide, section, what: dict) -> Optional[dict]:
    key, folder = _kept_key(slide, section, what)
    with _KEPT_LOCK:
        got = _KEPT.get(key)
    if got is not None:
        return got
    f = folder / f"{key}.npz"
    if not f.exists():
        return None
    try:
        with np.load(f) as z:
            got = {k: z[k] for k in z.files}
    except Exception as exc:                                    # noqa: BLE001
        log.debug("atlas: a kept array could not be read (%s): %s", f.name, exc)
        return None
    _kept_remember(key, got)
    return got


def _kept_put(slide, section, what: dict, arrays: dict, disk: bool = True) -> None:
    key, folder = _kept_key(slide, section, what)
    _kept_remember(key, arrays)
    if not disk:
        return
    try:
        folder.mkdir(exist_ok=True)
        tmp = folder / f"{key}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, folder / f"{key}.npz")
    except OSError as exc:
        log.debug("atlas: an array not kept on disk: %s", exc)


def _kept_remember(key: str, arrays: dict) -> None:
    size = sum(int(getattr(a, "nbytes", 0)) for a in arrays.values())
    with _KEPT_LOCK:
        _KEPT[key] = arrays
        total = sum(sum(int(getattr(a, "nbytes", 0)) for a in v.values()) for v in _KEPT.values())
        while total > KEPT_MAX_BYTES and len(_KEPT) > 1:      # the oldest first
            old = next(iter(_KEPT))
            if old == key:
                break
            total -= sum(int(getattr(a, "nbytes", 0)) for a in _KEPT.pop(old).values())
    del size


def _section_mean(slide, section, channel: str, f: int) -> np.ndarray:
    """slide.crop_mean over the section's box at full resolution, f x f blocks averaged - as reconstruct shrinks
    a section to its voxels - kept (see _KEPT)."""
    what = {"kind": "mean", "channels": [channel], "f": int(f)}
    got = _kept_get(slide, section, what)
    if got is not None:
        return got["img"]
    r0, c0, r1, c1 = section.box
    img = slide.crop_mean(channel, r0, r1, c0, c1, 1, f)
    _kept_put(slide, section, what, {"img": img})
    return img


def face_images(slide, section, channels: Sequence[str], um: Optional[float] = None) -> tuple:
    """What the face-down step sees of a section before it is placed: its tissue at `um` (the first channel's
    cutout) and each channel's structure there (_contrast) - (tissue, {channel: image}, um per px), or (None,
    None, um per px) with too little tissue. Kept (see _KEPT): fathomscan.atlasprep takes them during the scan."""
    um = FACE_UM if um is None else um
    what = {"kind": "faces", "channels": list(channels), "um": float(um)}
    got = _kept_get(slide, section, what)
    if got is not None:
        if not bool(got["ok"]):
            return None, None, float(got["upx"])
        return got["keep"], {ch: got[f"n{k}"] for k, ch in enumerate(channels)}, float(got["upx"])
    imgs, upx = _section_stack(slide, section, list(channels), um)
    keep = imgs[0] > 0
    if keep.sum() < 200:
        _kept_put(slide, section, what, {"ok": np.bool_(False), "upx": np.float64(upx)})
        return None, None, upx
    norm = {ch: _contrast(im, keep, upx) for ch, im in zip(channels, imgs)}
    _kept_put(slide, section, what, {"ok": np.bool_(True), "upx": np.float64(upx), "keep": keep,
                                     **{f"n{k}": norm[ch] for k, ch in enumerate(channels)}})
    return keep, norm, upx


def _section_stack(slide: Slide, section: Section, channels: Sequence[str], um_per_px: float,
                   sub: int = 3) -> tuple:
    """A section's images in `channels` at about `um_per_px` (block means of every `sub`-th pixel), with all
    but its tissue - the first channel's cutout (section_cutout) - set to 0: ([images], um per pixel). Kept (see
    _KEPT)."""
    what = {"kind": "stack", "channels": list(channels), "um": float(um_per_px), "sub": int(sub)}
    got = _kept_get(slide, section, what)
    if got is not None:
        return [got[f"i{k}"] for k in range(len(channels))], float(got["upx"])
    out, upx = _section_stack_now(slide, section, channels, um_per_px, sub)
    _kept_put(slide, section, what, {**{f"i{k}": im for k, im in enumerate(out)}, "upx": np.float64(upx)})
    return out, upx


def _section_stack_now(slide: Slide, section: Section, channels: Sequence[str], um_per_px: float,
                       sub: int = 3) -> tuple:
    raw, upx = [], None
    for ch in channels:
        img, upx = section_image(slide, section, ch, um_per_px, margin_um=0.0, average=True, sub=sub)
        raw.append(img)
    first = _drop_apart(slide, section, channels[0], raw[0], upx)
    if first is not raw[0]:
        gone = (first == 0) & (raw[0] != 0)
        raw = [first] + [np.where(gone, np.float32(0.0), im).astype(im.dtype) for im in raw[1:]]
    keep = _cutout_mask(raw[0], upx, _frame_glass(slide, channels[0]))
    if keep is None:
        return raw, upx
    return [np.where(keep, im, 0.0).astype(np.float32) for im in raw], upx


REGISTER_UM = 60.0                # the pixels neighboring sections are registered on


def _contrast(img: np.ndarray, keep: np.ndarray, upx: float) -> np.ndarray:
    """A section image as JupiterScope's across-session registration sees one (normalize_image), within its
    tissue: blurred a little, clipped to its 1-99.5 % range, less its local mean over its local spread (some
    250 um around) - its structure, however bright its stain; 0 outside the tissue."""
    a = ndimage.gaussian_filter(np.asarray(img, np.float32), 0.75)
    if keep.sum() < 50:
        return np.zeros(a.shape, np.float32)
    lo, hi = np.percentile(a[keep], (1.0, 99.5))
    a = np.clip((a - lo) / max(float(hi - lo), 1e-8), 0.0, 1.0)
    sigma = 250.0 / upx
    w = keep.astype(np.float32)
    ws = np.maximum(ndimage.gaussian_filter(w, sigma), 1e-3)
    mean = ndimage.gaussian_filter(a * w, sigma) / ws
    var = ndimage.gaussian_filter((a - mean) ** 2 * w, sigma) / ws
    return np.where(keep, (a - mean) / np.sqrt(var + 0.01), 0.0).astype(np.float32)


def _rigid_fit(a: np.ndarray, ak: np.ndarray, b: np.ndarray, bk: np.ndarray, turn_deg: float,
               scale: float, refine: bool = True) -> tuple:
    """Image b registered onto image a (both _contrast()ed; ak, bk their tissue) by a turn and a shift, at a fixed
    scale (b's pixels per a's), the way JupiterScope registers sessions: Gauss-Newton on their difference over
    the tissue both have, coarse to fine on a pyramid of the two (halved, twice), from b turned `turn_deg`
    clockwise relative to a with its tissue on a's (not refined: the start as it is). Returns (the correlation
    over the shared tissue at the fit, -2 if they barely overlap; the turn, degrees clockwise; where in b each
    pixel of a then falls, (rows, columns))."""
    h, w = a.shape
    cax, cay, cbx, cby = w / 2.0, h / 2.0, b.shape[1] / 2.0, b.shape[0] / 2.0

    def centre(k):
        ys, xs = np.nonzero(k)
        return xs.mean() - k.shape[1] / 2.0, ys.mean() - k.shape[0] / 2.0

    def where(th, tx, ty):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x0, y0 = xx - cax, yy - cay
        c, si = math.cos(th), math.sin(th)
        # float32, as the warm-up compiled rigid_overlap for: so they are with the installer's numpy and scipy, but
        # newer ones gave float64 here and the first fit compiled it again (17 Dec 2026, the tests on Linux and macOS)
        return ((scale * (si * x0 + c * y0) + cby + ty).astype(np.float32, copy=False),
                (scale * (c * x0 - si * y0) + cbx + tx).astype(np.float32, copy=False))
    if ak.sum() < 50 or bk.sum() < 50:
        return -2.0, float(turn_deg), None
    kern = _kernels()
    (ax, ay), (bx, by) = centre(ak), centre(bk)
    th = math.radians(turn_deg)
    c, si = math.cos(th), math.sin(th)
    tx, ty = bx - scale * (c * ax - si * ay), by - scale * (si * ax + c * ay)   # b's tissue center on a's
    if refine:
        levels = [(a, ak, b, bk)]
        while len(levels) < 3 and min(levels[-1][0].shape + levels[-1][2].shape) >= 48:
            la, lak, lb, lbk = levels[-1]
            levels.append((_block_mean(la, 2), _block_mean(lak.astype(np.float32), 2) > 0.5,
                           _block_mean(lb, 2), _block_mean(lbk.astype(np.float32), 2) > 0.5))
        for lev in range(len(levels) - 1, -1, -1):              # coarsest first
            f = 2 ** lev
            la, lak, lb, lbk = levels[lev]
            if lev:
                la, lb = ndimage.gaussian_filter(la, 1.0), ndimage.gaussian_filter(lb, 1.0)
            gx, gy = ndimage.sobel(lb, 1) / 8.0, ndimage.sobel(lb, 0) / 8.0
            ys, xs = np.nonzero(lak)
            qx = (f * xs + (f - 1) / 2.0 - cax).astype(np.float64)     # a's tissue, in full-size pixels
            qy = (f * ys + (f - 1) / 2.0 - cay).astype(np.float64)
            av = la[ys, xs]
            lbkf = lbk.astype(np.float32)
            least = max(30, 200 // (f * f))
            fast = kern is not None and all(x.dtype == np.float32 for x in (lb, gx, gy, av))
            if fast:                                            # the samples compiled, the sums numpy's
                lb_, gx_, gy_ = (np.ascontiguousarray(x) for x in (lb, gx, gy))
                e_buf, J_buf = np.empty(len(qx), np.float32), np.empty((len(qx), 3))
            for _ in range(10 if lev else 8):
                c, si = math.cos(th), math.sin(th)
                if fast:
                    n_ = kern.rigid_samples(lb_, gx_, gy_, lbkf, qx, qy, av, scale, c, si, cbx, cby, tx, ty, f,
                                            e_buf, J_buf)
                    if n_ < least:
                        return -2.0, math.degrees(th), None
                    e, J = e_buf[:n_].copy(), J_buf[:n_].copy()
                else:
                    px = scale * (c * qx - si * qy) + cbx + tx
                    py = scale * (si * qx + c * qy) + cby + ty
                    at = [(py - (f - 1) / 2.0) / f, (px - (f - 1) / 2.0) / f]
                    m = ndimage.map_coordinates(lbkf, at, order=0, cval=0.0) > 0.5
                    if m.sum() < least:
                        return -2.0, math.degrees(th), None
                    at = [at[0][m], at[1][m]]
                    e = ndimage.map_coordinates(lb, at, order=1, cval=0.0) - av[m]
                    vx = ndimage.map_coordinates(gx, at, order=1, cval=0.0) / f
                    vy = ndimage.map_coordinates(gy, at, order=1, cval=0.0) / f
                    J = np.stack([vx * scale * (-si * qx[m] - c * qy[m]) + vy * scale * (c * qx[m] - si * qy[m]),
                                  vx, vy], 1)
                H = J.T @ J
                try:
                    step = -np.linalg.solve(H + 1e-6 * np.trace(H) * np.eye(3), J.T @ e)
                except np.linalg.LinAlgError:
                    break
                th += float(np.clip(step[0], -0.05, 0.05))
                tx += float(np.clip(step[1], -3.0 * f, 3.0 * f))
                ty += float(np.clip(step[2], -3.0 * f, 3.0 * f))
                if abs(step[0]) < 1e-4 and abs(step[1]) < 0.01 * f and abs(step[2]) < 0.01 * f:
                    break
    at = where(th, tx, ty)
    if kern is not None and a.dtype == np.float32 and b.dtype == np.float32:
        a_vals, b_vals = np.empty(a.size, np.float32), np.empty(a.size, np.float32)
        n_ = kern.rigid_overlap(np.ascontiguousarray(a), np.ascontiguousarray(ak), np.ascontiguousarray(b),
                                bk.astype(np.float32), at[0], at[1], a_vals, b_vals)
        if n_ < 200:
            return -2.0, math.degrees(th), None
        r = np.corrcoef(a_vals[:n_].copy(), b_vals[:n_].copy())[0, 1]
        return (float(r) if np.isfinite(r) else -2.0), math.degrees(th), at
    m = ak & (ndimage.map_coordinates(bk.astype(np.float32), at, order=0, cval=0.0) > 0.5)
    if m.sum() < 200:
        return -2.0, math.degrees(th), None
    r = np.corrcoef(a[m], ndimage.map_coordinates(b, [at[0][m], at[1][m]], order=1, cval=0.0))[0, 1]
    return (float(r) if np.isfinite(r) else -2.0), math.degrees(th), at


def _stood(a0: float, m0: bool, q: float, m: bool) -> tuple:
    """The turn and mirror that stand a section up when its frame (it turned by a0, then mirrored with m0) is
    turned by q and then mirrored with m - a mirror reverses the turns after it."""
    return ((a0 + q) % 360.0, bool(m)) if not m0 else ((a0 - q) % 360.0, not m)


def orient_items(items: list, channel: str, atlas: "Atlas", plane: str = "coronal", progress=None,
                 channels: Optional[Sequence[str]] = None) -> dict:
    """How each enabled section of a series lies on the slide: {number: (the clockwise turn that stands it
    upright, whether it is then mirrored)}.

    The series is made to agree the way JupiterScope registers imaging sessions: each section, in `channel`
    alone, is registered onto those one and two places along it (its structure, _contrast; a turn and a shift,
    _rigid_fit) from each quarter turn - for a sagittal series mirrored too - and how well each start fits
    says how the two stand relative to each other. A coronal or horizontal section starts from its mirror
    axis stood upright (symmetry_angles: precise, but which end is up, and for an oval section which axis,
    left open), a sagittal one from its best atlas match. Which way up the series stands as a whole is the
    atlas's to say: how well each section, stood up, matches its best atlas plane, in `channels` too (by
    default all the slide's). Both are weighed together, the best total (dynamic programming along the
    section numbers), the registrations twice the atlas. A coronal or horizontal section's face is left as
    it is (detect_face_down)."""
    use = sorted((it for it in items if it.section.enabled), key=lambda it: it.number)
    if not use:
        return {}
    bank = _plane_bank(atlas, plane, 200.0)
    sag = plane == "sagittal"
    states = [(q, m) for m in ((False, True) if sag else (False,)) for q in (0.0, 90.0, 180.0, 270.0)]
    frames, unary, base = [], [], []
    n = len(use)

    def frame_of(it):
        chans = list(dict.fromkeys([channel, *[c for c in (channels or it.slide.channels)
                                               if c in it.slide.channels]]))
        imgs, upx = _section_stack(it.slide, it.section, chans, ORIENT_UM)
        if sag:
            o = find_orientation(imgs, upx, bank)
            a0, m0 = o["angle"], o["mirrored"]
        else:
            a0, m0 = symmetry_angles(imgs[0])[0][0], False
        scores = [_orientation_score(imgs, upx, bank, *_stood(a0, m0, q, m)) for q, m in states]
        f = max(1, int(round(REGISTER_UM / upx)))
        small = _block_mean(imgs[0], f) if f > 1 else imgs[0]
        keep = small > 0.5 * (float(np.median(small[small > 0])) if np.any(small > 0) else 1.0)
        frame = rotate_image(_contrast(small, keep, upx * f), a0)
        fk = rotate_image(keep.astype(np.float32), a0) > 0.5
        if m0:
            frame, fk = frame[:, ::-1], fk[:, ::-1]
        return (a0, m0), scores, (np.ascontiguousarray(frame), np.ascontiguousarray(fk))

    def fit_pair(ij):
        """how well j registers onto i for each relative turn (and mirror) of their frames"""
        i, j = ij
        (fa, ka), (fb, kb) = frames[i], frames[j]
        scale = math.sqrt(max(kb.sum(), 1) / max(ka.sum(), 1))
        moving = {flip: ((np.ascontiguousarray(fb[:, ::-1]), np.ascontiguousarray(kb[:, ::-1])) if flip
                         else (fb, kb)) for flip in ((False, True) if sag else (False,))}
        starts = [(flip, d) for flip in moving for d in (0.0, 90.0, 180.0, 270.0)]
        rough = {st: _rigid_fit(fa, ka, *moving[st[0]], st[1], scale, refine=False)[0] for st in starts}
        for st in sorted(starts, key=lambda st: -rough[st])[:3 if sag else 2]:   # the most promising, refined
            rough[st] = max(rough[st], _rigid_fit(fa, ka, *moving[st[0]], st[1], scale)[0])
        return {(i, j, flip, d): r for (flip, d), r in rough.items()}
    _bank_grid(bank)
    fits = {}
    with _pool("orient") as pool:                              # sections side by side, then pairs of them
        for k, (b_, scores, fr) in enumerate(pool.map(frame_of, use)):
            base.append(b_)
            unary.append(scores)
            frames.append(fr)
            if progress:
                progress(k + 1, 2 * n)
        pairs = [(i, j) for i in range(n) for j in (i + 1, i + 2) if j < n]
        got = iter(pool.map(fit_pair, pairs))
        for i in range(n):
            for j in (i + 1, i + 2):
                if j < n:
                    fits.update(next(got))
            if progress:
                progress(n + i + 1, 2 * n)

    def pair(i, j, si, sj):
        (qi, mi), (qj, mj) = states[si], states[sj]
        flip = mi != mj
        d = ((qi + qj) if flip else (qi - qj)) % 360.0
        return 2.0 * max(fits[(i, j, flip, d)], -1.0)
    K = range(len(states))
    if n == 1:
        choice = [int(np.argmax(unary[0]))]
    else:
        value = {(x, y): unary[0][x] + unary[1][y] + pair(0, 1, x, y) for x in K for y in K}
        backs = []
        for i in range(2, n):
            new, back = {}, {}
            for y in K:
                for z in K:
                    v, x = max((value[(x, y)] + 0.5 * pair(i - 2, i, x, z), x) for x in K)
                    new[(y, z)] = v + unary[i][z] + pair(i - 1, i, y, z)
                    back[(y, z)] = x
            value = new
            backs.append(back)
        y, z = max(value, key=lambda key: value[key])
        choice = [y, z]
        for back in reversed(backs):
            choice.insert(0, back[(choice[0], choice[1])])
    return {it.number: _stood(*base[i], *states[choice[i]]) for i, it in enumerate(use)}


def _isotonic(y: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """The non-decreasing sequence closest to y (least squares, weights w): pool adjacent violators."""
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wts[-2] += wts[-1]
            cnt[-2] += cnt[-1]
            vals[-2] = v
            vals.pop(), wts.pop(), cnt.pop()
    return np.repeat(vals, cnt)


SMOOTH_REACH = 3                  # sections either side a section's place along the series is smoothed over
MIN_STEP = 0.5                    # each section at least this fraction of the spacing beyond the one before


def follow_direction(items: list, direction: int, spacing_um: float = 0.0, outlier_um: float = 400.0) -> int:
    """Make the placed sections' positions along the series' axis follow their numbers in a known direction (+1:
    the numbers rise the way the axis does - for a coronal series, section 1 at the front; -1: the other way),
    whatever a few misplaced sections say: a line through the positions against the numbers, its slope the
    median of the pairwise slopes that run the right way (or `spacing_um` per number, if given); a section
    further than max(4 robust standard deviations, `outlier_um`) from it is left out; each section then goes to
    the line plus its neighbors' smoothed offsets from it, made monotonic and every step at least MIN_STEP of
    the spacing - each section moved along the axis to its own place. Turns, tilts and the
    rest of each placement are kept. Returns how many sections were moved more than a micrometer."""
    placed = sorted((it for it in items if it.section.enabled and it.section.placement is not None),
                    key=lambda it: it.number)
    if len(placed) < 2 or direction not in (1, -1):
        return 0
    k = normal_axis(placed[0].section.placement.plane)
    nums = np.array([it.number for it in placed], float)
    z = np.array([it.section.placement.centre[k] for it in placed])
    if spacing_um > 0:
        slope = direction * float(spacing_um)
    else:
        i, j = np.triu_indices(len(nums), 1)
        s = (z[j] - z[i]) / (nums[j] - nums[i])
        s = s[np.sign(s) == direction]
        slope = float(np.median(s)) if s.size else 0.0
    icpt = float(np.median(z - slope * nums))
    line = icpt + slope * nums
    resid = z - line
    mad = 1.4826 * float(np.median(np.abs(resid)))
    off = np.abs(resid) > max(4.0 * mad, outlier_um)
    # Sections are cut evenly, so a section's place follows from its neighbors': the line, plus the inliers'
    # offsets from it smoothed over SMOOTH_REACH sections either side (a running median - a slide cut a little
    # thinner, a lost section, are followed; one section's own error is not), every step forward at least
    # MIN_STEP of the line's (monotonic least squares alone piles neighbors onto one place).
    r = np.where(off, np.nan, resid)
    smooth = np.array([np.nanmedian(r[max(0, i - SMOOTH_REACH):i + SMOOTH_REACH + 1])
                       if np.isfinite(r[max(0, i - SMOOTH_REACH):i + SMOOTH_REACH + 1]).any() else 0.0
                       for i in range(len(r))])
    target = direction * _isotonic(direction * (line + smooth))
    if slope:
        step = MIN_STEP * abs(slope) * np.diff(nums)
        t = direction * target
        for i in range(1, len(t)):                              # each at least a little beyond the one before
            t[i] = max(t[i], t[i - 1] + step[i - 1])
        target = direction * (t - (t.mean() - direction * target.mean()))
    moved = 0
    attr = ("ap_um", "dv_um", "ml_um")[k]
    for it, t in zip(placed, target):
        pl = it.section.placement
        if abs(pl.centre[k] - t) > 1.0:
            setattr(pl, attr, float(t))
            moved += 1
    return moved


@dataclass
class DepthFlag:
    """A section DEPTH read far (> 0.5 mm) from the line the rest of its series lies on - mounted out of order, a
    piece that came off another section, or a misreading: worth a look. It stays on the line unless the line
    contradicts its anatomy (an olfactory bulb the line puts where the atlas has little bulb); either way the
    other reading is kept, to switch to."""
    item: Item
    own_ap_um: float              # where its own reading puts it (AP at the brain's center line, um)
    kept_own: bool                # placed at its own reading (the line's is the alternative); else on the line
    alternative: Placement


# Sections DEPTH reads at once, each through one shared network session of DEPTH_THREADS threads (0: the cores
# shared out). On the microscope PC (6 cores, 12 threads), 2 x 6 read a section in 0.23 s against 0.39 s one at a
# time on 4 threads, and the readings are bit-identical whatever the threads (onnxruntime's CPU kernels). With each
# section's cut-out taken alongside, 4 x 3 did better again (16 Oct 2026, run B3's 47 sections: 17.1 s against
# 20.5-23.2; its last slide's 8: 3.2 s against 3.8; the readings bit-identical).
DEPTH_SESSIONS = 4
DEPTH_THREADS = 0
# Processes for DEPTH's per-section fits (its outline fit): 1 here, 0 = automatic (4 on 8+ CPU threads, 2 on 4+). The
# application sets 0 (gui.main); a script that sets it must start with `if __name__ == "__main__":`, as every script
# that starts processes on Windows must (each process imports the script again).
DEPTH_WORKERS = 1


def _compact_reading(r: dict) -> dict:
    """A DEPTH reading as kept: its copy of the section image (for the outline fit) as uint16 when its values are
    16-bit ones - half the memory and disk, the same to a count."""
    raw6 = r.get("raw6") if isinstance(r, dict) else None
    if isinstance(raw6, np.ndarray) and raw6.dtype != np.uint16 and raw6.size and             float(raw6.min()) >= 0.0 and float(raw6.max()) <= 65535.0:
        r = dict(r)
        r["raw6"] = np.round(raw6).astype(np.uint16)
    return r
DEPTH_CACHE = "atlas_cache"            # a slide's folder: the readings of its sections, kept for later placements
_DEPTH_READINGS: dict = {}             # key -> (reading, um per px), this process's own


def _depth_device() -> str:
    """Where DEPTH's networks run here: "cuda" (an NVIDIA GPU, asked for with DEPTH_DEVICE=cuda or auto and usable)
    or "cpu"."""
    try:
        from depth_registration import device as dev            # noqa: PLC0415
        from depth_registration import place                    # noqa: PLC0415
        return dev.resolve(place.DEVICE)
    except Exception:                                           # noqa: BLE001 - an older DEPTH, or a card that will not start
        return "cpu"


def _depth_steps(D) -> Optional[dict]:
    """DEPTH's two steps: read one section (read_image) and place a series from readings (place_readings) - so a
    section's reading can be made once and kept. None for a DEPTH without them: place_images is then used whole."""
    if not (callable(getattr(D, "read_image", None)) and callable(getattr(D, "place_readings", None))):
        return None
    return {"read": D.read_image, "place": D.place_readings,
            "version": (str(getattr(D, "__version__", "")), str(getattr(D, "MODEL_VERSION", "")))}


def depth_reading_key(it: Item, channel: str) -> str:
    """What a section's DEPTH reading depends on: the slide's file for `channel` (its name, size and time), how
    the slide is turned, the section's box (and its pieces and frame), the pixels it is cut out at, and DEPTH's
    version and network."""
    import hashlib                                              # noqa: PLC0415
    import depth_registration as D                              # noqa: PLC0415, N812
    slide = getattr(it.slide, "source", it.slide)               # a section made of pieces: its own slide
    sec = real_section(it.section)
    path = Path(slide.paths[channel])
    try:
        st, me = path.stat(), Path(__file__).stat()           # and this module: the cutout is its code
        stamp = (st.st_size, st.st_mtime_ns, me.st_size, me.st_mtime_ns)
    except OSError:
        stamp = (0, 0, 0, 0)
    what = {"file": path.name, "stamp": stamp, "turn": int(slide.turn), "um_per_px": float(slide.um_per_px),
            "box": [int(v) for v in sec.box], "pieces": [p.to_dict() for p in (sec.pieces or [])],
            "frame": [int(v) for v in (sec.frame or [])], "channel": str(channel), "um": DEPTH_UM,
            "depth": [str(getattr(D, "__version__", "")), str(getattr(D, "MODEL_VERSION", ""))]}
    if getattr(slide, "unmix_of", lambda _c: None)(channel):
        what["unmix"] = slide.unmix_of(channel)
    if _depth_device() == "cuda":                               # a GPU's reading differs slightly from the CPU's: its
        what["device"] = "cuda"                                 # own key (the CPU's keys as they were)
    return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:20]


def _found_key(slide: "Slide", channel: str, pieces: bool, overview_px: int) -> str:
    """What finding a slide's sections depends on: its file for `channel`, how it is turned, the overview they are
    found on, whether pieces are put together, how they are numbered (by columns only, so that what was kept before
    there was a choice still holds) - and this module (the finding is its code)."""
    import hashlib                                              # noqa: PLC0415
    path = Path(slide.paths[channel])
    try:
        st, me = path.stat(), Path(__file__).stat()
        stamp = (st.st_size, st.st_mtime_ns, me.st_size, me.st_mtime_ns)
    except OSError:
        stamp = (0, 0, 0, 0)
    what = {"file": path.name, "stamp": stamp, "turn": int(slide.turn), "channel": str(channel),
            "pieces": bool(pieces), "overview_px": int(overview_px), "um_per_px": float(slide.um_per_px)}
    if getattr(slide, "unmix_of", lambda _c: None)(channel):
        what["unmix"] = slide.unmix_of(channel)
    if order_by() == "columns":                                 # numbered by columns: found again if that changes
        what["order"] = "columns"
    return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:20]


def kept_sections(slide: "Slide", channel: str, pieces: bool, overview_px: int) -> Optional[list]:
    """A slide's sections as found before (keep_sections; fathomscan.atlasprep during the scan), if nothing they
    depend on has changed - else None."""
    f = Path(slide.paths[channel]).parent / DEPTH_CACHE / f"sections_{_found_key(slide, channel, pieces, overview_px)}.json"
    try:
        return [Section.from_dict(d) for d in json.loads(f.read_text())["sections"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def keep_sections(slide: "Slide", channel: str, pieces: bool, overview_px: int, sections: list) -> None:
    f = Path(slide.paths[channel]).parent / DEPTH_CACHE / f"sections_{_found_key(slide, channel, pieces, overview_px)}.json"
    try:
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"sections": [s.to_dict() for s in sections]}))
    except OSError as exc:
        log.debug("atlas: sections not kept: %s", exc)


def kept_turn(slide: "Slide", overview_px: int) -> Optional[int]:
    """The turn upright_turn found for this slide before (keep_turn), if its file has not changed."""
    f = Path(slide.paths[slide.channels[0]]).parent / DEPTH_CACHE / "upright.json"
    try:
        d = json.loads(f.read_text())
        was = slide.turn
        slide.turn = 0
        try:
            key = _found_key(slide, slide.channels[0], False, overview_px)
        finally:
            slide.turn = was
        return int(d["turn"]) if d.get("key") == key else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def keep_turn(slide: "Slide", overview_px: int, turn: int) -> None:
    f = Path(slide.paths[slide.channels[0]]).parent / DEPTH_CACHE / "upright.json"
    was = slide.turn
    slide.turn = 0
    try:
        key = _found_key(slide, slide.channels[0], False, overview_px)
    finally:
        slide.turn = was
    try:
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"key": key, "turn": int(turn)}))
    except OSError as exc:
        log.debug("atlas: upright turn not kept: %s", exc)


def _depth_cache_file(it: Item, channel: str, key: str) -> Path:
    slide = getattr(it.slide, "source", it.slide)
    return Path(slide.paths[channel]).parent / DEPTH_CACHE / f"depth_{key}.pkl"


def depth_readings(items: list, channel: str, progress=None, total: int = 0, keep: bool = True) -> list:
    """Each item's DEPTH reading and the pixel size it was read at, in order: from this process's own store, else
    from the slide folder's (written by an earlier placement, or during the scan by fathomscan.atlasprep), else
    read now - DEPTH_SESSIONS at a time - and kept in both (`keep`)."""
    import pickle                                               # noqa: PLC0415
    import depth_registration as D                              # noqa: PLC0415, N812
    steps = _depth_steps(D)
    if steps is None:
        raise RuntimeError("this DEPTH cannot read sections one at a time")
    workers = max(1, int(DEPTH_SESSIONS))
    if _depth_device() == "cuda":                               # the network is on the card: the threads share it, and
        workers = max(workers, min(8, os.cpu_count() or 1))     # each is the cut-out and masks of one section (58
    threads = DEPTH_THREADS or max(1, (os.cpu_count() or 2) // workers)   # sections: 2.5 s in 4 threads, 2.0 s in 8)
    done = [0]
    lock = threading.Lock()

    def one(it):
        key = depth_reading_key(it, channel)
        got = _DEPTH_READINGS.get(key)
        f = _depth_cache_file(it, channel, key)
        if got is None and f.exists():
            try:
                with open(f, "rb") as fh:
                    got = pickle.load(fh)
            except Exception as exc:                            # noqa: BLE001
                log.warning("atlas: a kept DEPTH reading could not be read (%s): %s", f.name, exc)
                got = None
        if got is None:
            img, upx = section_cutout(it.slide, it.section, channel, DEPTH_UM)
            got = (_compact_reading(steps["read"](img, upx, True, threads)), upx)
            if keep:
                try:
                    f.parent.mkdir(exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    with open(tmp, "wb") as fh:
                        pickle.dump(got, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, f)
                except OSError as exc:
                    log.debug("atlas: DEPTH reading not kept on disk: %s", exc)
        if keep:
            _DEPTH_READINGS[key] = got
        with lock:
            done[0] += 1
            if progress:
                progress(done[0], total or len(items))
        return got
    from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415
    with ThreadPoolExecutor(workers, thread_name_prefix="depth-read") as pool:
        got = list(pool.map(one, items))
    _release_items(items)
    return got


def load_depth_readings(items: list, channel: str) -> int:
    """The DEPTH readings kept for these items in their slides' folders (fathomscan.atlasprep's, an earlier
    placement's) read into this process's store now - none read with DEPTH - so that depth_readings finds them
    there. How many were loaded."""
    import pickle                                               # noqa: PLC0415
    n = 0
    for it in items:
        try:
            key = depth_reading_key(it, channel)
            if key in _DEPTH_READINGS:
                continue
            f = _depth_cache_file(it, channel, key)
            if not f.exists():
                continue
            with open(f, "rb") as fh:
                got = pickle.load(fh)
        except Exception as exc:                                # noqa: BLE001 - depth_readings reads it then
            log.debug("atlas: a kept DEPTH reading not loaded ahead: %s", exc)
            continue
        _DEPTH_READINGS[key] = got
        n += 1
    return n


SPREAD_MIN_SHARE = 0.1            # DEPTH's pieces with less of a section's tissue than this are not set apart
REPOSE_UM = 200.0                 # pieces DEPTH reads this far (um) from the section's one placement are set afresh
DEPTH_MIDLINE_UM = 5700.0         # DEPTH's atlas (CCFv3): the midline's left-right position


def moved_piece(p: Piece, R: np.ndarray, t: np.ndarray) -> Piece:
    """The piece set into its frame afresh: every frame point q (x, y) it showed is now at R q + t (R a turn, or a
    turn and a mirror)."""
    m = p.matrix() @ np.linalg.inv(R)
    at = t + R @ np.array([p.at[1], p.at[0]])
    mirror = bool(np.linalg.det(m) < 0)
    mm = m @ np.diag([-1.0, 1.0]) if mirror else m
    turn = math.degrees(math.atan2(mm[0, 1], mm[0, 0])) % 360.0
    return Piece(tuple(p.box), turn, mirror, (float(at[1]), float(at[0])), p.used, p.area_mm2, p.cut, p.own)


def _qn_affine(anchoring, width: float, height: float) -> np.ndarray:
    """A QuickNII anchoring as the 3 x 3 map [x, y, 1] (image pixels) -> QuickNII voxels."""
    a = np.asarray(anchoring, float)
    return np.vstack([a[3:6] / width, a[6:9] / height, a[0:3]])


def _depth_piece_points(entry: dict) -> dict:
    """The image pixels (x, y) of each of DEPTH's pieces of a section - its tissue cells - from its placement's
    debug output: {piece: (N, 2)}."""
    dbg = entry["_debug"]
    M = np.asarray(dbg["M"], float)                             # image px -> DEPTH's canvas px
    lab = np.asarray(dbg["piece_cells"])
    ys, xs = np.nonzero(lab >= 0)
    cell = 512.0 / lab.shape[0]                                 # DEPTH's canvas: 512 px, a cell every 4
    P = np.linalg.solve(M, np.vstack([(xs + 0.5) * cell, (ys + 0.5) * cell, np.ones(len(xs))]))[:2].T
    which = lab[ys, xs]
    return {int(j): P[which == j] for j in np.unique(which)}


def depth_piece_spread(entry: dict) -> float:
    """How far apart (um; median over the pieces' tissue) a section's one placement and DEPTH's reading of each of
    its pieces put the pieces: small when the pieces sit in their frame as they lay in the brain."""
    if "_debug" not in entry or len(entry.get("pieces", [])) < 2:
        return 0.0
    W = _qn_affine(entry["anchoring"], entry["width"], entry["height"])
    d = []
    for j, P in _depth_piece_points(entry).items():
        X = np.column_stack([P, np.ones(len(P))])
        A_ = _qn_affine(entry["pieces"][j]["anchoring"], entry["width"], entry["height"])
        d.append(np.linalg.norm(X @ W - X @ A_, axis=1) * QUICKNII_UM)
    return float(np.median(np.concatenate(d))) if d else 0.0


def depth_stretch(entry: dict) -> float:
    """How stretched (long / short axis, 1 = even) a section's one placement is: an intact section reads about
    1.0-1.3 : 1 (cutting compresses it along one axis)."""
    a = np.asarray(entry["anchoring"], float)
    su, sv = np.linalg.norm(a[3:6]) / float(entry["width"]), np.linalg.norm(a[6:9]) / float(entry["height"])
    return float(max(su, sv) / max(min(su, sv), 1e-9))


def _separating_line(a: np.ndarray, b: np.ndarray, max_wrong: float = 0.1) -> Optional[tuple]:
    """The straight line that best parts two sets of points (rows, columns): (row, column, normal row, normal
    column), `a` on the normal's side - Fisher's direction, then the threshold along it that puts fewest points
    on the wrong side. None if more than `max_wrong` of them still are (no straight cut parts them)."""
    ma, mb = a.mean(0), b.mean(0)
    sw = np.cov(a.T) * (len(a) - 1) + np.cov(b.T) * (len(b) - 1)
    try:
        w = np.linalg.solve(sw + 1e-6 * np.trace(sw) * np.eye(2), ma - mb)
    except np.linalg.LinAlgError:
        w = ma - mb
    if not np.any(w):
        return None
    n = w / np.linalg.norm(w)
    pa, pb = a @ n, b @ n
    ts = np.sort(np.concatenate([pa, pb]))
    ts = (ts[:-1] + ts[1:]) / 2.0
    wrong = (np.searchsorted(np.sort(pa), ts)                    # a below the threshold
             + len(pb) - np.searchsorted(np.sort(pb), ts))       # b at or above it
    k = int(np.argmin(wrong))
    if wrong[k] > max_wrong * (len(a) + len(b)):
        return None
    mid = (ma + mb) / 2.0
    c = mid + (ts[k] - mid @ n) * n
    return (float(c[0]), float(c[1]), float(n[0]), float(n[1]))


def split_touching_pieces(it: Item, entry: dict, min_share: float = 0.8) -> Optional[tuple]:
    """Where DEPTH read two of its pieces in one of FathomScan's - touching pieces found as one, or a section of
    one piece read as two - that piece made two, cut apart along the straight line that best parts DEPTH's two
    (_separating_line; each keeps its side, Piece.cut). The frame and what it shows stay as they were, so DEPTH's
    reading still holds, and repose_pieces_from_depth can then set the two as DEPTH read them (2026-10-14: such a
    section was drawn with one placement over both pieces, the other's outlines off). Changes the section's
    pieces and frame (and the item's view) and returns what they were; None if no piece holds two of DEPTH's."""
    if "_debug" not in entry or len(entry.get("pieces", [])) < 2:
        return None
    sec = real_section(it.section)
    view = it.slide
    pieced = isinstance(view, PiecedSlide)
    if pieced:
        H, W_ = sec.frame
        pieces = [Piece.from_dict(p.to_dict()) for p in sec.pieces]
        source = view.source
    else:
        r0, c0, r1, c1 = sec.box
        H, W_ = r1 - r0, c1 - c0
        pieces = [Piece(tuple(sec.box), at=(H / 2.0, W_ / 2.0), area_mm2=sec.area_mm2)]
        source = view
    kx, ky = W_ / float(entry["width"]), H / float(entry["height"])
    pts = _depth_piece_points(entry)
    by: dict = {}                                               # FathomScan's piece -> DEPTH's pieces in it
    for j, P in pts.items():
        fr, fc = P[:, 1] * ky, P[:, 0] * kx
        k = view.piece_index(fr, fc) if pieced else np.where((fr >= 0) & (fr < H) & (fc >= 0) & (fc < W_), 0, -1)
        vals = k[k >= 0]
        if len(vals) < 0.5 * len(P):
            continue
        kk = int(np.bincount(vals).argmax())
        if np.mean(vals == kk) >= min_share:
            by.setdefault(kk, []).append(j)
    new = list(pieces)
    trial = view if pieced else PiecedSlide(source, Section(sec.number, tuple(sec.box), sec.area_mm2, pieces=pieces,
                                                            frame=(int(H), int(W_))))
    for kk, js in by.items():
        p = pieces[kk]
        if len(js) < 2 or p.cut is not None or p.own is not None:
            continue
        a, b = (np.column_stack(p.to_source(pts[j][:, 1] * ky, pts[j][:, 0] * kx))
                for j in sorted(js, key=lambda j: -len(pts[j]))[:2])
        if _separating_line(a, b) is None:                       # DEPTH's two not parted as two pieces lie
            continue
        keep, step = trial._outline(kk)
        own_a = _share_tissue(keep, [a, b], p.box, step)
        if own_a is None:
            continue
        ma, mb = own_a == 0, own_a == 1
        share = float(ma.sum()) / max(float(ma.sum() + mb.sum()), 1.0)
        new[kk] = Piece(p.box, p.turn_deg, p.mirror, p.at, p.used, p.area_mm2 * share, None, pack_own(ma))
        new.append(Piece(p.box, p.turn_deg, p.mirror, p.at, p.used, p.area_mm2 * (1 - share), None, pack_own(mb)))
    if len(new) == len(pieces):
        return None
    old = ([Piece.from_dict(q.to_dict()) for q in sec.pieces], tuple(sec.frame))
    sec.pieces, sec.frame = new, (int(H), int(W_))
    it.slide, it.section = section_view(source, sec)
    return old


def _share_tissue(keep: np.ndarray, groups: list, box: tuple, step: int) -> Optional[np.ndarray]:
    """A piece's tissue (`keep`, its box on the outline grid every `step` px) shared out among `groups` of slide
    points (rows, columns) - DEPTH's pieces' cells: each tissue cell to the group whose points lie nearest, then
    each group's bits not joined (8-connected) to its body given to the group whose body they join. (h, w) int: the
    group of each tissue cell, -1 off the tissue; None if a group is left with no tissue."""
    r0, c0 = box[0], box[1]
    h, w = keep.shape
    dist = np.full((len(groups), h, w), np.inf)
    for g, P in enumerate(groups):
        i = np.clip(((P[:, 0] - r0) // step).astype(np.int64), 0, h - 1)
        j = np.clip(((P[:, 1] - c0) // step).astype(np.int64), 0, w - 1)
        seed = np.ones((h, w), bool)
        seed[i, j] = False
        dist[g] = ndimage.distance_transform_edt(seed)
    lab = np.where(keep, np.argmin(dist, axis=0), -1)
    eight = np.ones((3, 3), bool)
    for _round in range(2):                                     # bits cut off from their own group's body
        bodies = []
        for g in range(len(groups)):
            cc, n = ndimage.label(lab == g, eight)
            if not n:
                return None
            bodies.append(cc == 1 + int(np.argmax(np.bincount(cc.ravel())[1:])))
        for g in range(len(groups)):
            cc, n = ndimage.label(lab == g, eight)
            for c in range(1, n + 1):
                bit = cc == c
                if (bit & bodies[g]).any():
                    continue
                ring = ndimage.binary_dilation(bit, eight) & ~bit
                touch = [int((ring & bodies[o]).sum()) if o != g else 0 for o in range(len(groups))]
                if max(touch) > 0:
                    lab[bit] = int(np.argmax(touch))
    if any(not (lab == g).any() for g in range(len(groups))):
        return None
    return lab


ISLAND_GAP_UM = 60.0              # tissue of a piece closer than this together is one island of it
ISLAND_MIN_MM2 = 0.02             # islands smaller than this are specks, left with no piece of their own
ISLAND_KEEP = 0.98                # islands set apart only if the frame still shows this share of the tissue
# Parts of a section lying apart on the slide that its piece's outline joins through the haze between them (a
# frontal section's two cortex caps and two bulbs, 29 Oct brain AP 2.6 mm: one outline, the haze bridges 0.1-0.3 mm
# wide; carried as two rigid halves, each cap with its bulb, and fitted so - packed into the atlas's outline, 2 Dec
# 2026): its bright cores - tissue brighter than CORE_LEVELS x the slide's tissue level - when they fall apart, each
# CORE_MIN_MM2 or more and together CORE_HOLD of the tissue (an intact section's dimmer parts - white matter, a
# ventricle's wall - leave cores holding a third of it, 29 Oct and 25 Nov brains), the outline shared out between them
# (each pixel the nearest core's). The level with the most cores so; the lowest of those. Only CORE_PARTS cores or
# more - caps and bulbs: two alone are a section's two bulbs (set each by its own atlas bulb in the outline fit,
# _snap_halves) or a flap beside its section, which split so moved off their outlines (29 Oct brain, AP 1.3 mm and
# 9 mm).
CORE_LEVELS = (1.0, 1.25, 1.5)
CORE_MIN_MM2 = 0.5
CORE_HOLD = 0.85
CORE_PARTS = 3


FLAP_MIN_MM2 = 2.0                # _flap_masks: a piece torn off the rest at least this much tissue ...
FLAP_DEPTH_UM = 500.0             # ... along a crack at least this deep from where it opens ...
FLAP_CUT_UM = 2500.0              # ... and from its tip to the other crack's (or the surface) at most this far ...
FLAP_JOINT_UM = 600.0             # ... still joined to the rest along at least this much of it (not by a strand)


def _steps_from(mask: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Each cell of `mask`'s fewest 8-connected steps within it from any of `sources` (int32; -1 where none
    reaches) - what dilating a ring at a time counts, by one shortest-path call (2.6 of a snap's 27 s that way)."""
    from scipy.sparse import coo_matrix                         # noqa: PLC0415
    from scipy.sparse.csgraph import dijkstra                   # noqa: PLC0415
    h, w = mask.shape
    out = np.full((h, w), -1, np.int32)
    br, bc = np.nonzero(mask)
    if not len(br):
        return out
    idx = np.full((h, w), -1, np.int64)
    idx[br, bc] = np.arange(len(br))
    rows, cols = [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = br + dr, bc + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        ok[ok] &= mask[r2[ok], c2[ok]]
        rows += [idx[br[ok], bc[ok]], idx[r2[ok], c2[ok]]]
        cols += [idx[r2[ok], c2[ok]], idx[br[ok], bc[ok]]]
    n = len(br)
    src = idx[sources & mask]
    if not len(src):
        return out
    r_ = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    G = coo_matrix((np.ones(len(r_)), (r_, np.concatenate(cols) if cols else r_)), shape=(n, n)).tocsr()
    d = dijkstra(G, unweighted=True, indices=src, min_only=True)
    ok = np.isfinite(d)
    out[br[ok], bc[ok]] = d[ok].astype(np.int32)
    return out


def _ridge_cut(img: np.ndarray, tissue: np.ndarray, tip: tuple, to: np.ndarray,
               glass_ok: np.ndarray) -> Optional[tuple]:
    """Where a piece of tissue still meets the rest with no glass between: the faint bright line along which they
    meet - from cell `tip` (rows, columns) to any cell of `to`, the cheapest way through the tissue (and the cracks,
    `glass_ok`), a cell the cheaper the more it lies on a thin bright line across which the image curves down
    sharply. A speck of dust (brighter than any tissue) neither draws the way nor keeps it off. (rows, columns) of
    the way, or None. 2026-10-17, one section: the right cortex's boundary, drawn by hand, runs from the midline
    crack's tip past a dust ball's left edge to the lower crack's far end along such a line - neither the darkest
    way nor a straight one."""
    from scipy.sparse import coo_matrix                         # noqa: PLC0415
    from scipy.sparse.csgraph import dijkstra                   # noqa: PLC0415
    h, w = tissue.shape
    if not tissue.any() or not to.any():
        return None
    x = np.clip(np.asarray(img, np.float32) / max(float(np.median(img[tissue])), 1e-6), 0.0, 3.0)
    dust = ndimage.binary_dilation(img > np.percentile(img[tissue], 99.5), iterations=3)
    x[dust] = 1.0
    # the Hessian's lesser eigenvalue: strongly negative across a thin bright line
    rr = ndimage.gaussian_filter(x, 1.0, order=(2, 0))
    cc = ndimage.gaussian_filter(x, 1.0, order=(0, 2))
    rc = ndimage.gaussian_filter(x, 1.0, order=(1, 1))
    ridge = np.maximum(-((rr + cc) / 2.0 - np.sqrt(((rr - cc) / 2.0) ** 2 + rc ** 2)), 0.0)
    ridge[dust] = 0.0
    ridge /= max(float(np.percentile(ridge[tissue], 99)), 1e-9)
    cost = 1.0 / (1.0 + 20.0 * np.clip(ridge, 0.0, 2.0) ** 2)
    cost[glass_ok] = 0.05
    cost[dust] = 1.0
    ok_ = tissue | glass_ok
    idx = np.full((h, w), -1, np.int64)
    br, bc = np.nonzero(ok_)
    idx[br, bc] = np.arange(len(br))
    rows, cols, vals = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = br + dr, bc + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        ok[ok] &= ok_[r2[ok], c2[ok]]
        i1, i2 = idx[br[ok], bc[ok]], idx[r2[ok], c2[ok]]
        wgt = 0.5 * (cost[br[ok], bc[ok]] + cost[r2[ok], c2[ok]]) * math.hypot(dr, dc)
        rows += [i1, i2]
        cols += [i2, i1]
        vals += [wgt, wgt]
    n = len(br)
    G = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    ia = idx[int(tip[0]), int(tip[1])]
    if ia < 0:
        return None
    dist, pred = dijkstra(G, indices=int(ia), return_predecessors=True)
    tr_, tc_ = np.nonzero(to & ok_)
    targets = idx[tr_, tc_]
    if not len(targets) or not np.isfinite(dist[targets]).any():
        return None
    ib = int(targets[int(np.argmin(dist[targets]))])
    path = [ib]
    while path[-1] != ia:
        path.append(int(pred[path[-1]]))
    path = np.asarray(path[::-1])
    keep = tissue[br[path], bc[path]]                           # the way's cells in tissue: the cut
    return (br[path][keep], bc[path][keep]) if keep.any() else None


def _hull_mask(mask: np.ndarray) -> Optional[np.ndarray]:
    """A mask's convex hull, filled (its outline's hull drawn as a polygon: many times faster than testing every
    cell against a triangulation); None for a degenerate mask."""
    from scipy.spatial import ConvexHull                        # noqa: PLC0415
    from PIL import Image, ImageDraw                            # noqa: PLC0415
    h, w = mask.shape
    br_, bc_ = np.nonzero(mask & ~ndimage.binary_erosion(mask))
    if len(br_) < 3:
        return None
    try:
        hv = ConvexHull(np.column_stack([bc_, br_]).astype(float)).vertices
    except Exception:                                           # noqa: BLE001 - points in a line
        return None
    im = Image.new("1", (w, h), 0)
    ImageDraw.Draw(im).polygon([(float(bc_[i]), float(br_[i])) for i in hv], fill=1, outline=1)
    return np.asarray(im, bool)


def _flap_masks(tissue: np.ndarray, px_um: float, img: Optional[np.ndarray] = None,
                islands: bool = False, small_islands: bool = False,
                holes: Optional[np.ndarray] = None) -> Optional[tuple]:
    """A piece of tissue torn partly off the rest, on a tissue mask (and its image): the crack - glass inside the
    tissue's outer bounds, open to the outside - followed to its tip, and the tissue cut from there to another crack
    reaching in towards it, along the line where the two still meet (_ridge_cut, given the image; else straight),
    or straight to the nearest glass outside; (the rest, the piece, the cracks, the middle of the cut) as masks,
    the piece not the largest - or None. The largest cracks tried in turn (FLAP_CRACKS). `islands` (a section of one
    piece): a piece lying apart from the rest, or held on by a strand, is one too - a flap torn off and laid beside
    the section in its box, curved round it so that no straight line parts them (split_islands). `small_islands` (a
    section of pieces, its flap joined beside it): such a piece too, if under FLAP_ISLAND_SHARE of the largest - not
    one of two halves. `holes`: glass the tissue mask filled in (it closes over ventricles) - a crack closed at both
    ends, the cortex beyond it still joined above and below, is one too (_flap_from_hole)."""
    h, w = tissue.shape
    tr, tc = np.nonzero(tissue)
    if len(tr) < 100:
        return None
    if islands or small_islands:
        lab_t, n_t = ndimage.label(tissue)
        if n_t >= 2:
            sz = ndimage.sum(tissue, lab_t, np.arange(1, n_t + 1)) * (px_um / 1000.0) ** 2
            o = np.argsort(-sz)
            if sz[o[1]] >= FLAP_MIN_MM2 and (islands or sz[o[1]] <= FLAP_ISLAND_SHARE * sz[o[0]]):
                F = lab_t == o[1] + 1
                ys_, xs_ = np.nonzero(F)
                return ~F & tissue, F, np.zeros_like(tissue), (float(ys_.mean()), float(xs_.mean()))
    for k in range(FLAP_CRACKS):
        got = _flap_from_crack(tissue, px_um, img, k, islands)
        if got is not None:
            return got
    if holes is not None and holes.any():
        return _flap_from_hole(tissue, holes, px_um)
    return None


FLAP_HOLE_MM2 = 0.1               # _flap_from_hole: a crack closed at both ends, at least this much glass ...
FLAP_HOLE_DEPTH_UM = 1500.0       # ... lying no deeper than this under the surface, on the median (cortex is ~1 mm; a
                                  # ventricle deeper: 30 Oct 2026, slide 3 #1's crack 1.1 mm, 4 mm long)


def _flap_from_hole(tissue: np.ndarray, holes: np.ndarray, px_um: float) -> Optional[tuple]:
    """_flap_masks from a crack closed at both ends: of the glass the tissue mask filled in, a piece long (FLAP_DEPTH_UM
    end to end) and near the surface (FLAP_HOLE_DEPTH_UM), cut open from each of its ends straight to the nearest
    glass outside (FLAP_CUT_UM at most): the tissue beyond it the piece, the crack itself glass - or None."""
    pad = np.pad(~tissue, 1, constant_values=True)
    lab_g, _n = ndimage.label(pad)
    outside = np.isin(lab_g, np.unique(np.concatenate([lab_g[0], lab_g[-1], lab_g[:, 0], lab_g[:, -1]])))[1:-1, 1:-1]
    orr, occ = np.nonzero(outside)
    if not len(orr):
        return None
    depth = ndimage.distance_transform_edt(tissue) * px_um
    lab_h, n_h = ndimage.label(holes)
    if not n_h:
        return None
    sizes = ndimage.sum(holes, lab_h, np.arange(1, n_h + 1)) * (px_um / 1000.0) ** 2
    for k in np.argsort(-sizes)[:3]:
        if sizes[k] < FLAP_HOLE_MM2:
            break
        C = lab_h == k + 1
        hr, hc = np.nonzero(C)
        if float(np.median(depth[C])) > FLAP_HOLE_DEPTH_UM:
            continue                                            # deep inside: a ventricle
        cr, cc = hr.mean(), hc.mean()
        a = int(np.argmax((hr - cr) ** 2 + (hc - cc) ** 2))     # its two ends: the farthest from its middle, and
        b = int(np.argmax((hr - hr[a]) ** 2 + (hc - hc[a]) ** 2))   # the farthest from that
        if math.hypot(hr[a] - hr[b], hc[a] - hc[b]) * px_um < FLAP_DEPTH_UM:
            continue                                            # a hole, not a crack
        cut = np.zeros_like(tissue)
        ok = True
        for e in (a, b):
            j = int(np.argmin((orr - hr[e]) ** 2 + (occ - hc[e]) ** 2))
            n_line = int(max(abs(orr[j] - hr[e]), abs(occ[j] - hc[e]))) + 1
            if n_line * px_um > FLAP_CUT_UM:
                ok = False
                break
            cut[np.rint(np.linspace(hr[e], orr[j], n_line)).astype(int),
                np.rint(np.linspace(hc[e], occ[j], n_line)).astype(int)] = True
        if not ok:
            continue
        cut = ndimage.binary_dilation(cut, iterations=1)
        open_ = tissue & ~C
        pieces, n_p = ndimage.label(open_ & ~cut)
        if n_p < 2:
            continue
        areas = ndimage.sum(open_, pieces, np.arange(1, n_p + 1)) * (px_um / 1000.0) ** 2
        order = _joined_order(tissue, pieces, np.argsort(-areas))
        if order is None or areas[order[1]] < FLAP_MIN_MM2:
            continue
        F = ndimage.binary_dilation(pieces == order[1] + 1, iterations=1) & open_ & ~(pieces == order[0] + 1)
        return ~F & open_, F, C, (float(hr.mean()), float(hc.mean()))
    return None


FLAP_CRACKS = 3                   # _flap_masks: the largest this many cracks tried, one after another
FLAP_ISLAND_SHARE = 0.4           # ... and in a section of pieces, an island under this x the largest is a flap (two
                                  # halves are alike in size; slide 3 #3's cortex flap, joined beside it: 0.19)


def _joined_order(tissue: np.ndarray, pieces: np.ndarray, order: np.ndarray) -> Optional[np.ndarray]:
    """Of the pieces a cut makes (`pieces` labels, `order` largest first), the largest and then those still joined
    to its tissue before the cut - the piece a crack tears off is one of them, not an island lying apart beside the
    section already (29 Oct brain, AP 9.7 mm: a cerebellar piece beside the brainstem taken for the one the crack on
    the other side tore off, the crack then refused as 'apart already'); None if no other is."""
    joined, _nj = ndimage.label(tissue)
    own = np.unique(joined[pieces == order[0] + 1])
    rest = [k for k in order[1:] if np.intersect1d(np.unique(joined[pieces == k + 1]), own).size]
    return np.r_[order[0], rest] if rest else None


def _flap_from_crack(tissue: np.ndarray, px_um: float, img: Optional[np.ndarray], which: int,
                     islands: bool) -> Optional[tuple]:
    """_flap_masks from the `which`th largest crack (0: the largest)."""
    h, w = tissue.shape
    pad = np.pad(~tissue, 1, constant_values=True)
    lab_g, _n = ndimage.label(pad)
    outside = np.isin(lab_g, np.unique(np.concatenate([lab_g[0], lab_g[-1], lab_g[:, 0], lab_g[:, -1]])))[1:-1, 1:-1]
    within = _hull_mask(tissue)
    if within is None:
        return None
    crack = ~tissue & within & outside
    lab_c, n_c = ndimage.label(crack)
    if not n_c:
        return None
    sizes = ndimage.sum(crack, lab_c, np.arange(1, n_c + 1))

    def tip_of(comp):
        """A crack's tip (its cell furthest in from its mouth) and its depth in steps."""
        mouth = comp & ndimage.binary_dilation(~within)
        if not mouth.any():
            return None, 0
        rs_, cs_ = np.nonzero(comp)                             # in the crack's own box
        r0_, r1_, c0_, c1_ = rs_.min(), rs_.max() + 1, cs_.min(), cs_.max() + 1
        cb, front = comp[r0_:r1_, c0_:c1_], mouth[r0_:r1_, c0_:c1_]
        dist = _steps_from(cb, front)                           # 8-connected steps from the mouth (-1: not reached)
        t_ = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return (int(t_[0] + r0_), int(t_[1] + c0_)), int(dist[t_])
    order_c = np.argsort(-sizes)
    if which >= len(order_c):
        return None
    C = lab_c == int(order_c[which]) + 1
    tip, depth = tip_of(C)
    if tip is None or depth * px_um < FLAP_DEPTH_UM:
        return None                                             # a notch, not a crack
    # the piece's other side: another crack reaching in towards this one's tip (a cortex torn away along its whole
    # length - from the midline over the hippocampus, and in from below - joined to the rest only between the two
    # tips: 2026-10-17, an outline drawn by hand); else the surface nearest the tip
    end, other = None, None
    for k in [k for k in order_c[:6] if k != order_c[which]]:
        comp = lab_c == int(k) + 1
        t2, d2 = tip_of(comp)
        if t2 is None or d2 * px_um < 200.0:
            continue
        gap_ = math.hypot(t2[0] - tip[0], t2[1] - tip[1])
        if gap_ * px_um <= FLAP_CUT_UM and (end is None or gap_ < math.hypot(end[0] - tip[0], end[1] - tip[1])):
            end, other = t2, comp
    if end is None:
        ext = outside & ~within & ~ndimage.binary_dilation(C, iterations=2)   # the real outside, not the crack's
        er, ec = np.nonzero(ext)
        if not len(er):
            return None
        j = int(np.argmin((er - tip[0]) ** 2 + (ec - tip[1]) ** 2))
        end = (int(er[j]), int(ec[j]))
    else:
        C = C | other
    n_line = int(max(abs(end[0] - tip[0]), abs(end[1] - tip[1]))) + 1
    if n_line * px_um > FLAP_CUT_UM:
        return None
    lr = np.rint(np.linspace(tip[0], end[0], n_line)).astype(int)
    lc = np.rint(np.linspace(tip[1], end[1], n_line)).astype(int)
    if img is not None and other is not None:                   # between two cracks: along the line they meet at
        way = _ridge_cut(img, tissue, tip, other, C)
        if way is not None and len(way[0]) * px_um <= 2.0 * FLAP_CUT_UM:
            lr, lc = way
            n_line = len(lr)
    # the hinge: the middle of the neck the piece is still joined by
    hinge = (float(lr[n_line // 2]), float(lc[n_line // 2]))
    cut = np.zeros_like(tissue)
    cut[lr, lc] = True
    cut = ndimage.binary_dilation(cut, iterations=1)
    pieces, n_p = ndimage.label(tissue & ~cut)
    if n_p < 2:
        return None
    areas = ndimage.sum(tissue, pieces, np.arange(1, n_p + 1)) * (px_um / 1000.0) ** 2
    order = _joined_order(tissue, pieces, np.argsort(-areas))
    if order is None or areas[order[1]] < FLAP_MIN_MM2:
        return None
    F = pieces == order[1] + 1
    joined, _nj = ndimage.label(tissue)
    if not np.intersect1d(np.unique(joined[F]), np.unique(joined[pieces == order[0] + 1])).size:
        return None                                             # an island of its own, apart already: not torn off
    joint = (pieces == order[1] + 1) & ndimage.binary_dilation(pieces == order[0] + 1, iterations=5)   # across the cut
    if np.count_nonzero(joint.any(1)) + np.count_nonzero(joint.any(0)) < 1.0 * FLAP_JOINT_UM / px_um and not islands:
        return None                                             # held on by a strand only: pieces lying apart
    F = ndimage.binary_dilation(F, iterations=1) & tissue & ~(pieces == order[0] + 1)   # the cut's own cells back
    return ~F & tissue, F, C, hinge




def _bright_cores(img: np.ndarray, keep: np.ndarray, level: Optional[float], px_um: float) -> list:
    """A piece's outline (keep, on img's grid) shared out between its bright cores (CORE_LEVELS): [mask, ...] - two
    or more - or [] where the tissue does not fall apart so."""
    if not level or not keep.any():
        return []
    sm = ndimage.gaussian_filter(np.asarray(img, np.float64), max(1.0, 20.0 / px_um))
    tissue = float(((sm > level) & keep).sum())
    if not tissue:
        return []
    best = None
    for f in CORE_LEVELS:
        m = ndimage.binary_opening(sm > f * level, iterations=1) & keep
        lab, n = ndimage.label(m)
        if n < 2:
            continue
        sz = ndimage.sum(m, lab, np.arange(1, n + 1))
        big = np.flatnonzero(sz * (px_um / 1000.0) ** 2 >= CORE_MIN_MM2) + 1
        if len(big) < CORE_PARTS or float(sz[big - 1].sum()) < CORE_HOLD * tissue:
            continue
        if best is None or len(big) > len(best[1]):
            best = (lab, big)
    if best is None:
        return []
    lab, big = best
    _d, (ri, ci) = ndimage.distance_transform_edt(~np.isin(lab, big), return_indices=True)
    near = lab[ri, ci]
    return [keep & (near == j) for j in big]


def split_islands(it: Item) -> Optional[tuple]:
    """Each separate island of tissue (FIT_MIN_MM2 or more) of one of a section's pieces - or of a section of one
    piece - made a piece of its own, parted from that piece's other islands by the straight lines that best part
    them (_separating_line, each island keeping its side of each: Piece.cut), so that fit_pieces_to_atlas can set
    each where the brain is: a section's box, or one of its halves, holds a cortex cap and a bulb apart on the slide
    (2026-10-16, lab 8: four islands in two pieces, a bulb carried between the hemispheres with its cap). The frame
    shows the same tissue. Changes the section's pieces (and frame and the item's view) and returns what they were;
    None if no piece holds two islands that straight lines part."""
    sec = real_section(it.section)
    view = it.slide
    if isinstance(view, PiecedSlide):
        H, W_ = sec.frame
        pieces = [Piece.from_dict(p.to_dict()) for p in sec.pieces]
        source = view.source
    else:
        r0, c0, r1, c1 = sec.box
        H, W_ = r1 - r0, c1 - c0
        pieces = [Piece(tuple(sec.box), at=(H / 2.0, W_ / 2.0), area_mm2=sec.area_mm2)]
        source = view
    trial = PiecedSlide(source, Section(sec.number, tuple(sec.box), sec.area_mm2, pieces=pieces,
                                        frame=(int(H), int(W_))))
    new, split = [], False
    for k, p in enumerate(pieces):
        if not p.used:
            new.append(p)
            continue
        keep, step = trial._outline(k)
        px_um = source.um_per_px * step
        lab, n = ndimage.label(_closing(keep, max(1, int(round(ISLAND_GAP_UM / px_um)))))
        parts = [(lab == j) & keep for j in range(1, n + 1)]
        if sum(int(q.sum()) * (px_um / 1000.0) ** 2 >= FIT_MIN_MM2 for q in parts) < 2:
            # one island as the outline has it: its bright cores, if it falls apart so (CORE_LEVELS)
            r0, c0, r1, c1 = p.box
            img = source.crop(source.channels[0], r0, r1, c0, c1, step)
            h_, w_ = min(img.shape[0], keep.shape[0]), min(img.shape[1], keep.shape[1])
            k_ = np.zeros(keep.shape, bool)
            k_[:h_, :w_] = keep[:h_, :w_]
            im_ = np.zeros(keep.shape, np.float64)
            im_[:h_, :w_] = img[:h_, :w_]
            parts = _bright_cores(im_, k_, slide_tissue_level(source, source.channels[0]), px_um) or parts
        islands = []
        for q in parts:
            ys, xs = np.nonzero(q)
            if len(ys) * (px_um / 1000.0) ** 2 >= ISLAND_MIN_MM2:      # specks left out
                islands.append(np.column_stack([p.box[0] + (ys + 0.5) * step, p.box[1] + (xs + 0.5) * step]))
        big = sum(len(P) * (px_um / 1000.0) ** 2 >= FIT_MIN_MM2 for P in islands)
        if len(islands) < 2 or big < 2:
            new.append(p)
            continue
        rng = np.random.default_rng(0)
        few = [P if len(P) <= 3000 else P[rng.choice(len(P), 3000, replace=False)] for P in islands]
        made = []
        # islands set apart where straight lines part them, as before 8 Dec 2026 - but each piece the island's own
        # cells (and the tissue between, specks too, to the nearest island), not the lines' sides
        parted = all(_separating_line(few[i], few[j], max_wrong=0.02) is not None
                     for i in range(len(islands)) for j in range(len(islands)) if j != i)
        lab = _share_tissue(keep, islands, p.box, step) if parted else None
        if lab is not None:
            tot = float((lab >= 0).sum())
            for i in range(len(islands)):
                mi = lab == i
                made.append(Piece(p.box, p.turn_deg, p.mirror, p.at, p.used, p.area_mm2 * float(mi.sum()) / tot,
                                  p.cut, pack_own(mi)))
        if len(made) == len(islands):
            new += made
            split = True
        else:
            new.append(p)
    if not split:
        return None
    # the frame must show the tissue it showed (a straight line can leave part of an island on no side's piece)
    after = PiecedSlide(source, Section(sec.number, tuple(sec.box), sec.area_mm2, pieces=new, frame=(int(H), int(W_))))
    drawn_before = _frame_cover(trial, FIT_UM)[0].any(0).sum()
    drawn_after = _frame_cover(after, FIT_UM)[0].any(0).sum()
    if drawn_after < ISLAND_KEEP * drawn_before:
        log.debug("atlas: section %d's islands not set apart: %d of %d cells of tissue left", sec.number,
                  drawn_after, drawn_before)
        return None
    old = ([Piece.from_dict(q.to_dict()) for q in sec.pieces], tuple(sec.frame) if sec.frame is not None else None)
    sec.pieces, sec.frame = new, (int(H), int(W_))
    it.slide, it.section = section_view(source, sec)
    return old


def repose_pieces_from_depth(it: Item, entry: dict, min_share: float = 0.8) -> Optional[tuple]:
    """Set a section's pieces into its frame as DEPTH read them in the brain: the largest stays; each other piece
    is turned, moved and (if it lies the other way up) mirrored onto where DEPTH's reading of it puts it in the
    largest one's plane - a hemisphere or bulb read on the same side as the largest is its mirror image, so the
    other side's. Changes the section's pieces and frame (and the item's view) and returns (what they were, the
    frame's shift: a point at (row, column) in the old frame is at (row - shift row, column - shift column) in the
    new one), or None if nothing could be matched (DEPTH saw the pieces as one, or a piece is not one of
    FathomScan's)."""
    sec = real_section(it.section)
    view = it.slide
    if not isinstance(view, PiecedSlide) or "_debug" not in entry or len(entry.get("pieces", [])) < 2:
        return None
    H, W_ = sec.frame
    kx, ky = W_ / float(entry["width"]), H / float(entry["height"])
    pts = _depth_piece_points(entry)
    by_piece: dict = {}                                         # FathomScan's piece -> DEPTH's (the largest)
    for j, P in pts.items():
        k = view.piece_index(P[:, 1] * ky, P[:, 0] * kx)
        vals = k[k >= 0]
        if len(vals) < 0.5 * len(P):
            continue
        kk = int(np.bincount(vals).argmax())
        if np.mean(vals == kk) >= min_share and (kk not in by_piece or len(P) > len(pts[by_piece[kk]])):
            by_piece[kk] = j
    if len(by_piece) < 2:
        return None
    k0 = max(by_piece, key=lambda k: len(pts[by_piece[k]]))
    j0 = by_piece[k0]
    Ar = _qn_affine(entry["pieces"][j0]["anchoring"], entry["width"], entry["height"])
    back = np.linalg.pinv(Ar[:2])                               # QuickNII point -> the largest piece's image px
    side0 = entry["pieces"][j0].get("side")
    old = ([Piece.from_dict(p.to_dict()) for p in sec.pieces], tuple(sec.frame))
    new = [Piece.from_dict(p.to_dict()) for p in sec.pieces]
    moved = 0
    for k, j in by_piece.items():
        if k == k0:
            continue
        P = pts[j]
        X = np.column_stack([P, np.ones(len(P))]) @ _qn_affine(entry["pieces"][j]["anchoring"], entry["width"],
                                                                entry["height"])
        side = entry["pieces"][j].get("side")
        if side == side0 and side in ("left", "right") and not entry["pieces"][j].get("face_down"):
            # read face up on the largest one's side: its mirror (a piece DEPTH placed face down is already there)
            X[:, 0] = 2.0 * (QUICKNII_SHAPE[0] - DEPTH_MIDLINE_UM / QUICKNII_UM) - X[:, 0]
        P2 = (X - Ar[2]) @ back
        Q, Q2 = P * [kx, ky], P2 * [kx, ky]                     # frame px (x, y)
        cq, cq2 = Q.mean(0), Q2.mean(0)
        U, _s, Vt = np.linalg.svd((Q - cq).T @ (Q2 - cq2))
        R = (U @ Vt).T                                          # a turn, or a turn and a mirror
        t = cq2 - R @ cq
        resid = np.median(np.linalg.norm(Q @ R.T + t - Q2, axis=1)) * view.um_per_px
        if resid > 2.0 * REPOSE_UM:                             # DEPTH's reading of it is no rigid piece
            continue
        new[k] = moved_piece(new[k], R, t)
        moved += 1
    if not moved:
        return None
    new = _set_apart(view.source, sec, new, k0, view.um_per_px)
    at0 = new[k0].at
    new = _fit_frame(new)
    shift = (at0[0] - new[k0].at[0], at0[1] - new[k0].at[1])
    sec.pieces, sec.frame = new, _frame_size(new)
    it.slide, it.section = section_view(view.source, sec)
    return old, shift


OVERLAP_MAX = 0.1                 # pieces set from DEPTH overlapping more than this (of the smaller) are not kept
APART_UM = 2.0 * REPOSE_UM        # ... unless they come apart pushed at most this far (_set_apart: as far as a
                                  # piece may lie from its reading and still be DEPTH's, repose_pieces_from_depth) ...
APART_STEP_UM = 20.0              # ... this far at a time


def _set_apart(source, sec: "Section", pieces: list, fixed: int, um_per_px: float) -> list:
    """Pieces set where DEPTH read them, pushed apart where they overlap more than OVERLAP_MAX: each overlapping
    piece but `fixed` (the largest) moved straight away from the others' center, APART_STEP_UM at a time, at most
    APART_UM - DEPTH's reading of a piece's place is no closer than that, and pieces never overlap on a slide. As
    they were where that does not part them (frame_overlap still over OVERLAP_MAX: a piece read over another,
    misread). (Round 7, 28 Oct 2026: on a damaged series the series' one cutting plane leaves hemispheres read
    10-17 % over each other along their cut, and keeping them as they lay instead cost 400 um; a half misread
    across the midline lies over its other half far further.)"""
    import copy                                                 # noqa: PLC0415

    def look(ps):
        tmp = copy.copy(sec)
        tmp.pieces = _fit_frame([Piece.from_dict(q.to_dict()) for q in ps])
        tmp.frame = _frame_size(tmp.pieces)
        v = section_view(source, tmp)[0]
        H, W_ = tmp.frame
        st = max(1.0, 40.0 / v.um_per_px)
        rr, cc = np.meshgrid(np.arange(0.5 * st, H, st), np.arange(0.5 * st, W_, st), indexing="ij")
        cover = v.piece_cover(rr.ravel(), cc.ravel())
        n = cover.sum(0)
        return frame_overlap(v), [bool((cover[k] & (n > 1)).any()) for k in range(len(ps))]
    ov, over = look(pieces)
    if ov <= OVERLAP_MAX:
        return pieces
    step = APART_STEP_UM / um_per_px
    out = [Piece.from_dict(q.to_dict()) for q in pieces]
    for _ in range(int(round(APART_UM / APART_STEP_UM))):
        for k, q in enumerate(out):
            if k == fixed or not q.used or not over[k]:
                continue
            others = [r.at for j, r in enumerate(out) if j != k and r.used]
            d = np.asarray(q.at, float) - np.mean(others, axis=0)
            d = d / (np.linalg.norm(d) or 1.0)
            q.at = (q.at[0] + step * d[0], q.at[1] + step * d[1])
        ov, over = look(out)
        if ov <= OVERLAP_MAX:
            return out
    return pieces


def frame_overlap(view: "PiecedSlide", um: float = 40.0) -> float:
    """The largest share of any piece's tissue that another piece of the frame lies over (0 when none do)."""
    H, W_ = view.section.frame
    step = max(1.0, um / view.um_per_px)
    rr, cc = np.meshgrid(np.arange(0.5 * step, H, step), np.arange(0.5 * step, W_, step), indexing="ij")
    cover = view.piece_cover(rr.ravel(), cc.ravel())
    n = cover.sum(0)
    worst = 0.0
    for k in range(len(cover)):
        own = cover[k].sum()
        if own:
            worst = max(worst, float((cover[k] & (n > 1)).sum()) / own)
    return worst


FIT_ATLAS = "kim_ccfbulb_mouse_20um"   # the brain pieces are fitted to: the CCF's bulbs in front of the Kim labels
FIT_UM = 40.0                     # the grid a section's pieces are fitted to the atlas on
FIT_MIN_MM2 = 0.2                 # pieces smaller than this are not fitted on their own
FIT_TURN_DEG = 30.0               # a piece is turned this far either way, at most, from where it was set ...
FIT_KIND_TURN_DEG = 50.0          # ... a piece whose kind DEPTH read (_grid_kinds) this far
FIT_REACH_UM = 1500.0             # ... and moved this far
FIT_GAIN = 0.01                   # a piece moved only if it gains this share of its tissue on the brain
FIT_MEMO_BYTES = 48_000_000       # a piece's turns kept while it is fitted (_best_moves' memo), at most
FIT_TEXTURE = 0.5                 # the weight of a piece's structure matched to the atlas's reference image ...
FIT_TEXTURE_SEL = 0.1             # ... and of its correlation with it in choosing a section's arrangement
FIT_FINE_UM = 20.0                # ... then each piece finely: on this grid, within FIT_FINE_REACH_UM and FIT_FINE_TURN
FIT_FINE_REACH_UM = 300.0
FIT_FINE_TURN = np.arange(-3.0, 3.5, 1.0)
FIT_ONE_SIDE = 0.75               # a piece that one side of the brain takes this well (of the whole's) goes there
FIT_FINE_DEG = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])     # round the best coarse turn
FIT_SURE_UM = 600.0               # DEPTH's cells read surer than this (its own error) say what tissue they are
FIT_WRONG_KIND = -1.0             # a cell DEPTH read as olfactory set on brain that is not, or the other way: as off it
FIT_UNSURE_AGREE = 0.85           # a piece DEPTH did not read sure takes the kind this share of its unsure cells agree on
FIT_UNSURE_CELLS = 30             # ... from this many cells of its, at least
FIT_TURN_COST = 0.003             # each degree a piece is turned costs this share of its tissue (20 degrees: 6 %)
FIT_READ_TURN_COST = 0.01         # ... and this more for a piece DEPTH read whole (10 degrees: 10 %; in part, in part)
FIT_READ_WEIGHT = 2.0             # tissue DEPTH read counts this much in the fit (the rest 1): its placement's ground
FIT_READ_KEEP = 0.02              # an arrangement whose read tissue is on the brain less than DEPTH's by this: not kept
FIT_DEPTH_KEEP = 0.02            # DEPTH's arrangement (as read, or fitted) kept unless another fits the atlas brain better by this:
                                 # closer, the choice turns on the series' small shifts (25 Nov 2026 brain, slide 1 #16: 0.016)
FIT_UNSURE_MARGIN = 0.1          # a section DEPTH read nothing of sure keeps DEPTH's arrangement unless another
                                  # fits the atlas's brain this much better
FIT_READ_SHIFT_COST = 0.005       # each grid px (FIT_UM) such a piece is moved costs this share (1 mm: 12.5 %)
FIT_STRADDLE = 0.15               # a piece (not a section's largest) with more than this across the midline straddles
_FIT_ATLASES: dict = {}


def fit_atlas(atlas: Optional["Atlas"] = None) -> Optional["Atlas"]:
    """The atlas whose brain a section's pieces are fitted to (fit_pieces_to_atlas): FIT_ATLAS where it is installed
    (its brain reaches as far forward as the bulbs do, the Kim labels' not), else `atlas`, else DEFAULT_ATLAS where
    installed; None if there is none. Only the brain's extent is used, so any atlas in the CCFv3 space will do."""
    for name in (FIT_ATLAS, "", DEFAULT_ATLAS):
        if not name:
            if atlas is not None:
                return atlas
            continue
        if name not in _FIT_ATLASES:
            got = None
            if installed_atlas(name) is not None:
                try:
                    got = Atlas.load(name)
                except Exception as exc:                        # noqa: BLE001
                    log.debug("atlas: %s not usable to fit pieces to: %s", name, exc)
            _FIT_ATLASES[name] = got
        if _FIT_ATLASES[name] is not None:
            return _FIT_ATLASES[name]
    return None


def _frame_cover(view: "PiecedSlide", um: float) -> tuple:
    """Each used piece's tissue on a grid of the frame every ~`um` (the grid section_labels samples at that pixel
    size): ((pieces, h, w) bool, grid step in full-resolution px)."""
    H, W_ = view.section.frame
    step = max(1, int(round(um / view.um_per_px)))
    h, w = int(math.ceil(H / step)), int(math.ceil(W_ / step))
    rr, cc = np.meshgrid((np.arange(h) + 0.5) * step, (np.arange(w) + 0.5) * step, indexing="ij")
    return view.piece_cover(rr, cc), step


def _brain_dice(cover: np.ndarray, brain: np.ndarray, hidden: int = 0) -> float:
    """Dice of the pieces' tissue and the atlas's brain; `hidden` cells of tissue under another piece (_hidden_cells)
    counted as tissue the brain does not cover."""
    t = cover.any(0)
    return 2.0 * float((t & brain).sum()) / max(float(t.sum() + hidden + brain.sum()), 1.0)


HIDDEN_THIN_UM = 160.0            # _hidden_cells: overlaps narrower than this along where pieces meet not counted


def _hidden_cells(view: "PiecedSlide", cover: np.ndarray, step: int) -> int:
    """Cells of the frame grid (_frame_cover) where a piece lies over another piece's tissue - each pair of pieces
    there that shows different slide points (more than two grid cells apart): tissue the frame does not show, lost
    to the arrangement (8 Dec 2026, run E AP 8.3 mm: a hemisphere set 7 degrees turned, 8 % of it under the middle
    piece, chosen on a Dice that did not see it). Pieces showing the same slide points there (pieces of one box set
    as they lay) hide nothing."""
    multi = cover.sum(0) >= 2
    if not multi.any():
        return 0
    ii, jj = np.nonzero(multi)
    rr, cc = (ii + 0.5) * step, (jj + 0.5) * step
    src = [p.to_source(rr, cc) for p in view.section.pieces]
    on = cover[:, ii, jj]
    thin = max(1, int(round(HIDDEN_THIN_UM / (2.0 * step * view.um_per_px))))
    n = 0
    for a in range(len(src)):
        for b in range(a + 1, len(src)):
            both = on[a] & on[b]
            if both.any():
                d = np.hypot(src[a][0] - src[b][0], src[a][1] - src[b][1])
                lap = np.zeros(multi.shape, bool)
                lap[ii, jj] = both & (d > 2 * step)
                # a thin overlap along where two pieces meet (their poses a little off) hides next to nothing: only
                # the overlap wider than HIDDEN_THIN_UM counted
                n += int(ndimage.binary_opening(lap, iterations=thin).sum())
    return n


def _best_moves(ys: np.ndarray, xs: np.ndarray, groups: np.ndarray, score_sets: list, turns: np.ndarray,
                reach: int, turn_cost: float = 0.0, shift_cost: float = 0.0, weights: Optional[np.ndarray] = None,
                zero_off: Sequence[int] = (), memo: Optional[dict] = None) -> tuple:
    """For each of `score_sets` (each a list of maps on the grid, one per group of points), the turn (degrees, about
    the points' center; x right, y down) and shift (grid px) that bring a piece's grid points (ys, xs) onto the most
    score - each point the score of its group's map, off the grid -1: ([(gain over not moving it, deg, dy, dx), ...],
    the center (y, x)). Every shift at once, by FFT, over a window just round the piece (its turning radius and
    `reach`); the piece's turned images made once for all the sets. `turn_cost`, `shift_cost`: each degree turned,
    each grid px moved, costs this much score per point (so a piece moves only where it gains clearly by it).
    `weights`: each point's weight (1 for each by default); groups in `zero_off` count 0 off the grid, not -1 (an
    image term); the costs are per point of the other groups. `memo`: a dict kept by the caller across calls on the
    same points, groups, weights and reach - each turn's turned points' spectra kept in it (FIT_MEMO_BYTES at most)
    and not worked out again (2026-10-21: 23 % of a series' turns were one already tried on the same points)."""
    from scipy import fft as sfft                               # noqa: PLC0415 - lets go of the interpreter
    cy, cx = float(ys.mean()), float(xs.mean())
    h, w = score_sets[0][0].shape
    rmax = int(math.ceil(float(np.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).max())))) + 2
    y0, x0 = int(math.floor(cy)) - rmax - reach - 1, int(math.floor(cx)) - rmax - reach - 1
    n = sfft.next_fast_len(2 * (rmax + reach) + 4, real=True)
    shape = (n, n)
    gy0, gx0, gy1, gx1 = max(0, y0), max(0, x0), min(h, y0 + n), min(w, x0 + n)
    used = sorted(set(int(g) for g in np.unique(groups)))
    wts = np.ones(len(ys)) if weights is None else np.asarray(weights, float)
    npts = int(np.sum(~np.isin(groups, list(zero_off)))) if zero_off else len(ys)
    F = []
    for scores in score_sets:
        Fs = {}
        for g in used:
            canvas = np.full(shape, 0.0 if g in zero_off else -1.0, np.float32)    # single precision: FIT_FFT32
            if gy1 > gy0 and gx1 > gx0:
                canvas[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = scores[g][gy0:gy1, gx0:gx1]
            Fs[g] = sfft.rfft2(canvas)
        F.append(Fs)
    iy0, ix0 = np.rint(ys).astype(int), np.rint(xs).astype(int)
    bases = [float(sum((sc[g][iy0[groups == g], ix0[groups == g]] * wts[groups == g]).sum() for g in used))
             for sc in score_sets]
    best = [(0.0, 0.0, 0, 0) for _ in score_sets]
    sel = {g: groups == g for g in used}
    off_ = np.r_[np.arange(reach + 1), np.arange(-reach, 0)]
    moved_px = np.hypot(off_[:, None], off_[None, :])            # each shift's length, in the window's order
    for deg in turns:
        key = (float(deg), n, y0, x0)
        G = memo.get(key) if memo is not None else None
        if G is None:
            t = math.radians(float(deg))
            c, s = math.cos(t), math.sin(t)
            x2 = np.rint(c * (xs - cx) - s * (ys - cy) + cx).astype(np.int64) - x0
            y2 = np.rint(s * (xs - cx) + c * (ys - cy) + cy).astype(np.int64) - y0
            G = {}
            for g in used:                                      # only the rows the turned points fall on: the rest
                yy = y2[sel[g]]                                 # of each row-wise pass is zero (bit for bit rfft2)
                lo, hi = int(yy.min()), int(yy.max()) + 1
                block = np.bincount((yy - lo) * n + x2[sel[g]], weights=wts[sel[g]],
                                    minlength=(hi - lo) * n).reshape(hi - lo, n).astype(np.float32)
                spec = np.zeros((n, n // 2 + 1), np.complex64)
                spec[lo:hi] = sfft.rfft(block, axis=-1)
                G[g] = np.conj(sfft.fft(spec, axis=0, overwrite_x=True))
            if memo is not None:
                size = sum(v.nbytes for v in G.values())
                if memo.get("bytes", 0) + size <= FIT_MEMO_BYTES:
                    memo[key] = G
                    memo["bytes"] = memo.get("bytes", 0) + size
        for q, Fs in enumerate(F):
            # sum img(p) canvas(p + s), as irfft2 would give it, its last pass only on the window's rows (the scale
            # applied after it, as the transform applies it: bit for bit the same rows)
            col = sfft.ifft(sum(Fs[g] * G[g] for g in used), axis=0, norm="forward", overwrite_x=True)
            win = sfft.irfft(np.concatenate([col[:reach + 1], col[-reach:]], 0), n, axis=-1,
                             norm="forward") * np.float32(1.0 / (n * n))
            win = np.concatenate([win[:, :reach + 1], win[:, -reach:]], 1)
            if shift_cost:
                win = win - shift_cost * npts * moved_px
            k = int(np.argmax(win))
            iy, ix = divmod(k, win.shape[1])
            gain = float(win[iy, ix] - bases[q]) - turn_cost * abs(float(deg)) * npts
            if gain > best[q][0]:
                best[q] = (gain, float(deg), int(iy if iy <= reach else iy - (2 * reach + 1)),
                           int(ix if ix <= reach else ix - (2 * reach + 1)))
    return best, (cy, cx)


_OLF_IDS: dict = {}


def _olfactory_ids(atlas: "Atlas") -> np.ndarray:
    """The atlas's structure ids under Olfactory areas (OLF, 698: the bulbs, the anterior olfactory nucleus and the
    rest of the olfactory cortex), sorted."""
    key = id(atlas)
    if key not in _OLF_IDS:
        _OLF_IDS[key] = np.array(sorted(sid for sid, s in atlas.structures.items()
                                        if 698 in s.get("structure_id_path", [])), np.int64)
    return _OLF_IDS[key]


def tissue_kinds(it: Item, reading: dict, upx: float, atlas: "Atlas") -> Optional[dict]:
    """What DEPTH's network read each part of a section as, before any piece was set: each tissue cell of its
    reading that DEPTH reads sure of itself (its own error under FIT_SURE_UM), its predicted atlas point looked up -
    olfactory (OLF: a bulb, the olfactory nucleus at its base) or not (the cortex above them) - and found on the
    slide: {"pts": (N, 2) slide points (rows, columns, the turned view), "olf": (N,) bool, "px": a cell's size in
    slide px}; the cells it read unsure so too ("pts_u", "olf_u": a piece's kind where they agree, _grid_kinds). For
    fit_pieces_to_atlas: a cortex cap is not to fill a bulb's place, nor a bulb the cortex's (2026-10-16, lab 8).
    None if the reading has none of this (an older DEPTH)."""
    pred = reading.get("pred") if isinstance(reading, dict) else None
    if not pred or "ccf" not in pred or "cells" not in reading or "M" not in reading:
        return None
    cells = np.asarray(reading["cells"], bool)
    err_all = np.exp(np.asarray(pred.get("log_b", np.zeros(cells.shape))))
    olf_ids = _olfactory_ids(atlas)
    view = it.slide
    cs = 512.0 / cells.shape[0]                                 # DEPTH's canvas: 512 px, a cell every 4
    f = upx / view.um_per_px                                    # the image DEPTH read: one px, f of the view's

    def on_slide(i, j, olf):
        q = np.linalg.solve(np.asarray(reading["M"], float), np.vstack([(j + 0.5) * cs, (i + 0.5) * cs,
                                                                         np.ones(len(i))]))
        rows, cols = (q[1] + 0.5) * f, (q[0] + 0.5) * f
        if isinstance(view, PiecedSlide):
            k = view.piece_index(rows, cols)
            keep = k >= 0
            pts = np.zeros((int(keep.sum()), 2))
            for kk in np.unique(k[keep]):
                sel = k[keep] == kk
                sy, sx = view.section.pieces[kk].to_source(rows[keep][sel], cols[keep][sel])
                pts[sel] = np.column_stack([sy, sx])
            return pts, olf[keep]
        r0, c0 = real_section(it.section).box[:2]
        return np.column_stack([r0 + rows, c0 + cols]), olf

    i, j = np.nonzero(cells & (err_all <= FIT_SURE_UM))
    pts, olf = np.zeros((0, 2)), np.zeros(0, bool)
    if len(i):
        ccf = np.asarray(pred["ccf"], float)[:, i, j].T
        err = err_all[i, j]
        lab = atlas.sample(ccf)
        # a cell's kind only where its point is clearly in one: the point and six more its own error away along
        # each axis, all but one of one kind - DEPTH's cells near the cortex's border with the bulb, read sure to some
        # 260 um, fell either side of it (2026-10-16, lab 8: a cap's lower edge read as bulb)
        votes = np.isin(lab, olf_ids).astype(int)
        brainy = (lab > 0).astype(int)
        for ax in range(3):
            for sgn in (-1.0, 1.0):
                q = ccf.copy()
                q[:, ax] += sgn * err
                lq = atlas.sample(q)
                votes += np.isin(lq, olf_ids)
                brainy += lq > 0
        clear_olf = votes >= 6
        clear_rest = (votes <= 1) & (brainy >= 6)
        ok = (lab > 0) & (clear_olf | clear_rest)
        pts, olf = on_slide(i[ok], j[ok], clear_olf[ok])
        # every cell read sure, of a clear kind or not: where DEPTH read the tissue's place
        pts_s, _o = on_slide(i[lab > 0], j[lab > 0], np.zeros(int((lab > 0).sum()), bool))
    else:
        pts_s = np.zeros((0, 2))
    # the cells read unsure: each alone says little, but a piece's agreeing says what it is (2026-10-16, lab 12: a
    # cap DEPTH read unsure, 93 % of it as cortex, was turned to fill a bulb's place)
    iu, ju = np.nonzero(cells & (err_all > FIT_SURE_UM))
    pts_u, olf_u = np.zeros((0, 2)), np.zeros(0, bool)
    if len(iu):
        lab_u = atlas.sample(np.asarray(pred["ccf"], float)[:, iu, ju].T)
        okb = lab_u > 0
        pts_u, olf_u = on_slide(iu[okb], ju[okb], np.isin(lab_u[okb], olf_ids))
    if not len(pts) and not len(pts_u):
        return None
    return {"pts": pts, "olf": olf, "pts_u": pts_u, "olf_u": olf_u, "pts_s": pts_s,
            "px": cs / float(np.asarray(reading["M"])[0, 0]) * f}


def _grid_kinds(view: "PiecedSlide", cover: np.ndarray, step: int, kinds: Optional[dict]) -> np.ndarray:
    """Each piece's grid pixels (cover) as DEPTH read them (tissue_kinds): (pieces, h, w) int8, 0 not read (or no
    piece there), 1 olfactory, 2 not; -1 and -2 the same of a piece DEPTH read mostly unsure, all of whose unread
    pixels take the kind FIT_UNSURE_AGREE of its unsure cells agree on (its kind, but not where it lies)."""
    out = np.zeros(cover.shape, np.int8)
    if not kinds:
        return out
    from scipy.spatial import cKDTree                           # noqa: PLC0415
    trees = {}
    for key in ("pts", "pts_u"):
        if len(kinds.get(key, ())):
            trees[key] = cKDTree(kinds[key])
    lab = np.where(kinds["olf"], 1, 2).astype(np.int8)
    for k, p in enumerate(view.section.pieces):
        ys, xs = np.nonzero(cover[k])
        if not len(ys):
            continue
        sy, sx = p.to_source((ys + 0.5) * step, (xs + 0.5) * step)
        q = np.column_stack([sy, sx])
        if "pts" in trees:
            d, idx = trees["pts"].query(q, distance_upper_bound=1.5 * kinds["px"])
            hit = np.isfinite(d)
            out[k, ys[hit], xs[hit]] = lab[idx[hit]]
        if "pts_u" in trees and np.mean(out[k, ys, xs] > 0) < 0.5:
            d, idx = trees["pts_u"].query(q, distance_upper_bound=1.5 * kinds["px"])
            got = np.unique(idx[np.isfinite(d)])
            if len(got) >= FIT_UNSURE_CELLS:
                share = float(np.mean(kinds["olf_u"][got]))
                code = -1 if share >= FIT_UNSURE_AGREE else -2 if share <= 1.0 - FIT_UNSURE_AGREE else 0
                if code:
                    free = out[k, ys, xs] == 0
                    out[k, ys[free], xs[free]] = code
    return out


def _read_shares(view: "PiecedSlide", cover: np.ndarray, step: int, kinds: Optional[dict]) -> np.ndarray:
    """Each piece's share of its grid pixels (cover) near a cell DEPTH read sure (tissue_kinds' "pts_s"), whatever
    kind the cell's point lies in: how much of where the piece lies DEPTH read. A frontal cap read sure throughout,
    near the cortex's border with the bulb and so half of it of no clear kind, counted read a third and was turned
    14 degrees (2026-10-16, lab 8)."""
    out = np.zeros(len(cover))
    pts = kinds.get("pts_s") if kinds else None
    if pts is None:
        if kinds:
            g = _grid_kinds(view, cover, step, kinds) > 0
            return g.reshape(len(g), -1).sum(1) / np.maximum(cover.reshape(len(cover), -1).sum(1), 1)
        return out
    if not len(pts):
        return out
    from scipy.spatial import cKDTree                           # noqa: PLC0415
    tree = cKDTree(pts)
    for k, p in enumerate(view.section.pieces):
        ys, xs = np.nonzero(cover[k])
        if not len(ys):
            continue
        sy, sx = p.to_source((ys + 0.5) * step, (xs + 0.5) * step)
        d, _i = tree.query(np.column_stack([sy, sx]), distance_upper_bound=1.5 * kinds["px"])
        out[k] = float(np.mean(np.isfinite(d)))
    return out


def section_reference(slide, section, atlas: "Atlas", um_per_px: float) -> np.ndarray:
    """The atlas's reference image on a placed section's grid (section_labels' grid at about `um_per_px`): each
    pixel's plane point (through the placement's landmark warp), the reference there (nearest voxel), 0 off it."""
    pl = section.placement
    step = max(1, int(round(um_per_px / slide.um_per_px)))
    r0, c0, r1, c1 = section.box
    h, w = int(math.ceil((r1 - r0) / step)), int(math.ceil((c1 - c0) / step))
    half = ((c1 - c0) * slide.um_per_px / 2.0, (r1 - r0) * slide.um_per_px / 2.0)
    xs = (np.arange(w) * step + step / 2.0) * slide.um_per_px - half[0]
    ys = (np.arange(h) * step + step / 2.0) * slide.um_per_px - half[1]
    X, Y = np.meshgrid(xs, ys)
    P = pl.atlas_points(np.stack([X, Y], -1), half) if pl.landmarks else pl.plane_points(np.stack([X, Y], -1))
    ref = np.asarray(atlas.reference)
    idx = np.rint(P / np.asarray(atlas.resolution, float)).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.asarray(ref.shape)), -1)
    out = np.zeros((h, w), np.float32)
    ii = idx[ok]
    out[ok] = ref[ii[:, 0], ii[:, 1], ii[:, 2]]
    return out


def _straddles(ys: np.ndarray, xs: np.ndarray, cy: float, cx: float, deg: float, dy: int, dx: int,
               brain: np.ndarray, left: np.ndarray) -> bool:
    """Whether a piece's grid pixels (ys, xs), turned `deg` about (cy, cx) and moved (dy, dx), lie on the brain on
    both sides of the midline, more than FIT_STRADDLE of them on the side with less."""
    t = math.radians(deg)
    c_, s_ = math.cos(t), math.sin(t)
    x2 = np.rint(c_ * (xs - cx) - s_ * (ys - cy) + cx + dx).astype(int)
    y2 = np.rint(s_ * (xs - cx) + c_ * (ys - cy) + cy + dy).astype(int)
    h, w = brain.shape
    ok = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
    on = brain[y2[ok], x2[ok]]
    lft = int((on & left[y2[ok], x2[ok]]).sum())
    return min(lft, int(on.sum()) - lft) > FIT_STRADDLE * max(len(ys), 1)


def fit_pieces_to_atlas(it: Item, atlas: "Atlas", um: float = FIT_UM, kinds: Optional[dict] = None,
                        reach_um: float = FIT_REACH_UM, turns: Optional[np.ndarray] = None,
                        rounds: int = 2, alone: bool = False) -> Optional[tuple]:
    """Each piece of a section made of pieces turned and moved within the section's plane onto the atlas's brain as
    placed: the most of its tissue on brain no other piece covers, none off the brain or over another piece - a bulb
    or a hemisphere half DEPTH read a little off, or not at all, goes where the brain is; with `kinds`
    (tissue_kinds), what DEPTH read as olfactory onto the atlas's olfactory areas and the rest onto the rest (the
    wrong kind scores FIT_WRONG_KIND). A piece but the largest that one side of the brain takes nearly as well as the
    whole goes into that side. Within FIT_TURN_DEG and FIT_REACH_UM of where it was; moved only for a gain of
    FIT_GAIN of its tissue. The largest piece is fitted too (the section's own fit in its plane). Changes the
    section's pieces and frame (and the item's view and placement) and returns (the frame before, the frame after,
    the shift as _moved_placement takes it), or None if nothing moved. Each piece's own structure is matched to
    the atlas's reference image's there too (FIT_TEXTURE: within an outline the overlap alone cannot tell where a
    partial bulb goes; its layers can). `alone`: a section of one piece too (one DEPTH read unsure)."""
    sec, view, pl = real_section(it.section), it.slide, it.section.placement
    if not isinstance(view, PiecedSlide) or pl is None or sum(p.used for p in sec.pieces) < (1 if alone else 2):
        return None
    cover, step = _frame_cover(view, um)
    labels, hemi, _u = section_labels(view, it.section, atlas, view.um_per_px * step)
    h, w = cover.shape[1:]
    brain, left, olf = np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w), bool)
    hh, ww = min(h, labels.shape[0]), min(w, labels.shape[1])
    brain[:hh, :ww] = (labels > 0)[:hh, :ww]
    left[:hh, :ww] = (hemi > 0)[:hh, :ww]
    olf[:hh, :ww] = np.isin(labels[:hh, :ww], _olfactory_ids(atlas))
    sides = {"both": brain, "left": brain & left, "right": brain & ~left}
    kind = _grid_kinds(view, cover, step, kinds)
    area = cover.reshape(len(cover), -1).sum(1)
    k0 = int(np.argmax(area))
    px_mm2 = (view.um_per_px * step / 1000.0) ** 2
    order = [k for k in np.argsort(-area) if k != k0 and sec.pieces[k].used and area[k] * px_mm2 >= FIT_MIN_MM2]
    read_of = _read_shares(view, cover, step, kinds)
    if not order and not alone:
        return None
    order = [k0] + order                                        # the largest too: the section's own fit in its plane
    # structure: the section's own (its image's local contrast within its tissue) against the reference's
    tex = np.zeros(cover.shape, np.float32)
    ref_c = np.zeros((h, w), np.float32)
    if FIT_TEXTURE:
        img, upx_ = section_image(view, it.section, view.channels[0], view.um_per_px * step, margin_um=0.0)
        hi, wi = min(h, img.shape[0]), min(w, img.shape[1])
        whole = np.zeros((h, w), np.float32)
        whole[:hi, :wi] = img[:hi, :wi]
        t_all = cover.any(0)
        con = _contrast(whole, t_all, upx_)
        tex = np.where(cover, con[None], 0.0).astype(np.float32)
        ref = section_reference(view, it.section, atlas, view.um_per_px * step)
        rr = np.zeros((h, w), np.float32)
        rr[:min(h, ref.shape[0]), :min(w, ref.shape[1])] = ref[:h, :w]
        ref_c = _contrast(rr, brain, upx_)
    reach = max(1, int(round(reach_um / (view.um_per_px * step))))
    coarse = np.arange(-FIT_TURN_DEG, FIT_TURN_DEG + 1e-6, 5.0) if turns is None else np.asarray(turns, float)
    wide = (np.arange(-FIT_KIND_TURN_DEG, FIT_KIND_TURN_DEG + 1e-6, 5.0) if turns is None else coarse)
    fine_turns = FIT_FINE_DEG if turns is None else np.zeros(0)
    px_scale = (view.um_per_px * step) / FIT_UM                 # the shift cost is per FIT_UM: per px of this grid
    cur, ck, ct = cover.copy(), kind.copy(), tex.copy()
    moves = {}
    for _round in range(rounds):
        for k in order:
            # the others' tissue less its edge: pieces' outlines are a little widened, and halves set side by side
            # meet along a seam - not to be pushed apart for it
            others = ndimage.binary_erosion(np.delete(cur, k, 0).any(0), iterations=1)
            ys, xs = np.nonzero(cur[k])
            kind_k = ck[k][ys, xs].astype(int)
            groups = np.abs(kind_k)                             # scored by kind; read (placed by DEPTH) only if > 0
            off = np.where(others, -2.0, -1.0)

            def scores_on(on):
                return [np.where(on & ~others, 1.0, off),                                  # not read: brain
                        np.where(on & ~others, np.where(olf, 1.0, FIT_WRONG_KIND), off),  # read olfactory
                        np.where(on & ~others, np.where(olf, FIT_WRONG_KIND, 1.0), off)]  # read the rest
            # the texture term: the piece's points again (group 3), weighted by its structure, on the reference's
            ya, xa = np.concatenate([ys, ys]), np.concatenate([xs, xs])
            ga = np.concatenate([groups, np.full(len(ys), 3)])
            # tissue DEPTH read counts FIT_READ_WEIGHT: the section's placement is a reading of it, and a frontal
            # section's caps were moved off their outlines for its unread bulbs' sake (2026-10-16, lab 8)
            wa = np.concatenate([np.where(kind_k > 0, FIT_READ_WEIGHT, 1.0), FIT_TEXTURE * ct[k][ys, xs]])
            # a piece DEPTH read (its cells read sure) is where DEPTH read it: kept near there, the more so the more of
            # it was read - a frontal cap read with its section was turned 45 degrees to fill a small cortex outline
            # (2026-10-16, lab 8); one DEPTH did not see (a bulb left out of the image it read) is free to go
            read = float(read_of[k])
            tc = FIT_TURN_COST + FIT_READ_TURN_COST * read
            mc = FIT_READ_SHIFT_COST * read * px_scale
            # a piece whose kind is known (read, or its unsure cells agreeing) is turned further: what it is tells
            # where it goes (2026-10-16, lab 12: a cap read as cortex, 45 degrees off its outline); one not known
            # only so far - a cap of mixed reading swung 40 degrees over the bulb (lab 11)
            known = bool(len(groups)) and float(np.mean(groups[:len(ys)] > 0)) >= 0.5
            memo: dict = {}                                     # the piece's turns, shared by its fits below

            def fitted(names):
                """(total, gain, deg, dy, dx) on each of the brain's `names` sides, and the points' center."""
                sets = [scores_on(sides[nm]) + [ref_c] for nm in names]
                coarse_best, centre = _best_moves(ya, xa, ga, sets, wide if known else coarse, reach, tc, mc, wa,
                                                  (3,), memo)
                out = []
                for q, sc in enumerate(sets):                   # each to a degree, round its best coarse turn
                    g_, deg_, dy_, dx_ = coarse_best[q]
                    if g_ > 0 and len(fine_turns):
                        (fine,), _c = _best_moves(ya, xa, ga, [sc], deg_ + fine_turns, reach, tc, mc, wa, (3,),
                                                  memo)
                        if fine[0] >= g_:
                            g_, deg_, dy_, dx_ = fine
                    base = float(sum((sc[g2][ya[ga == g2], xa[ga == g2]] * wa[ga == g2]).sum() for g2 in range(4)))
                    out.append((base + g_, g_, deg_, dy_, dx_))
                return out, centre
            # the largest too: a frontal section's largest piece can be one bulb, slid across the midline to fill
            # more outline (2026-10-16, lab 8); a piece of both hemispheres no one side holds. Its sides are
            # needed only where the whole brain's fit sets it across the midline (below): fitted only then.
            res, (cy, cx) = fitted(["both"] if k == k0 else ["both", "left", "right"])
            if k == k0 and res[0][0] > 0 and _straddles(ys, xs, cy, cx, res[0][2], res[0][3], res[0][4], brain,
                                                         left):
                res += fitted(["left", "right"])[0]
            # A piece but the largest that the brain's one side takes nearly as well as the whole brain - a bulb, a
            # hemisphere half - goes into that side: else a bulb fits as well across the midline, between the
            # atlas's two, as in either (2026-10-16, lab 8, 16, 17). One that both sides hold (a section's both
            # hemispheres) is fitted to the whole brain. The largest so only where the whole brain's fit sets it
            # across the midline (a frontal section's largest piece can be one bulb, slid between the atlas's two to
            # fill more outline: lab 8); held to its side otherwise, a hemisphere DEPTH did not read was turned 30
            # degrees to keep within it (lab 12).
            tot, g, deg, dy, dx = res[0]
            if len(res) > 1 and tot > 0:
                one = max(res[1:], key=lambda r: r[0])
                if one[0] >= FIT_ONE_SIDE * tot and (k != k0 or _straddles(ys, xs, cy, cx, deg, dy, dx, brain, left)):
                    tot, g, deg, dy, dx = one
            if g < FIT_GAIN * len(ys):
                continue
            t = math.radians(deg)
            R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            qc = np.array([(cx + 0.5) * step, (cy + 0.5) * step])           # the center, frame px (x, y)
            T = qc - R @ qc + step * np.array([dx, dy], float)
            R0, T0 = moves.get(k, (np.eye(2), np.zeros(2)))
            moves[k] = (R @ R0, R @ T0 + T)
            log.debug("atlas: fit section %d, piece %d (%d px, read %.2f, kind by its unsure %.2f): turned %.0f deg, "
                      "moved %.0f, %.0f um (gain %.0f)", it.number, k, len(ys), read,
                      float(np.mean(kind_k < 0)) if len(kind_k) else 0.0, deg, dx * view.um_per_px * step,
                      dy * view.um_per_px * step, g)
            c_, s_ = math.cos(t), math.sin(t)                   # the piece's grid pixels moved, for the others
            x2 = np.rint(c_ * (xs - cx) - s_ * (ys - cy) + cx + dx).astype(int)
            y2 = np.rint(s_ * (xs - cx) + c_ * (ys - cy) + cy + dy).astype(int)
            ok = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
            cur[k], kept, kept_t = False, ck[k][ys, xs], ct[k][ys, xs]
            ck[k], ct[k] = 0, 0.0
            cur[k][y2[ok], x2[ok]] = True
            ck[k][y2[ok], x2[ok]] = kept[ok]
            ct[k][y2[ok], x2[ok]] = kept_t[ok]
    if not moves:
        return None
    old_frame = tuple(sec.frame)
    new = [Piece.from_dict(p.to_dict()) for p in sec.pieces]
    for k, (R, T) in moves.items():
        new[k] = moved_piece(new[k], R, T)
    at0 = new[k0].at
    new = _fit_frame(new)
    shift = (at0[0] - new[k0].at[0], at0[1] - new[k0].at[1])
    sec.pieces, sec.frame = new, _frame_size(new)
    it.slide, it.section = section_view(view.source, sec)
    it.section.placement = _moved_placement(pl, old_frame, tuple(sec.frame), shift, view.um_per_px)
    return old_frame, tuple(sec.frame), shift


def _read_fit(it: Item, atlas: "Atlas", kinds: Optional[dict], um: float = FIT_UM) -> Optional[float]:
    """The share of the tissue DEPTH read (tissue_kinds) that lies on the atlas's brain of the kind DEPTH read it as;
    None without kinds."""
    if not kinds or it.section.placement is None:
        return None
    view, section = it.slide, it.section
    if not isinstance(view, PiecedSlide):
        sec = real_section(section)
        r0, c0, r1, c1 = sec.box
        one = Section(sec.number, tuple(sec.box), sec.area_mm2, pieces=[Piece(tuple(sec.box),
                      at=((r1 - r0) / 2.0, (c1 - c0) / 2.0), area_mm2=sec.area_mm2)], frame=(r1 - r0, c1 - c0))
        one.placement = sec.placement
        view, section = section_view(view, one)
    cover, step = _frame_cover(view, um)
    labels, _hm, _u = section_labels(view, section, atlas, view.um_per_px * step)
    h, w = min(cover.shape[1], labels.shape[0]), min(cover.shape[2], labels.shape[1])
    kind = _grid_kinds(view, cover[:, :h, :w], step, kinds).max(0)
    olf = np.isin(labels[:h, :w], _olfactory_ids(atlas))
    brain = labels[:h, :w] > 0
    read = kind > 0
    if not read.any():
        return None
    right = ((kind == 1) & olf) | ((kind == 2) & brain & ~olf)
    return float(right.sum()) / float(read.sum())


def _arrangement_dice(it: Item, atlas: "Atlas", um: float = FIT_UM, straddle: bool = False,
                      kinds: Optional[dict] = None, hidden_out: Optional[dict] = None) -> float:
    """How well a section's tissue, as its frame or box shows it, covers the atlas's brain as placed (Dice).
    `straddle`: each piece but the largest counted on the brain only on its own side of the midline (more than
    FIT_STRADDLE of it across: as no bulb or hemisphere half lies). `kinds` (tissue_kinds): less the share of the
    tissue DEPTH read as olfactory set on brain that is not, or the other way."""
    if it.section.placement is None:
        return 0.0
    view, section = it.slide, it.section
    if not isinstance(view, PiecedSlide):
        if not (straddle or kinds):
            img, upx = section_cutout(view, section, channel=view.channels[0], um_per_px=um)
            labels, _h, _u = section_labels(view, section, atlas, upx)
            h, w = min(img.shape[0], labels.shape[0]), min(img.shape[1], labels.shape[1])
            return _brain_dice((img > 0)[None, :h, :w], (labels > 0)[:h, :w])
        sec = real_section(section)                             # a box: as the frame of its one piece
        r0, c0, r1, c1 = sec.box
        one = Section(sec.number, tuple(sec.box), sec.area_mm2, pieces=[Piece(tuple(sec.box),
                      at=((r1 - r0) / 2.0, (c1 - c0) / 2.0), area_mm2=sec.area_mm2)], frame=(r1 - r0, c1 - c0))
        one.placement = sec.placement
        view, section = section_view(view, one)
    cover, step = _frame_cover(view, um)
    labels, hemi, _u = section_labels(view, section, atlas, view.um_per_px * step)
    h, w = min(cover.shape[1], labels.shape[0]), min(cover.shape[2], labels.shape[1])
    cover, labels, hemi = cover[:, :h, :w], labels[:h, :w], hemi[:h, :w]
    brain = labels > 0
    # tissue under another piece (_hidden_cells): counted only when asked (hidden_out: the Dice with it counted as
    # tissue the brain does not cover, under "dice") - it sets DEPTH's own arrangements apart (as read, fitted), not
    # DEPTH's against the pieces as they lay: halves set over each other to fit a brain smaller than the tissue
    # (run E AP 6.0 mm, 4.6 % hidden) were set back apart as they lay for it
    hidden = _hidden_cells(view, cover, step) if hidden_out is not None else 0
    if not straddle and not kinds:
        if hidden_out is not None:
            hidden_out["dice"] = _brain_dice(cover, brain, hidden)
        return _brain_dice(cover, brain)
    t = cover.any(0)
    on = t & brain
    area = cover.reshape(len(cover), -1).sum(1)
    k0 = int(np.argmax(area))
    if straddle:
        # each piece but the largest counted on the brain only on its own side of the midline (the side with more of
        # it): a bulb across the midline is as wrong as one off the brain
        for k in range(len(cover)):
            if k == k0 or not area[k]:
                continue
            ck = cover[k] & brain
            lft, rgt = int((ck & (hemi > 0)).sum()), int((ck & (hemi < 0)).sum())
            if min(lft, rgt) > FIT_STRADDLE * area[k]:
                on &= ~(cover[k] & ((hemi < 0) if lft >= rgt else (hemi > 0)) & ~cover[k0])
    d = 2.0 * float(on.sum()) / max(float(t.sum() + brain.sum()), 1.0)
    lost = d - 2.0 * float(on.sum()) / max(float(t.sum() + hidden + brain.sum()), 1.0)
    if kinds:
        kind = np.abs(_grid_kinds(view, cover, step, kinds)).max(0)     # a piece read unsure: by its kind too
        olf = np.isin(labels, _olfactory_ids(atlas))
        wrong = ((kind == 1) & brain & ~olf) | ((kind == 2) & olf)
        d -= float(wrong.sum()) / max(float(t.sum()), 1.0)
        if FIT_TEXTURE_SEL:                                     # its structure against the atlas's image there
            img, upx_ = section_image(view, section, view.channels[0], view.um_per_px * step, margin_um=0.0)
            whole = np.zeros(t.shape, np.float32)
            hi, wi = min(t.shape[0], img.shape[0]), min(t.shape[1], img.shape[1])
            whole[:hi, :wi] = img[:hi, :wi]
            ref = section_reference(view, section, atlas, view.um_per_px * step)
            rr = np.zeros(t.shape, np.float32)
            rr[:min(t.shape[0], ref.shape[0]), :min(t.shape[1], ref.shape[1])] = ref[:t.shape[0], :t.shape[1]]
            on_ = t & brain
            if on_.sum() > 50:
                a_, b_ = _contrast(whole, t, upx_)[on_], _contrast(rr, brain, upx_)[on_]
                r_ = np.corrcoef(a_, b_)[0, 1] if a_.std() > 0 and b_.std() > 0 else 0.0
                d += FIT_TEXTURE_SEL * (float(r_) if np.isfinite(r_) else 0.0)
    if hidden_out is not None:
        hidden_out["dice"] = d - lost
    return d

def _moved_placement(pl: Placement, old_frame: tuple, new_frame: tuple, shift: tuple, um_per_px: float) -> Placement:
    """The placement `pl` of a frame, for the same section in a frame whose points moved by -`shift` (rows, columns,
    full-resolution px) and whose size changed: every point keeps its atlas point."""
    H, W_ = old_frame
    H2, W2 = new_frame
    d = np.array([shift[1] + W2 / 2.0 - W_ / 2.0, shift[0] + H2 / 2.0 - H / 2.0]) * um_per_px   # new center, old frame
    ex, ey = pl.vectors()
    q = Placement.from_vectors(pl.plane_points(d), ex, ey, pl.source, pl.plane)
    _keep_warp(pl, q)
    return q


def pieces_from_depth(it: Item, entry: dict, upx: float, atlas: Optional["Atlas"] = None,
                      kinds: Optional[dict] = None) -> tuple:
    """A section's placement from DEPTH's reading of it, each of its pieces where DEPTH read it (_depth_arrangement),
    then - with an `atlas` - each piece fitted to its brain (fit_pieces_to_atlas), and of that and the pieces as they
    were (the section's one placement, its pieces fitted too) the arrangement whose tissue covers the brain best:
    (placement, the alternative reading's placement or None)."""
    done, got = _pfd_setup(it, entry, upx, atlas)
    if done is not None:
        return done
    cands, unsure = got
    results = [r for c in cands for r in _pfd_eval(it, c, atlas, kinds)]
    return _pfd_choose(it, results, unsure, kinds, atlas)


def _pfd_setup(it: Item, entry: dict, upx: float, atlas: Optional["Atlas"]) -> tuple:
    """pieces_from_depth's first part: the arrangements to try - (the placements to return at once, None) when there
    is nothing to choose, else (None, (the arrangements, whether DEPTH was unsure of the section))."""
    sec = real_section(it.section)
    start = ([Piece.from_dict(p.to_dict()) for p in sec.pieces], tuple(sec.frame) if sec.frame is not None else None)
    note0 = sec.note
    main, other = _depth_arrangement(it, entry, upx)
    if atlas is None:
        return (main, other), None
    alt_anch = (entry.get("alternative") or {}).get("anchoring")
    plain = (placement_from_quicknii(entry["anchoring"], entry["width"], entry["height"], upx, "DEPTH"),
             placement_from_quicknii(alt_anch, entry["width"], entry["height"], upx, "DEPTH")
             if alt_anch is not None else None)
    cands = [("as DEPTH read it", _pieces_state(it), main, other, sec.note)]
    if _pieces_state(it) != start or sec.note != note0:
        cands.append(("as they lay", start, plain[0], plain[1], note0))
        largest = _largest_piece_placement(entry, upx)          # the pieces as they lay, by the largest's reading
        if largest is not None:
            cands.append(("as they lay, by the largest piece", start, largest, plain[1], note0))
            # and touching pieces cut apart where DEPTH read them as two, as they lay - for the fit to set them
            _set_pieces_state(it, start)
            if split_touching_pieces(it, entry) is not None:
                cut_note = (note0 + "; " if note0 else "") + "touching pieces cut apart"
                cands.append(("cut apart, by the largest piece", _pieces_state(it), largest, plain[1], cut_note))
    unsure = bool(entry.get("unsure")) or any(q.get("unsure") or q.get("placed_by_outline")
                                              for q in entry.get("pieces", []))
    if len(cands) == 1 and not isinstance(it.slide, PiecedSlide):
        if not unsure:
            # one piece, one arrangement: nothing to choose - unless its box holds islands of tissue apart, a flap
            # of cortex or cerebellum torn off and swung out beside it, which the fit sets each where the brain is
            # (29 Oct 2026, slide 3: the atlas's cortex drawn in the gap beside a flap, none on the flap)
            was = _pieces_state(it)
            apart = split_islands(it) is not None
            _set_pieces_state(it, was)
            if not apart:
                return (main, other), None
        # one piece DEPTH read unsure (a partial bulb, placed by its outline): fitted on its own, by its outline,
        # its kind and its structure against the atlas's image (2026-10-16, lab 3)
        r0, c0, r1, c1 = sec.box
        cands.append(("fitted alone", ([Piece(tuple(sec.box), at=((r1 - r0) / 2.0, (c1 - c0) / 2.0),
                                              area_mm2=sec.area_mm2)], (int(r1 - r0), int(c1 - c0))),
                      main, other, sec.note))
    return None, (cands, unsure)


CLOSE_UM = 20.0                   # _close_cracks: the grid pieces' edges are matched on ...
CLOSE_TURN = 4.0                  # ... each piece turned at most this far (1-degree steps) ...
CLOSE_REACH_UM = 300.0            # ... and moved at most this far ...
CLOSE_TOUCH_UM = 40.0             # ... its edge touching another piece where within this of its tissue ...
CLOSE_NEAR = 0.1                  # ... tried only where this share of its edge lies within CLOSE_REACH_UM of another
CLOSE_GAIN = 1.3                  # ... and kept where its edge touching grows this many times over ...
CLOSE_LOSS = 0.005                # ... the atlas brain Dice falling no more than this
CLOSE_LOSS_APART = 0.015          # ... or this, for a piece moved off others (the atlas was fitted to them overlapping)
CLOSE_APART_REACH = 1.34          # a piece lying over others: moved up to this x CLOSE_REACH_UM ...
CLOSE_TURN_APART = 6.0            # ... and turned up to this
CLOSE_OVER = 0.01                 # a piece lying over others by more than this share of it: moved off them (_pfd_eval)


def _close_cracks(it: Item, atlas: "Atlas", kinds: Optional[dict]) -> bool:
    """Pieces set where DEPTH read them, or fitted to the atlas, meet with a wedge of glass between them where they
    were one on the slide before they tore: the atlas Dice barely sees a thin crack (8 Dec 2026, run E AP 8.3 mm: a
    hemisphere turned a few degrees too far, its medial edge apart from the middle piece's dorsal surface, the atlas
    drawn bent across the crack). Each piece but the largest that lies near another (CLOSE_NEAR) turned and moved
    a little (CLOSE_TURN, CLOSE_REACH_UM) so that its edge touches the others' tissue the most (CLOSE_TOUCH_UM), no
    more of it over theirs; kept where the touching grows clearly (CLOSE_GAIN) and the atlas brain Dice falls no
    more than CLOSE_LOSS. True if a piece was moved."""
    from scipy.signal import fftconvolve                        # noqa: PLC0415
    view = it.slide
    if not isinstance(view, PiecedSlide) or it.section.placement is None:
        return False
    sec = real_section(it.section)
    used = [k for k, q in enumerate(sec.pieces) if q.used]
    if len(used) < 2:
        return False
    H, W_ = sec.frame
    g = max(1, int(round(CLOSE_UM / view.um_per_px)))
    h, w = int(math.ceil(H / g)), int(math.ceil(W_ / g))
    rr, cc = np.meshgrid((np.arange(h) + 0.5) * g, (np.arange(w) + 0.5) * g, indexing="ij")
    cover = view.piece_cover(rr, cc)
    area = cover.reshape(len(cover), -1).sum(1)
    k0 = max(used, key=lambda k: area[k])
    touch_px, reach_px = CLOSE_TOUCH_UM / (g * view.um_per_px), CLOSE_REACH_UM / (g * view.um_per_px)
    moved = False
    d_before = None
    # the smaller pieces first; the largest too, where it still lies over another (the two halves of a section set
    # over each other: each moved part of the way)
    for b in sorted((k for k in used if k != k0), key=lambda k: -area[k]) + [k0]:
        if area[b] < FIT_MIN_MM2 / (g * view.um_per_px / 1000.0) ** 2:
            continue
        # only the pieces it was one with on the slide (touching pieces parted, the same box): pieces lying apart on
        # the slide met where they never were (29 Oct brain AP 9.7 mm: a hemisphere apart pulled onto the middle)
        partners = [k for k in used if k != b and tuple(sec.pieces[k].box) == tuple(sec.pieces[b].box)]
        if not partners:
            continue
        others = np.zeros((h, w), bool)
        for k in partners:
            others |= cover[k]
        if not others.any():
            continue
        mine = cover[b]
        if b == k0 and float((mine & others).sum()) <= CLOSE_OVER * float(mine.sum()):
            continue
        dist = ndimage.distance_transform_edt(~others)          # grid cells from the others' tissue
        edge = mine & ~ndimage.binary_erosion(mine)
        ey, ex = np.nonzero(edge)
        py, px = np.nonzero(mine)
        if len(ex) < 20:
            continue
        near = dist[ey, ex] <= reach_px
        if near.mean() < CLOSE_NEAR:
            continue
        cy, cx = py.mean(), px.mean()
        lying_over = float((mine & others).sum()) > CLOSE_OVER * float(mine.sum())
        n = int(reach_px * (CLOSE_APART_REACH if lying_over else 1.0))
        turn_max = CLOSE_TURN_APART if lying_over else CLOSE_TURN
        touch = ((dist > 0) & (dist <= touch_px)).astype(np.float32)
        oth = others.astype(np.float32)
        P = np.pad(np.stack([touch, oth]), ((0, 0), (n + 8, n + 8), (n + 8, n + 8)))
        yy_, xx_ = np.mgrid[-n:n + 1, -n:n + 1]
        disc = yy_ * yy_ + xx_ * xx_ <= n * n
        n_small = int(reach_px)
        small = yy_ * yy_ + xx_ * xx_ <= n_small * n_small
        best = None                                             # the piece moved off the others (lying over them)
        best_t = None                                           # the edge touching them the most (as near as before)
        t0 = o0 = None
        for deg in sorted(np.arange(-turn_max, turn_max + 0.5, 1.0), key=abs):
            t = math.radians(float(deg))
            c_, s_ = math.cos(t), math.sin(t)

            def go(y_, x_):
                X = cx + c_ * (x_ - cx) - s_ * (y_ - cy)
                Y = cy + s_ * (x_ - cx) + c_ * (y_ - cy)
                return np.round(Y).astype(np.int64), np.round(X).astype(np.int64)
            Ye, Xe = go(ey, ex)
            Yp, Xp = go(py, px)
            y0, x0 = min(Ye.min(), Yp.min()), min(Xe.min(), Xp.min())
            y1, x1 = max(Ye.max(), Yp.max()) + 1, max(Xe.max(), Xp.max()) + 1
            kh, kw = y1 - y0, x1 - x0
            Ke = np.zeros((kh, kw), np.float32)
            Kp = np.zeros((kh, kw), np.float32)
            Ke[Ye - y0, Xe - x0] = 1.0
            Kp[Yp - y0, Xp - x0] = 1.0
            a0, b0 = y0 - n + n + 8, x0 - n + n + 8               # the padded maps' window for shifts -n..n
            if a0 < 0 or b0 < 0 or a0 + kh + 2 * n > P.shape[1] or b0 + kw + 2 * n > P.shape[2]:
                continue
            win = P[:, a0:a0 + kh + 2 * n, b0:b0 + kw + 2 * n]
            con = fftconvolve(win[0], Ke[::-1, ::-1], mode="valid")
            ovr = fftconvolve(win[1], Kp[::-1, ::-1], mode="valid") / max(float(Kp.sum()), 1.0)
            npts = float(Kp.sum())
            val = con - ovr * npts                              # each cell over another piece costs a touching one
            if deg == 0.0:
                t0, o0, v0 = float(con[n, n]), float(ovr[n, n]), float(val[n, n])
            ok = disc & (ovr <= (o0 if o0 is not None else ovr[n, n]) + 0.002)
            if not ok.any():
                continue
            if lying_over:
                c2 = np.where(ok, val, -np.inf)
                i_, j_ = np.unravel_index(int(np.argmax(c2)), c2.shape)
                if best is None or c2[i_, j_] > best[0] + 0.5:
                    best = (float(c2[i_, j_]), float(i_ - n), float(j_ - n), float(deg), float(con[i_, j_]),
                            float(ovr[i_, j_]))
            if abs(deg) <= CLOSE_TURN:
                okt = ok & small
                if okt.any():
                    c3 = np.where(okt, con, -np.inf)
                    i_, j_ = np.unravel_index(int(np.argmax(c3)), c3.shape)
                    if best_t is None or c3[i_, j_] > best_t[4] + 0.5:
                        best_t = (float(val[i_, j_]), float(i_ - n), float(j_ - n), float(deg), float(con[i_, j_]),
                                  float(ovr[i_, j_]))
        if t0 is None:
            continue
        tries = []                                              # the edge touching clearly more, then moved off
        if best_t is not None and best_t[4] >= CLOSE_GAIN * max(t0, 1.0) and best_t[1:4] != (0.0, 0.0, 0.0):
            tries.append((best_t, False))
        if (best is not None and o0 > CLOSE_OVER and best[5] <= o0 / 2.0 and best[0] > v0
                and best[1:4] != (0.0, 0.0, 0.0)):
            tries.append((best, True))
        log.debug("atlas: section %d piece %d: touching %s over %s (value %s) -> %s", it.number, b, t0, o0, v0, tries)
        for best, apart in tries:
            if _close_try(it, atlas, kinds, b, best, apart, cx, cy, g, t0, o0, d_before):
                moved = True
                d_before = None
                break
        sec = real_section(it.section)
        view = it.slide
        cover = view.piece_cover(rr, cc)
    return moved


def _close_try(it: Item, atlas: "Atlas", kinds: Optional[dict], b: int, best: tuple, apart: bool, cx: float,
               cy: float, g: int, t0: float, o0: float, d_before: Optional[float]) -> bool:
    """_close_cracks' move of piece `b` (best: (value, dy, dx, degrees, touching, over) on its grid every `g` px,
    about the grid point (cy, cx)): made, and kept unless the atlas brain Dice (tissue under another piece counted
    off it) falls more than CLOSE_LOSS (CLOSE_LOSS_APART for a piece moved off others)."""
    sec = real_section(it.section)
    view = it.slide
    if d_before is None:
        hb: dict = {}
        _arrangement_dice(it, atlas, straddle=True, kinds=kinds, hidden_out=hb)
        d_before = hb["dice"]
    state = _pieces_state(it)
    t = math.radians(best[3])
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    c_xy = np.array([cx * g, cy * g])                       # full-resolution frame (x, y)
    tt = c_xy - R @ c_xy + np.array([best[2] * g, best[1] * g])
    pieces = list(sec.pieces)
    pieces[b] = moved_piece(pieces[b], R, tt)
    sec.pieces = pieces
    it.slide, it.section = section_view(view.source, sec)
    ha: dict = {}
    _arrangement_dice(it, atlas, straddle=True, kinds=kinds, hidden_out=ha)
    d_after = ha["dice"]
    log.debug("atlas: section %d piece %d moved: Dice %.3f -> %.3f", it.number, b, d_before, d_after)
    if d_after < d_before - (CLOSE_LOSS_APART if apart else CLOSE_LOSS):
        _set_pieces_state(it, state)
        return False
    log.info("atlas: section %d: piece %d turned %.0f deg, moved %.0f um to meet the others (edge touching "
             "%d -> %d cells, over the others %.1f -> %.1f %%; Dice %.3f -> %.3f)", it.number, b, best[3],
             math.hypot(best[1], best[2]) * g * view.um_per_px, t0, best[4], 100 * o0, 100 * best[5], d_before,
             d_after)
    return True


def _pfd_eval(it: Item, cand: tuple, atlas: "Atlas", kinds: Optional[dict]) -> list:
    """pieces_from_depth's second part, for one arrangement (name, pieces' state, placement, the other reading's,
    note): its results as it is and with its pieces fitted (if they moved) - [(atlas brain Dice, name, pieces'
    state, placement, the other reading's placement, note, the share DEPTH read set right)]. `it` is left as the
    last one left it; each starts from its own state, so they may be worked out apart (_cand_task)."""
    sec = real_section(it.section)
    results = []
    name, state, pl, ot, note = cand
    for fitted in (False, True):                            # each as it is, and its pieces fitted
        _set_pieces_state(it, state)
        it.section.placement, sec.note = pl, note
        moved, o = None, ot
        if fitted:
            try:
                islands = split_islands(it) is not None        # each island of tissue a piece of its own
                alone = name == "fitted alone"
                steps_ = [fit_pieces_to_atlas(it, atlas, kinds=kinds, alone=alone)]
                # then each piece finely (on a finer grid, small shifts and turns): the coarse fit's grid and
                # its gain threshold left pieces 100-200 um short (2026-10-16, lab 8, 12, 15, 16)
                steps_.append(fit_pieces_to_atlas(it, atlas, FIT_FINE_UM, kinds, FIT_FINE_REACH_UM,
                                                  FIT_FINE_TURN, 1, alone=alone))
                steps_ = [m_ for m_ in steps_ if m_ is not None]
                moved = steps_ or None
                if moved is not None and islands and "islands of tissue set apart" not in sec.note:
                    sec.note = (sec.note + "; " if sec.note else "") + "islands of tissue set apart"
            except Exception as exc:                        # noqa: BLE001 - the arrangement as it is
                log.warning("atlas: section %d's pieces not fitted to the atlas: %s", it.number, exc)
                moved = None
            if moved is None:
                continue                                    # nothing moved: the same as unfitted
            for m_ in moved:                                # the other reading through each change of frame
                if o is not None:
                    o = _moved_placement(o, m_[0], m_[1], m_[2], it.slide.um_per_px)
            if "pieces fitted to the atlas" not in sec.note:
                sec.note = (sec.note + "; " if sec.note else "") + "pieces fitted to the atlas"
        hd: dict = {}
        d_ = _arrangement_dice(it, atlas, straddle=True, kinds=kinds, hidden_out=hd)
        results.append((d_, name, _pieces_state(it), it.section.placement, o, sec.note,
                        (_read_fit(it, atlas, kinds), hd["dice"])))
    return results


def _pfd_choose(it: Item, results: list, unsure: bool, kinds: Optional[dict],
                atlas: Optional["Atlas"] = None) -> tuple:
    """pieces_from_depth's last part: of the arrangements' results (_pfd_eval, in order), the one kept - set on `it`,
    with its note - and its (placement, the other reading's placement)."""
    sec = real_section(it.section)
    best = results[0]
    read0 = results[0][6][0]
    # A section DEPTH read nothing of sure (no tissue of a known kind to hold to): another arrangement than DEPTH's
    # own (as read, or fitted) only for a clear gain - the outline's overlap alone favored packing a frontal cap
    # over the bulbs' outlines (2026-10-17, lab 10: 0.715 against DEPTH's fitted 0.637)
    margin = FIT_UNSURE_MARGIN if unsure and not (kinds and len(kinds.get("pts", ()))) else 0.0
    # DEPTH's own (as read, fitted): the one that fits best with the tissue it hides under another piece counted as
    # off the brain (8 Dec 2026, run E AP 8.3 mm: a hemisphere 8 % under the middle piece as read, beside it fitted)
    own_best = results[0]
    for r in results[1:]:
        if r[1] == results[0][1] and r[6][1] > own_best[6][1] + 0.005:
            own_best = r
    best = own_best
    for r in results[1:]:                                       # DEPTH's, unless another fits better ...
        if r[1] == results[0][1]:
            continue
        if read0 is not None and r[6][0] is not None and r[6][0] < read0 - FIT_READ_KEEP:
            continue                                            # ... without setting what DEPTH read worse
        need = max(best[0] + 0.005, own_best[0] + max(margin, FIT_DEPTH_KEEP))
        if r[0] > need:
            best = r
    d, name, state, pl, ot, note, _rf = best
    _set_pieces_state(it, state)
    it.section.placement, sec.note = pl, note
    if atlas is not None and "pieces fitted to the atlas" in note:   # the pieces kept: cracks between them closed
        try:
            if _close_cracks(it, atlas, kinds):
                sec = real_section(it.section)
                sec.note = note = (sec.note + "; " if sec.note else "") + "cracks between pieces closed"
        except Exception as exc:                                # noqa: BLE001 - the pieces as they are
            log.warning("atlas: section %d's cracks not closed: %s", it.number, exc)
    if name != results[0][1]:                                   # not as DEPTH set the pieces: say how instead
        sec.note = (sec.note + "; " if sec.note else "") + {
            "as they lay": "pieces kept as they lay (they fit the atlas better)",
            "as they lay, by the largest piece": "placed by its largest piece, pieces as they lay (they fit the "
                                                 "atlas better)",
            "cut apart, by the largest piece": "placed by its largest piece (it fits the atlas better)",
            "fitted alone": "set by its outline, kind and structure against the atlas (DEPTH unsure)"}[name]
    if len(results) > 1:
        log.info("atlas: section %d placed %s%s (atlas brain Dice %s)", it.number, name,
                 ", its pieces fitted" if "pieces fitted to the atlas" in note else "",
                 " / ".join(f"{r[1]}{' fitted' if 'fitted' in r[5] else ''} {r[0]:.3f}" for r in results))
    return pl, ot


def _largest_piece_placement(entry: dict, upx: float) -> Optional[Placement]:
    """The placement DEPTH's reading of a section's largest piece gives (None for a section read as one piece)."""
    pieces = entry.get("pieces", [])
    if "_debug" not in entry or len(pieces) < 2:
        return None
    pts = _depth_piece_points(entry)
    j0 = max(pts, key=lambda j: len(pts[j]))
    return placement_from_quicknii(pieces[j0]["anchoring"], entry["width"], entry["height"], upx, "DEPTH")


def _pieces_state(it: Item) -> tuple:
    sec = real_section(it.section)
    return ([Piece.from_dict(p.to_dict()) for p in sec.pieces], tuple(sec.frame) if sec.frame is not None else None)


def _set_pieces_state(it: Item, state: tuple) -> None:
    sec = real_section(it.section)
    sec.pieces = [Piece.from_dict(p.to_dict()) for p in state[0]]
    sec.frame = state[1]
    src = it.slide.source if isinstance(it.slide, PiecedSlide) else it.slide
    it.slide, it.section = section_view(src, sec)


def _depth_arrangement(it: Item, entry: dict, upx: float) -> tuple:
    """A section's placement from DEPTH's reading of it, each of its pieces where DEPTH read it: (placement, the
    alternative reading's placement or None). When DEPTH reads every piece where the section's one placement puts
    it, that placement. Otherwise each piece is placed by its own reading - by setting it into the frame where that
    reading puts it relative to the largest piece (all of a section's pieces lie on its one cutting plane, so they
    differ only in the plane: a turn, a shift, a mirror), touching pieces cut apart first - and the section takes the
    largest piece's placement. No second reading is needed: the frame then shows each piece where DEPTH read it."""
    anch, alt = entry["anchoring"], entry.get("alternative") or {}
    alt_anch = alt.get("anchoring")

    def place(a):
        return placement_from_quicknii(a, entry["width"], entry["height"], upx, "DEPTH")

    plain = (place(anch), place(alt_anch) if alt_anch is not None else None)
    pieces = entry.get("pieces", [])
    if "_debug" not in entry or len(pieces) < 2:
        return plain
    pts = _depth_piece_points(entry)
    total = sum(len(P) for P in pts.values())
    big = [j for j, P in pts.items() if len(P) >= max(8, SPREAD_MIN_SHARE * total)]
    if len(big) < 2:
        return plain
    j0 = max(big, key=lambda j: len(pts[j]))
    A0 = _qn_affine(pieces[j0]["anchoring"], entry["width"], entry["height"])
    far = []
    for j in big:
        X = np.column_stack([pts[j], np.ones(len(pts[j]))])
        A_ = _qn_affine(pieces[j]["anchoring"], entry["width"], entry["height"])
        if j != j0 and float(np.median(np.linalg.norm(X @ A0 - X @ A_, axis=1))) * QUICKNII_UM > REPOSE_UM:
            far.append(j)
    if not far:                                                  # the pieces read where one placement puts them
        return plain
    sec = real_section(it.section)
    alt_pieces = alt.get("pieces", [])
    main = place(pieces[j0]["anchoring"])
    other = None
    if alt_anch is not None:
        other = place(alt_pieces[j0]["anchoring"] if len(alt_pieces) == len(pieces) else alt_anch)
    before = ([Piece.from_dict(q.to_dict()) for q in sec.pieces], tuple(sec.frame))
    cut = split_touching_pieces(it, entry) is not None
    sec = real_section(it.section)
    old_frame = tuple(sec.frame) if sec.frame else (sec.box[2] - sec.box[0], sec.box[3] - sec.box[1])
    moved = repose_pieces_from_depth(it, entry) if len(sec.pieces) >= 2 else None
    if moved is not None and frame_overlap(it.slide) > OVERLAP_MAX:
        # pieces never overlap on a slide, so DEPTH misread at least one of them (2026-10-14, lab section 11: a
        # frontal cortex half read across the midline, over its other half): not set so
        log.info("atlas: section %d's pieces as DEPTH read them would overlap: left as they were", it.number)
        moved = None
        cut = True                                               # put back what was before (cuts included)
    notes = []
    if moved is None:                                            # not set apart: as it was, the largest piece's
        if cut or [q.to_dict() for q in sec.pieces] != [q.to_dict() for q in before[0]]:
            sec.pieces, sec.frame = before
            src = it.slide.source if isinstance(it.slide, PiecedSlide) else it.slide
            it.slide, it.section = section_view(src, sec)
        notes.append("placed by its largest piece (pieces read apart)")
    else:
        _old, shift = moved
        um = it.slide.um_per_px
        main = _moved_placement(main, old_frame, tuple(sec.frame), shift, um)
        if other is not None:
            other = _moved_placement(other, old_frame, tuple(sec.frame), shift, um)
        notes += (["touching pieces cut apart"] if cut else []) + ["pieces set as DEPTH read them"]
        log.info("atlas: section %d's pieces set as DEPTH read them", it.number)
    for t in notes:
        if t not in sec.note:
            sec.note = (sec.note + "; " if sec.note else "") + t
    return main, other


def _note_unsure(it: Item, entry: dict) -> None:
    """Note in the section's list entry what DEPTH was unsure of (its pieces' own error scale, DEPTH 0.2.2+): a piece
    placed by its outline, a piece read unsure and left as read - the ones to check by eye."""
    pieces = entry.get("pieces", [])
    notes = []
    if any(p.get("placed_by_outline") and p.get("face_down") for p in pieces):
        notes.append("a piece read unsure, placed face down by its outline: check it")
    elif any(p.get("placed_by_outline") for p in pieces):
        notes.append("a piece read unsure, placed by its outline")
    if any(p.get("unsure") and not p.get("placed_by_outline") for p in pieces) or (entry.get("unsure") and
                                                                                    len(pieces) < 2):
        notes.append("read unsure: check it")
    sec = real_section(it.section)
    for t in notes:
        if t not in sec.note:
            sec.note = (sec.note + "; " if sec.note else "") + t


# Processes for the per-section fit (fit_pieces_to_atlas through pieces_from_depth): 1 here (threads), 0 = automatic
# (half the cores, at most 6). The fit is numpy and scipy on small arrays, the interpreter held for much of it: on
# the microscope PC 47 sections took 26.6 s on one thread and still 15-16 s on six. The application sets 0
# (gui.main); a script that sets it must start with `if __name__ == "__main__":` (DEPTH_WORKERS).
FIT_PROCESSES = 1
_FIT_POOL = None
_ONE_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_FIT_POOL_LOCK = threading.Lock()


_SHARED_MASKS: list = []


def _depth_shares_masks() -> bool:
    """Whether the DEPTH in use maps its atlas masks from files every process shares (place._padded_masks): each of
    the fit's processes then holds ~0.2 GB, not ~0.5 (2 x 154 MB of masks its own)."""
    if not _SHARED_MASKS:
        try:
            from depth_registration import place as DP          # noqa: PLC0415, N812
            _SHARED_MASKS.append(callable(getattr(DP, "_padded_masks", None)))
        except Exception:                                       # noqa: BLE001 - no DEPTH: nothing held
            _SHARED_MASKS.append(False)
    return _SHARED_MASKS[0]


def _fit_processes() -> int:
    if FIT_PROCESSES == 1:
        return 1
    if FIT_PROCESSES:
        return FIT_PROCESSES
    cpus = os.cpu_count() or 2
    # two thirds of the CPU's threads, at most 8, where DEPTH's masks are shared: run E on the 12-thread mini PC 21.9
    # -> 21.0 s from placing to the brain in 3D, 10 and 12 no better (2026-10-21); else half, at most 6 - with each
    # worker holding its own masks, 8 left the 3-D rebuild short of memory (3.7 -> 7 s)
    if _depth_shares_masks():
        n = max(1, min(16, cpus * 2 // 3))
        if n > 8:
            # more than 8 on a CPU of more than 12 threads, where memory allows (a worker holds ~0.7 GB, and the
            # rebuild needs its own after): 58 sections on 24 threads, 8 / 12 / 16 processes: the fits 4.8 / 3.7 /
            # 3.3 s, Snap all 6.3 / 4.8 / 4.3 s, the placements the same (6 Dec 2026)
            free = available_memory()
            if free is not None:
                n = max(8, min(n, int(free // 1.5e9)))
        return n
    return max(1, min(6, cpus // 2))


def fit_pool(start: bool = True):
    """The fit's worker processes (FIT_PROCESSES), started once and kept: None for threads. `start`: start them if
    they are not (they load this module and the atlas loops - a few seconds, best spent ahead: warm_fit_pool)."""
    global _FIT_POOL
    n = _fit_processes()
    if n < 2:
        return None
    with _FIT_POOL_LOCK:
        if _FIT_POOL is None and start:
            import multiprocessing as mp                          # noqa: PLC0415
            from concurrent.futures import ProcessPoolExecutor    # noqa: PLC0415
            # One BLAS thread a worker (set in the environment they start with: they load numpy at once). Each
            # worker's OpenBLAS ran two threads that spin while they wait, against the other workers': Snap all
            # on run E 10-12 s at 100 s of CPU, against 3.6-4.4 s at 20 s with one (2026-10-18).
            was = {k: os.environ.get(k) for k in _ONE_THREAD_ENV}
            os.environ.update({k: "1" for k in _ONE_THREAD_ENV})
            try:
                _FIT_POOL = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_fit_worker_init)
                for _ in range(n):                                # each worker started (and warmed) now
                    _FIT_POOL.submit(_fit_worker_ping)
            finally:
                for k, v in was.items():                          # this process's own as they were
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        return _FIT_POOL


def warm_fit_pool() -> None:
    """Start the fit's worker processes now, if the fit runs in processes: they are ready by the time it is
    needed (the application: when a scan that ends in the atlas starts)."""
    try:
        fit_pool(True)
    except Exception as exc:                                    # noqa: BLE001 - the fit then starts them itself
        log.debug("atlas: the fit's processes not started ahead: %s", exc)


def release_fit_pool() -> None:
    """Let the fit's worker processes go now, waiting for them to end (their memory back) - when they are idle and
    memory is short (the 3-D rebuild). fit_pool() starts them again when wanted."""
    global _FIT_POOL
    with _FIT_POOL_LOCK:
        pool, _FIT_POOL = _FIT_POOL, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)
        log.info("atlas: the fit's worker processes let go (memory for the 3D rebuild)")


def _drop_fit_pool() -> None:
    global _FIT_POOL
    with _FIT_POOL_LOCK:
        pool, _FIT_POOL = _FIT_POOL, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def _fit_worker_init() -> None:
    _end_with_parent()
    try:
        warm_kernels()
    except Exception:                                           # noqa: BLE001 - numpy instead
        pass
    try:                                                        # DEPTH's fits too run here (_DepthPool)
        import depth_registration.place  # noqa: F401,PLC0415
    except Exception:                                           # noqa: BLE001 - no DEPTH: nothing to load
        pass
    try:                                                        # what the face-down step and the snap import:
        import scipy.signal  # noqa: F401,PLC0415               # 0.7 s in each worker's first pair, on the way
        import scipy.stats  # noqa: F401,PLC0415                # to the 3-D brain (2026-10-20)
        import PIL.ImageDraw  # noqa: F401,PLC0415              # (the snap's outlines: _hull_mask)
    except Exception:                                           # noqa: BLE001 - imported when first used
        pass


class _DepthPool:
    """DEPTH's per-call pool (depth_registration.place._worker_pool: started, used for one map and shut down on
    every placement - 1.3 s of 4.8 on the microscope PC) served by the fit's processes instead: each of its jobs
    run there after DEPTH's own worker start-up (_init_worker, with the settings it would have been given), so the
    same functions on the same arguments in the same settings: the same results."""

    def __init__(self, pool, init: tuple):
        self.pool, self.init = pool, init

    def map(self, fn, iterable):
        args = list(iterable)
        one = self._by_section(fn, args)
        if one is not None:
            return one
        return self.pool.map(_depth_job, [(self.init, fn, a) for a in args])

    def _by_section(self, fn, args: list) -> Optional[list]:
        """DEPTH's per-section fits (make_entries: each section on its own) as DEPTH hands them out - a fixed share
        of the sections for each process, one job each - sent a section a job instead, the largest first: each
        process takes the next as it is free (2026-10-20, run E: 2.9 s for 9.4 s of work on 6, the share with the
        pieced sections the last). The same entries, in DEPTH's shares and order. None for any other job."""
        try:
            from depth_registration import place as DP          # noqa: PLC0415, N812
        except Exception:                                       # noqa: BLE001
            return None
        if fn is not getattr(DP, "_make_entries_w", None) or not args or not all(
                isinstance(a, tuple) and len(a) >= 1 and isinstance(a[0], list) for a in args):
            return None

        def cost(j):
            sec = args[j[0]][0][j[1]]
            raw = sec.get("raw6") if isinstance(sec, dict) else None
            return float(getattr(raw, "size", 0) or 0)
        jobs = [(p, q) for p, a in enumerate(args) for q in range(len(a[0]))]
        futures = {j: self.pool.submit(_depth_job, (self.init, fn, (args[j[0]][0][j[1]:j[1] + 1],) + args[j[0]][1:]))
                   for j in sorted(jobs, key=cost, reverse=True)}
        return [[e for q in range(len(a[0])) for e in futures[(p, q)].result()] for p, a in enumerate(args)]

    def shutdown(self, *a, **k) -> None:                        # the fit's processes stay
        pass


def _depth_job(job):
    init, fn, args = job
    from depth_registration import place as DP                  # noqa: PLC0415, N812
    DP._init_worker(*init)
    return fn(args)


class _depth_in_fit_pool:
    """While it lasts, DEPTH's placement uses the fit's processes for its own (_DepthPool), where they run and
    DEPTH's pool is what this DEPTH version has (else it is left alone)."""

    def __init__(self, D):
        self.DP = getattr(D, "place", None)
        self.orig = None

    def __enter__(self):
        DP = self.DP
        pool = fit_pool()
        if pool is None or DP is None or not all(hasattr(DP, a) for a in ("_worker_pool", "_init_worker",
                                                                         "_settings")):
            return self
        self.orig = DP._worker_pool
        cpus = getattr(DP, "cpu_count", os.cpu_count)

        def kept(n, threads, folder=None):
            t = threads or max(1, min(4, (cpus() or 1) // n))       # as DEPTH's own
            return _DepthPool(pool, (DP._settings(), t, folder))
        DP._worker_pool = kept
        return self

    def __exit__(self, *exc):
        if self.orig is not None:
            self.DP._worker_pool = self.orig
        return False


def _end_with_parent() -> None:
    """A worker process ends when the program that started it has gone, however it went: a program ended from
    the Task Manager (after it seemed stuck) left its 8 workers running, holding 1.4 GB, until the computer was
    restarted (2026-12-07)."""
    import multiprocessing as mp                                # noqa: PLC0415
    parent = mp.parent_process()
    if parent is None:
        return

    def watch():
        from multiprocessing.connection import wait             # noqa: PLC0415
        wait([parent.sentinel])
        os._exit(0)
    threading.Thread(target=watch, name="end-with-parent", daemon=True).start()


def _fit_worker_ping() -> int:
    return os.getpid()


_WORKER_SLIDES: dict = {}
_WORKER_ATLASES: dict = {}


def _fit_settings() -> dict:
    """This module's plain settings (upper-case names), for the fit's workers: as they are here, now."""
    return {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")
            and isinstance(v, (bool, int, float, str, tuple, np.ndarray))}


def _fit_task(task: dict) -> dict:
    """In a fit worker: one section's settle (pieces_from_depth) as place_items_depth does it, from its section's
    record, the slide's files, DEPTH's entry and the reading's parts tissue_kinds uses; returns the section as it
    left it, the other reading's placement and the log lines it wrote."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    atlas = _worker_atlas(task["atlas"]) if task["atlas"] else None
    it = _worker_item(task)
    lines = []

    class _Keep(logging.Handler):
        def emit(self, record):
            lines.append((record.levelno, record.getMessage()))
    h = _Keep()
    log.addHandler(h)
    level0, prop0 = log.level, log.propagate
    log.setLevel(task["log_level"])
    log.propagate = False                                       # the lines go back to the application's log
    try:
        brain = fit_atlas(atlas)
        kinds = None
        if brain is not None and task["reading"] is not None:
            try:
                kinds = tissue_kinds(it, task["reading"], task["upx"], brain)
            except Exception as exc:                            # noqa: BLE001 - fitted to the brain alone
                log.debug("atlas: section %d's tissue not told apart: %s", it.number, exc)
        pl, alt = pieces_from_depth(it, task["entry"], task["upx"], brain, kinds)
    finally:
        log.removeHandler(h)
        log.setLevel(level0)
        log.propagate = prop0
    return {"section": real_section(it.section).to_dict(), "placement": pl.to_dict() if pl is not None else None,
            "alt": alt.to_dict() if alt is not None else None, "log": lines}


def _setup_task(task: dict) -> dict:
    """In a fit worker: a section's arrangements to try (_pfd_setup), as _fit_task would before trying them - each
    then tried in a task of its own (_cand_task); or, with nothing to choose, its placement as _fit_task returns
    it."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    atlas = _worker_atlas(task["atlas"]) if task["atlas"] else None
    it = _worker_item(task)
    brain = fit_atlas(atlas)
    kinds = None
    if brain is not None and task["reading"] is not None:
        try:
            kinds = tissue_kinds(it, task["reading"], task["upx"], brain)
        except Exception as exc:                                # noqa: BLE001 - fitted to the brain alone
            log.debug("atlas: section %d's tissue not told apart: %s", it.number, exc)
    done, got = _pfd_setup(it, task["entry"], task["upx"], brain)
    if done is not None:
        pl, alt = done
        return {"done": True, "section": real_section(it.section).to_dict(),
                "placement": pl.to_dict() if pl is not None else None,
                "alt": alt.to_dict() if alt is not None else None}
    cands, unsure = got
    return {"done": False, "unsure": bool(unsure), "kinds": kinds, "record": _item_task(it),
            "cands": [_cand_ser(c) for c in cands]}


def _state_ser(state: tuple) -> tuple:
    return ([p.to_dict() for p in state[0]], None if state[1] is None else list(state[1]))


def _state_de(ser: tuple) -> tuple:
    return ([Piece.from_dict(d) for d in ser[0]], None if ser[1] is None else tuple(ser[1]))


def _cand_ser(c: tuple) -> tuple:
    name, state, pl, ot, note = c
    return (name, _state_ser(state), pl.to_dict() if pl is not None else None,
            ot.to_dict() if ot is not None else None, note)


def _cand_de(c: tuple) -> tuple:
    name, state, pl, ot, note = c
    return (name, _state_de(state), Placement.from_dict(pl) if pl is not None else None,
            Placement.from_dict(ot) if ot is not None else None, note)


def _cand_task(task: dict) -> dict:
    """In a fit worker: one arrangement of a section tried (_pfd_eval) - its results, as pieces_from_depth keeps
    them, and the log lines it wrote."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    brain = fit_atlas(_worker_atlas(task["atlas"]))
    it = _worker_item(task)
    lines = []

    class _Keep(logging.Handler):
        def emit(self, record):
            lines.append((record.levelno, record.getMessage()))
    h = _Keep()
    log.addHandler(h)
    level0, prop0 = log.level, log.propagate
    log.setLevel(task["log_level"])
    log.propagate = False
    try:
        res = _pfd_eval(it, _cand_de(task["cand"]), brain, task["kinds"])
    finally:
        log.removeHandler(h)
        log.setLevel(level0)
        log.propagate = prop0
    return {"results": [(float(d), name, _state_ser(st), pl.to_dict() if pl is not None else None,
                         o.to_dict() if o is not None else None, note, rf)
                        for d, name, st, pl, o, note, rf in res], "log": lines}


def _fit_in_processes(pool, use: list, found: dict, upxs: dict, reading_of: dict, brain: "Atlas",
                      progress=None) -> list:
    """settle_one of place_items_depth for every section, in the fit's processes: [(entry, alternative), None (no
    entry) or "again" (a worker could not do it: for the caller)], each section's pieces, frame, note and placement
    set as the fit left them. progress(done, total) as each section's fit comes back."""
    tasks = []
    settings = _fit_settings()
    level = log.getEffectiveLevel()
    for it in use:
        s = found.get(it.number)
        if s is None:
            tasks.append(None)
            continue
        r = reading_of.get(it.number)
        rd = None
        if isinstance(r, dict) and r.get("pred") and "cells" in r and "M" in r:
            rd = {"pred": {k: r["pred"][k] for k in ("ccf", "log_b") if k in r["pred"]}, "cells": r["cells"],
                  "M": r["M"]}
        tasks.append({**_item_task(it), "settings": settings, "atlas": str(brain.folder), "entry": s,
                      "upx": upxs[it.number], "reading": rd, "log_level": level})
    # the longest first (a section DEPTH read in pieces is fitted in several arrangements: about 2 s against 0.1),
    # so that none is left running alone at the end
    def cost(k):
        t = tasks[k]
        return 0.0 if t is None else (len(t["entry"].get("pieces", [])) + len(t["section"].get("pieces") or [])
                                      + 1.0) * float(t["section"].get("area_mm2") or 1.0)
    # A section in pieces is tried in several arrangements, one after another in one worker: one such section was
    # 54 s of a 63-s fit, the other workers idle (2026-10-20). Its arrangements are made first (_setup_task, all
    # such sections at once), then each is tried in a task of its own (_cand_task), and the best chosen here
    # (_pfd_choose) - the same results as in one worker, in the same order.
    def pieced(t):
        return t is not None and (len(t["entry"].get("pieces", [])) >= 2 or len(t["section"].get("pieces") or []) >= 2)
    split = {k: pool.submit(_setup_task, tasks[k]) for k in sorted(range(len(tasks)), key=cost, reverse=True)
             if pieced(tasks[k])}
    # the sections fitted whole (a tenth of a second or so each) sent now too: they take the workers the makings
    # leave idle, rather than waiting for the last making (run E: 0.9 s, 7 makings on 6 workers)
    futures = [None] * len(tasks)
    for k in sorted(range(len(tasks)), key=cost, reverse=True):
        if tasks[k] is not None and not pieced(tasks[k]):
            futures[k] = pool.submit(_fit_task, tasks[k])
    setups = {}
    for k, f in split.items():
        try:
            setups[k] = f.result()
        except Exception as exc:                                # noqa: BLE001 - the whole section in one task
            log.debug("atlas: section %d's arrangements not made in a worker: %s", use[k].number, exc)
    jobs = []                                                   # (cost, k, arrangement index or None)
    for k, t in enumerate(tasks):
        if t is None:
            continue
        su = setups.get(k)
        if su is None or su.get("done"):
            if su is None and futures[k] is None:               # (a making that failed: the section whole)
                jobs.append((cost(k), k, None))
            continue
        for q, c in enumerate(su["cands"]):                     # each arrangement about its share of the section
            jobs.append((cost(k) / max(1, len(su["cands"])), k, q))
    cand_futures: dict = {}
    for _c, k, q in sorted(jobs, key=lambda j_: -j_[0]):
        if q is None:
            futures[k] = pool.submit(_fit_task, tasks[k])
        else:
            su = setups[k]
            cand_futures[(k, q)] = pool.submit(_cand_task, {**su["record"], "settings": settings, "atlas": tasks[k]["atlas"],
                                                            "cand": su["cands"][q], "kinds": su["kinds"],
                                                            "log_level": level})
    if progress is not None:
        n_all, done_n, lock = sum(t is not None for t in tasks), [0], threading.Lock()
        n_cands = {}
        for (k, _q) in cand_futures:
            n_cands[k] = n_cands.get(k, 0) + 1
        left = dict(n_cands)

        def tick(_f, k=None):
            with lock:
                if k is not None:                               # a section in arrangements: when its last is back
                    left[k] -= 1
                    if left[k] > 0:
                        return
                done_n[0] += 1
                k_ = done_n[0]
            progress(k_, n_all)
        progress(0, n_all)
        for k, su in setups.items():
            if su.get("done"):
                tick(None)
        for f in futures:
            if f is not None:
                f.add_done_callback(tick)
        for (k, _q), f in cand_futures.items():
            f.add_done_callback(lambda f_, k=k: tick(f_, k))
    out = []
    for k, (it, f) in enumerate(zip(use, futures)):
        su = setups.get(k)
        if su is not None:                                      # made in arrangements, or nothing to choose
            s = found[it.number]
            try:
                if su.get("done"):
                    back = Section.from_dict(su["section"])
                    sec = real_section(it.section)
                    sec.pieces, sec.frame, sec.note = back.pieces, back.frame, back.note
                    src = it.slide.source if isinstance(it.slide, PiecedSlide) else it.slide
                    it.slide, it.section = section_view(src, sec)
                    it.section.placement = (Placement.from_dict(su["placement"]) if su["placement"] is not None
                                            else None)
                    alt = Placement.from_dict(su["alt"]) if su["alt"] is not None else None
                else:
                    results = []
                    for q in range(len(su["cands"])):
                        got = cand_futures[(k, q)].result()
                        for level_, msg in got["log"]:
                            log.log(level_, "%s", msg)
                        for d, name, st, pl, o, note, rf in got["results"]:
                            results.append((d, name, _state_de(st), Placement.from_dict(pl) if pl is not None
                                            else None, Placement.from_dict(o) if o is not None else None, note, rf))
                    it.section.placement, alt = _pfd_choose(it, results, su["unsure"], su["kinds"], brain)
            except Exception as exc:                            # noqa: BLE001 - this section here instead
                log.debug("atlas: section %d's fit not done in the workers: %s", it.number, exc)
                out.append("again")
                continue
            _note_unsure(it, s)
            out.append((s, alt))
            continue
        if f is None:
            out.append(None)
            continue
        try:
            got = f.result()
        except Exception as exc:                                # noqa: BLE001 - this section here instead
            log.debug("atlas: section %d's fit not done in a worker: %s", it.number, exc)
            out.append("again")
            continue
        for level_, msg in got["log"]:
            log.log(level_, "%s", msg)
        sec = real_section(it.section)
        back = Section.from_dict(got["section"])
        sec.pieces, sec.frame, sec.note = back.pieces, back.frame, back.note
        src = it.slide.source if isinstance(it.slide, PiecedSlide) else it.slide
        it.slide, it.section = section_view(src, sec)
        it.section.placement = Placement.from_dict(got["placement"]) if got["placement"] is not None else None
        alt = Placement.from_dict(got["alt"]) if got["alt"] is not None else None
        s = found[it.number]
        _note_unsure(it, s)
        out.append((s, alt))
    return out


STRAY_SHARE = 0.5                 # a section under this x its slide's median area ...
STRAY_BEHIND_UM = 4000.0          # ... that DEPTH reads off the series line, where its neighbors lie behind the bulbs
STRAY_UNION_SHARE = 1.2           # ... joins only where the two together are no bigger than this x the median: the
                                  # section a piece came off is short of it (19 Oct 16:56 slot 4: a whole small
                                  # section beside a full one, 1.42 x, was joined; 2026-11-05)


def _series_outliers(D, readings: dict, series: str, direction: int, spacing_um: float) -> Optional[set]:
    """The section numbers DEPTH's placement (place_readings) flags as off the series line - its series step's own
    flags, set before and apart from the per-section fits, so worked out without those (most of the time:
    2026-11-04, 29 Oct scan, 2.8 s -> 0.3 s). None where this DEPTH's insides are not as expected, or a reading
    is another version's (place_readings then says why)."""
    import inspect                                              # noqa: PLC0415
    DP = getattr(D, "place", None)
    if DP is None or not all(hasattr(DP, a) for a in ("series_step", "place_readings", "_PLACE_LOCK", "_MASK_DIR",
                                                       "_models", "_version", "MODEL_VERSION")):
        return None
    try:
        dflt = inspect.signature(DP.place_readings).parameters
        outlier_ap, share_scale = dflt["outlier_ap"].default, dflt["share_scale"].default
        version, model = DP._version(), DP.MODEL_VERSION
        secs = []
        for nr, r in readings.items():                          # as place_readings takes them
            made = r.get("depth", {})
            if made.get("version", version) != version or made.get("model_version", model) != model:
                return None
            s = {key: v for key, v in r.items() if key != "depth"}
            s["nr"] = nr
            secs.append(s)
        folder = DP._models(None)
        with DP._PLACE_LOCK:
            DP._MASK_DIR[0] = folder
            DP.series_step(secs, series, outlier_ap, share_scale, direction, spacing_um)
    except Exception as exc:                                    # noqa: BLE001 - the whole placement instead
        log.debug("atlas: the series step alone failed (%s): DEPTH's whole placement instead", exc)
        return None
    return {s["nr"] for s in secs if s.get("series_outlier")}


def stray_joins(items: list, channel: str, series: str = "order", spacing_um: float = 0.0,
                direction: int = 0) -> list:
    """Pieces taken for sections of their own that belong to the section beside them: [(the piece's item, the
    item it joins)]. A section under STRAY_SHARE x its slide's median area that DEPTH's series step flags as off
    the series line (a lone hemisphere flap read alone looks like an olfactory bulb), where its neighbors in the
    series (up to two each side, not themselves off the line) read behind STRAY_BEHIND_UM - not among the bulbs,
    where small sections are real - joins the section nearest it on its slide (a flap stays by its section), if
    the two together are no bigger than STRAY_UNION_SHARE x the slide's median (the section it came off is short
    of it; a whole small section beside a full one stays its own).
    From the kept readings (depth_readings) and a quick series step; [] for series "none" or a DEPTH without the
    two steps. On the choice sets (slide model v6): the lab's 8 boxed slides 114 -> 116 of 116 exact, Allen
    slides 1797 -> 1796 of 1813; held-out real slides once, 64 -> 65 of 76, no false join added (2026-11-04)."""
    import depth_registration as D                              # noqa: PLC0415, N812
    use = [it for it in items if it.section.enabled]
    steps = _depth_steps(D)
    if series == "none" or steps is None or len(use) < 3:
        return []
    readings = {it.number: r for it, (r, _upx) in zip(use, depth_readings(use, channel))}
    args = dict(series="rules", direction=direction, spacing_um=spacing_um if series == "spacing" else 0.0)
    off = _series_outliers(D, readings, **args)
    if off is None:                                             # DEPTH's whole placement, its flags read off it
        workers = _depth_workers(len(use))                      # (its fits in the fit's processes where they run)
        try:
            with _depth_in_fit_pool(D):
                res = steps["place"](dict(readings), linear_fit=False, workers=workers, **args)
        except TypeError:                                        # a DEPTH without the quick look
            res = steps["place"](dict(readings), **args)
        off = {s["nr"] for s in res["slices"] if s.get("series_outlier")}
    if not off:
        return []
    order = sorted(use, key=lambda it: it.number)
    on_line = [it for it in order if it.number not in off]
    joins = []
    for it in order:
        if it.number not in off:
            continue
        same = [o for o in use if o.slide_index == it.slide_index]
        sec = real_section(it.section)
        med = float(np.median([real_section(o.section).area_mm2 for o in same])) if same else 0.0
        if len(same) < 3 or sec.area_mm2 >= STRAY_SHARE * med:
            continue
        nb = [o for o in on_line if o.number < it.number][-2:] + [o for o in on_line if o.number > it.number][:2]
        if not nb or np.median([readings[o.number]["plane"]["ap_c"] for o in nb]) <= STRAY_BEHIND_UM:
            continue
        r0, c0, r1, c1 = sec.box
        cy, cx = sec.centre_px

        def gap(o):                                             # between the boxes; boxes that meet: centers
            q0, p0, q1, p1 = real_section(o.section).box
            oy, ox = real_section(o.section).centre_px
            return math.hypot(max(0, q0 - r1, r0 - q1), max(0, p0 - c1, c0 - p1)), math.hypot(oy - cy, ox - cx)
        others = [o for o in same if o is not it and o.number not in {a.number for a, _ in joins}]
        if others:
            to = min(others, key=gap)
            # a piece goes back to a section short of it: not into a whole one (a small section of its own)
            if sec.area_mm2 + real_section(to.section).area_mm2 <= STRAY_UNION_SHARE * med:
                joins.append((it, to))
    return joins


def _depth_workers(n: int) -> int:
    """Processes for DEPTH's per-section fits over `n` sections (its `workers`)."""
    cpus = os.cpu_count() or 1                                   # 47 sections, 12 threads: 7.0 s on 2, 5.7 on 4
    workers = DEPTH_WORKERS or (4 if cpus >= 8 else 2 if cpus >= 4 else 1)
    if fit_pool(start=False) is not None:                        # DEPTH's fits in the fit's processes, all of them
        workers = max(workers, _fit_processes())
    return 1 if n < 8 else workers                               # a process's start costs more than it saves


def place_items_depth(items: list, channel: str, series: str = "order", spacing_um: float = 0.0, progress=None,
                      direction: int = 0, threads: int = 0, atlas: Optional["Atlas"] = None,
                      fit: bool = True, step=None) -> tuple:
    """Place the enabled sections of a coronal series with DEPTH, all at once; returns (how many were placed,
    [DepthFlag]). Each section goes in on its own (whatever else reaches into its box blanked) and may lie at
    any angle and in pieces: DEPTH stands it upright itself. Its reading is face up (seen from the front);
    detect_face_down() decides which sections really lie face down, as after any placement.

    `series`: "none" places each section on its own; "order" puts the series on one cutting angle and its
    positions on a robust line in section number; "spacing" also fixes the line's slope to `spacing_um` per
    number. `direction` +1 / -1: the way the numbers run is known (+1: section 1 at the front)."""
    import depth_registration as D                              # noqa: PLC0415, N812
    use = [it for it in items if it.section.enabled]
    if not use:
        return 0, []
    if len({it.number for it in use}) < len(use):
        raise ValueError("two sections of the series have the same number")
    mode = "none" if series == "none" else "rules"
    direction = direction if series != "none" else 0
    spacing_um = spacing_um if series == "spacing" else 0.0
    steps = _depth_steps(D)
    if steps is not None:
        # Each section's reading - kept (depth_readings), so a section read during the scan, or at an earlier
        # placement, is not read again - then the series as DEPTH's place_images puts it: the same readings in
        # the same order and the same series step, so the same placements to the last bit.
        if step is not None:
            step("read")                                         # each step as it begins, for a progress window
        readings = depth_readings(use, channel, progress=progress, total=len(use))

        workers = _depth_workers(len(use))

        if step is not None:
            step("series")
            if progress:
                progress(0, 0)
        try:
            with _depth_in_fit_pool(D):
                res = steps["place"]({it.number: r for it, (r, _upx) in zip(use, readings)}, series=mode,
                                     direction=direction, spacing_um=spacing_um, debug=True, workers=workers)
        except TypeError:                                        # a DEPTH without the workers option
            res = steps["place"]({it.number: r for it, (r, _upx) in zip(use, readings)}, series=mode,
                                 direction=direction, spacing_um=spacing_um, debug=True)
        upxs = {it.number: r[1] for it, r in zip(use, readings)}
        reading_of = {it.number: r[0] for it, r in zip(use, readings)}
    else:
        reading_of = {}
        total = 2 * len(use)
        images, upxs = {}, {}

        def prepare(it):
            return section_cutout(it.slide, it.section, channel, DEPTH_UM)
        from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415
        with ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1)), thread_name_prefix="depth-prep") as pool:
            for k, (it, (img, upx)) in enumerate(zip(use, pool.map(prepare, use)), 1):     # several at once
                images[it.number], upxs[it.number] = img, upx
                if progress:
                    progress(k, total)
        res = D.place_images(images, upxs, series=mode, direction=direction, spacing_um=spacing_um,
                             threads=threads or max(1, min(4, os.cpu_count() or 1)),
                             progress=(lambda k, n: progress(len(use) + k, total)) if progress else None)
    found = {s["nr"]: s for s in res["slices"]}
    _series_scale(found, upxs)
    n, flags = 0, []
    brain = fit_atlas(atlas) if fit else None                   # each section's pieces fitted to its brain

    def settle_one(it):
        s = found.get(it.number)
        if s is None:
            return None
        upx = upxs[it.number]
        kinds = None
        if brain is not None and reading_of.get(it.number) is not None:
            try:                                                # what DEPTH read each part as, before any is set
                kinds = tissue_kinds(it, reading_of[it.number], upx, brain)
            except Exception as exc:                            # noqa: BLE001 - fitted to the brain alone
                log.debug("atlas: section %d's tissue not told apart: %s", it.number, exc)
        it.section.placement, alt = pieces_from_depth(it, s, upx, brain, kinds)
        _note_unsure(it, s)
        return s, alt
    # the sections side by side: in the fit's processes where there are (fit_pool), else on threads (each its own;
    # the fit's FFTs and the atlas's loops let go of the interpreter)
    procs = fit_pool() if brain is not None and len(use) > 1 else None
    if brain is not None and step is not None:
        step("fit")
    if procs is not None:
        try:
            done = _fit_in_processes(procs, use, found, upxs, reading_of, brain, progress=progress)
        except Exception as exc:                                # noqa: BLE001 - a pool that broke: threads
            log.warning("atlas: the fit's processes failed (%s): on threads instead", exc)
            _drop_fit_pool()
            done = ["again"] * len(use)
        again = [it for it, d in zip(use, done) if isinstance(d, str)]
        if again:
            with _pool("fit") as pool:
                redo = dict(zip((id(it) for it in again), pool.map(settle_one, again)))
            done = [redo[id(it)] if isinstance(d, str) else d for it, d in zip(use, done)]
    elif brain is not None and len(use) > 1:
        counted, lock = [0], threading.Lock()

        def settle_counted(it):
            try:
                return settle_one(it)
            finally:
                if progress:
                    with lock:
                        counted[0] += 1
                        k_ = counted[0]
                    progress(k_, len(use))
        if progress:
            progress(0, len(use))
        with _pool("fit") as pool:
            done = list(pool.map(settle_counted, use))
    else:
        done = [settle_one(it) for it in use]
    ends = atlas if atlas is not None else brain
    if ends is not None:                                        # (first: the neighbors' poses tried where it lies)
        _inside_atlas(use, ends)
    if brain is not None:                                       # unsure single pieces, from their neighbors
        if step is not None:
            step("unsure")
            if progress:
                progress(0, 0)
        _unsure_from_neighbours(use, done, found, upxs, reading_of, brain)
    for it, got in zip(use, done):
        if got is None:
            continue
        s, alt = got
        n += 1
        if s.get("series_outlier") and alt is not None:
            flags.append(DepthFlag(it, float(s["own_ap_c"]), bool(s.get("kept_own_ap")), alt))
    return n, flags


SCALE_SPREAD = 1.25               # a reading of a section or piece scaled this far from its series' median, either way,
                                  # is set to the median's scale


def _series_scale(found: dict, upxs: dict) -> None:
    """DEPTH's readings (`found`, {number: entry}) brought to their series' scale where one is far from it: each
    section's, its other reading's and its pieces' anchorings, any whose scale (atlas um per section um, the mean of
    its two axes') is more than SCALE_SPREAD from the median of the series' sections DEPTH was sure of, rescaled about
    its tissue's middle to that median. A series is cut from one brain and shrinks alike, so its sections' scales
    agree to a few per cent; a section placed by its largest piece took that piece's own reading's scale, and a bulb
    read on its own came out at half the size (2026-10-23, run F's slide 1: 0.30 and 0.51 against the series' 1.13 -
    the atlas's whole front of the brain drawn over one pair of bulbs). In place."""
    def scale(a, e, upx):
        a = np.asarray(a, float)
        return QUICKNII_UM * float(np.sqrt(np.linalg.norm(a[3:6]) / (e["width"] * upx)
                                         * np.linalg.norm(a[6:9]) / (e["height"] * upx)))

    sure = [scale(e["anchoring"], e, upxs[k]) for k, e in found.items()
            if k in upxs and not e.get("unsure") and e.get("anchoring") is not None]
    if len(sure) < 5:
        return
    med = float(np.median(sure))

    def fixed(a, e, upx, pivot):
        s = scale(a, e, upx)
        if med / SCALE_SPREAD <= s <= med * SCALE_SPREAD:
            return a
        A = _qn_affine(a, e["width"], e["height"])
        p0 = np.array([pivot[0], pivot[1], 1.0]) @ A
        f = med / s
        u, v = np.asarray(a[3:6], float) * f, np.asarray(a[6:9], float) * f
        o = p0 - f * (p0 - np.asarray(a[0:3], float))
        return [float(x) for x in np.concatenate([o, u, v])]

    for k, e in found.items():
        if k not in upxs or e.get("anchoring") is None:
            continue
        upx = upxs[k]
        pts = _depth_piece_points(e) if "_debug" in e and e.get("pieces") else {}
        allp = np.concatenate(list(pts.values())) if pts else None
        mid = allp.mean(0) if allp is not None and len(allp) else (e["width"] / 2.0, e["height"] / 2.0)
        changed = False
        for doc in (e, e.get("alternative") or {}):
            if doc.get("anchoring") is not None:
                new = fixed(doc["anchoring"], e, upx, mid)
                changed |= new is not doc["anchoring"]
                doc["anchoring"] = new
            for j, q in enumerate(doc.get("pieces") or []):
                if q.get("anchoring") is None:
                    continue
                piv = pts[j].mean(0) if j in pts and len(pts[j]) else mid
                new = fixed(q["anchoring"], e, upx, piv)
                changed |= new is not q["anchoring"]
                q["anchoring"] = new
        if changed:
            log.info("atlas: section %d's reading brought to the series' scale (%.2f)", k, med)


ATLAS_END_SHARE = 0.6             # a section is set no nearer an end of the atlas than where its brain is this
                                  # share of the section's tissue (in the atlas's size)


def _brain_area_by_plane(atlas: "Atlas") -> np.ndarray:
    """The atlas brain's area (mm2) in each coronal plane, front to back; kept on the atlas."""
    got = getattr(atlas, "_plane_areas", None)
    if got is None:
        ann = np.asarray(atlas.annotation)
        r = atlas.resolution
        got = np.array([np.count_nonzero(ann[k]) for k in range(ann.shape[0])], float) * r[1] * r[2] / 1e6
        try:
            atlas._plane_areas = got
        except AttributeError:
            pass
    return got


def _inside_atlas(use: list, atlas: "Atlas") -> None:
    """Every placed section of a coronal series inside the atlas along its length: one set in front of the plane
    where the atlas's brain first holds ATLAS_END_SHARE of its tissue (or behind the last plane) is moved there,
    the rest of its pose kept. A series' line set its front sections from the rest, and nothing kept them in the
    brain (29 Oct 2026: a pair of bulb tips 180 um in front of the atlas, with no outline at all)."""
    area = _brain_area_by_plane(atlas)
    res = float(atlas.resolution[0])
    for it in use:
        pl = it.section.placement
        if pl is None or getattr(pl, "plane", "coronal") != "coronal":
            continue
        need = ATLAS_END_SHARE * real_section(it.section).area_mm2 * abs(pl.scale_x * pl.scale_y)
        ok = np.nonzero(area >= need)[0]
        if not ok.size:
            continue
        lo, hi = float(ok[0]) * res, float(ok[-1]) * res
        ap = min(max(float(pl.ap_um), lo), hi)
        if ap != pl.ap_um:
            log.info("atlas: section %d moved inside the atlas, AP %.0f -> %.0f um", it.number, pl.ap_um, ap)
            pl.ap_um = ap
            sec = real_section(it.section)
            sec.note = (sec.note + "; " if sec.note else "") + "moved inside the atlas's brain"


OUT_OF_LINE_TURN_DEG = 90.0       # a section turned this far from its series neighbors' turn, or ...
OUT_OF_LINE_ML_UM = 1000.0        # ... whose middle lies this far from the midline while theirs lie within ...
OUT_OF_LINE_NEAR_UM = 500.0       # ... this of it (and it is as large as they are: OUT_OF_LINE_AREA), is set as an
OUT_OF_LINE_AREA = 0.75           # unsure one is: from its neighbors' poses, kept unless DEPTH's fits better by ...
OUT_OF_LINE_MARGIN = 0.05         # ... this atlas brain Dice - or, turned, by OUT_OF_LINE_TURN_MARGIN: two bulbs fit
OUT_OF_LINE_TURN_MARGIN = 0.10    # alike upside down (30 Oct 2026, slide 1 #7: upside down 0.798, upright 0.730)
OUT_OF_LINE_POOR = 0.15           # a section fitting the atlas this much worse (Dice) than its neighbors' median is
                                  # tried from their poses too, kept only where one fits better (FIT_NEIGHBOUR_GAIN):
                                  # slide 1 #16, a frontal section of four pieces, 0.55 against ~0.85, 0.77 so
OUT_OF_LINE_NEIGHBOURS = 4        # (the neighbors: this many placed sections nearest in number)


def _out_of_line(use: list, done: list, midline_ml_um: Optional[float]) -> dict:
    """The sections of a series placed out of line with their neighbors: {index in `use`: why}. A series is
    mounted alike and cut from one brain, so a section turned upside down against the sections either side of it,
    or a whole one set off the midline that theirs share, was misread - most often a bulb section, two bulbs side by
    side reading alike either way up and either way round (29 Oct 2026, slide 1: four of the 16 bulb sections turned
    150-180 degrees, one set 2 mm to the side with one bulb left outside the atlas - and lent to an unsure one)."""
    placed = [i for i, (it, got) in enumerate(zip(use, done)) if got is not None and it.section.placement is not None]

    def turn_of(i):                                             # the tissue's turn: its frame's and its largest piece's
        sec = real_section(use[i].section)
        used = [p for p in sec.pieces if p.used]
        own = max(used, key=lambda p: p.area_mm2).turn_deg if used else 0.0
        return use[i].section.placement.rotation_deg + own

    def ml_of(i):
        # the left-right place of the section's body: its main pieces' middle (each at least half the largest), not
        # its box's - a cerebellar flap swung out to one side moved the box's middle 1 mm off a medulla's midline
        # (30 Oct 2026, slide 4)
        pl, sec = use[i].section.placement, real_section(use[i].section)
        used = [q for q in sec.pieces if q.used]
        if len(used) < 2 or not sec.frame:
            return pl.ml_um
        big = max(q.area_mm2 for q in used)
        main = [q for q in used if q.area_mm2 >= 0.5 * big]
        w = np.array([q.area_mm2 for q in main], float)
        at = np.array([q.at for q in main], float)
        r, c = (at * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        um = getattr(use[i].slide, "um_per_px", 1.0)
        xy = np.array([(c - sec.frame[1] / 2.0) * um, (r - sec.frame[0] / 2.0) * um])
        return float(pl.plane_points(xy)[2])
    out = {}
    for i in placed:
        nbs = sorted((j for j in placed if j != i), key=lambda j: abs(use[j].number - use[i].number))
        nbs = nbs[:OUT_OF_LINE_NEIGHBOURS]
        if len(nbs) < 3:
            continue
        pl = use[i].section.placement
        a = np.radians([turn_of(j) for j in nbs])
        turn = math.degrees(math.atan2(float(np.sin(a).mean()), float(np.cos(a).mean())))
        off_turn = abs((turn_of(i) - turn + 180.0) % 360.0 - 180.0)
        if off_turn > OUT_OF_LINE_TURN_DEG:
            out[i] = f"turned {off_turn:.0f} deg from its neighbors"
            continue
        if midline_ml_um is None:
            continue
        areas = [real_section(use[j].section).area_mm2 for j in nbs]
        if real_section(use[i].section).area_mm2 < OUT_OF_LINE_AREA * float(np.median(areas)):
            continue
        # judged by its body's middle and by its box's: off by both, out of line; off by one alone, its neighbors'
        # poses tried but kept only where one fits better (_out_of_line_lean) - by the body alone a cerebellum whose
        # one flap lay apart read 1 mm off (oct19a slide 4 #1), by the box alone a section whose pieces DEPTH set
        # wrongly read on the midline (run E slide 1 #7: 0.59, from its neighbor's pose 0.82)
        offs = []
        for f in (ml_of, lambda j: use[j].section.placement.ml_um):
            nb_off = float(np.median([abs(f(j) - midline_ml_um) for j in nbs]))
            off = abs(f(i) - midline_ml_um)
            offs.append(off if off > OUT_OF_LINE_ML_UM and nb_off < OUT_OF_LINE_NEAR_UM else None)
        if offs[0] is not None and offs[1] is not None:
            out[i] = f"set {offs[0] / 1000.0:.1f} mm off the midline its neighbors share"
        elif offs[0] is not None or offs[1] is not None:
            out[i] = (f"set {(offs[0] or offs[1]) / 1000.0:.1f} mm off the midline its neighbors share "
                      f"(by its {'body' if offs[0] is not None else 'box'} alone)")
    return out


def _out_of_line_lean(why: str) -> float:
    """How far a neighbor's pose may fit worse than a section's own and still be kept, for a section out of line
    for `why`: turned, OUT_OF_LINE_TURN_MARGIN; off the midline, OUT_OF_LINE_MARGIN; off it by one measure alone,
    none - it must fit better by FIT_NEIGHBOUR_GAIN."""
    if why.startswith("turned"):
        return OUT_OF_LINE_TURN_MARGIN
    return -FIT_NEIGHBOUR_GAIN if why.endswith("alone)") else OUT_OF_LINE_MARGIN


FIT_NEIGHBOURS = 2                # an unsure single piece tries the poses of this many placed sections either side ...
FIT_WIDE_TURNS = np.arange(-60.0, 61.0, 5.0)    # ... fitted from each within these turns ...
FIT_WIDE_REACH_UM = 2000.0        # ... and this reach


def _unsure_start_fit(it: Item, atlas: "Atlas", kinds, islands: bool = False) -> Optional[float]:
    """One start of _unsure_from_neighbours, `it` set at it: fitted widely, then finely; its atlas brain Dice, or None
    if the fit failed. `islands`: its islands of tissue set apart first (split_islands), each fitted on its own."""
    if islands:
        split_islands(it)
    fit_pieces_to_atlas(it, atlas, kinds=kinds, reach_um=FIT_WIDE_REACH_UM, turns=FIT_WIDE_TURNS, alone=True)
    fit_pieces_to_atlas(it, atlas, FIT_FINE_UM, kinds, FIT_FINE_REACH_UM, FIT_FINE_TURN, 1, alone=True)
    return _arrangement_dice(it, atlas, straddle=True, kinds=kinds)


def _unsure_task(task: dict) -> dict:
    """In a fit worker: one start of _unsure_from_neighbours (_unsure_start_fit) from the section's record as one
    piece and the start's placement - its Dice and the section and placement it leaves, or the error."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    brain = fit_atlas(_worker_atlas(task["atlas"]))
    it = _worker_item(task)
    it.section.placement = Placement.from_dict(task["start"])
    try:
        d = _unsure_start_fit(it, brain, task["kinds"], bool(task.get("islands")))
    except Exception as exc:                                    # noqa: BLE001 - that start not tried
        return {"error": str(exc)}
    return {"dice": d, "section": real_section(it.section).to_dict(), "placement": it.section.placement.to_dict()}


def _unsure_from_neighbours(use: list, done: list, found: dict, upxs: dict, reading_of: dict, atlas: "Atlas") -> None:
    """A section of one piece DEPTH read unsure (a partial bulb, set by its outline alone) set instead from its
    neighbors: each placed section near it in the series, DEPTH sure of it, lends its pose (turn, mirror, scale and
    place in the plane) at this section's own position along the series, the piece fitted from there (wide: within
    FIT_WIDE_TURNS and FIT_WIDE_REACH_UM; by its outline, kind and structure against the atlas, then finely); kept if
    it fits the atlas better than DEPTH's (2026-10-16, lab 3: a partial bulb turned 90 degrees against its
    neighbors, the atlas's layers drawn across it as stripes). The neighbors' own placements are not changed.
    Every start of every such section is fitted at once in the fit's processes where there are (fit_pool), else
    one after another here; chosen among in the same order either way (2026-10-20: 16 s of one thread)."""
    def unsure_of(entry):
        return bool(entry.get("unsure")) or any(q.get("unsure") or q.get("placed_by_outline")
                                                for q in entry.get("pieces", []))
    astray = _out_of_line(use, done, getattr(atlas, "midline_ml_um", None))
    poor = _poor_fits(use, done, atlas, astray)
    for i, why in astray.items():
        log.info("atlas: section %d placed out of line with the series (%s)", use[i].number, why)
    # how far a neighbor's pose may fit worse than the section's own and still be kept
    lean = {i: _out_of_line_lean(why) for i, why in astray.items()}
    for i, why in poor.items():
        log.info("atlas: section %d %s: tried from its neighbors' poses", use[i].number, why)
        astray[i], lean[i] = why, -FIT_NEIGHBOUR_GAIN
    sure = [i for i, (it, got) in enumerate(zip(use, done)) if got is not None and not unsure_of(got[0])
            and it.section.placement is not None and i not in astray]
    # a section of one box whose islands the fit set apart (split_islands) is not one DEPTH read in pieces: it is
    # tried from its neighbors' poses too, from its box, its islands set apart again (25 Nov brain, AP 0.3 mm: two
    # bulbs, DEPTH unsure, its atlas turned 40 degrees from its neighbors' and never tried from theirs, 2 Dec 2026)
    isl = {i: bool(got is not None and len(got[0].get("pieces", [])) < 2
                   and "islands of tissue set apart" in real_section(it.section).note)
           for i, (it, got) in enumerate(zip(use, done))}
    plans = []                                                  # (i, kinds, start state, own, note, base, [starts])
    for i, (it, got) in enumerate(zip(use, done)):
        if got is None or not (unsure_of(got[0]) or i in astray) or it.section.placement is None:
            continue
        sec = real_section(it.section)
        if sec.pieces and sum(p.used for p in sec.pieces) > 1 and i not in astray and not isl[i]:
            continue                                            # pieces: the fit has set them already
        near = sorted(sure, key=lambda j: abs(use[j].number - it.number))[:2 * FIT_NEIGHBOURS]
        if not near:
            continue
        kinds = None
        if reading_of.get(it.number) is not None:
            try:
                kinds = tissue_kinds(it, reading_of[it.number], upxs[it.number], atlas)
            except Exception:                                   # noqa: BLE001
                kinds = None
        start = _pieces_state(it)
        own, note0 = it.section.placement, sec.note
        base = _arrangement_dice(it, atlas, straddle=True, kinds=kinds)
        starts = []
        for j in near:
            nb = use[j].section.placement
            q = Placement.from_dict(nb.to_dict())
            q.ap_um = float(own.ap_um)                          # its own place along the series, the neighbor's pose
            q.landmarks, q.divide, q.divide_left, q.gap = [], [], 0, []
            q.pieces, q.fill, q.piece_ap = [], [], []
            q.source = "DEPTH"
            # its own pose fitted widely once, beside the first neighbor's: the same fit from every neighbor, and
            # a copy never beats the best by FIT_NEIGHBOUR_GAIN once the first is in (22 Oct 2026: 8 starts -> 5)
            starts += [(j, True, q)] + ([(j, False, own)] if j == near[0] else [])
        if astray.get(i, "").startswith("turned"):
            # its own pose upside down, in line with its neighbors: two bulbs read alike either way up, and a
            # section mounted turned keeps its own turn (run F slide 1 #6: DEPTH's 0.81, a neighbor's 0.71)
            q = turned(own, 180.0)
            q.landmarks, q.divide, q.divide_left, q.gap = [], [], 0, []
            q.pieces, q.fill, q.piece_ap = [], [], []
            starts.append((near[0], "over", q))
        plans.append((i, kinds, start, own, note0, base, starts))
    if not plans:
        return

    def one_of(it):
        sec = real_section(it.section)
        r0, c0, r1, c1 = sec.box
        return ([Piece(tuple(sec.box), at=((r1 - r0) / 2.0, (c1 - c0) / 2.0), area_mm2=sec.area_mm2)],
                (int(r1 - r0), int(c1 - c0)))

    def several(it, i):                                         # a section of pieces out of line: its pieces kept
        return sum(p.used for p in real_section(it.section).pieces) > 1 and not isl[i]
    procs = fit_pool(start=False)
    futures = {}
    if procs is not None:
        settings = _fit_settings()
        try:
            for i, kinds, start, own, _note, _base, starts in plans:
                it = use[i]
                # the section as each start begins: as one piece, or (out of line, in pieces) its pieces as they are
                _set_pieces_state(it, start if several(it, i) else one_of(it))
                rec = _item_task(it)
                _set_pieces_state(it, start)
                it.section.placement = own
                for k, (j, _lent, pose) in enumerate(starts):
                    futures[(i, k)] = procs.submit(_unsure_task, {**rec, "settings": settings,
                                                                  "atlas": str(atlas.folder), "start": pose.to_dict(),
                                                                  "kinds": kinds, "islands": isl[i]})
        except Exception as exc:                                # noqa: BLE001 - here instead
            log.debug("atlas: the unsure sections' starts not sent to the fit's processes: %s", exc)
            futures = {}
    for i, kinds, start, own, note0, base, starts in plans:
        it, got = use[i], done[i]
        sec = real_section(it.section)
        best = (base, start, own, note0, None)
        best_lent = False                                       # (best: a neighbor's pose)
        one = start if several(it, i) else one_of(it)
        for k, (j, lent, pose) in enumerate(starts):
            f = futures.get((i, k))
            d = None
            if f is not None:
                try:
                    r = f.result()
                except Exception as exc:                        # noqa: BLE001 - this start here instead
                    r = {"error": str(exc)}
                    f = None
                if "error" in r and f is not None:
                    log.debug("atlas: section %d not fitted from section %d's pose: %s", it.number, use[j].number,
                              r["error"])
                    continue
                if f is not None:
                    d = float(r["dice"])
                    back = Section.from_dict(r["section"])
                    state = (back.pieces, tuple(back.frame) if back.frame is not None else None)
                    pl = Placement.from_dict(r["placement"])
            if f is None:
                _set_pieces_state(it, one)
                it.section.placement = Placement.from_dict(pose.to_dict())
                try:
                    d = _unsure_start_fit(it, atlas, kinds, isl[i])
                except Exception as exc:                        # noqa: BLE001 - that start not tried
                    log.debug("atlas: section %d not fitted from section %d's pose: %s", it.number, use[j].number,
                              exc)
                    continue
                state, pl = _pieces_state(it), it.section.placement
            # out of line: a neighbor's pose kept unless DEPTH's own, or its own fitted widely, fits clearly
            # better (two bulbs fit alike upside down); DEPTH unsure: kept only where it fits better
            log.debug("atlas: section %d from section %d's pose%s: Dice %s (best %.3f)", it.number, use[j].number,
                      "" if lent else " (its own, widely)", d, best[0])
            gain = FIT_NEIGHBOUR_GAIN
            if i in astray and bool(lent) != bool(best_lent):
                gain = -lean[i] if lent else lean[i]
            elif lent and best_lent:
                # one borrowed pose against another (a neighbor's, or its own upside down): the better fit, not
                # the first tried - the order of the neighbors decided it (25 Nov brain, AP 0.02 mm: upside down
                # 0.697 lost to a neighbor's 0.679 tried first; 9 Dec 2026)
                gain = 0.0
            if d is not None and d > best[0] + gain:
                best_lent = lent
                why = "out of line with the series" if i in astray else "DEPTH unsure"
                best = (d, state, pl,
                        (note0 + "; " if note0 else "") + (f"turned upside down and fitted to the atlas ({why})"
                                                           if lent == "over" else
                                                           f"set from section {use[j].number}'s pose and fitted "
                                                           f"to the atlas ({why})" if lent else
                                                           f"fitted to the atlas widely ({why})"),
                        it.number if lent == "over" else use[j].number if lent else -1)
        d, state, pl, note, nb_number = best
        _set_pieces_state(it, state)
        it.section.placement, sec.note = pl, note
        if nb_number is not None:
            how = ("its own pose fitted widely" if nb_number == -1 else
                   "its own pose upside down" if nb_number == it.number else f"section {nb_number}'s pose")
            log.info("atlas: section %d (%s) set from %s (atlas brain Dice %.3f, %.3f as it was)",
                     it.number, "out of line" if i in astray else "DEPTH unsure", how, d, base)
            done[i] = (got[0], got[1])


FIT_NEIGHBOUR_GAIN = 0.02         # an unsure piece's pose from a neighbor kept for this gain over DEPTH's


def _poor_fits(use: list, done: list, atlas: "Atlas", astray: dict) -> dict:
    """Sections placed (not out of line already) that fit the atlas's brain far worse than their neighbors do
    (OUT_OF_LINE_POOR under the median of the OUT_OF_LINE_NEIGHBOURS placed sections nearest in number): {index:
    why}. A section DEPTH misread where nothing else in its pose looks wrong."""
    placed = [i for i, (it, got) in enumerate(zip(use, done)) if got is not None and it.section.placement is not None]
    if len(placed) <= OUT_OF_LINE_NEIGHBOURS:
        return {}
    from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415

    def dice(i):
        try:
            return _arrangement_dice(use[i], atlas, straddle=True)
        except Exception:                                       # noqa: BLE001 - not judged
            return None
    with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1)), thread_name_prefix="poor-fit") as pool:
        d = dict(zip(placed, pool.map(dice, placed)))
    out = {}
    for i in placed:
        if i in astray or d[i] is None:
            continue
        near = sorted((j for j in placed if j != i and d[j] is not None and j not in astray),
                      key=lambda j: abs(use[j].number - use[i].number))[:OUT_OF_LINE_NEIGHBOURS]
        if len(near) < 2:
            continue
        theirs = float(np.median([d[j] for j in near]))
        if d[i] < theirs - OUT_OF_LINE_POOR:
            out[i] = f"fits the atlas far worse than its neighbors (Dice {d[i]:.2f}, theirs {theirs:.2f})"
    return out


def auto_place_depth(slide: Slide, sections: list, channel: str, series: str = "order",
                     spacing_um: float = 0.0) -> int:
    """Place one slide's enabled sections with DEPTH; returns how many were placed."""
    return place_items_depth(slide_items(slide, sections), channel, series, spacing_um)[0]



def place_items_builtin(items: list, channel: str, atlas: Atlas, plane: str = "coronal", step_um: float = 50.0,
                        progress=None, orient: bool = False, direction: int = 0) -> int:
    """A first placement without DeepSlice, for sections cut in any plane: for each enabled section, the
    atlas plane (parallel to `plane`) whose reference image best matches it, after fitting the section's
    tissue box to the atlas brain's box in that plane; then the positions are made to follow the section
    numbers (monotonic, by dynamic programming). Untilted - the manual controls take it from there. With
    `orient`, each section is first stood upright whatever its angle on the slide (and a sagittal one turned
    face up); otherwise it is taken to be upright. Sagittal sections are searched in one (the left)
    hemisphere: the two are mirror images, so no image can tell them apart."""
    use = [it for it in items if it.section.enabled]
    if not use:
        return 0
    bank = _plane_bank(atlas, plane, step_um)
    found = orient_items(use, channel, atlas, plane) if orient else {}
    positions, res = bank["positions"], bank["res"]
    n_ax, y_ax, x_ax = PLANES[plane]
    scores = np.full((len(use), len(positions)), -1.0)
    fits, turns = {}, {}

    def look(it):
        img, upx = section_cutout(it.slide, it.section, channel, res)
        deg, mir = found.get(it.number, (0.0, False))
        r0, c0, r1, c1 = it.section.box
        # where the box's center is in the upright image: the image's own center, moved with the turn
        dy = (r1 - r0) * it.slide.um_per_px / upx / 2.0 - img.shape[0] / 2.0
        dx = (c1 - c0) * it.slide.um_per_px / upx / 2.0 - img.shape[1] / 2.0
        if deg or mir:
            img = rotate_image(img, deg)
            if mir:
                img = img[:, ::-1]
        t = math.radians(deg)
        rx, ry = dx * math.cos(t) - dy * math.sin(t), dx * math.sin(t) + dy * math.cos(t)
        centre = (img.shape[0] / 2.0 + ry, img.shape[1] / 2.0 + (-rx if mir else rx))
        return (deg, mir, centre, upx), _match_planes(img, upx, bank)
    _bank_grid(bank)
    with _pool("builtin") as pool:                             # the sections side by side, gathered in order
        for i, (turn, m) in enumerate(pool.map(look, use)):
            turns[i] = turn
            if m is not None:
                scores[i] = m[0]
                for j, f in m[1].items():
                    fits[(i, j)] = f
            if progress:
                progress(i + 1, len(use))
    # monotonic in section number, either way along the series' axis (the better of the two), or the way given
    # (`direction` +1: the numbers rise the way the axis does)
    best_path, best_total = None, -np.inf
    for direction in ((direction,) if direction in (1, -1) else (1, -1)):
        cols = list(range(len(positions)))[::direction]
        sc = scores[:, cols]
        n, m_ = sc.shape
        acc = np.full((n, m_), -np.inf)
        back = np.zeros((n, m_), int)
        acc[0] = sc[0]
        for i in range(1, n):
            run = np.maximum.accumulate(acc[i - 1])
            arg = np.zeros(m_, int)
            best, bj = -np.inf, 0
            for j in range(m_):
                if acc[i - 1, j] > best:
                    best, bj = acc[i - 1, j], j
                arg[j] = bj
            acc[i] = sc[i] + run
            back[i] = arg
        j = int(np.argmax(acc[-1]))
        if acc[-1, j] > best_total:
            path = [j]
            for i in range(n - 1, 0, -1):
                j = back[i, j]
                path.append(j)
            best_total, best_path = acc[-1, path[0]], [cols[k] for k in path[::-1]]
    placed = 0
    for i, it in enumerate(use):
        j = best_path[i]
        if (i, j) not in fits:
            continue
        sx_, sy_, sbox, abox = fits[(i, j)]
        deg, mir, (cy0, cx0), upx = turns[i]
        # The atlas point under the section box's center: its place in the upright image (whose pixel
        # centers sit at k + 0.5), mapped through the fit onto the atlas plane (whose sit at a * res).
        cy = abox[0] + (cy0 - 0.5 - sbox[0]) * sy_
        cx = abox[2] + (cx0 - 0.5 - sbox[2]) * sx_
        c = np.zeros(3)
        c[n_ax], c[y_ax], c[x_ax] = positions[j], cy * res, cx * res
        pl = Placement(float(c[0]), float(c[1]), float(c[2]), 0.0, 0.0, 0.0, float(sx_ * res / upx),
                       float(sy_ * res / upx), False, [], "built-in", plane)
        it.section.placement = turned(pl, deg, mir) if (deg or mir) else pl
        placed += 1
    return placed


def auto_place_builtin(slide: Slide, sections: list, channel: str, atlas: Atlas,
                       ap_step_um: float = 50.0, progress=None, plane: str = "coronal", orient: bool = False) -> int:
    """place_items_builtin() for one slide's sections."""
    return place_items_builtin(slide_items(slide, sections), channel, atlas, plane, ap_step_um, progress, orient)


# ---------------------------------------------------------------- face down: the sections' neighbors tell

FACE_FFT32 = True                 # the face-down step's correlations in single precision (the same faces on run E)
FACE_UM = 40.0                    # the grid sections are compared across the midline on
FACE_REACH = 2                    # each section is compared with those up to this many places along the series
FACE_Z = 5.0                      # how far beyond chance a section's own evidence must go for it to be decided
# (2026-10-25: chosen on real series with known faces - Allen validation specimens, a fifth of their sections
# mirrored: 3 and 4.0 turned over 98 face-up sections and found 134 of 474 face-down ones; 2 and 5.0, 10 and 138.
# On the Allen test specimens 26 -> 3 wrongly, 196 -> 173 found; on DeepSlice's test series, all face up, 10 -> 4.)
FACE_TILT_SD = 1.0                # a section not turned over where its own DEPTH reading's left-right cutting tilt lies this
                                  # many spreads on the side of its series' tilt (0: never)
FACE_TILT_MIN_SD = 0.3            # the spread (degrees) taken at least: a series' readings agreeing closer is still noise
# (2026-10-28: a section mounted face down is the mirror of how it was cut, so DEPTH, reading every section face up,
# reads its tilt about the dorsal-ventral axis with the sign opposite its series'. Chosen on the Allen validation
# series alone: 146 found and 13 face-up sections turned over -> 145 and 4; then unchanged, Allen test 185 and 1 ->
# 178 and 1, DeepSlice's test series 4 turned -> 0 (its Calb1 sections, their tilts ~3 spreads on the face-up side).)
FACE_TEARS = True                 # torn sections' torn sides as a cue (_tear_faces)
TEAR_MM2 = 1.2                    # a torn side: at least this much more crack and displaced tissue than the other side ...
TEAR_RATIO = 1.4                  # ... and this many times as much
TEAR_ACROSS = 0.3                 # only where a piece of the atlas there across the midline holds this share of it (eroded
TEAR_ERODE_UM = 30.0              # TEAR_ERODE_UM): not where the hemispheres lie apart in every brain (bulbs, frontal poles)
TEAR_HOLE_MM2 = 0.05              # glass inside the atlas's outline smaller than this is a vessel or ventricle, not a crack
LONE_RATIO = 0.7                  # one cortex ended: the tissue reaching out from the midline under this share as far on one side
LONE_MIN_TILT_DEG = 0.15          # ... said wrong only where the series is cut at least this far from square left to right
LONE_WIDE_UM, LONE_GRID_UM = 6000.0, 100.0   # ... the atlas looked at this far beyond the box's sides, on this grid
LONE_ATLAS_RATIO = 0.9            # ... and only where the atlas's isocortex, as placed, also reaches under this share as far
                                  # on its short side (_atlas_ml_wide): tissue missing where the cortex of the plane reaches
                                  # out on both sides is damage, not an ended cortex (2026-12-05, five scans: the plane's
                                  # cortex on one side only at 22 Oct slide 4 sections 8, 10, 0.00; every other one-sided
                                  # section 0.94-1.00; whole lone hemispheres cut from 12 Nov sections 0.97-1.00)
TEAR_REACH = 2                    # the torn sections each side a torn section is compared with ...
TEAR_SPAN = 4                     # ... within this many places along the series (one block: a tear runs on through it)
# (2026-11-05: a block that tears, tears on one side through its sections; which side is chance, and another block of
# the same brain may tear on the other. So a torn section whose tear is on the other side from the torn sections
# around it - at least 2 of them, more than twice as many as agree with it - lies the other way up. Read on the snap's
# 20 um image, as placed before the snap. 29 Oct 2026 scan, slide 3: sections 1-12 torn (2.0-9.3 mm2 against
# 1.4-2.9); 3, 6, 8 and 12 on the other side - face down by the user's account (one side torn) - section 6 the
# faintest (3.43 / 2.05 mm2: 1.5 mm2 and 1.8 x missed it), 12 at 1.45 x as placed (2.0 x snapped); 11-12 counted only once the atlas had to be whole across
# the midline, not one piece (the cortex lies apart from the midbrain there); 3 isolated torn sections elsewhere,
# no vote. 2 Oct slide (faces
# known: 3, 6, 10 down): one torn section, no vote. Set on these two alone: no other series with known faces is torn.)
# (2026-11-05, one cortex ended: 29 Oct scan slide 4 sections 2 and 3, the only ones of 64 (reach 0.52 and 0.49, the
# rest >= 0.78), keep the left and the right cortex; the series cut 0.32 deg with the animal's left further back, so
# the left ends first: 2 face down, 3 as placed - both as the user says. Its DEPTH tilt readings were no help there:
# sections in pieces are read before the fit cuts them, under another key.)


def _mirror_line(imgs: list, mask: np.ndarray, centre: np.ndarray, n: np.ndarray, c: float,
                 max_turn_deg: float = 8.0, max_shift_px: float = 10.0) -> tuple:
    """A section image's own mirror line near the line {p : n.(p - center) = c} (p = (column, row), n a unit
    vector): the one across which the images best match themselves, by Gauss-Newton over the tissue (`mask`)
    on smoothed copies, coarse then fine, and robustly - an injection or a tear on one side has little say.
    Returns (n, c); the line given if the fit wanders further than the limits."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return np.asarray(n, float), float(c)
    P = np.stack([xs, ys], 1).astype(float)
    Q = P - centre
    th0 = math.atan2(float(n[1]), float(n[0]))
    th, cc = th0, float(c)
    kern = _kernels()
    for sigma in (3.0, 1.0):
        sm = [ndimage.gaussian_filter(im, sigma) for im in imgs]
        gx = [ndimage.gaussian_filter(im, sigma, order=(0, 1)) for im in imgs]
        gy = [ndimage.gaussian_filter(im, sigma, order=(1, 0)) for im in imgs]
        fast = kern is not None and all(x.dtype == np.float32 and x.shape == sm[0].shape for x in sm + gx + gy)
        if fast:                                                # the samples compiled, the sums numpy's
            S3, GX3, GY3 = (np.ascontiguousarray(np.stack(z)) for z in (sm, gx, gy))
        for _ in range(12):
            nn, t = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
            dist = Q @ nn - cc
            sel = dist > 0.5                                       # one side; its mirror points are the other
            p, d = P[sel], dist[sel]
            if len(d) < 100:
                break
            if fast:                                            # q, dq_th and dq_c worked out inside
                e, J = np.empty(len(d) * len(sm), np.float32), np.empty((len(d) * len(sm), 2))
                kern.mirror_samples(S3, GX3, GY3, np.ascontiguousarray(p), np.ascontiguousarray(d), nn, t,
                                    np.ascontiguousarray(Q[sel] @ t), e, J)
            else:
                q = p - 2.0 * d[:, None] * nn
                dq_th = -2.0 * ((Q[sel] @ t)[:, None] * nn + d[:, None] * t)
                dq_c = 2.0 * nn
                e, J = [], []
                for s_, gx_, gy_ in zip(sm, gx, gy):
                    at_q = [q[:, 1], q[:, 0]]
                    vx = ndimage.map_coordinates(gx_, at_q, order=1, mode="constant", cval=0.0)
                    vy = ndimage.map_coordinates(gy_, at_q, order=1, mode="constant", cval=0.0)
                    e.append(s_[p[:, 1].astype(int), p[:, 0].astype(int)]
                             - ndimage.map_coordinates(s_, at_q, order=1, mode="constant", cval=0.0))
                    J.append(np.stack([-(vx * dq_th[:, 0] + vy * dq_th[:, 1]), -(vx * dq_c[0] + vy * dq_c[1])], 1))
                e, J = np.concatenate(e), np.concatenate(J)
            scale = 2.0 * 1.4826 * _median_parts([np.abs(e)]) + 1e-9    # np.median's, from a count of bits
            w = 1.0 / (1.0 + (e / scale) ** 2)
            Jw = J * w[:, None]
            H = Jw.T @ J
            g = Jw.T @ e
            try:
                step = -np.linalg.solve(H + 1e-6 * np.trace(H) * np.eye(2), g)
            except np.linalg.LinAlgError:
                break
            dth, dc = float(np.clip(step[0], -0.02, 0.02)), float(np.clip(step[1], -2.0, 2.0))
            th, cc = th + dth, cc + dc
            if abs(dth) < 1e-4 and abs(dc) < 0.01:
                break
    if abs(th - th0) > math.radians(max_turn_deg) or abs(cc - c) > max_shift_px:
        return np.asarray(n, float), float(c)
    return np.array([math.cos(th), math.sin(th)]), cc


def _face_chans(it: Item, channels: Sequence[str], mask_channel: Optional[str]) -> list:
    """The channels atlas_view reads of a section (face_images): its tissue's (`mask_channel`, else the first of
    `channels`) first, then `channels`."""
    mch = mask_channel if mask_channel in it.slide.channels else channels[0]
    return list(dict.fromkeys([mch, *channels]))


def atlas_view(it: Item, atlas: Atlas, channels: Sequence[str], um: float = FACE_UM,
               mask_channel: Optional[str] = None) -> Optional[tuple]:
    """A placed coronal or horizontal section as registered, seen in the atlas's own frame: each channel's
    structure (_contrast: the image less its local mean over its local spread) resampled through the placement
    onto its cutting plane, over a grid of the atlas's dorsal-ventral (for a horizontal section, anterior-
    posterior) position, down the rows, x left-right position across the columns (the animal's left to the
    right), every `um`. Two neighboring sections whose placements have the same face then look alike as they
    are; one whose sides are swapped looks like its neighbors' mirror image. ({channel: view}, its tissue,
    the grid column of the atlas's midline); None for a sagittal section or one with too little tissue."""
    sec, pl = it.section, it.section.placement
    if pl is None or pl.plane == "sagittal" or not channels:
        return None
    o_ax, n_ax = (1 if pl.plane == "coronal" else 0), normal_axis(pl.plane)
    keep, norm, upx = face_images(it.slide, sec, _face_chans(it, channels, mask_channel), um)
    if keep is None:
        return None
    ext = atlas.extent_um
    oo = (np.arange(int(ext[o_ax] // um)) + 0.5) * um
    mm = (np.arange(int(ext[2] // um)) + 0.5) * um
    X = np.zeros((len(oo), len(mm), 3))
    X[..., o_ax] = oo[:, None]
    X[..., 2] = mm[None, :]
    nrm = pl.normal()
    rest = nrm[o_ax] * (X[..., o_ax] - pl.centre[o_ax]) + nrm[2] * (X[..., 2] - pl.centre[2])
    X[..., n_ax] = pl.centre[n_ax] - rest / nrm[n_ax]              # on the cutting plane
    du, dw = pl.dual()
    D = X - pl.centre
    q = np.stack([D @ du, D @ dw], -1)                            # section micrometers
    r0, c0, r1, c1 = sec.box
    su = it.slide.um_per_px
    hx, hy = (c1 - c0) * su / 2.0, (r1 - r0) * su / 2.0
    if pl.landmarks:
        q = pl.unwarp(q, (hx, hy))
    col = (q[..., 0] + hx) / upx - 0.5                            # a pixel's center is (k + 0.5) * upx in
    row = (q[..., 1] + hy) / upx - 0.5
    inside = (row > -0.5) & (row < keep.shape[0] - 0.5) & (col > -0.5) & (col < keep.shape[1] - 0.5)
    ri = np.clip(np.rint(row).astype(int), 0, keep.shape[0] - 1)
    ci = np.clip(np.rint(col).astype(int), 0, keep.shape[1] - 1)
    tissue = inside & ndimage.binary_erosion(keep, iterations=1)[ri, ci]
    if tissue.sum() < 200:
        return None
    views = {ch: np.where(tissue, ndimage.map_coordinates(norm[ch], [row, col], order=1, mode="nearest"), 0.0)
             .astype(np.float32) for ch in channels}
    return views, tissue, (atlas.midline_ml_um / um) - 0.5


def view_sides(view: tuple) -> Optional[dict]:
    """An atlas_view()'s left-right differences about its own mirror line (found near the atlas's midline,
    _mirror_line): on the animal's left of the line, each channel's value minus at its mirror point on the
    right, NaN elsewhere or where either has no tissue - {channel: map}, on the view's grid. A section whose
    placement has its sides swapped shows them reversed."""
    views, keep, mid = view
    ys, xs = np.nonzero(keep)
    centre = np.array([xs.mean(), ys.mean()])
    n, c = _mirror_line(list(views.values()), keep, centre, np.array([1.0, 0.0]), mid - centre[0])
    yy, xx = np.mgrid[0:keep.shape[0], 0:keep.shape[1]].astype(float)
    dist = (xx - centre[0]) * n[0] + (yy - centre[1]) * n[1] - c
    mr, mc = yy - 2.0 * dist * n[1], xx - 2.0 * dist * n[0]       # every pixel's mirror point
    inner = ndimage.binary_erosion(keep, iterations=1)
    use = inner & (ndimage.map_coordinates(inner.astype(np.float32), [mr, mc], order=0, cval=0.0) > 0.5) \
        & (dist > 0.5)
    if use.sum() < 200:
        return None
    return {ch: np.where(use, v - ndimage.map_coordinates(v, [mr, mc], order=1, cval=0.0), np.nan)
            for ch, v in views.items()}


def _pair_sides(va: tuple, sa: dict, vb: tuple, sb: dict) -> Optional[dict]:
    """Two sections' left-right differences (view_sides()) side by side: b's atlas_view() registered onto a's (a
    turn and a shift on their first channel, _rigid_fit) and b's differences carried over by the same fit -
    {channel: (a's map, b's map)}, on a's grid. Their correlation says whether the two placements' faces agree
    (> 0) or one has its sides swapped (< 0)."""
    (views_a, ka, _ma), (views_b, kb, _mb) = va, vb
    chans = [ch for ch in sa if ch in sb]
    if not chans:
        return None
    _r, _t, at = _rigid_fit(views_a[chans[0]], ka, views_b[chans[0]], kb, 0.0, 1.0)
    if at is None:
        return None
    out, last = {}, None
    for ch in chans:
        valid = np.isfinite(sb[ch])
        moved = ndimage.map_coordinates(np.where(valid, sb[ch], 0.0), at, order=1, cval=0.0)
        if last is None or not np.array_equal(valid, last[0]):      # the channels share their tissue
            last = (valid, ndimage.map_coordinates(valid.astype(np.float32), at, order=1, cval=0.0) > 0.99)
        ok = last[1]
        db = np.where(ok, moved, np.nan)
        if np.count_nonzero(np.isfinite(sa[ch]) & np.isfinite(db)) < 200:
            continue
        out[ch] = (sa[ch], db)
    return out or None


def _field_z(a: np.ndarray, b: np.ndarray, cache: Optional[dict] = None) -> Optional[float]:
    """How far beyond chance two maps' correlation (where both are finite) is, as a z-score - chance allowing
    for how smooth each map is (Clifford, Richardson & Hemon 1989: the number of independent points, from
    the maps' autocorrelations), so that a map that is one big blob counts as a few points, not thousands.
    On normal scores (each value replaced by where it ranks), so that a tear or a fold, however dark or
    bright, counts for no more than any other strong difference."""
    from scipy import stats                                        # noqa: PLC0415
    m = np.isfinite(a) & np.isfinite(b)
    N = int(m.sum())
    if N < 100:
        return None
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))   # their box: nothing outside it counts
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    a, b, m = a[box], b[box], m[box]
    a0, b0 = np.zeros(a.shape), np.zeros(b.shape)
    a0[m] = stats.norm.ppf((stats.rankdata(a[m]) - 0.5) / N)
    b0[m] = stats.norm.ppf((stats.rankdata(b[m]) - 0.5) / N)
    saa, sbb = float((a0 * a0).sum()), float((b0 * b0).sum())
    if saa <= 0.0 or sbb <= 0.0:
        return None
    r = float((a0 * b0).sum()) / math.sqrt(saa * sbb)
    shape = (2 * a.shape[0], 2 * a.shape[1])                       # padded: no wrapping round
    key = (m.shape, m.tobytes())
    from scipy import fft as sfft                                  # noqa: PLC0415 - numpy's: 1.5 x slower
    # in single precision (FACE_FFT32): the lags' sums only weigh the pairs' agreement (var_r below)
    dt = np.float32 if FACE_FFT32 else np.float64
    if cache is not None and cache.get("key") == key:              # a channel of the same pair: the same mask
        Nk = cache["Nk"]
    else:
        fm = sfft.rfft2(m.astype(dt), shape)
        Nk = sfft.irfft2(fm * np.conj(fm), shape).astype(np.float64)
        if cache is not None:
            cache["key"], cache["Nk"] = key, Nk
    fa, fb = (sfft.rfft2(x.astype(dt), shape) for x in (a0, b0))
    A, B = (sfft.irfft2(x * np.conj(x), shape).astype(np.float64) for x in (fa, fb))
    ok = Nk > max(0.05 * N, 30.0)                                  # lags with pairs enough to go by
    var_r = max(float((A[ok] * B[ok] / Nk[ok]).sum()) / (saa * sbb), 1.0 / N)
    M = 1.0 + 1.0 / var_r                                          # the independent points
    if M < 4.0:
        return 0.0
    t = r * math.sqrt((M - 2.0) / max(1.0 - r * r, 1e-12))
    return math.copysign(float(stats.norm.isf(max(float(stats.t.sf(abs(t), M - 2.0)), 1e-300))), t)


def _agreement(sides: Optional[dict]) -> float:
    """How far beyond chance two sections' left-right differences (_pair_sides) agree (> 0), or are mirror images
    of each other (< 0), as a z-score: the channel that says most, allowing for its having been the best of
    several; 0 if they share too little, or two channels say opposite things."""
    if not sides:
        return 0.0
    cache: dict = {}
    zs = [z for da, db in sides.values() for z in (_field_z(da, db, cache),) if z is not None]
    if not zs:
        return 0.0
    z = max(zs, key=abs)
    if any(v * z < 0.0 and abs(v) >= 3.0 for v in zs):
        return 0.0
    if len(zs) > 1:
        from scipy import stats                                    # noqa: PLC0415
        p = math.erfc(min(abs(z), 37.0) / math.sqrt(2.0))          # two-sided, this channel
        p = -math.expm1(len(zs) * math.log1p(-p)) if p < 1.0 else 1.0
        z = math.copysign(float(stats.norm.isf(max(p, 1e-300) / 2.0)), z)
    return float(z)


class Face(NamedTuple):
    """What detect_face_down() found for one section."""
    item: Item
    flip: bool                    # turn it over
    evidence: float               # how far beyond chance its neighbors say how it lies (z)
    status: str                   # "turned over", "kept", "unsure" or "nothing to judge by" ("unsure" too where its
                                  # own cutting tilt says it lies as the rest: _tilt_vetoed)


def _best_faces(n: int, z: dict) -> list:
    """The faces (+1 as placed, -1 turned over) of n sections that agree best with the pairs' z-scores
    {(i, j): z} - the most of the sum of z * s_i * s_j: tried every way for up to 16 sections; otherwise from
    the leading eigenvector, then single sections turned over while that helps."""
    M = np.zeros((n, n))
    for (i, j), v in z.items():
        M[i, j] = M[j, i] = v
    if n <= 16:
        bits = np.arange(2 ** max(n - 1, 0))[:, None] >> np.arange(max(n - 1, 0))[None, :] & 1
        S = np.hstack([np.ones((len(bits), 1)), 1.0 - 2.0 * bits])  # the first section as placed
        return [int(v) for v in S[int(np.argmax(np.einsum("ki,ij,kj->k", S, M, S)))]]
    _w, vecs = np.linalg.eigh(M)
    f = np.where(vecs[:, -1] >= 0, 1.0, -1.0)
    for _ in range(4 * n):
        gain = f * (M @ f)                                         # < 0: turning that one over helps
        i = int(np.argmin(gain))
        if gain[i] >= 0:
            break
        f[i] = -f[i]
    return [int(v) for v in f]


def detect_face_down(items: list, atlas: Atlas, channels: Sequence[str], um: float = FACE_UM,
                     min_z: float = FACE_Z, mask_channel: Optional[str] = None, progress=None,
                     reach: int = FACE_REACH, tilt_sd: float = FACE_TILT_SD) -> list:
    """Which sections of a coronal or horizontal series lie face down relative to the rest, judged by their
    neighbors, the way imaging sessions are matched: each placed section is seen in the atlas's frame
    (atlas_view), its left-right differences taken about its own midline (view_sides), and it is registered
    onto those up to `reach` places along the series, its differences carried over (_pair_sides) - a section
    whose placement has its sides swapped shows them reversed. A real section always has some (the cut a little tilted, the hemispheres
    not quite alike, an injection, a mark); _field_z says how far beyond chance each pair agrees. The faces that
    agree best over the whole series are found (_best_faces); a section is decided only when its own pairs
    say how it lies by `min_z` beyond chance (their summed z over the root of their number); and each run of
    decided sections keeps the way round most of it already is (half and half: the way its first section is).
    Which way round the whole series is, the images cannot tell - a brain is symmetric - only whether its
    sections agree. A section it would turn over is left unsure where its own DEPTH reading's cutting tilt says it
    lies as the rest (_tilt_vetoed; `mask_channel` the channel it was read in, `tilt_sd` 0 to never). Each
    section is seen as placed before any snap (_unsnapped): the same decision whether it is asked for in placing,
    before the snap, or later by Check faces, after it.

    Returns a Face for each section, in series order."""
    use = [it for it in items if it.section.placement is not None]
    keep = [it.section.placement for it in use]
    for it in use:
        it.section.placement = _unsnapped(it.section.placement)
    ch = mask_channel or (list(channels) or [None])[0]
    ahead = None
    try:
        if FACE_TEARS and ch:
            # the tear cues' looks at the sections (the unsnapped poses, the images) while the images' check runs
            # in the fit's processes, the main process waiting (1.6 s of 10 on the 29 Oct scan; 2026-11-05)
            from concurrent.futures import ThreadPoolExecutor   # noqa: PLC0415
            ahead = ThreadPoolExecutor(1, thread_name_prefix="atlas-tears")
            cand = [it for it in use if it.section.enabled and it.section.placement.plane != "sagittal"]
            fut = ahead.submit(lambda: dict(zip(map(id, cand), _tear_looks([Face(it, False, 0.0, "")
                                                                            for it in cand], atlas, ch))))
        faces = _detect_faces(items, atlas, channels, um, min_z, mask_channel, progress, reach, tilt_sd)
        if FACE_TEARS and faces:
            if ahead is not None and len(faces) >= 2:
                got = fut.result()
                looks = [got[id(f.item)] if id(f.item) in got else _tear_look(f.item, atlas, ch) for f in faces]
            else:
                looks = _tear_looks(faces, atlas, ch)
            faces = _tear_faces(faces, atlas, ch, looks)
            faces = _lone_faces(faces, atlas, ch, looks)
    finally:
        if ahead is not None:
            ahead.shutdown(wait=True)
        for it, pl in zip(use, keep):
            it.section.placement = pl
    return faces


def tear_side(it: Item, atlas: Atlas, channel: str) -> int:
    """Which of the animal's hemispheres a section is torn on, as it is placed: +1 left, -1 right (plane_labels'
    hemispheres), 0 where it is not clearly torn on one side (_tear_amounts)."""
    return _torn_of(_tear_amounts(it, atlas, channel))


def _torn_of(got: Optional[dict]) -> int:
    if got is None:
        return 0
    hi, lo = (1, -1) if got[1] >= got[-1] else (-1, 1)
    if got[hi] - got[lo] >= TEAR_MM2 and got[hi] >= TEAR_RATIO * got[lo]:
        return hi
    return 0


def _tear_amounts(it: Item, atlas: Atlas, channel: str) -> Optional[dict]:
    """_tear_look's tear amounts."""
    got = _tear_look(it, atlas, channel)
    return None if got is None else got["torn"]


def lone_side(it: Item, atlas: Atlas, channel: str) -> int:
    """Which of the animal's hemispheres a section still has cortex on where the other's has ended (a cut tilted
    left to right reaches one cortex's end before the other's): +1 left, -1 right, 0 where its tissue reaches about
    as far out on both sides (the reach on the shorter side over the longer's at least LONE_RATIO) or where the atlas,
    as placed, reaches out about as far on both sides too (LONE_ATLAS_RATIO: tissue lost, not a cortex ended). As placed;
    a section turned over shows it on the other side."""
    return _lone_of(_tear_look(it, atlas, channel))


def _lone_of(got: Optional[dict]) -> int:
    if got is None:
        return 0
    r = got["reach"]
    hi, lo = (1, -1) if r[1] >= r[-1] else (-1, 1)
    if not (r[hi] > 0 and r[lo] < LONE_RATIO * r[hi]):
        return 0
    a = got.get("atlas_reach")
    if a is not None and min(a.values()) >= LONE_ATLAS_RATIO * max(a.values()):
        return 0                                                # the atlas reaches out on both sides: tissue lost
    return hi


def _tear_look(it: Item, atlas: Atlas, channel: str) -> Optional[dict]:
    """What the tear and lone-cortex cues see of a section as it is placed: {"torn": {+1: mm2, -1: mm2},
    "reach": {+1: um, -1: um}} - how torn it is on each of the animal's sides, and how far its tissue reaches out
    from the midline on each.

    How torn a section is on each of the animal's sides as it is placed, {+1 left, -1 right: mm2}: glass inside
    the atlas's outline larger than TEAR_HOLE_MM2 (a crack) plus tissue outside it (a piece pushed out, counted on
    the side of the atlas nearest it) - on the snap's image of it (snap_image, kept from the scan).
    None where no piece of the atlas there spans the midline (TEAR_ACROSS) or there is no tissue. A section turned over shows
    its tear on the other side."""
    sec = it.section
    if sec.placement is None or not channel:
        return None
    try:
        img, upx = snap_image(it.slide, sec, channel)
        tissue = tissue_mask(img, upx)
        if tissue is None:
            return None
        labels, hemi, _u = section_labels(it.slide, sec, atlas, upx, margin_um=0.0)
    except Exception as exc:                                    # noqa: BLE001 - outside the slide, no image: no cue
        log.debug("atlas: section %d's tear not looked for: %s", it.number, exc)
        return None
    h, w = min(labels.shape[0], tissue.shape[0]), min(labels.shape[1], tissue.shape[1])
    labels, hemi, tissue = labels[:h, :w], hemi[:h, :w], tissue[:h, :w]
    brain = labels > 0
    k = max(1, int(round(TEAR_ERODE_UM / upx)))
    inner = ndimage.binary_erosion(brain, iterations=k)
    lab, n = ndimage.label(inner)
    left, right = np.bincount(lab[hemi > 0], minlength=n + 1), np.bincount(lab[hemi < 0], minlength=n + 1)
    across = [k for k in range(1, n + 1) if left[k] and right[k]]   # pieces of the atlas spanning the midline
    if not across or np.bincount(lab.ravel(), minlength=n + 1)[across].max() < TEAR_ACROSS * inner.sum():
        return None
    mm2 = (upx / 1000.0) ** 2
    glass = inner & ~tissue
    gl, ng = ndimage.label(glass)
    if ng:                                                      # (pixel counts: whole numbers, as ndimage.sum's)
        big = np.nonzero(np.bincount(gl.ravel(), minlength=ng + 1)[1:] * mm2 >= TEAR_HOLE_MM2)[0] + 1
        glass = np.isin(gl, big)
    out = tissue & ~ndimage.binary_dilation(brain, iterations=k)
    if out.any():                                               # pushed-out tissue: the side of the atlas nearest it
        _d, (ri, ci) = ndimage.distance_transform_edt(~brain, return_indices=True)
        side_out = hemi[ri, ci]
    else:
        side_out = hemi
    torn = {s: float(((glass & (hemi == s)).sum() + (out & (side_out == s)).sum()) * mm2) for s in (1, -1)}
    r0, c0, r1, c1 = sec.box                                    # the tissue's reach out from the midline, each side
    su = it.slide.um_per_px
    xs = (np.arange(w) + 0.5) * upx - (c1 - c0) * su / 2.0
    ys = (np.arange(h) + 0.5) * upx - (r1 - r0) * su / 2.0
    yy, xx = np.nonzero(tissue)
    gy, gx = np.nonzero(brain)
    pl = sec.placement
    if isinstance(pl, Placement):
        # plane_points' ML alone, as it works it out ((c + x U) + y V, in float64): the same bits, a third the time
        U, V = pl.vectors()
        c_ml, u_ml, v_ml = float(pl.ml_um), U[2], V[2]
        ml = (c_ml + xs[xx] * u_ml + ys[yy] * v_ml) - atlas.midline_ml_um
        gml = (c_ml + xs[gx] * u_ml + ys[gy] * v_ml) - atlas.midline_ml_um
    else:
        ml = pl.plane_points(np.stack([xs[xx], ys[yy]], -1))[:, 2] - atlas.midline_ml_um
        gml = pl.plane_points(np.stack([xs[gx], ys[gy]], -1))[:, 2] - atlas.midline_ml_um
    plus = gml > 0                                              # which of the animal's sides +ML is
    up = 1 if not plus.any() or np.mean(hemi[gy[plus], gx[plus]] > 0) >= 0.5 else -1
    far = float(np.percentile(ml, 99.5)) if ml.size else 0.0
    near = float(-np.percentile(ml, 0.5)) if ml.size else 0.0
    # the atlas's own reach, each side, as placed: over the whole plane across the section's rows, not only its box
    # (a lone hemisphere's box ends at the midline)
    aml = _atlas_ml_wide(pl, atlas, (c1 - c0) * su, (r1 - r0) * su)
    afar = float(np.percentile(aml, 99.5)) if aml.size else 0.0
    anear = float(-np.percentile(aml, 0.5)) if aml.size else 0.0
    return {"torn": torn, "reach": {up: max(far, 0.0), -up: max(near, 0.0)}, "up": up,
            "atlas_reach": {up: max(afar, 0.0), -up: max(anear, 0.0)}}


def _isocortex_ids(atlas: Atlas) -> np.ndarray:
    """The atlas's isocortex labels (every structure under Isocortex), kept on the atlas."""
    ids = getattr(atlas, "_isocortex_ids", None)
    if ids is None:
        st = getattr(atlas, "structures", None) or {}
        ids = np.array(sorted(sid for sid, s in st.items()
                              if any(st.get(int(p), {}).get("acronym") == "Isocortex"
                                     for p in s.get("structure_id_path", []))), np.int64)
        try:
            atlas._isocortex_ids = ids
        except AttributeError:                                  # a read-only stand-in: work it out each time
            pass
    return ids


def _atlas_ml_wide(pl, atlas: Atlas, box_w_um: float, box_h_um: float) -> np.ndarray:
    """The ML (from the atlas's midline, um) of every point of the atlas's isocortex in a placement's plane, over the
    rows of the section's box and LONE_WIDE_UM beyond its sides on a LONE_GRID_UM grid: how far the cortex reaches
    out on each side as placed, which a box holding one hemisphere alone cannot show (its box ends at the midline),
    and the whole brain does not (the cerebellum and brainstem reach out on both sides where one cortex has ended;
    2026-12-05, item 25)."""
    half = (box_w_um / 2.0, box_h_um / 2.0)
    xs = np.arange(-half[0] - LONE_WIDE_UM, half[0] + LONE_WIDE_UM + LONE_GRID_UM, LONE_GRID_UM)
    ys = np.arange(-half[1] + LONE_GRID_UM / 2.0, half[1], LONE_GRID_UM)
    labels, _hemi = plane_labels(pl, atlas, xs, ys, half)
    gy, gx = np.nonzero(np.isin(labels, _isocortex_ids(atlas)))
    if isinstance(pl, Placement):
        U, V = pl.vectors()
        return (float(pl.ml_um) + xs[gx] * U[2] + ys[gy] * V[2]) - atlas.midline_ml_um
    return pl.plane_points(np.stack([xs[gx], ys[gy]], -1))[:, 2] - atlas.midline_ml_um


def _tear_looks(faces: list, atlas: Atlas, channel: Optional[str]) -> list:
    """_tear_look for each face's section, on threads (None without a channel)."""
    if not channel or len(faces) < 2:
        return [None] * len(faces)
    with _pool("faces") as pool:
        return list(pool.map(lambda f: _tear_look(f.item, atlas, channel), faces))


def _tear_faces(faces: list, atlas: Atlas, channel: Optional[str], looks: Optional[list] = None) -> list:
    """detect_face_down's faces with the torn sections' tears agreeing with their neighbors': a torn section
    (tear_side) whose tear, as it will lie, is on the other side from at least 2 of the torn sections around it
    (TEAR_REACH each side, within TEAR_SPAN places) and more than twice as many as agree with it, is turned the
    other way - unless the neighbors' images had decided how it lies (turned over or kept), then it is left
    unsure. Faces in series order."""
    if not channel or len(faces) < 3:
        return faces
    if looks is None:
        with _pool("faces") as pool:
            sides = list(pool.map(lambda f: tear_side(f.item, atlas, channel), faces))
    else:
        sides = [_torn_of(None if g is None else g["torn"]) for g in looks]
    torn = [i for i, s in enumerate(sides) if s]
    log.info("atlas: torn sections (side): %s", ", ".join(f"{faces[i].item.number} ({'L' if sides[i] > 0 else 'R'})"
                                                          for i in torn) or "none")
    if len(torn) < 3:
        return faces
    eff = {i: -sides[i] if faces[i].flip else sides[i] for i in torn}   # as each will lie
    out = list(faces)
    for k, i in enumerate(torn):
        before = [j for j in torn[max(0, k - TEAR_REACH):k] if i - j <= TEAR_SPAN]
        after = [j for j in torn[k + 1:k + 1 + TEAR_REACH] if j - i <= TEAR_SPAN]
        near = before + after
        other = sum(eff[j] != eff[i] for j in near)
        same = len(near) - other
        if other < 2 or other <= 2 * same:
            continue
        f = faces[i]
        if f.status in ("turned over", "kept"):
            out[i] = Face(f.item, False, f.evidence, "unsure")
            log.info("atlas: section %d torn on the other side from its neighbors, but their images say how it "
                     "lies: left unsure", f.item.number)
        else:
            out[i] = Face(f.item, not f.flip, f.evidence, "turned over" if not f.flip else "kept")
            log.info("atlas: section %d torn on the other side from the torn sections around it: %s",
                     f.item.number, "turned over" if not f.flip else "kept as placed")
    return out


def _lone_faces(faces: list, atlas: Atlas, channel: Optional[str], looks: Optional[list] = None) -> list:
    """detect_face_down's faces with the sections whose one cortex has ended (lone_side) left with the cortex the
    series' cut keeps: a cut tilted left to right reaches the end of the cortex on the side where its plane lies
    further back (front, in the brain's front half) first, so the last sections keep the other side's. The series'
    plane: the median of its sections' as they will lie (most lie face up). A section whose one cortex is on the side
    the plane says has ended is turned the other way - unless the neighbors' images had decided how it lies, then
    left unsure; nothing where the series is cut within LONE_MIN_TILT_DEG of square."""
    if not channel or len(faces) < 2:
        return faces
    if looks is None:
        looks = _tear_looks(faces, atlas, channel)
    sides = [_lone_of(g) for g in looks]
    lone = [i for i, s in enumerate(sides) if s]
    log.info("atlas: sections with one cortex ended (side left): %s",
             ", ".join(f"{faces[i].item.number} ({'L' if sides[i] > 0 else 'R'})" for i in lone) or "none")
    if not lone:
        return faces
    slopes = []                                                 # the plane's AP per um of ML, as each will lie
    for f in faces:
        n = f.item.section.placement.normal()
        if abs(n[0]) > 1e-6:
            slopes.append((-n[2] / n[0]) * (-1.0 if f.flip else 1.0))
    if not slopes:
        return faces
    slope = float(np.median(slopes))
    if abs(math.degrees(math.atan(slope))) < LONE_MIN_TILT_DEG:
        log.info("atlas: the series cut %.2f deg left to right: too square to say which cortex ends first",
                 math.degrees(math.atan(slope)))
        return faces
    out = list(faces)
    for i in lone:
        f = faces[i]
        pl = f.item.section.placement
        up = 1 if (looks[i] or {}).get("up", 1) > 0 else -1     # the animal's side at +ML
        back = pl.ap_um > atlas.extent_um[0] / 2.0              # the brain's back half: the cortex ending
        later = -1 if (slope > 0) == back else 1                # +ML or -ML: where the plane keeps the cortex
        keeps = up * later                                      # that side as the animal's
        side = -sides[i] if f.flip else sides[i]                # as it will lie
        if side == keeps:
            continue
        if f.status in ("turned over", "kept"):
            out[i] = Face(f.item, False, f.evidence, "unsure")
            log.info("atlas: section %d keeps the cortex the series' cut has ended, but the images say how it "
                     "lies: left unsure", f.item.number)
        else:
            out[i] = Face(f.item, not f.flip, f.evidence, "turned over" if not f.flip else "kept")
            log.info("atlas: section %d keeps the cortex the series' cut (%.2f deg) has ended: %s", f.item.number,
                     math.degrees(math.atan(slope)), "turned over" if not f.flip else "kept as placed")
    return out


def _unsnapped(pl: "Placement") -> "Placement":
    """A placement's pose without what a snap adds - its warp (landmarks), the hemispheres' divide and the glass
    between them, its torn pieces: where the snap starts from (snap_to_tissue's `base`). The face-down step judges
    this, so that placing (before the snap) and Check faces (after it) decide the same: snapped, a series' outlines
    fit its tissue closer and its pairs agree further beyond chance (round 5, 27 Oct 2026: a section's z 4.1 -> 6.8),
    enough to turn a section over in one and not the other."""
    if not (pl.landmarks or pl.divide or pl.gap or pl.pieces or pl.fill or pl.piece_ap):
        return pl
    q = Placement.from_dict(pl.to_dict())
    q.landmarks, q.divide, q.divide_left, q.gap = [], [], 0, []
    q.pieces, q.fill, q.piece_ap = [], [], []
    return q


def _detect_faces(items: list, atlas: Atlas, channels: Sequence[str], um: float, min_z: float,
                  mask_channel: Optional[str], progress, reach: int, tilt_sd: float) -> list:
    """detect_face_down's work, on the placements as they are."""
    use = [it for it in items if it.section.enabled and it.section.placement is not None
           and it.section.placement.plane != "sagittal"]
    if not use:
        return []
    k = normal_axis(use[0].section.placement.plane)
    use.sort(key=lambda it: float(it.section.placement.centre[k]))
    n = len(use)
    views, sides = [], []

    def look(it):
        v = atlas_view(it, atlas, channels, um, mask_channel)
        return v, (view_sides(v) if v is not None else None)

    def judge(ij):
        i, j = ij
        pair = _pair_sides(views[i], sides[i], views[j], sides[j])
        return _agreement(pair) if pair else None
    z, counted = {}, [0] * n
    procs = fit_pool() if n > 2 * reach else None
    if procs is not None:
        try:
            got = _faces_in_processes(procs, use, atlas, channels, um, mask_channel, reach, progress)
        except Exception as exc:                                # noqa: BLE001 - a pool that broke: threads
            log.warning("atlas: the face-down step's processes failed (%s): on threads instead", exc)
            _drop_fit_pool()
            got = None
        if got is not None:
            for i in range(n):                                  # in the order the threads put them
                for j in range(i + 1, min(n, i + 1 + reach)):
                    if (i, j) in got:
                        z[(i, j)] = got[(i, j)]
                        counted[i] += 1
                        counted[j] += 1
            if progress:
                progress(2 * n, 2 * n)
            _release_items(use)
            return _tilt_vetoed(_faces_decided(use, z, counted, min_z, reach), mask_channel, tilt_sd)
    with _pool("faces") as pool:                               # sections side by side, then pairs of them
        for i, (v, sd) in enumerate(pool.map(look, use)):
            views.append(v)
            sides.append(sd)
            if progress:
                progress(i + 1, 2 * n)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 1 + reach))
                 if sides[i] is not None and sides[j] is not None]
        got = iter(pool.map(judge, pairs))
        for i in range(n):
            for j in range(i + 1, min(n, i + 1 + reach)):
                if sides[i] is None or sides[j] is None:
                    continue
                zz = next(got)
                if zz is not None:
                    z[(i, j)] = zz
                    counted[i] += 1
                    counted[j] += 1
            if progress:
                progress(n + i + 1, 2 * n)
    _release_items(use)
    return _tilt_vetoed(_faces_decided(use, z, counted, min_z, reach), mask_channel, tilt_sd)


def _own_tilt(it: Item, channel: str) -> Optional[float]:
    """The left-right cutting tilt (degrees) of a section's own DEPTH reading, as it lies now (the sign reversed
    where its placement is turned over): from this process's store or the slide folder's, never read now. None
    without one."""
    import pickle                                               # noqa: PLC0415
    try:
        key = depth_reading_key(it, channel)
        got = _DEPTH_READINGS.get(key)
        if got is None:
            f = _depth_cache_file(it, channel, key)
            if not f.exists():
                return None
            with open(f, "rb") as fh:
                got = pickle.load(fh)
        tilt = float(((got[0] or {}).get("plane") or {})["ml_tilt"])
    except Exception as exc:                                    # noqa: BLE001 - no DEPTH, no reading: no tilt
        log.debug("atlas: section %d's own cutting tilt not found: %s", it.number, exc)
        return None
    if not math.isfinite(tilt):
        return None
    return -tilt if it.section.placement.mirrored else tilt


def _tilt_vetoed(faces: list, channel: Optional[str], tilt_sd: float) -> list:
    """detect_face_down's faces with those it would turn over left unsure where the section's own cutting tilt
    (_own_tilt) lies more than `tilt_sd` spreads on the side of its series' - the median of its sections' - the
    spread their median distance from it (x 1.4826, at least FACE_TILT_MIN_SD). The sign of a section's tilt
    reverses with its face, and a series is cut at one angle; the images' left-right differences are another
    cue altogether, so the two agree on a section really face down. A series cut with no tilt to speak of tells
    nothing this way, and never more is turned over than without it."""
    if not tilt_sd or not channel or not any(f.flip for f in faces):
        return faces
    tilts = {id(f.item): _own_tilt(f.item, channel) for f in faces}
    have = np.array([t for t in tilts.values() if t is not None], float)
    if len(have) < 3:
        return faces
    mid = float(np.median(have))
    if mid == 0.0:
        return faces
    spread = max(1.4826 * float(np.median(np.abs(have - mid))), FACE_TILT_MIN_SD)
    out = []
    for f in faces:
        t = tilts[id(f.item)]
        if f.flip and t is not None and t * math.copysign(1.0, mid) / spread > tilt_sd:
            log.info("atlas: section %d not turned over: its cutting tilt (%.2f deg) lies as its series' (%.2f, "
                     "spread %.2f)", f.item.number, t, mid, spread)
            f = Face(f.item, False, f.evidence, "unsure")
        out.append(f)
    return out


def _faces_decided(use: list, z: dict, counted: list, min_z: float, reach: int) -> list:
    """detect_face_down's decision from its pairs' agreements `z` ((i, j): z) and how many each section has."""
    n = len(use)
    face = _best_faces(n, z)
    evidence = [0.0] * n
    for (i, j), v in z.items():
        evidence[i] += v * face[i] * face[j]
        evidence[j] += v * face[i] * face[j]
    evidence = [e / math.sqrt(c) if c else 0.0 for e, c in zip(evidence, counted)]
    decided = [i for i in range(n) if counted[i] and evidence[i] >= min_z]
    runs, run = [], []
    for i in decided:                                              # decided sections near enough to be compared
        if run and i - run[-1] > reach:
            runs.append(run)
            run = []
        run.append(i)
    if run:
        runs.append(run)
    final = [1] * n
    for run in runs:
        down = sum(1 for i in run if face[i] < 0)
        way = -1 if (2 * down > len(run) or (2 * down == len(run) and face[run[0]] < 0)) else 1
        for i in run:
            final[i] = face[i] * way
    out = []
    chosen = set(decided)
    for i, it in enumerate(use):
        if not counted[i]:
            out.append(Face(it, False, 0.0, "nothing to judge by"))
        elif i not in chosen:
            out.append(Face(it, False, evidence[i], "unsure"))
        elif final[i] < 0:
            out.append(Face(it, True, evidence[i], "turned over"))
        else:
            out.append(Face(it, False, evidence[i], "kept"))
    return out


def _item_task(it: Item) -> dict:
    """What a worker needs to see a section as `it` shows it: its slide's files, its record, its numbers."""
    src = it.slide.source if isinstance(it.slide, PiecedSlide) else it.slide
    return {"paths": dict(src.paths), "um_per_px": src.um_per_px, "turn": src.turn,
            "unmix": getattr(src, "unmix", {}),
            "section": real_section(it.section).to_dict(), "number": it.number, "slide_index": it.slide_index}


def _worker_item(t: dict) -> Item:
    unmix = t.get("unmix") or {}
    key = (tuple(sorted(t["paths"].items())), t["um_per_px"], t["turn"], json.dumps(unmix, sort_keys=True))
    slide = _WORKER_SLIDES.get(key)
    if slide is None:
        if len(_WORKER_SLIDES) > 8:
            _WORKER_SLIDES.clear()
        slide = _WORKER_SLIDES[key] = Slide(t["paths"], t["um_per_px"], t["turn"])
        slide.set_unmix(unmix)
    return Item(*section_view(slide, Section.from_dict(t["section"])), t["number"], t["slide_index"])


def _worker_atlas(folder: str) -> "Atlas":
    atlas = _WORKER_ATLASES.get(folder)
    if atlas is None:
        atlas = _WORKER_ATLASES[folder] = Atlas(folder)
    return atlas


def _faces_view_task(task: dict) -> tuple:
    """In a fit worker: one section of detect_face_down as atlas_view sees it and its left-right differences
    (view_sides) - (view, sides), (None, None) with too little tissue."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    view = atlas_view(_worker_item(task), _worker_atlas(task["atlas"]), task["channels"], task["um"],
                      task["mask_channel"])
    return view, (view_sides(view) if view is not None else None)


def _faces_pairs_task(task: dict) -> dict:
    """In a fit worker: detect_face_down's pairs of section i with those after it - {(i, j): z} - from their views
    and differences (_faces_view_task), handed in as {k: (view, sides)}."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    i, views = task["i"], task["views"]
    out = {}
    for j in sorted(views):
        if j == i:
            continue
        pair = _pair_sides(views[i][0], views[i][1], views[j][0], views[j][1])
        zz = _agreement(pair) if pair else None
        if zz is not None:
            out[(i, j)] = zz
    return out


def _face_kept(it: Item, channels, um: float, mask_channel) -> bool:
    """Whether a section's images for the face-down step (face_images) are kept - not where the fit has moved its
    pieces since they were taken."""
    try:
        key, folder = _kept_key(it.slide, it.section, {"kind": "faces", "um": float(um),
                                                       "channels": _face_chans(it, channels, mask_channel)})
        return key in _KEPT or (folder / f"{key}.npz").exists()
    except Exception:                                           # noqa: BLE001 - taken as kept: sent on
        return True


def _face_view_here(it: Item, atlas: "Atlas", channels, um: float, mask_channel) -> tuple:
    """_faces_view_task's view and differences of a section, worked out in this process."""
    view = atlas_view(it, atlas, channels, um, mask_channel)
    return view, (view_sides(view) if view is not None else None)


FACE_READ_THREADS = 3              # sections whose images the face-down step reads afresh: this many at a time here


def _faces_in_processes(pool, use: list, atlas: "Atlas", channels, um: float, mask_channel, reach: int,
                        progress=None) -> dict:
    """detect_face_down's pairs in the fit's processes: each section seen once (_faces_view_task, the costliest
    first), and each section's pairs with the `reach` after it judged as soon as those are seen
    (_faces_pairs_task), the views handed on through here - a worker never waits for another, and no section is
    seen twice (2026-10-20: the series in six runs, each seeing three sections past its own, took 7.9 s of
    wall time for 5.2 s of each process's work, the run with the pieced sections the last). A section whose
    images are not kept (pieces the fit moved) is seen here instead, on threads (FACE_READ_THREADS): reading
    them is mostly waiting on the disk (run E's 7 pieced: 7.4 s of the workers' 30), the workers meanwhile at the
    rest. {(i, j): z}."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait   # noqa: PLC0415
    n = len(use)
    settings = _fit_settings()
    base = {"settings": settings, "atlas": str(atlas.folder), "channels": list(channels), "um": um,
            "mask_channel": mask_channel}

    def size(i):
        r0, c0, r1, c1 = use[i].section.box
        return float((r1 - r0) * (c1 - c0)) * use[i].slide.um_per_px ** 2
    here = [i for i in range(n) if not _face_kept(use[i], channels, um, mask_channel)]
    readers = ThreadPoolExecutor(FACE_READ_THREADS, thread_name_prefix="faces-read") if here else None
    pending = {readers.submit(_face_view_here, use[i], atlas, channels, um, mask_channel): i
               for i in sorted(here, key=size, reverse=True)}
    read_here = set(pending)
    for i in sorted(set(range(n)) - set(here), key=size, reverse=True):      # the largest first
        pending[pool.submit(_faces_view_task, {**_item_task(use[i]), **base})] = i
    if readers is not None:
        readers.shutdown(wait=False)                            # (its work is in; it ends with it)
    seen, sent, got, done = {}, set(), {}, 0
    wanted = [min(i, reach) + 1 for i in range(n)]              # the pair tasks each view goes to (its own too)
    while pending:
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for f in finished:
            i = pending.pop(f)
            if f in read_here and f.exception() is not None:    # not seen here: by a worker, as the rest
                log.debug("atlas: section %d not seen here for the face-down step: %s", use[i].number,
                          f.exception())
                pending[pool.submit(_faces_view_task, {**_item_task(use[i]), **base})] = i
                continue
            r = f.result()
            done += 1
            if i >= 0:
                seen[i] = r
                for k in range(max(0, i - reach), i + 1):       # the pair tasks this view completes
                    ks = range(k, min(n, k + 1 + reach))
                    if k in sent or any(j not in seen for j in ks):
                        continue
                    sent.add(k)
                    views = {j: seen[j] for j in ks if seen[j][1] is not None}
                    if k in views and len(views) > 1:
                        pending[pool.submit(_faces_pairs_task, {"settings": settings, "i": k,
                                                                "views": views})] = -1
                    else:
                        done += 1                               # nothing to pair
                    for j in ks:                                # a view sent to all its pairs: let go
                        wanted[j] -= 1
                        if wanted[j] == 0:
                            seen[j] = None
            else:
                got.update(r)
            if progress:
                progress(done, 2 * n)
    return got


def turn_over(items: list, atlas: Atlas, which: Iterable) -> int:
    """Turn the given sections over - their placements' sides swapped (Placement.swapped_sides)."""
    n = 0
    chosen = {id(it.section) for it in which}
    for it in items:
        if id(it.section) in chosen and it.section.placement is not None:
            it.section.placement = it.section.placement.swapped_sides(atlas.midline_ml_um)
            n += 1
    return n


# --------------------------------------------------------------------------------------- the labels

def _runs_mask(runs, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Rows of runs ([y, x0, x1, dy], section um: Placement.gap) on the grid xs x ys."""
    out = np.zeros((len(ys), len(xs)), bool)
    for y_, x0_, x1_, dy_ in runs:
        rows_ = np.abs(ys - y_) <= dy_ / 2.0
        cols_ = (xs >= x0_) & (xs <= x1_)
        if rows_.any() and cols_.any():
            out[np.ix_(rows_, cols_)] = True
    return out


def _mask_runs(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> list:
    """A mask on the grid xs x ys (evenly spaced) as rows of runs [y, x0, x1, dy] in section um (_runs_mask's)."""
    px = float(abs(xs[1] - xs[0])) if len(xs) > 1 else 1.0
    py = float(abs(ys[1] - ys[0])) if len(ys) > 1 else px
    runs = []
    for r in np.flatnonzero(mask.any(1)):
        cols = np.flatnonzero(mask[r])
        starts = np.r_[cols[0], cols[1:][np.diff(cols) > 1]]
        ends = np.r_[cols[:-1][np.diff(cols) > 1], cols[-1]]
        runs += [[float(ys[r]), float(xs[a]) - px / 2.0, float(xs[b]) + px / 2.0, py] for a, b in zip(starts, ends)]
    return runs


def _fill_labels(labels: np.ndarray, hemi: np.ndarray, where: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                 gap: list = ()) -> None:
    """Placement.fill: in place, each cell of `where` the atlas shows no brain at given the label (and hemisphere)
    of the nearest cell it does show brain at."""
    if not where.any() or not (labels > 0).any():
        return
    px = abs(float(xs[1] - xs[0])) if len(xs) > 1 else SNAP_UM
    # (closed: drawn on another grid than they were found on, its runs miss a row here and there - left bare, a
    # dotted line; the glass emptied, the gap, not filled)
    m = ndimage.binary_closing(where, structure=np.ones((3, 3), bool), border_value=0) | where
    m &= labels == 0
    if gap:
        m &= ~_runs_mask(gap, xs, ys)
    if not m.any():
        return
    pad = int(math.ceil(SNAP_PIECE_FILL_UM / max(px, 1e-6))) + 2
    rr, cc = np.nonzero(m)
    r0, r1 = max(0, rr.min() - pad), min(labels.shape[0], rr.max() + pad + 1)
    c0, c1 = max(0, cc.min() - pad), min(labels.shape[1], cc.max() + pad + 1)
    sub, subh = labels[r0:r1, c0:c1], hemi[r0:r1, c0:c1]
    if not (sub > 0).any():
        return
    _d, (ir, ic) = ndimage.distance_transform_edt(sub == 0, return_indices=True)
    ms = m[r0:r1, c0:c1]
    src_r, src_c = ir[ms], ic[ms]
    sub[ms], subh[ms] = sub[src_r, src_c], subh[src_r, src_c]


def _plane_labels_unsplit(pl: Placement, atlas: Atlas, xs: np.ndarray, ys: np.ndarray, half: tuple,
                          spacing_um: float = 40.0) -> tuple:
    q = Placement.from_dict(pl.to_dict())
    q.divide_left = 0                                           # plane_labels without leaving anything out
    q.gap = []
    return plane_labels(q, atlas, xs, ys, half, spacing_um)


def plane_labels(pl: Placement, atlas: Atlas, xs: np.ndarray, ys: np.ndarray, half: tuple,
                 spacing_um: float = 40.0) -> tuple:
    """_plane_labels's - and, while a snap_to_tissue runs, kept: a snap draws the same placement on the same grid
    again and again (each pass's start is the last one's result, a torn piece's look at the plain snap...; 18 of
    46 s on the 29 Oct brain, 2026-11-06). Copies handed out (callers write into them)."""
    cache = getattr(_SNAP_GRIDS, "cache", None)
    if cache is None:
        return _plane_labels(pl, atlas, xs, ys, half, spacing_um)
    import hashlib                                              # noqa: PLC0415
    import pickle                                               # noqa: PLC0415
    xs_ = np.ascontiguousarray(xs, np.float64)
    ys_ = np.ascontiguousarray(ys, np.float64)
    h_ = hashlib.blake2b(pickle.dumps(pl.to_dict(), 4), digest_size=20)
    h_.update(xs_.tobytes())
    h_.update(ys_.tobytes())
    key = ("labels", id(atlas), h_.digest(), repr(half), float(spacing_um))
    got = cache.get(key)
    if got is None:
        got = cache[key] = _plane_labels(pl, atlas, xs, ys, half, spacing_um)
    return got[0].copy(), got[1].copy()


def _plane_labels(pl: Placement, atlas: Atlas, xs: np.ndarray, ys: np.ndarray, half: tuple,
                  spacing_um: float = 40.0) -> tuple:
    """The atlas label (int64) and hemisphere (+1 left, -1 right in the animal; int8) under every point of a
    grid of section points - columns at xs, rows at ys (section micrometers) - of a placement, its landmark
    warp included: atlas.sample(pl.plane_points(pl.warp_grid(xs, ys, half))), the same to the last voxel,
    without building the points. Compiled where numba is (_atlas_kernel), otherwise an axis at a time."""
    xs = np.ascontiguousarray(xs, np.float64)
    ys = np.ascontiguousarray(ys, np.float64)
    U, V = pl.vectors()
    c = np.ascontiguousarray(pl.centre, np.float64)
    res = np.ascontiguousarray(atlas.resolution, np.float64)
    mid = float(atlas.midline_ml_um)
    shape = (len(ys), len(xs))
    ann = np.asarray(atlas.annotation)
    k = _kernels()
    if pl.fill:                                                 # a torn piece's tissue the atlas leaves bare: filled
        q = Placement.from_dict(pl.to_dict())
        q.fill = []
        labels, hemi = plane_labels(q, atlas, xs, ys, half, spacing_um)
        _fill_labels(labels, hemi, _runs_mask(pl.fill, xs, ys), xs, ys, pl.gap)
        return labels, hemi
    if pl.pieces and any(pl.piece_ap):                          # a torn piece cut at another depth: its atlas there
        q = Placement.from_dict(pl.to_dict())
        q.piece_ap = []
        labels, hemi = plane_labels(q, atlas, xs, ys, half, spacing_um)
        gx, gy = np.meshgrid(xs, ys)
        which = pl.piece_of(np.stack([gx, gy], -1))
        for k_, off in enumerate(pl.piece_ap[:len(pl.pieces)]):
            sel = which == k_ + 1
            if off and sel.any():
                q.ap_um = pl.ap_um + float(off)
                l_, h_ = plane_labels(q, atlas, xs, ys, half, spacing_um)
                labels[sel], hemi[sel] = l_[sel], h_[sel]
        return labels, hemi
    if pl.gap and not (pl.divide and pl.divide_left):         # a torn piece's cracks: their glass left empty
        labels, hemi = _plane_labels_unsplit(pl, atlas, xs, ys, half, spacing_um)
        labels[_runs_mask(pl.gap, xs, ys)] = 0
        return labels, hemi
    if pl.divide and pl.divide_left:
        labels, hemi = _plane_labels_unsplit(pl, atlas, xs, ys, half, spacing_um)
        gx, gy = np.meshgrid(xs, ys)
        side = pl.side_of(np.stack([gx, gy], -1))
        want = np.where(side < 0, pl.divide_left, -pl.divide_left)
        dy = [d[1] for d in pl.divide]                          # only along the gap: where the hemispheres touch,
        along = (gy >= min(dy) - SNAP_STEP_UM / 2.0) & (gy <= max(dy) + SNAP_STEP_UM / 2.0)   # nothing left out
        wrong = (labels > 0) & (hemi != want) & along
        labels[wrong] = 0                                       # the gap between the hemispheres stays empty
        for y_, x0_, x1_, dy_ in pl.gap:                        # and its own glass
            rows_ = np.abs(ys - y_) <= dy_ / 2.0
            cols_ = (xs >= x0_) & (xs <= x1_)
            if rows_.any() and cols_.any():
                labels[np.ix_(rows_, cols_)] = 0
        return labels, hemi
    nodes = pl.warp_nodes(xs, ys, half, spacing_um) if pl.landmarks else None   # (after the split's and the gap's)
    if k is not None and ann.ndim == 3:
        labels, hemi = np.empty(shape, np.int64), np.empty(shape, np.int8)
        if nodes is not None:                                   # the warp between its nodes, in the same pass
            coarse, kx, ky = nodes
            k.warped_labels(ann, res, c, U, V, np.ascontiguousarray(coarse[..., 0]),
                            np.ascontiguousarray(coarse[..., 1]), int(kx), int(ky), len(xs), len(ys), mid,
                            labels, hemi)
        elif pl.landmarks:
            g = pl.warp_grid(xs, ys, half, spacing_um)
            k.grid_labels(ann, res, c, U, V, np.ascontiguousarray(g[..., 0]), np.ascontiguousarray(g[..., 1]),
                          mid, labels, hemi)
        else:
            k.plane_labels(ann, res, c, U, V, xs, ys, mid, labels, hemi)
        return labels, hemi
    gx = gy = None
    if pl.landmarks:
        g = pl.warp_grid(xs, ys, half, spacing_um)
        gx, gy = np.ascontiguousarray(g[..., 0]), np.ascontiguousarray(g[..., 1])
    if gx is not None:
        X = [(c[a] + gx * U[a]) + gy * V[a] for a in range(3)]
    else:
        X = [(c[a] + xs * U[a])[None, :] + (ys * V[a])[:, None] for a in range(3)]
    f = [X[a] / res[a] for a in range(3)]
    ok = np.ones(shape, bool)
    for a in range(3):
        ok &= (f[a] >= 0) & (f[a] < ann.shape[a])
    labels = np.zeros(shape, np.int64)
    if ok.any():
        labels[ok] = ann[f[0][ok].astype(np.int64), f[1][ok].astype(np.int64), f[2][ok].astype(np.int64)]
    return labels, np.where(X[2] >= mid, 1, -1).astype(np.int8)


SNAP_WARP_UM = 80.0               # snap_to_tissue: each try's warp scored on nodes this far apart (linear between; the
                                  # labels drawn, 40)
SNAP_UM = 20.0                    # snap_to_tissue: the grid the tissue and the atlas are compared on
SNAP_MAX_UM = 200.0               # ... an outline point is moved in (onto tissue inside it) at most this far - further
                                  # in is damage (a tear, tissue lost), not shrinkage ...
SNAP_FAR_UM = 500.0               # ... or in this far, where the outline along it lies so far out alike (a band of
                                  # atlas beyond a shrunk brain's surface, 0.25-0.4 mm: 2026-10-18, lab 44, 45, 58, 61)
                                  # - not one point by itself (a tear's ragged edge) ...
SNAP_FAR_SPREAD_UM = 400.0        # ... its neighbors' depths within this of each other
SNAP_OUT_UM = 600.0               # ... and out (onto tissue beyond the atlas) this far: tissue is lost, not added - an
                                  # atlas short of the tissue by 0.3-0.5 mm on one hemisphere was left there (2026-10-17)
SNAP_STEP_UM = 200.0              # ... a landmark every this far along the brain's outline
SNAP_CONSISTENT_UM = 120.0        # ... dropped if it moves this much more than its neighbors along the outline
SNAP_BULGE_UM = 400.0             # ... but for tissue bulging out of the atlas, unbroken from the outline to its edge, up to
                                  # this much further out than its neighbors, where the outline is convex (less than half
                                  # the square this far round it brain): taken to that edge (a tear is a notch in,
                                  # not out; a corner 0.25-0.4 mm beyond the atlas's rounded one was cut through, its
                                  # three points dropped against neighbors at 0.03-0.09 mm - AP 2.6 mm, 6 Nov 2026)
SNAP_MIN_SHARE = 0.3              # ... a section snapped only if this share of its outline found a clean edge
SNAP_PIECE_MIN_SHARE = 0.2        # ... a torn piece by itself (_snap_piece) this: a flap curled further than the
                                  # atlas's cortex finds fewer (30 Oct 2026, slide 3 #8: 31 of 132)
SNAP_GAP_MIN_UM = 60.0            # ... the hemispheres taken as lying apart where glass this wide is between them
SNAP_GAP_MAX_UM = 1500.0          # ... and no wider than this
SNAP_DEBUG = False
SNAP_GAP_POINTS = 3               # ... at this many points along the midline at least


_SNAP_GRIDS = threading.local()   # snap_to_tissue: each section's grid, read once while it snaps


def _snap_grid(view, section, channel: str, um: float, margin_um: float = 0.0) -> tuple:
    """_snap_grid_read's, kept while a snap_to_tissue runs (it reads the same grid for each reach it tries and for a
    torn piece): the arrays are shared - not to be written to."""
    cache = getattr(_SNAP_GRIDS, "cache", None)
    if cache is None:
        return _snap_grid_read(view, section, channel, um, margin_um)
    key = (id(view), tuple(section.box), channel, float(um))
    got = cache.get(key)
    if got is None or got[0] < margin_um:                       # read once, with the widest margin a snap asks for
        wide = max(margin_um, SNAP_OUT_UM + 200.0)
        got = cache[key] = (wide, _snap_grid_read(view, section, channel, um, wide))
    wide, g = got
    tissue, xs, ys, half, px_um, off_image, img = g
    d = int(round(wide / px_um)) - int(round(margin_um / px_um))   # its margin's cells beyond the one asked for
    if d <= 0:
        return g
    return (tissue[d:-d, d:-d], xs[d:-d], ys[d:-d], half, px_um, off_image[d:-d, d:-d], img[d:-d, d:-d])


def snap_image(view, section, channel: str, um: float = SNAP_UM) -> tuple:
    """What snap_to_tissue reads of a section: its box at `um`, block means (section_image) - (image, um per px).
    Kept (see _KEPT): fathomscan.atlasprep takes it during the scan, so that the snap after the placement reads
    nothing (0.2 s a section; 2026-10-18). A section the fit cut into pieces is another key: read then."""
    what = {"kind": "snap", "channels": [channel], "um": float(um)}
    got = _kept_get(view, section, what)
    if got is not None:
        return got["img"], float(got["upx"])
    img, upx = section_image(view, section, channel, um, margin_um=0.0, average=True)
    img = _drop_apart(view, section, channel, img, upx)
    _kept_put(view, section, what, {"img": img, "upx": np.float64(upx)})
    return img, upx


def _snap_grid_read(view, section, channel: str, um: float, margin_um: float = 0.0) -> tuple:
    """snap_to_tissue's tissue mask, the section micrometers of its grid's columns and rows, the half box, the
    grid's pixel size, where the grid lies at or past the slide image's edge (the scan's: tissue is cut off
    there) and the image on the grid (0 in the margin) - over the box and `margin_um` round it (the atlas's
    outline can lie outside the box, where the atlas is larger than the tissue; the tissue is the box's only - a
    neighbor's reaches into the margin)."""
    # every island of tissue in the box (a section's hemispheres can lie apart on the slide): the frame's drawn
    # pixels for a section in pieces, else the tissue found in the image - not section_cutout's largest island only.
    # Found in the box alone (as without a margin): over the margin too, a neighbor's tissue in it moved the
    # threshold, and haze above a section counted as tissue (2026-10-17)
    img, upx = snap_image(view, section, channel, um)
    fg = _frame_glass(view, channel)
    if fg is not None:
        # the frame's drawn pixels that are tissue: a piece's outline (lenient: haze kept) draws a band of the glass
        # round it too, 2-23 % of a frame, and the outline fit spread the atlas over it, 100-150 um past the tissue
        # (25 Nov brain, frontal sections in pieces; 2 Dec 2026)
        tissue = img != np.float32(fg)
        found = tissue_mask(img, upx)
        if found is not None and found.any():
            tissue = tissue & _fill_holes(found)
    else:
        tissue = tissue_mask(img, upx)
        tissue = np.zeros(img.shape, bool) if tissue is None else tissue
        if tissue.any() and getattr(view, "channels", None) and                 may_glow(tissue, img, upx, max(1, int(round(GLOW_CONTEXT_UM / upx)))):                     # a coverslip rim's glow is no tissue (rim_glow),
            st = max(1, int(round(upx / view.um_per_px)))      # judged with GLOW_CONTEXT_UM of the slide round the box
            mp = max(1, int(round(GLOW_CONTEXT_UM / upx)))
            R0, C0 = section.box[0] - mp * st, section.box[1] - mp * st
            h_, w_ = tissue.shape
            big = section_image(view, Section(0, (R0, C0, R0 + (h_ + 2 * mp) * st, C0 + (w_ + 2 * mp) * st)),
                                channel, upx, margin_um=0.0, average=True)[0]
            tb = tissue_mask(big, upx)
            if tb is not None and tb.any() and big.shape[0] >= h_ + mp and big.shape[1] >= w_ + mp:
                oi, oj = (max(0, R0) - R0) // st, (max(0, C0) - C0) // st
                gb = rim_glow(tb, lambda: fine_texture(view, channel, R0 + oi * st, C0 + oj * st, st, big.shape),
                              np.asarray(big, np.float64), upx)[mp - oi:mp - oi + h_, mp - oj:mp - oj + w_]
                if gb.shape == tissue.shape:
                    tissue = tissue & ~gb
    tissue = ndimage.binary_opening(tissue, iterations=1)
    lab, n = ndimage.label(tissue)
    if n:
        sizes = ndimage.sum(tissue, lab, np.arange(1, n + 1))
        keep = np.flatnonzero(sizes * (upx / 1000.0) ** 2 >= 0.05) + 1         # specks of dust left out
        tissue = np.isin(lab, keep)
    tissue = _fill_holes(tissue)
    r0, c0, r1, c1 = section.box                              # the box, or the frame of the pieces
    su = view.um_per_px
    step = max(1, int(round(upx / su)))
    k = int(round(margin_um / (step * su)))                     # the margin, in whole grid cells: glass there
    if k:
        tissue = np.pad(tissue, k, constant_values=False)
        img = np.pad(img, k, constant_values=0.0)
    hx, hy = (c1 - c0) * su / 2.0, (r1 - r0) * su / 2.0
    xs = (np.arange(tissue.shape[1]) * step + step / 2.0 - k * step) * su - hx
    ys = (np.arange(tissue.shape[0]) * step + step / 2.0 - k * step) * su - hy
    off_image = np.zeros_like(tissue)
    if not isinstance(view, PiecedSlide):                       # a frame of pieces has no scan edge
        H_, W_ = view.shape
        rows_s = r0 + (ys + hy) / su                            # slide rows and columns of the grid
        cols_s = c0 + (xs + hx) / su
        near = 2 * step
        off_image[(rows_s <= near) | (rows_s >= H_ - near), :] = True
        off_image[:, (cols_s <= near) | (cols_s >= W_ - near)] = True
    return tissue, xs, ys, (hx, hy), step * su, off_image, img


def _profile(mask: np.ndarray, r: float, c: float, dr: float, dc: float, n: int) -> np.ndarray:
    """mask sampled at (r, c) + k (dr, dc) for k = -n..n (nearest pixel; off the grid False)."""
    k = np.arange(-n, n + 1)
    rr = np.rint(r + k * dr).astype(int)
    cc = np.rint(c + k * dc).astype(int)
    ok = (rr >= 0) & (rr < mask.shape[0]) & (cc >= 0) & (cc < mask.shape[1])
    out = np.zeros(len(k), bool)
    out[ok] = mask[rr[ok], cc[ok]]
    return out


SNAP_PIN_UM = 600.0               # ... outline this far from any point that found its edge is pinned where it is
SNAP_STRETCH = 2.0                # ... and only if the brain's areas (2nd-98th percentile) are stretched no more than
                                  # this x or squeezed under its inverse, and nowhere folded


def _warp_gentle(pl: "Placement", half: tuple, xs: np.ndarray, ys: np.ndarray, brain: np.ndarray,
                 grid_um: float = 100.0, piece_area: Optional[dict] = None) -> bool:
    """Whether a placement's warp keeps every part of the brain (`brain`: the grid xs, ys) within SNAP_STRETCH of
    its area, folding nowhere - the area change (the Jacobian's determinant) on a grid_um grid. piece_area: {k: the
    area change a torn piece k (Placement.pieces, from 1) was stretched by on purpose (_piece_stretch)} - its warp
    judged from there."""
    if not pl.landmarks:
        return True
    gx = np.arange(float(xs[0]), float(xs[-1]) + grid_um, grid_um)
    gy = np.arange(float(ys[0]), float(ys[-1]) + grid_um, grid_um)
    if len(gx) < 3 or len(gy) < 3:
        return True
    W = pl.warp_grid(gx, gy, half)
    dxx, dxy = np.gradient(W[..., 0], grid_um, axis=1), np.gradient(W[..., 0], grid_um, axis=0)
    dyx, dyy = np.gradient(W[..., 1], grid_um, axis=1), np.gradient(W[..., 1], grid_um, axis=0)
    det = dxx * dyy - dxy * dyx
    ci = np.clip(np.searchsorted(xs, gx), 0, len(xs) - 1)
    ri = np.clip(np.searchsorted(ys, gy), 0, len(ys) - 1)
    inside = ndimage.binary_erosion(brain, iterations=max(1, int(round(200.0 / max(float(xs[1] - xs[0]), 1e-6)))))
    inside = inside[np.ix_(ri, ci)]                             # the brain's inside: at its edge a bend is the point
    if pl.divide:                                               # the jump at the divide itself is meant
        sides = pl.side_of(np.stack(np.meshgrid(gx, gy), -1))
        inside &= ndimage.binary_erosion(sides < 0, iterations=2) | ndimage.binary_erosion(sides > 0, iterations=2)
    if pl.pieces:                                               # and at a torn piece's edge
        which = pl.piece_of(np.stack(np.meshgrid(gx, gy), -1))
        whole = np.zeros_like(inside)
        for k in range(len(pl.pieces) + 1):
            whole |= ndimage.binary_erosion(which == k, iterations=2)
        inside &= whole
        for k, a_ in (piece_area or {}).items():
            det = np.where(which == k, det / max(float(a_), 1e-6), det)
    d = det[inside]
    if d.size == 0:
        return True
    # no fold anywhere inside; the brain as a whole within SNAP_STRETCH (its 2nd-98th percentiles): single cells
    # just inside the outline, where its points' moves meet at slightly different angles, dip further by
    # themselves (a uniformly grown brain, 0.3 at three cells of 400 - 2026-10-17)
    lo_, hi_ = np.percentile(d, [2.0, 98.0])
    return bool(d.min() > 0.0 and lo_ > 1.0 / SNAP_STRETCH and hi_ < SNAP_STRETCH)


def _snap_once_bulged(*a, bulge: bool = True, **k) -> dict:
    """_snap_once, its outline followed out over bulges of tissue (SNAP_BULGE_UM) - and, the bend that takes refused,
    without them: a bulge's move taken where its neighbors' bend allows it, not at the cost of the whole snap (or
    its refine: 2026-11-06, seven sections of the 29 Oct brain kept their first snap only)."""
    n0 = getattr(_SNAP_GRIDS, "bulged", 0)
    rep = _snap_once(*a, bulge=bulge, **k)
    # (no point followed out over a bulge: without them it is the same snap - not done again)
    if bulge and not rep.get("snapped") and "bend" in str(rep.get("why", "")) and getattr(_SNAP_GRIDS, "bulged", 0) > n0:
        rep = _snap_once(*a, bulge=False, **k)
    return rep


def snap_to_tissue(it, atlas: "Atlas", channel: Optional[str] = None, max_um: float = SNAP_MAX_UM,
                   drop: Optional[list] = None, pieces: bool = True, keep: Optional[tuple] = None,
                   bulge: bool = True, refine: bool = True, spacing_um: float = 0.0) -> dict:
    """_snap_once() reaching out as far as SNAP_OUT_UM, then less (2/3, 1/3, max_um) until a snap passes its
    safeguards: a section whose atlas is short of the tissue far in places, the bend too strong for all of it,
    still snapped as far as it safely goes (2026-10-17). And for a section with a piece torn partly off and bent
    (pieces): the rest snapped without it and the piece's atlas fitted to it by itself (_snap_piece), kept if that
    covers the tissue clearly better. drop, keep: _snap_once's. spacing_um: the series' sections' (0: not known)."""
    pl = it.section.placement
    if pl is None:
        return {"snapped": False, "why": "not placed"}
    if getattr(_SNAP_GRIDS, "cache", None) is None:               # the outermost call: its grids kept while it runs
        _SNAP_GRIDS.cache = {}
        try:
            return snap_to_tissue(it, atlas, channel, max_um, drop, pieces, keep, bulge, refine, spacing_um)
        finally:
            _SNAP_GRIDS.cache = None
    channel = channel or it.slide.channels[0]
    before = Placement.from_dict(pl.to_dict())
    bulged0 = getattr(_SNAP_GRIDS, "bulged", 0)
    tried, rep = None, None
    for out_um in sorted({SNAP_OUT_UM, round(SNAP_OUT_UM * 2 / 3), round(SNAP_OUT_UM / 3), max_um}, reverse=True):
        if out_um < max_um:
            continue
        rep = _snap_once_bulged(it, atlas, channel, max_um, out_um, drop, keep, bulge=bulge)
        if rep.get("snapped"):
            rep["out_um"] = out_um
            break
        tried = tried or rep
        if "bend" not in rep.get("why", ""):                    # refused for another reason: reaching less won't help
            break
    rep = rep if rep is not None else tried
    # (the rest of a section with a torn piece, `drop` its piece, as well: snapped once only, its outline was left
    # short where the plain snap's refine reached - a corner of AP 2.6 mm cut through, 6 Nov 2026)
    if rep is not None and rep.get("snapped") and keep is None and refine:
        for _k in range(SNAP_REFINE):                           # the outline taken on again where it fell short
            r2 = _snap_once_bulged(it, atlas, channel, max_um, SNAP_OUT_UM, drop, refine=True, bulge=bulge)
            if not r2.get("snapped"):
                rep["refine_why"] = r2.get("why", "")
                break
            rep["dice_after"] = r2["dice_after"]
            rep["refined"] = _k + 1
    if not pieces:
        if rep is not None and rep.get("snapped") and drop is None and keep is None and bulge:
            rep["trimmed_mm2"] = _trim_slivers(it, atlas, channel)
        return rep
    if rep is not None and drop is None and keep is None:        # the olfactory bulbs, each half lying by itself
        try:
            got_h = _snap_halves(it, atlas, channel, max_um, before, Placement.from_dict(pl.to_dict()))
        except Exception as exc:                                # noqa: BLE001 - the plain snap stands
            log.warning("atlas: section %d's bulb halves not fitted: %s", it.number, exc)
            got_h = None
        if got_h is not None:
            final_h, rep_h = got_h
            for f_ in Placement.__dataclass_fields__:
                setattr(pl, f_, getattr(final_h, f_))
            rep_h["filled_mm2"] = _fill_pieces(it, atlas, channel)
            return rep_h
    plain_same = getattr(_SNAP_GRIDS, "bulged", 0) == bulged0    # no bulge followed: the snap without them is this one
    plain_now = Placement.from_dict(pl.to_dict()) if plain_same else None

    def unbulged():
        if plain_now is not None:
            return plain_now
        # the plain snap a torn piece is judged against: without bulges - with them, its atlas stretched out over a
        # flap still joined (tissue bulging out) matched the structure there better than the piece fitted by
        # itself, which covered the tissue far better (29 Oct brain, three sections: Dice 0.974 -> 0.932)
        q = Placement.from_dict(before.to_dict())
        keep_ = it.section.placement
        it.section.placement = q
        try:
            snap_to_tissue(it, atlas, channel, max_um, pieces=False, bulge=False)
        finally:
            it.section.placement = keep_
        return q
    try:
        got = _snap_piece(it, atlas, channel, max_um, before, unbulged, spacing_um=spacing_um)
        # no piece torn off: a lobe bent out past the atlas - only where the plain snap held (a placement far off,
        # not snapped, had its whole section taken for a lobe and swung 44 degrees: test_atlas_snap)
        if SNAP_LOBES and rep is not None and rep.get("snapped"):
            if got is None:
                got = _snap_lobes(it, atlas, channel, max_um, before, unbulged, spacing_um)
            else:
                # a piece torn off fitted: a lobe fitted instead, where it covers the tissue clearly better (8 Dec 2026,
                # 25 Nov brain AP 9.2 mm: a hemisphere's 41-um torn piece fitted, the lobe below it left bare; its
                # lobe fitted instead covered it, Dice 0.962 against 0.950)
                lobe = _snap_lobes(it, atlas, channel, max_um, before, unbulged, spacing_um)
                if lobe is not None and lobe[1].get("dice_after", 0.0) > got[1].get("dice_after", 0.0) + LOBE_GAIN:
                    got = lobe
    except Exception as exc:                                    # noqa: BLE001 - the plain snap stands
        log.warning("atlas: section %d's torn piece not fitted: %s", it.number, exc)
        got = None
    if got is None:
        if rep is not None and rep.get("snapped") and drop is None and keep is None:
            rep["trimmed_mm2"] = _trim_slivers(it, atlas, channel)
        return rep
    final, prep = got
    for f_ in Placement.__dataclass_fields__:                   # the same placement object, as the plain snap's
        setattr(pl, f_, getattr(final, f_))
    if prep.get("snapped") and pl.pieces:                       # the rest's outline taken on again, the piece kept
        for _k in range(SNAP_REFINE):
            r2 = _snap_once_bulged(it, atlas, channel, max_um, SNAP_OUT_UM, refine=True)
            if not r2.get("snapped"):
                prep["refine_why"] = r2.get("why", "")
                break
            prep["dice_after"] = r2["dice_after"]
            prep["refined"] = _k + 1
    if prep.get("snapped"):
        prep["trimmed_mm2"] = _trim_slivers(it, atlas, channel)
        prep["filled_mm2"] = _fill_pieces(it, atlas, channel)
    return prep


SNAP_PIECE_REACH_UM = 1000.0      # _snap_piece: a torn piece's atlas sought at most this far from where it lies ...
SNAP_PIECE_TURN = 20.0            # ... turned at most this far (SNAP_PIECE_TURN_APART: a flap lying apart - slide 3 #8's
SNAP_PIECE_TURN_APART = 45.0      # swung out ~35 degrees, 30 Oct 2026) ...
SNAP_PIECE_COLUMN_UM = 1000.0     # ... its atlas the uncovered atlas and, through the same regions, this far on (a
                                  # cortex's depth) ...
SNAP_PIECE_MOVED_UM = 100.0       # ... and taken as torn off only if it then lies at least this far ...
SNAP_PIECE_MOVED_DEG = 3.0        # ... or this many degrees from where it lies (an intact brain cut down its midline
                                  # fissure fits as it lies: 2026-10-18, lab 29)
SNAP_PIECE_AP_STEPS = (-1,)       # _snap_piece: a torn piece's atlas also tried this many sections along AP from the
                                  # plane's - one before it: a part of the block the blade passed over, cut with
                                  # this one (29 Oct brain, AP 9.9 mm: a torn hemisphere's structure 0.59 -> 0.71 a
                                  # section before; none fitted clearly better after; user, 3 Dec 2026)
SNAP_PIECE_AP_SPACING_UM = 150.0  # ... sections this far apart where the series' spacing is not known
SNAP_PIECE_AP_WORSE = 0.05         # ... only for a piece whose structure (as set) is this far below the rest's
SNAP_PIECE_AP_GAIN = 0.07          # ... and kept where it matches the image's structure this much better
SNAP_PIECE_STRETCH = 1.6         # _piece_stretch: a torn piece stretched or squeezed at most this much along each axis
SNAP_PIECE_STRETCH_GAIN = 0.03    # ... where it then overlaps its atlas this much better (Dice) ...
SNAP_PIECE_STRETCH_KEEP = 0.07    # ... unless its structure, not stretched, matches the image's this much better
SNAP_PIECE_STRETCH_REACH_UM = 800.0   # ... shifted at most this far as well
SNAP_PIECE_FILL_UM = 400.0        # _fill_pieces: a torn piece's bare tissue filled this far from its atlas ...
SNAP_PIECE_FILL_ROUND = 0.6       # ... a patch of it with this much of its border on the atlas ...
SNAP_PIECE_FILL_SLIVER_UM = 100.0 # ... or none of it further than this from it
SNAP_PIECE_QUICK = 0.03           # ... looked at first as set by its turn and shift alone: not snapped further if its
                                  # regions then match the image's structure this much worse than the plain snap's ...
                                  # (2026-10-18: those chosen were within 0.015 of it there, those skipped 0.04-0.1 worse)
SNAP_PIECE_CLEAR = 0.05           # ... or, its own edges not clean, set as turned and shifted if that matches this much
                                  # better than the plain snap (coverage-weighted, _snap_piece) ...
SNAP_PIECE_SLIVER = 0.3           # ... the atlas it was moved off and does not fill, in parts under this x its area, left
                                  # empty (glass beside it; slide 3: cortex slivers drawn above four sections) ...
SNAP_PIECE_LOSS = 0.003           # ... and kept unless the atlas then covers the tissue this much worse (Dice) ...
SNAP_PIECE_STRUCTURE = 0.005      # ... or its regions match the image's structure this much worse (_label_fit) than
                                  # the plain snap's - which covers a torn piece's outline as well, by squeezing what
                                  # lies inside it (2026-10-17, run E #46), so a gain is not asked for


def _filled_glass(view, channel: str, tissue: np.ndarray, img: np.ndarray, px_um: float) -> Optional[np.ndarray]:
    """Of a snap grid's tissue (holes filled: _snap_grid_read), the glass it filled in - the image's own tissue mask
    over the grid's image, specks left out; None if not found."""
    rr, cc = np.nonzero(img > 0)
    if not len(rr):
        return None
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    crop = img[r0:r1, c0:c1]
    fg = _frame_glass(view, channel)
    raw_c = (crop != np.float32(fg)) if fg is not None else tissue_mask(crop, px_um)
    if raw_c is None:
        return None
    raw = np.zeros_like(tissue)
    raw[r0:r1, c0:c1] = raw_c
    return ndimage.binary_opening(tissue & ~raw, iterations=1)


FINE_CRACK_SPLIT = 4              # _fine_cracks: the snap grid's cells read this many times finer ...
FINE_CRACK_WIDTH_UM = 150.0       # ... a crack's glass at most this wide on average (its area over its length;
                                  # slide 3 #6's: a hairline, opening to ~0.2 mm where it turns) ...
FINE_CRACK_INSET_UM = 60.0        # ... and this far inside the grid's tissue (the fine mask's edge differs from the
                                  # grid's along the whole outline) ...
FINE_CRACK_JOIN_UM = 600.0        # ... its pieces joined where they come this near (a hairline closes in places:
                                  # slide 3 #6, 0.5 mm)


def _fine_cracks(view, section, channel: str, tissue: np.ndarray, px_um: float) -> Optional[np.ndarray]:
    """Cracks too fine for the snap grid (a hairline crack ~10 um wide, its cells tissue on the grid: 30 Oct 2026,
    slide 3 #6's left cortex torn off along its whole height): the image read FINE_CRACK_SPLIT times finer, its own
    tissue mask's glass inside the grid's tissue, in thin (FINE_CRACK_WIDTH_UM) long (FLAP_DEPTH_UM end to end)
    pieces; on the grid (a cell any of whose fine cells is one, widened a cell) - or None."""
    try:
        fine, fum = section_image(view, section, channel, px_um / FINE_CRACK_SPLIT, margin_um=0.0, average=True)
    except Exception:                                           # noqa: BLE001 - no finer look
        return None
    raw = tissue_mask(fine, fum)                                # the image's own glass (a frame of pieces draws its
    if raw is None:                                             # pieces' outlines whole, a crack within them too)
        return None
    k = (tissue.shape[0] - int(np.ceil(fine.shape[0] / FINE_CRACK_SPLIT))) // 2   # the grid's margin, in cells
    inner = ndimage.binary_erosion(tissue, iterations=max(1, int(round(FINE_CRACK_INSET_UM / px_um))))[k:, k:]
    up = np.kron(inner, np.ones((FINE_CRACK_SPLIT, FINE_CRACK_SPLIT), bool))
    hh, ww = min(up.shape[0], raw.shape[0]), min(up.shape[1], raw.shape[1])
    cand = up[:hh, :ww] & ~raw[:hh, :ww]
    lab_, n_ = ndimage.label(cand, structure=np.ones((3, 3)))
    if not n_:
        return None
    out = np.zeros(tissue.shape, bool)
    for j, sl_ in enumerate(ndimage.find_objects(lab_), 1):
        comp = lab_[sl_] == j
        rr, cc = np.nonzero(comp)
        if len(rr) < 10:
            continue
        length = math.hypot(rr.max() - rr.min(), cc.max() - cc.min()) * fum
        if length < FLAP_DEPTH_UM or len(rr) * fum * fum / length > FINE_CRACK_WIDTH_UM:
            continue
        gr = (rr + sl_[0].start) // FINE_CRACK_SPLIT + k
        gc = (cc + sl_[1].start) // FINE_CRACK_SPLIT + k
        ok = (gr < out.shape[0]) & (gc < out.shape[1])
        out[gr[ok], gc[ok]] = True
    if not out.any():
        return None
    from scipy.spatial import cKDTree                           # noqa: PLC0415
    lab_o, n_o = ndimage.label(out, structure=np.ones((3, 3)))
    pts = [np.argwhere(lab_o == j + 1) for j in range(n_o)]
    for a_ in range(n_o):                                       # each pair's nearest cells, if near enough: a line
        tree = cKDTree(pts[a_])
        for b_ in range(a_ + 1, n_o):
            d_, i_ = tree.query(pts[b_])
            j_ = int(np.argmin(d_))
            if d_[j_] * px_um > FINE_CRACK_JOIN_UM:
                continue
            (r1, c1), (r2, c2) = pts[a_][i_[j_]], pts[b_][j_]
            n_l = int(max(abs(r1 - r2), abs(c1 - c2))) + 1
            out[np.rint(np.linspace(r1, r2, n_l)).astype(int), np.rint(np.linspace(c1, c2, n_l)).astype(int)] = True
    return ndimage.binary_dilation(out, iterations=1) & tissue


def _label_fit(img: np.ndarray, zone: np.ndarray, labels: np.ndarray) -> float:
    """How well atlas regions match the image's own structure over `zone`: the share of the image's variance there
    (smoothed a little, in log) that lies between the regions rather than within them (the correlation ratio)."""
    v = np.log(np.maximum(ndimage.gaussian_filter(np.asarray(img, np.float32), 1.0), 1e-3))
    sel = zone & (labels > 0)
    if sel.sum() < 50:
        return 0.0
    x, lab_ = v[sel].astype(np.float64), labels[sel]
    _u, inv = np.unique(lab_, return_inverse=True)
    n = np.bincount(inv)
    mean = np.bincount(inv, x) / n
    tot = float(((x - x.mean()) ** 2).sum())
    return float((n * (mean - x.mean()) ** 2).sum() / max(tot, 1e-12))


SNAP_HALF_SHARE = 0.2            # _snap_halves: the atlas in two (the olfactory bulbs), each part at least this share
                                  # of it, and the tissue in two as well, each this share of it ...
SNAP_HALF_APART_UM = 400.0        # ... its halves found, touching on the grid, by wearing it down at most this far ...
SNAP_HALF_TURN = 60.0             # ... each half turned at most this far ...
SNAP_HALF_REACH_UM = 1500.0       # ... and shifted at most this far, to fill its own bulb (the 29 Oct brain's: 1.2-1.4 mm)
SNAP_HALF_SIDE = 0.95             # ... each of the atlas's two parts at least this much on one side (left or right)
SNAP_HALF_UPSIDE = 0.1           # ... turned upside down where the regions then match the image this much better ...
SNAP_HALF_UPSIDE_LOSS = 0.01      # ... and cover the tissue no more than this worse (Dice)
SNAP_HALF_OLF = 0.5               # ... or, the atlas's brain one part, its two sides' olfactory areas where this much of
                                  # it is olfactory:
                                  # the bulbs drawn joined across the midline below them (25 Nov brain, AP 1.6 mm: 76 %;
                                  # the tissue's bulbs apart, one outline over both overshot below them, 2 Dec 2026), or
                                  # the frontal cortex's caps drawn over them (29 Oct brain, AP 2.0 mm: 53 %, the tissue
                                  # two bulbs with little cortex - the caps left over the glass, 3 Dec 2026)


def _bulb_halves(tissue: np.ndarray, px_um: float) -> Optional[tuple]:
    """The section's tissue in two halves, each at least SNAP_HALF_SHARE of it: where it falls in two as it is,
    or worn down by up to SNAP_HALF_APART_UM (halves touching on the grid by a bridge of haze or tissue, the glass
    between them finer than it), each cell then the nearer half's. (the larger, the smaller) or None. The share
    is of the whole tissue each half takes, not of the worn-down core: a thin bulb wears away faster than a thick
    one, and the bridge wearing through two steps later left it under the share (25 Nov brain, AP 0.3 mm: 20.2 %
    of the core one way, 17.8 % the other - 25 % of the tissue both ways; 9 Dec 2026)."""
    core = tissue
    total = float(tissue.sum())
    for _k in range(int(round(SNAP_HALF_APART_UM / px_um)) + 1):
        lab, n = ndimage.label(core)
        if n >= 2:
            sz = ndimage.sum(core, lab, np.arange(1, n + 1))
            o = np.argsort(sz)[::-1]
            _d, (ri, ci) = ndimage.distance_transform_edt(~np.isin(lab, o[:2] + 1), return_indices=True)
            near = lab[ri, ci]
            ha, hb = tissue & (near == o[0] + 1), tissue & (near == o[1] + 1)
            if min(int(ha.sum()), int(hb.sum())) >= SNAP_HALF_SHARE * total:
                return (ha, hb) if ha.sum() >= hb.sum() else (hb, ha)
        core = ndimage.binary_erosion(core)
        if not core.any():
            return None
    return None


def _half_fit(Fk: np.ndarray, Hk: np.ndarray, px_um: float) -> Optional[tuple]:
    """A half (mask) turned (within SNAP_HALF_TURN, every 2 degrees) and shifted (within SNAP_HALF_REACH_UM) to fill
    the atlas bulb Hk best (Dice, a little off for each move): (score, degrees, rotation, (dy, dx) cells, Dice, its
    center (row, column)) or None - _snap_piece's fit_flap search, scored as a Dice."""
    from scipy.signal import fftconvolve                        # noqa: PLC0415
    h, w = Hk.shape
    fr, fc = np.nonzero(Fk)
    cen = np.array([fr.mean(), fc.mean()])
    reach = int(round(SNAP_HALF_REACH_UM / px_um))
    Hf = Hk.astype(np.float32)
    h_sum = float(Hk.sum())
    yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    move_cost = np.hypot(yy, xx) / reach
    best = None
    for deg in np.arange(-SNAP_HALF_TURN, SNAP_HALF_TURN + 0.01, 2.0):
        t_ = math.radians(float(deg))
        R_ = np.array([[math.cos(t_), -math.sin(t_)], [math.sin(t_), math.cos(t_)]])
        q = (np.column_stack([fr, fc]) - cen) @ R_.T + cen
        qr, qc = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
        ok = (qr >= 0) & (qr < h) & (qc >= 0) & (qc < w)
        qr, qc = qr[ok], qc[ok]
        if not len(qr):
            continue
        r0, r1, c0, c1 = max(0, qr.min() - 2), min(h, qr.max() + 3), max(0, qc.min() - 2), min(w, qc.max() + 3)
        mb = np.zeros((r1 - r0, c1 - c0), bool)
        mb[qr - r0, qc - c0] = True
        mb = ndimage.binary_closing(mb, iterations=1) | mb
        mr, mc = np.flatnonzero(mb.any(1)), np.flatnonzero(mb.any(0))
        a0, a1, b0, b1 = mr[0] + r0, mr[-1] + 1 + r0, mc[0] + c0, mc[-1] + 1 + c0
        m_box = mb[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        m_sum = float(mb.sum())
        Hw = np.zeros((a1 - a0 + 2 * reach, b1 - b0 + 2 * reach), np.float32)
        y0, y1, x0, x1 = max(0, a0 - reach), min(h, a1 + reach), max(0, b0 - reach), min(w, b1 + reach)
        Hw[y0 - (a0 - reach):y1 - (a0 - reach), x0 - (b0 - reach):x1 - (b0 - reach)] = Hf[y0:y1, x0:x1]
        o_ = fftconvolve(Hw, m_box.astype(np.float32)[::-1, ::-1], mode="valid")
        if o_.shape != move_cost.shape:
            continue
        dice = 2.0 * o_ / (m_sum + h_sum)
        score = dice - 0.02 * (move_cost + abs(deg) / SNAP_HALF_TURN)
        k_ = int(np.argmax(score))
        iy, ix = divmod(k_, score.shape[1])
        if best is None or score[iy, ix] > best[0]:
            best = (float(score[iy, ix]), float(deg), R_, (iy - reach, ix - reach), float(dice[iy, ix]), cen)
    return best


def _snap_halves(it, atlas: "Atlas", channel: str, max_um: float, before: "Placement",
                 plain: "Placement") -> Optional[tuple]:
    """_snap_halves_way from the placement as it is and turned upside down: two bulbs cover their tissue alike either
    way up, but their layers match the image's one way only - turned kept where the regions match the image's
    structure clearly better so (SNAP_HALF_UPSIDE) and it covers the tissue as well (29 Oct brain, AP 2.0 mm: set
    upright from a neighbor's pose, the bulbs upside down - structure 0.16, turned 0.41; user, 3 Dec 2026)."""
    got = _snap_halves_way(it, atlas, channel, max_um, before, plain)
    if got is None:
        return None
    try:
        got_t = _snap_halves_way(it, atlas, channel, max_um, turned(before, 180.0), plain)
    except Exception as exc:                                    # noqa: BLE001 - as it is, then
        log.debug("atlas: section %d's bulb halves not tried upside down: %s", it.number, exc)
        got_t = None
    if got_t is None:
        return got
    tissue, xs, ys, half, _px, _off, img = _snap_grid(it.slide, it.section, channel, SNAP_UM, SNAP_OUT_UM + 200.0)

    def structure(q):
        lab = plane_labels(q, atlas, xs, ys, half, SNAP_WARP_UM)[0]
        h, w = min(tissue.shape[0], lab.shape[0]), min(tissue.shape[1], lab.shape[1])
        return _label_fit(img[:h, :w], tissue[:h, :w], lab[:h, :w])
    s0, s1 = structure(got[0]), structure(got_t[0])
    d0, d1 = got[1]["dice_after"], got_t[1]["dice_after"]
    log.info("atlas: section %d bulb halves upside down: structure %.3f -> %.3f, Dice %.3f -> %.3f", it.number,
             s0, s1, d0, d1)
    if s1 >= s0 + SNAP_HALF_UPSIDE and d1 >= d0 - SNAP_HALF_UPSIDE_LOSS:
        got_t[1]["upside_down"] = True
        return got_t
    return got


def _snap_halves_way(it, atlas: "Atlas", channel: str, max_um: float, before: "Placement",
                     plain: "Placement") -> Optional[tuple]:
    """The olfactory bulbs cut in front of the rest of the brain: the atlas there in two, each bulb by itself, and
    the section's tissue in two halves (_bulb_halves), each lying on the slide turned and shifted its own way - one
    outline drawn over both crossed the glass between them and cut into one (29 Oct brain, AP 0-0.3 mm; user,
    6 Nov 2026). Each half given the bulb it fills better (both pairings tried), its own turn and shift into it
    (_half_fit) and its own snap onto it (the other half left out; that bulb's atlas only), as a torn piece is
    (Placement.pieces: one each); within each half's region the other bulb's atlas, and outside both halves the
    glass, left empty (Placement.gap) - the atlas cut to the tissue (user, 6 Nov: not kept over a half's lost
    tissue). (the placement, the report) if that covers the tissue better (Dice, on the snap's grid) than the
    plain snap, else None."""
    view, section = it.slide, it.section
    tissue, xs, ys, half, px_um, _off, _img = _snap_grid(view, section, channel, SNAP_UM, SNAP_OUT_UM + 200.0)
    base = Placement.from_dict(before.to_dict())
    base.landmarks, base.divide, base.divide_left, base.gap = [], [], 0, []
    base.pieces, base.fill, base.piece_ap = [], [], []
    lab0, hemi0 = plane_labels(base, atlas, xs, ys, half, SNAP_WARP_UM)
    h, w = min(lab0.shape[0], tissue.shape[0]), min(lab0.shape[1], tissue.shape[1])
    tissue, lab0, hemi0, xs, ys = tissue[:h, :w], lab0[:h, :w], hemi0[:h, :w], xs[:w], ys[:h]
    brain = lab0 > 0
    lb, nb = ndimage.label(brain)
    sz = ndimage.sum(brain, lb, np.arange(1, nb + 1)) if nb else np.zeros(0)
    o = np.argsort(sz)[::-1]
    if nb >= 2 and sz[o[1]] >= SNAP_HALF_SHARE * brain.sum():
        bulbs = [lb == o[0] + 1, lb == o[1] + 1]
    elif brain.any() and float(np.isin(lab0[brain], _olfactory_ids(atlas)).mean()) >= SNAP_HALF_OLF:
        # the bulbs joined: each side's olfactory areas its own bulb - not the side's whole brain, whose rest below
        # the bulb took the tissue's lower half and squeezed its layers into the top (29 Oct brain, AP 1.3 mm)
        olf_ = brain & np.isin(lab0, _olfactory_ids(atlas))
        bulbs = [olf_ & (hemi0 > 0), olf_ & (hemi0 < 0)]
        if min(int(bulbs[0].sum()), int(bulbs[1].sum())) < SNAP_HALF_SHARE * brain.sum():
            return None
    else:
        return None
    # the bulbs: each part on one side alone, the two on opposite sides (the hindbrain cut away from the cerebellum,
    # a forebrain's pieces: each across both - the 19 Oct brain's AP 9.8 mm section half off its atlas, 6 Nov 2026)
    sides = []
    for m_ in bulbs:
        left_ = float((hemi0[m_] > 0).mean())
        if max(left_, 1.0 - left_) < SNAP_HALF_SIDE:
            return None
        sides.append(left_ > 0.5)
    if sides[0] == sides[1]:
        return None
    got = _bulb_halves(tissue, px_um)
    if got is None:
        return None
    Fa, Fb = got
    fits = {}
    for i_, j_ in ((0, 0), (0, 1), (1, 0), (1, 1)):
        fits[i_, j_] = _half_fit((Fa, Fb)[i_], bulbs[j_], px_um)
    if any(v is None for v in fits.values()):
        return None
    pair = (0, 1) if fits[0, 0][4] + fits[1, 1][4] >= fits[0, 1][4] + fits[1, 0][4] else (1, 0)
    U, V = base.vectors()
    u_, w_ = base.dual()
    keep_pl = section.placement
    halves, notes = [], []
    gx, gy = np.meshgrid(xs, ys)
    for k, (Fk, beside) in enumerate(((Fa, Fb), (Fb, Fa)), 1):
        Hk = bulbs[pair[k - 1]]
        _sc, deg, R, (dy, dx), _d, cen = fits[k - 1, pair[k - 1]]
        yc, xc = float(np.interp(cen[0], np.arange(h), ys)), float(np.interp(cen[1], np.arange(w), xs))

        def S(x, y, R=R, yc=yc, xc=xc, dy=dy, dx=dx):            # a half's point -> where the plane shows its bulb
            return (R[1, 0] * (y - yc) + R[1, 1] * (x - xc) + xc + dx * px_um,
                    R[0, 0] * (y - yc) + R[0, 1] * (x - xc) + yc + dy * px_um)
        o_ = np.array(S(0.0, 0.0))
        ex, ey = np.array(S(1.0, 0.0)) - o_, np.array(S(0.0, 1.0)) - o_
        Pk = Placement.from_vectors(base.centre + o_[0] * U + o_[1] * V, ex[0] * U + ex[1] * V,
                                    ey[0] * U + ey[1] * V, base.source, base.plane)
        sx, sy = S(gx, gy)
        ci, ri = np.rint((sx - xs[0]) / px_um).astype(np.int64), np.rint((sy - ys[0]) / px_um).astype(np.int64)
        ok = (ci >= 0) & (ci < w) & (ri >= 0) & (ri < h)
        Kk = np.zeros((h, w), bool)
        Kk[ok] = Hk[ri[ok], ci[ok]]
        section.placement = Pk
        try:
            rep_k = snap_to_tissue(it, atlas, channel, max_um, drop=_mask_runs(beside & tissue, xs, ys), pieces=False,
                                   keep=(Kk, xs, ys))
        finally:
            section.placement = keep_pl
        if not rep_k.get("snapped"):
            Pk.landmarks = []                                   # as turned and shifted, not bent
        region = ndimage.binary_dilation(Fk, iterations=max(1, int(round(150.0 / px_um)))) & ~beside
        if halves:
            region &= ~halves[0][0]
        step_ = max(1, int(round(SNAP_STEP_UM / px_um)))
        rr, cc = np.nonzero(region)
        sel = (rr % step_ == 0) & (cc % step_ == 0)
        qpts = np.column_stack([xs[cc[sel]], ys[rr[sel]]])
        A_ = Pk.atlas_points(qpts, half) if Pk.landmarks else Pk.plane_points(qpts)
        pp = np.column_stack([(A_ - base.centre) @ u_, (A_ - base.centre) @ w_])
        lm = [[float(a_), float(b_), float(c_), float(d_), 0, 0, k] for (a_, b_), (c_, d_) in zip(qpts, pp)]
        side = 1 if (hemi0[Hk] > 0).sum() >= (hemi0[Hk] < 0).sum() else -1
        halves.append((region, lm, side))
        notes.append({"deg": deg, "um": round(math.hypot(dy, dx) * px_um), "snapped": bool(rep_k.get("snapped"))})
    final = Placement.from_dict(base.to_dict())
    final.landmarks = halves[0][1] + halves[1][1]
    final.pieces = [_mask_runs(halves[0][0], xs, ys), _mask_runs(halves[1][0], xs, ys)]
    lab_f, hem_f = plane_labels(final, atlas, xs, ys, half, SNAP_WARP_UM)
    lab_f, hem_f = lab_f[:h, :w], hem_f[:h, :w]
    wrong = (lab_f > 0) & ((halves[0][0] & (hem_f != halves[0][2])) | (halves[1][0] & (hem_f != halves[1][2])))
    pad = np.pad(~tissue, 1, constant_values=True)
    lg, _n = ndimage.label(pad)
    outside = np.isin(lg, np.unique(np.concatenate([lg[0], lg[-1], lg[:, 0], lg[:, -1]])))[1:-1, 1:-1]
    final.gap = _mask_runs((~halves[0][0] & ~halves[1][0]) | wrong | outside, xs, ys)

    def dice(q):
        b_ = plane_labels(q, atlas, xs, ys, half, SNAP_WARP_UM)[0][:h, :w] > 0
        return 2.0 * float((b_ & tissue).sum()) / max(float(b_.sum() + tissue.sum()), 1.0)
    d_plain, d_halves = dice(plain), dice(final)
    log.info("atlas: section %d bulb halves: turned %s deg, moved %s um, snapped %s; Dice %.3f (plain snap) -> %.3f",
             it.number, "/".join(f"{n_['deg']:.0f}" for n_ in notes), "/".join(str(n_["um"]) for n_ in notes),
             "/".join(str(n_["snapped"]) for n_ in notes), d_plain, d_halves)
    if d_halves <= d_plain:
        return None
    return final, {"snapped": True, "why": "", "halves": True, "halves_fit": notes,
                   "dice_before": d_plain, "dice_after": d_halves}


LOBE_MIN_MM2 = 0.1                # _flap_from_lobe: tissue left outside the snapped atlas, at least this much ...
LOBE_FAR_UM = 400.0               # ... reaching at least this far out from it ...
LOBE_THICK_UM = 100.0             # ... and this thick (not a strand of membrane or a line of glow) ...
LOBE_HINGE_UM = 800.0             # ... with the tissue of its piece this far in from it: the flap swung out
LOBE_COVERED = 0.5                # ... of a piece the atlas covers at least this share of (not debris lying apart)
LOBE_BRIGHT = (0.85, 2.0)         # ... as bright (its median) as the piece's tissue the atlas covers, within these
                                  # factors: glass at the box's edge, a glow band (0.58-0.74 x) and debris (2.65 x)
                                  # are not (25 Nov brain; the curled cortex ends 1.16-1.65 x, their rims bright)
LOBE_GAIN = 0.005                 # ... and kept only if the atlas then covers the tissue this much better (Dice) than
                                  # the plain snap (a strip at the cerebellum's edge, 0.0014; the cortex ends 0.006-0.019)
LOBE_NECK_MM = 1.0                # ... its flap at least this many mm2 per mm of the hinge it swings on: the end of a
                                  # piece swung on its neck, not a wide stretch of the brain's edge (glass, haze; 0.6-0.8)
LOBE_PIVOT_UM = 150.0             # a lobe's flap turned about its hinge: the hinge's middle moved at most this far
LOBE_TRIES = 2                    # the largest this many lobes tried, one after another


def _flap_from_lobe(tissue: np.ndarray, brain: np.ndarray, off_image: np.ndarray, px_um: float,
                    k: int, img: Optional[np.ndarray] = None) -> Optional[tuple]:
    """A lobe of a piece bent out beyond the atlas the plain snap left (4 Dec 2026, 25 Nov brain, AP 8.2-9.9 mm: the
    ventral end of a cortex lying apart from the brainstem curled out 0.5-0.9 mm past the outline; the snap found
    its edge but covering it stretched the atlas past SNAP_STRETCH, so the snap that passed reached less, and the
    lobe was left bare): the k-th largest such lobe as a flap for _snap_piece - the tissue of its piece within
    LOBE_HINGE_UM of it, cut from the rest along where they meet - its atlas turned and shifted onto it rather
    than stretched. (rest, flap, cut, the cut's middle) as _flap_masks gives them, or None."""
    h, w = min(tissue.shape[0], brain.shape[0]), min(tissue.shape[1], brain.shape[1])
    tissue, brain, off_image = tissue[:h, :w], brain[:h, :w], off_image[:h, :w]
    d_out = ndimage.distance_transform_edt(~brain) * px_um
    r_thick = max(1, int(round(LOBE_THICK_UM / 2.0 / px_um)))
    out = ndimage.binary_opening(tissue & ~brain, iterations=r_thick)
    lab, n = ndimage.label(out)
    if n == 0:
        return None
    near_edge = ndimage.binary_dilation(off_image, iterations=2)
    pieces, _np = ndimage.label(tissue)
    cand = []
    for i in range(1, n + 1):
        L = lab == i
        area = float(L.sum()) * (px_um / 1000.0) ** 2
        if area < LOBE_MIN_MM2 or float(d_out[L].max()) < LOBE_FAR_UM or (L & near_edge).any():
            continue
        ids, cnt = np.unique(pieces[L], return_counts=True)
        pid = int(ids[np.argmax(cnt)])
        if pid == 0:
            continue
        P = pieces == pid
        if float((P & brain).sum()) < LOBE_COVERED * float(P.sum()):
            continue
        if img is not None:                                     # tissue, not glass, glow or debris
            im_ = np.asarray(img, float)[:h, :w]
            ref = float(np.median(im_[P & brain]))
            if not (ref > 0 and LOBE_BRIGHT[0] <= float(np.median(im_[L])) / ref <= LOBE_BRIGHT[1]):
                continue
        cand.append((area, L, P))
    if k >= len(cand):
        return None
    cand.sort(key=lambda c_: -c_[0])
    _a, L, P = cand[k]
    F = P & (ndimage.distance_transform_edt(~L) * px_um <= LOBE_HINGE_UM)
    lab_f, n_f = ndimage.label(F)
    if n_f > 1:                                                  # the part joined to the lobe only
        ids, cnt = np.unique(lab_f[L & F], return_counts=True)
        F = lab_f == int(ids[np.argmax(cnt)])
    rest = tissue & ~F
    if float(F.sum()) * (px_um / 1000.0) ** 2 < 2 * LOBE_MIN_MM2 or rest.sum() < F.sum():
        return None
    C = F & ndimage.binary_dilation(rest, iterations=1)          # the hinge: where the flap meets the rest
    if not C.any():
        return None
    F = F & ~C
    if float(F.sum()) * px_um ** 2 / max(float(C.sum()) * px_um, 1.0) / 1000.0 < LOBE_NECK_MM:
        return None
    rr, cc = np.nonzero(C)
    # the hinge is tissue, not a crack: left out of the cut (as a crack's glass it was left empty, a seam drawn
    # across the tissue where the flap meets the rest - user, 4 Dec 2026), the flap taken up to it
    return rest, F | C, np.zeros_like(C), (float(rr.mean()), float(cc.mean()))


SNAP_LOBES = True


def _snap_lobes(it, atlas: "Atlas", channel: str, max_um: float, before: "Placement", plain,
                spacing_um: float) -> Optional[tuple]:
    """_flap_from_lobe's lobes, the largest first, each fitted as a torn piece (_snap_piece: its safeguards); the
    first that fits."""
    pl = it.section.placement
    tissue, xs, ys, half, px_um, off, img = _snap_grid(it.slide, it.section, channel, SNAP_UM, SNAP_OUT_UM + 200.0)
    lab, _hm = plane_labels(pl, atlas, xs, ys, half, SNAP_WARP_UM)
    h, w = min(tissue.shape[0], lab.shape[0]), min(tissue.shape[1], lab.shape[1])

    def dice(q):
        b_ = plane_labels(q, atlas, xs, ys, half, SNAP_WARP_UM)[0][:h, :w] > 0
        t_ = tissue[:h, :w]
        return 2.0 * float((b_ & t_).sum()) / max(float(b_.sum() + t_.sum()), 1.0)
    d0 = None
    for k in range(LOBE_TRIES):
        flap = _flap_from_lobe(tissue, lab > 0, off, px_um, k, img)
        if flap is None:
            continue
        # turned about its hinge first (a lobe bent out); failing that, fitted freely as any torn piece (a ventral
        # bulge slid along its edge rather than turned: 12 Nov brain, AP 9.4 mm, left bare by the hinge alone)
        for pivot in (True, False):
            got = _snap_piece(it, atlas, channel, max_um, before, plain, flap=flap, spacing_um=spacing_um,
                              pivot=pivot)
            if got is not None:
                d0 = dice(pl) if d0 is None else d0
                if dice(got[0]) >= d0 + LOBE_GAIN:
                    got[1]["lobe"] = k + 1
                    return got
    return None


PIECE_NECK_UM = 300.0             # _piece_neck: a torn piece parted where it narrows to a neck at most twice this wide ...
PIECE_NECK_SHARE = 0.15           # ... each part at least this share of it ...
PIECE_NECK_MIN_MM2 = 0.5          # ... and this large


def _piece_neck(F: np.ndarray, px_um: float) -> Optional[tuple]:
    """A torn piece in two where it narrows to a neck (no crack between them): worn down by up to PIECE_NECK_UM until
    it falls in two, each cell then the nearer part's - (the larger, the smaller), each at least PIECE_NECK_SHARE of
    it and PIECE_NECK_MIN_MM2, or None. A flap hanging off a torn hemisphere by a strip of tissue swung its own way:
    fitted as one, its atlas reached half of it (29 Oct brain, AP 9.2 mm: a 1.9 mm2 piece of dorsal cortex on a
    0.5 mm neck from its 8.1 mm2 hemisphere, its rim left bare; user, 9 Dec 2026)."""
    total = float(F.sum())
    mm2 = (px_um / 1000.0) ** 2
    core = F
    for _k in range(int(round(PIECE_NECK_UM / px_um)) + 1):
        lab, n = ndimage.label(core)
        if n >= 2:
            sz = ndimage.sum(core, lab, np.arange(1, n + 1))
            o = np.argsort(sz)[::-1]
            _d, (ri, ci) = ndimage.distance_transform_edt(~np.isin(lab, o[:2] + 1), return_indices=True)
            near = lab[ri, ci]
            fa, fb = F & (near == o[0] + 1), F & (near == o[1] + 1)
            small = min(float(fa.sum()), float(fb.sum()))
            if small >= PIECE_NECK_SHARE * total and small * mm2 >= PIECE_NECK_MIN_MM2:
                return (fa, fb) if fa.sum() >= fb.sum() else (fb, fa)
        core = ndimage.binary_erosion(core)
        if not core.any():
            return None
    return None


def _snap_piece(it, atlas: "Atlas", channel: str, max_um: float, before: "Placement",
                plain, flap: Optional[tuple] = None, spacing_um: float = 0.0, pivot: bool = False) -> Optional[tuple]:
    """A section with a piece of tissue torn partly off the rest and bent where it lies (_flap_masks: a cortex torn
    from the midline and from below - 2026-10-17, run E #46: "the right cortex is intact, but placed too far",
    bent as it was mounted, so that no turn and shift set it right): the tissue left as it lies and the atlas
    fitted to each part. The rest snapped by itself, the piece left out; the atlas the rest leaves uncovered is the
    piece's: the piece given a placement of its own - the plane's, turned and shifted (within SNAP_PIECE_TURN and
    SNAP_PIECE_REACH_UM) so that the piece best fills that atlas - and snapped onto the piece as a section of its own
    (snap_to_tissue: its safeguards), that atlas only. The whole: the rest's warp, the piece's over its region
    (Placement.pieces: its landmarks, each of its cells' atlas point every SNAP_STEP_UM), the cracks' glass left empty
    (Placement.gap). (the placement, the report) unless it covers the tissue, or matches the image's structure,
    worse than `plain` (the plain snap's; `before`, unsnapped: SNAP_PIECE_LOSS, SNAP_PIECE_STRUCTURE), or bends too
    far; else None. `plain` may be a callable giving it (made only for a section a piece is found in)."""
    from scipy.signal import fftconvolve                        # noqa: PLC0415
    view, section = it.slide, it.section
    tissue, xs, ys, half, px_um, _off, img = _snap_grid(view, section, channel, SNAP_UM, SNAP_OUT_UM + 200.0)
    pieced = bool(real_section(section).pieces)
    if flap is not None:                                        # one of the pieces below, tried by itself
        got = flap
    else:
        holes = _filled_glass(view, channel, tissue, img, px_um)
        got = _flap_masks(tissue, px_um, img, islands=not pieced, small_islands=pieced, holes=holes)
        fine = None
        if got is None:                                         # a crack too fine for the grid, closed on it
            fine = _fine_cracks(view, section, channel, tissue, px_um)
            if fine is not None:
                got = _flap_from_hole(tissue, fine if holes is None else holes | fine, px_um)
        if got is None:
            return None
        first = _snap_piece(it, atlas, channel, max_um, before, plain, flap=got, spacing_um=spacing_um)
        if first is not None or got[2].any():                   # (only past an island: a crack found first is the
            return first                                        # section's own; the rest cost 15 s a brain)
        # the piece found first not torn off (or not fitted): the section's other pieces - an island beside it is
        # found before a crack, and a crack's piece before one a fine crack parts off (29 Oct brain, AP 9.7 mm: two
        # cerebellar pieces, one lying apart and fitting as it lies, the other torn off along a hairline crack); the
        # one covering the tissue best
        others = []
        for k_ in range(FLAP_CRACKS):
            others.append(_flap_from_crack(tissue, px_um, img, k_, not pieced))
        if fine is None:
            fine = _fine_cracks(view, section, channel, tissue, px_um)
        if fine is not None:                                    # (by itself too: a hole beside it is tried first)
            others.append(_flap_from_hole(tissue, fine if holes is None else holes | fine, px_um))
            if holes is not None:
                others.append(_flap_from_hole(tissue, fine, px_um))
        best_ = None
        for o_ in others:
            if o_ is None or (o_[1].shape == got[1].shape and np.array_equal(o_[1], got[1])):
                continue
            r_ = _snap_piece(it, atlas, channel, max_um, before, plain, flap=o_, spacing_um=spacing_um)
            if r_ is not None and (best_ is None or r_[1].get("dice_after", 0.0) > best_[1].get("dice_after", 0.0)):
                best_ = r_
        return best_
    rest, F, C, _mid = got
    # a lobe bent out (pivot: _snap_lobes) is still joined to the rest at its hinge: turned about it, its hinge's middle
    # kept within LOBE_PIVOT_UM of where it lies - turned about its own middle and shifted freely, its atlas met the
    # rest's 240-570 um apart along the hinge, the lines broken there at an angle (25 Nov brain, AP 9.2 mm; 9 Dec 2026)
    pivot_rc = np.array([float(_mid[0]), float(_mid[1])]) if pivot else None
    tissue = tissue & ~C                                        # a crack closed at both ends: glass after all
    # a flap lying apart (no crack: an island) was swung out freely, further than one bent where it tore
    turn_max = SNAP_PIECE_TURN_APART if not C.any() else SNAP_PIECE_TURN
    h, w = tissue.shape

    def labels_of(q):
        lab_, _hm = plane_labels(q, atlas, xs, ys, half, SNAP_WARP_UM)
        return lab_[:h, :w]

    def dice(lab_):
        b_ = lab_ > 0
        return 2.0 * float((b_ & tissue).sum()) / max(float(b_.sum() + tissue.sum()), 1.0)
    base = Placement.from_dict(before.to_dict())
    base.landmarks, base.divide, base.divide_left, base.gap = [], [], 0, []
    base.pieces, base.fill, base.piece_ap = [], [], []
    keep_pl = section.placement
    # 1. the atlas the rest leaves uncovered, as the plane lies: the piece's
    def uncovered(lab0_):
        H_ = (lab0_ > 0) & ~ndimage.binary_dilation(rest, iterations=1)
        return ndimage.binary_opening(H_, iterations=2)
    lab0 = labels_of(base)
    H = uncovered(lab0)
    # ... or with the rest of its regions' depth: the rest, its atlas not yet snapped, may lie over the inner part
    # of the cortex the flap was torn from, leaving it only the outer layers - a flap as thick as the whole cortex
    # then half bare (30 Oct 2026, slide 3 #8's lower end): the uncovered atlas taken on through its own regions
    # (both tried, for a flap of cortex lying apart: the outer layers alone fit slide 3 #3, #4 and #12 better; and
    # for one still joined, or a whole hemisphere lying apart, the whole depth let a section's torn-away corner pass
    # for a flap - test_atlas_snap)
    def deep(H_, lab0_):
        ids_ = np.unique(lab0_[H_])
        steps_ = _steps_from(np.isin(lab0_, ids_[ids_ > 0]), H_)
        return H_ | ((steps_ >= 0) & (steps_ * px_um <= SNAP_PIECE_COLUMN_UM))
    H0 = H                                                      # (what the flap leaves bare: of this alone)
    H = deep(H0, lab0)
    if H0.sum() < 0.3 * F.sum():
        return None
    lab_p = labels_of(plain() if callable(plain) else plain)
    u_, w_ = base.dual()

    def fit_of(lab, zone_):
        # the regions' match over the piece, as much as they cover of it: over the covered part alone, a plain snap
        # leaving a flap off the brain but for a sliver scored above the flap set onto the brain (30 Oct 2026,
        # slide 3: two flaps of cortex left outside the outline)
        return _label_fit(img, zone_, lab) * float(np.count_nonzero(zone_ & (lab > 0))) / max(1, np.count_nonzero(zone_))

    def at_ap(ap):
        q_ = Placement.from_dict(base.to_dict())
        q_.ap_um = base.ap_um + float(ap)
        return q_

    def fit_flap(Fk, Hk, beside, k, part=False, ap=0.0, lab0_=None):
        """One piece (Fk) set into the atlas Hk - turned and shifted, then snapped onto it as a section of its own,
        `beside` (the rest, the other piece) left out - its atlas from `ap` um along AP from the plane's (lab0_ the
        plane's labels there); its fit as a dict, or None (why logged)."""
        lab0_ = lab0 if lab0_ is None else lab0_
        base_k = at_ap(ap) if ap else base
        fr, fc = np.nonzero(Fk)
        cen = np.array([fr.mean(), fc.mean()])
        reach = int(round(SNAP_PIECE_REACH_UM / px_um))
        Hf = Hk.astype(np.float32)
        yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
        move_cost = np.hypot(yy, xx) / reach
        best = None

        def try_turn(deg):
            nonlocal best
            t_ = math.radians(float(deg))
            R_ = np.array([[math.cos(t_), -math.sin(t_)], [math.sin(t_), math.cos(t_)]])
            q = (np.column_stack([fr, fc]) - cen) @ R_.T + cen
            qr, qc = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
            ok = (qr >= 0) & (qr < h) & (qc >= 0) & (qc < w)
            qr, qc = qr[ok], qc[ok]
            if not len(qr):
                return
            # the closing over the points' box and 2 px round it (clipped to the image) - the whole image's to the
            # pixel: nothing further out is closed, and the image's own edge stays where it was
            r0_, r1_ = max(0, int(qr.min()) - 2), min(h, int(qr.max()) + 3)
            c0_, c1_ = max(0, int(qc.min()) - 2), min(w, int(qc.max()) + 3)
            mb = np.zeros((r1_ - r0_, c1_ - c0_), bool)
            mb[qr - r0_, qc - c0_] = True
            mb = ndimage.binary_closing(mb, iterations=1) | mb
            mr_, mc_ = np.flatnonzero(mb.any(1)), np.flatnonzero(mb.any(0))
            a0, a1, b0, b1 = int(mr_[0]) + r0_, int(mr_[-1]) + 1 + r0_, int(mc_[0]) + c0_, int(mc_[-1]) + 1 + c0_
            m_box = mb[a0 - r0_:a1 - r0_, b0 - c0_:b1 - c0_]
            m_sum = float(mb.sum())
            # the uncovered atlas round the piece's box, `reach` either way (glass beyond the grid): each shift's
            # overlap, sum of m(p) H(p + shift), as the whole image's correlation gives it
            Hw = np.zeros((a1 - a0 + 2 * reach, b1 - b0 + 2 * reach), np.float32)
            y0_, y1_, x0_, x1_ = max(0, a0 - reach), min(h, a1 + reach), max(0, b0 - reach), min(w, b1 + reach)
            Hw[y0_ - (a0 - reach):y1_ - (a0 - reach), x0_ - (b0 - reach):x1_ - (b0 - reach)] = Hf[y0_:y1_, x0_:x1_]
            o_ = fftconvolve(Hw, m_box.astype(np.float32)[::-1, ::-1], mode="valid")
            if o_.shape != move_cost.shape:
                return
            # filling it: the piece over the uncovered atlas, less over anything else; a little for each move
            score = 2.0 * o_ - m_sum - 0.02 * m_sum * (move_cost + abs(deg) / turn_max)
            if pivot_rc is not None and Fk is F:                # (a lobe: its hinge kept where it is)
                s0 = pivot_rc - cen - R_ @ (pivot_rc - cen)
                far = np.hypot(yy - s0[0], xx - s0[1]) * px_um > LOBE_PIVOT_UM
                if far.all():
                    return
                score = np.where(far, -np.inf, score)
            k_ = int(np.argmax(score))
            iy, ix = divmod(k_, score.shape[1])
            if best is None or score[iy, ix] > best[0]:
                best = (float(score[iy, ix]), float(deg), R_, (iy - reach, ix - reach))
        for deg in np.arange(-turn_max, turn_max + 0.01, 2.0):
            try_turn(float(deg))
        if best is None:
            return None
        for deg in (best[1] - 1.0, best[1] + 1.0):
            if abs(deg) <= turn_max:
                try_turn(deg)
        _sc, deg, R, (dy, dx) = best
        if not part and math.hypot(dy, dx) * px_um < SNAP_PIECE_MOVED_UM and abs(deg) < SNAP_PIECE_MOVED_DEG:
            return None
        if pivot_rc is not None and Fk is F and abs(deg) < SNAP_PIECE_MOVED_DEG:
            return None                                         # a lobe bent out swings about its hinge: one not
                                                                # turned only slid up to LOBE_PIVOT_UM, its atlas short
                                                                # of the tissue, the rest filled in blocks (12 Nov
                                                                # brain, AP 9.4 mm)                                         # where it lies already: not torn off (a part of one
                                                                # in two along its atlas may: the piece was)
        yc, xc = float(np.interp(cen[0], np.arange(h), ys)), float(np.interp(cen[1], np.arange(w), xs))

        def S0(x, y):                                           # a piece point -> where the plane shows its atlas
            y2 = R[0, 0] * (y - yc) + R[0, 1] * (x - xc) + yc + dy * px_um
            x2 = R[1, 0] * (y - yc) + R[1, 1] * (x - xc) + xc + dx * px_um
            return x2, y2
        stretch = _piece_stretch(Fk, Hk, lab0_, S0, xs, ys, px_um)

        def S_of(st):
            def S(x, y):                                        # ... stretched to its atlas's shape (st), or not
                x2, y2 = S0(x, y)
                if st is None:
                    return x2, y2
                M_, cq_, ca_ = st
                u0, u1 = x2 - cq_[0], y2 - cq_[1]
                return M_[0, 0] * u0 + M_[0, 1] * u1 + ca_[0], M_[1, 0] * u0 + M_[1, 1] * u1 + ca_[1]
            return S
        U, V = base.vectors()
        gx, gy = np.meshgrid(xs, ys)
        region = ndimage.binary_dilation(Fk, iterations=max(1, int(round(150.0 / px_um)))) & ~beside
        zone = ndimage.binary_dilation(Fk, iterations=2) & tissue

        def piece_landmarks(q):
            """The piece's landmarks in the plane's terms, from its own placement q: each of its region's cells'
            atlas point, every SNAP_STEP_UM."""
            step_ = max(1, int(round(SNAP_STEP_UM / px_um)))
            rr, cc = np.nonzero(region)
            sel = (rr % step_ == 0) & (cc % step_ == 0)
            qpts = np.column_stack([xs[cc[sel]], ys[rr[sel]]])
            A_ = q.atlas_points(qpts, half) if q.landmarks else q.plane_points(qpts)
            pp = np.column_stack([(A_ - base_k.centre) @ u_, (A_ - base_k.centre) @ w_])
            return [[float(a_), float(b_), float(c_), float(d_), 0, 0, k] for (a_, b_), (c_, d_) in zip(qpts, pp)]

        def set_as(st):
            """The piece's own placement - the plane's, the section turned and shifted (and stretched: st) so - the
            atlas it shows (only what the rest leaves uncovered) and its structure, so set."""
            S = S_of(st)
            o = np.array(S(0.0, 0.0))
            ex, ey = np.array(S(1.0, 0.0)) - o, np.array(S(0.0, 1.0)) - o
            Pp_ = Placement.from_vectors(base_k.centre + o[0] * U + o[1] * V, ex[0] * U + ex[1] * V,
                                         ey[0] * U + ey[1] * V, base.source, base.plane)
            sx, sy = S(gx, gy)
            ci, ri = np.rint((sx - xs[0]) / px_um).astype(np.int64), np.rint((sy - ys[0]) / px_um).astype(np.int64)
            ok = (ci >= 0) & (ci < w) & (ri >= 0) & (ri < h)
            Kp_ = np.zeros((h, w), bool)
            Kp_[ok] = Hk[ri[ok], ci[ok]]
            quick = Placement.from_dict(base.to_dict())
            quick.landmarks, quick.pieces = piece_landmarks(Pp_), [[]] * (k - 1) + [_mask_runs(region, xs, ys)]
            quick.piece_ap = [0.0] * (k - 1) + [float(ap)]
            return Pp_, Kp_, fit_of(labels_of(quick), zone), st
        # a quick look first: the piece set by its turn and shift alone, its regions against the image's structure
        # there, as the plain snap's - one clearly worse is not snapped further (the two snaps below: 2-3 s each).
        # Not a piece lying apart (an island, no crack): the plain snap stretches the whole's atlas out over it, its
        # structure no guide to the piece's own snap (29 Oct brain, AP 9.9 mm: a cerebellar hemisphere 0.31 as it is,
        # the plain snap's 0.48 - snapped by itself 0.48, Dice 0.88 -> 0.92, the lobules' borders straight across its
        # folia until then; user, 3 Dec 2026). Stretched only where that matches the structure better than not: a
        # small piece of cortex filling its atlas's shape squeezed the whole cortex's layers into it, a strip of it
        # left bare (25 Nov brain, AP 9.7 mm: 0.30 stretched, 0.40 not; user, 3 Dec 2026) - by SNAP_PIECE_STRETCH_KEEP,
        # a few hundredths' gain no sign of it (29 Oct brain, AP 6.4 and 6.8 mm: +0.04 unstretched, and fitted worse
        # than with no piece of their own)
        Pp, Kp, s_quick, stretch = set_as(stretch)
        if stretch is not None:
            as_is = set_as(None)
            if as_is[2] >= s_quick + SNAP_PIECE_STRETCH_KEEP:
                Pp, Kp, s_quick, stretch = as_is
        s_plain_k = fit_of(lab_p, zone)
        if C.any() and s_quick < s_plain_k - SNAP_PIECE_QUICK:
            log.info("atlas: section %d torn piece: its structure %.3f set as it is, the plain snap's %.3f - not "
                     "fitted further", it.number, s_quick, s_plain_k)
            return None
        # bent onto the piece: snapped as a section of its own, the rest left out
        section.placement = Pp
        try:
            rep_p = snap_to_tissue(it, atlas, channel, max_um, drop=_mask_runs(beside & tissue, xs, ys), pieces=False,
                                   keep=(Kp, xs[:w], ys[:h]))
        finally:
            section.placement = keep_pl
        fits_as_set = str(rep_p.get("why", "")).startswith("no better")     # turned and shifted, it fits already
        # ... or, without clean edges of its own to snap to, set by its turn and shift where that alone matches the
        # image's structure clearly better than the plain snap, which leaves it off the brain (30 Oct 2026, slide 3)
        clearly = s_quick >= s_plain_k + SNAP_PIECE_CLEAR
        if not (rep_p.get("snapped") or fits_as_set or clearly):    # no clean edges of its own, or bent too far:
            log.info("atlas: section %d torn piece not snapped: %s (structure %.3f set as it is, %.3f plain)",
                     it.number, rep_p.get("why"), s_quick, s_plain_k)
            return None                                         # its outline alone, not trusted over the rest's
        if not (rep_p.get("snapped") or fits_as_set):
            Pp.landmarks = []                                   # as turned and shifted, not bent
        q = (np.column_stack([fr, fc]) - cen) @ R.T + cen + np.array([dy, dx])
        qr, qc = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
        ok = (qr >= 0) & (qr < h) & (qc >= 0) & (qc < w)
        landed = np.zeros((h, w), bool)                         # where it lies on the atlas, turned and shifted
        landed[qr[ok], qc[ok]] = True
        return {"region": region, "lm": piece_landmarks(Pp),
                "area": float(abs(np.linalg.det(stretch[0]))) if stretch is not None else 1.0,
                "landed": landed, "deg": deg, "um": float(math.hypot(dy, dx) * px_um), "rep": rep_p,
                "as_set": fits_as_set, "quick": s_quick, "ap": float(ap)}

    # 2. the piece set into it, as one piece - and, a crack of its own parting it (slide 3 #11's right cortex and
    # the dorsal cortex torn from it, 30 Oct 2026), as two, each set into what the other leaves
    tries = []
    island = F.sum() <= FLAP_ISLAND_SHARE * rest.sum()
    singles = []                                                # (fit, which uncovered atlas)
    for j_, Hk in enumerate((H0, H) if island else (H0,)):
        one = fit_flap(F, Hk, rest, 1)
        if one is not None:
            tries.append(([one], C))
            singles.append((one, j_))
    sub = _flap_from_crack(F, px_um, img, 0, True)
    if sub is not None:
        F1, F2, C2, _m2 = sub
        a = fit_flap(F1, H, rest | F2, 1)
        b = fit_flap(F2, H & ~ndimage.binary_dilation(a["landed"], iterations=2), rest | F1, 2) if a else None
        if b is not None:
            tries.append(([a, b], C | (C2 & ~tissue)))
    neck = _piece_neck(F, px_um) if sub is None else None
    if neck is not None:                                        # ... or where it narrows to a neck (_piece_neck)
        F1, F2 = neck
        a = fit_flap(F1, H, rest | F2, 1)
        b = fit_flap(F2, H & ~ndimage.binary_dilation(a["landed"], iterations=2), rest | F1, 2) if a else None
        if b is not None:
            tries.append(([a, b], C))

    s_rest = None
    if singles:
        # the ways below only for a piece matching the image's structure clearly worse than the rest does (the rest's
        # own, under the plain snap) - one cut at the plane's depth, and lying flat, fits about as well as the rest
        # (29 Oct brain: 6 of its 21 pieces; each way 10-20 s of a piece's work)
        one0, j0 = max(singles, key=lambda t_: t_[0]["quick"])
        zr_ = ndimage.binary_erosion(rest, iterations=2) & tissue & (lab_p > 0)
        s_rest = float(_label_fit(img, zr_, lab_p)) if zr_.any() else 0.0
        log.info("atlas: section %d torn piece: structure %.3f set as it is at the plane's AP, the rest's %.3f",
                 it.number, one0["quick"], s_rest)
        poor = one0["quick"] < s_rest - SNAP_PIECE_AP_WORSE
        # ... and cut at another depth than the rest - a piece of a neighboring cut, or one cut thicker: its atlas
        # from SNAP_PIECE_AP_STEPS sections along AP from the plane's, into the uncovered atlas the plane's best one
        # was set into (29 Oct brain, AP 9.9 mm: a caudal hemisphere torn off, its structure 0.45-0.52 at the plane's
        # AP, 0.60-0.76 300-600 um before it; user, 3 Dec 2026)
        step_ap = spacing_um or SNAP_PIECE_AP_SPACING_UM
        for ap in ([k_ * step_ap for k_ in SNAP_PIECE_AP_STEPS] if poor else ()):
            lab0_a = labels_of(at_ap(ap))
            H0_a = uncovered(lab0_a)
            if H0_a.sum() < 0.3 * F.sum():
                continue
            one = fit_flap(F, deep(H0_a, lab0_a) if j0 else H0_a, rest, 1, part=True, ap=ap, lab0_=lab0_a)
            if one is None:
                continue
            tries.append(([one], C))
    if not tries:
        return None
    # 3.-5. tried with the rest's outline taken out over bulges of tissue (SNAP_BULGE_UM) and taken on again (refine)
    # and, the whole bending too far then, snapped once as it was (29 Oct brain, AP 0.9 mm: Dice 0.921, else left
    # plain at 0.873)
    for bulge in (True, False):
        # 3. the rest, snapped without the piece
        main = Placement.from_dict(base.to_dict())
        section.placement = main
        try:
            rep_rest = snap_to_tissue(it, atlas, channel, max_um, drop=_mask_runs(F, xs, ys), pieces=False,
                                      bulge=bulge, refine=bulge)
        finally:
            section.placement = keep_pl
        zone_all = ndimage.binary_dilation(F, iterations=2) & tissue
        s_plain = fit_of(lab_p, zone_all)
        d_plain = dice(lab_p)
        got_best = got_ap = None
        for fits, cracks in tries:
            # 4. the whole: the rest's warp, each piece's over its region, the cracks' glass left empty
            final = Placement.from_dict(main.to_dict())
            final.landmarks = [list(m_) for m_ in main.landmarks] + [m_ for f_ in fits for m_ in f_["lm"]]
            final.pieces = [_mask_runs(f_["region"], xs, ys) for f_ in fits]
            final.piece_ap = [f_["ap"] for f_ in fits] if any(f_["ap"] for f_ in fits) else []
            # the glass between the flap and the rest, inside the whole's outline but outside the rest's, left empty
            # as a crack is - else the atlas the flap was moved off stays drawn there (slide 3 #8, lying apart; #6, the
            # notch between its flap's tip and the rest)
            whole, own = _hull_mask(tissue), _hull_mask(rest)
            if whole is not None and own is not None:
                cracks = cracks | (whole & ~own & ~ndimage.binary_dilation(F, iterations=2))
            # and what the flap was moved off but does not fill - slivers of the atlas left drawn over glass beside it
            landed = np.logical_or.reduce([f_["landed"] for f_ in fits])
            left = H0 & ~ndimage.binary_dilation(landed, iterations=3) & ~tissue
            lab_l, n_l = ndimage.label(left)
            if n_l:
                sz_l = ndimage.sum(left, lab_l, np.arange(1, n_l + 1))
                cracks = cracks | np.isin(lab_l, 1 + np.flatnonzero(sz_l < SNAP_PIECE_SLIVER * F.sum()))
            final.gap = [list(g_) for g_ in main.gap] + _mask_runs(cracks & ~tissue, xs, ys)
            lab_f = labels_of(final)
            d_piece, s_piece = dice(lab_f), fit_of(lab_f, zone_all)
            log.info("atlas: section %d torn piece %.1f mm2 in %d: turned %s deg, moved %s um, snapped %s; Dice %.3f "
                     "(plain snap) -> %.3f, structure %.3f -> %.3f (set as it is %s)%s", it.number,
                     F.sum() * (px_um / 1000.0) ** 2, len(fits), "/".join(f"{f_['deg']:.0f}" for f_ in fits),
                     "/".join(f"{f_['um']:.0f}" for f_ in fits),
                     "/".join(str(f_["rep"].get("snapped") or f_["rep"].get("why")) for f_ in fits),
                     d_plain, d_piece, s_plain, s_piece, "/".join(f"{f_['quick']:.3f}" for f_ in fits),
                     (", AP " + "/".join(f"{f_['ap']:+.0f}" for f_ in fits) + " um") if final.piece_ap else "")
            # of the ways (the outer layers, the whole depth, two pieces), the one covering the tissue and matching the
            # image's structure best, the two together (slide 3 #11 in two: Dice +0.012, structure -0.004)
            if final.piece_ap:                                  # (cut at another depth: below)
                if got_ap is None or d_piece + s_piece > got_ap[1] + got_ap[2]:
                    got_ap = (final, d_piece, s_piece, fits, lab_f)
                continue
            if got_best is not None and d_piece + s_piece <= got_best[1] + got_best[2]:
                continue
            got_best = (final, d_piece, s_piece, fits, lab_f)
        # ... the piece's atlas from another depth only where that matches the image's structure clearly better than
        # the plane's best way, covering the tissue as well, and brings it up to the rest's own match (29 Oct brain:
        # AP 9.9 mm's torn hemisphere 0.59 -> 0.70, the rest's 0.62; a piece of an intact section, parted from it
        # along a ventricle, 0.51 -> 0.59 but the rest's 0.65 - cut off from it, a hole left between)
        if got_ap is not None and (got_best is None or (got_ap[2] >= got_best[2] + SNAP_PIECE_AP_GAIN
                                                        and got_ap[1] >= got_best[1] - SNAP_PIECE_LOSS
                                                        and got_ap[2] >= (s_rest or 0.0))):
            got_best = got_ap
        final, d_piece, s_piece, fits, lab_f = got_best
        # a piece found torn off (two cracks, the line it still meets the rest by, lying off and snapped by itself):
        # fitted so unless that covers the tissue worse or matches the image's structure worse than the plain snap
        if not (d_piece >= d_plain - SNAP_PIECE_LOSS and s_piece >= s_plain - SNAP_PIECE_STRUCTURE):
            return None
        # a piece lying apart, or held on by a strand, tells nothing of where the rest goes: kept only with the rest
        # snapped too (a placement far off is not made good by fitting one of its islands)
        joint = F & ndimage.binary_dilation(rest, iterations=5)
        held = np.count_nonzero(joint.any(1)) + np.count_nonzero(joint.any(0)) >= FLAP_JOINT_UM / px_um
        if not held and not rep_rest.get("snapped"):
            log.info("atlas: section %d torn piece: lying apart, and the rest not snapped", it.number)
            return None
        if not _warp_gentle(final, half, xs, ys, (lab_f > 0) & ndimage.binary_erosion(tissue, iterations=2),
                            piece_area={k_ + 1: f_["area"] for k_, f_ in enumerate(fits)}):
            log.info("atlas: section %d torn piece: the bend too strong%s", it.number, " - its rest snapped once, no bulges"
                     if bulge else "")
            continue
        break
    else:
        return None
    return final, {"snapped": True, "why": "", "points": rep_rest.get("points", 0) + sum(f_["rep"].get("points", 0) for f_ in fits),
                   "of": rep_rest.get("of"), "gap_points": rep_rest.get("gap_points", 0), "piece": True,
                   "piece_um": round(fits[0]["um"]), "piece_deg": fits[0]["deg"], "pieces": len(fits),
                   "rest_snapped": bool(rep_rest.get("snapped")),
                   "piece_snapped": all(bool(f_["rep"].get("snapped")) or f_["as_set"] for f_ in fits),
                   "dice_before": d_plain, "dice_after": d_piece,
                   "structure_before": s_plain, "structure_after": s_piece}


def _snap_task(task: dict) -> dict:
    """In a fit worker: snap_to_tissue on one section, from its record and its slide's files; its placement as the
    snap left it and the report."""
    g = globals()
    for k, v in task["settings"].items():
        g[k] = v
    it = _worker_item(task)
    rep = snap_to_tissue(it, _worker_atlas(task["atlas"]), task["channel"], task["max_um"],
                         spacing_um=task.get("spacing_um", 0.0))
    pl = it.section.placement
    return {"rep": rep, "placement": pl.to_dict() if pl is not None else None}


class SnapAhead:
    """snap_all's work begun early, while another step (the face-down check) leaves the fit's processes partly
    idle: each placed section's snap task, the largest first, sent on while fewer than `outstanding` of them wait or
    run there (so the other step's own tasks are not held up behind them). snap_all(ahead=) then takes each result
    whose task is the same, to the byte, as the one it would send now - a section turned over (or changed in any
    way) since is snapped afresh: the same results as without it. Nothing is sent where the processes don't run."""

    def __init__(self, items: list, atlas: "Atlas", channel: Optional[str] = None, max_um: float = SNAP_MAX_UM,
                 outstanding: int = 0, spacing_um: float = 0.0):
        import threading                                        # noqa: PLC0415
        self.pool = fit_pool(start=False)
        self.sent: dict = {}                                    # id(item) -> (task bytes, future)
        self._stop = threading.Event()
        use = [it for it in items if it.section.placement is not None]
        if self.pool is None or len(use) < 2:
            return
        self._room = threading.Semaphore(outstanding or _fit_processes())
        self._lock = threading.Lock()
        sp_ = _snap_spacing(use, spacing_um)
        jobs = [(it, _snap_task_of(it, atlas, channel, max_um, sp_)) for it in _snap_order(use)]
        threading.Thread(target=self._feed, args=(jobs,), daemon=True, name="snap-ahead").start()

    def _feed(self, jobs: list) -> None:
        import pickle                                           # noqa: PLC0415
        for it, task in jobs:
            while not self._room.acquire(timeout=0.2):
                if self._stop.is_set():
                    return
            with self._lock:
                if self._stop.is_set():
                    self._room.release()
                    return
                try:
                    f = self.pool.submit(_snap_task, task)
                except Exception:                               # noqa: BLE001 - left to snap_all
                    self._room.release()
                    return
                self.sent[id(it)] = (pickle.dumps(task, protocol=pickle.HIGHEST_PROTOCOL), f)
            f.add_done_callback(lambda _f: self._room.release())

    def take(self) -> dict:
        """No more sent; what was: {id(item): (task bytes, future)}."""
        self._stop.set()
        if not self.sent:
            return {}
        with self._lock:
            return dict(self.sent)


def _snap_order(use: list) -> list:
    return sorted(use, key=lambda it_: -float(real_section(it_.section).area_mm2 or 0.0))   # the largest first


def _snap_task_of(it, atlas: "Atlas", channel: Optional[str], max_um: float, spacing_um: float = 0.0) -> dict:
    return {**_item_task(it), "settings": _fit_settings(), "atlas": str(atlas.folder),
            "channel": channel or it.slide.channels[0], "max_um": max_um, "spacing_um": spacing_um}


def _snap_spacing(items: list, spacing_um: float = 0.0) -> float:
    """The series' spacing for a snap: as given, else estimated from the placements, to 10 um (so that the
    snap begun ahead and the snap itself agree on it, a section turned over in between or not)."""
    return float(spacing_um) if spacing_um else float(round(estimate_spacing(items) / 10.0) * 10.0)


def snap_all(items: list, atlas: "Atlas", channel: Optional[str] = None, max_um: float = SNAP_MAX_UM,
             progress=None, then=None, ahead: Optional[SnapAhead] = None, spacing_um: float = 0.0) -> list:
    """snap_to_tissue on each item (its placement changed in place where it snaps), in the fit's processes where
    they run (several sections at once: each is a second or more of work of its own) - else one after another.
    The reports, in the items' order. progress(done, total), as sections finish; then(item), as each is done with
    (snapped or not). `ahead`: the same work begun earlier (SnapAhead), its results taken where they still hold.
    spacing_um: the series' sections' (0: estimated from the placements)."""
    sent = ahead.take() if ahead is not None else {}
    use = [it for it in items if it.section.placement is not None]
    sp_ = _snap_spacing(use, spacing_um)
    out = {id(it): {"snapped": False, "why": "not placed"} for it in items if it.section.placement is None}
    pool = fit_pool() if len(use) > 1 else None
    done = 0
    if pool is None:
        for it in use:
            try:
                out[id(it)] = snap_to_tissue(it, atlas, channel, max_um, spacing_um=sp_)
            except Exception as exc:                            # noqa: BLE001 - that section left as it was
                out[id(it)] = {"snapped": False, "why": str(exc)}
            done += 1
            if then:
                then(it)
            if progress:
                progress(done, len(use))
        return [out[id(it)] for it in items]
    import pickle                                               # noqa: PLC0415
    from concurrent.futures import as_completed                 # noqa: PLC0415
    futures = {}
    for it in _snap_order(use):
        task = _snap_task_of(it, atlas, channel, max_um, sp_)
        early = sent.pop(id(it), None)
        if early is not None and early[0] == pickle.dumps(task, protocol=pickle.HIGHEST_PROTOCOL):
            futures[early[1]] = it                              # begun ahead, on this very task
            continue
        if early is not None:
            early[1].cancel()                                   # the section changed since: snapped afresh
        futures[pool.submit(_snap_task, task)] = it
    for _b, f in sent.values():                                 # (sections no longer placed)
        f.cancel()
    for f in as_completed(futures):
        it = futures[f]
        try:
            got = f.result()
            out[id(it)] = got["rep"]
            if got["rep"].get("snapped") and got["placement"] is not None:
                back = Placement.from_dict(got["placement"])
                pl = it.section.placement                       # the same placement object, as snap_to_tissue's
                for f_ in Placement.__dataclass_fields__:
                    setattr(pl, f_, getattr(back, f_))
        except Exception as exc:                                # noqa: BLE001 - this section here instead
            log.debug("atlas: section %d not snapped in a worker: %s", it.number, exc)
            try:
                out[id(it)] = snap_to_tissue(it, atlas, channel, max_um, spacing_um=sp_)
            except Exception as exc2:                           # noqa: BLE001 - left as it was
                out[id(it)] = {"snapped": False, "why": str(exc2)}
        done += 1
        if then:
            then(it)
        if progress:
            progress(done, len(use))
    return [out[id(it)] for it in items]


def _uncrossed(landmarks: list, reach_um: float = 500.0) -> list:
    """The landmarks less those whose moves (p -> q) cross a nearby one's of the same side (their order along the
    outline swapped: a fold, a loop in the drawn outline) - both of a crossing pair dropped, again until none
    cross (2026-10-17: a loop at a midline notch, its two sides' points moved across each other)."""
    from scipy.spatial import cKDTree                           # noqa: PLC0415

    def crosses(a, b):
        (q1x, q1y, p1x, p1y), (q2x, q2y, p2x, p2y) = a[:4], b[:4]

        def orient(ax, ay, bx, by, cx, cy):
            return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        d1 = orient(p1x, p1y, q1x, q1y, p2x, p2y)
        d2 = orient(p1x, p1y, q1x, q1y, q2x, q2y)
        d3 = orient(p2x, p2y, q2x, q2y, p1x, p1y)
        d4 = orient(p2x, p2y, q2x, q2y, q1x, q1y)
        return d1 * d2 < 0 and d3 * d4 < 0
    out = list(landmarks)
    for _round in range(5):
        if len(out) < 2:
            break
        P = np.array([[lm[2], lm[3]] for lm in out], float)
        tree = cKDTree(P)
        bad = set()
        for i, j in tree.query_pairs(reach_um):
            si = out[i][4] if len(out[i]) > 4 else None
            sj = out[j][4] if len(out[j]) > 4 else None
            if (si is None or sj is None or si == sj) and crosses(out[i], out[j]):
                bad.update((i, j))
        if not bad:
            break
        out = [lm for k, lm in enumerate(out) if k not in bad]
    return out


SNAP_REFINE = 2                   # snap_to_tissue: the outline taken on again this many times at most (refine) ...
SNAP_REFINE_FAR_UM = 700.0        # ... each time reaching in this far as a band (SNAP_FAR_UM's rule): a dorsal surface
                                  # flattened 0.5-0.65 mm below the atlas's (29 Oct brain); in the first snap this
                                  # reach squeezed more sections than it helped
SNAP_TRIM_ISLAND = 0.05          # ... and islands of it on that glass, cut off from the rest, under this share of it
SNAP_TRIM_CUT_UM = 300.0          # ... a patch at the scan's edge kept (tissue there may be cut off by the scan) only
                                  # where the tissue itself reaches that edge within this of the patch: with glass
                                  # between the tissue and the scan's edge nothing was cut off, and the atlas stretched
                                  # to that edge over a torn-away top stood as a box over the glass (29 Oct brain,
                                  # AP 5.6-5.9 mm, 2 Dec 2026)
SNAP_TRIM_UM = 2500.0             # ... then the atlas left on the glass outside the section, as far as this from its box,
                                  # left empty (Placement.gap) - _trim_slivers. Until 2 Dec 2026 only patches lying wholly
                                  # within 300 um of the tissue (a band the outline fell short of), a patch reaching
                                  # further kept as tissue lost: the user judges a fit by the atlas on the tissue, and
                                  # patches kept beside the gap a fissure's pocket cuts stood as islands over the glass,
                                  # chopped straight (29 Oct brain, AP 3.6-4.8 mm), a hindbrain's lobes over the glass


def _piece_stretch(Fk: np.ndarray, Hk: np.ndarray, lab0: np.ndarray, S0, xs: np.ndarray, ys: np.ndarray,
                   px_um: float) -> Optional[tuple]:
    """A torn piece, turned and shifted onto its atlas (S0: piece point -> plane point, section um), stretched or
    squeezed along that atlas's own axes to its shape - each within SNAP_PIECE_STRETCH - where it then overlaps that
    atlas better (Dice, SNAP_PIECE_STRETCH_GAIN): a flap of cortex torn off and laid flat on the slide, a fat oval
    where the atlas's cortex is a crescent 1.5 mm thick (29 Oct brain, AP 9.9 mm: 2.3 mm thick; turned and shifted
    only, its layers left a thin band inside it, the rest bare; user, 3 Dec 2026). (M, piece center, atlas center)
    for S0's points p -> M (p - piece center) + atlas center, or None."""
    h, w = Hk.shape
    fr, fc = np.nonzero(Fk)
    if len(fr) < 20:
        return None
    qx, qy = S0(xs[fc], ys[fr])
    qc = np.rint((qx - xs[0]) / px_um).astype(np.int64)
    qr = np.rint((qy - ys[0]) / px_um).astype(np.int64)
    ok = (qr >= 0) & (qr < h) & (qc >= 0) & (qc < w)
    mp = np.zeros((h, w), bool)
    mp[qr[ok], qc[ok]] = True
    mp = ndimage.binary_closing(mp) | mp
    # its atlas: the regions (of Hk) the piece, so set, lies over for the most part - not all Hk, which runs on
    # through those regions' depth and over the glass beyond
    lab_k = np.where(Hk, lab0, 0)
    ids, on = np.unique(lab_k[mp & (lab_k > 0)], return_counts=True)
    if not len(ids):
        return None
    allc = ndimage.sum(np.ones_like(lab_k), lab_k, ids)
    comp = np.isin(lab_k, ids[on >= 0.5 * np.asarray(allc)])
    lab_c, n_c = ndimage.label(comp)                            # (the same regions the other side: not those)
    ov = np.bincount(lab_c[mp].ravel(), minlength=n_c + 1)
    ov[0] = 0
    comp = np.isin(lab_c, np.flatnonzero(ov > 0))
    if comp.sum() < 20:
        return None
    # stretches along the atlas's own axes, each with its best shift (correlation, within SNAP_PIECE_STRETCH_REACH_UM),
    # on the box round both: coarse, then finer round the best
    ar, ac = np.nonzero(comp)
    apts = np.column_stack([xs[ac], ys[ar]])
    qpts = np.column_stack([qx, qy])
    cq = qpts.mean(0)
    _va, Q = np.linalg.eigh(np.cov(apts.T))
    reach = max(1, int(round(SNAP_PIECE_STRETCH_REACH_UM / px_um)))
    both = comp | mp
    br_, bc_ = np.nonzero(both)
    pad = reach + int(round(0.6 * max(np.ptp(br_), np.ptp(bc_)))) + 2
    r0, r1 = max(0, br_.min() - pad), min(h, br_.max() + pad + 1)
    c0, c1 = max(0, bc_.min() - pad), min(w, bc_.max() + pad + 1)
    from scipy.signal import fftconvolve                        # noqa: PLC0415
    comp_b = comp[r0:r1, c0:c1].astype(np.float32)
    hb, wb = comp_b.shape
    n_comp = float(comp_b.sum())
    cy, cx = hb // 2, wb // 2
    ry, rx = min(reach, cy), min(reach, cx)                     # the shifts tried: -ry..reach, -rx..reach

    def score(a_, b_):
        M_ = Q @ np.diag([a_, b_]) @ Q.T
        pts = (qpts - cq) @ M_.T + cq
        c_ = np.rint((pts[:, 0] - xs[0]) / px_um).astype(np.int64) - c0
        r_ = np.rint((pts[:, 1] - ys[0]) / px_um).astype(np.int64) - r0
        k_ = (r_ >= 0) & (r_ < hb) & (c_ >= 0) & (c_ < wb)
        if not k_.any():
            return -1.0, M_, (0, 0)
        r_, c_ = r_[k_], c_[k_]
        # the piece so placed, closed - over its points' box and 2 px round it (clipped to the box): the box's own
        # closing to the pixel, nothing further out closed
        a0, a1 = max(0, int(r_.min()) - 2), min(hb, int(r_.max()) + 3)
        b0, b1 = max(0, int(c_.min()) - 2), min(wb, int(c_.max()) + 3)
        mb = np.zeros((a1 - a0, b1 - b0), bool)
        mb[r_ - a0, c_ - b0] = True
        mb = ndimage.binary_closing(mb) | mb
        # its overlap with the atlas's shape at each shift (dy, dx) - sum of m(p) comp(p + shift), whole counts -
        # over the box round it the shifts reach (outside the box: none); in single precision, rounded (29 Oct and
        # 25 Nov brains: at most 0.014 off a whole count, of up to 31000)
        Cw = np.zeros((a1 - a0 + ry + reach, b1 - b0 + rx + reach), np.float32)
        y0_, y1_, x0_, x1_ = max(0, a0 - ry), min(hb, a1 + reach), max(0, b0 - rx), min(wb, b1 + reach)
        Cw[y0_ - (a0 - ry):y1_ - (a0 - ry), x0_ - (b0 - rx):x1_ - (b0 - rx)] = comp_b[y0_:y1_, x0_:x1_]
        win = np.rint(fftconvolve(Cw, mb[::-1, ::-1].astype(np.float32), mode="valid"))
        iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
        dy_, dx_ = iy - ry, ix - rx
        # the piece's cells still in the box once shifted
        rr_, cc_ = np.nonzero(mb)
        rr_, cc_ = rr_ + a0 + dy_, cc_ + b0 + dx_
        n_in = float(np.count_nonzero((rr_ >= 0) & (rr_ < hb) & (cc_ >= 0) & (cc_ < wb)))
        return 2.0 * float(win[iy, ix]) / max(n_in + n_comp, 1.0), M_, (dy_, dx_)
    _scores = {}

    def score_(a_, b_):                                         # (each stretch once: the finer steps' center, the end)
        if (a_, b_) not in _scores:
            _scores[(a_, b_)] = score(a_, b_)
        return _scores[(a_, b_)]
    d0 = score_(1.0, 1.0)[0]
    lo, hi = 1.0 / SNAP_PIECE_STRETCH, SNAP_PIECE_STRETCH
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), 5))     # coarse, then twice finer round the best
    best = max(((score_(a_, b_)[0], a_, b_) for a_ in grid for b_ in grid), key=lambda t_: t_[0])
    step = float(grid[1] / grid[0])
    for e_ in (0.5, 0.25):
        fine = [best[1] * step ** e for e in (-e_, 0.0, e_)]
        fine2 = [best[2] * step ** e for e in (-e_, 0.0, e_)]
        best = max(((score_(a_, b_)[0], a_, b_) for a_ in fine for b_ in fine2 if lo <= a_ <= hi and lo <= b_ <= hi),
                   key=lambda t_: t_[0])
    d1, M, (sdy, sdx) = score_(best[1], best[2])
    if d1 < d0 + SNAP_PIECE_STRETCH_GAIN:
        return None
    log.debug("piece stretched %.2f x %.2f along its atlas's axes: overlap %.3f -> %.3f", best[1], best[2], d0, d1)
    return M, cq, cq + np.array([sdx * px_um, sdy * px_um])


def _fill_pieces(it, atlas: "Atlas", channel: str) -> float:
    """A torn piece's tissue its own atlas leaves bare (Placement.fill): where, fitted by itself, the piece's atlas
    has no brain - the glass between the cerebellum and the brainstem, closed up in the torn piece - drawn as the
    nearest of its atlas, within SNAP_PIECE_FILL_UM of it (29 Oct brain, AP 9.7 mm: a band 0.3 mm wide on a
    cerebellar piece's inner side, user 3 Dec 2026; its warp bent to close it folded). The fill's area (mm2)."""
    view, section = it.slide, it.section
    pl = section.placement
    if pl is None or not pl.pieces:
        return 0.0
    tissue, xs, ys, half, px_um, _off, _img = _snap_grid(view, section, channel, SNAP_UM, SNAP_OUT_UM + 200.0)
    q = Placement.from_dict(pl.to_dict())
    q.fill = []
    labels = plane_labels(q, atlas, xs, ys, half)[0]
    h, w = min(tissue.shape[0], labels.shape[0]), min(tissue.shape[1], labels.shape[1])
    tissue, brain, xs, ys = tissue[:h, :w], labels[:h, :w] > 0, xs[:w], ys[:h]
    fill = np.zeros((h, w), bool)
    for runs in pl.pieces:
        region = _runs_mask(runs, xs, ys)
        own = region & brain
        if not own.any():
            continue
        near = ndimage.distance_transform_edt(~own) * px_um <= SNAP_PIECE_FILL_UM
        fill |= region & tissue & ~brain & near
    # each bare patch filled only where the atlas lies round it (SNAP_PIECE_FILL_ROUND of its border; the rest glass)
    # or it is a sliver along the atlas's edge: not a flap lying off to one side of it, the atlas's outer layer drawn
    # out across it (29 Oct brain, AP 2.0 mm: a bulb's flap 0.4 mm out, a quarter of its border on the atlas)
    lab_f, n_f = ndimage.label(fill)
    if n_f:
        far = ndimage.distance_transform_edt(~brain) * px_um
        ring_lab = ndimage.grey_dilation(lab_f, size=(3, 3)) * (lab_f == 0) * ~(tissue & ~brain)
        on = np.bincount(ring_lab[brain].ravel(), minlength=n_f + 1)[1:]
        all_ = np.bincount(ring_lab.ravel(), minlength=n_f + 1)[1:]
        deep = ndimage.maximum(far, lab_f, np.arange(1, n_f + 1))
        ok = (np.asarray(deep) <= SNAP_PIECE_FILL_SLIVER_UM) | (on >= SNAP_PIECE_FILL_ROUND * np.maximum(all_, 1))
        fill = np.isin(lab_f, 1 + np.flatnonzero(ok))
    # and a cell on into the tissue its atlas does cover: drawn finer, the atlas's edge there lies a little apart
    # from this grid's - left bare, a dotted line along it (never out onto the glass)
    bare = float(fill.sum()) * (px_um / 1000.0) ** 2
    if fill.any():
        fill |= ndimage.binary_dilation(fill) & tissue & brain
    pl.fill = _mask_runs(fill, xs, ys) if fill.any() else []
    return bare


def _trim_slivers(it, atlas: "Atlas", channel: str) -> float:
    """snap_to_tissue's last step: the atlas lying on the glass outside the section (connected to the grid's border,
    not a ventricle), within SNAP_TRIM_UM of its box - a band the outline did not reach, a torn piece's atlas
    stretched across the glass beside it, a lobe torn off the tissue - added to the placement's gap, where nothing of
    the atlas is drawn: the atlas cut to the tissue's outline. No tissue lies there, so what is measured over tissue
    (MeasureOptions.tissue_only, the default) does not change - regions' areas measured over the atlas instead lose
    that glass; a patch at the scan's edge where the tissue reaches it too (tissue there may be cut off) is kept.
    The outside's glass within SNAP_OUT_UM + 200 um of the tissue is emptied whole, whether the atlas shows on this
    grid there or not (slivers thinner than a cell). Returns the area of the atlas emptied (mm2)."""
    view, section = it.slide, it.section
    pl = section.placement
    if pl is None:
        return 0.0
    for reach in (SNAP_OUT_UM + 200.0, SNAP_TRIM_UM):           # the snap's own grid (read already), wider only if
        tissue, xs, ys, half, px_um, off_image, _img = _snap_grid(view, section, channel, SNAP_UM, reach)
        labels, _hemi = plane_labels(pl, atlas, xs, ys, half)   # the atlas reaches its border
        h, w = min(tissue.shape[0], labels.shape[0]), min(tissue.shape[1], labels.shape[1])
        tissue, brain, off_image = tissue[:h, :w], labels[:h, :w] > 0, off_image[:h, :w]
        xs, ys = xs[:w], ys[:h]
        if not (brain[0].any() or brain[-1].any() or brain[:, 0].any() or brain[:, -1].any()):
            break
    if not tissue.any() or not brain.any():
        return 0.0
    pad = np.pad(~tissue, 1, constant_values=True)
    lab_g, _n = ndimage.label(pad)
    outside = np.isin(lab_g, np.unique(np.concatenate([lab_g[0], lab_g[-1], lab_g[:, 0], lab_g[:, -1]])))[1:-1, 1:-1]
    cand = brain & outside
    lab_c, n_c = ndimage.label(cand)
    edge = ndimage.binary_dilation(off_image, iterations=2)
    cut_t = edge & tissue                                       # tissue at the scan's edge: maybe cut off there
    if cut_t.any():
        near_cut = ndimage.binary_dilation(cut_t, iterations=max(1, int(round(SNAP_TRIM_CUT_UM / px_um))))
        edge = edge & near_cut                                  # the scan's edge only where tissue reaches it
    else:
        edge = np.zeros_like(edge)
    at_edge = ndimage.maximum(edge.astype(np.uint8), lab_c, np.arange(1, n_c + 1)) if n_c else np.zeros(0)
    trim = np.isin(lab_c, [k + 1 for k in range(n_c) if not at_edge[k]])
    # and the outside's glass near the tissue whether the atlas shows on this grid there or not: a sliver of it
    # thinner than a cell (the seam where a torn piece's own warp meets the rest's) was drawn as a dotted arc 0.5 mm
    # out over the glass, never seen here (29 Oct brain, AP 9.7 mm, 3 Dec 2026) - the patches kept at the scan's
    # edge left as they are
    kept_e = np.isin(lab_c, [k + 1 for k in range(n_c) if at_edge[k]])
    near_t = ndimage.distance_transform_edt(~tissue) * px_um <= SNAP_OUT_UM + 200.0
    trim |= outside & near_t & ~off_image & ~ndimage.binary_dilation(kept_e, iterations=2)
    # and islands of the atlas cut off from the rest of it, lying wholly on that glass (no tissue under any of it):
    # a warp's stray fold, not tissue lost, however far out (AP 2.6 mm, a sliver 0.36 mm below the section beside
    # its torn piece - 6 Nov 2026); small ones only (SNAP_TRIM_ISLAND of the atlas)
    lab_b, n_b = ndimage.label(brain)
    if n_b > 1:
        size_b = ndimage.sum(brain, lab_b, np.arange(1, n_b + 1))
        bare = ndimage.sum(tissue | ~outside, lab_b, np.arange(1, n_b + 1)) == 0
        edge_b = ndimage.maximum(edge.astype(np.uint8), lab_b, np.arange(1, n_b + 1))
        isl = [k + 1 for k in range(n_b) if bare[k] and not edge_b[k] and size_b[k] <= SNAP_TRIM_ISLAND * brain.sum()]
        trim |= np.isin(lab_b, isl)
    if not trim.any():
        return 0.0
    # one cell further onto the glass round it: drawn finer than this grid, the atlas at the edge of the emptied
    # glass was left as a dotted line of single pixels (2 Dec 2026)
    trim = ndimage.binary_dilation(trim) & ~tissue & ~ndimage.binary_dilation(kept_e, iterations=1)
    if pl.gap:                                                  # (emptied already: not again)
        trim &= ~_runs_mask(pl.gap, xs, ys)
    runs = []
    for r in np.flatnonzero(trim.any(1)):
        cols = np.flatnonzero(trim[r])
        starts = np.r_[cols[0], cols[1:][np.diff(cols) > 1]]
        ends = np.r_[cols[:-1][np.diff(cols) > 1], cols[-1]]
        for c1_, c2_ in zip(starts, ends):
            runs.append([float(ys[r]), float(xs[c1_]) - px_um / 2.0, float(xs[c2_]) + px_um / 2.0, float(px_um)])
    pl.gap = [list(g_) for g_ in pl.gap] + runs
    return float((trim & brain).sum()) * (px_um / 1000.0) ** 2            # the atlas emptied there


def _snap_once(it, atlas: "Atlas", channel: Optional[str], max_um: float, out_um: float,
               drop: Optional[list] = None, keep: Optional[tuple] = None, refine: bool = False,
               bulge: bool = True) -> dict:
    """The atlas's outline bent onto the section's own: landmarks (in place of the placement's) taking each point
    of the brain's outer outline, every SNAP_STEP_UM, to the tissue's edge across from it - and, where the
    hemispheres lie apart on the slide, the midline to each hemisphere's own inner edge, each side then warped by
    its own landmarks with the gap between them left empty (Placement.divide).

    Safeguards, for tissue that is damaged rather than shrunk: a point moves only to a clean edge (tissue for
    100 um on one side, glass for 60 um on the other) within `max_um`; a point moving much more than its
    neighbors is dropped (a tear, a fold); outline at the image's border (cut off by the scan) is left alone; and
    the whole snap is kept only if SNAP_MIN_SHARE of the outline found its edge and the atlas then covers the
    tissue better (Dice) than before. Returns what happened: {"snapped", "why", "points", "gap_points",
    "dice_before", "dice_after"}; the placement changed only if snapped. `drop`: rows of runs (section um) of
    tissue left out - a torn piece, _snap_piece's, snapping the rest without it. `keep`: (mask, xs, ys) - the
    part of the atlas snapped, where the placement shows it unbent (section um); the rest of it left out.
    `refine`: from the placement as snapped (its warp, its hemispheres' divide and gap kept): its outline taken on
    again within the same limits, each new landmark's source carried back through the warp it has - an outline
    that had further to go than one snap reaches (a dorsal surface 0.5-0.9 mm in from DEPTH's pose) reached in
    steps, each step as safeguarded (snap_to_tissue, SNAP_REFINE)."""
    view, section = it.slide, it.section
    pl = section.placement
    if pl is None:
        return {"snapped": False, "why": "not placed"}
    channel = channel or view.channels[0]
    tissue, xs, ys, half, px_um, off_image, _img = _snap_grid(view, section, channel, SNAP_UM, out_um + 200.0)
    base = Placement.from_dict(pl.to_dict())
    if not refine:
        base.landmarks, base.divide, base.divide_left, base.gap = [], [], 0, []
        base.pieces, base.fill, base.piece_ap = [], [], []
    labels, hemi = plane_labels(base, atlas, xs, ys, half, SNAP_WARP_UM if refine else 40.0)   # (as attempt() scores)
    h, w = min(tissue.shape[0], labels.shape[0]), min(tissue.shape[1], labels.shape[1])
    tissue, labels, hemi, off_image = tissue[:h, :w], labels[:h, :w], hemi[:h, :w], off_image[:h, :w]
    xs, ys = xs[:w], ys[:h]
    if drop:
        tissue = tissue & ~_runs_mask(drop, xs, ys)

    def in_keep(lab, q):                                         # only the atlas's part `keep`, wherever bent to
        if keep is None:
            return lab
        km, kx, ky = keep
        if q.landmarks:
            g = q.warp_grid(xs, ys, half, SNAP_WARP_UM)
            ux_, uy_ = g[..., 0], g[..., 1]
        else:
            ux_, uy_ = np.meshgrid(xs, ys)
        ci = np.rint((ux_ - kx[0]) / (kx[1] - kx[0])).astype(np.int64)
        ri = np.rint((uy_ - ky[0]) / (ky[1] - ky[0])).astype(np.int64)
        ok = (ci >= 0) & (ci < len(kx)) & (ri >= 0) & (ri < len(ky))
        inside = np.zeros(ok.shape, bool)
        inside[ok] = km[ri[ok], ci[ok]]
        return np.where(inside, lab, 0)
    labels = in_keep(labels, base)
    brain = labels > 0
    if brain.sum() < 50 or tissue.sum() < 50:
        return {"snapped": False, "why": "too little tissue or brain"}

    def dice(lab):
        b = lab > 0
        return 2.0 * float((b & tissue).sum()) / max(float(b.sum() + tissue.sum()), 1.0)

    def um(r, c):
        return float(np.interp(c, np.arange(w), xs)), float(np.interp(r, np.arange(h), ys))
    d0 = dice(labels)
    n_max = int(math.ceil(max_um / px_um))
    far_um = SNAP_REFINE_FAR_UM if refine else SNAP_FAR_UM       # a refine: on from where the first snap left it
    n_far = max(n_max, int(math.ceil(min(far_um, max(out_um, far_um if refine else 0.0)) / px_um)))
    n_out = max(n_far, int(math.ceil(out_um / px_um)))
    cell = max(1, int(round(SNAP_STEP_UM / px_um)))
    # the glass outside the brain: what connects to the image's border (a ventricle's glass does not)
    pad = np.pad(~tissue, 1, constant_values=True)
    lab_g, _n = ndimage.label(pad)
    outside = np.isin(lab_g, np.unique(np.concatenate([lab_g[0], lab_g[-1], lab_g[:, 0], lab_g[:, -1]])))[1:-1, 1:-1]
    # the atlas's midline in the section: where its hemispheres meet inside the brain
    mid = brain & ((hemi != np.roll(hemi, 1, 1)) | (hemi != np.roll(hemi, 1, 0))) & (hemi != 0)
    if refine:                                                  # the midline as the first snap set it
        mid = np.zeros_like(brain)
    # 1. along the midline: where the hemispheres lie apart (a strip of the outside's glass between them) and where
    # they touch - first, as it says which outline points are the midline's to set
    gaps, touching = [], []
    meet = None
    tx = ty = ncx = ncy = 0.0
    if mid.any():
        mr, mc = np.nonzero(mid)
        A_ = np.column_stack([mc, mr]).astype(float)
        cen = A_.mean(0)
        _u, _s, vt = np.linalg.svd(A_ - cen, full_matrices=False)
        tx, ty = vt[0]                                          # along the midline (x, y in pixels)
        ncx, ncy = -ty, tx                                      # across it, towards +x
        if ncx < 0:
            ncx, ncy = -ncx, -ncy
        n_gap = int(math.ceil(SNAP_GAP_MAX_UM / px_um))
        for band in range(int(mr.min()), int(mr.max()) + 1, cell):
            sel = (mr >= band) & (mr < band + cell)
            if not sel.any():
                continue
            r, c = float(np.median(mr[sel])), float(np.median(mc[sel]))
            prof = _profile(tissue, r, c, ncy, ncx, n_gap)
            k0 = n_gap
            runs, i = [], 0                                     # glass runs with tissue either side
            while i < len(prof):
                if not prof[i]:
                    j = i
                    while j < len(prof) and not prof[j]:
                        j += 1
                    if i > 0 and j < len(prof):
                        runs.append((i, j))                     # glass from i to j - 1, tissue at i-1 and j
                    i = j
                else:
                    i += 1

            def opens(ab):                                      # the run's middle in the outside's glass
                kmid = (ab[0] + ab[1] - 1) / 2.0 - k0
                rr_, cc_ = int(round(r + kmid * ncy)), int(round(c + kmid * ncx))
                return 0 <= rr_ < h and 0 <= cc_ < w and bool(outside[rr_, cc_])
            runs = [(a_, b_) for a_, b_ in runs if (b_ - a_) * px_um >= SNAP_GAP_MIN_UM
                    and abs((a_ + b_) / 2.0 - k0) * px_um <= max_um + (b_ - a_) * px_um / 2.0 and opens((a_, b_))]
            if SNAP_DEBUG:
                print("band", round(r), round(c), "prof", "".join("#" if v else "." for v in prof[::2]), "runs", runs,
                      "outside@mid", bool(outside[int(round(r)), int(round(c))]))
            if not runs:
                if prof[k0]:
                    touching.append((r, c))                     # tissue across the midline here
                    continue
                # glass at the midline open to the outside, tissue on one side only within reach: the fissure's
                # mouth, where one hemisphere's corner stands higher than the other's (2026-10-17: the atlas's
                # corners were left in the mouth of a gap, unpulled)
                kk = int(round(k0))
                mr0, mc0 = int(round(r)), int(round(c))
                if not (0 <= mr0 < h and 0 <= mc0 < w and outside[mr0, mc0]):
                    continue
                lt = np.flatnonzero(prof[:kk])
                rt = np.flatnonzero(prof[kk + 1:])
                sl = (lt[-1] - k0 + 0.5) if lt.size else None
                sr = (rt[0] + kk + 1 - k0 - 0.5) if rt.size else None
                if sl is None and sr is None:
                    continue
                gaps.append((r, c, sl, sr))
                touching.append(None)
                continue
            a_, b_ = min(runs, key=lambda ab: abs((ab[0] + ab[1]) / 2.0 - k0))
            gaps.append((r, c, a_ - 0.5 - k0, b_ - 0.5 - k0))   # the two inner edges, from the midline point
            touching.append(None)                               # (the bands in order: a gap here)
        # The hemispheres lie apart from the brain's dorsal surface in (the longitudinal fissure): only the gaps in
        # one run from the midline's dorsal end count - glass further in on the midline is a ventricle, open to the
        # outside through the transverse fissure in some sections (2026-10-17: the third ventricle split two
        # sections down the middle)
        if gaps:                                                # touching: each band in order, None where a gap
            def dv_at(row):
                col = float(np.median(mc[mr == row]))
                return float(base.plane_points(np.array(um(row, col)))[1])
            from_top = dv_at(int(mr.min())) <= dv_at(int(mr.max()))   # the first band the dorsal one
            seq = touching if from_top else touching[::-1]
            pending = iter(gaps if from_top else gaps[::-1])
            run = []
            for band in seq:
                if band is not None:
                    meet = band                                 # the hemispheres meet again here
                    break
                run.append(next(pending))
            gaps = run
            # an inner edge further out than the same side's next one in (dorsal first: each against the nearest
            # kept further in) by more than the bands lie apart: a surface flatter than 45 degrees, not the gap's
            # wall - looking across the fissure's mouth, over a hemisphere whose surface slopes down to it, the line
            # met that surface. Its point would pull the atlas's midline out over the slope and leave the tissue in
            # the corner uncovered (29 Oct brain, AP 4.2 mm: 990 um out against 210 um one band in)
            # Only where the band sees tissue on both sides: one side alone is an edge torn open, not a mouth looked
            # across, and dropping it there took a section with its top torn away for a torn piece (29 Oct brain)
            near = [None, None]                                 # the nearest kept edge further in, each side, and where
            for i_ in range(len(gaps) - 1, -1, -1):
                r_, c_, sl_, sr_ = gaps[i_]
                sides = [sl_, sr_]
                for k_, sgn in ((0, -1.0), (1, 1.0)):
                    if sides[k_] is None:
                        continue
                    if near[k_] is not None and gaps[i_][3 - k_] is not None:  # looking across: both sides seen
                        e_, r2, c2 = near[k_]
                        if sgn * (sides[k_] - e_) > float(np.hypot(r_ - r2, c_ - c2)):
                            sides[k_] = None
                            continue
                    near[k_] = (sides[k_], r_, c_)
                gaps[i_] = (r_, c_, sides[0], sides[1])
            gaps = [g_ for g_ in gaps if g_[2] is not None or g_[3] is not None]
        touching = [t_ for t_ in touching if t_ is not None]
    split = sum(1 for g in gaps if g[2] is not None and g[3] is not None) >= SNAP_GAP_POINTS
    # outline points left to the midline: near it where the hemispheres touch (all of it, if they nowhere lie apart)
    near_mid = np.zeros_like(brain)                             # the whole outer outline is the outline's to set
    # 2. the brain's outer outline, every SNAP_STEP_UM, with its outward normals
    outer = _fill_holes(brain)                                 # its outer outline only, not round its ventricles
    smooth = ndimage.gaussian_filter(outer.astype(np.float32), 1.5)
    gr, gc = np.gradient(smooth)
    # where the outline bends outward (a corner): less than half the square round it brain - a bulge of tissue beyond
    # it may be followed there, not into the atlas's own notches (the midline's, flattened: the bend too strong)
    convex = ndimage.uniform_filter(outer.astype(np.float32), 2 * int(round(SNAP_BULGE_UM / px_um)) + 1,
                                    mode="constant") < 0.5
    edge = outer & ~ndimage.binary_erosion(outer)
    edge &= ~near_mid
    edge[:2, :] = edge[-2:, :] = False
    edge[:, :2] = edge[:, -2:] = False
    rr, cc = np.nonzero(edge)
    # points along it at least 0.7 x SNAP_STEP_UM apart: two close points moved a little differently bent the warp
    # far inside (2026-10-17: a uniformly shrunk brain's inside stretched 2x by two outline points 20 um apart)
    pts = []
    taken = np.zeros_like(edge)
    sep = max(1, int(round(0.7 * cell)))
    for r, c in zip(rr, cc):
        if not taken[r, c]:
            pts.append((r, c))
            taken[max(0, r - sep):r + sep + 1, max(0, c - sep):c + sep + 1] = True
    # the scan's edge: tissue cut off there (where the grid reaches the slide image's own edge - not the box's sides:
    # drawn round the tissue, it always touches them, and the outline along a whole side of a section was left
    # unsnapped, 2026-10-17)
    border = ndimage.binary_dilation(off_image, iterations=1)
    cut_off = ndimage.binary_dilation(tissue & border, iterations=int(math.ceil(SNAP_MAX_UM / px_um)))
    # the atlas's outline over the gap's mouth (the atlas has none: its top runs on across the midline) is the
    # gap's points' to set, not snapped to whatever tissue it meets - it was taken across to the other hemisphere's
    # corner, a bump on the outline there (2026-10-17)
    over_gap = np.zeros_like(tissue)
    if refine and (base.gap or base.divide):                   # the fissure's edges: the first snap's midline set them
        near = np.zeros_like(tissue)
        if base.gap:
            near |= _runs_mask(base.gap, xs, ys)[:h, :w]
        for dx_, dy_ in base.divide:
            ci_, ri_ = int(round(np.interp(dx_, xs, np.arange(w)))), int(round(np.interp(dy_, ys, np.arange(h))))
            if 0 <= ri_ < h and 0 <= ci_ < w:
                near[ri_, ci_] = True
        over_gap = ndimage.binary_dilation(near, iterations=2 * cell)
    if refine and base.pieces:                                  # a torn piece's outline: its own fit set it
        gxp, gyp = np.meshgrid(xs, ys)
        over_gap |= ndimage.binary_dilation(base.piece_of(np.stack([gxp, gyp], -1)) > 0, iterations=2 * cell)
    if split:
        widths = [g[3] - g[2] for g in gaps if g[2] is not None and g[3] is not None]
        reach_px = (max(widths) / 2.0 if widths else cell) + 300.0 / px_um
        pts_gap = [[g[0] + (g[2] + g[3]) / 2.0 * ncy, g[1] + (g[2] + g[3]) / 2.0 * ncx]
                   for g in gaps if g[2] is not None and g[3] is not None]
        if pts_gap:                                             # and on out of its mouth, past the tissue
            g_s = sorted(pts_gap, key=lambda q: q[1] * tx + q[0] * ty)
            for (a0, b0), sgn in ((g_s[0], -1.0), (g_s[-1], 1.0)):
                for k_ in range(1, 4 * cell):
                    a1, b1 = a0 + sgn * k_ * ty, b0 + sgn * k_ * tx
                    ia, ib = int(round(a1)), int(round(b1))
                    if not (0 <= ia < h and 0 <= ib < w) or tissue[ia, ib]:
                        break
                    pts_gap.append([a1, b1])
        pts_gap = np.array(pts_gap, float)
        if len(pts_gap):
            from scipy.spatial import cKDTree                   # noqa: PLC0415
            gr_, gc_ = np.mgrid[0:h, 0:w]
            dgap = cKDTree(pts_gap).query(np.column_stack([gr_.ravel(), gc_.ravel()]))[0].reshape(h, w)
            over_gap = dgap <= reach_px
    found = []
    for r, c in pts:
        nr, nc = -gr[r, c], -gc[r, c]
        norm = math.hypot(nr, nc)
        if norm < 1e-6 or cut_off[r, c] or over_gap[r, c]:
            continue
        nr, nc = nr / norm, nc / norm                           # outward
        prof = _profile(tissue, r, c, nr, nc, n_out + 6)
        k0 = n_out + 6
        best, best_i = None, 0
        for i in range(len(prof) - 1):                          # tissue -> glass going outward
            if prof[i] and not prof[i + 1]:
                t = i - k0 + 0.5
                if t < -n_far or t > n_out:                     # inward: n_far (beyond n_max only as a band); out
                    continue
                inside = prof[max(0, i - int(100.0 / px_um) + 1):i + 1]
                outside_run = prof[i + 1:i + 1 + int(math.ceil(60.0 / px_um))]
                if inside.all() and not outside_run.any() and (best is None or abs(t) < abs(best)):
                    best, best_i = t, i
        if best is not None:                                    # (out to it over tissue all the way: a bulge)
            found.append((r, c, nr, nc, best, best > 0 and bool(prof[k0:best_i + 1].all())))
    n_all = len(pts)
    if refine:                                                  # of the points it may move (a piece's are its own)
        n_all = sum(1 for r, c in pts if not over_gap[r, c] and not cut_off[r, c])
    elif keep is not None and pts and tissue.any():
        # a torn piece's own atlas: of its outline's points within reach of its tissue - the rest of that atlas (the
        # other cerebellar hemisphere, no tissue of it in the section, 2 mm off over the glass) is never drawn
        # there, only the piece's own region is, and no edge lies within its reach (29 Oct brain, AP 9.8 mm: a
        # clean edge on 49 of 239 points, 49 of 120 near the piece - its hemisphere left to the whole's warp, the
        # lobules' borders straight across its folia; user, 3 Dec 2026)
        reach_ = ndimage.distance_transform_edt(~tissue) * px_um <= out_um
        n_all = sum(1 for r, c in pts if reach_[r, c])
    kept = []
    if found:
        P = np.array([[f[0], f[1]] for f in found], float)
        T = np.array([f[4] for f in found], float)
        from scipy.spatial import cKDTree                       # noqa: PLC0415
        tree = cKDTree(P)
        meds = []
        for i in range(len(found)):
            _d, nb = tree.query(P[i], k=min(7, len(found)))
            meds.append((T[np.atleast_1d(nb)], float(np.median(T[np.atleast_1d(nb)]))))
        # a bulge: two points side by side at least (one point by itself, beyond its neighbors, drew a lobe out over
        # the faint haze round an olfactory bulb - 29 Oct brain, 6 Nov 2026)
        bulging = np.array([bool(bulge and f[5] and convex[f[0], f[1]]
                                 and SNAP_CONSISTENT_UM < (T[i] - meds[i][1]) * px_um <= SNAP_BULGE_UM)
                            for i, f in enumerate(found)])
        for i, f in enumerate(found):
            Tn, med = meds[i]
            if abs(T[i] - med) * px_um > SNAP_CONSISTENT_UM:
                if bulging[i] and bulging[np.atleast_1d(tree.query(P[i], k=min(3, len(found)))[1])].sum() >= 2:
                    _SNAP_GRIDS.bulged = getattr(_SNAP_GRIDS, "bulged", 0) + 1     # (snap_to_tissue: none, the same
                    kept.append((f[0], f[1], f[2], f[3], min(T[i], med + SNAP_CONSISTENT_UM / px_um)))   # tissue bulging out, unbroken: toward its edge
                continue
            if med < -n_max:                                    # further in than SNAP_MAX_UM: only as a band, the
                deep = Tn < -0.75 * n_max                       # neighbors as deep and alike
                if deep.sum() < 4 or (Tn[deep].max() - Tn[deep].min()) * px_um > SNAP_FAR_SPREAD_UM:
                    continue
            kept.append((f[0], f[1], f[2], f[3], med))          # moved as its neighbors are: a smooth bend
    if n_all == 0 or len(kept) < (SNAP_PIECE_MIN_SHARE if keep is not None else SNAP_MIN_SHARE) * n_all:
        return {"snapped": False, "why": f"a clean edge on {len(kept)} of {n_all} outline points", "points": len(kept),
                "dice_before": d0}
    landmarks = []
    for r, c, nr, nc, t in kept:
        p_ = um(r, c)
        q_ = um(r + t * nr, c + t * nc)
        landmarks.append([q_[0], q_[1], p_[0], p_[1]])
    # the outline's points that found no clean edge: moved as the points near them that did (within SNAP_PIN_UM;
    # an edge beyond SNAP_MAX_UM there is the same shrinkage, a tear's edge is left for its neighbors to set), and
    # held where they are where none did - left free, the spline swung out there (2026-10-17: a section with edges
    # found on its left and bottom only, its right half bent into a swirl; pinned where its neighbors moved, a
    # shrunk brain's interior was pulled to one side)
    if kept:
        from scipy.spatial import cKDTree                       # noqa: PLC0415
        KP = np.array([[f[0], f[1]] for f in kept], float)
        D = np.array([[f[4] * f[2], f[4] * f[3]] for f in kept], float)          # each found point's move (px)
        near = cKDTree(KP)
        gap_at = cKDTree(np.array([[g[0], g[1]] for g in gaps], float)) if split else None
        moved = {(f[0], f[1]) for f in kept}
        for r, c in pts:
            if (r, c) in moved or over_gap[r, c] or (gap_at is not None
                                                     and gap_at.query([r, c])[0] * px_um <= SNAP_PIN_UM):
                continue                                        # (by the gap the midline's points set it)
            idx = near.query_ball_point([r, c], SNAP_PIN_UM / px_um)
            m = um(r, c)
            if idx:
                dr, dc = np.median(D[idx], axis=0)
                q_ = um(r + dr, c + dc)
                landmarks.append([q_[0], q_[1], m[0], m[1]])
            else:
                landmarks.append([m[0], m[1], m[0], m[1]])
    # 3. the midline's landmarks: each inner edge to the midline where they lie apart, the gap's middle the divide;
    # pinned where they touch
    divide, divide_left, gap_points, gap_runs = [], 0, 0, []
    if split:
        left_hemi = []
        both = [g for g in gaps if g[2] is not None and g[3] is not None]
        width = float(np.median([g[3] - g[2] for g in both])) if both else 2.0 * cell
        for k_, (r, c, sl, sr) in enumerate(gaps):
            m = um(r, c)
            if sl is not None:
                eL = um(r + sl * ncy, c + sl * ncx)
                landmarks.append([eL[0], eL[1], m[0], m[1], -1])
            if sr is not None:
                eR = um(r + sr * ncy, c + sr * ncx)
                landmarks.append([eR[0], eR[1], m[0], m[1], 1])
            sl = sl if sl is not None else sr - width            # one side only: the gap as wide as elsewhere
            sr = sr if sr is not None else sl + width
            gaps[k_] = (r, c, sl, sr)
            mm = um(r + (sl + sr) / 2.0 * ncy, c + (sl + sr) / 2.0 * ncx)
            divide.append([mm[0], mm[1]])
            rl, cl = int(round(r - 3 * ncy)), int(round(c - 3 * ncx))
            if 0 <= rl < h and 0 <= cl < w and hemi[rl, cl]:
                left_hemi.append(int(hemi[rl, cl]))
        gap_points = len(gaps)
        # an end of the gap that opens onto the glass (the fissure reaching the brain's surface): the divide carried
        # on out past the tissue, so the atlas is left out there too (2026-10-17: a triangle of atlas regions was
        # left at the top of a gap)
        g_sorted = sorted(gaps, key=lambda g: g[1] * tx + g[0] * ty)     # along the midline
        for (r, c, sl, sr), sgn in ((g_sorted[0], -1.0), (g_sorted[-1], 1.0)):
            mr_, mc_ = r + (sl + sr) / 2.0 * ncy, c + (sl + sr) / 2.0 * ncx
            ahead = [(mr_ + sgn * k * ty, mc_ + sgn * k * tx) for k in range(1, 4 * cell)]
            inside = [0 <= int(round(a2)) < h and 0 <= int(round(b2)) < w and tissue[int(round(a2)), int(round(b2))]
                      for a2, b2 in ahead]
            if not any(inside):                                 # glass all the way out: it opens there
                far = um(mr_ + sgn * 4 * cell * ty, mc_ + sgn * 4 * cell * tx)
                divide.append([far[0], far[1]])
        divide.sort(key=lambda d: d[1])
        divide_left = 1 if left_hemi and sum(left_hemi) > 0 else -1 if left_hemi else 0
        # where they touch, both sides moved alike - as the outline alone moves the brain there - so that the two
        # warps meet below the gap without a seam (2026-10-17: pinned in place instead, a shrunk section's midline
        # was held at the atlas's size while its outline came in, squeezing the brain beside it)
        outline_only = Placement.from_dict(pl.to_dict())
        outline_only.divide, outline_only.gap, outline_only.fill = [], [], []
        outline_only.landmarks = [list(lm) for lm in landmarks if len(lm) == 4]
        if touching and outline_only.landmarks:
            tq = np.array([um(r, c) for r, c in touching], float)
            tp = outline_only.warp(tq, half)
            for (qx_, qy_), (px_, py_) in zip(tq, tp):
                for sd in (-1, 1):
                    landmarks.append([float(qx_), float(qy_), float(px_), float(py_), sd])
        # The gap's own glass: the glass inside the tissue's outer bounds (its convex hull) reached from the gap -
        # the fissure, and the pocket it opens into where the hemispheres stand apart over what lies below - kept as
        # rows of runs: nothing of the atlas is drawn there, however the warps bend (2026-10-17: atlas regions were
        # left on the glass below a fissure)
        within = _hull_mask(tissue)
        if within is None:                                      # a degenerate outline: no pocket
            within = np.zeros((h, w), bool)
        pocket_lab, _np = ndimage.label(~tissue & within)
        seeds = set()
        for (r, c, sl, sr) in gaps:
            rm, cm = int(round(r + (sl + sr) / 2.0 * ncy)), int(round(c + (sl + sr) / 2.0 * ncx))
            if 0 <= rm < h and 0 <= cm < w and pocket_lab[rm, cm]:
                seeds.add(int(pocket_lab[rm, cm]))
        corridor = np.isin(pocket_lab, list(seeds)) if seeds else np.zeros((h, w), bool)
        gap_runs = []
        for r in np.flatnonzero(corridor.any(1)):
            cols = np.flatnonzero(corridor[r])
            starts = np.r_[cols[0], cols[1:][np.diff(cols) > 1]]
            ends = np.r_[cols[:-1][np.diff(cols) > 1], cols[-1]]
            for c1_, c2_ in zip(starts, ends):
                x1_, y_ = um(r, c1_)
                x2_, _y = um(r, c2_)
                gap_runs.append([y_, x1_ - px_um / 2.0, x2_ + px_um / 2.0, px_um])

    def attempt(lms, div, left, runs_=()):
        trial = Placement.from_dict(pl.to_dict())
        trial.divide, trial.divide_left, trial.gap = div, left, [list(g_) for g_ in runs_]
        trial.fill = []                                         # (the pieces' fill: set again once snapped)
        trial.pieces = [list(pc_) for pc_ in pl.pieces] if refine else []
        trial.piece_ap = [float(v_) for v_ in pl.piece_ap] if refine else []
        if div:
            lms = [list(lm) for lm in lms]
            for lm in lms:                                      # the outline's points: on the side they are
                if len(lm) == 4:
                    lm.append(int(trial.side_of(np.array(lm[:2]))))
        trial.landmarks = lms
        lab2, _hm = plane_labels(trial, atlas, xs, ys, half, SNAP_WARP_UM)
        lab2 = in_keep(lab2[:h, :w], trial)
        if not _warp_gentle(trial, half, xs, ys, lab2 > 0):
            return trial, -1.0                                  # folded or stretched past belief: not this
        return trial, dice(lab2)
    if refine:                                                  # sources carried back through the warp it has
        if landmarks:
            src = base.warp(np.array([[lm[2], lm[3]] for lm in landmarks], float), half)
            landmarks = [[lm[0], lm[1], float(a_), float(b_)] for lm, (a_, b_) in zip(landmarks, src)]
        landmarks = _uncrossed(landmarks)                       # the new outline's, then the midline's and pieces' kept
        landmarks += [list(lm) for lm in pl.landmarks if len(lm) == 5 or len(lm) > 6]
        divide, divide_left, gap_runs = [list(d_) for d_ in pl.divide], pl.divide_left, [list(g_) for g_ in pl.gap]
    else:
        landmarks = _uncrossed(landmarks)
    outline = [lm for lm in landmarks if len(lm) == 4]
    trial, d1 = attempt(landmarks, divide, divide_left, gap_runs)
    if divide and d1 <= d0 and not refine:                      # the split no better: the outline alone
        trial, d1 = attempt(outline, [], 0)
        gap_points = 0
    if d1 < 0:
        return {"snapped": False, "why": "the bend it takes would squeeze or stretch the brain too far",
                "points": len(kept), "gap_points": gap_points, "dice_before": d0}
    if d1 <= d0:
        return {"snapped": False, "why": f"no better (Dice {d0:.3f} -> {d1:.3f})", "points": len(kept),
                "gap_points": gap_points, "dice_before": d0, "dice_after": d1}
    pl.landmarks, pl.divide, pl.divide_left, pl.gap = trial.landmarks, trial.divide, trial.divide_left, trial.gap
    pl.pieces, pl.fill, pl.piece_ap = trial.pieces, [], trial.piece_ap
    return {"snapped": True, "why": "", "points": len(kept), "of": n_all, "gap_points": gap_points,
            "dice_before": d0, "dice_after": d1}


def section_labels(slide: Slide, section: Section, atlas: Atlas, um_per_px: float,
                   margin_um: float = 0.0) -> tuple:
    """The atlas label (structure id) and hemisphere (+1 left, -1 right in the animal) of every pixel of a
    section's box sampled at about `um_per_px`; with the micrometers per pixel used."""
    if section.placement is None:
        raise ValueError(f"section {section.number} has not been placed")
    step = max(1, int(round(um_per_px / slide.um_per_px)))
    upx = slide.um_per_px * step
    r0, c0, r1, c1 = section.box
    m = margin_um / slide.um_per_px
    h = int(math.ceil((r1 - r0 + 2 * m) / step))
    w = int(math.ceil((c1 - c0 + 2 * m) / step))
    half = ((c1 - c0) * slide.um_per_px / 2.0, (r1 - r0) * slide.um_per_px / 2.0)
    xs = (np.arange(w) * step - m + step / 2.0) * slide.um_per_px - half[0]
    ys = (np.arange(h) * step - m + step / 2.0) * slide.um_per_px - half[1]
    labels, hemi = plane_labels(section.placement, atlas, xs, ys, half)
    return labels, hemi, upx


def boundaries(labels: np.ndarray) -> np.ndarray:
    """Pixels on the edge between two labels (including the brain's outline)."""
    b = np.zeros(labels.shape, bool)
    b[:-1] |= labels[:-1] != labels[1:]
    b[1:] |= labels[:-1] != labels[1:]
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    b[:, 1:] |= labels[:, :-1] != labels[:, 1:]
    return b


# ------------------------------------------------------------------------------------- measurements

@dataclass
class MeasureOptions:
    """What to measure per region. Every output is optional."""
    area: bool = True
    intensity: tuple = ("mean",)                 # any of "mean", "median", "sum", "p95"
    channels: tuple = ()                         # channels to measure intensity in
    cells: bool = False
    cell_channel: str = ""
    cell_threshold: float = 4.0                  # "nuclei": x the tissue's texture at the nucleus's scale;
                                                 # "spots": x the pixel noise
    cell_method: str = "nuclei"                  # "nuclei" (detect_nuclei) or "spots" (detect_cells, before 20 Oct 2026)
    nucleus_um: float = 8.0                      # "nuclei": a nucleus's diameter ("cellpose": a cell's)
    cellpose_what: str = "nuclei"                # "cellpose" (cellposefinder.py): "nuclei" or "cells"
    positive_channels: tuple = ()                # each cell found scored in these (a marker: c-Fos in NeuN cells)
    positive_threshold: float = 3.0              # ... positive where it stands this many x that channel's pixel noise
                                                 # above its surroundings there (cell_signals)
    positive_auto: bool = False                  # ... or where the section's cells' signals part in two (auto_threshold),
                                                 # positive_threshold kept for a section whose do not
    positive_measure: str = "body"               # ("mask": inside each cell's own mask - Cellpose's cells; in "body"'s
                                                 # units, and as "body" with any other finder)
                                                 # "body": the marker over a cell body round each cell, over the
                                                 # section's dimmest tissue, the glass taken off (body_map); "spot":
                                                 # its top-hat at the cell over the pixel noise (signal_map)
    body_um: float = 12.0                        # "body": the cell body's diameter
    positive_local: Optional[bool] = None        # "body": a positive cell's body also at least `local_min` times the
                                                 # tissue round it (local_contrast) - None: where the pixels are
                                                 # LOCAL_MAX_UM_PX or finer (10x, 20x), not at 4x
    local_min: float = 1.0
    hemispheres: bool = True
    level: str = "leaf"                          # "leaf" or "depth:N" or "all"
    label_um: float = 5.0                        # the grid the labels are evaluated on
    tissue_only: bool = True                     # ignore pixels darker than the slide's glass level
    tissue_channel: str = ""                     # the channel that shows tissue (default: the cell channel,
                                                 # else the first measured, else the slide's first)


def detect_nuclei(img: np.ndarray, um_per_px: float, diameter_um: float = 8.0, k: float = 4.0) -> np.ndarray:
    """Nuclei: blobs of a nucleus's size (`diameter_um`) - the image band-passed at that scale (a difference of
    Gaussians, sigma d/(2 sqrt 2) and 1.6 times it: finer than a nucleus is noise, coarser is haze from the section's
    depth and the tissue's own brightness), the peaks at least 0.75 of a nucleus apart, whose response stands `k`
    times the tissue's own variation at that scale above its median - the variation from the band-passed tissue's
    lower half (median less its 16th percentile), where the nuclei do not reach: the same meaning in a dense and a
    sparse section. Texture alone (no nuclei) then gives ~24 per mm2 at k 4, ~300 at 3; the whole spread (MAD),
    which the nuclei widen, gave ~900 at 2.5. At 4x the count falls steadily with k on real sections (no plateau:
    nuclei through the section's depth overlap) - a density index, not every cell.
    Against the pixel noise (detect_cells) any stained tissue stood out, and the dim parts of a section filled with
    evenly spaced "cells" (20 Oct 2026). (Dark blobs as a measure of the texture's false cells - its mirror image -
    do not work: in a dense nuclear stain the gaps between nuclei are dark blobs too.) The tissue: brighter than a fifth of the
    section's lit pixels (glass, dark edges and a flat fill around the section left out), a nucleus in from its
    edge - an edge band-passed is a bright rim on the tissue's side and a dark one outside, neither a cell nor
    texture. (N, 2) row, column positions."""
    img = np.asarray(img, np.float32)
    h, w = img.shape
    if h == 0 or w == 0:
        return np.zeros((0, 2))
    s1 = max(0.5, diameter_um / (2.0 * math.sqrt(2.0)) / um_per_px)
    s2 = 1.6 * s1
    size = max(3, int(round(0.75 * diameter_um / um_per_px)) | 1)
    edge = max(1, int(round(diameter_um / um_per_px)))
    g = img[::5, ::5].ravel()
    vals, counts = np.unique(g, return_counts=True)
    flat = float(vals[int(np.argmax(counts))]) if counts.size and counts.max() > 0.05 * g.size else None
    lit = g[(g > 0) & (g != flat)] if flat is not None else g[g > 0]
    if not lit.size:
        return np.zeros((0, 2))
    floor = float(np.percentile(lit, 20))
    if flat is not None:
        floor = max(floor, flat)
    floor += 1e-4 * abs(floor) + 1e-6                          # a flat fill smoothed stays at the fill, near enough
    halo = int(math.ceil(4.0 * s2)) + size + edge + 2
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    n = max(1, min(workers, h // max(1, 8 * halo)))
    cuts = np.linspace(0, h, n + 1).astype(int)

    kern = _kernels()
    fast = kern is not None and bool(np.isfinite(img).all()) and size % 2 == 1
    if fast:                                                   # the compiled band-pass: ndimage's sums, its order
        from scipy.ndimage._filters import _gaussian_kernel1d  # noqa: PLC0415
        w1, w2 = (np.ascontiguousarray(_gaussian_kernel1d(s, 0, int(4.0 * float(s) + 0.5))[::-1], np.float64)
                  for s in (s1, s2))
        floor32 = np.float32(floor)                            # as numpy compares float32 pixels with it

    def strip(i):
        a, b_ = int(cuts[i]), int(cuts[i + 1])
        lo, hi = max(0, a - halo), min(h, b_ + halo)
        sub = img[lo:hi]
        if fast:
            sub = np.ascontiguousarray(sub)
            dog = np.empty(sub.shape, np.float32)
            tissue = np.empty(sub.shape, bool)
            peak = np.empty(sub.shape, bool)
            kern.nuclei_strip(sub, w1, w2, floor32, (size - 1) // 2, edge, dog, tissue, peak)
            sl = slice(a - lo, b_ - lo)
            return dog[sl], tissue[sl], peak[sl]
        g2 = ndimage.gaussian_filter(sub, s2)
        dog = ndimage.gaussian_filter(sub, s1) - g2
        tissue = ndimage.minimum_filter((g2 > floor).view(np.uint8), size=2 * edge + 1) > 0
        peak = (dog == ndimage.maximum_filter(dog, size=size)) & (dog > 0) & tissue
        sl = slice(a - lo, b_ - lo)
        return dog[sl], tissue[sl], peak[sl]
    if n == 1:
        parts = [strip(0)]
    else:
        from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
        with ThreadPoolExecutor(n, thread_name_prefix="nuclei") as pool:
            parts = list(pool.map(strip, range(n)))
    # the band-passed tissue's robust spread, from every 5th pixel
    d_all = np.concatenate([q[0].ravel()[::5][q[1].ravel()[::5]] for q in parts])
    if not d_all.size:
        return np.zeros((0, 2))
    med = float(np.median(d_all))
    spread = med - float(np.percentile(d_all, 15.87))
    t = med + k * max(spread, 1e-6)
    found = []
    for i, (dog, _tissue, peak) in enumerate(parts):
        rc = np.argwhere(peak & (dog > t))
        rc[:, 0] += cuts[i]
        found.append(rc)
    return np.concatenate(found).astype(float)


def find_cells(img: np.ndarray, opts: "MeasureOptions", um_per_px: float) -> np.ndarray:
    """The cells of a section as MeasureOptions asks: nuclei (detect_nuclei), bright spots (detect_cells), or
    what Cellpose finds, where it is installed (cellposefinder.py)."""
    if getattr(opts, "cell_method", "nuclei") == "cellpose":
        from . import cellposefinder  # noqa: PLC0415 - nothing of Cellpose loaded until it is asked for
        return cellposefinder.find(img, um_per_px, getattr(opts, "cellpose_what", "nuclei"), opts.nucleus_um)
    if getattr(opts, "cell_method", "nuclei") == "spots":
        return detect_cells(img, opts.cell_threshold)
    return detect_nuclei(img, um_per_px, opts.nucleus_um, opts.cell_threshold)


MIN_AUTO_THRESHOLD = 1.0                         # x the pixel noise: a positive cell stands above the noise at least
AUTO_MIN_SHARE = 0.01                            # each hump at least this share of the cells
AUTO_MAX_DIP = 0.25                              # ... and the dip at most this much of the lower hump's height
AUTO_MAX_DIP_LARGE = 0.5                         # ... or this much where each side holds AUTO_LARGE_SHARE of the cells
AUTO_LARGE_SHARE = 0.10                          # (0.5 for any let a shallow tail of bright debris and the section's
                                                 # rim, 1.7 % of the cells, pass for a positive group - run E section
                                                 # 29; 0.25 for all lost mRuby in Camk2a cells at 4x, 30 % against
                                                 # 70 % with a dip of 0.46 - the 2 Oct slide, 20 Oct 2026)


def auto_threshold(signals: np.ndarray) -> tuple:
    """Where a section's cells' signals in a marker part in two - (threshold, separated): the histogram of
    log10(signal), smoothed (a Gaussian kernel, Silverman's width), its deepest dip between two humps that each hold
    at least AUTO_MIN_SHARE of the cells and stand at least 1 / AUTO_MAX_DIP times the dip's height (two large
    humps, AUTO_LARGE_SHARE each: 1 / AUTO_MAX_DIP_LARGE - a small group needs a clear gap), at or above
    MIN_AUTO_THRESHOLD. None of them: (None, False) - one population, no positive group to tell apart. Signals below
    half the noise are all nothing (at 0.5). A two-group fit (EM) instead split a few cells of enormous signal off as
    a group of their own and put the threshold among them (20 Oct 2026)."""
    v = np.log10(np.maximum(np.asarray(signals, float), 0.5))
    v = v[np.isfinite(v)]
    if v.size < 50:
        return None, False
    lo_, hi_ = np.percentile(v, [0.5, 99.5])
    if hi_ - lo_ < 1e-6:
        return None, False
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    bw = 0.9 * min(float(v.std()), iqr / 1.34 if iqr > 0 else float(v.std())) * v.size ** -0.2
    bw = max(bw, 0.02)
    grid = np.linspace(lo_ - 2 * bw, hi_ + 2 * bw, 400)
    counts, edges = np.histogram(v, bins=1600, range=(grid[0] - 3 * bw, grid[-1] + 3 * bw))
    mids = 0.5 * (edges[:-1] + edges[1:])
    dens = np.zeros_like(grid)
    for g0 in range(0, grid.size, 100):                      # the kernel summed over the binned values
        dens[g0:g0 + 100] = (counts[None, :] * np.exp(-0.5 * ((grid[g0:g0 + 100, None] - mids[None, :]) / bw) ** 2)).sum(1)
    cdf = np.searchsorted(np.sort(v), grid) / v.size
    best = None
    peaks = [k for k in range(1, grid.size - 1) if dens[k] >= dens[k - 1] and dens[k] > dens[k + 1]]
    for a, b in zip(peaks[:-1], peaks[1:]):
        left = max(peaks[:peaks.index(a) + 1], key=lambda k: dens[k])   # the highest hump on each side
        right = max(peaks[peaks.index(b):], key=lambda k: dens[k])
        m = a + int(np.argmin(dens[a:b + 1]))
        if 10 ** grid[m] < MIN_AUTO_THRESHOLD:
            continue
        if cdf[m] < AUTO_MIN_SHARE or 1.0 - cdf[m] < AUTO_MIN_SHARE:
            continue
        ratio = dens[m] / min(dens[left], dens[right])
        limit = AUTO_MAX_DIP_LARGE if min(cdf[m], 1.0 - cdf[m]) >= AUTO_LARGE_SHARE else AUTO_MAX_DIP
        if ratio <= limit and (best is None or ratio < best[0]):
            best = (ratio, m)
    if best is None:
        return None, False
    return float(10 ** grid[best[1]]), True


def detect_cells(img: np.ndarray, k: float = 4.0, smooth_px: float = 0.8, bg_px: int = 4) -> np.ndarray:
    """Bright spots - nuclei at 4x are 3-5 px across: local maxima (3 x 3) of the lightly smoothed image
    whose white top-hat exceeds `k` times the pixel noise (the median absolute deviation of the
    finest-scale residual). Returns (N, 2) row, column positions."""
    img = np.asarray(img, np.float32)
    h = img.shape[0]
    # Every filter here is local: a strip of rows with this many more either side is filtered exactly as the
    # whole image is, so the image is cut into strips, filtered on several threads (scipy's filters let go of
    # the interpreter lock) and the noise - a median over the whole image - taken over all the strips.
    halo = int(4.0 * max(smooth_px, 0.7) + 0.5) + 2 * bg_px + 4
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    n = max(1, min(workers, h // (8 * halo)))
    cuts = np.linspace(0, h, n + 1).astype(int)
    kern = _kernels()
    fast = kern is not None and bool(np.isfinite(img).all())    # the compiled morphology: for numbers only

    def strip(i):
        a, b = int(cuts[i]), int(cuts[i + 1])                   # plain ints: the compiled loops' own kind
        lo, hi = max(0, a - halo), min(h, b + halo)
        sub = img[lo:hi]
        sm = ndimage.gaussian_filter(sub, smooth_px)
        res = np.abs(sub - ndimage.gaussian_filter(sub, 0.7))[a - lo:b - lo]
        if fast:
            opened = np.empty(sm.shape, np.float32)
            kern.box_opening(sm, int(bg_px), opened)
            top_peak = np.empty((b - a, sm.shape[1]), bool)
            kern.local_max3(sm, a - lo, b - lo, top_peak)
            hist = np.zeros(65536, np.int64)                    # the noise's count, here on this thread
            kern.count_top16(res.reshape(-1).view(np.uint32), hist)
        else:
            opened = ndimage.grey_opening(sm, size=(2 * bg_px + 1, 2 * bg_px + 1))
            top_peak = (sm == ndimage.maximum_filter(sm, size=3))[a - lo:b - lo]
            hist = None
        return res, (sm - opened)[a - lo:b - lo], top_peak, hist
    if n == 1:
        parts = [strip(0)]
    else:
        from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
        with ThreadPoolExecutor(n, thread_name_prefix="cells") as pool:
            parts = list(pool.map(strip, range(n)))
    noise = 1.4826 * _median_parts([q[0] for q in parts], [q[3] for q in parts] if fast else None, skip_zero=True)
    found = []
    for i, (_res, top, is_max, _hist) in enumerate(parts):
        rc = np.argwhere(is_max & (top > k * max(noise, 1e-6)))
        rc[:, 0] += cuts[i]
        found.append(rc)
    return np.concatenate(found).astype(float)


def cell_signals(img: np.ndarray, rc: np.ndarray, smooth_px: float = 0.8, bg_px: int = 4) -> tuple:
    """How bright each cell found (rc: (N, 2) row, column positions, detect_cells') is in another channel, measured
    as detect_cells measures a cell in its own: the lightly smoothed image's white top-hat there - how far it stands
    above its surroundings - the most of it within one pixel of the cell (a marker a little off the nucleus' peak),
    in units of that channel's pixel noise. ((N,) signals, the noise.) In strips with a halo, as detect_cells, the
    same to the last bit as on the whole image."""
    img = np.asarray(img, np.float32)
    rc = np.asarray(rc, float).reshape(-1, 2)
    h, w = img.shape
    if not len(rc) or h == 0 or w == 0:
        return np.zeros(len(rc)), 0.0
    rr = np.clip(np.rint(rc[:, 0]).astype(np.int64), 0, h - 1)
    cc = np.clip(np.rint(rc[:, 1]).astype(np.int64), 0, w - 1)
    halo = int(4.0 * max(smooth_px, 0.7) + 0.5) + 2 * bg_px + 4
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    n = max(1, min(workers, h // (8 * halo)))
    cuts = np.linspace(0, h, n + 1).astype(int)
    kern = _kernels()
    fast = kern is not None and bool(np.isfinite(img).all())

    def strip(i):
        a, b = int(cuts[i]), int(cuts[i + 1])
        lo, hi = max(0, a - halo), min(h, b + halo)
        sub = img[lo:hi]
        sm = ndimage.gaussian_filter(sub, smooth_px)
        res = np.abs(sub - ndimage.gaussian_filter(sub, 0.7))[a - lo:b - lo]
        if fast:
            opened = np.empty(sm.shape, np.float32)
            kern.box_opening(sm, int(bg_px), opened)
            hist = np.zeros(65536, np.int64)
            kern.count_top16(res.reshape(-1).view(np.uint32), hist)
        else:
            opened = ndimage.grey_opening(sm, size=(2 * bg_px + 1, 2 * bg_px + 1))
            hist = None
        top = sm - opened
        sel = np.flatnonzero((rr >= a) & (rr < b))
        best = np.full(len(sel), -np.inf, np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r2 = np.clip(rr[sel] + dr, 0, h - 1) - lo
                c2 = np.clip(cc[sel] + dc, 0, w - 1)
                best = np.maximum(best, top[r2, c2])
        return res, hist, sel, best
    if n == 1:
        parts = [strip(0)]
    else:
        from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
        with ThreadPoolExecutor(n, thread_name_prefix="cell-signals") as pool:
            parts = list(pool.map(strip, range(n)))
    noise = 1.4826 * _median_parts([q[0] for q in parts], [q[1] for q in parts] if fast else None, skip_zero=True)
    out = np.zeros(len(rc))
    for _res, _hist, sel, best in parts:
        out[sel] = best
    return out / max(noise, 1e-6), noise


def signal_map(img: np.ndarray, smooth_px: float = 0.8, bg_px: int = 4) -> tuple:
    """cell_signals' first half, which does not need the cells: the lightly smoothed image's white top-hat
    everywhere, and the channel's pixel noise - (top (h, w) float32, noise). So it can be worked out while the cells
    are being found; signals_at() then gives what cell_signals gives, to the last bit."""
    img = np.asarray(img, np.float32)
    h, w = img.shape
    top = np.zeros((h, w), np.float32)
    if h == 0 or w == 0:
        return top, 0.0
    halo = int(4.0 * max(smooth_px, 0.7) + 0.5) + 2 * bg_px + 4
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    n = max(1, min(workers, h // (8 * halo)))
    cuts = np.linspace(0, h, n + 1).astype(int)
    kern = _kernels()
    fast = kern is not None and bool(np.isfinite(img).all())

    def strip(i):
        a, b = int(cuts[i]), int(cuts[i + 1])
        lo, hi = max(0, a - halo), min(h, b + halo)
        sub = img[lo:hi]
        sm = ndimage.gaussian_filter(sub, smooth_px)
        res = np.abs(sub - ndimage.gaussian_filter(sub, 0.7))[a - lo:b - lo]
        if fast:
            opened = np.empty(sm.shape, np.float32)
            kern.box_opening(sm, int(bg_px), opened)
            hist = np.zeros(65536, np.int64)
            kern.count_top16(res.reshape(-1).view(np.uint32), hist)
        else:
            opened = ndimage.grey_opening(sm, size=(2 * bg_px + 1, 2 * bg_px + 1))
            hist = None
        top[a:b] = (sm - opened)[a - lo:b - lo]
        return res, hist
    if n == 1:
        parts = [strip(0)]
    else:
        from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
        with ThreadPoolExecutor(n, thread_name_prefix="signal-map") as pool:
            parts = list(pool.map(strip, range(n)))
    noise = 1.4826 * _median_parts([q[0] for q in parts], [q[1] for q in parts] if fast else None, skip_zero=True)
    return top, noise


BODY_GLASS_UM = 70.0                             # body_map: glass at least this far from the tissue
BODY_EDGE_UM = 20.0                              # ... and the dimmest tissue's level this far inside it


def _tissue_floor(sample: np.ndarray) -> float:
    """The level above which a (sub-sampled) image is tissue: a fifth of its lit pixels up, glass and dark edges
    left out, and a flat fill round a section (one value over 5 % of it) never tissue."""
    g = np.asarray(sample, np.float32).ravel()
    if not g.size:
        return 0.0
    vals, counts = np.unique(g, return_counts=True)
    flat = float(vals[int(np.argmax(counts))]) if counts.max() > 0.05 * g.size else None
    lit = g[(g > 0) & (g != flat)] if flat is not None else g[g > 0]
    if not lit.size:
        return float("inf")
    floor = float(np.percentile(lit, 20))
    if flat is not None:
        floor = max(floor, flat)
    return floor + 1e-4 * abs(floor) + 1e-6


def body_map(img: np.ndarray, um_per_px: float, ref: Optional[np.ndarray] = None, diameter_um: float = 12.0) -> tuple:
    """A marker that fills the cell body - mRuby, GCaMP, tdTomato: brighter over the whole cell, not a spot at the
    nucleus, and at 4x spread over its neighbors - measured as the mean over a cell body (a square of its area)
    round each cell, the glass's level taken off, over the dimmest tissue's (its 5th percentile, glass off): x 1 is
    unlabeled tissue. The tissue: from `ref` (the cells' channel; else the marker itself). Against the pixel noise at
    the nucleus (signal_map) most cells of a Camk2a-Cre x Ai203 section were a single smear in mRuby, by the body's
    measure 82 % positive with a clear dip (20 Oct 2026). (map - glass, the dim tissue's level, the glass's level)
    for signals_at (which reads the first two) and local_contrast (the third)."""
    img = np.asarray(img, np.float32)
    h, w = img.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), np.float32), 1e-6, 0.0
    side = max(1, int(round(diameter_um * 0.886 / um_per_px)))         # a square of a disc's area
    body = ndimage.uniform_filter(img, side)
    step = 4
    src = np.asarray(ref if ref is not None and np.shape(ref) == img.shape else img, np.float32)
    small = ndimage.gaussian_filter(src[::step, ::step], 1.5)
    # the tissue as tissue_mask finds it (glass, ventricles and tears out), BODY_EDGE_UM in from its edges: a fifth
    # of the lit pixels up let glass in, and the dimmest tissue was the glass in half the sections (20 Oct 2026)
    whole = tissue_mask(small, step * um_per_px)
    if whole is None or not whole.any():
        whole = small > _tissue_floor(src[::step, ::step])
    tissue = ndimage.binary_erosion(whole, iterations=max(1, int(round(BODY_EDGE_UM / (step * um_per_px)))))
    if not tissue.any():
        tissue = whole
    mk = img[::step, ::step]
    far = ~ndimage.binary_dilation(whole, iterations=max(1, int(round(BODY_GLASS_UM / (step * um_per_px)))))
    glass = float(np.median(mk[far])) if far.sum() >= 500 else float(np.percentile(mk, 1))
    tb = body[::step, ::step][tissue]
    dim = (float(np.percentile(tb, 5)) - glass) if tb.size else 0.0
    return body - np.float32(glass), max(dim, 1e-6), glass


LOCAL_MAX_UM_PX = 1.0                            # local_contrast by default at pixels this fine or finer (10x, 20x)
LOCAL_BODY_UM = 5.0                              # ... the body: within this of the nucleus's center
LOCAL_RING_UM = (9.0, 18.0)                      # ... its surroundings: a ring this far out


def local_applies(opts: "MeasureOptions", um_per_px: float) -> bool:
    """Whether a positive cell must also stand out from the tissue round it (MeasureOptions.positive_local): asked
    for, or by default at pixels of LOCAL_MAX_UM_PX or finer; only with the cell-body measure."""
    if getattr(opts, "positive_measure", "body") not in ("body", "mask"):
        return False
    want = getattr(opts, "positive_local", None)
    return bool(want) if want is not None else um_per_px <= LOCAL_MAX_UM_PX


def mask_means(img: np.ndarray, lab: np.ndarray, n: int) -> tuple:
    """A channel's mean inside each of n cells' masks (lab: a label image, cell i labeled i + 1 - Cellpose's,
    cellposefinder.find_masks), and each mask's area in pixels: ((n,) means, (n,) areas). A cell without a pixel:
    0. The image and the labels from one corner; what one has beyond the other is left out."""
    h, w = min(img.shape[0], lab.shape[0]), min(img.shape[1], lab.shape[1])
    cnt, tot = np.zeros(n + 1, np.int64), np.zeros(n + 1)
    rows = max(1, 4_000_000 // max(w, 1))                       # in strips: no second copy of a whole section
    for a in range(0, h, rows):
        k = np.minimum(lab[a:a + rows, :w].ravel(), n)          # a label past the cells: none there should be
        cnt += np.bincount(k, minlength=n + 1)
        tot += np.bincount(k, weights=np.asarray(img[a:a + rows, :w], np.float64).ravel(), minlength=n + 1)
    return tot[1:] / np.maximum(cnt[1:], 1), cnt[1:]


def mask_signals(means: np.ndarray, sigmap: tuple) -> np.ndarray:
    """Each cell's marker inside its own mask (mask_means) in body_map's units: the glass's level off, over the
    section's dimmest tissue (x 1: unlabeled) - `sigmap` body_map's."""
    return (np.asarray(means, np.float64) - sigmap[2]) / max(sigmap[1], 1e-6)


def local_contrast(img: np.ndarray, rc: np.ndarray, um_per_px: float, glass: float = 0.0,
                   body: Optional[np.ndarray] = None) -> np.ndarray:
    """Each cell's (rc: (N, 2)) body against the tissue round it, in a marker that fills the cell: the mean within
    LOCAL_BODY_UM of the nucleus's center over the median of a ring LOCAL_RING_UM out (32 directions at 4 radii
    each), the glass's level taken off both. Above 1 the body is brighter than its surroundings. The cell-body
    measure (body_map) against the section's dimmest tissue calls every cell in labeled tissue positive, the
    unlabeled ones among labeled neighbors too (20x, the 2 Oct slide, 20 Oct 2026); this tells them apart where
    cell bodies are resolved. At 4x the whole section's depth is in each pixel, other cells' bodies above and below
    fill the ring, and the calls agreed with 20x's on 63-69 % of the same cells (kappa 0.22-0.36): not used there.
    `body`: each cell's mean inside its own mask (mask_means), in place of the mean round its center."""
    img = np.asarray(img)
    rc = np.asarray(rc, float).reshape(-1, 2)
    out = np.ones(len(rc))
    if not len(rc) or img.size == 0:
        return out
    h, w = img.shape
    ang = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    sin, cos = np.sin(ang)[None], np.cos(ang)[None]
    body_r = np.linspace(1.0, LOCAL_BODY_UM, 4) / um_per_px
    ring_r = np.linspace(LOCAL_RING_UM[0], LOCAL_RING_UM[1], 4) / um_per_px
    for a in range(0, len(rc), 50_000):
        part = rc[a:a + 50_000]
        y, x = part[:, 0:1], part[:, 1:2]

        def at(radii):
            vals = []
            for r in radii:
                yy = np.clip(np.rint(y + r * sin).astype(np.int64), 0, h - 1)
                xx = np.clip(np.rint(x + r * cos).astype(np.int64), 0, w - 1)
                vals.append(img[yy, xx].astype(np.float32))
            return np.concatenate(vals, 1)
        cy = np.clip(np.rint(y[:, 0]).astype(np.int64), 0, h - 1)
        cx = np.clip(np.rint(x[:, 0]).astype(np.int64), 0, w - 1)
        if body is not None:
            body_ = np.asarray(body[a:a + len(part)], np.float32) - glass
        else:
            body_ = np.concatenate([img[cy, cx].astype(np.float32)[:, None], at(body_r)], 1).mean(1) - glass
        ring = np.median(at(ring_r), 1) - glass
        out[a:a + len(part)] = body_ / np.maximum(ring, 1.0)
    return out


def marker_map(img: np.ndarray, opts: "MeasureOptions", um_per_px: float, ref: Optional[np.ndarray] = None) -> tuple:
    """A marker channel's map for signals_at, as MeasureOptions asks: over a cell body (body_map; with "mask" too,
    whose glass and dim-tissue levels are body_map's) or at the nucleus (signal_map)."""
    if getattr(opts, "positive_measure", "body") == "spot":
        return signal_map(img)
    return body_map(img, um_per_px, ref, getattr(opts, "body_um", 12.0))


def signals_at(sigmap: tuple, rc: np.ndarray) -> tuple:
    """cell_signals' second half: each cell's (rc: (N, 2)) top-hat, the most of it within one pixel, over the noise -
    ((N,) signals, the noise) from signal_map()'s (top, noise) - or body_map's, whose glass level after them is not
    needed here."""
    top, noise = sigmap[0], sigmap[1]
    rc = np.asarray(rc, float).reshape(-1, 2)
    h, w = top.shape
    if not len(rc) or h == 0 or w == 0:
        return np.zeros(len(rc)), 0.0
    rr = np.clip(np.rint(rc[:, 0]).astype(np.int64), 0, h - 1)
    cc = np.clip(np.rint(rc[:, 1]).astype(np.int64), 0, w - 1)
    best = np.full(len(rc), -np.inf, np.float32)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            best = np.maximum(best, top[np.clip(rr + dr, 0, h - 1), np.clip(cc + dc, 0, w - 1)])
    return best.astype(np.float64) / max(noise, 1e-6), noise


def _median_parts(parts: list, counts: Optional[list] = None, skip_zero: bool = False) -> float:
    """float(np.median(np.concatenate([p.ravel() for p in parts]))) for float32 arrays - to the last bit - without
    joining them, where none of the values is negative, infinite or NaN: such floats order as their bits do,
    so a count of the values by their top 16 bits (`counts`: each part's, if made already) says which few the
    middle ones are among, and only those are sorted. `skip_zero`: the median of those above 0 (below about
    1e-38) - a pixel noise without a flat fill's pixels, whose residuals are 0 (half of a box of a section
    on a filled background made the noise 0 and every cell's signal enormous, 20 Oct 2026)."""
    flat = [np.ascontiguousarray(p, np.float32).reshape(-1) for p in parts]
    bits = [f.view(np.uint32) for f in flat]
    kern = _kernels()
    if counts is not None:
        hist = np.sum(counts, axis=0)
    else:
        hist = np.zeros(65536, np.int64)
        for b in bits:
            if kern is not None:
                kern.count_top16(b, hist)
            else:
                hist += np.bincount(b >> 16, minlength=65536)
    if skip_zero:
        hist = hist.copy()
        hist[0] = 0
    n = int(hist.sum())
    if n == 0 or hist[0x7F80:].any():                           # nothing, or less than 0, infinite, NaN
        allv = np.concatenate(flat)
        if skip_zero:
            allv = allv[(allv.view(np.uint32) >> 16) != 0]
            if not allv.size:
                return 0.0
        return float(np.median(allv))
    cum = np.cumsum(hist)
    middle = []
    for k in ([n // 2] if n % 2 else [n // 2 - 1, n // 2]):   # np.median's middle one, or two
        top = int(np.searchsorted(cum, k, side="right"))
        before = int(cum[top - 1]) if top else 0
        if kern is not None:
            vals, at = np.empty(int(hist[top]), np.float32), 0
            for f, b in zip(flat, bits):
                at = kern.take_top16(b, f, top, vals, at)
        else:
            vals = np.concatenate([f[(b >> 16) == top] for f, b in zip(flat, bits)])
        middle.append(np.partition(vals, k - before)[k - before])
    return float(np.mean(np.array(middle, np.float32)))


# A box this much of it exactly 0 has its glass at 0 (a background-subtracted image, inverted brightfield): the
# threshold is then found with the 0s, between glass and tissue - found among the lit pixels only, it fell between
# dim and bright tissue, and DEPTH was given a hemisphere's bright rim (damage benchmark, 28 Oct 2026). FathomScan's
# own scans have no 0s in a section's box (371 pieces of 12 slides).
ZERO_GLASS_SHARE = 0.05


def tissue_mask(img: np.ndarray, px_um: float = 5.0, max_hole_mm2: float = 0.01,
                level: Optional[float] = None) -> Optional[np.ndarray]:
    """Tissue in a section's box: brighter than the level Otsu finds between glass and tissue (on the log
    of the positive pixels), specks removed, and holes smaller than `max_hole_mm2` filled (a vessel, a
    dark nucleus-free patch) - larger ones, tears and empty ventricles, stay out. None if the box is empty.
    Where much of the box is exactly 0 (ZERO_GLASS_SHARE), its glass reads 0 and the 0s are the glass class.
    `level`: the slide's own tissue level (slide_tissue_level), used where it is lower than the box's - a box
    that is nearly all tissue, part of it brightly labeled, has its Otsu level between the labeled tissue
    and the rest, which then reads as glass."""
    pos = img[img > 0]
    if pos.size == 0:
        return None
    vals = img.ravel() if pos.size <= (1.0 - ZERO_GLASS_SHARE) * img.size else pos
    cut = float(np.expm1(otsu(np.log1p(vals))))
    if level is not None and 0.0 < level < cut:
        cut = float(level)
    t = ndimage.binary_opening(img > cut, iterations=1)
    holes, n = ndimage.label(_fill_holes(t) & ~t)
    if n:
        small = np.bincount(holes.ravel()) * (px_um / 1000.0) ** 2 <= max_hole_mm2
        small[0] = False
        t |= small[holes]
    return t


def _unique_inverse(labels: np.ndarray) -> tuple:
    """np.unique(labels, return_inverse=True) - the ids sorted and each pixel's index among them, in the
    labels' shape - by counting where the ids allow it (an atlas's ids are small), sorting otherwise."""
    flat = labels.ravel()
    if flat.size and flat.min() >= 0 and flat.max() < 5_000_000:
        ids = np.flatnonzero(np.bincount(flat, minlength=1))
        lut = np.zeros(int(ids[-1]) + 1 if ids.size else 1, np.int64)
        lut[ids] = np.arange(len(ids))
        return ids, lut[labels]
    ids, inv = np.unique(labels, return_inverse=True)
    return ids, inv.reshape(labels.shape)


def region_members(leaf_ids: np.ndarray, atlas: Atlas, level: str) -> dict:
    """{reported structure id: [indices into leaf_ids]} for a reporting level.

    "leaf": each label as it is (the finest region the atlas draws there); "depth:N": each label's
    ancestor at ontology depth N (or itself where it is shallower); "all": every structure on each label's
    path to the root, so a structure's numbers include its subregions'."""
    out: dict = {}
    for i, sid in enumerate(int(v) for v in leaf_ids):
        if sid == 0:
            continue
        if level == "all":
            targets = [int(a) for a in atlas.path_of(sid)] or [sid]
        elif level.startswith("depth:"):
            targets = [atlas.at_depth(sid, int(level.split(":")[1])) or sid]
        else:
            targets = [sid]
        for t in targets:
            out.setdefault(t, []).append(i)
    return out


def measure(slide: Slide, sections: Iterable, atlas: Atlas, opts: MeasureOptions,
            progress: Optional[Callable[[int, int], None]] = None) -> list:
    """measure_items() for one slide's sections."""
    return measure_items(slide_items(slide, list(sections)), atlas, opts, progress)


MEASURE_THREADS = 0               # sections measured side by side: 0 = automatic (_measure_threads), 1 = one at a time


def _measure_threads(items: list, opts: "MeasureOptions") -> int:
    """How many sections measure_items works on at once. A section's work is its own (its labels, its tissue, its
    pixels' sums), most of it in compiled loops and scipy with the interpreter let go: 58 sections' areas took 11 s
    one at a time and 5 s in 6 threads, with intensities and cells 28 s and 10 s (24 CPU threads, 6 Dec 2026), the rows the same to the last digit. Half the
    CPU's threads, at most 6, and no more than memory allows (each holds its section at full resolution, once a
    channel). Cellpose's cells one section at a time (it is a network of its own, on the GPU where there is one)."""
    if MEASURE_THREADS == 1 or len(items) < 2:
        return 1
    if opts.cells and opts.cell_channel and getattr(opts, "cell_method", "nuclei") == "cellpose":
        return 1
    n = MEASURE_THREADS or max(1, min(6, (os.cpu_count() or 2) // 2))
    free = available_memory()
    if free is not None:
        chans = len(set(list(opts.channels or ()) + ([opts.cell_channel] if opts.cells and opts.cell_channel else [])
                        + list(getattr(opts, "positive_channels", ()) or ()))) or 1
        px = max((it.section.box[2] - it.section.box[0]) * (it.section.box[3] - it.section.box[1]) for it in items)
        each = px * (8 + 12 * chans)                           # its keys, and a channel as read, as floats and grouped
        n = min(n, max(1, int(0.4 * free // max(1, each))))
    return max(1, min(n, len(items)))


def _full_res_needs(opts: "MeasureOptions", channels) -> list:
    """The channels measure_items reads a section of at full resolution, in the order it first needs them."""
    stats = tuple(opts.intensity) if opts.channels else ()
    need = [c for c in (opts.channels if stats else ()) if c in channels]
    want_cells = bool(opts.cells and opts.cell_channel)
    if want_cells:
        need.append(opts.cell_channel)
        need += [c for c in opts.positive_channels if c != opts.cell_channel and c in channels]
    if "labelled" in stats and need:                         # labeled %: its body map's reference channel
        ref = opts.tissue_channel or opts.cell_channel or need[0]
        if ref in channels:
            need.append(ref)
    return list(dict.fromkeys(need))


def _read_plan(it, opts: "MeasureOptions"):
    """(rows, columns, channels) of a section's full-resolution reads in measure_items - its box on the label grid
    (section_labels), clipped to the slide as crop() clips it - or None where they are not known before measuring
    (a section in pieces: its frame and its pages are worked out as it is measured)."""
    slide, s = it.slide, it.section
    if not isinstance(slide, Slide) or getattr(s, "pieces", None):
        return None
    step = max(1, int(round(opts.label_um / slide.um_per_px)))
    r0, c0, r1, c1 = s.box
    gh, gw = int(math.ceil((r1 - r0) / step)), int(math.ceil((c1 - c0) / step))
    need = _full_res_needs(opts, slide.channels)
    if not need:
        return None
    return (r0, r0 + gh * step), (c0, c0 + gw * step), need


PREFETCH_AHEAD = 2               # sections read ahead of those being measured (measure_items' reader)


class _Prefetch:
    """measure_items' reader: each section's full-resolution channels read on a thread of its own, one section
    after another in the series' order, while the sections before are measured - one stream of reads at a time,
    which a hard disk serves far faster than several threads' reads at once (12 Dec 2026, a USB disk: two threads
    reading one section's channels side by side got 14 MB/s, one alone 37-60). At most `ahead` sections read and
    not yet taken are held. A section's reads are those it would make itself (the same crop() calls), so the
    pixels are the same; a section without a plan (_read_plan) reads its own."""

    def __init__(self, items: list, opts: "MeasureOptions", ahead: int = PREFETCH_AHEAD, stop=None):
        self.items, self.ahead, self.stop = items, max(1, int(ahead)), stop
        self.plans = [_read_plan(it, opts) for it in items]
        self.got: dict = {}
        self.error = None
        self.closed = False
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, name="measure-reader", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            for i, (it, plan) in enumerate(zip(self.items, self.plans)):
                if plan is None:
                    continue
                with self.cond:
                    while len(self.got) >= self.ahead and not self.closed:
                        self.cond.wait(0.2)
                    if self.closed:
                        return
                if self.stop is not None and self.stop():
                    return
                (a, b), (c, d), need = plan
                imgs = {ch: it.slide.crop(ch, a, b, c, d, 1) for ch in need}
                with self.cond:
                    self.got[i] = (plan, imgs)
                    self.cond.notify_all()
        except BaseException as exc:                           # noqa: BLE001 - given to the section that waits
            with self.cond:
                self.error = exc
                self.cond.notify_all()

    def take(self, i: int):
        """Section i's (plan, images) once read, or None (no plan: it reads its own)."""
        if self.plans[i] is None:
            return None
        with self.cond:
            while i not in self.got:
                if self.error is not None:
                    raise self.error
                if self.closed or (self.stop is not None and self.stop()):
                    raise Cancelled("measuring canceled")
                self.cond.wait(0.2)
            out = self.got.pop(i)
            self.cond.notify_all()
            return out

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.got.clear()
            self.cond.notify_all()


def _measure_side_by_side(items, atlas, opts, progress, cells_out, cells_out_positive, on_masks, threads,
                          stop=None) -> list:
    """measure_items, several sections at once: each section as measure_items measures it alone, the rows and the
    cells put together in the sections' order - what one at a time gives. `stop()` true: Cancelled, the sections
    not begun left alone and those under way stopped at their next step."""
    from concurrent.futures import ThreadPoolExecutor         # noqa: PLC0415
    lock = threading.Lock()
    done = [0]

    def masks(it, lab):
        with lock:                                             # the caller's own work (a file written): one at a time
            on_masks(it, lab)

    reader = _Prefetch(items, opts, PREFETCH_AHEAD, stop)
    index = {id(it): i for i, it in enumerate(items)}

    def one(it):
        cells = [] if cells_out is not None else None
        got = measure_items([it], atlas, opts, None, cells_out=cells, cells_out_positive=cells_out_positive,
                            on_masks=masks if on_masks is not None else None, stop=stop,
                            _read=reader.take(index[id(it)]))
        with lock:
            done[0] += 1
            if progress:
                progress(done[0], len(items))
        return got, cells
    pool = ThreadPoolExecutor(threads, thread_name_prefix="measure-sections")
    try:
        parts = list(pool.map(one, items))
    except BaseException:
        reader.close()
        pool.shutdown(wait=True, cancel_futures=True)           # those not begun dropped, those under way stopped
        _release_items(items)
        raise
    reader.close()
    pool.shutdown(wait=True)
    _release_items(items)
    rows = []
    for got, cells in parts:
        rows.extend(got)
        if cells_out is not None:
            cells_out.extend(cells)
    return rows


class LayeredFrame:
    """A section made of pieces as it is measured: its frame and, below it, a page for each piece whose tissue
    another piece lies over in the frame (the frame shows one piece at each point, the first): that tissue alone,
    where it lies in the frame, glass round it. Each page has the frame's atlas labels at the same points, kept only
    where the piece is hidden, so every piece's tissue is measured once, with the regions of where it was placed
    (8 Dec 2026, gt_1 brain AP 8.3 mm: a hemisphere DEPTH set back 150 um over the middle piece, a strip of it not
    measured). Reads like a Slide for measure_items: crop, crop_many, shape, channels, maps, um_per_px."""

    GAP = 4                                                     # label cells of glass between the frame and a page

    def __init__(self, view: "PiecedSlide", step: int):
        self.view, self.step = view, int(step)
        self.source, self.um_per_px, self.paths, self.turn = view.source, view.um_per_px, view.paths, 0
        sec = view.section
        H, W_ = sec.frame
        st = self.step
        self.gh, self.gw = int(math.ceil(H / st)), int(math.ceil(W_ / st))
        rows = (np.arange(self.gh) + 0.5) * st
        cols = (np.arange(self.gw) + 0.5) * st
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        cover = view.piece_cover(rr.ravel(), cc.ravel()).reshape(len(sec.pieces), self.gh, self.gw)
        top = view.piece_index(rr.ravel(), cc.ravel()).reshape(self.gh, self.gw)
        self.pages = []                     # (piece, grid box in the frame, hidden cells, page's first row, its view)
        r_at = self.gh + self.GAP
        for k, p in enumerate(sec.pieces):
            if not p.used:
                continue
            hid = cover[k] & (top != k)
            if not hid.any():
                continue
            ys, xs = np.nonzero(hid)
            b = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
            alone = Section(sec.number, tuple(sec.box), sec.area_mm2,
                            pieces=[Piece.from_dict({**q.to_dict(), "used": j == k}) for j, q in enumerate(sec.pieces)],
                            frame=tuple(sec.frame))
            self.pages.append((k, b, hid[b[0]:b[2], b[1]:b[3]], r_at, PiecedSlide(view.source, alone)))
            r_at += (b[2] - b[0]) + self.GAP
        self.GH = r_at
        self.GW = max([self.gw] + [b[3] - b[1] for _k, b, _h, _r, _v in self.pages])
        self.file_shape = (self.GH * st, self.GW * st)
        self.maps = view.maps

    @property
    def channels(self) -> list:
        return self.view.channels

    @property
    def shape(self) -> tuple:
        return self.file_shape

    def labels(self, labels: np.ndarray, hemi: np.ndarray) -> tuple:
        """The frame's label and hemisphere grids laid out as the pages are (0 and 1 outside what is measured)."""
        L = np.zeros((self.GH, self.GW), labels.dtype)
        Hm = np.ones((self.GH, self.GW), hemi.dtype)
        h, w = min(self.gh, labels.shape[0]), min(self.gw, labels.shape[1])
        L[:h, :w], Hm[:h, :w] = labels[:h, :w], hemi[:h, :w]
        for _k, b, hid, r, _v in self.pages:
            sub = labels[b[0]:b[2], b[1]:b[3]]
            hs = hemi[b[0]:b[2], b[1]:b[3]]
            L[r:r + sub.shape[0], :sub.shape[1]] = np.where(hid[:sub.shape[0], :sub.shape[1]], sub, 0)
            Hm[r:r + hs.shape[0], :hs.shape[1]] = hs
        return L, Hm

    def to_frame(self, rc: np.ndarray) -> np.ndarray:
        """Full-resolution (row, column) points of the pages as points of the frame."""
        rc = np.asarray(rc, np.int64)
        out = rc.copy()
        st = self.step
        for _k, b, hid, r, _v in self.pages:
            on = (rc[:, 0] >= r * st) & (rc[:, 0] < (r + hid.shape[0]) * st) & (rc[:, 1] < hid.shape[1] * st)
            out[on, 0] = rc[on, 0] - r * st + b[0] * st
            out[on, 1] = rc[on, 1] + b[1] * st
        return out

    def glass(self, name: str) -> float:
        return self.view.glass(name)

    def crop(self, name: str, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> np.ndarray:
        return self.crop_many([name], r0, r1, c0, c1, step)[name]

    def crop_many(self, names, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> dict:
        """Rows r0:r1, columns c0:c1 (every `step`th) of the frame and its pages, the glass level elsewhere; on a
        page, the piece's own tissue only where the frame shows another piece."""
        names = list(dict.fromkeys(names))
        vh, vw = self.shape
        r0, r1, c0, c1 = max(0, int(r0)), min(vh, int(r1)), max(0, int(c0)), min(vw, int(c1))
        step = max(1, int(step))
        nr, nc = len(range(r0, r1, step)), len(range(c0, c1, step))
        out = {n: np.full((nr, nc), self.view.glass(n), np.float32) for n in names}
        if not nr or not nc:
            return out
        st = self.step
        tiles = [(0, 0, self.gh * st, self.gw * st, 0, 0, self.view, None)]
        for k, b, hid, r, v in self.pages:
            tiles.append((r * st, 0, hid.shape[0] * st, hid.shape[1] * st, b[0] * st, b[1] * st, v, k))
        for R, C, th, tw, sr, sc, v, k in tiles:
            a0 = max(r0, R)
            a0 += (-(a0 - r0)) % step                           # the first row sampled in the tile
            b0 = max(c0, C)
            b0 += (-(b0 - c0)) % step
            a1, b1 = min(r1, R + th), min(c1, C + tw)
            if a1 <= a0 or b1 <= b0:
                continue
            args = (sr + a0 - R, sr + a1 - R, sc + b0 - C, sc + b1 - C, step)
            got = (v.crop_many(names, *args) if len(names) > 1 and hasattr(v, "crop_many")
                   else {n: v.crop(n, *args) for n in names})
            i0, j0 = (a0 - r0) // step, (b0 - c0) // step
            keep = None
            if k is not None:                                   # only what the frame does not show of this piece
                fr = np.arange(a0, a1, step) - R + sr + 0.5
                fc = np.arange(b0, b1, step) - C + sc + 0.5
                gr, gc = np.meshgrid(fr, fc, indexing="ij")
                keep = (self.view.piece_index(gr.ravel(), gc.ravel()) != k).reshape(gr.shape)
            for n in names:
                g = got[n]
                hh, ww = min(g.shape[0], nr - i0), min(g.shape[1], nc - j0)
                if keep is None:
                    out[n][i0:i0 + hh, j0:j0 + ww] = g[:hh, :ww]
                else:
                    blk = out[n][i0:i0 + hh, j0:j0 + ww]
                    m_ = keep[:hh, :ww]
                    blk[m_] = g[:hh, :ww][m_]
        return out


class _LayeredSection:
    """A section in its frame (SectionInFrame) whose box takes in the pages of its LayeredFrame."""
    __slots__ = ("_s", "_lf")

    def __init__(self, s, lf: LayeredFrame):
        object.__setattr__(self, "_s", s)
        object.__setattr__(self, "_lf", lf)

    def __getattr__(self, name):
        return getattr(self._s, name)

    @property
    def box(self) -> tuple:
        return (0, 0, int(self._lf.file_shape[0]), int(self._lf.file_shape[1]))

    @property
    def frame_box(self) -> tuple:
        return self._s.box


def _layered(slide, s, labels: np.ndarray, hemi: np.ndarray, upx: float) -> tuple:
    """A section in pieces whose pieces lie over each other in its frame: (LayeredFrame, its section, labels,
    hemispheres), to measure it with every piece's tissue; as given otherwise."""
    if not isinstance(slide, PiecedSlide) or sum(p.used for p in slide.section.pieces) < 2:
        return slide, s, labels, hemi
    lf = LayeredFrame(slide, max(1, int(round(upx / slide.um_per_px))))
    if not lf.pages:
        return slide, s, labels, hemi
    L, Hm = lf.labels(labels, hemi)
    return lf, _LayeredSection(s, lf), L, Hm


def measure_items(items: list, atlas: Atlas, opts: MeasureOptions,
                  progress: Optional[Callable[[int, int], None]] = None, cells_out: Optional[list] = None,
                  cells_out_positive: bool = False, on_masks: Optional[Callable] = None,
                  stop: Optional[Callable[[], bool]] = None, _read=None) -> list:
    """One row per section x region (x hemisphere): the chosen areas, intensities and cell counts - and, with
    `opts.positive_channels`, how many of the cells are positive in each (cell_signals over
    `opts.positive_threshold`), and in all of them: counts, the share of the cells (%) and per mm2.

    Labels are evaluated on a grid of `opts.label_um`; intensities and cells use every full-resolution
    pixel, each taking the label of the grid cell it lies in. With level "all", every structure is
    reported with its subregions included; otherwise each pixel counts toward one region only.
    `cells_out`: a list given gets, for each section, its cells counted as columns of equal length (cell_rows,
    write_cells_csv) - each cell's section, its place on the section and in the atlas, its finest region and side,
    and its signal in each positive channel and whether it is positive. `cells_out_positive`: only the cells positive
    in every positive channel go there (the 3D explorer's dots). With Cellpose's cells (their masks kept), a marker
    is measured inside each cell's own mask where `opts.positive_measure` is "mask", the table has each cell's
    area, and `on_masks(item, label image)` is called with each section's masks (write_cell_masks).
    `stop`: asked before each section and between a section's steps - true, the measuring ends with Cancelled.
    Each section's channels are read once (a reader thread reads the next sections while one is measured,
    _Prefetch); `_read` is a single section's reads made ahead (_measure_side_by_side's reader)."""
    rows = []
    items = [it for it in items if it.section.enabled and it.section.placement is not None]

    def check():
        if stop is not None and stop():
            raise Cancelled("measuring canceled")
    threads = _measure_threads(items, opts)
    if threads > 1:
        return _measure_side_by_side(items, atlas, opts, progress, cells_out, cells_out_positive, on_masks, threads,
                                     stop)
    reader = _Prefetch(items, opts, PREFETCH_AHEAD, stop) if len(items) > 1 else None
    try:
        return _measure_each(items, atlas, opts, progress, cells_out, cells_out_positive, on_masks, check, reader,
                             _read)
    finally:
        if reader is not None:
            reader.close()


def _measure_each(items, atlas, opts, progress, cells_out, cells_out_positive, on_masks, check, reader,
                  read_one) -> list:
    """measure_items' sections one after another (its arguments; `reader` the sections' reads made ahead, or
    `read_one` a single section's)."""
    rows = []
    stats = tuple(opts.intensity) if opts.channels else ()
    for n, it in enumerate(items, 1):
        check()
        ahead = reader.take(n - 1) if reader is not None else (read_one if len(items) == 1 else None)
        slide, s = it.slide, it.section
        if n > 1 and slide is not items[n - 2].slide:
            _release_items([items[n - 2]])                     # a slide read through: its pages are let go
        labels, hemi, upx = section_labels(slide, s, atlas, opts.label_um)
        # pieces lying over each other in the frame: the hidden tissue measured too, on pages of its own
        slide, s, labels, hemi = _layered(slide, s, labels, hemi, upx)
        layered = isinstance(slide, LayeredFrame)
        step = max(1, int(round(upx / slide.um_per_px)))
        gh, gw = labels.shape
        r0, c0 = s.box[0], s.box[1]
        rr, cc = (r0, r0 + gh * step), (c0, c0 + gw * step)
        pre: dict = {}                                          # each channel at full resolution, read once
        if ahead is not None and not layered and ahead[0][:2] == (rr, cc):
            pre.update(ahead[1])
        needs = _full_res_needs(opts, slide.channels)
        if opts.tissue_only:
            ref_ch = (opts.tissue_channel or opts.cell_channel
                      or (opts.channels[0] if opts.channels else slide.channels[0]))
            if ref_ch in needs and isinstance(slide, Slide):   # read at full resolution anyway: every step-th of it
                # (a slide's own pixels only: a section in pieces is put together at each step on its own, not as
                # every step-th pixel of it put together at full resolution)
                dec = (pre[ref_ch] if ref_ch in pre else slide.crop(ref_ch, rr[0], rr[1], cc[0], cc[1], 1))
                pre[ref_ch] = dec
                dec = np.ascontiguousarray(dec[::step, ::step])
            else:
                dec = slide.crop(ref_ch, rr[0], rr[1], cc[0], cc[1], step)
            t = tissue_mask(dec, upx)
            if t is not None:
                keep = np.zeros(labels.shape, bool)
                keep[:t.shape[0], :t.shape[1]] = t[:gh, :gw]
                labels = np.where(keep, labels, 0)
        leaf_ids, inv = _unique_inverse(labels)
        H = 3                                                   # hemisphere slot: 0 both, 1 left, 2 right
        hidx = np.where(hemi == 1, 1, 2) if opts.hemispheres else np.zeros(labels.shape, np.int64)
        members = region_members(leaf_ids, atlas, opts.level)
        regions = sorted(members, key=lambda r: (len(atlas.path_of(r)), r))
        # Unless every structure reports its subregions too ("all"), each pixel counts toward one region: key
        # it by that region directly, and every sum, count and percentile is one pass over the pixels.
        disjoint = opts.level != "all"
        if disjoint:
            unit_of_leaf = np.full(len(leaf_ids), -1, np.int64)
            for ri, rid in enumerate(regions):
                unit_of_leaf[members[rid]] = ri
            unit, n_units = unit_of_leaf[inv], len(regions)
        else:
            unit, n_units = inv, len(leaf_ids)
        nkeys = n_units * H                                     # and one more key: not counted at all
        key = np.where(unit >= 0, unit * H + hidx, nkeys)
        # 16-bit keys where they fit: numpy sorts and counts those fastest
        key = key.astype(np.uint16 if nkeys + 1 < 65536 else np.int64)
        area_px = np.bincount(key.ravel(), minlength=nkeys + 1)
        vh, vw = slide.shape                                    # the full-resolution crop, as crop() clips it
        shape_fr = (min(vh, rr[1]) - max(0, rr[0]), min(vw, cc[1]) - max(0, cc[0]))
        kern = _kernels()

        def expanded(shape):
            """The key at every full-resolution pixel: np.repeat(np.repeat(key, step, 0), step, 1), cut to shape."""
            if kern is None:
                return np.repeat(np.repeat(key, step, 0), step, 1)[:shape[0], :shape[1]]
            out = np.empty(shape, key.dtype)
            kern.expand_blocks(key, step, out)
            return out
        full_key = {shape_fr: expanded(shape_fr)}
        read_lock = {ch: threading.Lock() for ch in slide.channels}
        key_lock = threading.Lock()

        def full_res(ch):
            """The channel at full resolution - read once a section (the threads that ask for it at once wait for
            the one read), and the key at its pixels."""
            with read_lock.get(ch) or threading.Lock():
                img = pre.get(ch)
                if img is None:
                    img = pre[ch] = slide.crop(ch, rr[0], rr[1], cc[0], cc[1], 1)
            with key_lock:
                if img.shape not in full_key:
                    full_key[img.shape] = expanded(img.shape)
                return img, full_key[img.shape]
        qs = [q for q in ("median", "p95") if q in stats]
        q_frac = np.array([0.5 if q == "median" else 0.95 for q in qs])
        hemis = (1, 2) if opts.hemispheres else (0,)
        # Each structure with its subregions ("all"): its percentiles over several keys' values at once - with the
        # values whole numbers (a 16-bit file's), every row's at once, off each key's values sorted.
        whole = all(slide.maps[ch].dtype.kind == "u" and slide.maps[ch].dtype.itemsize <= 2 for ch in opts.channels)
        rows_at_once = not disjoint and bool(qs) and whole and kern is not None
        if rows_at_once:
            row_keys = [[li * H + h for li in members[rid]] for rid in regions for h in hemis]
            offs = np.concatenate([[0], np.cumsum([len(k_) for k_ in row_keys])]).astype(np.int64)
            keys_flat = np.array([k_ for ks_ in row_keys for k_ in ks_], np.int64)

        def one_channel(ch):
            """A channel's counts and sums per key (and its values grouped by key, and their percentiles)."""
            check()
            img, kf = full_res(ch)
            v, kf = np.ascontiguousarray(img, np.float32).ravel(), np.ascontiguousarray(kf).ravel()
            if kern is not None:
                cnt, tot = np.zeros(nkeys + 1, np.int64), np.zeros(nkeys + 1)
                kern.key_sums(kf, v, cnt, tot)
            else:
                cnt, tot = np.bincount(kf, minlength=nkeys + 1), np.bincount(kf, weights=v, minlength=nkeys + 1)
            entry = {"n": cnt, "sum": tot}
            if qs:
                groups = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
                entry["groups"] = groups
                grouped = np.empty(v.size, np.float32)
                if kern is not None:
                    kern.group_values(kf, v, groups, grouped)
                else:
                    grouped[:] = v[np.argsort(kf, kind="stable")]
                if rows_at_once:
                    kern.sort_runs_u16(grouped, groups)
                    entry["rows_pct"] = np.empty((len(offs) - 1, len(qs)))
                    kern.union_percentiles(grouped, groups, keys_flat, offs, q_frac, entry["rows_pct"])
                elif not disjoint:
                    entry["grouped"] = grouped                  # the regions' unions are taken from it
                if disjoint:
                    pct = np.empty((nkeys + 1, len(qs)))
                    if kern is not None:
                        kern.group_percentiles(grouped, groups, q_frac, pct)
                    else:
                        for kk in range(nkeys + 1):
                            seg = grouped[groups[kk]:groups[kk + 1]]
                            pct[kk] = [np.percentile(seg, 100 * q) if seg.size else np.nan for q in q_frac]
                    entry["pct"] = pct
            return entry
        todo = list(opts.channels if stats else ())
        want_cells = bool(opts.cells and opts.cell_channel)
        if hasattr(slide, "crop_many"):
            # a section in pieces: every channel this section needs at full resolution read in one pass - where each
            # pixel comes from on the slide worked out once, not once a channel
            need = list(todo) + ([opts.cell_channel] if want_cells else [])
            if want_cells:
                need += [c for c in opts.positive_channels if c != opts.cell_channel and c in slide.channels]
            need = [c for c in dict.fromkeys(need) if c not in pre]
            if len(need) > 1:
                pre.update(slide.crop_many(need, rr[0], rr[1], cc[0], cc[1], 1))

        lab_box = [None]                                        # Cellpose's masks of this section

        def cells():
            check()
            img, _kf = full_res(opts.cell_channel)
            if getattr(opts, "cell_method", "nuclei") == "cellpose":
                from . import cellposefinder  # noqa: PLC0415
                # the section's box, as the window finds them in: one Cellpose run serves both
                img = img[:max(2, s.box[2] - s.box[0]), :max(2, s.box[3] - s.box[1])]
                rc_, lab_box[0] = cellposefinder.find_masks(img, slide.um_per_px,
                                                            getattr(opts, "cellpose_what", "nuclei"), opts.nucleus_um)
                return rc_.astype(np.int64)
            return find_cells(img, opts, slide.um_per_px).astype(np.int64)
        pos_early = ([c for c in opts.positive_channels if c != opts.cell_channel and c in slide.channels]
                     if want_cells else [])
        sigmaps: dict = {}
        if len(todo) + want_cells + len(pos_early) > 1:         # the channels, the cells and the markers side by side
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
            with ThreadPoolExecutor(min(len(todo) + want_cells + len(pos_early), 4),
                                    thread_name_prefix="measure") as pool:
                found = pool.submit(cells) if want_cells else None
                # each marker's top-hat and noise worked out while the cells are found (signal_map), only looked up
                # at the cells after
                maps_f = {pc: pool.submit(lambda c=pc: marker_map(full_res(c)[0], opts, slide.um_per_px,
                                                                  full_res(opts.cell_channel)[0]))
                          for pc in pos_early}
                chan = dict(zip(todo, pool.map(one_channel, todo)))
                rc = found.result() if found is not None else None
                sigmaps = {pc: f.result() for pc, f in maps_f.items()}
        else:
            chan = {ch: one_channel(ch) for ch in todo}
            rc = cells() if want_cells else None
        check()
        cell_n = None
        pos_n, sig, thr_used, loc, maps_used = {}, {}, {}, {}, {}
        pos_chs = [c for c in opts.positive_channels if c != opts.cell_channel and c in slide.channels]
        lab = lab_box[0] if rc is not None else None
        by_mask = lab is not None and getattr(opts, "positive_measure", "body") == "mask"
        if lab is not None and on_masks is not None:
            fb = s.frame_box if layered else s.box
            on_masks(it, lab[:fb[2] - fb[0], :fb[3] - fb[1]] if layered else lab)
        if rc is not None:
            rc_f = slide.to_frame(rc) if layered else rc      # where each cell is in the frame
            gr = np.clip(rc[:, 0] // step, 0, gh - 1)
            gc = np.clip(rc[:, 1] // step, 0, gw - 1)
            ck = key[gr, gc] if len(rc) else np.zeros(0, np.int64)
            cell_n = (np.bincount(ck, minlength=nkeys + 1) if len(rc)
                      else np.zeros(nkeys + 1, np.int64))
            if pos_chs:                                         # each cell scored in each marker channel
                local_on = local_applies(opts, slide.um_per_px)
                for pc in pos_chs:
                    check()
                    mp = sigmaps[pc] if pc in sigmaps else marker_map(full_res(pc)[0], opts, slide.um_per_px,
                                                                       full_res(opts.cell_channel)[0])
                    inside = mask_means(full_res(pc)[0], lab, len(rc))[0] if by_mask else None
                    sig[pc] = mask_signals(inside, mp) if by_mask else signals_at(mp, rc)[0]
                    maps_used[pc] = mp
                    if local_on:                                # ... and its body against the tissue round it
                        loc[pc] = local_contrast(full_res(pc)[0], rc, slide.um_per_px, mp[2], inside)
                # each marker's threshold (the data's, where the cells part in two and that is asked for), and its
                # calls with those corrected by eye (Section.cell_calls) put in
                for pc in pos_chs:
                    t_, sep_ = auto_threshold(sig[pc]) if opts.positive_auto else (None, False)
                    thr_used[pc] = (t_ if sep_ else opts.positive_threshold, bool(sep_))
                flags = {pc: apply_cell_calls(rc_f, (sig[pc] >= thr_used[pc][0])
                                              & ((loc[pc] >= opts.local_min) if pc in loc else True), s.cell_calls, pc)
                         for pc in pos_chs}
                if len(pos_chs) > 1:
                    flags["+".join(pos_chs)] = np.logical_and.reduce([flags[pc] for pc in pos_chs])
                for name_, f_ in flags.items():
                    pos_n[name_] = (np.bincount(ck[f_], minlength=nkeys + 1) if len(rc)
                                    else np.zeros(nkeys + 1, np.int64))
            if cells_out is not None and len(rc):
                um = slide.um_per_px
                fb = s.frame_box if layered else s.box
                half = ((fb[3] - fb[1]) * um / 2.0, (fb[2] - fb[0]) * um / 2.0)
                xy = np.column_stack([(rc_f[:, 1] + 0.5) * um - half[0], (rc_f[:, 0] + 0.5) * um - half[1]])
                leaf = labels[gr, gc]
                keep_c = leaf > 0                               # the cells counted (in a region, in tissue)
                if cells_out_positive and pos_chs:              # ... only the positive ones, if asked
                    keep_c &= np.logical_and.reduce([flags[pc] for pc in pos_chs])
                j = np.flatnonzero(keep_c)
                # the atlas points of those cells only (each point's on its own: the same as all, then picked) -
                # the spline through a snapped section's landmarks at every cell found was most of the time
                xy_j = xy[j]
                pts = (s.placement.atlas_points(xy_j, half) if s.placement.landmarks
                       else s.placement.plane_points(xy_j)) if len(j) else np.zeros((0, 3))
                ids = leaf[j]
                uniq, inv_ = np.unique(ids, return_inverse=True)
                cols = {"slide": np.full(len(j), it.slide_index), "section": np.full(len(j), it.number),
                        "x_um": np.round(xy[j, 0], 1), "y_um": np.round(xy[j, 1], 1),
                        "atlas_ap_um": np.round(pts[:, 0], 1), "atlas_dv_um": np.round(pts[:, 1], 1),
                        "atlas_ml_um": np.round(pts[:, 2], 1), "region_id": ids,
                        "acronym": np.array([atlas.acronym(int(u)) for u in uniq], object)[inv_],
                        "hemisphere": np.where(hemi[gr, gc][j] == 1, "left", "right")}
                if lab is not None:                             # Cellpose's cells: each one's area
                    from . import cellposefinder  # noqa: PLC0415
                    cols["area_um2"] = np.round(cellposefinder.areas(lab, len(rc))[j] * um * um, 1)
                for pc in pos_chs:
                    cols[f"{pc}_signal"] = np.round(sig[pc][j], 2)
                    if pc in loc:
                        cols[f"{pc}_body_vs_surroundings"] = np.round(loc[pc][j], 3)
                    cols[f"{pc}_positive"] = flags[pc][j].astype(np.int8)
                cells_out.append(cols)                          # a section's cells, as columns (cell_rows)
        if "labelled" in stats:
            # each region's tissue labeled in a channel: the channel over a cell body at every pixel, over the
            # dimmest tissue (body_map - the cells' own map where they were scored in it), past the threshold the
            # cells' signals there set (positive calls and labeled area alike), else the pixels' own dip, else
            # the manual one. Pixels part less clearly than cells (the 2 Oct slide's mRuby: a dip of 0.69 of the
            # smaller hump, the cells' 0.46), so the cells' threshold first.
            ref_ch = opts.tissue_channel or opts.cell_channel or todo[0]
            for ch in todo:
                check()
                img, kf_ = full_res(ch)
                mp = maps_used.get(ch) if getattr(opts, "positive_measure", "body") in ("body", "mask") else None
                if mp is None:
                    mp = body_map(img, slide.um_per_px, full_res(ref_ch)[0] if ref_ch in slide.channels else None,
                                  opts.body_um)
                ratio = np.ascontiguousarray(mp[0], np.float32).ravel() / np.float32(mp[1])
                kfr = np.ascontiguousarray(kf_).ravel()
                if ch in thr_used and thr_used[ch][1]:
                    thr_, from_ = thr_used[ch][0], "cells"
                else:
                    counted = np.flatnonzero(kfr[::7] != nkeys) * 7
                    t_, sep_ = (auto_threshold(ratio[counted[::max(1, counted.size // 400_000)]]) if counted.size
                                else (None, False))
                    thr_, from_ = (t_, "pixels") if sep_ else (opts.positive_threshold, "manual")
                chan[ch]["lab"] = np.bincount(kfr, weights=(ratio >= thr_).astype(np.float64), minlength=nkeys + 1)
                chan[ch]["lab_thr"] = (float(thr_), from_)
                del ratio
        px_mm2 = (upx / 1000.0) ** 2
        for ri, rid in enumerate(regions):
            for hi_, h in enumerate(hemis):
                keys = np.array([ri * H + h]) if disjoint else np.array([li * H + h for li in members[rid]])
                npx = int(area_px[keys].sum())
                if npx == 0:
                    continue
                row = {"slide": it.slide_index, "section": it.number, "section_on_slide": s.number,
                       "section_ap_um": round(s.placement.ap_um, 1), "section_dv_um": round(s.placement.dv_um, 1),
                       "section_ml_um": round(s.placement.ml_um, 1), "region_id": rid,
                       "acronym": atlas.acronym(rid), "region": atlas.name_of(rid)}
                if opts.hemispheres:
                    row["hemisphere"] = "left" if h == 1 else "right"
                if opts.area:
                    row["area_mm2"] = npx * px_mm2
                for ch, e in chan.items():
                    cnt = int(e["n"][keys].sum())
                    for stat in stats:
                        if cnt == 0:
                            row[f"{ch}_{stat}"] = ""
                        elif stat == "mean":
                            row[f"{ch}_mean"] = float(e["sum"][keys].sum() / cnt)
                        elif stat == "sum":
                            row[f"{ch}_sum"] = float(e["sum"][keys].sum())
                        elif stat == "labelled":
                            row[f"{ch}_labelled"] = 100.0 * float(e["lab"][keys].sum()) / cnt
                            row[f"{ch}_labelled_threshold"] = round(e["lab_thr"][0], 3)
                            row[f"{ch}_labelled_from"] = e["lab_thr"][1]    # "cells", "pixels" or "manual"
                        elif stat in ("median", "p95"):
                            if disjoint:
                                row[f"{ch}_{stat}"] = float(e["pct"][keys[0], qs.index(stat)])
                            elif "rows_pct" in e:
                                row[f"{ch}_{stat}"] = float(e["rows_pct"][ri * len(hemis) + hi_, qs.index(stat)])
                            else:
                                g_ = e["groups"]
                                vals = np.concatenate([e["grouped"][g_[k]:g_[k + 1]] for k in keys])
                                row[f"{ch}_{stat}"] = float(np.percentile(vals, 50 if stat == "median" else 95))
                if cell_n is not None:
                    k_ = int(cell_n[keys].sum())
                    row["cells"] = k_
                    row["cells_per_mm2"] = k_ / (npx * px_mm2)
                    for name_, cnt_ in pos_n.items():           # positive in each marker, and in all of them
                        p_ = int(cnt_[keys].sum())
                        row[f"cells_pos_{name_}"] = p_
                        row[f"pct_pos_{name_}"] = 100.0 * p_ / k_ if k_ else ""
                        row[f"pos_{name_}_per_mm2"] = p_ / (npx * px_mm2)
                    for pc, (t_, sep_) in thr_used.items():     # the threshold each marker's calls used
                        row[f"pos_{pc}_threshold"] = round(float(t_), 3)
                        row[f"pos_{pc}_separated"] = int(sep_) if opts.positive_auto else ""
                rows.append(row)
        if progress:
            progress(n, len(items))
    return rows


def estimate_spacing(items: list) -> float:
    """The distance between consecutive section numbers along the series' axis, from the placements - the
    median, so one misplaced section does not throw it - or 0 with fewer than two placed sections."""
    placed = sorted((it for it in items if it.section.placement is not None), key=lambda it: it.number)
    if len(placed) < 2:
        return 0.0
    k = normal_axis(placed[0].section.placement.plane)
    d = [abs(b.section.placement.centre[k] - a.section.placement.centre[k]) / max(b.number - a.number, 1)
         for a, b in zip(placed, placed[1:])]
    return float(np.median(d))


def series_totals(rows: list, spacing_um: float = 0.0) -> list:
    """Numbers for each region (and hemisphere) over all the sections measured: their areas summed, the
    region's volume from the spacing between sections (Cavalieri: the sum of areas times the spacing), the
    cells counted in them (and those positive in each marker: their share and density over all), and each
    channel's mean and sum - means weighted by area across the sections (medians and percentiles do not add
    up, so they are left out)."""
    out: dict = {}
    for r in rows:
        key = (r["region_id"], r.get("hemisphere", ""))
        g = out.get(key)
        if g is None:
            g = out[key] = {"region_id": r["region_id"], "acronym": r["acronym"], "region": r["region"]}
            if "hemisphere" in r:
                g["hemisphere"] = r["hemisphere"]
            g["sections"] = 0
            g["_area"] = 0.0
        g["sections"] += 1
        area = float(r.get("area_mm2", 0.0) or 0.0)
        g["_area"] += area
        for k, v in r.items():
            if v == "" or not isinstance(v, (int, float)):
                continue
            if k.endswith("_mean") or k.endswith("_labelled"):  # shares and means: weighted by the area
                g[k] = g.get(k, 0.0) + v * area
                g["_w" + k] = g.get("_w" + k, 0.0) + area
            elif k.endswith("_sum") or k == "cells" or k.startswith("cells_pos_"):
                g[k] = g.get(k, 0) + v
    rows_out = []
    for g in out.values():
        area = g.pop("_area")
        row = {k: v for k, v in g.items() if not k.startswith("_")}
        for k in [k for k in row if k.endswith("_mean") or k.endswith("_labelled")]:
            w = g.get("_w" + k, 0.0)
            row[k] = row[k] / w if w > 0 else ""
        row["area_mm2_summed"] = area
        if spacing_um > 0:
            row["volume_mm3"] = area * spacing_um / 1000.0
        if "cells" in row and area > 0:
            row["cells_per_mm2"] = row["cells"] / area
        for k in [k for k in row if k.startswith("cells_pos_")]:  # the positive cells' share and density, over all
            name_ = k[len("cells_pos_"):]
            row[f"pct_pos_{name_}"] = 100.0 * row[k] / row["cells"] if row.get("cells") else ""
            if area > 0:
                row[f"pos_{name_}_per_mm2"] = row[k] / area
        rows_out.append(row)
    return rows_out


def cell_rows(chunks: list):
    """measure_items' cells_out (each section's cells as columns) a cell at a time, as dicts."""
    for cols in chunks:
        names = list(cols)
        for vals in zip(*(np.asarray(cols[k]).tolist() for k in names)):
            yield dict(zip(names, vals))


def write_cells_csv(chunks: list, path) -> Path:
    """measure_items' cells_out written as one table, a row a cell: from the columns, without a dict a cell (half
    a million cells in a few seconds)."""
    path = Path(path)
    names: list = []
    for cols in chunks:
        for k in cols:
            if k not in names:
                names.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        for cols in chunks:
            n = len(next(iter(cols.values()))) if cols else 0
            w.writerows(zip(*(np.asarray(cols[k]).tolist() if k in cols else [""] * n for k in names)))
    return path


def write_cell_masks(folder, it, lab: np.ndarray) -> Path:
    """A section's cells' masks (Cellpose's label image: 0 no cell, else the cell's number in the section, from
    1 in the order found) as a compressed TIFF at the scan's pixels, its corner the section's box's; named by the
    section's number in the series."""
    import tifffile                                            # noqa: PLC0415
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    um = it.slide.um_per_px
    p = folder / f"section_{it.number:03d}_cell_masks.tif"
    tifffile.imwrite(str(p), lab, compression="zlib", resolution=(1e4 / um, 1e4 / um), resolutionunit="CENTIMETER",
                     description=json.dumps({"um_per_px": um, "section": it.number, "slide": it.slide_index,
                                             "section_on_slide": it.section.number, "box": list(it.section.box)}))
    return p


def write_csv(rows: list, path) -> Path:
    path = Path(path)
    keys: list = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


# ------------------------------------------------------------------------------- saving the session

WHOLE_ROWS_FRACTION = 6          # _FileRows reads whole rows where the run asked for is at least 1/this of a row,
WHOLE_ROWS_BYTES = 64 << 20      # or the rows from the first to the last asked for are at most this many bytes


class _FileRows:
    """A 2-D image file mapped into memory (np.memmap, C order), sliced as the map is - m[a:b:s, c:d:t], every
    slice with a step of 1 or more - but read with plain file reads, which let the other threads run while the
    disk is read: copying out of the map holds Python's lock through every page the disk has to fetch. Each row
    needed is read as the run of columns asked for (one read a row); rows next to each other in larger reads."""
    CHUNK = 8 << 20                                             # bytes a read at most, rows side by side

    def __init__(self, m: np.ndarray):
        self.path, self.offset = m.filename, int(m.offset)
        self.shape, self.dtype = m.shape, m.dtype

    @staticmethod
    def of(m):
        """`m` itself, unless it is a whole 2-D file map that can be read so."""
        if (isinstance(m, np.memmap) and m.ndim == 2 and getattr(m, "filename", None)
                and m.flags.c_contiguous and isinstance(m.base, __import__("mmap").mmap)):
            try:
                return _FileRows(m)
            except Exception:                                   # noqa: BLE001 - the map then
                return m
        return m

    def __getitem__(self, key) -> np.ndarray:
        rs, cs = key
        H, W = self.shape
        r0, r1, rstep = rs.indices(H)
        c0, c1, cstep = cs.indices(W)
        assert rstep > 0 and cstep > 0
        rows = range(r0, max(r0, r1), rstep)
        cols = range(c0, max(c0, c1), cstep)
        out = np.empty((len(rows), len(cols)), self.dtype)
        if not len(rows) or not len(cols):
            return out
        isz = self.dtype.itemsize
        span = cols[-1] - c0 + 1                                # columns read a row (first to last asked for)
        band = (rows[-1] - r0 + 1) * W * isz                    # the file's rows from the first to the last asked for
        with open(self.path, "rb", buffering=0) as f:
            # whole rows, many at a time, where the run asked for is a sixth of a row or more, or the rows from the
            # first to the last are WHOLE_ROWS_BYTES or less (every step-th of them kept): a hard disk reads whole
            # rows - one long read - far faster than a read a row, above all with other threads reading too (12 Dec
            # 2026, a USB disk: a section's box a quarter of the row wide 55-60 MB/s against 37; a bulb half's 651
            # rows of 159 pixels 8-14 s a read a row, the 17 MB of its rows a tenth of a second), and the system
            # keeps the rows read for the sections beside it
            if (rstep == 1 and span * WHOLE_ROWS_FRACTION >= W) or band <= WHOLE_ROWS_BYTES:
                per = max(rstep, (self.CHUNK // (W * isz)) // rstep * rstep)   # whole steps a read
                last = rows[-1]
                done = 0
                for a in range(r0, last + 1, per):
                    b = min(a + per, last + 1)
                    buf = np.empty((b - a, W), self.dtype)
                    f.seek(self.offset + (a * W) * isz)
                    _read_into(f, buf)
                    got = buf[::rstep, c0:c0 + span:cstep]          # a is r0 plus whole steps: rows r0, r0+step...
                    out[done:done + len(got)] = got
                    done += len(got)
            else:
                buf = np.empty(span, self.dtype)
                for i, r in enumerate(rows):
                    f.seek(self.offset + (r * W + c0) * isz)
                    _read_into(f, buf)
                    out[i] = buf[::cstep]
        return out


def _read_into(f, buf: np.ndarray) -> None:
    view = memoryview(buf).cast("B")
    got = 0
    while got < len(view):
        n = f.readinto(view[got:])
        if not n:
            raise OSError(f"the image file ended early ({got} of {len(view)} bytes)")
        got += n


def _write_json(path: Path, obj, writer: Optional[Callable] = None) -> None:
    """`obj` written to `path` as JSON - now, or by writer(path, obj) (the window's: on a thread of its own, so
    that turning a second's JSON into text does not hold the window; obj then a copy nothing else changes)."""
    if writer is None:
        path.write_text(json.dumps(obj, indent=1))
    else:
        writer(path, obj)


def save_registration(path, slide: Slide, sections: list, atlas_name: str, extra: Optional[dict] = None,
                      writer: Optional[Callable] = None) -> Path:
    """Everything needed to reproduce the registration: the images, the view, every section's box, number
    and placement (with its landmarks), the atlas. Also a QuickNII/VisuAlign-compatible file beside it.
    writer: see _write_json."""
    path = Path(path)
    doc = {"fathomscan_atlas_registration": 1, "atlas": atlas_name, "images": dict(slide.paths),
           "um_per_px": slide.um_per_px, "turn": slide.turn,
           "finder": FINDER_VERSION,                           # extra's, for sections kept from an older one
           "sections": [s.to_dict() for s in sections], **(extra or {})}
    if getattr(slide, "unmix", None):
        doc["unmix"] = json.loads(json.dumps(slide.unmix))     # a copy
    _write_json(path, doc, writer)
    try:
        slices = []
        for s in sections:
            if not s.enabled or s.placement is None:
                continue
            r0, c0, r1, c1 = section_view(slide, s)[1].box             # the frame, for a section in pieces
            w, h = (c1 - c0), (r1 - r0)
            slices.append({"filename": f"section_s{s.number:03d}.png", "nr": s.number, "width": w, "height": h,
                           "anchoring": placement_to_quicknii(s.placement, w, h, slide.um_per_px)})
        quint = {"name": path.stem, "target": "ABA_Mouse_CCFv3_2017_25um.cutlas", "aligner": "FathomScan",
                 "slices": slices}
        _write_json(path.with_name(path.stem + "_quicknii.json"), quint, writer)
    except Exception as exc:                                    # noqa: BLE001
        log.warning("could not write the QuickNII file: %s", exc)
    return path


def load_registration(path) -> tuple:
    """(slide, sections, atlas name, the whole document) from save_registration's file. Images that are no
    longer where the file says are looked for beside it (the folder was moved or copied)."""
    path = Path(path)
    doc = json.loads(path.read_text())
    images = {}
    for ch, p in doc["images"].items():
        q = Path(p)
        if not q.exists() and (path.parent / q.name).exists():
            q = path.parent / q.name
        images[ch] = q
    slide = Slide(images, doc.get("um_per_px"), doc.get("turn", 0))
    # The bleed-through rule: the one kept beside the images (bleedthrough.json - set in the scan window, the
    # image window or here), else the one this registration kept (before 13 Nov 2026)
    kept = _unmix.read(Path(next(iter(images.values()))).parent) if images else None
    slide.set_unmix(kept if kept is not None else doc.get("unmix"))
    sections = [Section.from_dict(d) for d in doc["sections"]]
    return slide, sections, current_atlas(doc.get("atlas", DEFAULT_ATLAS)), doc


def export_label_maps(folder, slide: Slide, sections: list, atlas: Atlas, um_per_px: float = 5.0) -> list:
    """export_label_maps_items() for one slide's sections."""
    return export_label_maps_items(folder, slide_items(slide, sections), atlas, um_per_px)


def export_label_maps_items(folder, items: list, atlas: Atlas, um_per_px: float = 5.0) -> list:
    """A 32-bit label TIFF (structure ids) per placed section, at `um_per_px`, with its pixel size; named by
    the section's number in the series."""
    import tifffile                                            # noqa: PLC0415
    folder = Path(folder)
    written = []
    for it in items:
        s = it.section
        if not s.enabled or s.placement is None:
            continue
        labels, hemi, upx = section_labels(it.slide, s, atlas, um_per_px)
        p = folder / f"section_{it.number:03d}_labels.tif"
        tifffile.imwrite(str(p), labels.astype(np.uint32), resolution=(1e4 / upx, 1e4 / upx),
                         resolutionunit="CENTIMETER",
                         description=json.dumps({"atlas": atlas.name, "um_per_px": upx, "section": it.number,
                                                 "slide": it.slide_index, "section_on_slide": s.number,
                                                 "box": list(s.box)}))
        written.append(p)
    return written


# ------------------------------------------------------------------------------ a series of slides

SERIES_FILE = "atlas_series.json"


@dataclass
class SlideEntry:
    """One slide of a series: the folder its stitched images are in, the images, and its sections."""
    folder: Path
    slide: Slide
    sections: list = field(default_factory=list)
    finder: int = FINDER_VERSION                                # what its sections were found with

    @property
    def name(self) -> str:
        return f"{self.folder.parent.name}/{self.folder.name}"


def series_items(entries: list, enabled_only: bool = True) -> list:
    """Every section of a series of slides as items, numbered on from slide to slide (a left-out section
    keeps its number, so the spacing between the others stays right)."""
    items, offset = [], 0
    for k, e in enumerate(entries, 1):
        for sec in e.sections:
            if sec.enabled or not enabled_only:
                items.append(Item(*section_view(e.slide, sec), offset + sec.number, k))
        offset += len(e.sections)
    return items


def save_series(path, folders: list, settings: Optional[dict] = None, items: Optional[list] = None,
                writer: Optional[Callable] = None) -> Path:
    """The slides of a series, in order, and its settings; each slide's own registration stays beside its
    images. With `items`, also the whole series' placements for QuickNII/VisuAlign beside it."""
    path = Path(path)
    slides = []
    for f in folders:
        d = {"folder": str(Path(f).resolve())}
        try:
            d["relative"] = os.path.relpath(Path(f).resolve(), path.parent.resolve())
        except ValueError:                                      # another drive
            pass
        slides.append(d)
    doc = {"fathomscan_atlas_series": 1, "slides": slides, **(settings or {})}
    _write_json(path, doc, writer)
    if items:
        try:
            slices = []
            for it in items:
                sec = it.section
                if not sec.enabled or sec.placement is None:
                    continue
                r0, c0, r1, c1 = sec.box
                w, h = (c1 - c0), (r1 - r0)
                slices.append({"filename": f"slide{it.slide_index}_section_s{it.number:03d}.png", "nr": it.number,
                               "width": w, "height": h,
                               "anchoring": placement_to_quicknii(sec.placement, w, h, it.slide.um_per_px)})
            quint = {"name": path.stem, "target": "ABA_Mouse_CCFv3_2017_25um.cutlas", "aligner": "FathomScan",
                     "slices": slices}
            _write_json(path.with_name(path.stem + "_quicknii.json"), quint, writer)
        except Exception as exc:                                # noqa: BLE001
            log.warning("could not write the series' QuickNII file: %s", exc)
    return path


def load_series(path) -> tuple:
    """(the slides' folders in order, the settings) from save_series's file. A folder no longer where the
    file says is looked for where it sat relative to the file (the lot was moved together)."""
    path = Path(path)
    doc = json.loads(path.read_text())
    folders = []
    for d in doc["slides"]:
        f = Path(d["folder"])
        if not f.exists() and d.get("relative"):
            g = (path.parent / d["relative"]).resolve()
            if g.exists():
                f = g
        folders.append(f)
    return folders, {k: v for k, v in doc.items() if k not in ("slides", "fathomscan_atlas_series")}


# ------------------------------------------------------------------------------ the brain in 3-D

REBUILD_FALLBACK_UM = (25.0, 30.0, 40.0, 50.0, 80.0, 100.0)    # grids tried when memory is short for the one asked
REBUILD_WARP_UM = 80.0            # reconstruct: a landmark-bent section's inverse warp on a grid this fine (between, linear;
                                  # 40 um: 14 s for run E snapped, 80: 3 s, 0.4 % of voxels then off by >10 %, 2026-10-18)
_REBUILD_WARPS: dict = {}          # (placement signature, half size, grid) -> rebuild_warp's grid
_REBUILD_WARPS_LOCK = threading.Lock()
REBUILD_WARPS_KEPT = 192           # grids kept at most (a section's: ~0.5 MB)
# The grids are kept in the slide's DEPTH_CACHE folder too, by this and the placement: worked out afresh each time a
# series was opened again, they were 3.4 s of a 65-section rebuild's 4.1 (29 Oct 2026). Raise it whenever
# Placement.unwarp_grid would give other values.
REBUILD_WARP_VERSION = 1


def rebuild_warp(it: Item) -> Optional[tuple]:
    """Where on a landmark-bent section the 3-D rebuild reads each of its plane points: Placement.unwarp_grid over
    its box and a margin, every REBUILD_WARP_UM - (x0, y0, step, qx, qy); None without landmarks. Kept by the
    placement as it is, so that one worked out ahead (as the snap's sections come back: snap_all's `then`) is not
    worked out again (2026-10-20: run E's 47, 1.4 s of the rebuild's 3.7)."""
    pl = it.section.placement
    if pl is None or not pl.landmarks:
        return None
    r0, c0, r1, c1 = it.section.box
    um = it.slide.um_per_px
    hx, hy = (c1 - c0) * um / 2.0, (r1 - r0) * um / 2.0
    st_ = REBUILD_WARP_UM
    key = (pl.signature(), hx, hy, st_)
    with _REBUILD_WARPS_LOCK:
        got = _REBUILD_WARPS.get(key)
    if got is not None:
        return got
    f = _rebuild_warp_file(it, key)
    if f is not None and f.exists():
        try:
            with np.load(f) as z:
                got = (float(z["x0"]), float(z["y0"]), st_, z["qx"], z["qy"])
        except Exception as exc:                                # noqa: BLE001 - worked out again
            log.debug("atlas: a kept rebuild warp could not be read (%s): %s", f.name, exc)
            got = None
    if got is None:
        gx = np.arange(-1.15 * hx, 1.15 * hx + st_, st_)
        gy = np.arange(-1.15 * hy, 1.15 * hy + st_, st_)
        q = pl.unwarp_grid(gx, gy, (hx, hy), st_)
        got = (gx[0], gy[0], st_, q[..., 0], q[..., 1])
        if f is not None:
            try:
                f.parent.mkdir(exist_ok=True)
                tmp = f.with_name(f"{f.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
                np.savez(tmp, x0=np.float64(got[0]), y0=np.float64(got[1]), qx=got[3], qy=got[4])
                os.replace(tmp, f)
            except OSError as exc:
                log.debug("atlas: a rebuild warp not kept on disk: %s", exc)
    with _REBUILD_WARPS_LOCK:
        if len(_REBUILD_WARPS) >= REBUILD_WARPS_KEPT:
            _REBUILD_WARPS.clear()
        _REBUILD_WARPS[key] = got
    return got


def _rebuild_warp_file(it: Item, key: tuple) -> Optional[Path]:
    """Where rebuild_warp keeps a section's grid: its slide's DEPTH_CACHE, by the placement (key) and
    REBUILD_WARP_VERSION; None for a slide without files."""
    import hashlib                                              # noqa: PLC0415
    base = getattr(it.slide, "source", it.slide)
    try:
        folder = Path(next(iter(base.paths.values()))).parent / DEPTH_CACHE
    except (AttributeError, StopIteration):
        return None
    what = repr((key, REBUILD_WARP_VERSION)).encode()
    return folder / f"warp_{hashlib.sha1(what).hexdigest()[:20]}.npz"


@dataclass
class Volume:
    """A series' sections set back into the atlas's space: a uint16 volume per channel, on a grid of
    `voxel_um` cubes along the atlas's own axes (anterior-posterior, dorsal-ventral, left-right; voxel
    (0, 0, 0) has its corner at `origin_um`), 0 where no section reaches. `source` holds for each voxel the
    index into `items` of the section it was filled from, -1 where none."""
    channels: dict
    origin_um: np.ndarray
    voxel_um: float
    source: np.ndarray
    items: list = field(default_factory=list)
    plane: str = "coronal"
    fill: str = "nearest"
    spacing_um: float = 0.0

    @property
    def shape(self) -> tuple:
        return tuple(self.source.shape)

    def centres(self, axis: int) -> np.ndarray:
        """The atlas coordinates (um) of the voxel centers along one axis."""
        return self.origin_um[axis] + (np.arange(self.shape[axis]) + 0.5) * self.voxel_um

    def index_of(self, pt_um) -> tuple:
        """The voxel holding an atlas point (perhaps outside the volume)."""
        return tuple(int(math.floor((float(pt_um[a]) - self.origin_um[a]) / self.voxel_um)) for a in range(3))

    def clamp(self, idx) -> tuple:
        return tuple(int(min(max(i, 0), n - 1)) for i, n in zip(idx, self.shape))

    def centre_of(self, idx) -> np.ndarray:
        return self.origin_um + (np.asarray(idx, float) + 0.5) * self.voxel_um

    def labels_slice(self, atlas: Atlas, axis: int, index: int) -> np.ndarray:
        """The atlas's labels at the voxel centers of one slice of the volume."""
        other = [a for a in range(3) if a != axis]
        coords = {axis: [self.origin_um[axis] + (index + 0.5) * self.voxel_um],
                  other[0]: self.centres(other[0]), other[1]: self.centres(other[1])}
        return _axis_labels(atlas, coords, axis, other[0], other[1])


def _block_mean(img: np.ndarray, f: int) -> np.ndarray:
    """An image shrunk f times by averaging f x f blocks (the last partial blocks too)."""
    if f <= 1:
        return np.asarray(img, np.float32)
    h, w = img.shape
    hh, ww = -(-h // f) * f, -(-w // f) * f
    pad = np.pad(np.asarray(img, np.float32), ((0, hh - h), (0, ww - w)), mode="edge")
    return pad.reshape(hh // f, f, ww // f, f).mean(axis=(1, 3))


EVEN_REACH = 3                    # sections either side a section's brightness is evened out against


def _even_brightness(geo: list, order: np.ndarray, channels: Sequence[str], reach: int = EVEN_REACH) -> None:
    """Scale each section's shrunk images (geo[i]["img"]) so that its median over its tissue matches the median of
    those of the sections up to `reach` places either side of it along the series (`order`, by position): jumps
    from one section to the next go, the series' slow changes (one end of the brain brighter) stay. Gains are
    kept within 0.5-2."""
    for ch in channels:
        med = np.array([float(np.median(g["img"][ch][g["tissue"][:g["img"][ch].shape[0], :g["img"][ch].shape[1]]]))
                        if g["tissue"].any() else np.nan for g in geo])
        seq = med[order]
        for k, i in enumerate(order):
            ref = np.nanmedian(seq[max(0, k - reach):k + reach + 1])
            gain = ref / seq[k] if np.isfinite(seq[k]) and seq[k] > 0 and np.isfinite(ref) else 1.0
            geo[i]["img"][ch] = (geo[i]["img"][ch] * float(np.clip(gain, 0.5, 2.0))).astype(np.float32)


BEYOND_ATLAS_UM = 3000.0          # reconstruct: how far past the atlas's box the rebuilt brain may reach


def reconstruct(items: list, atlas: Atlas, channels: Sequence[str], voxel_um: float = 20.0,
                fill: str = "nearest", spacing_um: float = 0.0, tissue_channel: Optional[str] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                cancelled: Optional[Callable[[], bool]] = None, even: bool = False,
                whole_atlas: bool = False) -> Volume:
    """Set a series' placed sections back into the atlas's space.

    Each voxel is filled from the section nearest to it - measured along that section's own normal, so
    tilted sections are followed - with the value at the point of the section it projects onto (where the
    section has tissue). "nearest": every section fills the space up to halfway to its neighbors.
    "linear": between two sections, their two values are blended by distance (smoother, but made up
    between the sections). Either way a section reaches no further than half the spacing beyond the ends
    of the series, and a gap of more than two spacings (sections lost) is left partly empty.
    `spacing_um` 0 takes the spacing from the placements. `even`: each section's brightness evened out against
    its neighbors along the series (_even_brightness) - stains and exposures differ from section to section,
    which the sagittal and horizontal views show as stripes. `whole_atlas`: the box the atlas's whole brain, not
    only where the sections reach - its regions drawn all round them (17 Dec 2026, user: one section's brain was a
    slab, its sagittal and horizontal views the atlas only within it); the grid coarser if memory is short."""
    use = [it for it in items if it.section.enabled and it.section.placement is not None]
    if not use:
        raise ValueError("no placed sections to rebuild the brain from")
    plane = use[0].section.placement.plane
    k = normal_axis(plane)
    other = [a for a in range(3) if a != k]
    v = float(voxel_um)
    spacing = spacing_um or estimate_spacing(use) or 4 * v
    # How far each section may reach either way along its normal. Between sections the nearest one wins,
    # so neighbors meet halfway whatever their tilts; the limits only stop a section filling past the
    # ends of the series (half a spacing) or across a hole of lost sections (one spacing each way; two
    # for blending, so that a voxel between two neighbors always sees both).
    centres = np.array([it.section.placement.centre for it in use])
    n_ref = np.mean([it.section.placement.normal() for it in use], axis=0)
    order = np.argsort(centres @ (n_ref / np.linalg.norm(n_ref)))
    first, last = order[0], order[-1]
    near_b, near_a = np.full(len(use), spacing), np.full(len(use), spacing)
    full_b, full_a = np.full(len(use), 2 * spacing), np.full(len(use), 2 * spacing)
    near_b[first], near_a[last] = 0.5 * spacing, 0.5 * spacing
    full_b[first], full_a[last] = 0.0, 0.0
    reach_b, reach_a = np.maximum(near_b, full_b), np.maximum(near_a, full_a)
    if fill != "linear":
        reach_b, reach_a = near_b, near_a
    geo = []
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for i, it in enumerate(use):
        pl = it.section.placement
        U, V = pl.vectors()
        du, dw = pl.dual()
        n = pl.normal()
        r0, c0, r1, c1 = it.section.box
        um = it.slide.um_per_px
        hx, hy = (c1 - c0) * um / 2.0, (r1 - r0) * um / 2.0
        corners = np.array([pl.centre + sx * hx * U + sy * hy * V for sx in (-1, 1) for sy in (-1, 1)])
        reach = np.vstack([corners - reach_b[i] * n, corners + reach_a[i] * n])
        lo, hi = np.minimum(lo, reach.min(0)), np.maximum(hi, reach.max(0))
        geo.append({"C": pl.centre, "n": n, "u": du, "w": dw, "hx": hx, "hy": hy,
                    "kmin": reach[:, k].min(), "kmax": reach[:, k].max()})
    # Along the series, past the atlas's box too, up to BEYOND_ATLAS_UM: the atlas's labeled brain begins at the
    # olfactory bulb's middle (Franklin-Paxinos plates: ~1 mm into the box), and a series' bulb tips lie in front
    # of it - they were left out of the rebuilt brain (2026-10-13). There they have no regions (_grid_labels
    # gives 0). Across, the box as before: the sections' boxes reach past it with glass only.
    lo, hi = np.maximum(lo, 0.0), np.minimum(hi, atlas.extent_um)
    lo[k] = max(min(g["kmin"] for g in geo), -BEYOND_ATLAS_UM)
    hi[k] = min(max(g["kmax"] for g in geo), atlas.extent_um[k] + BEYOND_ATLAS_UM)
    if whole_atlas:
        lo, hi = np.minimum(lo, 0.0), np.maximum(hi, np.asarray(atlas.extent_um, float))
    def size(v_):
        o_ = np.floor(lo / v_) * v_
        sh_ = tuple(int(x) for x in np.maximum(1, np.ceil((hi - o_) / v_)))
        return o_, sh_, int(np.prod(sh_)) * (2 * len(channels) + 2)
    origin, shape, need = size(v)
    _release_items(use)                                       # the series' pages read so far count as free
    free = available_memory()
    if free is not None and need > 0.6 * free and _FIT_POOL is not None:
        # the atlas fit's worker processes, idle once the sections are placed, hold ~0.7 GB each: let them go (they
        # start again when the next placement needs them) - an 89-section series on the 12-GB mini PC needed 1.1 GB
        # with 1.3 GB free (19 Oct 2026)
        release_fit_pool()
        free = available_memory()
    if free is not None and need > 0.6 * free:
        # still short: the next coarser grid that fits, rather than no brain at all
        want = v
        for v2 in REBUILD_FALLBACK_UM:
            if v2 <= v:
                continue
            o2, sh2, n2 = size(v2)
            if n2 <= 0.6 * free:
                log.warning("atlas: the volume needs %.1f GB at %g um and %.1f GB are free - rebuilt at %g um",
                            need / 1e9, want, free / 1e9, v2)
                v, origin, shape, need = v2, o2, sh2, n2
                break
        else:
            raise MemoryError(f"the volume needs {need / 1e9:.1f} GB at {v:g} um, and {free / 1e9:.1f} GB are free: "
                              f"choose larger voxels")
    total = len(use) * (len(channels) + 1) + shape[k]
    done = 0
    tissue_channel = tissue_channel or channels[0]
    # each section shrunk to about the voxel size (averaged, so fine detail is not aliased), and its tissue -
    # several sections at once: reading and averaging a slide's pixels lets other threads run meanwhile
    chans = list(channels) + ([tissue_channel] if tissue_channel not in channels else [])
    counter, count_lock = [0], threading.Lock()

    def shrink(i):
        it = use[i]
        sec, slide = it.section, it.slide
        f = max(1, int(round(v / slide.um_per_px)))
        g = geo[i]
        g["upx"] = slide.um_per_px * f
        r0, c0, r1, c1 = sec.box
        imgs = {}
        for ch in chans:
            if cancelled and cancelled():
                raise Cancelled("cancelled")
            imgs[ch] = _section_mean(slide, sec, ch, f)             # kept: prepared during the scan
            with count_lock:
                counter[0] += 1
                n_done = counter[0]
            if progress:
                progress(n_done, total)
        g["img"] = imgs
        t = tissue_mask(imgs[tissue_channel], g["upx"])
        g["tissue"] = t if t is not None else np.zeros(imgs[tissue_channel].shape, bool)
        uw = rebuild_warp(it)                                  # where on the section each plane point is drawn
        if uw is not None:
            g["unwarp"] = uw
    from concurrent.futures import ThreadPoolExecutor         # noqa: PLC0415
    with ThreadPoolExecutor(max(1, min(4, len(use))), thread_name_prefix="rebuild") as pool:
        list(pool.map(shrink, range(len(use))))
    _release_items(use)
    if even:
        _even_brightness(geo, order, channels)
    done = counter[0]
    data = {ch: np.zeros(shape, np.uint16) for ch in channels}
    source = np.full(shape, -1, np.int16)
    ca = origin[other[0]] + (np.arange(shape[other[0]]) + 0.5) * v
    cb = origin[other[1]] + (np.arange(shape[other[1]]) + 0.5) * v

    def affine(vec, C, z):
        """vec . (X - C) over the slice's voxel centers X (at coordinate z along the series' axis)."""
        return (vec[k] * (z - C[k]) + vec[other[0]] * (ca - C[other[0]])[:, None]
                + vec[other[1]] * (cb - C[other[1]])[None, :])

    def sample(i, x, y, mask):
        """Channel values (and whether there is tissue) where section i shows plane points x, y."""
        g = geo[i]
        xs, ys = x[mask], y[mask]
        if "unwarp" in g:
            x0, y0, step, qx, qy = g["unwarp"]
            ix, iy = (xs - x0) / step, (ys - y0) / step
            xs = ndimage.map_coordinates(qx, [iy, ix], order=1, mode="nearest")
            ys = ndimage.map_coordinates(qy, [iy, ix], order=1, mode="nearest")
        col = (xs + g["hx"]) / g["upx"] - 0.5
        row = (ys + g["hy"]) / g["upx"] - 0.5
        t = g["tissue"]
        ok = t[np.clip(np.rint(row).astype(int), 0, t.shape[0] - 1), np.clip(np.rint(col).astype(int), 0, t.shape[1] - 1)]
        return {ch: ndimage.map_coordinates(g["img"][ch], [row, col], order=1, mode="nearest") for ch in channels}, ok

    kern = _kernels()
    if kern is not None:
        # The sections' pictures one after another in flat buffers, their geometry in arrays, and every slice
        # drawn by the compiled loop - several at once, each into its own part of the volume.
        n_sec = len(use)
        shapes = [geo[i]["img"][channels[0]].shape for i in range(n_sec)]
        img_off = np.concatenate([[0], np.cumsum([h_ * w_ for h_, w_ in shapes])]).astype(np.int64)
        imgs = np.zeros((len(channels), int(img_off[-1])), np.float32)
        tis = np.zeros(int(img_off[-1]), np.uint8)
        for i in range(n_sec):
            a_, b_ = img_off[i], img_off[i + 1]
            for c_, ch in enumerate(channels):
                imgs[c_, a_:b_] = geo[i]["img"][ch].ravel()
            tis[a_:b_] = geo[i]["tissue"].ravel()
        uw = [geo[i].get("unwarp") for i in range(n_sec)]
        uw_shapes = [q[3].shape if q is not None else (1, 1) for q in uw]
        uw_off = np.concatenate([[0], np.cumsum([h_ * w_ for h_, w_ in uw_shapes])]).astype(np.int64)
        uw_qx, uw_qy = np.zeros(int(uw_off[-1])), np.zeros(int(uw_off[-1]))
        for i, q in enumerate(uw):
            if q is not None:
                uw_qx[uw_off[i]:uw_off[i + 1]] = np.asarray(q[3], float).ravel()
                uw_qy[uw_off[i]:uw_off[i + 1]] = np.asarray(q[4], float).ravel()

        def col(key):
            return np.array([float(geo[i][key]) for i in range(n_sec)])
        geom = dict(C=np.array([geo[i]["C"] for i in range(n_sec)], float),
                    N=np.array([geo[i]["n"] for i in range(n_sec)], float),
                    U=np.array([geo[i]["u"] for i in range(n_sec)], float),
                    W=np.array([geo[i]["w"] for i in range(n_sec)], float))
        hx, hy, upx_ = col("hx"), col("hy"), col("upx")
        has_uw = np.array([q is not None for q in uw])
        uw_x0 = np.array([q[0] if q is not None else 0.0 for q in uw])
        uw_y0 = np.array([q[1] if q is not None else 0.0 for q in uw])
        uw_step = np.array([q[2] if q is not None else 1.0 for q in uw])
        uw_h = np.array([sh[0] for sh in uw_shapes], np.int64)
        uw_w = np.array([sh[1] for sh in uw_shapes], np.int64)
        img_h = np.array([sh[0] for sh in shapes], np.int64)
        img_w = np.array([sh[1] for sh in shapes], np.int64)
        kmin, kmax = col("kmin"), col("kmax")
        nb_, na_, fb_, fa_ = (np.asarray(x_, float) for x_ in (near_b, near_a, full_b, full_a))

        cp = _gpu()
        if cp is not None:                      # every voxel at once on the GPU: the same loop, the same values
            try:
                from . import _atlas_cuda                        # noqa: PLC0415
                zs = np.array([origin[k] + (t_ + 0.5) * v for t_ in range(shape[k])], float)
                for t0, d_, s_ in _atlas_cuda.rebuild_volume(
                        cp, zs, k, other[0], other[1], ca, cb, geom["C"], geom["N"], geom["U"], geom["W"], hx, hy,
                        upx_, nb_, na_, fb_, fa_, kmin, kmax, imgs, img_off, img_h, img_w, tis, has_uw, uw_x0, uw_y0,
                        uw_step, uw_off, uw_h, uw_w, uw_qx, uw_qy, fill == "linear"):
                    if cancelled and cancelled():
                        raise Cancelled("cancelled")
                    sl = [slice(None)] * 3
                    sl[k] = slice(t0, t0 + s_.shape[0])
                    for c_, ch in enumerate(channels):
                        data[ch][tuple(sl)] = np.moveaxis(d_[c_], 0, k)
                    source[tuple(sl)] = np.moveaxis(s_, 0, k)
                    if progress:
                        progress(min(total, counter[0] + t0 + s_.shape[0]), total)
                if progress:
                    progress(total, total)
                return Volume(data, origin, v, source, use, plane, fill, spacing)
            except Cancelled:
                raise
            except Exception:                                    # noqa: BLE001 - the card, not the work: the CPU's loop
                log.warning("atlas: the brain could not be rebuilt on the GPU; rebuilding on the CPU", exc_info=True)
                for ch in channels:
                    data[ch][...] = 0
                source[...] = -1

        def one_slice(t_):
            if cancelled and cancelled():
                raise Cancelled("cancelled")
            z = origin[k] + (t_ + 0.5) * v
            cand = np.flatnonzero((kmin <= z) & (z <= kmax)).astype(np.int64)
            if cand.size:
                part = np.zeros((len(channels), len(ca), len(cb)), np.uint16)
                srcp = np.full((len(ca), len(cb)), -1, np.int16)
                kern.rebuild_slice(float(z), k, other[0], other[1], ca, cb, cand, geom["C"], geom["N"], geom["U"],
                                   geom["W"], hx, hy, upx_, nb_, na_, fb_, fa_, imgs, img_off, img_h, img_w, tis,
                                   has_uw, uw_x0, uw_y0, uw_step, uw_off, uw_h, uw_w, uw_qx, uw_qy,
                                   fill == "linear", part, srcp)
                sl = [slice(None)] * 3
                sl[k] = t_
                for c_, ch in enumerate(channels):
                    data[ch][tuple(sl)] = part[c_]
                source[tuple(sl)] = srcp
            with count_lock:
                counter[0] += 1
                n_done = counter[0]
            if progress and t_ % 4 == 0:
                progress(n_done, total)
        from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
        with ThreadPoolExecutor(max(1, min(6, (os.cpu_count() or 2) // 2)), thread_name_prefix="rebuild") as pool:
            list(pool.map(one_slice, range(shape[k])))
        if progress:
            progress(total, total)
        return Volume(data, origin, v, source, use, plane, fill, spacing)

    for t_ in range(shape[k]):
        if cancelled and cancelled():
            raise Cancelled("cancelled")
        z = origin[k] + (t_ + 0.5) * v
        cand = [i for i, g in enumerate(geo) if g["kmin"] <= z <= g["kmax"]]
        done += 1
        if progress and t_ % 4 == 0:
            progress(done, total)
        if not cand:
            continue
        sl = [slice(None)] * 3
        sl[k] = t_
        sl = tuple(sl)
        shp = (len(ca), len(cb))
        best = np.full(shp, -1, np.int32)
        best_d = np.full(shp, np.inf)
        behind, behind_d = np.full(shp, -1, np.int32), np.full(shp, -np.inf)
        ahead, ahead_d = np.full(shp, -1, np.int32), np.full(shp, np.inf)
        geom = {}
        for i in cand:
            g = geo[i]
            d = affine(g["n"], g["C"], z)
            x, y = affine(g["u"], g["C"], z), affine(g["w"], g["C"], z)
            inside = (np.abs(x) <= g["hx"]) & (np.abs(y) <= g["hy"])
            geom[i] = (d, x, y)
            ok = inside & (d >= -near_b[i]) & (d <= near_a[i]) & (np.abs(d) < best_d)
            best[ok], best_d[ok] = i, np.abs(d)[ok]
            if fill == "linear":
                ok = inside & (d <= 0) & (d >= -full_b[i]) & (d > behind_d)
                behind[ok], behind_d[ok] = i, d[ok]
                ok = inside & (d >= 0) & (d <= full_a[i]) & (d < ahead_d)
                ahead[ok], ahead_d[ok] = i, d[ok]
        out = {ch: np.zeros(shp, np.float32) for ch in channels}
        src = np.full(shp, -1, np.int16)
        both = (behind >= 0) & (ahead >= 0) & (behind != ahead) if fill == "linear" else np.zeros(shp, bool)
        for i in cand:                                          # nearest section, where no blend applies
            m = (best == i) & ~both
            if not m.any():
                continue
            d, x, y = geom[i]
            vals, ok = sample(i, x, y, m)
            idx = np.nonzero(m)
            keep = (idx[0][ok], idx[1][ok])
            for ch in channels:
                out[ch][keep] = vals[ch][ok]
            src[keep] = i
        if both.any():                                          # two sections either side, by distance
            acc = {ch: np.zeros(shp, np.float32) for ch in channels}
            wsum = np.zeros(shp, np.float32)
            for side, far in ((behind, ahead_d), (ahead, behind_d)):
                for i in cand:
                    m = both & (side == i)
                    if not m.any():
                        continue
                    d, x, y = geom[i]
                    vals, ok = sample(i, x, y, m)
                    idx = np.nonzero(m)
                    # each side weighs by the other side's distance: the nearer section counts for more
                    w = np.abs(far[idx]).astype(np.float32) * ok
                    for ch in channels:
                        acc[ch][idx] += w * vals[ch]
                    wsum[idx] += w
            sel = both & (wsum > 0)
            for ch in channels:
                out[ch][sel] = acc[ch][sel] / wsum[sel]
            src[sel] = np.where(np.abs(behind_d) <= np.abs(ahead_d), behind, ahead)[sel]
        for ch in channels:
            data[ch][sl] = np.clip(np.rint(out[ch]), 0, 65535).astype(np.uint16)
        source[sl] = src
    if progress:
        progress(total, total)
    return Volume(data, origin, v, source, use, plane, fill, spacing)


def _napari_colormap(rgb) -> str:
    named = {(0, 255, 255): "cyan", (0, 255, 0): "green", (255, 0, 0): "red", (255, 0, 255): "magenta",
             (255, 255, 0): "yellow", (0, 0, 255): "blue"}
    return named.get(tuple(int(c) for c in rgb), "gray")


_NAPARI_SCRIPT = r'''"""Open this FathomScan brain reconstruction in napari:  python open_in_napari.py"""
import json
from pathlib import Path

import napari
import tifffile

HERE = Path(__file__).resolve().parent
meta = json.loads((HERE / "volume.json").read_text())
scale = [meta["voxel_um"]] * 3
translate = meta["origin_um"]
viewer = napari.Viewer(title="FathomScan - " + meta.get("name", "brain"))
for ch in meta["channels"]:
    viewer.add_image(tifffile.imread(str(HERE / ch["file"])), name=ch["name"], colormap=ch["colormap"],
                     blending="additive", scale=scale, translate=translate, contrast_limits=ch["contrast_limits"])
if meta.get("labels"):
    layer = viewer.add_labels(tifffile.imread(str(HERE / meta["labels"])), name="atlas", scale=scale,
                              translate=translate, opacity=0.3, visible=False)
    try:                                       # the atlas's own colors, where this napari can take them
        from napari.utils.colormaps import DirectLabelColormap
        colors = {int(k): [c / 255 for c in v] + [1.0] for k, v in meta.get("label_colours", {}).items()}
        colors[None] = [0.0, 0.0, 0.0, 0.0]
        layer.colormap = DirectLabelColormap(color_dict=colors)
    except Exception:
        pass
viewer.dims.ndisplay = 3
napari.run()
'''


def export_volume(volume: Volume, folder, atlas: Optional[Atlas] = None, colours: Optional[dict] = None,
                  name: str = "brain", labels: bool = True,
                  progress: Optional[Callable[[int, int], None]] = None) -> list:
    """Write a rebuilt brain for Fiji, napari or brainrender: a 16-bit TIFF stack per channel (ImageJ's
    hyperstack format: slices from front to back, the voxel size in micrometers), the atlas's labels on the
    same grid, volume.json (where the grid sits in the atlas, what was used), and open_in_napari.py."""
    import tifffile                                            # noqa: PLC0415
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    v = volume.voxel_um
    files, meta_ch = [], []
    for i, (ch, data) in enumerate(volume.channels.items()):
        path = folder / f"{name}_ch{ch}.tif"
        tifffile.imwrite(str(path), data, imagej=True, resolution=(1.0 / v, 1.0 / v),
                         metadata={"spacing": v, "unit": "um", "axes": "ZYX"})
        files.append(path)
        pos = data[data > 0]
        lim = [float(x) for x in np.percentile(pos, [1, 99.8])] if pos.size else [0.0, 1.0]
        meta_ch.append({"name": ch, "file": path.name, "contrast_limits": lim,
                        "colormap": _napari_colormap((colours or {}).get(ch, (255, 255, 255)))})
    meta = {"name": name, "voxel_um": v, "origin_um": [float(x) for x in volume.origin_um],
            "shape": list(volume.shape), "axes": ["anterior-posterior", "dorsal-ventral", "left-right"],
            "frame": "BrainGlobe asr (CCFv3), micrometers", "fill": volume.fill, "plane": volume.plane,
            "spacing_um": volume.spacing_um, "channels": meta_ch,
            "sections": [{"slide": it.slide_index, "number": it.number, "images": it.slide.paths}
                         for it in volume.items]}
    if atlas is not None and labels:
        ids = np.array(list(atlas.structures), np.int64)
        dtype = np.uint16 if ids.size and ids.max() < 65536 else np.uint32
        lab = np.zeros(volume.shape, dtype)
        n0, c1, c2 = volume.shape[0], volume.centres(1), volume.centres(2)
        for t in range(0, n0, 16):                              # 16 slices at a time, read off the atlas
            t1 = min(n0, t + 16)
            lab[t:t1] = _grid_labels(atlas, {0: volume.origin_um[0] + (np.arange(t, t1) + 0.5) * volume.voxel_um,
                                             1: c1, 2: c2})
            if progress:
                progress(t, n0)
        path = folder / f"{name}_atlas_labels.tif"
        if dtype == np.uint16:
            tifffile.imwrite(str(path), lab, imagej=True, resolution=(1.0 / v, 1.0 / v),
                             metadata={"spacing": v, "unit": "um", "axes": "ZYX"})
        else:
            tifffile.imwrite(str(path), lab, resolution=(1.0 / v, 1.0 / v))
        files.append(path)
        present = np.flatnonzero(np.bincount(lab.ravel(), minlength=1)) if dtype == np.uint16 else np.unique(lab)
        meta["atlas"] = atlas.name
        meta["labels"] = path.name
        meta["label_colours"] = {str(int(i)): list(atlas.colour(int(i))) for i in present if i}
        meta["label_names"] = {str(int(i)): f"{atlas.acronym(int(i))} - {atlas.name_of(int(i))}" for i in present if i}
    (folder / "volume.json").write_text(json.dumps(meta, indent=1))
    (folder / "open_in_napari.py").write_text(_NAPARI_SCRIPT)
    files += [folder / "volume.json", folder / "open_in_napari.py"]
    return files


def napari_python() -> Optional[str]:
    """A Python interpreter with napari installed: FATHOMSCAN_NAPARI_PYTHON, else a 'napari-venv' next to the
    user's home or this checkout. None if there is none."""
    env = os.environ.get("FATHOMSCAN_NAPARI_PYTHON")
    candidates = [Path(env)] if env else []
    for base in (Path.home(), Path(__file__).resolve().parents[1].parent):
        candidates += [base / "napari-venv" / "Scripts" / "python.exe", base / "napari-venv" / "bin" / "python"]
    for c in candidates:
        if c and c.exists():
            return str(c)
    return None


def open_in_napari(folder, python: str):
    """Start napari (in its own Python) on an exported brain; returns the process without waiting for it."""
    folder = Path(folder)
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    return subprocess.Popen([python, str(folder / "open_in_napari.py")], cwd=str(folder), creationflags=flags)
