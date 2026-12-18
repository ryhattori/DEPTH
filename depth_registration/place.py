"""DEPTH: placing brain sections in the 3-D atlas (Allen CCFv3), on CPU (onnxruntime).

    python -m depth_registration FOLDER --out placements.json [--um-per-px 1.689] [--series rules|none]

or, with images already in memory, place_images({number: 2-D array}, um_per_px) - or read_image() each section once
and place_readings() the series later.

Output: QuickNII JSON ({"slices": [{"filename", "nr", "width", "height", "anchoring", ...}]}), each section placed
face-up, plus "pieces": per-piece anchorings when a section lies in pieces. Every placement is nudged so the atlas
outline matches the tissue (the linear outline fit, refine.linear_fit; LINEAR_FIT).

Conventions: anchoring = QuickNII O, U, V in 25-um CCFv3 voxels (x = ML toward the right, y = AP anterior,
z = DV superior); internally CCF um (AP, DV, ML).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
from pathlib import Path

import numpy as np

from .models import FILES, MODEL_VERSION, model_installed, models_dir

SIZE, STRIDE, PX_UM = 512, 4, 25.0
ML_MID_UM = 5700.0
QN_SHAPE = np.array([456.0, 528.0, 320.0])
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _models(folder=None) -> Path:
    # With no folder given, model_installed() with no folder: it also copies the package's own weights into
    # models_dir() on first use. Asked about models_dir() by name it only checks, so read_image() and the rest said
    # "not in ..." on a fresh install until something else had called model_installed() (17 Dec 2026, a user's report).
    installed = model_installed(None if not folder else folder)
    folder = Path(folder) if folder else models_dir()
    if not installed:
        raise FileNotFoundError(f"DEPTH's model (v{MODEL_VERSION}) is not in {folder}: download it with "
                                "depth_registration.download_model() or python -m depth_registration --download")
    return folder


# ------------------------------------------------------------------------------------------- frames

def ccf_to_qn(p, vector=False):
    p = np.asarray(p, float) / 25.0
    if vector:
        return np.stack([-p[..., 2], -p[..., 0], -p[..., 1]], -1)
    return np.stack([QN_SHAPE[0] - p[..., 2], QN_SHAPE[1] - p[..., 0], QN_SHAPE[2] - p[..., 1]], -1)


def anchoring_from_A(A, w, h):
    """QuickNII anchoring of an image whose pixel (x, y) maps to CCF um [x, y, 1] @ A."""
    c = ccf_to_qn(np.array([[0, 0, 1.0], [w, 0, 1.0], [0, h, 1.0]]) @ A)
    return np.concatenate([c[0], c[1] - c[0], c[2] - c[0]])


# ------------------------------------------------------------------------------------------- image prep

def load_grey(path):
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    a = np.asarray(im.convert("I;16") if im.mode in ("I;16", "I") else im.convert("L"), dtype=np.float32)
    return a


def block6(raw, um_per_px):
    """(~6-um block average, its factor, its um/px) of a full-resolution image."""
    h, w = raw.shape
    f6 = min(max(1, int(round(6.0 / um_per_px))), h, w)
    hh, ww = (h // f6) * f6, (w // f6) * f6
    return raw[:hh, :ww].reshape(hh // f6, f6, ww // f6, f6).mean(axis=(1, 3)), f6, um_per_px * f6


def tissue_mask(g):
    """Otsu on log intensity: background (~0) vs all tissue, also dim deep tissue beside a bright rim."""
    from scipy import ndimage as ndi
    s = ndi.gaussian_filter(np.asarray(g, np.float32), 1.5)
    pos = s[s > 0]
    if pos.size >= 10:
        s = np.log1p(s / (np.percentile(pos, 50) * 0.05 + 1e-9))
    m = ndi.binary_opening(s > _otsu(s), iterations=1)
    return ndi.binary_fill_holes(m)


def _otsu(x):
    h, e = np.histogram(x.ravel(), 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def to_fluor(g):
    """Tissue bright on a background of ~0 (brightfield images are inverted)."""
    border = np.concatenate([g[:5].ravel(), g[-5:].ravel(), g[:, :5].ravel(), g[:, -5:].ravel()])
    if np.median(border) > g.mean() or (g.max() <= 255 and np.median(border) >= 200):
        g = g.max() - g
    m = tissue_mask(g)
    bg = np.median(g[~m]) if (~m).any() else 0.0
    return np.clip(g - bg, 0, None)


def to_canvas(img, px_um):
    """Resample onto the 512-px, 25-um/px canvas, tissue centered. Returns canvas, mask, M (image px -> canvas px,
    3x3 for column vectors)."""
    from PIL import Image
    h, w = img.shape
    f = px_um / PX_UM
    nw, nh = max(1, round(w * f)), max(1, round(h * f))
    small = np.asarray(Image.fromarray(img.astype(np.float32)).resize((nw, nh), Image.BOX), np.float32)
    m0 = tissue_mask(small)
    ys, xs = np.nonzero(m0)
    cy, cx = (ys.mean(), xs.mean()) if len(xs) else (nh / 2, nw / 2)
    ox, oy = SIZE / 2 - cx, SIZE / 2 - cy
    canvas = np.zeros((SIZE, SIZE), np.float32)
    mask = np.zeros((SIZE, SIZE), bool)
    x0, y0 = int(round(ox)), int(round(oy))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    ww, hh = min(nw - sx0, SIZE - dx0), min(nh - sy0, SIZE - dy0)
    if ww > 0 and hh > 0:
        canvas[dy0:dy0 + hh, dx0:dx0 + ww] = small[sy0:sy0 + hh, sx0:sx0 + ww]
        mask[dy0:dy0 + hh, dx0:dx0 + ww] = m0[sy0:sy0 + hh, sx0:sx0 + ww]
    sx, sy = nw / w, nh / h
    M = np.array([[sx, 0, x0], [0, sy, y0], [0, 0, 1.0]])
    return canvas, mask, M


def rotate_image(g, deg):
    """`g` turned by `deg` (the in-plane angle a first placement found) on an enlarged canvas. Returns the image and
    T (3x3, column vectors): original px -> turned px, continuous coordinates (pixel i spans [i, i + 1))."""
    from scipy import ndimage as ndi
    h, w = g.shape
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    W = int(math.ceil(abs(w * R[0, 0]) + abs(h * R[0, 1]))) + 2
    H = int(math.ceil(abs(w * R[1, 0]) + abs(h * R[1, 1]))) + 2
    c1, c2 = np.array([w / 2, h / 2]), np.array([W / 2, H / 2])
    # output index v (x, y) -> input index: R^T (v + 0.5 - c2) + c1 - 0.5 ; scipy works in (row, col)
    off = R.T @ (0.5 - c2) + c1 - 0.5
    P = np.array([[0, 1], [1, 0]])
    out = ndi.affine_transform(g.astype(np.float32), P @ R.T @ P, offset=P @ off, output_shape=(H, W), order=1,
                               cval=0.0)
    T = np.eye(3)
    T[:2, :2] = R
    T[:2, 2] = c2 - R @ c1
    return out, T


def upright_angle(A):
    """In-plane angle (deg) that turns the canvas so that screen right = +ML and screen down = +DV (A: canvas px ->
    CCF um, rows x, y, offset; face-up)."""
    J = np.array([[A[0, 2], A[1, 2]], [A[0, 1], A[1, 1]]])          # rows ML, DV; columns x, y
    return math.degrees(math.atan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1]))


# ------------------------------------------------------------------------------------------- model + fit

def cpu_count():
    """CPU threads this process may use (its affinity, where Python can tell)."""
    import os
    n = getattr(os, "process_cpu_count", os.cpu_count)()
    if n is None or n == os.cpu_count():
        try:
            n = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            try:                                 # Windows before Python 3.13
                import ctypes
                k32 = ctypes.windll.kernel32
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                                       ctypes.POINTER(ctypes.c_size_t)]
                mask, sysmask = ctypes.c_size_t(), ctypes.c_size_t()
                if k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(sysmask)):
                    n = bin(mask.value).count("1") or n
            except (AttributeError, OSError):
                pass
    return n or 4


def default_threads():
    """CPU threads for the networks: up to 8 (more gains little: a 512x512 pass is 0.15 s at 4, 0.10 s at 8 threads
    on a 24-core CPU)."""
    return max(1, min(8, cpu_count()))


DEVICE = os.environ.get("DEPTH_DEVICE", "cpu")   # where the networks run: "cpu", "cuda" or "auto" (device.py)


class StageA:
    """The coordinate-map network, on the CPU or (device "cuda") an NVIDIA GPU. With ensemble=True every
    stage_a*.onnx in the folder is run and the coordinate maps are averaged (weights 1/b)."""

    def __init__(self, models_dir, threads: int = 0, ensemble: bool = False, device: str = "cpu"):
        from . import device as dev
        threads = threads or default_threads()
        self.device = dev.resolve(device)
        paths = sorted(Path(models_dir).glob("stage_a*.onnx")) if ensemble else [Path(models_dir) / "stage_a.onnx"]
        self.sess = [dev.session(p, threads, self.device, quantized=True) for p in paths]
        self.names = [[o.name for o in s.get_outputs()] for s in self.sess]

    def __call__(self, canvas, mask):
        hi = np.percentile(canvas[mask], 99.5) if mask.any() else max(canvas.max(), 1e-6)
        x = np.clip(canvas / (hi + 1e-6), 0, 1)
        x = ((x - 0.25) / 0.25).astype(np.float32)[None, None]
        outs = [dict(zip(n, (o[0] for o in s.run(None, {"image": x})))) for s, n in zip(self.sess, self.names)]
        if len(outs) == 1:
            return outs[0]           # ccf, log_b, tissue (cells); tissue_fine logits (canvas px)
        w = np.stack([np.exp(-o["log_b"]) for o in outs])                    # 1/b
        ccf = (np.stack([o["ccf"] for o in outs]) * w[:, None]).sum(0) / w.sum(0)
        res = {"ccf": ccf, "log_b": -np.log(w.mean(0)), "tissue": np.mean([o["tissue"] for o in outs], 0)}
        if all("tissue_fine" in o for o in outs):
            res["tissue_fine"] = np.mean([o["tissue_fine"] for o in outs], 0)
        return res


_NETS: dict = {}
_NETS_LOCK = threading.Lock()


def stage_a(folder, threads: int = 0, ensemble: bool = False) -> StageA:
    """One loaded network per (folder, threads, ensemble, DEVICE), kept for later calls (loading takes about a
    second)."""
    key = (str(folder), threads, ensemble, DEVICE)
    with _NETS_LOCK:
        if key not in _NETS:
            _NETS[key] = StageA(folder, threads, ensemble, DEVICE)
        return _NETS[key]


def cell_centres(n=SIZE // STRIDE):
    c = (np.arange(n) + 0.5) * STRIDE
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs, ys], -1)


def fit_affine(xy, ccf, w, iters=6, delta=150.0):
    X = np.column_stack([xy, np.ones(len(xy))])
    wi = w.astype(float).copy()
    for _ in range(iters):
        sw = np.sqrt(np.maximum(wi, 1e-12))[:, None]
        A, *_ = np.linalg.lstsq(X * sw, ccf * sw, rcond=None)
        r = np.linalg.norm(X @ A - ccf, axis=1)
        wi = w * np.minimum(1.0, delta / np.maximum(r, 1e-6))
    return A


def no_shear(A, xy_centre):
    """U perpendicular to V as in QuickNII (lengths kept), about canvas point xy_centre."""
    M = np.column_stack([A[0], A[1]])
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    Qo = U @ Vt
    B = A.copy()
    B[0], B[1] = Qo[:, 0] * np.linalg.norm(A[0]), Qo[:, 1] * np.linalg.norm(A[1])
    c = np.array([xy_centre[0], xy_centre[1], 1.0])
    B[2] = c @ A - xy_centre[0] * B[0] - xy_centre[1] * B[1]
    return B


def fit_rigid(xy, ccf, w, scale, iters=6, delta=150.0):
    """Like fit_affine + no_shear, but with the in-plane scale fixed (um per canvas px): rotation (or reflection) and
    translation only, robust (Huber) weighted Procrustes in the plane the points lie in."""
    A0 = fit_affine(xy, ccf, w, iters=2, delta=delta)
    e1 = A0[0] / np.linalg.norm(A0[0])
    e2 = A0[1] - (A0[1] @ e1) * e1
    e2 /= np.linalg.norm(e2)
    E = np.stack([e1, e2], 1)                                    # 3x2 in-plane basis
    wi = w.astype(float).copy()
    for _ in range(iters):
        ww = wi / wi.sum()
        xc, cc = (xy * ww[:, None]).sum(0), (ccf * ww[:, None]).sum(0)
        q = (ccf - cc) @ E
        H = ((xy - xc) * ww[:, None]).T @ q
        U, _, Vt = np.linalg.svd(H)
        R = (U @ Vt).T                                           # q ~ scale * R (xy - xc)
        r = np.linalg.norm(scale * (xy - xc) @ R.T - q, axis=1)
        wi = w * np.minimum(1.0, delta / np.maximum(r, 1e-6))
    B = np.zeros((3, 3))
    B[0] = scale * E @ R[:, 0]
    B[1] = scale * E @ R[:, 1]
    B[2] = cc - xc[0] * B[0] - xc[1] * B[1]
    return B


def inside_brain(A, xy):
    """Share of canvas points xy that A maps inside the atlas brain (None without the masks)."""
    mk = masks()
    if mk is None:
        return None
    return float(_lookup(mk["brain"], np.column_stack([xy, np.ones(len(xy))]) @ A).mean())


def section_scale(A):
    """In-plane scale of a fit (um per canvas px)."""
    return math.sqrt(np.linalg.norm(A[0]) * np.linalg.norm(A[1]))


def face_up(A):
    if np.cross(A[0], A[1])[0] <= 0:
        return A
    B = A.copy()
    B[:2, 2] = -A[:2, 2]
    B[2, 2] = 2 * ML_MID_UM - A[2, 2]
    return B


def split_jumps(ccf, cells, jump_um=350.0):
    """Pieces of a section's cells (h, w) that also separates TOUCHING pieces: within one piece neighboring 100-um
    cells lie ~100 um apart in the atlas; across the line where two separately placed pieces touch, their predicted
    coordinates jump. Cells next to a jump of more than `jump_um` are cut out, the rest is labeled into connected
    pieces, and the cut cells are given back to their nearest piece. Returns a label map (0 = none) and the count."""
    from scipy import ndimage as ndi
    dx = np.linalg.norm(ccf[:, :, 1:] - ccf[:, :, :-1], axis=0) > jump_um
    dy = np.linalg.norm(ccf[:, 1:, :] - ccf[:, :-1, :], axis=0) > jump_um
    dx &= cells[:, 1:] & cells[:, :-1]
    dy &= cells[1:, :] & cells[:-1, :]
    cut = np.zeros_like(cells)
    cut[:, 1:] |= dx
    cut[:, :-1] |= dx
    cut[1:, :] |= dy
    cut[:-1, :] |= dy
    core = ndi.binary_opening(cells & ~cut)
    lab, n = ndi.label(core)
    if n == 0:
        return lab, 0
    _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    full = np.where(cells, lab[iy, ix], 0)
    return full, n


LINEAR_FIT = True            # nudge each placement so the atlas outline matches the tissue (refine.linear_fit)
CLEAN_INPUT = None           # optional fn(g, raw, um_per_px) -> g, applied before placement
SPLIT_TOUCHING = True        # split touching pieces at coordinate jumps (split_jumps); False: connected tissue only
PIXEL_PIECES = True          # also split at gaps seen at the image's own resolution (image_pieces)


SEAM_SPLIT = True            # cut touching pieces at a seam the image suggests, if the network's coordinates agree
SEAM_NECK = 0.9              # candidate cut: neck length < this x the thinner side's thickness
SEAM_GAIN = 1.5              # keep it when one fit over both sides misfits this much more than a fit per side ...
SEAM_MIN_UM = 30.0           # ... and by at least this much (median residual, um)
SEAM_LOG = []                # (joint, per-side) misfits of every candidate cut, for checking


def seam_cut(comp, g):
    """Candidate seam in one tissue component: the two thickest places (distance-transform peaks), the watershed cut
    between them, kept if the cut is a neck (shorter than SEAM_NECK x the thinner side's thickness) and both sides
    hold >= 15 % of the tissue. Returns a (2-label) map or None. Intact sections have such a neck at the midline too -
    the network decides (image_pieces)."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    ds = ndi.gaussian_filter(ndi.distance_transform_edt(comp), 2)
    pk = peak_local_max(ds, min_distance=max(4, int(0.15 * np.sqrt(comp.sum()))), labels=comp.astype(int), num_peaks=6)
    if len(pk) < 2:
        return None
    vals = ds[pk[:, 0], pk[:, 1]]
    best = None
    for i in range(len(pk)):
        for j in range(i + 1, len(pk)):
            if min(vals[i], vals[j]) < 0.4 * vals.max():
                continue
            mk = np.zeros(comp.shape, int)
            mk[tuple(pk[i])], mk[tuple(pk[j])] = 1, 2
            ws = watershed(-ds, mk, mask=comp)
            if min((ws == 1).sum(), (ws == 2).sum()) < 0.15 * comp.sum():
                continue
            r = ((ws == 1) & ndi.binary_dilation(ws == 2)).sum() / (2 * min(vals[i], vals[j]))
            if r < SEAM_NECK and (best is None or r < best[0]):
                best = (r, ws)
    return None if best is None else best[1]


def image_pieces(g, Mc, cells, pred=None, min_frac=0.01):
    """Pieces found at the IMAGE's resolution (pieces laid close together leave a gap of a few tens of um, which
    closes at the canvas' 100-um cells), given to the cells: (n, n) int labels, 0 = none. Mc: image px -> canvas px.
    With SEAM_SPLIT and `pred`, touching pieces are also cut at a seam (seam_cut) when one fit over both sides misfits
    the network's coordinates clearly more than a fit per side (two pieces pressed together out of their anatomical
    arrangement); an intact section fits one plane, so it stays whole."""
    from scipy import ndimage as ndi
    lab, k = ndi.label(tissue_mask(g))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = sizes >= min_frac * sizes.sum()
    lab = np.where(keep[lab], lab, 0)
    pairs = []
    if SEAM_SPLIT and pred is not None:
        nxt = int(lab.max()) + 1
        for c in np.nonzero(sizes >= 0.05 * sizes.sum())[0]:
            ws = seam_cut(lab == c, g)
            if ws is not None:
                lab[ws == 2] = nxt
                pairs.append((int(c), nxt))
                nxt += 1
    if lab.max() < 2:
        return None
    n = cells.shape[0]
    cen = cell_centres(n).reshape(-1, 2)
    xy = np.column_stack([cen, np.ones(len(cen))]) @ np.linalg.inv(Mc).T
    xi = np.clip(np.floor(xy[:, 0]).astype(int), 0, g.shape[1] - 1)
    yi = np.clip(np.floor(xy[:, 1]).astype(int), 0, g.shape[0] - 1)
    out = lab[yi, xi].reshape(n, n)
    if (out[cells] > 0).sum() == 0:
        return None
    _, (iy, ix) = ndi.distance_transform_edt(out == 0, return_indices=True)
    out = np.where(cells, out[iy, ix], 0)
    if pairs:                                    # keep a seam cut only where the network's coordinates want it
        p = 1 / (1 + np.exp(-pred["tissue"]))
        w = np.where(cells, np.maximum(p, 0.5), p) / np.exp(np.clip(pred["log_b"], 1, 9))
        cc = cell_centres(n)

        def misfit(sel, A):
            X = np.column_stack([cc[sel], np.ones(sel.sum())])
            return np.linalg.norm(X @ A - pred["ccf"][:, sel].T, axis=1)

        def fit(sel):
            return no_shear(fit_affine(cc[sel], pred["ccf"][:, sel].T, w[sel]),
                            (cc[sel] * w[sel][:, None]).sum(0) / w[sel].sum())

        for a, b in pairs:
            sa, sb = out == a, out == b
            if sa.sum() < 8 or sb.sum() < 8:
                out[sb] = a
                continue
            A_ab = fit(sa | sb)
            joint = float(np.median(np.concatenate([misfit(sa, A_ab), misfit(sb, A_ab)])))
            sep = float(np.median(np.concatenate([misfit(sa, fit(sa)), misfit(sb, fit(sb))])))
            SEAM_LOG.append((round(joint, 1), round(sep, 1)))
            if not (joint > SEAM_GAIN * sep and joint - sep > SEAM_MIN_UM):
                out[sb] = a                      # one plane explains both sides: not two pieces
    return out


FULL_AFFINE = False          # per-piece fits keep shear (no no_shear, no rigid small pieces)
ASPECT_MAX = 1.5             # a fit stretched more than this (long / short axis) is refitted rigidly (fit_pieces);
                             # a whole-section fit over pieces that lie apart, more than this or at a scale off its
                             # largest piece's, is replaced by the largest piece's (make_entries)


def aspect(A):
    a, b = np.linalg.norm(A[0]), np.linalg.norm(A[1])
    return max(a, b) / max(min(a, b), 1e-9)


ONE_SIDED = 0.85             # side model: a piece is whole (two-sided) only if >= 1 - this of its cells away from the
                             # midline read each side confidently; else it takes one side as a whole


def one_sided(pred, c):
    """The piece's CCF coordinates (3, N). With a side model (pred["side"], a logit: ML above the midline), a piece
    whose cells away from the midline (> 300 um) mostly agree on a side (>= ONE_SIDED, or that is unsure, e.g. a
    lone half) takes the distance-weighted majority side as a whole, so a hedging read cannot split it across the
    midline; a whole section, whose two sides are each read confidently (each >= 1 - ONE_SIDED of those cells),
    keeps its per-cell sides."""
    ccf = pred["ccf"][:, c]
    if "side" not in pred:
        return ccf
    d = np.abs(ccf[2] - ML_MID_UM)
    far = d > 300.0
    if far.sum() < 5:
        return ccf
    p = 1 / (1 + np.exp(-pred["side"][c][far]))
    if min((p > 0.8).mean(), (p < 0.2).mean()) >= 1 - ONE_SIDED:
        return ccf                                                          # both sides read confidently: whole
    vote = float(np.sum((p - 0.5) * d[far]) / np.sum(d[far]))                  # distance-weighted, in [-0.5, 0.5]
    sgn = 1.0 if vote >= 0 else -1.0
    return np.stack([ccf[0], ccf[1], ML_MID_UM + sgn * d])


def fit_pieces(pred, cells, pieces=True, min_frac=0.03, scale=None, rigid_below=0.6):
    """Affine fits (shear-free) of the whole section or of each piece. With `scale` (the series' shared in-plane scale),
    every piece smaller than `rigid_below` of the section's tissue is fitted rigidly at that scale instead - kept
    unless it maps clearly less of the piece inside the brain than the free fit."""
    from scipy import ndimage as ndi
    p = 1 / (1 + np.exp(-pred["tissue"]))
    p = np.where(cells, np.maximum(p, 0.5), p)
    w = p / np.exp(np.clip(pred["log_b"], 1, 9))
    cen = cell_centres(cells.shape[0])
    comps = [cells]
    if pieces:
        if SPLIT_TOUCHING:
            lab, n = split_jumps(pred["ccf"], cells)
        else:
            lab, n = ndi.label(ndi.binary_opening(cells))
        pp = pred.get("px_pieces")
        if pp is not None:                      # cut further where the image shows a gap
            _, lab = np.unique(np.where(cells, pp * (n + 1) + lab, -1), return_inverse=True)
            lab = lab.reshape(cells.shape)
            lab = np.where(cells, lab - lab[~cells].min() if (~cells).any() else lab + 1, 0)
            n = int(lab.max())
        sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        comps = [lab == i + 1 for i in range(n) if sizes[i] >= min_frac * cells.sum()] or [cells]
    out = []
    for c in comps:
        A = fit_affine(cen[c], one_sided(pred, c).T, w[c])
        if FULL_AFFINE:                         # shear kept: a piece flattened along its own axis (any angle)
            out.append((face_up(A), c))
            continue
        A = no_shear(A, (cen[c] * w[c][:, None]).sum(0) / w[c].sum())
        if ASPECT_MAX and aspect(A) > ASPECT_MAX:
            # stretched far beyond any section (intact ones read <= ~1.3 : 1): a misfit, e.g. a small piece whose
            # coordinates are poor along one axis - rotation and translation at an even scale instead
            sc = scale if scale is not None else math.sqrt(np.linalg.norm(A[0]) * np.linalg.norm(A[1]))
            A = fit_rigid(cen[c], one_sided(pred, c).T, w[c], sc)
        elif scale is not None and c.sum() < rigid_below * cells.sum():
            B = fit_rigid(cen[c], one_sided(pred, c).T, w[c], scale)
            fa, fb = inside_brain(A, cen[c]), inside_brain(B, cen[c])
            if fa is None or fb >= fa - 0.15:
                A = B
        out.append((face_up(A), c))
    return out


def piece_scale_turn(pred, cells):
    """In-plane scale (um per canvas px; size-weighted median over the pieces) and the fit of the largest piece, for the
    scale and upright rounds. One plane over a section whose pieces were moved, turned or flipped apart comes out
    shrunk and turned (the pieces' coordinates do not lie on one map), which ran the label-free scale away."""
    fits = fit_pieces(pred, cells, pieces=True)
    sz = np.array([c.sum() for _, c in fits], float)
    sc = np.array([section_scale(A) for A, _ in fits])
    o = np.argsort(sc)
    cw = np.cumsum(sz[o])
    return float(sc[o][np.searchsorted(cw, cw[-1] / 2)]), fits[int(sz.argmax())][0]


# ------------------------------------------------------------------------------------------- planes

def plane_of(pred, cells):
    """3-D plane of the predicted coordinates: (ap_c, ml_tilt, dv_tilt) and the series features."""
    p = 1 / (1 + np.exp(-pred["tissue"]))
    P = pred["ccf"][:, cells].T
    w = p[cells] / np.exp(np.clip(pred["log_b"][cells], 1, 9))
    w = w / w.sum()
    c = (P * w[:, None]).sum(0)
    X = P - c
    cov = (X * w[:, None]).T @ X
    ev, evec = np.linalg.eigh(cov)
    n = evec[:, 0] if evec[0, 0] > 0 else -evec[:, 0]
    ap_c = c[0] - (n[1] * (4000.0 - c[1]) + n[2] * (ML_MID_UM - c[2])) / n[0]
    ml, dv = math.degrees(math.atan2(n[2], n[0])), math.degrees(math.atan2(n[1], n[0]))
    rms = math.sqrt(max(ev[0], 1e-6))
    mlb = float((pred["log_b"][cells] * w).sum())
    f = np.array([ap_c / 1000 - 6.6, ml / 5, dv / 5, math.log(rms) - 4, mlb - 4, math.log(cells.sum()) - 7,
                  math.sqrt(max(cov[2, 2], 1e-6)) / 1000 - 2, math.sqrt(max(cov[1, 1], 1e-6)) / 1000 - 1.5,
                  c[1] / 1000 - 4, (c[2] - ML_MID_UM) / 1000], np.float32)
    return {"ap_c": ap_c, "ml_tilt": ml, "dv_tilt": dv}, f


def repose(pred, plane, cells, pieces=True, scale=None):
    n = np.array([1.0, math.tan(math.radians(plane["dv_tilt"])), math.tan(math.radians(plane["ml_tilt"]))])
    n /= np.linalg.norm(n)
    p0 = np.array([plane["ap_c"], 4000.0, ML_MID_UM])
    c = pred["ccf"]
    d = np.tensordot(n, c - p0[:, None, None], axes=1)
    return fit_pieces({**pred, "ccf": c - n[:, None, None] * d[None]}, cells, pieces, scale=scale)


# ------------------------------------------------------------------------------------------- pieces

_MASKS: dict = {}
_MASK_DIR = [None]           # the models folder of the call in progress (place_readings / read_image set it)
_PLACE_LOCK = threading.Lock()


def masks():
    """CCFv3 brain and olfactory masks (25 um) from the models folder, or None without them (_padded_masks)."""
    folder = _MASK_DIR[0] or models_dir()
    key = str(folder)
    if key not in _MASKS:
        f = Path(folder) / "masks_25.npz"
        if not f.exists():
            return None
        _MASKS[key] = _padded_masks(f)
    return _MASKS[key]


def _padded_masks(f: Path) -> dict:
    """The masks of `f` ({name: mask}), each kept only as _lookup's copy padded by a False voxel (_PADDED), the mask a
    view of its inside. The padded copies are kept unpacked beside `f` (<f>.padded_<name>.npy, made when missing) and
    mapped read-only, so that every process placing sections shares one copy in the system's file cache rather than
    holding two of its own (2 x 154 MB each before: 1.8 GB over six worker processes); held in memory where the folder
    cannot be written. The same values either way."""
    d = np.load(f)
    shp = tuple(int(v) for v in d["shape"])
    n = int(np.prod(shp))
    out = {}
    for k in ("brain", "olfactory"):
        cache = f.with_name(f"{f.stem}.padded_{k}.npy")
        p = None
        try:
            if cache.exists() and cache.stat().st_mtime_ns >= f.stat().st_mtime_ns:
                p = np.load(cache, mmap_mode="r")
                if p.dtype != bool or p.shape != tuple(s + 2 for s in shp):
                    p = None
        except (OSError, ValueError):
            p = None
        if p is None:
            p = np.zeros(tuple(s + 2 for s in shp), bool)
            p[1:-1, 1:-1, 1:-1] = np.unpackbits(d[k])[:n].reshape(shp).view(bool)
            try:                                # written whole, then put in place: another process sees all or none
                tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npy")
                np.save(tmp, p)
                os.replace(tmp, cache)
                p = np.load(cache, mmap_mode="r")
            except OSError:                     # a folder not to be written in, or the file mapped by another
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        p = np.asarray(p)                       # (a plain array over the mapped file: as before, downstream)
        out[k] = m = p[1:-1, 1:-1, 1:-1]
        _PADDED[id(m)] = (m, p.reshape(-1), np.array(p.shape) - 1, np.array([p.shape[1] * p.shape[2], p.shape[2], 1]))
    return out


_PADDED = {}


def _lookup(mask, ccf_um):
    """mask value at CCF um points (False outside the volume): one gather into a copy padded by a False voxel."""
    pad = _PADDED.get(id(mask))
    if pad is None or pad[0] is not mask:
        p = np.pad(mask, 1)
        pad = _PADDED[id(mask)] = (mask, p.ravel(), np.array(p.shape) - 1, np.array([p.shape[1] * p.shape[2], p.shape[2], 1]))
    _, flat, hi, st = pad
    idx = np.floor(np.asarray(ccf_um) * (1 / 25.0)).astype(np.int64) + 1
    np.maximum(idx, 0, out=idx)                 # np.clip's integers, without its wrapper's cost
    np.minimum(idx, hi, out=idx)
    return flat[idx @ st]


def describe_piece(ccf_cells, A):
    """side (animal's, face-up reading) / part (olfactory vs brain) / completeness of a piece."""
    right = float((ccf_cells[:, 2] < ML_MID_UM).mean())
    out = {"side": "right" if right > 0.85 else ("left" if right < 0.15 else "both"), "right_frac": round(right, 3)}
    mk = masks()
    if mk is not None:
        olf = float(_lookup(mk["olfactory"], ccf_cells).mean())
        out["part"] = "olfactory" if olf > 0.8 else ("brain" if olf < 0.2 else "both")
        out["olfactory_frac"] = round(olf, 3)
        u, v = A[0] / np.linalg.norm(A[0]), A[1] / np.linalg.norm(A[1])
        g = np.arange(-100, 100) * 100.0
        P = ccf_cells.mean(0) + g[:, None, None] * u + g[None, :, None] * v
        area_plane = _lookup(mk["brain"], P.reshape(-1, 3)).sum() * 1e4
        s = math.sqrt(abs(np.linalg.det(A[:2] @ A[:2].T)) ** 0.5) / PX_UM
        out["completeness"] = round(float(len(ccf_cells) * (STRIDE * PX_UM * s) ** 2 / max(area_plane, 1.0)), 3)
    return out


FILL_GAPS = True      # estimate hidden missing sections (fill_gaps)
GAP_COST = 0.5        # cost per missing section, x spacing^2 (~ how many sections must back a gap)
MAX_GAP = 4           # most consecutive sections that may be missing at one place (hidden by consecutive numbering)


def fill_gaps(x, ap, max_gap=MAX_GAP, delta=150.0, reject=500.0, iters=3):
    """Hidden missing sections. FathomScan numbers the sections it finds 1, 2, 3, ..., so a lost section (or 2, 3 in a
    row) is a step of that many spacings in depth. Positions p_i = x_i + G_i, with G (missing so far) a non-decreasing
    whole number, are chosen jointly by dynamic programming: robust residuals of the own AP to a line in p (Huber,
    capped at `reject` so a single section far off cannot buy a gap) plus a cost per missing section (1.5 x spacing^2,
    i.e. a gap must be backed by about three sections after it). Returns positions and the gap per section."""
    x, ap = np.asarray(x, float), np.asarray(ap, float)
    n = len(x)
    if n < 6:
        return x.copy(), np.zeros(n, int)

    def rho(r):
        a = np.minimum(np.abs(r), reject)
        return np.where(a < delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))

    def line(p):
        X = np.column_stack([p, np.ones_like(p)])
        w = np.ones_like(p)
        for _ in range(10):
            sw = np.sqrt(w)
            c, *_ = np.linalg.lstsq(X * sw[:, None], ap * sw, rcond=None)
            r = np.abs(X @ c - ap)
            w = np.where(r > reject, 0.0, np.minimum(1.0, delta / np.maximum(r, 1e-6)))
        return c

    gmax = min(n * max_gap, 40)
    G = np.zeros(n, int)
    # spacing from the median step between neighbors (gaps are rare, so they barely move it; a straight line through
    # all sections would absorb the gaps into its slope), intercept from the first sections
    dx = np.diff(x)
    b = float(np.median(np.diff(ap)[dx > 0] / dx[dx > 0]))
    a = float(np.median(ap[:8] - b * x[:8]))
    for it in range(iters):
        if it:
            b, a = line(x + G)
        lam = GAP_COST * b * b
        Gs = np.arange(gmax + 1)
        back = np.zeros((n, gmax + 1), int)
        cost = rho(ap[0] - a - b * (x[0] + Gs)) + np.where(Gs == 0, 0.0, np.inf)   # the first section: no gap
        for i in range(1, n):
            new = np.full(gmax + 1, np.inf)
            for g in range(gmax + 1):
                lo = max(0, g - max_gap)
                j = lo + int(np.argmin(cost[lo:g + 1] + lam * (g - np.arange(lo, g + 1))))
                new[g] = cost[j] + lam * (g - j) + rho(ap[i] - a - b * (x[i] + g))
                back[i, g] = j
            cost = new
        g = int(np.argmin(cost))
        Gn = np.zeros(n, int)
        for i in range(n - 1, -1, -1):
            Gn[i] = g
            g = back[i, g]
        if it and np.array_equal(Gn, G):
            break
        G = Gn

    def total(G):                       # robust misfit at the best line for these positions + the cost of the gaps
        b, a = line(x + G)
        return float(rho(ap - a - b * (x + G)).sum()) + GAP_COST * b * b * int(G[-1])

    if G[-1] > 0 and total(G) >= total(np.zeros(n, int)):
        G = np.zeros(n, int)            # a slope a little off mimics a gap; the gaps must beat the plain line
    return x + G, np.diff(np.concatenate([[0], G]))


HALVES_FRAC = 0.5     # adjacent opposite one-sided sections closer in AP than this x the series spacing = halves


def section_side(pred, cells):
    """'right' / 'left' when (nearly) all of a section's tissue is one hemisphere by the network's reading, else None."""
    r = float((pred["ccf"][2][cells] < ML_MID_UM).mean()) if cells.any() else 0.5
    return "right" if r > 0.9 else ("left" if r < 0.1 else None)


def _summary(s):
    """What the series step needs of a read section besides its plane (a worker process sends this, not the
    section: series_step works the same on either)."""
    if "_side" in s:
        return s
    n = int(s["cells"].sum())
    return {"_side": section_side(s["pred"], s["cells"]), "_cells": n,
            "_scale": piece_scale_turn(s["pred"], s["cells"])[0] if n >= 300 else None}


def series_positions(numbered):
    """Position of each section (sorted by number) on the series axis. Two ADJACENT numbers holding opposite single
    hemispheres at the same depth (own AP closer than HALVES_FRAC x the series' spacing per number) are taken as
    the two halves of one section that lay apart on the slide and were boxed separately: they share one position, and the numbers after them move up by one -
    otherwise one section counts as two and bends the line for its neighbors. Marks such pairs ("halves_of")."""
    nr = np.array([s["nr"] for s in numbered], float)
    ap = np.array([s["plane"]["ap_c"] for s in numbered])
    X = np.column_stack([nr, np.ones_like(nr)])
    w = np.ones_like(nr)
    for _ in range(10):                          # robust spacing (um per number) from the straight line
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], ap * sw, rcond=None)
        w = np.minimum(1.0, 150.0 / np.maximum(np.abs(X @ coef - ap), 1e-6))
    tol = HALVES_FRAC * abs(coef[0])
    pos, shift, i = [], 0.0, 0
    while i < len(numbered):
        s = numbered[i]
        pos.append(s["nr"] - shift)
        if i + 1 < len(numbered):
            t = numbered[i + 1]
            a, b = _summary(s)["_side"], _summary(t)["_side"]
            if (t["nr"] - s["nr"] == 1 and a and b and a != b
                    and abs(s["plane"]["ap_c"] - t["plane"]["ap_c"]) < tol):
                pos.append(s["nr"] - shift)
                shift += 1.0
                s["halves_of"] = t["halves_of"] = [s["nr"], t["nr"]]
                i += 2
                continue
        i += 1
    pos = np.array(pos, float)
    if FILL_GAPS:
        pos, g = fill_gaps(pos, ap)
        for s, gi in zip(numbered, g):
            if gi > 0:
                s["missing_before"] = int(gi)    # sections estimated missing just before this one
    return pos


SERIES_SMOOTH_H = 10.0      # sections; None = straight line (test set: 168/338/205 vs line 168/334/205 um)


def _isotonic(y):
    """The non-decreasing sequence nearest to y (least squares; pool adjacent violators)."""
    vals, wts, cnt = [], [], []
    for v in np.asarray(y, float):
        vals.append(v)
        wts.append(1.0)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2], cnt[-2] = w, cnt[-2] + cnt[-1]
            vals.pop()
            wts.pop()
            cnt.pop()
    return np.repeat(vals, cnt)


def rule_planes(planes, numbers, iters=10, delta_ap=150.0, delta_deg=2.0, outlier_ap=None, direction=0,
                spacing_um=0.0):
    """One robust (Huber) tilt pair for the brain; AP on a robust straight line in section number, or (SERIES_SMOOTH_H)
    on a robust smooth curve. With `outlier_ap` (um), a section farther than that from it keeps its own AP (not used
    by place_folder, which keeps every section on the series and only flags it).
    `direction` +1 / -1: the numbers are known to run toward posterior (+1: section 1 at the front) or anterior; a line
    running the other way is replaced by the median of the pairwise slopes that run the right way, and the smooth
    curve is made monotonic that way. `spacing_um` > 0: the distance between consecutive numbers is known - a straight
    line of that slope (no smooth curve)."""
    planes = np.asarray(planes, float)
    x = np.asarray(numbers, float)
    out = planes.copy()
    for j in (1, 2):
        m = np.median(planes[:, j])
        for _ in range(iters):
            w = np.minimum(1.0, delta_deg / np.maximum(np.abs(planes[:, j] - m), 1e-6))
            m = float((w * planes[:, j]).sum() / w.sum())
        out[:, j] = m
    X = np.column_stack([x, np.ones_like(x)])
    w = np.ones_like(x)
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], planes[:, 0] * sw, rcond=None)
        w = np.minimum(1.0, delta_ap / np.maximum(np.abs(X @ coef - planes[:, 0]), 1e-6))
    ap = planes[:, 0]
    slope = float(coef[0])
    if spacing_um and spacing_um > 0:
        slope = (direction if direction in (1, -1) else (1 if slope >= 0 else -1)) * float(spacing_um)
    elif direction in (1, -1) and np.sign(slope) != direction:
        i, j = np.triu_indices(len(x), 1)
        sl = (ap[j] - ap[i]) / np.where(x[j] != x[i], x[j] - x[i], np.nan)
        sl = sl[np.isfinite(sl) & (np.sign(sl) == direction)]
        slope = float(np.median(sl)) if sl.size else 0.0
    if slope != float(coef[0]):
        m = float(np.median(ap - slope * x))
        for _ in range(iters):
            r = ap - slope * x - m
            ww = np.minimum(1.0, delta_ap / np.maximum(np.abs(r), 1e-6))
            m = float((ww * (ap - slope * x)).sum() / ww.sum())
        coef = np.array([slope, m])
    out[:, 0] = X @ coef
    if SERIES_SMOOTH_H and not (spacing_um and spacing_um > 0):
        # AP on a robust smooth curve instead (local-linear, Gaussian kernel of SERIES_SMOOTH_H sections), starting
        # from the line's weights; sections > 500 um off get no weight. Follows spacing that changes along a series.
        y = planes[:, 0]
        r = np.abs(out[:, 0] - y)
        w = np.where(r > 500.0, 0.0, np.minimum(1.0, delta_ap / np.maximum(r, 1e-6)))
        fit = out[:, 0].copy()
        for _ in range(iters):
            for i, xi in enumerate(x):
                k = np.sqrt(np.exp(-0.5 * ((x - xi) / SERIES_SMOOTH_H) ** 2) * w)
                c, *_ = np.linalg.lstsq(np.column_stack([x - xi, np.ones_like(x)]) * k[:, None], y * k, rcond=None)
                fit[i] = c[1]
            r = np.abs(fit - y)
            w = np.where(r > 500.0, 0.0, np.minimum(1.0, delta_ap / np.maximum(r, 1e-6)))
        if direction in (1, -1):
            o = np.argsort(x, kind="stable")
            fit[o] = direction * _isotonic(direction * fit[o])
        out[:, 0] = fit
    if outlier_ap is not None:
        far = np.abs(planes[:, 0] - out[:, 0]) > outlier_ap
        out[far, 0] = planes[far, 0]
    return out


# ------------------------------------------------------------------------------------------- driver

def section_number(name):
    m = re.search(r"_s(\d+)", Path(name).stem)
    return int(m.group(1)) if m else None


def _load(p, um_per_px):
    """An image file, its block-averaged working copy (~12 um/px, or <= 1600 px when the pixel size is unknown:
    masking and resampling a full-resolution 4x scan is the slow part otherwise) and its ~6-um copy (here when the
    pixel size is known; else after the label-free scale is found)."""
    return _prepare(load_grey(p), um_per_px)


def _prepare(raw, um_per_px):
    raw = np.asarray(raw, np.float32)
    h, w = raw.shape
    f = max(1, int(12.0 // um_per_px)) if um_per_px else max(1, int(math.ceil(max(h, w) / 1600)))
    f = min(f, h, w)                    # an image smaller than a working pixel: one pixel, not none
    small = raw
    if f > 1:
        hh, ww = (h // f) * f, (w // f) * f
        small = raw[:hh, :ww].reshape(hh // f, f, ww // f, f).mean(axis=(1, 3))
    r6 = None
    if LINEAR_FIT and um_per_px:
        r6 = block6(raw, um_per_px)
    return raw if (LINEAR_FIT and not um_per_px) else None, small, f, h, w, r6


def read_section(prepared, um_per_px, net, upright=True):
    """The network's reading of one section - everything before the series step: its passes (scale rounds, upright),
    pieces at the image's resolution, its plane and (for the outline fit) a ~6-um copy. `prepared`: _prepare()'s."""
    raw_full, raw, f, h, w, r6 = prepared   # h, w: anchorings refer to the image as given
    g = to_fluor(raw)
    if CLEAN_INPUT is not None:              # e.g. a learned tissue mask: blank out debris / dust / medium
        g = CLEAN_INPUT(g, raw, um_per_px * f if um_per_px else None)
    px = um_per_px * f if um_per_px else None
    if px is None:                          # label-free scale: start at tissue long side = 10 mm, fixed point
        m = tissue_mask(g)
        ys, xs = np.nonzero(m)
        px = 10000.0 / (max(np.ptp(xs), np.ptp(ys)) + 1 if len(xs) else max(g.shape))
        rounds = 3
    else:
        rounds = 1
    # rounds: label-free scale (fixed point), and - with upright - the section turned upright by the angle the
    # previous round found, so the network always sees it the way up it is most accurate on
    deg, k = 0.0, 0
    gi, T = g, np.eye(3)
    passes = []             # (the network's own median error scale on tissue, pred, cells, M, T, deg)
    while True:
        canvas, cmask, M = to_canvas(gi, px)
        pred = net(canvas, cmask)
        n = SIZE // STRIDE
        cells = cmask.reshape(n, STRIDE, n, STRIDE).mean(axis=(1, 3)) >= 0.5
        if cells.sum() < 8:
            cells = 1 / (1 + np.exp(-pred["tissue"])) > 0.5
        if not cells.any():             # no tissue at this scale (e.g. a pixel size far too small): its most
            t = pred["tissue"]          # tissue-like cells, read unsure, rather than no reading at all
            cells = t >= np.sort(t, axis=None)[-8]
        s, A = piece_scale_turn(pred, cells)
        passes.append((float(np.median(pred["log_b"][cells])), pred, cells, M, T, deg))
        k += 1
        turn = upright_angle(A) if upright else 0.0
        if um_per_px is None:
            px = px * float(np.clip(s / PX_UM, 0.5, 2.0))
        if k >= rounds and (abs(turn) < 5.0 or k >= rounds + 1):
            break
        if abs(turn) >= 5.0 and k >= rounds:     # turn only once the scale has settled
            deg += turn
            gi, T = rotate_image(g, deg)
    # keep the more confident of the final pass and the last unturned one (a wrong first angle must not turn a
    # good upright reading away)
    final = passes[-1]
    unturned = [q for q in passes if q[5] == 0.0] if final[5] != 0.0 else []
    _, pred, cells, M, T, _ = min([final] + unturned[-1:], key=lambda q: q[0])
    if PIXEL_PIECES:
        pp = image_pieces(g, M @ T, cells, pred)
        if pp is not None:
            pred = {**pred, "px_pieces": pp}
    plane, feat = plane_of(pred, cells)
    M = M @ T @ np.diag([1.0 / f, 1.0 / f, 1.0])  # original px -> working px (x / f) -> turned -> canvas px
    sec = {"w": w, "h": h, "M": M, "pred": pred, "cells": cells, "plane": plane, "feat": feat}
    if LINEAR_FIT:                               # keep a ~6-um copy for the outline fits
        r6 = r6 if r6 is not None else block6(raw_full, px / f)
        sec["raw6"], sec["f6"], sec["um6"] = r6
    sec["device"] = getattr(net, "device", "cpu")
    return sec


def read_sections(files, um_per_px=None, threads=0, ensemble=False, upright=True, models=None):
    """read_section for image files, the next one decoding while this one is worked on."""
    from concurrent.futures import ThreadPoolExecutor
    folder = _models(models)
    _MASK_DIR[0] = folder
    secs = []
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(_load, files[0], um_per_px) if files else None    # decoding while the network loads
    net = stage_a(folder, threads, ensemble)
    for i, p in enumerate(files):
        prepared = nxt.result()
        nxt = pool.submit(_load, files[i + 1], um_per_px) if i + 1 < len(files) else None
        sec = read_section(prepared, um_per_px, net, upright)
        sec["file"], sec["name"], sec["nr"] = p, p.name, section_number(p.name)
        secs.append(sec)
    pool.shutdown()
    return secs


UNSURE_UM = 600.0            # a piece whose median network error scale (e^log_b) is above this is read unsure
OUTLINE_PLACE = True         # an unsure piece in a section with sure pieces: placed by its outline (place_unsure)
OUTLINE_GRID_UM = 50.0
OUTLINE_TURN_DEG = 30        # turns searched about the reading's own (it keeps the layering's way round; what an
                             # unsure piece gets wrong is mostly where it lies - which side, how far)
OUTLINE_ACCEPT = 0.6         # ... kept if at least this share of it lands on atlas area no sure piece covers
OUTLINE_GAIN = 0.1           # ... and that share beats the reading's own by this much
OUTLINE_MIRROR = True        # also try the piece mirrored across the ML axis (the other hemisphere, face down) ...
OUTLINE_MIRROR_GAIN = 0.15   # ... kept only if its score beats the best unmirrored pose (and the reading) by this much
OUTLINE_MIRROR_GAIN_SIDE = 0.05   # ... the margin when the network's side output says which hemisphere it looks like
SIDE_CONFIDENT = 0.25        # side output: |mean p - 0.5| above this is a confident side for a piece
OUTLINE_SNUG = 0.5           # score: free atlas area within OUTLINE_SNUG_UM around the piece left uncovered, per piece area
OUTLINE_SNUG_UM = 300.0


def is_face_up(A):
    return bool(np.cross(A[0], A[1])[0] <= 0)


def piece_error(pred, c):
    """The network's own error scale over a piece's cells (um; median e^log_b)."""
    return float(np.median(np.exp(np.clip(pred["log_b"][c], 1, 9)))) if c.any() else float("nan")


def place_unsure(fits, pred, cells, scale=None):
    """Pieces the network reads unsure (piece_error > UNSURE_UM) - a lone frontal cortex half hedged across the midline,
    small bulb pieces flung apart - keep the section's plane, but their turn and position come from their outline:
    the in-plane rigid pose (series scale; turns within OUTLINE_TURN_DEG of its reading x all shifts, FFT on a 50-um
    grid) that puts most of the
    piece on atlas tissue that the section's sure pieces do not already cover (pieces never overlap; face-up
    convention); a mirror across the ML axis is tried too (OUTLINE_MIRROR) and, if clearly better, the piece is placed
    face down (info face_down; its anchoring then maps the image as it lies). Kept only if clearly better than the
    piece's own reading.
    Returns (fits, info per piece: dict(error_um, unsure, placed_by_outline))."""
    errs = [piece_error(pred, c) for _, c in fits]
    info = [{"error_um": round(e, 1), "unsure": bool(e > UNSURE_UM), "placed_by_outline": False} for e in errs]
    sure = [k for k, i in enumerate(info) if not i["unsure"]]
    mk = masks()
    if not OUTLINE_PLACE or mk is None or not sure or len(sure) == len(fits):
        return fits, info
    from scipy import ndimage as ndi
    from scipy.signal import fftconvolve
    cen = cell_centres(cells.shape[0])
    ref = max(sure, key=lambda k: fits[k][1].sum())
    A0 = fits[ref][0]
    e1 = A0[0] / np.linalg.norm(A0[0])
    e2 = A0[1] - (A0[1] @ e1) * e1
    e2 /= np.linalg.norm(e2)
    O = A0[2]
    g = OUTLINE_GRID_UM
    nrm = np.cross(e1, e2)
    mid = np.array([O[0], 4000.0, ML_MID_UM])
    mid = mid - ((mid - O) @ nrm) * nrm
    n = int(16000 / g)
    c0 = np.array([(mid - O) @ e1, (mid - O) @ e2]) - n * g / 2              # grid corner, plane um
    iu, iv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    uv = np.stack([c0[0] + (iu + 0.5) * g, c0[1] + (iv + 0.5) * g], -1).reshape(-1, 2)
    S = _lookup(mk["brain"], O + uv[:, :1] * e1 + uv[:, 1:] * e2).reshape(n, n).astype(np.float32)

    def raster(pts_uv, dil=1):
        ij = np.floor((pts_uv - c0) / g).astype(int)
        ok = ((ij >= 0) & (ij < n)).all(1)
        m = np.zeros((n, n), bool)
        m[ij[ok, 0], ij[ok, 1]] = True
        return ndi.binary_dilation(m, iterations=dil) if dil else m

    def to_uv(A, c):
        q = np.column_stack([cen[c], np.ones(c.sum())]) @ A - O
        return np.column_stack([q @ e1, q @ e2])

    C = np.zeros((n, n), bool)
    for k in sure:
        C |= raster(to_uv(fits[k][0], fits[k][1]))
    out = list(fits)
    for k in sorted((k for k in range(len(fits)) if info[k]["unsure"]), key=lambda k: -fits[k][1].sum()):
        A, c = fits[k]                       # largest first; each placed piece claims its atlas area
        if c.sum() < 8:
            continue
        F_ = (S > 0) & ~C
        rd = max(1, int(round(OUTLINE_SNUG_UM / g)))

        def fit_score(m):
            """(score, share): the share of the piece on free atlas area, less what lands on claimed area or off the
            brain, less OUTLINE_SNUG x the free atlas area within OUTLINE_SNUG_UM around it that it leaves uncovered
            (a piece that fits its place fills it to the atlas outline)."""
            tot = max(1, m.sum())
            ring = ndi.binary_dilation(m, iterations=rd) & ~m
            sc = ((m & F_).sum() - 2 * (m & C).sum() - (m & (S <= 0)).sum() - OUTLINE_SNUG * (ring & F_).sum()) / tot
            return float(sc), float((m & F_).sum() / tot)
        own = raster(to_uv(A, c))
        own_sc, own_score = fit_score(own)
        s_um = scale if scale is not None else section_scale(A0)
        pc = cen[c] - cen[c].mean(0)
        # candidate linear parts (canvas -> plane): the reading's own turn, and - for a piece whose side may be
        # wrong (a lone half reads like either hemisphere) - its mirror across the brain's ML axis (AP / DV kept: the
        # other hemisphere, the piece lying face down); each turned within OUTLINE_TURN_DEG
        Gr = np.array([[A[0] @ e1, A[1] @ e1], [A[0] @ e2, A[1] @ e2]])
        U_, _, Vt_ = np.linalg.svd(Gr)
        G = U_ @ Vt_
        bases = [(G, False)]
        mlv = np.array([e1[2], e2[2]])                                         # the ML direction within the plane
        if OUTLINE_MIRROR and np.linalg.norm(mlv) > 0.5:
            mlv = mlv / np.linalg.norm(mlv)
            bases.append(((np.eye(2) - 2 * np.outer(mlv, mlv)) @ G, True))
        # with a side output: which hemisphere the piece looks like read face up (None: not confident)
        side_x = None
        if "side_aux" in pred:
            ps = float(np.mean(1 / (1 + np.exp(-pred["side_aux"][c]))))
            info[k]["side_p"] = round(ps, 3)
            if abs(ps - 0.5) > SIDE_CONFIDENT:
                side_x = ps > 0.5                                             # True: ML above the midline
        best = {False: (-1e9, None), True: (-1e9, None)}
        for base, mirrored in bases:
            for dl in np.radians(np.arange(-OUTLINE_TURN_DEG, OUTLINE_TURN_DEG + 1, 5)):
                R = np.array([[math.cos(dl), -math.sin(dl)], [math.sin(dl), math.cos(dl)]]) @ base
                p = s_um * pc @ R.T                                           # plane um about the piece center
                lo = np.floor(p.min(0) / g).astype(int)
                ij = np.floor(p / g).astype(int) - lo
                P = np.zeros(tuple(ij.max(0) + 1), bool)
                P[ij[:, 0], ij[:, 1]] = True
                Pb = ndi.binary_dilation(P, iterations=1)
                Pr = np.pad(Pb, rd)
                ring = (ndi.binary_dilation(Pr, iterations=rd) & ~Pr).astype(np.float32)[::-1, ::-1]
                P = Pb.astype(np.float32)
                Pf = P[::-1, ::-1]
                Ff = F_.astype(np.float32)
                if Pf.shape[0] > Ff.shape[0] or Pf.shape[1] > Ff.shape[1]:
                    continue                  # a pose larger than the brain's grid fits nowhere (0.3.0 raised here)
                inF = fftconvolve(Ff, Pf, mode="valid")
                inC = fftconvolve(C.astype(np.float32), Pf, mode="valid")
                inS = fftconvolve(S, Pf, mode="valid")
                inR = fftconvolve(np.pad(Ff, rd), ring, mode="valid")[:inF.shape[0], :inF.shape[1]]
                tot = P.sum()
                sc = (inF - 2 * inC - (tot - inS) - OUTLINE_SNUG * inR) / tot
                if side_x is not None:     # as read: on the side it looks like; mirrored (face down): the other
                    jy, jx = np.meshgrid(np.arange(sc.shape[0]), np.arange(sc.shape[1]), indexing="ij")
                    cu = c0[0] + (jy - lo[0]) * g
                    cv = c0[1] + (jx - lo[1]) * g
                    ml = O[2] + cu * e1[2] + cv * e2[2]
                    sc = np.where((ml > ML_MID_UM) == (side_x != mirrored), sc, -1e9)
                j = np.unravel_index(np.argmax(sc), sc.shape)
                if sc[j] > best[mirrored][0]:
                    best[mirrored] = (float(sc[j]), (R, np.array(j), lo, float(inF[j] / tot)))
        if best[False][1] is None:
            continue
        info[k]["outline_scores"] = {"as_read": round(own_sc, 3), "turned": round(best[False][0], 3),
                                     "mirrored": round(best[True][0], 3) if best[True][1] is not None else None}
        gain = OUTLINE_MIRROR_GAIN if side_x is None else OUTLINE_MIRROR_GAIN_SIDE
        mirrored = (best[True][1] is not None and best[True][1][3] >= OUTLINE_ACCEPT
                    and best[True][0] >= max(best[False][0], own_sc) + gain)
        R, j, lo, share = best[mirrored][1]
        if not mirrored and (share < OUTLINE_ACCEPT or best[False][0] < own_sc + OUTLINE_GAIN):
            C |= own                          # left as read: it still claims where it was read
            continue
        # pose: canvas px x -> plane um  s R (x - xc) + t, with t putting the piece's corner cell lo at grid index j
        xc = cen[c].mean(0)
        t = c0 + (j - lo) * g
        B = np.zeros((3, 3))
        B[0] = s_um * (R[0, 0] * e1 + R[1, 0] * e2)
        B[1] = s_um * (R[0, 1] * e1 + R[1, 1] * e2)
        B[2] = O + t[0] * e1 + t[1] * e2 - xc[0] * B[0] - xc[1] * B[1]
        if mirrored:                          # a face-down placement: kept as it is (face_up would undo it)
            out[k] = (B, c)
            C |= raster(to_uv(B, c))
            info[k].update(placed_by_outline=True, outline_share=round(share, 3), face_down=True)
            continue
        out[k] = (face_up(B), c)
        C |= raster(to_uv(B, c))
        info[k]["placed_by_outline"] = True
        info[k]["outline_share"] = round(share, 3)
    return out, info


def sane_whole(whole, fits):
    """The whole-section placement, or - when the section's pieces lie apart so that one plane over all of them comes
    out distorted (stretched, or at a scale off the pieces') - its largest piece's."""
    if not ASPECT_MAX or len(fits) < 2:
        return whole
    A, _ = max(fits, key=lambda f: f[1].sum())
    r = section_scale(whole) / max(section_scale(A), 1e-9)
    if aspect(whole) > ASPECT_MAX or not (0.8 < r < 1.25):
        return A
    return whole


def make_entries(secs, pieces=True, scale=None, debug=False):
    """Per section after the series step: piece placements, the linear outline fit, the output entry."""
    slices = []
    mk = masks()
    for s in secs:
        own_plane = None
        if "own_ap_c" in s:
            own_plane = {**s["plane"], "ap_c": s["own_ap_c"]}
            # every section stays on the line (DEPTH assumes the slide order; a section far off it is a mounting
            # mistake or a misreading) - flagged, with its own reading kept as the alternative. The olfactory share
            # the network reads vs what the line puts there is reported to help the user judge.
            if mk is not None:
                cen = cell_centres(s["cells"].shape[0])[s["cells"]]
                olf_net = float(_lookup(mk["olfactory"], s["pred"]["ccf"][:, s["cells"]].T).mean())
                A_line = repose(s["pred"], s["plane"], s["cells"], pieces=False)[0][0]
                olf_line = float(_lookup(mk["olfactory"], np.column_stack([cen, np.ones(len(cen))]) @ A_line).mean())
                s["olfactory_net_vs_line"] = (round(olf_net, 3), round(olf_line, 3))
        fits = repose(s["pred"], s["plane"], s["cells"], pieces, scale=scale)
        M = s["M"]                              # image px -> canvas px; canvas px -> CCF is [X, Y, 1] @ A
        to_img = lambda A: np.vstack([M[:2, :2].T @ A[:2], M[:2, 2] @ A[:2] + A[2]])  # noqa: E731
        whole = repose(s["pred"], s["plane"], s["cells"], pieces=False)[0][0]
        fits, pinfo = place_unsure(fits, s["pred"], s["cells"], scale)
        whole = sane_whole(whole, fits)
        if LINEAR_FIT and "raw6" in s:          # nudge each placement so the atlas outline matches the tissue
            from .refine import linear_fit
            plab = np.full(s["cells"].shape, -1, np.int16)
            for i, (_, c) in enumerate(fits):
                plab[c] = i
            M6 = s["M"] @ np.diag([float(s["f6"]), float(s["f6"]), 1.0])
            fits, whole = linear_fit(np.asarray(s["raw6"], np.float32), s["um6"], M6, fits, plab,
                                     1 / (1 + np.exp(-s["pred"]["tissue"])), whole, s["pred"].get("tissue_fine"))
        entry = {"filename": s["name"], "nr": s["nr"] if s["nr"] is not None else s["index"] + 1,
                 "width": s["w"], "height": s["h"],
                 "anchoring": [float(v) for v in anchoring_from_A(to_img(whole), s["w"], s["h"])],
                 "plane": {k: round(float(v), 3) for k, v in s["plane"].items()},
                 "series_outlier": bool(s.get("series_outlier", False)),
                 "error_um": round(piece_error(s["pred"], s["cells"]), 1)}
        entry["unsure"] = bool(entry["error_um"] > UNSURE_UM)
        if "halves_of" in s:
            entry["halves_of"] = s["halves_of"]     # numbers taken as the two halves of one section
        if "missing_before" in s:
            entry["missing_before"] = s["missing_before"]   # sections estimated missing just before this one
        if "own_ap_c" in s:
            entry["own_ap_c"] = round(s["own_ap_c"], 1)
            if "olfactory_net_vs_line" in s:
                entry["olfactory_net_vs_line"] = s["olfactory_net_vs_line"]
            # the other reading, so the user / FathomScan can switch with one click
            alt = place_unsure(repose(s["pred"], own_plane, s["cells"], pieces, scale=scale), s["pred"], s["cells"],
                               scale)[0]
            alt_whole = sane_whole(repose(s["pred"], own_plane, s["cells"], pieces=False)[0][0], alt)
            entry["alternative"] = {"plane": {k: round(float(v), 3) for k, v in own_plane.items()},
                                    "anchoring": [float(v) for v in anchoring_from_A(to_img(alt_whole), s["w"], s["h"])],
                                    "pieces": [{"cells": int(c.sum()), "anchoring": [float(v) for v in
                                                anchoring_from_A(to_img(A), s["w"], s["h"])]} for A, c in alt]}
        entry["pieces"] = [{"cells": int(c.sum()),
                            "anchoring": [float(v) for v in anchoring_from_A(to_img(A), s["w"], s["h"])],
                            **describe_piece(s["pred"]["ccf"][:, c].T, A), **pi} for (A, c), pi in zip(fits, pinfo)]
        if debug:
            lab = np.full(s["cells"].shape, -1, np.int16)
            for i, (_, c) in enumerate(fits):
                lab[c] = i
            entry["_debug"] = {"M": M.tolist(), "piece_cells": lab.tolist(),
                               "tissue_p": np.round(1 / (1 + np.exp(-s["pred"]["tissue"])), 2).tolist(),
                               "net_inbrain": (_lookup(mk["brain"], np.moveaxis(s["pred"]["ccf"], 0, -1)).astype(int).tolist()
                                               if mk is not None else None),
                               "conf_log_b": float(np.median(s["pred"]["log_b"][s["cells"]]))}
            c, ce = s["pred"]["ccf"], s["cells"]
            jx = np.linalg.norm(c[:, :, 1:] - c[:, :, :-1], axis=0)[ce[:, 1:] & ce[:, :-1]]
            jy = np.linalg.norm(c[:, 1:, :] - c[:, :-1, :], axis=0)[ce[1:, :] & ce[:-1, :]]
            j = np.concatenate([jx, jy])
            free = repose(s["pred"], s["plane"], s["cells"], pieces, scale=None)
            entry["_debug"]["piece_scales"] = {"series": scale, "free": [round(section_scale(A), 2) for A, _ in free],
                                               "cells": [int(c.sum()) for _, c in free]}
            entry["_debug"]["jumps_um"] = {"p50": float(np.median(j)), "p99": float(np.percentile(j, 99)),
                                           "max": float(j.max()),
                                           **{f"n_over_{t}": int((j > t).sum()) for t in (200, 250, 300, 350)}}
        entry["_index"] = s["index"]
        slices.append(entry)
    return slices


def default_workers(n_sections):
    """Processes for a folder: 2 on 4-11 CPU threads, one per 4 threads beyond, at most 4, and at least 4 sections
    each (a worker's start-up is ~1 s and ~300 MB). The network gains little beyond ~4 threads per pass and the rest
    of the work is single-threaded, so processes beat threads. On an i9-14900KF, 63 sections, s/section:
    32 threads 1 worker 0.39 / 4 workers 0.19; held to 8 threads 0.30 / 2 x 4 threads 0.24; to 4 threads 0.43 /
    2 x 2 threads 0.35."""
    n = cpu_count()
    from . import device as dev
    if dev.likely(DEVICE) == "cuda":
        # the network is on the GPU and a process is one CPU thread of image work: one per two CPU threads, at most
        # 8 (each holds ~0.4 GB of GPU memory). RTX 5090 + 24 threads, the same 63 sections, s/section: 1 process
        # 0.23, 4 0.09, 8 0.08 (on the CPU: 4 processes 0.14)
        w = min(8, max(1, n // 2))
    else:
        w = 1 if n < 4 else min(4, max(2, n // 4))
    return max(1, min(w, n_sections // 4))


def _settings():
    """This module's and refine's plain settings (upper-case names), for worker processes."""
    from . import refine
    out = {}
    for mod in (__name__, refine.__name__):
        m = sys.modules[mod]
        out[mod] = {k: v for k, v in vars(m).items() if k.isupper() and not k.startswith("_") and isinstance(v, (bool, int, float, str, tuple, Path))}
    return out


def _init_worker(settings, threads, folder=None):
    from . import refine  # noqa: F401
    for mod, kv in settings.items():
        for k, v in kv.items():
            setattr(sys.modules[mod], k, v)
    global _WORKER_THREADS
    _WORKER_THREADS = threads
    _MASK_DIR[0] = folder


_WORKER_THREADS = 0


def _read_sections_w(args):
    files, um_per_px, ensemble, upright, models = args
    return read_sections(files, um_per_px, _WORKER_THREADS, ensemble, upright, models)


def _make_entries_w(args):
    return make_entries(*args)


_HELD: list = []         # in a worker process: the sections it read, kept for its fits


def _read_held_w(args):
    """Read a share of a folder and keep the sections here: only what the series step needs goes to the main
    process (a section is ~5 MB with its 6-um copy; sending each there and back cost more than its fits)."""
    global _HELD
    _HELD = _read_sections_w(args)
    return [{"file": s["file"], "name": s["name"], "nr": s["nr"], "plane": s["plane"], "device": s.get("device"),
             **_summary(s)} for s in _HELD]


def _fit_held_w(args):
    """make_entries on the sections kept by _read_held_w, with what the series step made of them."""
    global _HELD
    after, pieces, scale, debug = args
    secs, _HELD = _HELD, []
    assert len(secs) == len(after) and all(s["name"] == u["name"] for s, u in zip(secs, after))
    for s, u in zip(secs, after):
        s.pop("file", None)
        s.update({k: v for k, v in u.items() if not k.startswith("_") and k not in ("file", "device")})
    return make_entries(secs, pieces, scale, debug)


def _folder_in_workers(files, um_per_px, ensemble, upright, mfolder, workers, threads, step):
    """The reading, the series step (step(light sections) -> scale) and the fits of place_folder, each section
    staying in the process that read it: one single-process pool per share of the files."""
    from concurrent.futures import ProcessPoolExecutor
    t = threads or max(1, min(4, cpu_count() // workers))
    init = (_settings(), t, str(mfolder))
    pools = [ProcessPoolExecutor(1, initializer=_init_worker, initargs=init) for _ in range(workers)]
    try:
        chunks = [files[k::workers] for k in range(workers)]
        jobs = [p.submit(_read_held_w, (c, um_per_px, ensemble, upright, str(mfolder))) for p, c in zip(pools, chunks)]
        parts = [j.result() for j in jobs]
        order = {p: i for i, p in enumerate(files)}
        light = sorted((s for part in parts for s in part), key=lambda s: order[s["file"]])
        scale, pieces, debug = step(light)
        for i, s in enumerate(light):
            s["index"] = i
        jobs = [p.submit(_fit_held_w, (part, pieces, scale, debug)) for p, part in zip(pools, parts)]
        slices = sorted((e for j in jobs for e in j.result()), key=lambda e: e.pop("_index"))
    finally:
        for p in pools:
            p.shutdown(wait=False, cancel_futures=True)
    return light, slices


def _worker_pool(n, threads, folder=None):
    from concurrent.futures import ProcessPoolExecutor
    t = threads or max(1, min(4, cpu_count() // n))
    return ProcessPoolExecutor(n, initializer=_init_worker, initargs=(_settings(), t, folder))


def series_step(secs, series="rules", outlier_ap=500.0, share_scale=True, direction=0, spacing_um=0.0):
    """The series step on read sections (in place): one cutting angle and AP on the series' curve, sections far off
    it flagged; returns the series' shared in-plane scale (or None)."""
    if series not in ("rules", "none"):
        raise ValueError(f"series must be 'rules' or 'none', not {series!r}")
    numbered = [s for s in secs if s["nr"] is not None]
    if series != "none" and len(numbered) >= 3:
        numbered.sort(key=lambda s: s["nr"])
        pl = np.array([[s["plane"]["ap_c"], s["plane"]["ml_tilt"], s["plane"]["dv_tilt"]] for s in numbered])
        r = rule_planes(pl, series_positions(numbered), direction=direction, spacing_um=spacing_um)
        for s, o, q in zip(numbered, r, pl):
            s["plane"] = {"ap_c": float(o[0]), "ml_tilt": float(o[1]), "dv_tilt": float(o[2])}
            # every section stays on the series line; one whose own reading is far off it is only flagged
            # (mounted out of order, a piece from another section, or a misreading - worth a look)
            if outlier_ap is not None and abs(q[0] - o[0]) > outlier_ap:
                s["series_outlier"] = True
                s["own_ap_c"] = float(q[0])
    # one in-plane scale for the series (tissue shrinks alike through a series; the median of the larger sections),
    # used to fit small pieces rigidly
    scale = None
    if share_scale and series != "none":
        big = [s for s in secs if (s["_cells"] if "_cells" in s else s["cells"].sum()) >= 300]
        if len(big) >= 3:
            # each section's scale from its pieces (size-weighted median, as the label-free scale): one plane over a
            # section whose pieces lie apart comes out shrunk, and a damaged series' small pieces were then fitted at
            # that scale (hemispheres apart in a series: 717 -> 231 um median; test set unchanged)
            scale = float(np.median([s["_scale"] if "_scale" in s else piece_scale_turn(s["pred"], s["cells"])[0]
                                     for s in big]))
    return scale


def _entries(secs, pieces, scale, debug, workers, threads, folder):
    for i, s in enumerate(secs):
        s["index"] = i
    if workers > 1 and len(secs) > 1:
        pool = _worker_pool(workers, threads, str(folder))
        parts = pool.map(_make_entries_w, [(secs[j::workers], pieces, scale, debug) for j in range(workers)])
        slices = sorted((e for part in parts for e in part), key=lambda e: e.pop("_index"))
        pool.shutdown()
    else:
        slices = make_entries(secs, pieces, scale, debug)
        for e in slices:
            e.pop("_index")
    return slices


def _device_of(secs):
    """The device the sections were read on ("cuda" if any was: its coordinates differ slightly from the CPU's)."""
    return "cuda" if any(s.get("device") == "cuda" for s in secs) else "cpu"


def _result(slices, series, direction, spacing_um, device="cpu"):
    return {"target": "ABA_Mouse_CCFv3_2017_25um.cutlas", "aligner": f"DEPTH {_version()}",
            "depth": {"version": _version(), "model_version": MODEL_VERSION,
                      "stage_a_sha256": FILES["stage_a.onnx"][1], "linear_fit": bool(LINEAR_FIT), "device": device,
                      "series": series, "direction": direction, "spacing_um": spacing_um},
            "slices": slices}


def _version():
    from . import __version__
    return __version__


def read_image(img, um_per_px=None, upright=True, threads=0, ensemble=False, models=None):
    """DEPTH's reading of one section image - the slow part of placing it (the network), done once: what
    place_readings() then places, alone or with the rest of its series. Same arguments as place_images(). A
    reading is a dict of numpy arrays (with a ~6-um copy of the image for the outline fit): it can be kept (pickled)
    and placed later, by this DEPTH version and network only. Safe to call from several threads at once (they share
    one network)."""
    folder = _models(models)
    _MASK_DIR[0] = folder
    r = read_section(_prepare(img, um_per_px), um_per_px, stage_a(folder, threads, ensemble), upright)
    r["depth"] = {"version": _version(), "model_version": MODEL_VERSION, "ensemble": bool(ensemble),
                  "linear_fit": bool(LINEAR_FIT)}
    return r


def place_readings(readings, series="rules", direction=0, spacing_um=0.0, pieces=True, outlier_ap=500.0,
                   share_scale=True, names=None, models=None, debug=False, workers=1, threads=0, linear_fit=None):
    """Place sections from their readings (read_image): {section number: reading}. The series step, the outline fit
    and the output are place_images()'s - from the same readings, the same placements to the last bit. `workers` > 1:
    the per-section fits (the outline fit is most of the time) in that many processes. `linear_fit`: False skips the
    outline fit for this call (a quick look at the placements), None keeps LINEAR_FIT."""
    global LINEAR_FIT
    folder = _models(models)
    secs = []
    for k, (nr, r) in enumerate(readings.items()):
        made = r.get("depth", {})
        if made.get("version", _version()) != _version() or made.get("model_version", MODEL_VERSION) != MODEL_VERSION:
            raise ValueError(f"section {nr}: read by DEPTH {made.get('version')} / network "
                             f"{made.get('model_version')}, not this {_version()} / {MODEL_VERSION}: read it again")
        s = {key: v for key, v in r.items() if key != "depth"}
        s["nr"] = nr
        s["name"] = (names or {}).get(nr) or (f"section_s{int(nr):03d}.png" if nr is not None else f"section_{k + 1}")
        secs.append(s)
    with _PLACE_LOCK:                           # the masks folder is a module global for the series step and fits
        _MASK_DIR[0] = folder
        was = LINEAR_FIT
        LINEAR_FIT = was if linear_fit is None else bool(linear_fit)
        try:
            scale = series_step(secs, series, outlier_ap, share_scale, direction, spacing_um)
            slices = _entries(secs, pieces, scale, debug, workers, threads, folder)
            res = _result(slices, series, direction, spacing_um, _device_of(secs))
        finally:
            LINEAR_FIT = was
    return res


def place_images(images, um_per_px=None, series="rules", direction=0, spacing_um=0.0, threads=0, pieces=True,
                 ensemble=False, upright=True, outlier_ap=500.0, share_scale=True, progress=None, models=None,
                 names=None, debug=False, workers=1):
    """Place sections given as images in memory.

    images      {section number: 2-D array} (or a list, numbered 1, 2, ...): one section per image, any size,
                8/16-bit or float, fluorescence or brightfield; a section may lie at any angle and in pieces
    um_per_px   the images' pixel size: one value, {number: value}, or None (estimated label-free: 3 passes)
    series      "rules": one cutting angle for the series and AP on a robust curve through the section numbers
                (sections far off it are flagged, see the README); "none": each section on its own
    direction   +1 / -1 if the numbers are known to run toward posterior (+1: section 1 at the front) / anterior
    spacing_um  the distance between consecutive section numbers, if known (a straight line of that slope)
    progress    progress(done, total), called after each section is read
    models      the model folder (default: models_dir())
    names       {number: file name} for the output (default section_sNNN.png)
    debug       also return, per section, the original-px -> canvas-px matrix and the piece of every canvas cell
    workers     processes for the per-section fits (place_readings)

    Returns {"slices": [...], ...} as written by the command line (QuickNII JSON plus DEPTH's fields)."""
    if not isinstance(images, dict):
        images = {i + 1: im for i, im in enumerate(images)}
    readings = {}
    for k, (nr, img) in enumerate(images.items()):
        upx = um_per_px.get(nr) if isinstance(um_per_px, dict) else um_per_px
        readings[nr] = read_image(img, upx, upright, threads, ensemble, models)
        if progress:
            progress(k + 1, len(images))
    return place_readings(readings, series, direction, spacing_um, pieces, outlier_ap, share_scale, names, models,
                          debug, workers, threads)


def place_folder(folder, um_per_px=None, series="rules", threads=0, pieces=True, ensemble=False, upright=True,
                 debug=False, share_scale=True, outlier_ap=500.0, workers=1, direction=0, spacing_um=0.0,
                 models=None):
    """Place every image in `folder` (section numbers from the names: ..._s012.png; unnumbered or repeated
    numbers: in name order, each on its own). `workers` > 1: sections are read and fitted in that many processes
    (None: default_workers)."""
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    mfolder = _models(models)
    if workers is None:
        workers = default_workers(len(files))
    keys = [section_number(p.name) for p in files]
    renumber = any(k is None for k in keys) or len(set(keys)) < len(keys)
    if renumber:
        series = "none"

    def step(secs):
        if renumber:
            for i, s in enumerate(secs):
                s["nr"] = i + 1
        return series_step(secs, series, outlier_ap, share_scale, direction, spacing_um), pieces, debug

    if workers > 1 and CLEAN_INPUT is None and len(files) > 1:
        secs, slices = _folder_in_workers(files, um_per_px, ensemble, upright, mfolder, workers, threads, step)
    else:
        secs = read_sections(files, um_per_px, threads, ensemble, upright, mfolder)
        with _PLACE_LOCK:
            _MASK_DIR[0] = mfolder
            scale = step(secs)[0]
            for s in secs:
                s.pop("file", None)
            slices = _entries(secs, pieces, scale, debug, workers, threads, mfolder)
    res = _result(slices, series, direction, spacing_um, _device_of(secs))
    res["name"] = folder.name
    return res


def main(argv=None):
    import argparse
    from .models import download_model
    global LINEAR_FIT, DEVICE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--um-per-px", type=float, default=None)
    ap.add_argument("--series", choices=["rules", "none"], default="rules")
    ap.add_argument("--direction", type=int, choices=[-1, 0, 1], default=0,
                    help="+1: section 1 is the front (numbers run toward posterior); -1: the back; 0: unknown")
    ap.add_argument("--spacing-um", type=float, default=0.0, help="distance between consecutive section numbers")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads per process (0: automatic)")
    ap.add_argument("--workers", type=int, default=0,
                    help="processes (0: one per 4 CPU threads, up to 4; on a GPU one per 2, up to 8)")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default=None,
                    help="where the networks run (default: $DEPTH_DEVICE or cpu); cuda needs onnxruntime-gpu and "
                         "onnx, auto uses the GPU when it can; GPU placements differ slightly from the CPU's")
    ap.add_argument("--no-pieces", action="store_true")
    ap.add_argument("--no-upright", action="store_true", help="skip turning sections upright before the final pass")
    ap.add_argument("--no-linear-fit", action="store_true",
                    help="skip the linear outline fit (placements as read from the network and the series step)")
    ap.add_argument("--models", default=None, help="model folder (default ~/.depth/models/<version>)")
    ap.add_argument("--download", action="store_true", help="download the model files and exit")
    ap.add_argument("--from", dest="source", default=None,
                    help="with --download: install from this local copy of the release instead (offline)")
    a = ap.parse_args(argv)
    if a.download:
        kw = {"base_url": a.source} if a.source else {}
        folder = download_model(lambda d, t: print(f"\r{d / 1e6:.0f} / {t / 1e6:.0f} MB", end=""), **kw)
        print("\nmodel in", folder)
        return
    if not a.folder or not a.out:
        ap.error("FOLDER and --out are needed (or --download)")
    LINEAR_FIT = not a.no_linear_fit
    if a.device:
        DEVICE = a.device
    res = place_folder(a.folder, a.um_per_px, a.series, a.threads, not a.no_pieces, upright=not a.no_upright,
                       workers=a.workers or None, direction=a.direction, spacing_um=a.spacing_um, models=a.models)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"placed {len(res['slices'])} sections -> {a.out}")
