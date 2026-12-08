"""DEPTH's linear outline fit: after the series step, each placement (and the whole section's) is nudged - in-plane
shift, turn and scale, and depth - so that the atlas brain outline matches the tissue edge. Tissue = the automatic
mask, corrected where the network's own fine tissue output disagrees by a substantial region (not on brightfield
slides, and not when it would change the tissue wholesale). Placements stay linear (QuickNII anchorings).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from . import place as P

NEAR_UM = 300.0              # overshoot counts atlas outside the tissue within this (um) of the atlas outline
SEG_THICK_UM, SEG_AMIN_MM2 = 24.0, 0.0108


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def learned_mask(raw, um_per_px, shape, cxy, tissue_fine=None):
    """The learned tissue mask on the working grid (`shape`, canvas px of its pixels `cxy`): the network's own
    canvas-resolution tissue output, or None without it. Brightfield slides: None (learned on fluorescence)."""
    if tissue_fine is None:
        return None
    border = np.concatenate([raw[:5].ravel(), raw[-5:].ravel(), raw[:, :5].ravel(), raw[:, -5:].ravel()])
    if np.median(border) > raw.mean():
        return None
    v = ndi.map_coordinates(np.asarray(tissue_fine, np.float32), [cxy[:, 1] - 0.5, cxy[:, 0] - 0.5], order=1,
                            mode="nearest")
    return (v > 0).reshape(shape)


SEG_MAX_CHANGE = 0.15        # a learned mask that would change more of the tissue than this is not trusted


def hybrid(auto, seg, r_px, amin_px):
    out = auto.copy()
    for diff, val in ((seg & ~auto, True), (auto & ~seg, False)):
        d = ndi.binary_opening(diff, structure=_disk(r_px)) if r_px else diff
        lab, n = ndi.label(d)
        if n:
            sz = np.bincount(lab.ravel())
            keep = sz >= amin_px
            keep[0] = False
            out[ndi.binary_dilation(keep[lab], structure=_disk(max(1, r_px))) & diff] = val
    if (out ^ auto).sum() > SEG_MAX_CHANGE * max(1, auto.sum()):
        return auto          # a wholesale disagreement: the segmenter is out of its depth here
    return out


# ------------------------------------------------------------------------------------------- linear outline fit

LINEAR_WEIGHT = 0.3
LINEAR_MAXITER = 60
LIN_WORK_UM = 40.0           # the linear fit's grid (20 um: 2-3x the time, same accuracy on the corrected lab outlines)
LIN_BAND_UM = 450.0          # only pixels this close to the tissue edge are re-read per try
LINEAR_PRIOR = (150.0, 3.0, 0.05, 100.0)        # shift um, rotation deg, log-scale, depth um
_CHECK = None                # debug: a list collects (fast, exact, exact over, fast band over, depth) per try
LIN_DEPTHS = (-150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0)   # depth nudges with their own outline distance map
LIN_XATOL, LIN_FATOL = 10.0, 0.02     # Nelder-Mead stop: simplex size (um; deg and log-scale always within), cost change
LIN_RECENTER = False         # a second round with the maps re-made at the first round's result
LIN_DEPTHS2 = (-50.0, -25.0, 0.0, 25.0, 50.0)
LIN_MAXITER2 = 30


def linear_fit(raw, um_per_px, M, fits, piece_cells, tissue_p, whole=None, tissue_fine=None):
    """Per piece (and the whole-section fit), a similarity + depth nudge of the placement so the atlas outline matches
    the tissue: Nelder-Mead on free-edge overshoot + missed tissue (um of tissue edge) + LINEAR_WEIGHT x a Gaussian
    prior. Placements stay linear (A: canvas px -> CCF um). raw at um_per_px, M: raw px -> canvas px.
    Returns (new fits, new whole)."""
    from scipy.optimize import minimize
    mk = P.masks()
    if mk is None or not fits:
        return fits, whole
    f = max(1, int(round(LIN_WORK_UM / um_per_px)))
    h, w = (raw.shape[0] // f) * f, (raw.shape[1] // f) * f
    if h == 0 or w == 0:                # the whole image smaller than one grid cell: no outline to fit
        return fits, whole
    small = raw[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
    um = f * um_per_px
    shape = small.shape
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    xy = np.column_stack([(xs.ravel() + 0.5) * f, (ys.ravel() + 0.5) * f])          # raw px
    cxy = xy @ M[:2, :2].T + M[:2, 2]
    n = piece_cells.shape[0]
    pc = np.asarray(piece_cells)
    _, (iy, ix) = ndi.distance_transform_edt(pc < 0, return_indices=True)
    near = pc[iy, ix]
    ci = np.clip((cxy / P.STRIDE).astype(int), 0, n - 1)
    piece = near[ci[:, 1], ci[:, 0]]
    g = P.to_fluor(small)
    T = P.tissue_mask(g)
    cc = cxy / P.STRIDE - 0.5
    tp = ndi.map_coordinates(np.asarray(tissue_p, float), [cc[:, 1], cc[:, 0]], order=1, mode="constant").reshape(shape)
    T &= ndi.binary_dilation(tp > 0.5, iterations=max(1, int(round(50.0 / um))))
    lab, k = ndi.label(T)
    if k > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        T = (sz >= 0.02 * sz.sum())[lab]
    sg = learned_mask(raw, um_per_px, shape, cxy, tissue_fine)
    if sg is not None:
        T = hybrid(T, sg, max(1, round(SEG_THICK_UM / um)), max(1, round(SEG_AMIN_MM2 * 1e6 / um ** 2)))
    if T.sum() < 50:
        return fits, whole
    edge_all = T & ~ndi.binary_erosion(T)
    dTs = ndi.distance_transform_edt(~T) - ndi.distance_transform_edt(T)       # signed distance to the tissue edge
    near_px = NEAR_UM / um
    Minv = np.linalg.inv(M)
    pu, pd, ps, pa = LINEAR_PRIOR

    def fit_one(A, sel, depths=None, prior0=np.zeros(5), maxiter=None, steps=(60.0, 60.0, 2.0, 0.03, 50.0)):
        """One Nelder-Mead round around A; returns (A', the nudge p). prior0: the nudge already made (the prior is on
        the total)."""
        depths = LIN_DEPTHS if depths is None else depths
        if sel.sum() < 30:
            return A, np.zeros(5)
        pts = cxy[sel]
        region_full = np.zeros(shape, bool)
        region_full.ravel()[sel] = True
        edge = max(1, (edge_all & region_full).sum())
        # work in the piece's bounding box (+ the overshoot reach): the distance maps are the costly part
        rr, cc_ = np.nonzero(region_full)
        pad = int(near_px) + 3
        y0, y1 = max(0, rr.min() - pad), min(shape[0], rr.max() + pad + 1)
        x0, x1 = max(0, cc_.min() - pad), min(shape[1], cc_.max() + pad + 1)
        region = region_full[y0:y1, x0:x1]
        Tb = T[y0:y1, x0:x1]
        lin = (np.nonzero(sel)[0] // shape[1] - y0) * (x1 - x0) + (np.nonzero(sel)[0] % shape[1] - x0)
        # pixels far from the tissue edge keep their atlas status for any small nudge: read them once
        band = (np.abs(dTs.ravel()[sel]) * um) < LIN_BAND_UM
        # overshoot = atlas outside the tissue within NEAR_UM (in plane) of the atlas outline, missed = tissue outside the
        # atlas. The outline's distance map is made at the start placement for a few depth nudges (the atlas outline
        # changes with depth, most near the frontal pole) and moved with each try's shift/turn/scale; the atlas mask
        # itself is read exactly
        nrm = np.cross(A[0], A[1])
        nrm = nrm / (np.linalg.norm(nrm) + 1e-9)
        ph = np.column_stack([pts, np.ones(len(pts))])
        hb, wb = region.shape
        D0 = []
        for dd in depths:
            Bd = np.zeros(region.shape, bool)
            Bd.ravel()[lin] = P._lookup(mk["brain"], ph @ (A + np.outer([0, 0, 1], dd * nrm)))
            D0.append(ndi.distance_transform_edt(Bd | ~region) < near_px)
            if dd == 0:
                B0 = Bd
        near0 = D0[list(depths).index(0)]
        D0 = np.stack(D0).ravel()
        Tl = Tb.ravel()[lin]
        const = (np.count_nonzero(B0.ravel()[lin[~band]] & ~Tl[~band] & near0.ravel()[lin[~band]])
                 + np.count_nonzero(Tl[~band] & ~B0.ravel()[lin[~band]]))
        ph_b, T_b, xy_b = ph[band], Tl[band], np.column_stack([xy[sel][band], np.ones(int(band.sum()))])
        nT_b = ~T_b
        P._lookup(mk["brain"], ph_b[:1] @ A)
        _, flat, hi, st3 = P._PADDED[id(mk["brain"])]
        hi32, st32 = hi.astype(np.int32), st3.astype(np.int32)
        qhi = np.array([wb - 1, hb - 1], np.int32)
        dstep = depths[1] - depths[0]
        c_raw = xy[sel].mean(0)

        def similarity(p):
            tx, ty, th, ls, d = p
            s, t = math.exp(ls), np.array([tx, ty]) / um_per_px
            R = s * np.array([[math.cos(math.radians(th)), -math.sin(math.radians(th))],
                              [math.sin(math.radians(th)), math.cos(math.radians(th))]])
            S = np.eye(3)
            S[:2, :2] = R
            S[:2, 2] = c_raw - R @ c_raw + t
            return S

        def placed(p, S=None):
            S = similarity(p) if S is None else S
            K = M @ S @ Minv                                  # canvas -> canvas
            A2 = K.T @ A
            A2[2] = A2[2] + p[4] * nrm
            return A2

        def cost(p):
            S = similarity(p)
            G = placed(p, S) / 25.0                                # CCF voxel (+1: the padded copy) per band pixel
            G[2] += 1.0
            idx = (ph_b @ G).astype(np.int32)
            # clipped by maximum then minimum: the same integers as np.clip, whose wrapper cost more than the fit's
            # every other step (1.9 of 3.2 s over a 47-section series)
            np.maximum(idx, 0, out=idx)
            np.minimum(idx, hi32, out=idx)
            inb = flat[idx @ st32]
            k = min(len(depths) - 1, max(0, int(round((p[4] - depths[0]) / dstep))))
            Q = np.zeros((3, 2))                                   # where the start atlas was, on the bbox grid
            Q[:2] = S[:2, :2].T / f
            Q[2] = S[:2, 2] / f - np.array([x0, y0])
            q = (xy_b @ Q).astype(np.int32)
            np.maximum(q, 0, out=q)
            np.minimum(q, qhi, out=q)
            nearb = D0[k * hb * wb + q[:, 1] * wb + q[:, 0]]
            mo = const + np.count_nonzero(inb & nT_b & nearb) + np.count_nonzero(T_b & ~inb)
            if _CHECK is not None:
                B = np.zeros(region.shape, bool)
                B.ravel()[lin] = P._lookup(mk["brain"], ph @ placed(p, S))
                dB = ndi.distance_transform_edt(B | ~region)
                _CHECK.append((mo, int((B & ~Tb & (dB < near_px)).sum() + (Tb & ~B & region).sum()),
                               int((B & ~Tb & (dB < near_px)).sum()), int(np.count_nonzero(inb & nT_b & nearb)), *p, len(fits)))
            tx, ty, th, ls, d = p + prior0
            pr = ((tx * tx + ty * ty) / pu ** 2 + (th / pd) ** 2 + (ls / ps) ** 2 + (d / pa) ** 2) / 2
            return mo * um / edge / 100.0 + LINEAR_WEIGHT * pr

        p0 = np.zeros(5)
        simplex = np.array([p0] + [p0 + np.eye(5)[i] * st for i, st in enumerate(steps)])
        r = minimize(cost, p0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": maxiter or LINEAR_MAXITER,
                                                              "xatol": LIN_XATOL, "fatol": LIN_FATOL})
        return (placed(r.x), r.x) if r.fun < cost(p0) else (A, np.zeros(5))

    def fit_piece(A, sel):
        # the outline maps are exact only at the start placement: a second, short round re-made at the first's result
        A1, p1 = fit_one(A, sel)
        if not LIN_RECENTER or not p1.any():
            return A1
        return fit_one(A1, sel, LIN_DEPTHS2, p1, LIN_MAXITER2, (20.0, 20.0, 0.7, 0.01, 20.0))[0]

    keep_hand = lambda A0, A1: P.face_up(A1) if P.is_face_up(A0) else A1      # noqa: E731 (a face-down piece stays)
    new = [(keep_hand(A, fit_piece(A, piece == k)), c) for k, (A, c) in enumerate(fits)]
    if whole is not None:
        # one piece: the whole-section placement is that piece's (re-fitting it would only repeat the work)
        whole = new[0][0] if len(new) == 1 else P.face_up(fit_piece(whole, np.ones(len(xy), bool)))
    return new, whole
