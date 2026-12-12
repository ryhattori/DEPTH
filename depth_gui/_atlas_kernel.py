"""The compiled inner loops of the atlas features (numba): atlas.py's, the registration window's pictures,
the 3-D explorer's.

Imported only through atlas._kernels(), and only where numba is installed; without it the same work is done
with numpy (and scipy), and tests/test_atlas_fast.py holds the two to the same result, to the last bit. Each
loop does the numpy path's arithmetic in its precision and order (float64 for coordinates, float32 where the
pictures are float32; no fast-math), so a point on a voxel's edge lands in the same voxel either way and a
pixel's color is the same byte. Sums are exact (whole numbers) or made in the numpy path's order; minima,
maxima and order statistics are exact anyway. Serial and GIL-free: callers may run several at once.
"""

from __future__ import annotations

import numpy as np  # noqa: F401 - the arrays numba compiles for
from numba import njit


@njit(nogil=True, cache=True)
def plane_labels(ann, res, c, u, v, xs, ys, mid, labels, hemi):
    """The atlas label under each point of a flat placement's grid of section points: point (xs[q], ys[r])
    is the atlas point (c + xs[q] * u) + ys[r] * v, its voxel floor(point / res) - 0 outside the volume -
    and hemi[r, q] is +1 where that point is at or left of the midline `mid` (ML), -1 otherwise."""
    n0, n1, n2 = ann.shape
    for r in range(ys.shape[0]):
        y = ys[r]
        for q in range(xs.shape[0]):
            x = xs[q]
            p0 = (c[0] + x * u[0]) + y * v[0]
            p1 = (c[1] + x * u[1]) + y * v[1]
            p2 = (c[2] + x * u[2]) + y * v[2]
            f0, f1, f2 = p0 / res[0], p1 / res[1], p2 / res[2]
            lab = 0
            if f0 >= 0.0 and f0 < n0 and f1 >= 0.0 and f1 < n1 and f2 >= 0.0 and f2 < n2:
                lab = ann[int(f0), int(f1), int(f2)]
            labels[r, q] = lab
            hemi[r, q] = 1 if p2 >= mid else -1


@njit(nogil=True, cache=True)
def grid_labels(ann, res, c, u, v, gx, gy, mid, labels, hemi):
    """plane_labels() for section points given one by one (gx[r, q], gy[r, q]) - a landmark warp's."""
    n0, n1, n2 = ann.shape
    for r in range(gx.shape[0]):
        for q in range(gx.shape[1]):
            x = gx[r, q]
            y = gy[r, q]
            p0 = (c[0] + x * u[0]) + y * v[0]
            p1 = (c[1] + x * u[1]) + y * v[1]
            p2 = (c[2] + x * u[2]) + y * v[2]
            f0, f1, f2 = p0 / res[0], p1 / res[1], p2 / res[2]
            lab = 0
            if f0 >= 0.0 and f0 < n0 and f1 >= 0.0 and f1 < n1 and f2 >= 0.0 and f2 < n2:
                lab = ann[int(f0), int(f1), int(f2)]
            labels[r, q] = lab
            hemi[r, q] = 1 if p2 >= mid else -1



@njit(nogil=True, cache=True)
def _drawn(v0, v1, v2, r, q, edge, lab, idx, lut, draw, regions, keep, line_add, a_keep, a_mul, edge_keep,
           edge_add, sel, ring, has_sel, sel_keep, sel_add):
    """One pixel's color (v0, v1, v2, float32) with the atlas drawn over it as atlaswindow.overlay() works it
    out in float32: regions filled (a_keep * v + a_mul * lut[idx]) where lab > 0, then outlines (edge_keep * v
    + edge_add over regions; keep * v + line_add otherwise), then a picked-out region (sel_keep * v + sel_add)
    and its ring (white)."""
    if draw:
        if regions:
            if lab[r, q] > 0:
                k = idx[r, q]
                v0 = a_keep * v0 + a_mul * lut[k, 0]
                v1 = a_keep * v1 + a_mul * lut[k, 1]
                v2 = a_keep * v2 + a_mul * lut[k, 2]
            if edge[r, q]:
                v0 = edge_keep * v0 + edge_add
                v1 = edge_keep * v1 + edge_add
                v2 = edge_keep * v2 + edge_add
        elif edge[r, q]:
            v0 = keep * v0 + line_add[0]
            v1 = keep * v1 + line_add[1]
            v2 = keep * v2 + line_add[2]
    if has_sel:
        if sel[r, q]:
            v0 = sel_keep * v0 + sel_add[0]
            v1 = sel_keep * v1 + sel_add[1]
            v2 = sel_keep * v2 + sel_add[2]
        if ring[r, q]:
            v0 = np.float32(255.0)
            v1 = np.float32(255.0)
            v2 = np.float32(255.0)
    return v0, v1, v2


@njit(nogil=True, cache=True)
def _byte(v):
    """A float32 color value as the uint8 it is shown as: clipped to 0-255, truncated."""
    return np.uint8(min(max(v, np.float32(0.0)), np.float32(255.0)))


@njit(nogil=True, cache=True)
def overlay_pixels(grey, out, edge, lab, idx, lut, draw, regions, keep, line_add, a_keep, a_mul,
                   edge_keep, edge_add, sel, ring, has_sel, sel_keep, sel_add):
    """The atlas drawn over a gray image into out (h, w, 3 uint8): each pixel as _drawn() works it out,
    clipped and truncated to uint8."""
    h, w = grey.shape
    for r in range(h):
        for q in range(w):
            g = np.float32(grey[r, q])
            v0, v1, v2 = _drawn(g, g, g, r, q, edge, lab, idx, lut, draw, regions, keep, line_add, a_keep,
                                a_mul, edge_keep, edge_add, sel, ring, has_sel, sel_keep, sel_add)
            out[r, q, 0] = _byte(v0)
            out[r, q, 1] = _byte(v1)
            out[r, q, 2] = _byte(v2)


@njit(nogil=True, cache=True)
def composite_pixels(imgs, lo, den, cols, out, hh, ww, edge, lab, idx, lut, draw, regions, keep, line_add,
                     a_keep, a_mul, edge_keep, edge_add, sel, ring, has_sel, sel_keep, sel_add):
    """atlaswindow.composite() and overlay() in one pass, into out (h, w, 3 uint8): each channel c of imgs
    (n, h, w float32) less lo[c], over den[c], clipped to 0-1 and times its color cols[c], the channels added
    in order and clipped to 0-255 - in float32, as numpy works it out - then the atlas drawn over the pixels its
    labels cover (rows < hh, columns < ww) as _drawn() does, clipped and truncated."""
    n, h, w = imgs.shape
    zero, one, top = np.float32(0.0), np.float32(1.0), np.float32(255.0)
    for r in range(h):
        for q in range(w):
            v0 = zero
            v1 = zero
            v2 = zero
            for c in range(n):
                t = (imgs[c, r, q] - lo[c]) / den[c]
                t = min(max(t, zero), one)
                if c == 0:
                    v0 = t * cols[c, 0]
                    v1 = t * cols[c, 1]
                    v2 = t * cols[c, 2]
                else:
                    v0 = v0 + t * cols[c, 0]
                    v1 = v1 + t * cols[c, 1]
                    v2 = v2 + t * cols[c, 2]
            v0 = min(max(v0, zero), top)
            v1 = min(max(v1, zero), top)
            v2 = min(max(v2, zero), top)
            if r < hh and q < ww:
                v0, v1, v2 = _drawn(v0, v1, v2, r, q, edge, lab, idx, lut, draw, regions, keep, line_add,
                                    a_keep, a_mul, edge_keep, edge_add, sel, ring, has_sel, sel_keep, sel_add)
            out[r, q, 0] = _byte(v0)
            out[r, q, 1] = _byte(v1)
            out[r, q, 2] = _byte(v2)


@njit(nogil=True, cache=True)
def block_mean3d(data, f, out):
    """A uint16 volume shrunk f times along every axis into out (float32): each f x f x f block's sum over the
    number of its voxels above 0 (1 if none), as atlas3d._block_mean3d() works it out - the sums as integers,
    which its float32 ones are too while they stay below 2^24."""
    nz, ny, nx = data.shape
    oz, oy, ox = out.shape
    bx = np.empty(nx, np.int64)
    for x in range(nx):
        bx[x] = x // f
    s = np.zeros((oy, ox), np.int64)
    c = np.zeros((oy, ox), np.int64)
    for k in range(oz):
        s[:, :] = 0
        c[:, :] = 0
        for z in range(k * f, min(nz, k * f + f)):
            for y in range(ny):
                by = y // f
                for x in range(nx):
                    v = data[z, y, x]
                    if v > 0:
                        s[by, bx[x]] += v
                        c[by, bx[x]] += 1
        for i in range(oy):
            for j in range(ox):
                out[k, i, j] = np.float32(s[i, j]) / np.float32(max(c[i, j], 1))


@njit(nogil=True, cache=True)
def rgba_voxels(vals, use, lo, den, cols, thr, tden, gamma, op, shell, has_shell, m, ring, has_sel, s_keep,
                s_add, s_col, out):
    """atlas3d.BrainExplorer.rgba() voxel by voxel into out (N, 4 uint8), in float32 as numpy works it out.
    vals: every channel's shrunk volume, flattened (channels, N); use: the channels shown, in order, each less
    lo, over den, clipped to 0-1, times its color cols and added; the brightest of them less thr, over tden,
    clipped, to the power gamma, times op and 255 the opacity. Where the brain's outline (shell) is fainter
    than 22, it is drawn so, gray-blue; then with a region picked out (m), the rest a third as opaque, its
    ring in its color s_col (opacity at least 120), its inside s_keep * color + s_add (at least 14)."""
    N = vals.shape[1]
    zero, one, top = np.float32(0.0), np.float32(1.0), np.float32(255.0)
    for i in range(N):
        r0 = zero
        r1 = zero
        r2 = zero
        inten = zero
        for j in range(use.shape[0]):
            c = use[j]
            t = (vals[c, i] - lo[j]) / den[j]
            t = min(max(t, zero), one)
            r0 = r0 + t * cols[j, 0]
            r1 = r1 + t * cols[j, 1]
            r2 = r2 + t * cols[j, 2]
            if t > inten:
                inten = t
        a = (inten - thr) / tden
        a = min(max(a, zero), one)
        a = a ** gamma * op * top
        if has_shell and shell[i] and a < np.float32(22.0):
            r0 = np.float32(150.0)
            r1 = np.float32(160.0)
            r2 = np.float32(175.0)
            a = np.float32(22.0)
        if has_sel:
            if not m[i]:
                a = a * np.float32(0.3)
            elif ring[i]:
                r0 = s_col[0]
                r1 = s_col[1]
                r2 = s_col[2]
                if a < np.float32(120.0):
                    a = np.float32(120.0)
            else:
                r0 = s_keep * r0 + s_add[0]
                r1 = s_keep * r1 + s_add[1]
                r2 = s_keep * r2 + s_add[2]
                if a < np.float32(14.0):
                    a = np.float32(14.0)
        out[i, 0] = _byte(r0)
        out[i, 1] = _byte(r1)
        out[i, 2] = _byte(r2)
        out[i, 3] = _byte(a)


@njit(nogil=True, cache=True)
def warped_labels(ann, res, c, u, v, nx, ny, kx, ky, n_cols, n_rows, mid, labels, hemi):
    """grid_labels() for a landmark warp given at nodes kx columns and ky rows apart (nx, ny: the warped
    section x and y there, (n_nodes_y, n_nodes_x)): each point between them interpolated linearly as
    Placement.warp_grid() does - along y, then x - and its label taken there, in one pass."""
    n0, n1, n2 = ann.shape
    my = nx.shape[0] - 2
    mx = nx.shape[1] - 2
    for r in range(n_rows):
        fy = r / ky
        y0 = int(fy)
        if y0 > my:
            y0 = my
        ty = fy - y0
        for q in range(n_cols):
            fx = q / kx
            x0 = int(fx)
            if x0 > mx:
                x0 = mx
            tx = fx - x0
            a = nx[y0, x0] * (1.0 - ty) + nx[y0 + 1, x0] * ty
            b = nx[y0, x0 + 1] * (1.0 - ty) + nx[y0 + 1, x0 + 1] * ty
            x = a * (1.0 - tx) + b * tx
            a = ny[y0, x0] * (1.0 - ty) + ny[y0 + 1, x0] * ty
            b = ny[y0, x0 + 1] * (1.0 - ty) + ny[y0 + 1, x0 + 1] * ty
            y = a * (1.0 - tx) + b * tx
            p0 = (c[0] + x * u[0]) + y * v[0]
            p1 = (c[1] + x * u[1]) + y * v[1]
            p2 = (c[2] + x * u[2]) + y * v[2]
            f0, f1, f2 = p0 / res[0], p1 / res[1], p2 / res[2]
            lab = 0
            if f0 >= 0.0 and f0 < n0 and f1 >= 0.0 and f1 < n1 and f2 >= 0.0 and f2 < n2:
                lab = ann[int(f0), int(f1), int(f2)]
            labels[r, q] = lab
            hemi[r, q] = 1 if p2 >= mid else -1


@njit(nogil=True, cache=True)
def group_values(keys, values, starts, out):
    """Each value into out with those of the same key, key k's at out[starts[k]:starts[k + 1]] (starts: the
    keys' counts summed, from 0): a counting sort, in one pass."""
    pos = starts[:-1].copy()
    for i in range(keys.shape[0]):
        k = keys[i]
        out[pos[k]] = values[i]
        pos[k] += 1


@njit(nogil=True, cache=True)
def _select(a, lo, hi, k):
    """Rearrange a[lo:hi] so that a[k] holds what it would sorted, nothing larger before it and nothing smaller
    after (Hoare's selection, the pivot a median of three)."""
    while hi - lo > 1:
        mid = (lo + hi - 1) // 2
        x, y, z = a[lo], a[mid], a[hi - 1]
        if x > y:
            x, y = y, x
        if y > z:
            y = z
        if x > y:
            y = x
        pivot = y
        i, j = lo, hi - 1
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                t = a[i]
                a[i] = a[j]
                a[j] = t
                i += 1
                j -= 1
        if k <= j:
            hi = j + 1
        elif k >= i:
            lo = i
        else:
            return


@njit(nogil=True, cache=True)
def group_percentiles(grouped, starts, qs, out):
    """For each key's values (grouped[starts[k]:starts[k + 1]], float32, rearranged in place), the percentiles
    qs (fractions 0-1) as numpy 1.26's np.percentile(..., method="linear") works them out - the index (n - 1) q,
    the float32 difference of the two values either side, the float64 weight from the nearer end - into
    out[k, :]; NaN for a key with no values."""
    for k in range(starts.shape[0] - 1):
        lo, hi = starts[k], starts[k + 1]
        n = hi - lo
        for j in range(qs.shape[0]):
            if n == 0:
                out[k, j] = np.nan
                continue
            v = (n - 1) * qs[j]
            p = np.floor(v)
            i0 = int(p)
            if v >= n - 1:
                i0 = n - 1
            g = v - i0
            _select(grouped, lo, hi, lo + i0)
            a = grouped[lo + i0]
            b = a
            if i0 + 1 <= n - 1 and v < n - 1:
                b = grouped[lo + i0 + 1]
                for i in range(lo + i0 + 2, hi):
                    if grouped[i] < b:
                        b = grouped[i]
            d = np.float32(b - a)
            if g >= 0.5:
                out[k, j] = np.float64(b) - np.float64(d) * (1.0 - g)
            else:
                out[k, j] = np.float64(a) + np.float64(d) * g


@njit(nogil=True, cache=True)
def expand_blocks(key, step, out):
    """out[i, j] = key[i // step, j // step]: a grid's values at every full-resolution pixel it covers."""
    h, w = out.shape
    cols = np.empty(w, np.int64)
    for j in range(w):
        cols[j] = j // step
    for i in range(h):
        ki = i // step
        for j in range(w):
            out[i, j] = key[ki, cols[j]]


@njit(nogil=True, cache=True)
def count_top16(bits, hist):
    """How many values (float32, seen as their bits: uint32) have each top 16 bits, added into hist (65536)."""
    for i in range(bits.shape[0]):
        hist[bits[i] >> 16] += 1


@njit(nogil=True, cache=True)
def take_top16(bits, values, top, out, at):
    """The values whose bits' top 16 are `top`, copied into out from index `at` on; returns where it got to."""
    for i in range(bits.shape[0]):
        if (bits[i] >> 16) == top:
            out[at] = values[i]
            at += 1
    return at


@njit(nogil=True, cache=True)
def local_max3(sm, r0, r1, out):
    """For rows r0 to r1 of sm, whether each pixel is the largest of its 3 x 3 neighborhood, cut short at sm's
    edges, into out (r1 - r0, w): sm == ndimage.maximum_filter(sm, size=3) - its "reflect" edges add nothing
    to such a window - for an image without NaN. Each row's maxima over three columns are kept for the three
    rows that need them."""
    h, w = sm.shape
    rows = np.empty((3, w), sm.dtype)

    def row_max(r, dst):
        for c in range(w):
            m = sm[r, c]
            if c > 0 and sm[r, c - 1] > m:
                m = sm[r, c - 1]
            if c < w - 1 and sm[r, c + 1] > m:
                m = sm[r, c + 1]
            rows[dst, c] = m
    for r in range(r0, r1):
        ra = r - 1 if r > 0 else 0
        rb = r + 1 if r < h - 1 else h - 1
        if r == r0:
            row_max(ra, ra % 3)
            row_max(r, r % 3)
        row_max(rb, rb % 3)
        for c in range(w):
            m = rows[ra % 3, c]
            if rows[r % 3, c] > m:
                m = rows[r % 3, c]
            if rows[rb % 3, c] > m:
                m = rows[rb % 3, c]
            out[r - r0, c] = sm[r, c] >= m


@njit(nogil=True, cache=True)
def _row_extreme(src, r, pad, g, hh, out, take_max):
    """out[j] = the smallest (largest, with take_max) of src[max(0, j - r):j + r + 1]: van Herk / Gil-Werman -
    the row copied into pad (beyond either end `pad`'s own fill, which no value passes) and split into
    windows' worth, each one's running extremes forward (g) and back (hh); three comparisons a value."""
    n = src.shape[0]
    k = 2 * r + 1
    m = pad.shape[0]
    for j in range(n):
        pad[r + j] = src[j]
    for b0 in range(0, m, k):
        v = pad[b0]
        g[b0] = v
        for t in range(b0 + 1, b0 + k):
            u = pad[t]
            if take_max:
                v = u if u > v else v
            else:
                v = u if u < v else v
            g[t] = v
        v = pad[b0 + k - 1]
        hh[b0 + k - 1] = v
        for t in range(b0 + k - 2, b0 - 1, -1):
            u = pad[t]
            if take_max:
                v = u if u > v else v
            else:
                v = u if u < v else v
            hh[t] = v
    for j in range(n):                                   # src[j - r:j + r + 1] is pad[j:j + 2r + 1]
        x, y = hh[j], g[j + 2 * r]
        if take_max:
            out[j] = x if x > y else y
        else:
            out[j] = x if x < y else y


@njit(nogil=True, cache=True)
def _down_columns(src, r, out, take_max):
    """out[i] = the smallest (largest) of src's rows max(0, i - r) to i + r, column by column."""
    h, w = src.shape
    for i in range(h):
        a, b = max(0, i - r), min(h - 1, i + r)
        for j in range(w):
            out[i, j] = src[a, j]
        for q in range(a + 1, b + 1):
            for j in range(w):
                u, v = src[q, j], out[i, j]
                if take_max:
                    out[i, j] = u if u > v else v
                else:
                    out[i, j] = u if u < v else v


@njit(nogil=True, cache=True)
def box_opening(x, r, out):
    """ndimage.grey_opening(x, size=(2r + 1, 2r + 1)) into out: over each pixel's window the largest of the
    smallest over each window, the windows cut short at x's edges (its "reflect" edges add nothing to them),
    for an image without NaN: along each row, then down the columns - the smallest, then the largest."""
    h, w = x.shape
    k = 2 * r + 1
    m = -(-(w + 2 * r) // k) * k
    pad, g, hh = np.empty(m, x.dtype), np.empty(m, x.dtype), np.empty(m, x.dtype)
    tmp = np.empty((h, w), x.dtype)
    ero = np.empty((h, w), x.dtype)
    pad[:] = np.inf
    for i in range(h):                                   # the smallest along each row
        _row_extreme(x[i], r, pad, g, hh, tmp[i], False)
    _down_columns(tmp, r, ero, False)                    # ... and down the columns
    pad[:] = -np.inf
    for i in range(h):                                   # then the largest along each row
        _row_extreme(ero[i], r, pad, g, hh, tmp[i], True)
    _down_columns(tmp, r, out, True)                     # ... and down the columns


@njit(nogil=True, cache=True)
def sort_runs_u16(vals, starts):
    """Each key's run of vals - vals[starts[k]:starts[k + 1]], float32 holding whole numbers 0-65535 - sorted in
    place: by counting where the run is long, by a quicksort where it is short."""
    counts = np.zeros(65536, np.int64)
    for k in range(starts.shape[0] - 1):
        a, b = starts[k], starts[k + 1]
        if b - a < 4096:
            vals[a:b].sort()
            continue
        for i in range(a, b):
            counts[np.int64(vals[i])] += 1
        t = a
        for v in range(65536):
            c = counts[v]
            if c:
                fv = np.float32(v)
                for _ in range(c):
                    vals[t] = fv
                    t += 1
                counts[v] = 0


@njit(nogil=True, cache=True)
def _kth_whole(vals, starts, keys, k0, k1, k):
    """The k-th smallest (from 0) of the values of keys[k0:k1] together - each key's run of vals sorted, the
    values whole numbers 0-65535: the least x with more than k of them at or below it."""
    lo, hi = 0, 65535
    while lo < hi:
        mid = (lo + hi) // 2
        c = 0
        for j in range(k0, k1):
            a, b = starts[keys[j]], starts[keys[j] + 1]
            left, right = a, b
            while left < right:
                m = (left + right) // 2
                if vals[m] <= mid:
                    left = m + 1
                else:
                    right = m
            c += left - a
        if c > k:
            hi = mid
        else:
            lo = mid + 1
    return np.float32(lo)


@njit(nogil=True, cache=True)
def union_percentiles(vals, starts, keys, offs, qs, out):
    """For each row r, the percentiles qs (fractions) of the values of keys[offs[r]:offs[r + 1]] together, as
    np.percentile(..., method="linear") works them out (see group_percentiles) - each key's run of vals sorted
    (sort_runs_u16), the values whole numbers 0-65535 - into out[r, :]; NaN for a row with no values."""
    for r in range(offs.shape[0] - 1):
        k0, k1 = offs[r], offs[r + 1]
        n = 0
        for j in range(k0, k1):
            n += starts[keys[j] + 1] - starts[keys[j]]
        for jq in range(qs.shape[0]):
            if n == 0:
                out[r, jq] = np.nan
                continue
            v = (n - 1) * qs[jq]
            i0 = int(np.floor(v))
            if v >= n - 1:
                i0 = n - 1
            g = v - i0
            a = _kth_whole(vals, starts, keys, k0, k1, i0)
            b = a
            if i0 + 1 <= n - 1 and v < n - 1:
                b = _kth_whole(vals, starts, keys, k0, k1, i0 + 1)
            d = np.float32(b - a)
            if g >= 0.5:
                out[r, jq] = np.float64(b) - np.float64(d) * (1.0 - g)
            else:
                out[r, jq] = np.float64(a) + np.float64(d) * g


@njit(nogil=True, cache=True)
def _taxicab(seed, out):
    """Each pixel's distance along rows and columns to the nearest pixel of seed (0 on it; h + w where there is
    none), into out: two sweeps, forward from above and the left, back from below and the right - exact for
    the 4-neighbor cross."""
    h, w = seed.shape
    big = h + w
    for i in range(h):
        for j in range(w):
            if seed[i, j]:
                out[i, j] = 0
            else:
                d = big
                if i > 0 and out[i - 1, j] + 1 < d:
                    d = out[i - 1, j] + 1
                if j > 0 and out[i, j - 1] + 1 < d:
                    d = out[i, j - 1] + 1
                out[i, j] = d
    for i in range(h - 1, -1, -1):
        for j in range(w - 1, -1, -1):
            d = out[i, j]
            if i < h - 1 and out[i + 1, j] + 1 < d:
                d = out[i + 1, j] + 1
            if j < w - 1 and out[i, j + 1] + 1 < d:
                d = out[i, j + 1] + 1
            out[i, j] = d


@njit(nogil=True, cache=True)
def closing_taxicab(mask, n, out):
    """ndimage.binary_closing(mask, iterations=n) (the 4-neighbor cross, beyond the edge empty) into out: the
    pixels within n of the mask along rows and columns, less those within n of what that leaves out or of the
    image's edge."""
    h, w = mask.shape
    dist = np.empty((h, w), np.int64)
    _taxicab(mask, dist)
    grown = np.empty((h, w), np.bool_)
    for i in range(h):
        for j in range(w):
            grown[i, j] = not (dist[i, j] <= n)                 # what the grown mask leaves out
    _taxicab(grown, dist)
    for i in range(h):
        e_r = min(i, h - 1 - i) + 1
        for j in range(w):
            e = min(e_r, min(j, w - 1 - j) + 1)
            out[i, j] = (not grown[i, j]) and min(dist[i, j], e) > n


@njit(nogil=True, cache=True)
def key_sums(keys, values, counts, sums):
    """How many values each key has and their sum (float64, added in order: np.bincount(keys) and
    np.bincount(keys, weights=values), to the last bit), without a float64 copy of the values."""
    for i in range(keys.shape[0]):
        k = keys[i]
        counts[k] += 1
        sums[k] += np.float64(values[i])


@njit(nogil=True, cache=True)
def turned_copy(src, k, out):
    """out (h, w float32) = the block src of a stitched file seen turned k quarter turns clockwise, as
    Slide.crop() shows it: k = 1 view[i, j] = src[w - 1 - j, i]; 2 src[h - 1 - i, w - 1 - j]; 3 src[j, h - 1 - i]
    - copied tile by tile, so that both sides are read and written a cache line at a time."""
    h, w = out.shape
    t = 64
    for i0 in range(0, h, t):
        i1 = min(h, i0 + t)
        for j0 in range(0, w, t):
            j1 = min(w, j0 + t)
            if k == 1:
                for j in range(j0, j1):
                    r = w - 1 - j
                    for i in range(i0, i1):
                        out[i, j] = src[r, i]
            elif k == 2:
                for i in range(i0, i1):
                    for j in range(j0, j1):
                        out[i, j] = src[h - 1 - i, w - 1 - j]
            else:
                for j in range(j0, j1):
                    for i in range(i0, i1):
                        out[i, j] = src[j, h - 1 - i]


@njit(nogil=True, cache=True)
def _view_px(src, k, h, w, i, j):
    """Pixel (i, j) of the block src of a file seen turned k quarter turns clockwise (turned_copy()'s view)."""
    if k == 0:
        return src[i, j]
    if k == 1:
        return src[w - 1 - j, i]
    if k == 2:
        return src[h - 1 - i, w - 1 - j]
    return src[j, h - 1 - i]


@njit(nogil=True, cache=True)
def view_block_sums(src, k, h, w, step, f, sums):
    """The sums of the f x f blocks of the image Slide.crop() makes of a file's block src - its view (h, w),
    turned k quarter turns clockwise as turned_copy() describes, every step-th pixel - with the last partial
    blocks filled out by repeating the image's last row and column (np.pad's "edge"), as whole numbers, into
    sums (int64; zeros to start). Each of the file's rows is read once, along its length: a view's row (k 0,
    2) or column (k 1, 3), a block's run of it summed before it is added."""
    nr = (h + step - 1) // step
    nc = (w + step - 1) // step
    nbr, nbc = sums.shape
    if k == 0 or k == 2:                        # a file row is a row of the view
        for a in range(nr):
            r = a * step if k == 0 else h - 1 - a * step
            ba = a // f
            for bb in range(nbc):
                t = 0
                for q in range(bb * f, min(nc, bb * f + f)):
                    t += src[r, q * step] if k == 0 else src[r, w - 1 - q * step]
                sums[ba, bb] += t
    else:                                       # a file row is a column of the view
        for q in range(nc):
            r = w - 1 - q * step if k == 1 else q * step
            bb = q // f
            for ba in range(nbr):
                t = 0
                for a in range(ba * f, min(nr, ba * f + f)):
                    t += src[r, a * step] if k == 1 else src[r, h - 1 - a * step]
                sums[ba, bb] += t
    pr = nbr * f - nr                           # rows and columns of padding in the last blocks
    pc = nbc * f - nc
    if pr > 0:
        for q in range(nc):
            sums[nbr - 1, q // f] += pr * _view_px(src, k, h, w, (nr - 1) * step, q * step)
    if pc > 0:
        for a in range(nr):
            sums[a // f, nbc - 1] += pc * _view_px(src, k, h, w, a * step, (nc - 1) * step)
    if pr > 0 and pc > 0:
        sums[nbr - 1, nbc - 1] += pr * pc * _view_px(src, k, h, w, (nr - 1) * step, (nc - 1) * step)


@njit(nogil=True, cache=True)
def _mirror_index(i, n):
    """scipy's map_coordinate(i, n, mirror) for a whole number i, as the index it is cast to."""
    if n <= 1:
        return 0
    x = float(i)
    sz2 = 2 * n - 2
    if x < 0:
        x = sz2 * int(-x / sz2) + x
        x = x + sz2 if x <= 1 - n else -x
    elif x > n - 1:
        x -= sz2 * int(x / sz2)
        if x >= n:
            x = sz2 - x
    return int(x)


@njit(nogil=True, cache=True)
def interp1(img, r, c, nearest, cval):
    """ndimage.map_coordinates(img, [[r], [c]], order=1, mode="nearest" if nearest else "constant", cval=cval)
    for one point of a 2-D image, as scipy 1.13 works it out, in float64 before the output's own type: a point
    outside [0, n - 1] along either axis is cval ("constant"); weights 1 - x and 1 - (1 - x); the four corners
    added to 0 in C order, each value times its row weight, then its column weight."""
    h, w = img.shape
    if not nearest:
        if not (r >= 0.0 and r <= h - 1):
            return cval
        if not (c >= 0.0 and c <= w - 1):
            return cval
    fr, fc = np.floor(r), np.floor(c)
    r0, c0 = int(fr), int(fc)
    wr0 = 1.0 - (r - fr)
    wr1 = 1.0 - wr0
    wc0 = 1.0 - (c - fc)
    wc1 = 1.0 - wc0
    ra, rb, ca, cb = r0, r0 + 1, c0, c0 + 1
    if nearest:
        ra = min(max(ra, 0), h - 1)
        rb = min(max(rb, 0), h - 1)
        ca = min(max(ca, 0), w - 1)
        cb = min(max(cb, 0), w - 1)
    else:
        if rb >= h:
            rb = _mirror_index(rb, h)
        if cb >= w:
            cb = _mirror_index(cb, w)
    t = 0.0
    t += (np.float64(img[ra, ca]) * wr0) * wc0
    t += (np.float64(img[ra, cb]) * wr0) * wc1
    t += (np.float64(img[rb, ca]) * wr1) * wc0
    t += (np.float64(img[rb, cb]) * wr1) * wc1
    return t


@njit(nogil=True, cache=True)
def _corners(r, c, h, w, nearest):
    """interp1()'s corners and weights for a point of an h x w image: (inside, rows ra rb, columns ca cb, row
    weights, column weights) - inside False where "constant" gives cval."""
    if not nearest and (not (r >= 0.0 and r <= h - 1) or not (c >= 0.0 and c <= w - 1)):
        return False, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0
    fr, fc = np.floor(r), np.floor(c)
    r0, c0 = int(fr), int(fc)
    wr0 = 1.0 - (r - fr)
    wr1 = 1.0 - wr0
    wc0 = 1.0 - (c - fc)
    wc1 = 1.0 - wc0
    ra, rb, ca, cb = r0, r0 + 1, c0, c0 + 1
    if nearest:
        ra = min(max(ra, 0), h - 1)
        rb = min(max(rb, 0), h - 1)
        ca = min(max(ca, 0), w - 1)
        cb = min(max(cb, 0), w - 1)
    else:
        if rb >= h:
            rb = _mirror_index(rb, h)
        if cb >= w:
            cb = _mirror_index(cb, w)
    return True, ra, rb, ca, cb, wr0, wr1, wc0, wc1


@njit(nogil=True, cache=True)
def _at_corners(img, ra, rb, ca, cb, wr0, wr1, wc0, wc1):
    """interp1()'s sum over the corners, for an image of the corners' shape."""
    t = 0.0
    t += (np.float64(img[ra, ca]) * wr0) * wc0
    t += (np.float64(img[ra, cb]) * wr0) * wc1
    t += (np.float64(img[rb, ca]) * wr1) * wc0
    t += (np.float64(img[rb, cb]) * wr1) * wc1
    return t


@njit(nogil=True, cache=True)
def interp0(img, r, c, cval):
    """ndimage.map_coordinates(img, [[r], [c]], order=0, mode="constant", cval=cval) for one point, in float64."""
    h, w = img.shape
    if not (r >= 0.0 and r <= h - 1) or not (c >= 0.0 and c <= w - 1):
        return cval
    return 0.0 + np.float64(img[int(np.floor(r + 0.5)), int(np.floor(c + 0.5))])


@njit(nogil=True, cache=True)
def rotate_pixels(a, c, s, order, cval, out):
    """atlas.rotate_image(): out (height, width), each pixel's point back through the turn (cosine c, sine s) in
    float32 as numpy works it out there, then a's value there (map_coordinates, "constant", order 0 or 1)."""
    h, w = a.shape
    height, width = out.shape
    half = np.float32(0.5)
    hw, hh = np.float32(width / 2.0), np.float32(height / 2.0)
    aw, ah = np.float32(w / 2.0), np.float32(h / 2.0)
    fc, fs, fms = np.float32(c), np.float32(s), np.float32(-s)
    for i in range(height):
        yo = (np.float32(i) + half) - hh
        for j in range(width):
            xo = (np.float32(j) + half) - hw
            xs = fc * xo + fs * yo
            ys = fms * xo + fc * yo
            r = np.float64((ys + ah) - half)
            q = np.float64((xs + aw) - half)
            if order == 0:
                out[i, j] = interp0(a, r, q, cval)
            else:
                out[i, j] = interp1(a, r, q, False, cval)


@njit(nogil=True, cache=True)
def rigid_samples(lb, gx, gy, lbk, qx, qy, av, scale, c, si, cbx, cby, tx, ty, f, e_out, J_out):
    """One Gauss-Newton step's samples in atlas._rigid_fit(), level f of its pyramid: where in b each of a's
    tissue points (qx, qy: full-size pixels about a's center; av: a there) falls through the turn and shift,
    and - where b has tissue there (lbk, order 0) - the difference (b - a, float32), and the Jacobian's rows
    (b's gradients gx, gy there, over f; float64), packed into e_out, J_out in the points' order; returns how
    many. numpy's arithmetic and types throughout; the three images read at one point share its corners."""
    h, w = lb.shape
    half = (f - 1) / 2.0
    fs = np.float32(scale)
    ff = np.float32(f)
    n = 0
    for i in range(qx.shape[0]):
        px = scale * (c * qx[i] - si * qy[i]) + cbx + tx
        py = scale * (si * qx[i] + c * qy[i]) + cby + ty
        r = (py - half) / f
        q = (px - half) / f
        if interp0(lbk, r, q, 0.0) > 0.5:
            inside, ra, rb, ca, cb, wr0, wr1, wc0, wc1 = _corners(r, q, h, w, False)
            sv, gxv, gyv = 0.0, 0.0, 0.0
            if inside:
                sv = _at_corners(lb, ra, rb, ca, cb, wr0, wr1, wc0, wc1)
                gxv = _at_corners(gx, ra, rb, ca, cb, wr0, wr1, wc0, wc1)
                gyv = _at_corners(gy, ra, rb, ca, cb, wr0, wr1, wc0, wc1)
            e_out[n] = np.float32(sv) - av[i]
            vx = np.float32(gxv) / ff
            vy = np.float32(gyv) / ff
            J_out[n, 0] = (np.float64(vx * fs) * (-si * qx[i] - c * qy[i])
                           + np.float64(vy * fs) * (c * qx[i] - si * qy[i]))
            J_out[n, 1] = vx
            J_out[n, 2] = vy
            n += 1
    return n


@njit(nogil=True, cache=True)
def rigid_overlap(a, ak, b, bk, rows, cols, a_out, b_out):
    """atlas._rigid_fit()'s final overlap: a's tissue pixels (ak) whose point in b (rows, cols) has b's tissue
    (bk, order 0) - a there and b sampled there (order 1), packed in row order; returns how many."""
    h, w = a.shape
    n = 0
    for i in range(h):
        for j in range(w):
            if ak[i, j]:
                r, q = np.float64(rows[i, j]), np.float64(cols[i, j])
                if interp0(bk, r, q, 0.0) > 0.5:
                    a_out[n] = a[i, j]
                    b_out[n] = interp1(b, r, q, False, 0.0)
                    n += 1
    return n


@njit(nogil=True, cache=True)
def mirror_samples(sm, gx, gy, p, d, nn, tt, qt, e_out, J_out):
    """One Gauss-Newton step's samples in atlas._mirror_line(), as numpy works them out there: each point p on
    one side (d its distance from the line, nn the line's normal, tt along it, qt its offset along it) and its
    mirror point q = p - 2 d nn, its derivatives dq_th = -2 (qt nn + d tt) and dq_c = 2 nn; channel after channel,
    the image at p less at q (float32), and the Jacobian's rows (float64) from the gradients at q - into
    e_out, J_out as numpy joins the channels' blocks. The images read at one point share its corners."""
    n_ch, h, w = sm.shape
    n = p.shape[0]
    c0, c1 = np.float32(2.0 * nn[0]), np.float32(2.0 * nn[1])
    for i in range(n):
        two_d = 2.0 * d[i]
        qx = p[i, 0] - two_d * nn[0]
        qy = p[i, 1] - two_d * nn[1]
        dq0 = -2.0 * (qt[i] * nn[0] + d[i] * tt[0])
        dq1 = -2.0 * (qt[i] * nn[1] + d[i] * tt[1])
        inside, ra, rb, ca, cb, wr0, wr1, wc0, wc1 = _corners(qy, qx, h, w, False)
        pr, pc = int(p[i, 1]), int(p[i, 0])
        for ch in range(n_ch):
            gxv, gyv, sv = 0.0, 0.0, 0.0
            if inside:
                gxv = _at_corners(gx[ch], ra, rb, ca, cb, wr0, wr1, wc0, wc1)
                gyv = _at_corners(gy[ch], ra, rb, ca, cb, wr0, wr1, wc0, wc1)
                sv = _at_corners(sm[ch], ra, rb, ca, cb, wr0, wr1, wc0, wc1)
            vx, vy = np.float32(gxv), np.float32(gyv)
            k = ch * n + i
            e_out[k] = sm[ch, pr, pc] - np.float32(sv)
            J_out[k, 0] = -(np.float64(vx) * dq0 + np.float64(vy) * dq1)
            J_out[k, 1] = np.float64(-(vx * c0 + vy * c1))


@njit(nogil=True, cache=True)
def plane_reference(s0, w0, use0, s1, w1, use1, r0, r1, v0, v1, c0, c1, u0, u1, out):
    """atlas._axis_reference()'s interpolation: the plane 0 + w0 * s0 + w1 * s1 (each slice only if it is used),
    its rows r0, r1 weighed v0, v1, then its columns c0, c1 weighed u0, u1 - float64, in numpy's order - into
    out (float32)."""
    ny, nx = out.shape
    for i in range(ny):
        ra, rb = r0[i], r1[i]
        for j in range(nx):
            xa, xb = c0[j], c1[j]
            pa0 = 0.0
            pb0 = 0.0
            pa1 = 0.0
            pb1 = 0.0
            if use0:
                pa0 = pa0 + w0 * np.float64(s0[ra, xa])
                pb0 = pb0 + w0 * np.float64(s0[rb, xa])
                pa1 = pa1 + w0 * np.float64(s0[ra, xb])
                pb1 = pb1 + w0 * np.float64(s0[rb, xb])
            if use1:
                pa0 = pa0 + w1 * np.float64(s1[ra, xa])
                pb0 = pb0 + w1 * np.float64(s1[rb, xa])
                pa1 = pa1 + w1 * np.float64(s1[ra, xb])
                pb1 = pb1 + w1 * np.float64(s1[rb, xb])
            row_a = pa0 * v0[i] + pb0 * v1[i]
            row_b = pa1 * v0[i] + pb1 * v1[i]
            out[i, j] = row_a * u0[j] + row_b * u1[j]


@njit(nogil=True, cache=True)
def _bilinear(buf, off, h, w, row, col):
    """map_coordinates(img, [[row], [col]], order=1, mode="nearest") for an image kept at buf[off:off + h * w]."""
    if row < 0.0:
        row = 0.0
    elif row > h - 1:
        row = h - 1.0
    if col < 0.0:
        col = 0.0
    elif col > w - 1:
        col = w - 1.0
    r0 = int(np.floor(row))
    c0 = int(np.floor(col))
    r1 = min(r0 + 1, h - 1)
    c1 = min(c0 + 1, w - 1)
    tr = row - r0
    tc = col - c0
    a = buf[off + r0 * w + c0] * (1.0 - tc) + buf[off + r0 * w + c1] * tc
    b = buf[off + r1 * w + c0] * (1.0 - tc) + buf[off + r1 * w + c1] * tc
    return a * (1.0 - tr) + b * tr


@njit(nogil=True, cache=True)
def rebuild_slice(z, k, o0, o1, ca, cb, cand, C, N, U, W, hx, hy, upx, near_b, near_a, full_b, full_a,
                  imgs, img_off, img_h, img_w, tis, has_unwarp, uw_x0, uw_y0, uw_step, uw_off, uw_h, uw_w,
                  uw_qx, uw_qy, linear, data, src):
    """One slice of reconstruct()'s volume, every voxel in one pass: the nearest section along its own normal
    within its reach (the first of equals), or with `linear` the sections behind and ahead weighed by each
    other's distance; its channels read where it shows the voxel's point (bilinear, through its landmark warp
    if it has one) where it has tissue. data (channels, A, B) uint16 and src (A, B) int16 are filled."""
    n_ch = imgs.shape[0]
    na, nb = ca.shape[0], cb.shape[0]
    vals = np.zeros(n_ch, np.float32)
    acc = np.zeros(n_ch, np.float32)
    for a in range(na):
        for b in range(nb):
            best, best_d = -1, np.inf
            behind, behind_d, ahead, ahead_d = -1, -np.inf, -1, np.inf
            for ci in range(cand.shape[0]):
                i = cand[ci]
                d = N[i, k] * (z - C[i, k]) + N[i, o0] * (ca[a] - C[i, o0]) + N[i, o1] * (cb[b] - C[i, o1])
                x = U[i, k] * (z - C[i, k]) + U[i, o0] * (ca[a] - C[i, o0]) + U[i, o1] * (cb[b] - C[i, o1])
                y = W[i, k] * (z - C[i, k]) + W[i, o0] * (ca[a] - C[i, o0]) + W[i, o1] * (cb[b] - C[i, o1])
                if abs(x) <= hx[i] and abs(y) <= hy[i]:
                    if d >= -near_b[i] and d <= near_a[i] and abs(d) < best_d:
                        best, best_d = i, abs(d)
                    if linear:
                        if d <= 0.0 and d >= -full_b[i] and d > behind_d:
                            behind, behind_d = i, d
                        if d >= 0.0 and d <= full_a[i] and d < ahead_d:
                            ahead, ahead_d = i, d
            both = linear and behind >= 0 and ahead >= 0 and behind != ahead
            for c in range(n_ch):
                acc[c] = 0.0
            wsum = np.float32(0.0)
            got = -1
            for side in range(2 if both else 1):
                if both:
                    i = behind if side == 0 else ahead
                    far = ahead_d if side == 0 else behind_d
                else:
                    i = best
                    far = 0.0
                if i < 0:
                    continue
                # where section i shows this voxel's point, through its landmark warp if any
                x = U[i, k] * (z - C[i, k]) + U[i, o0] * (ca[a] - C[i, o0]) + U[i, o1] * (cb[b] - C[i, o1])
                y = W[i, k] * (z - C[i, k]) + W[i, o0] * (ca[a] - C[i, o0]) + W[i, o1] * (cb[b] - C[i, o1])
                if has_unwarp[i]:
                    ix = (x - uw_x0[i]) / uw_step[i]
                    iy = (y - uw_y0[i]) / uw_step[i]
                    nx = _bilinear(uw_qx, uw_off[i], uw_h[i], uw_w[i], iy, ix)
                    ny = _bilinear(uw_qy, uw_off[i], uw_h[i], uw_w[i], iy, ix)
                    x, y = nx, ny
                col = (x + hx[i]) / upx[i] - 0.5
                row = (y + hy[i]) / upx[i] - 0.5
                ri = int(np.rint(row))
                cj = int(np.rint(col))
                ri = min(max(ri, 0), img_h[i] - 1)
                cj = min(max(cj, 0), img_w[i] - 1)
                ok = tis[img_off[i] + ri * img_w[i] + cj] != 0
                for c in range(n_ch):
                    vals[c] = np.float32(_bilinear(imgs[c], img_off[i], img_h[i], img_w[i], row, col))
                if both:
                    wt = np.float32(abs(far)) * (np.float32(1.0) if ok else np.float32(0.0))
                    for c in range(n_ch):
                        acc[c] += wt * vals[c]
                    wsum += wt
                elif ok:
                    for c in range(n_ch):
                        acc[c] = vals[c]
                    got = i
            if both:
                if wsum > 0:
                    for c in range(n_ch):
                        acc[c] = acc[c] / wsum
                    got = behind if abs(behind_d) <= abs(ahead_d) else ahead
                else:
                    for c in range(n_ch):
                        acc[c] = 0.0
            for c in range(n_ch):
                v = np.rint(acc[c]) if got >= 0 else np.float32(0.0)
                data[c, a, b] = np.uint16(min(max(v, 0.0), 65535.0))
            src[a, b] = got


@njit(nogil=True, cache=True)
def _floor_div(a, b):
    """numpy's float floor division a // b (npy_divmod), to the bit."""
    mod = np.fmod(a, b)
    div = (a - mod) / b
    if mod != 0.0:
        if (b < 0.0) != (mod < 0.0):
            div -= 1.0
    if div != 0.0:
        fd = np.floor(div)
        if div - fd > 0.5:
            fd += 1.0
        return fd
    return np.copysign(0.0, a / b)


@njit(nogil=True, cache=True)
def pieced_points(rows, cols, i0, i1, j0, j1, m00, m01, m10, m11, at0, at1, cy, cx, pr0, pc0, pr1, pc1, keep, ms,
                  filled, I, J, SY, SX):
    """atlas.PiecedSlide._fill()'s frame points for one piece: rows[i0:i1] x cols[j0:j1] taken back onto the
    slide (Piece.to_source, as numpy works it out), those inside the piece's box, on its tissue (keep, every
    ms-th pixel) and not yet drawn (filled) - their band indices (I, J) and slide positions (SY, SX), in C
    order; returns how many."""
    kh, kw = keep.shape
    n = 0
    for i in range(i0, i1):
        dy = rows[i] - at0
        for j in range(j0, j1):
            dx = cols[j] - at1
            sy = cy + m10 * dx + m11 * dy
            sx = cx + m00 * dx + m01 * dy
            if not (sy >= pr0 and sy < pr1 and sx >= pc0 and sx < pc1):
                continue
            mi = min(max(int(_floor_div(sy - pr0, ms)), 0), kh - 1)
            mj = min(max(int(_floor_div(sx - pc0, ms)), 0), kw - 1)
            if not keep[mi, mj] or filled[i, j]:
                continue
            I[n], J[n], SY[n], SX[n] = i, j, sy, sx
            n += 1
    return n


@njit(nogil=True, cache=True)
def pieced_values(src, I, J, SY, SX, n, a0, b0, step, out, filled):
    """... and their values: src (the slide from row a0, column b0, every step-th pixel) at each point,
    map_coordinates order 1, "nearest", into out (float32), the points marked drawn."""
    for k in range(n):
        r = (SY[k] - 0.5 - a0) / step
        c = (SX[k] - 0.5 - b0) / step
        out[I[k], J[k]] = np.float32(interp1(src, r, c, True, 0.0))
        filled[I[k], J[k]] = True


@njit(nogil=True, cache=True)
def tps_eval(x, y, eps, shift, scale, powers, coeffs, out):
    """A thin-plate spline's values at points x (m x 2): scipy's RBFInterpolator(kernel "thin_plate_spline") as it
    evaluates them - the kernel r^2 log r between eps-scaled points and centers y, then the polynomial of the
    shifted and scaled point (monomials `powers`), weighted by coeffs - summed point by point instead of building
    the m x n matrix. The one loop here not held to the numpy path to the last bit: the sums' order differs (some
    1e-8 um at the most; tests/test_atlas_fast.py holds it to that)."""
    n, m, d_out = y.shape[0], powers.shape[0], coeffs.shape[1]
    if d_out == 2:                              # (a warp: two outputs) the same sums, each in a register, the
        ye = np.empty((n, 2))                   # centers scaled once - to the bit as below, 1.3 x faster
        for j in range(n):
            ye[j, 0] = y[j, 0] * eps
            ye[j, 1] = y[j, 1] * eps
        c0 = np.ascontiguousarray(coeffs[:, 0])
        c1 = np.ascontiguousarray(coeffs[:, 1])
        for i in range(x.shape[0]):
            x0, x1 = x[i, 0] * eps, x[i, 1] * eps
            a0 = 0.0
            a1 = 0.0
            for j in range(n):
                d0 = x0 - ye[j, 0]
                d1 = x1 - ye[j, 1]
                r2 = d0 * d0 + d1 * d1
                if r2 > 0.0:
                    k = 0.5 * r2 * np.log(r2)
                    a0 += k * c0[j]
                    a1 += k * c1[j]
            h0 = (x[i, 0] - shift[0]) / scale[0]
            h1 = (x[i, 1] - shift[1]) / scale[1]
            for q in range(m):
                v = 1.0
                for _ in range(powers[q, 0]):
                    v *= h0
                for _ in range(powers[q, 1]):
                    v *= h1
                a0 += v * c0[n + q]
                a1 += v * c1[n + q]
            out[i, 0] = a0
            out[i, 1] = a1
        return
    for i in range(x.shape[0]):
        x0, x1 = x[i, 0] * eps, x[i, 1] * eps
        for c in range(d_out):
            out[i, c] = 0.0
        for j in range(n):
            d0 = x0 - y[j, 0] * eps
            d1 = x1 - y[j, 1] * eps
            r2 = d0 * d0 + d1 * d1
            if r2 > 0.0:
                k = 0.5 * r2 * np.log(r2)                       # r^2 log r
                for c in range(d_out):
                    out[i, c] += k * coeffs[j, c]
        h0 = (x[i, 0] - shift[0]) / scale[0]
        h1 = (x[i, 1] - shift[1]) / scale[1]
        for q in range(m):
            v = 1.0
            for _ in range(powers[q, 0]):
                v *= h0
            for _ in range(powers[q, 1]):
                v *= h1
            for c in range(d_out):
                out[i, c] += v * coeffs[n + q, c]


@njit(nogil=True, cache=True)
def _unmixed_px(t, s, frac, bg):
    """One pixel of a channel with its bleed-through taken off (Slide._unmixed's arithmetic, in float32): t the
    target's pixel, s the source's; 0 where t is 0 (no image there), else rint(t - frac * max(s - bg, 0)) held
    to 1-65535."""
    if t <= 0:
        return np.float32(0.0)
    d = np.float32(s) - bg
    if d < np.float32(0.0):
        d = np.float32(0.0)
    v = np.rint(np.float32(t) - frac * d)
    if v < np.float32(1.0):
        v = np.float32(1.0)
    elif v > np.float32(65535.0):
        v = np.float32(65535.0)
    return v


@njit(nogil=True, cache=True)
def unmix_view(tsrc, ssrc, k, h, w, step, frac, bg, out):
    """out (float32) = Slide.crop()'s image of a corrected channel straight off two files' blocks - the target's
    tsrc and the source's ssrc, the same block of each - seen turned k quarter turns clockwise (turned_copy()'s
    view, (h, w)), every step-th pixel, each pixel _unmixed_px: the numpy path's crops and arithmetic in one
    pass, each file row read once along its length. `frac`, `bg` float32."""
    nr, nc = out.shape
    if k == 0 or k == 2:
        for a in range(nr):
            for b in range(nc):
                out[a, b] = _unmixed_px(_view_px(tsrc, k, h, w, a * step, b * step),
                                        _view_px(ssrc, k, h, w, a * step, b * step), frac, bg)
    else:
        for b in range(nc):
            for a in range(nr):
                out[a, b] = _unmixed_px(_view_px(tsrc, k, h, w, a * step, b * step),
                                        _view_px(ssrc, k, h, w, a * step, b * step), frac, bg)


@njit(nogil=True, cache=True)
def unmix_view_block_sums(tsrc, ssrc, k, h, w, step, f, frac, bg, sums):
    """view_block_sums() of a corrected channel (each pixel _unmixed_px of the target's and the source's), whole
    numbers into sums (int64; zeros to start), the last partial blocks filled out by repeating the last row
    and column, as there."""
    nr = (h + step - 1) // step
    nc = (w + step - 1) // step
    nbr, nbc = sums.shape
    if k == 0 or k == 2:
        for a in range(nr):
            ba = a // f
            for bb in range(nbc):
                t = 0
                for q in range(bb * f, min(nc, bb * f + f)):
                    t += np.int64(_unmixed_px(_view_px(tsrc, k, h, w, a * step, q * step),
                                              _view_px(ssrc, k, h, w, a * step, q * step), frac, bg))
                sums[ba, bb] += t
    else:
        for q in range(nc):
            bb = q // f
            for ba in range(nbr):
                t = 0
                for a in range(ba * f, min(nr, ba * f + f)):
                    t += np.int64(_unmixed_px(_view_px(tsrc, k, h, w, a * step, q * step),
                                              _view_px(ssrc, k, h, w, a * step, q * step), frac, bg))
                sums[ba, bb] += t
    pr = nbr * f - nr
    pc = nbc * f - nc
    if pr > 0:
        for q in range(nc):
            sums[nbr - 1, q // f] += pr * np.int64(_unmixed_px(_view_px(tsrc, k, h, w, (nr - 1) * step, q * step),
                                                                 _view_px(ssrc, k, h, w, (nr - 1) * step, q * step),
                                                                 frac, bg))
    if pc > 0:
        for a in range(nr):
            sums[a // f, nbc - 1] += pc * np.int64(_unmixed_px(_view_px(tsrc, k, h, w, a * step, (nc - 1) * step),
                                                                 _view_px(ssrc, k, h, w, a * step, (nc - 1) * step),
                                                                 frac, bg))
    if pr > 0 and pc > 0:
        sums[nbr - 1, nbc - 1] += pr * pc * np.int64(
            _unmixed_px(_view_px(tsrc, k, h, w, (nr - 1) * step, (nc - 1) * step),
                        _view_px(ssrc, k, h, w, (nr - 1) * step, (nc - 1) * step), frac, bg))


@njit(nogil=True, cache=True)
def _reflect(i, n):
    """ndimage's "reflect" edge: index i of a line n long, mirrored about its ends (d c b a | a b c d | d c b a)."""
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        if i >= n:
            i = 2 * n - i - 1
    return i


@njit(nogil=True, cache=True)
def gauss_down(x, wt, out):
    """ndimage.correlate1d(x, wt, axis=0) for a float32 x and symmetric float64 weights wt (2r + 1), edges
    "reflect", into float32 out: ndimage's own sum for symmetric weights - x * wt[r], then the pairs from the
    farthest in, (x[i - t] + x[i + t]) * wt[r - t] for t = r .. 1 - in float64, so to the last bit."""
    h, w = x.shape
    r = (wt.shape[0] - 1) // 2
    acc = np.empty(w, np.float64)
    for i in range(h):
        c = wt[r]
        for j in range(w):
            acc[j] = np.float64(x[i, j]) * c
        for t in range(r, 0, -1):
            a = _reflect(i - t, h)
            b = _reflect(i + t, h)
            k = wt[r - t]
            for j in range(w):
                acc[j] += (np.float64(x[a, j]) + np.float64(x[b, j])) * k
        for j in range(w):
            out[i, j] = np.float32(acc[j])


@njit(nogil=True, cache=True)
def gauss_across(x, wt, out):
    """gauss_down() along each row (axis 1)."""
    h, w = x.shape
    r = (wt.shape[0] - 1) // 2
    line = np.empty(w + 2 * r, np.float64)
    for i in range(h):
        for j in range(w + 2 * r):
            line[j] = np.float64(x[i, _reflect(j - r, w)])
        for j in range(w):
            acc = line[j + r] * wt[r]
            for t in range(r, 0, -1):
                acc += (line[j + r - t] + line[j + r + t]) * wt[r - t]
            out[i, j] = np.float32(acc)


@njit(nogil=True, cache=True)
def box_extreme(x, r, out, take_max):
    """ndimage.maximum_filter(x, size=2r + 1) (minimum_filter, take_max False) into out, for x without NaN:
    the windows cut short at x's edges, which is what its "reflect" edges come to (a mirrored value is one
    the window holds anyway) - along each row, then down the columns."""
    h, w = x.shape
    k = 2 * r + 1
    m = -(-(w + 2 * r) // k) * k
    pad, g, hh = np.empty(m, x.dtype), np.empty(m, x.dtype), np.empty(m, x.dtype)
    tmp = np.empty((h, w), x.dtype)
    if take_max:
        pad[:] = -np.inf if x.dtype.kind == "f" else 0
    else:
        pad[:] = np.inf if x.dtype.kind == "f" else 255
    for i in range(h):
        _row_extreme(x[i], r, pad, g, hh, tmp[i], take_max)
    _down_columns(tmp, r, out, take_max)


@njit(nogil=True, cache=True)
def nuclei_strip(sub, w1, w2, floor, r_peak, r_edge, dog, tissue, peak):
    """detect_nuclei's band-pass of one strip `sub` (float32, finite): dog = gauss(w1) - gauss(w2); tissue
    where gauss(w2) > floor everywhere within r_edge (a square); peak where dog is the largest within r_peak
    (a square), above 0 and in the tissue - as ndimage's filters give them, to the last bit."""
    h, w = sub.shape
    t1 = np.empty((h, w), np.float32)
    g1 = np.empty((h, w), np.float32)
    g2 = np.empty((h, w), np.float32)
    gauss_down(sub, w1, t1)
    gauss_across(t1, w1, g1)
    gauss_down(sub, w2, t1)
    gauss_across(t1, w2, g2)
    above = np.empty((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            dog[i, j] = g1[i, j] - g2[i, j]
            above[i, j] = 1 if g2[i, j] > floor else 0
    low = np.empty((h, w), np.uint8)
    box_extreme(above, r_edge, low, False)
    box_extreme(dog, r_peak, t1, True)
    for i in range(h):
        for j in range(w):
            tissue[i, j] = low[i, j] > 0
            peak[i, j] = dog[i, j] == t1[i, j] and dog[i, j] > 0 and low[i, j] > 0
