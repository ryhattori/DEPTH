"""The atlas loops that also run on an NVIDIA GPU (CuPy, where accel finds one): the arithmetic of _atlas_kernel's
loops, statement for statement, in the same precision and without fused multiply-adds - so the same values to the
bit, only sooner. Imported only through atlas._gpu(); any failure there falls back to the compiled CPU loop.

    rebuild_volume   reconstruct()'s volume, every voxel at once (_atlas_kernel.rebuild_slice per slice)
"""
from __future__ import annotations

import numpy as np

_OPTIONS = ("--std=c++11", "-fmad=false")       # no a * b + c contraction: the CPU loop has none
_KERNELS: dict = {}

_REBUILD = r'''
static inline double bilin_f(const float* buf, long long off, long long h, long long w, double row, double col) {
    if (row < 0.0) row = 0.0; else if (row > (double)(h - 1)) row = (double)h - 1.0;
    if (col < 0.0) col = 0.0; else if (col > (double)(w - 1)) col = (double)w - 1.0;
    long long r0 = (long long)floor(row), c0 = (long long)floor(col);
    long long r1 = r0 + 1 < h - 1 ? r0 + 1 : h - 1, c1 = c0 + 1 < w - 1 ? c0 + 1 : w - 1;
    double tr = row - (double)r0, tc = col - (double)c0;
    double a = (double)buf[off + r0 * w + c0] * (1.0 - tc) + (double)buf[off + r0 * w + c1] * tc;
    double b = (double)buf[off + r1 * w + c0] * (1.0 - tc) + (double)buf[off + r1 * w + c1] * tc;
    return a * (1.0 - tr) + b * tr;
}
static inline double bilin_d(const double* buf, long long off, long long h, long long w, double row, double col) {
    if (row < 0.0) row = 0.0; else if (row > (double)(h - 1)) row = (double)h - 1.0;
    if (col < 0.0) col = 0.0; else if (col > (double)(w - 1)) col = (double)w - 1.0;
    long long r0 = (long long)floor(row), c0 = (long long)floor(col);
    long long r1 = r0 + 1 < h - 1 ? r0 + 1 : h - 1, c1 = c0 + 1 < w - 1 ? c0 + 1 : w - 1;
    double tr = row - (double)r0, tc = col - (double)c0;
    double a = buf[off + r0 * w + c0] * (1.0 - tc) + buf[off + r0 * w + c1] * tc;
    double b = buf[off + r1 * w + c0] * (1.0 - tc) + buf[off + r1 * w + c1] * tc;
    return a * (1.0 - tr) + b * tr;
}
// S: per section 24 doubles: C[3] N[3] U[3] W[3] hx hy upx near_b near_a full_b full_a kmin kmax uw_x0 uw_y0 uw_step
// I: per section 7 int64: img_off img_h img_w has_unwarp uw_off uw_h uw_w
extern "C" __global__ void rebuild(const double* zs, const double* ca, const double* cb, const double* S,
                                   const long long* I, const float* imgs, const unsigned char* tis,
                                   const double* uw_qx, const double* uw_qy, unsigned short* data, short* src,
                                   int nt, int na, int nb, int n_sec, int n_ch, long long img_total,
                                   int k, int o0, int o1, int linear) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)nt * na * nb;
    if (idx >= total) return;
    int b = (int)(idx % nb);
    int a = (int)((idx / nb) % na);
    int t = (int)(idx / ((long long)nb * na));
    double z = zs[t], pa = ca[a], pb = cb[b];
    int best = -1, behind = -1, ahead = -1;
    double best_d = 1.0 / 0.0, behind_d = -1.0 / 0.0, ahead_d = 1.0 / 0.0;
    for (int i = 0; i < n_sec; ++i) {
        const double* s = S + 24 * (long long)i;
        if (!(s[19] <= z && z <= s[20])) continue;
        const double *C = s, *N = s + 3, *U = s + 6, *W = s + 9;
        double d = N[k] * (z - C[k]) + N[o0] * (pa - C[o0]) + N[o1] * (pb - C[o1]);
        double x = U[k] * (z - C[k]) + U[o0] * (pa - C[o0]) + U[o1] * (pb - C[o1]);
        double y = W[k] * (z - C[k]) + W[o0] * (pa - C[o0]) + W[o1] * (pb - C[o1]);
        if (fabs(x) <= s[12] && fabs(y) <= s[13]) {
            if (d >= -s[15] && d <= s[16] && fabs(d) < best_d) { best = i; best_d = fabs(d); }
            if (linear) {
                if (d <= 0.0 && d >= -s[17] && d > behind_d) { behind = i; behind_d = d; }
                if (d >= 0.0 && d <= s[18] && d < ahead_d) { ahead = i; ahead_d = d; }
            }
        }
    }
    bool both = linear && behind >= 0 && ahead >= 0 && behind != ahead;
    float acc[16];
    for (int c = 0; c < n_ch; ++c) acc[c] = 0.0f;
    float wsum = 0.0f;
    int got = -1;
    for (int side = 0; side < (both ? 2 : 1); ++side) {
        int i; double far_;
        if (both) { i = side == 0 ? behind : ahead; far_ = side == 0 ? ahead_d : behind_d; }
        else { i = best; far_ = 0.0; }
        if (i < 0) continue;
        const double* s = S + 24 * (long long)i;
        const long long* q = I + 7 * (long long)i;
        const double *C = s, *U = s + 6, *W = s + 9;
        double x = U[k] * (z - C[k]) + U[o0] * (pa - C[o0]) + U[o1] * (pb - C[o1]);
        double y = W[k] * (z - C[k]) + W[o0] * (pa - C[o0]) + W[o1] * (pb - C[o1]);
        if (q[3]) {
            double ix = (x - s[21]) / s[23], iy = (y - s[22]) / s[23];
            double nx = bilin_d(uw_qx, q[4], q[5], q[6], iy, ix);
            double ny = bilin_d(uw_qy, q[4], q[5], q[6], iy, ix);
            x = nx; y = ny;
        }
        double col = (x + s[12]) / s[14] - 0.5;
        double row = (y + s[13]) / s[14] - 0.5;
        long long ri = (long long)rint(row), cj = (long long)rint(col);
        ri = ri < 0 ? 0 : (ri > q[1] - 1 ? q[1] - 1 : ri);
        cj = cj < 0 ? 0 : (cj > q[2] - 1 ? q[2] - 1 : cj);
        bool ok = tis[q[0] + ri * q[2] + cj] != 0;
        if (both) {
            float wt = (float)fabs(far_) * (ok ? 1.0f : 0.0f);
            for (int c = 0; c < n_ch; ++c)
                acc[c] += wt * (float)bilin_f(imgs + (long long)c * img_total, q[0], q[1], q[2], row, col);
            wsum += wt;
        } else if (ok) {
            for (int c = 0; c < n_ch; ++c)
                acc[c] = (float)bilin_f(imgs + (long long)c * img_total, q[0], q[1], q[2], row, col);
            got = i;
        }
    }
    if (both) {
        if (wsum > 0.0f) {
            for (int c = 0; c < n_ch; ++c) acc[c] = acc[c] / wsum;
            got = fabs(behind_d) <= fabs(ahead_d) ? behind : ahead;
        } else {
            for (int c = 0; c < n_ch; ++c) acc[c] = 0.0f;
        }
    }
    for (int c = 0; c < n_ch; ++c) {
        float v = got >= 0 ? rintf(acc[c]) : 0.0f;
        v = v < 0.0f ? 0.0f : (v > 65535.0f ? 65535.0f : v);
        data[(long long)c * total + idx] = (unsigned short)v;
    }
    src[idx] = (short)got;
}
'''
MAX_CHANNELS = 16


def _kernel(cp, name, source):
    if name not in _KERNELS:
        _KERNELS[name] = cp.RawKernel(source, name, options=_OPTIONS)
    return _KERNELS[name]


def warm(cp) -> None:
    """The loops compiled now (read back from CuPy's cache after the first time)."""
    _kernel(cp, "rebuild", _REBUILD).compile()


def rebuild_volume(cp, zs, k, o0, o1, ca, cb, C, N, U, W, hx, hy, upx, near_b, near_a, full_b, full_a, kmin, kmax,
                   imgs, img_off, img_h, img_w, tis, has_unwarp, uw_x0, uw_y0, uw_step, uw_off, uw_h, uw_w,
                   uw_qx, uw_qy, linear):
    """reconstruct()'s volume on the GPU, a block of slices at a time (sized to the card's free memory): yields
    (first slice, data (channels, slices, A, B) uint16, src (slices, A, B) int16) as host arrays, the slices along
    axis k in order - what _atlas_kernel.rebuild_slice fills slice by slice."""
    n_sec, n_ch = len(hx), int(imgs.shape[0])
    if n_ch > MAX_CHANNELS:
        raise ValueError("too many channels for the GPU loop")
    S = np.zeros((n_sec, 24), np.float64)
    S[:, 0:3], S[:, 3:6], S[:, 6:9], S[:, 9:12] = C, N, U, W
    for j, v in enumerate((hx, hy, upx, near_b, near_a, full_b, full_a, kmin, kmax, uw_x0, uw_y0, uw_step)):
        S[:, 12 + j] = v
    I = np.stack([img_off[:n_sec], img_h, img_w, np.asarray(has_unwarp, np.int64), uw_off[:n_sec], uw_h, uw_w],  # noqa: E741
                 axis=1).astype(np.int64)
    kern = _kernel(cp, "rebuild", _REBUILD)
    g = [cp.asarray(np.ascontiguousarray(x)) for x in (ca, cb, S, I, imgs.astype(np.float32, copy=False),
                                                       tis.astype(np.uint8, copy=False), uw_qx, uw_qy)]
    na, nb, nt = len(ca), len(cb), len(zs)
    per_slice = na * nb * (2 * n_ch + 2)
    free = int(cp.cuda.Device().mem_info[0])
    block = int(max(1, min(nt, 64, (0.5 * free) // max(1, per_slice))))
    for t0 in range(0, nt, block):
        n = min(block, nt - t0)
        d = cp.zeros((n_ch, n, na, nb), cp.uint16)
        s = cp.empty((n, na, nb), cp.int16)
        total = n * na * nb
        kern(((total + 255) // 256,), (256,),
             (cp.asarray(np.ascontiguousarray(zs[t0:t0 + n], np.float64)), g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7],
              d, s, np.int32(n), np.int32(na), np.int32(nb), np.int32(n_sec), np.int32(n_ch),
              np.int64(imgs.shape[1]), np.int32(k), np.int32(o0), np.int32(o1), np.int32(bool(linear))))
        out = t0, cp.asnumpy(d), cp.asnumpy(s)
        del d, s
        yield out
