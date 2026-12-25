"""Optional help from the graphics card (GPU) for the heaviest per-pixel work: the depth buffers and colour checks of
the refine step, and painting colours. Runs through OpenCL, which NVIDIA, AMD and Intel graphics drivers all provide;
needs the GPU add-on (pyopencl). Anything that goes wrong on the card hands the work back to the processor (CPU) for
the rest of the build, so a model never depends on it. Results match the CPU path up to float rounding.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np

log = logging.getLogger(__name__)
logging.getLogger("pyopencl").setLevel(logging.WARNING)  # its build-cache notes would fill build.log
_wanted = False
_state = None  # (pyopencl, context, queue) after the first use; False if the card could not be started
_programs: dict = {}
problem: str | None = None  # why the card was given up during this build (goes into the report)
used: str | None = None  # the card in use (its name), once started


class Failed(Exception):
    pass


def device():
    """The OpenCL graphics card this PC would use, or None. A separate card is preferred over built-in graphics."""
    try:
        import pyopencl as cl

        gpus = []
        for p in cl.get_platforms():
            try:
                gpus += p.get_devices(cl.device_type.GPU)
            except cl.Error:  # this platform has no graphics device
                pass
    except Exception:
        return None
    return max(gpus, key=lambda d: (not d.host_unified_memory, d.max_compute_units * d.max_clock_frequency), default=None)


def name() -> str | None:
    d = device()
    return d.name.strip() if d is not None else None


def enable(on: bool) -> None:
    global _wanted, problem
    _wanted, problem = on, None


def on() -> bool:
    global _state, used
    if _wanted and _state is None:
        _state = False
        d = device()
        if d is None:
            fail("no OpenCL graphics card found (is the GPU add-on installed and the graphics driver up to date?)")
        else:
            import pyopencl as cl

            try:
                ctx = cl.Context([d])
                _state = (cl, ctx, cl.CommandQueue(ctx))
                used = d.name.strip()
                log.info("GPU: %s", used)
            except Exception as e:
                fail(e)
    return bool(_wanted and _state)


def fail(e) -> None:
    """Give the card up for the rest of this build; the CPU carries on."""
    global _wanted, problem
    _wanted = False
    problem = str(e)[:200] if isinstance(e, str) else f"{type(e).__name__}: {e}"[:200]
    log.warning("GPU not used from here on (%s); continuing on the CPU", problem)


def _kernels(maxv: int, *names: str):
    cl, ctx, _ = _state
    if maxv not in _programs:
        with warnings.catch_warnings():  # compiler chatter (e.g. NVIDIA's build log) is not an error
            warnings.simplefilter("ignore")
            _programs[maxv] = cl.Program(ctx, SRC).build(options=[f"-DMAXV={maxv}"])
    return [cl.Kernel(_programs[maxv], n) for n in names]


def _up(a: np.ndarray, writable: bool = False):
    cl, ctx, _ = _state
    mode = cl.mem_flags.READ_WRITE if writable else cl.mem_flags.READ_ONLY  # writing a read-only buffer is undefined in OpenCL
    return cl.Buffer(ctx, mode | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))


def _out(nbytes: int):
    cl, ctx, _ = _state
    return cl.Buffer(ctx, cl.mem_flags.READ_WRITE, max(4, nbytes))


def _r(n: int, m: int = 64) -> int:  # launch sizes rounded up (the kernels skip the extra items)
    return max(m, -(-n // m) * m)


def _p(r, t, k) -> np.ndarray:
    return (k @ np.column_stack([r, t])).astype(np.float32).ravel()


class Refiner:
    """refine()'s per-pass work for all photos at once: half-size depth buffers of the current shape, then per surface
    voxel the number of photos that see it and the colour spread at each depth along its normal (mesh._spread)."""

    def __init__(self, blur, cams, ks, views, depths):
        _, _, self.q = _state
        iw = np.array([blur[i].shape[1] for i in views], np.int32)
        ih = np.array([blur[i].shape[0] for i in views], np.int32)
        zw, zh = np.maximum(1, iw // 2), np.maximum(1, ih // 2)
        ioff = np.concatenate([[0], np.cumsum(iw.astype(np.int64) * ih * 3)])
        if ioff[-1] >= 2**31:
            raise Failed("the photos are too large for one buffer on the card")
        zoff = np.concatenate([[0], np.cumsum(zw.astype(np.int64) * zh)])
        p = np.stack([_p(*cams[i], ks[i]) for i in views])
        pz = p.reshape(-1, 3, 4).copy()
        pz[:, :2] *= 0.5
        self.nv, self.nd, self.zsize, self.zmax = len(views), len(depths), int(zoff[-1]), (int(zw.max()), int(zh.max()))
        self.args = dict(
            img=_up(np.concatenate([blur[i].ravel() for i in views])), ioff=_up(ioff[:-1].astype(np.int32)), iw=_up(iw), ih=_up(ih),
            p=_up(p), pz=_up(pz.ravel()), c=_up(np.stack([-cams[i][0].T @ cams[i][1] for i in views]).astype(np.float32)),
            zoff=_up(zoff[:-1].astype(np.int32)), zw=_up(zw), zh=_up(zh), depths=_up(np.array(depths, np.float32)))
        self.zraw, self.zb = _out(4 * self.zsize), _out(4 * self.zsize)
        self.k_splat, self.k_erode, self.k_spread = _kernels(_r(self.nv, 16), "splat", "erode", "spread")

    def spread(self, occluders, pts, nrm, vox: float):
        """(n_seen, mad) like mesh._spread, or None if the card failed (the caller then uses the CPU)."""
        try:
            cl, _, q = _state
            a = self.args
            cl.enqueue_fill_buffer(q, self.zraw, np.int32(0x7F800000), 0, 4 * self.zsize)  # +inf as float bits
            no = len(occluders)
            self.k_splat(q, (_r(no), self.nv), None, _up(occluders.astype(np.float32)), np.int32(no), a["pz"], a["zw"], a["zh"], a["zoff"], self.zraw)
            self.k_erode(q, (_r(self.zmax[0], 16), _r(self.zmax[1], 16), self.nv), None, self.zraw, self.zb, a["zw"], a["zh"], a["zoff"])
            n = len(pts)
            mad, seen = np.empty((self.nd, n), np.float32), np.empty(n, np.int32)
            mad_b, seen_b = _out(mad.nbytes), _out(seen.nbytes)
            self.k_spread(q, (_r(n), self.nd), None, _up(pts.astype(np.float32)), _up(nrm.astype(np.float32)), np.int32(n), np.int32(self.nv),
                          a["p"], a["c"], a["img"], a["ioff"], a["iw"], a["ih"], self.zb, a["zoff"], a["zw"], a["zh"], a["depths"],
                          np.float32(vox), mad_b, seen_b)
            cl.enqueue_copy(q, mad, mad_b)
            cl.enqueue_copy(q, seen, seen_b)
            q.finish()
            return seen, mad
        except Exception as e:
            fail(e)
            return None


class Painter:
    """colour_points()'s per-photo update on the card: keeps the 3 most head-on cameras' colours per point there."""

    def __init__(self, pts, nrm):
        _, _, self.q = _state
        self.n = len(pts)
        self.pts, self.nrm = _up(pts.astype(np.float32)), _up(nrm.astype(np.float32))
        self.bw, self.bc = _up(np.zeros((self.n, 3), np.float32), True), _up(np.zeros((self.n, 3, 3), np.uint8), True)
        (self.k_paint,) = _kernels(16, "paint")

    def add(self, img, r, t, k, zbuf, zs: float, tol: float) -> None:
        try:
            h, w = img.shape[:2]
            c = (-r.T @ t).astype(np.float32)
            self.k_paint(self.q, (_r(self.n),), None, self.pts, self.nrm, np.int32(self.n), _up(_p(r, t, k)), *[np.float32(x) for x in c],
                         _up(img), np.int32(w), np.int32(h), _up(zbuf.astype(np.float32)), np.int32(zbuf.shape[1]), np.int32(zbuf.shape[0]),
                         np.float32(zs), np.float32(tol), self.bw, self.bc)
            self.q.finish()  # one photo at a time on the card: its upload is freed before the next
        except Exception as e:
            fail(e)
            raise Failed(str(e)) from None

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        cl, _, q = _state
        bw, bc = np.empty((self.n, 3), np.float32), np.empty((self.n, 3, 3), np.uint8)
        cl.enqueue_copy(q, bw, self.bw)
        cl.enqueue_copy(q, bc, self.bc)
        q.finish()
        return bw, bc


SRC = r"""
// P = K[R|t], row-major 3x4; K's last row is (0,0,1), so .z is the camera depth
inline float3 proj(__global const float *P, float3 p) {
    return (float3)(P[0]*p.x + P[1]*p.y + P[2]*p.z + P[3], P[4]*p.x + P[5]*p.y + P[6]*p.z + P[7], P[8]*p.x + P[9]*p.y + P[10]*p.z + P[11]);
}

// bilinear colour like cv2.remap INTER_LINEAR on uint8 (positions in 1/32 px, edge pixels repeated, result rounded)
inline float3 sample(__global const uchar *im, int w, int h, float u, float v) {
    int X = (int)rint(u * 32.0f), Y = (int)rint(v * 32.0f);
    int x0 = clamp(X >> 5, 0, w - 1), y0 = clamp(Y >> 5, 0, h - 1), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float ax = (X & 31) / 32.0f, ay = (Y & 31) / 32.0f;
    float3 a = convert_float3(vload3(y0 * w + x0, im)), b = convert_float3(vload3(y0 * w + x1, im));
    float3 c = convert_float3(vload3(y1 * w + x0, im)), d = convert_float3(vload3(y1 * w + x1, im));
    return rint(mix(mix(a, b, ax), mix(c, d, ax), ay));
}

// nearest depth per half-size pixel; positive floats order like their int bits, so atomic_min works on them
__kernel void splat(__global const float *pts, int n, __global const float *PZ, __global const int *zw, __global const int *zh,
                    __global const int *zoff, __global int *zraw) {
    int i = get_global_id(0), k = get_global_id(1);
    if (i >= n) return;
    float3 q = proj(PZ + 12 * k, vload3(i, pts));
    if (!(q.z > 0)) return;
    float u = q.x / q.z, v = q.y / q.z;
    if (!(u >= 0 && v >= 0 && u < zw[k] && v < zh[k])) return;
    atomic_min(zraw + zoff[k] + (int)v * zw[k] + (int)u, as_int(q.z));
}

// 3x3 minimum (fills pinholes between splats), like cv2.erode
__kernel void erode(__global const int *zraw, __global float *zb, __global const int *zw, __global const int *zh, __global const int *zoff) {
    int x = get_global_id(0), y = get_global_id(1), k = get_global_id(2), w = zw[k], h = zh[k];
    if (x >= w || y >= h) return;
    int m = 0x7F800000;
    for (int dy = max(y - 1, 0); dy <= min(y + 1, h - 1); dy++)
        for (int dx = max(x - 1, 0); dx <= min(x + 1, w - 1); dx++)
            m = min(m, zraw[zoff[k] + dy * w + dx]);
    zb[zoff[k] + y * w + x] = as_float(m);
}

inline void isort(float *a, int n) {
    for (int i = 1; i < n; i++) { float x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
}

// one item per (surface voxel, depth): colours from the photos that see the voxel, looked at deeper along its normal;
// mad = mean over B,G,R of the median absolute deviation (as mesh._spread)
__kernel void spread(__global const float *pts, __global const float *nrm, int n, int nv, __global const float *P, __global const float *C,
                     __global const uchar *img, __global const int *ioff, __global const int *iw, __global const int *ih,
                     __global const float *zb, __global const int *zoff, __global const int *zw, __global const int *zh,
                     __global const float *depths, float vox, __global float *mad, __global int *nseen) {
    int i = get_global_id(0), d = get_global_id(1);
    if (i >= n) return;
    float3 p = vload3(i, pts), nn = vload3(i, nrm), q = p - nn * (depths[d] * vox);
    float s0[MAXV], s1[MAXV], s2[MAXV];
    int m = 0;
    for (int k = 0; k < nv; k++) {
        __global const float *Pk = P + 12 * k;
        float3 h = proj(Pk, p);
        float u = h.x / h.z, v = h.y / h.z;
        int w = iw[k], hh = ih[k];
        float3 view = vload3(k, C) - p;
        float cs = dot(nn, view) / (length(view) + 1e-9f);
        if (!(h.z > 0 && cs > 0.15f && u >= 1 && v >= 1 && u < w - 2 && v < hh - 2)) continue;
        int zu = clamp((int)(u * 0.5f), 0, zw[k] - 1), zv = clamp((int)(v * 0.5f), 0, zh[k] - 1);
        if (!(h.z <= zb[zoff[k] + zv * zw[k] + zu] + 1.5f * vox)) continue;
        float3 hq = proj(Pk, q);
        float uq = hq.x / hq.z, vq = hq.y / hq.z;
        if (!(uq >= 1 && vq >= 1 && uq < w - 2 && vq < hh - 2)) continue;
        float3 c = sample(img + ioff[k], w, hh, uq, vq);
        s0[m] = c.x; s1[m] = c.y; s2[m] = c.z; m++;
    }
    if (d == 0) nseen[i] = m;
    if (m == 0) { mad[d * n + i] = NAN; return; }
    float tot = 0.0f;
    float *ch[3] = {s0, s1, s2};
    for (int c = 0; c < 3; c++) {
        float *s = ch[c];
        isort(s, m);
        float med = (s[(m - 1) / 2] + s[m / 2]) / 2;
        for (int j = 0; j < m; j++) s[j] = fabs(s[j] - med);
        isort(s, m);
        tot += (s[(m - 1) / 2] + s[m / 2]) / 2;
    }
    mad[d * n + i] = tot / 3;
}

// one photo's update of the 3 best (most head-on) colours per point (as mesh.colour_points)
__kernel void paint(__global const float *pts, __global const float *nrm, int n, __global const float *P, float cx, float cy, float cz,
                    __global const uchar *img, int w, int h, __global const float *zb, int zw, int zh, float zs, float tol,
                    __global float *bw, __global uchar *bc) {
    int i = get_global_id(0);
    if (i >= n) return;
    float3 p = vload3(i, pts), hq = proj(P, p);
    float u = hq.x / hq.z, v = hq.y / hq.z;
    float3 view = (float3)(cx, cy, cz) - p;
    view /= length(view) + 1e-12f;
    float cs = dot(vload3(i, nrm), view);
    if (!(hq.z > 0 && cs > 0.1f && u >= 0 && v >= 0 && u < w - 1 && v < h - 1)) return;
    int zu = clamp((int)(u * zs), 0, zw - 1), zv = clamp((int)(v * zs), 0, zh - 1);
    if (!(hq.z <= zb[zv * zw + zu] + tol)) return;
    int pos = (bw[3 * i] >= cs) + (bw[3 * i + 1] >= cs) + (bw[3 * i + 2] >= cs);  // a new camera goes after equal weights
    if (pos > 2) return;
    for (int s = 2; s > pos; s--) { bw[3 * i + s] = bw[3 * i + s - 1]; vstore3(vload3(3 * i + s - 1, bc), 3 * i + s, bc); }
    bw[3 * i + pos] = cs;
    vstore3(convert_uchar3(sample(img, w, h, u, v)), 3 * i + pos, bc);
}
"""
