// Painting the model from the photos: triangles to texels, one depth picture per photo, then two-band blending of the best photos.
// No threads in here: the caller runs one range of points per thread.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int K = 5, KH = 3;  // photos kept per point: by their weights, and of those the ones kept with fine detail

inline void sample(const uint8_t* img, int w, int h, float u, float v, float* out) {  // bilinear, edge pixels repeated
    u = std::min(std::max(u, 0.f), w - 1.f); v = std::min(std::max(v, 0.f), h - 1.f);
    int x = std::min((int)u, w - 2), y = std::min((int)v, h - 2);
    float a = u - x, b = v - y;
    const uint8_t* p = img + 3 * ((size_t)y * w + x);
    for (int c = 0; c < 3; c++)
        out[c] = (1 - b) * ((1 - a) * p[c] + a * p[c + 3]) + b * ((1 - a) * p[3 * w + c] + a * p[3 * w + c + 3]);
}
}

// Which triangle covers each texel's centre, and where on it (weights of the 2nd and 3rd corner, in 1/65535).
API void uv_raster(const float* uv, const int32_t* faces, int nf, int size, int32_t* tri, uint16_t* bary) {
    for (int f = 0; f < nf; f++) {
        const float *a = uv + 2 * faces[3 * f], *b = uv + 2 * faces[3 * f + 1], *c = uv + 2 * faces[3 * f + 2];
        double v0x = b[0] - a[0], v0y = b[1] - a[1], v1x = c[0] - a[0], v1y = c[1] - a[1], den = v0x * v1y - v1x * v0y;
        if (std::fabs(den) < 1e-9) continue;
        int x0 = std::max(0, (int)std::floor(std::min({a[0], b[0], c[0]}) - 0.5f)), x1 = std::min(size - 1, (int)std::ceil(std::max({a[0], b[0], c[0]})));
        int y0 = std::max(0, (int)std::floor(std::min({a[1], b[1], c[1]}) - 0.5f)), y1 = std::min(size - 1, (int)std::ceil(std::max({a[1], b[1], c[1]})));
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                double px = x + 0.5 - a[0], py = y + 0.5 - a[1];
                double v = (px * v1y - v1x * py) / den, w = (v0x * py - px * v0y) / den;
                if (v < -1e-4 || w < -1e-4 || 1 - v - w < -1e-4) continue;
                size_t i = (size_t)y * size + x;
                tri[i] = f;
                bary[2 * i] = (uint16_t)(std::min(std::max(v, 0.), 1.) * 65535 + 0.5);
                bary[2 * i + 1] = (uint16_t)(std::min(std::max(w, 0.), 1.) * 65535 + 0.5);
            }
    }
}

// Nearest depth of the triangles at every pixel; uvz: the corners as (pixel x, pixel y, depth). buf starts at infinity.
API void depth_raster(const float* uvz, const int32_t* faces, int nf, int w, int h, float* buf) {
    for (int f = 0; f < nf; f++) {
        const float *a = uvz + 3 * faces[3 * f], *b = uvz + 3 * faces[3 * f + 1], *c = uvz + 3 * faces[3 * f + 2];
        if (!(a[2] > 0 && b[2] > 0 && c[2] > 0)) continue;
        float v0x = b[0] - a[0], v0y = b[1] - a[1], v1x = c[0] - a[0], v1y = c[1] - a[1], den = v0x * v1y - v1x * v0y;
        if (std::fabs(den) < 1e-9f) continue;
        int x0 = std::max(0, (int)std::ceil(std::min({a[0], b[0], c[0]}))), x1 = std::min(w - 1, (int)std::floor(std::max({a[0], b[0], c[0]})));
        int y0 = std::max(0, (int)std::ceil(std::min({a[1], b[1], c[1]}))), y1 = std::min(h - 1, (int)std::floor(std::max({a[1], b[1], c[1]})));
        float iv = 1 / den, ia = 1 / a[2], ib = 1 / b[2] - ia, ic = 1 / c[2] - ia;  // 1/depth is linear across the picture
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                float px = x - a[0], py = y - a[1];
                float v = (px * v1y - v1x * py) * iv, u = (v0x * py - px * v0y) * iv;
                if (v < -1e-4f || u < -1e-4f || v + u > 1.0001f) continue;
                float z = 1 / (ia + v * ib + u * ic);
                float& d = buf[(size_t)y * w + x];
                if (z < d) d = z;
            }
    }
}

struct Photo {
    const uint8_t* img;   // BGR, full size
    const uint8_t* low;   // the same, blurred and small
    const float* zbuf;    // depth_raster of the model
    const uint8_t* edge;  // distance (1/8 px of zbuf) from where the depth jumps: outlines and overlaps
    const uint8_t* sharp;  // strength of the fine detail around each pixel of `low`
    int32_t w, h, lw, lh, zw, zh;
    float P[12], C[3];    // K[R|t] (full size) and the camera's position
    float focal, ls, zs, voxel, margin, whole;
};

// One photo's update of points [from, to): a point is corner weights on one triangle of `corners`.
API void paint_photo(const Photo* ph, int from, int to, const int32_t* tri, const uint16_t* bary, const int32_t* corners, const float* pos,
                     const float* nrm, uint16_t* code, uint8_t* low, int8_t* high) {
    const Photo& p = *ph;
    const float* P = p.P;
    for (int i = from; i < to; i++) {
        const int32_t* t = corners + 3 * (size_t)tri[i];
        float b1 = bary[2 * (size_t)i] * (1 / 65535.f), b2 = bary[2 * (size_t)i + 1] * (1 / 65535.f), b0 = 1 - b1 - b2;
        float q[3], n[3];
        for (int c = 0; c < 3; c++) {
            q[c] = b0 * pos[3 * t[0] + c] + b1 * pos[3 * t[1] + c] + b2 * pos[3 * t[2] + c];
            n[c] = b0 * nrm[3 * t[0] + c] + b1 * nrm[3 * t[1] + c] + b2 * nrm[3 * t[2] + c];
        }
        float vx = p.C[0] - q[0], vy = p.C[1] - q[1], vz = p.C[2] - q[2];
        float facing = n[0] * vx + n[1] * vy + n[2] * vz;
        if (facing <= 0) continue;
        float cs = facing / std::sqrt((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) * (vx * vx + vy * vy + vz * vz) + 1e-20f);
        if (cs <= 0.1f) continue;
        float z = P[8] * q[0] + P[9] * q[1] + P[10] * q[2] + P[11];
        if (z <= 0) continue;
        float u = (P[0] * q[0] + P[1] * q[1] + P[2] * q[2] + P[3]) / z, v = (P[4] * q[0] + P[5] * q[1] + P[6] * q[2] + P[7]) / z;
        if (!(u >= 0 && v >= 0 && u < p.w - 1 && v < p.h - 1)) continue;
        int zx = std::min((int)((u + 0.5f) * p.zs), p.zw - 1), zy = std::min((int)((v + 0.5f) * p.zs), p.zh - 1);
        size_t zi = (size_t)zy * p.zw + zx;
        float foot = z / (p.focal * p.zs), slope = std::sqrt(std::max(0.f, 1 - cs * cs)) / cs;  // one zbuf pixel on the surface, and its depth step
        if (z > p.zbuf[zi] + 1.5f * p.voxel + foot * (1 + std::min(slope, 6.f))) continue;  // behind another part
        float rim = std::min(1.f, p.edge[zi] / (8 * p.margin));
        float border = std::min({u, v, p.w - 1 - u, p.h - 1 - v}) / (0.06f * std::max(p.w, p.h));
        float res = p.focal / z;
        int lx = std::min((int)((u + 0.5f) * p.ls), p.lw - 1), ly = std::min((int)((v + 0.5f) * p.ls), p.lh - 1);
        float detail = 8 + p.sharp[(size_t)ly * p.lw + lx];  // 2: camera noise, so that plain patches do not decide by it
        float weight = cs * cs * res * res * std::max(0.01f, rim * rim) * std::min(1.f, std::max(0.05f, border)) * p.whole * p.whole * std::sqrt(detail);
        int now = (int)std::min(65535.f, std::max(1.f, 32768 + 1000 * std::log2(std::max(weight, 1e-20f))));
        uint16_t* cd = code + K * (size_t)i;
        if (cd[K - 1] >= now) continue;
        int at = 0;
        while (cd[at] >= now) at++;
        uint8_t* lo = low + 3 * K * (size_t)i;
        int8_t* hi = high + 3 * KH * (size_t)i;
        std::memmove(cd + at + 1, cd + at, 2 * (K - 1 - at));
        std::memmove(lo + 3 * at + 3, lo + 3 * at, 3 * (K - 1 - at));
        cd[at] = (uint16_t)now;
        float l[3], c[3];
        sample(p.low, p.lw, p.lh, (u + 0.5f) * p.ls - 0.5f, (v + 0.5f) * p.ls - 0.5f, l);
        for (int k = 0; k < 3; k++) lo[3 * at + k] = (uint8_t)(l[k] + 0.5f);
        if (at >= KH) continue;
        std::memmove(hi + 3 * at + 3, hi + 3 * at, 3 * (KH - 1 - at));
        sample(p.img, p.w, p.h, u, v, c);
        for (int k = 0; k < 3; k++) hi[3 * at + k] = (int8_t)std::lrint(std::min(127.f, std::max(-127.f, (c[k] - lo[3 * at + k]) * 0.5f)));  // in steps of 2
    }
}

// Low band: averaged over the best 4. Fine detail: from the best, or the best two where they are about equal. A photo whose
// low band is far from the others' middle (glare, a shadow, something in front) does not count.
API void blend(int from, int to, const uint16_t* code, const uint8_t* low, const int8_t* high, uint8_t* out, uint8_t* seen) {
    for (int i = from; i < to; i++) {
        const uint16_t* cd = code + K * (size_t)i;
        const uint8_t* lo = low + 3 * K * (size_t)i;
        const int8_t* hi = high + 3 * KH * (size_t)i;
        int n = 0;
        while (n < K && cd[n]) n++;
        seen[i] = n > 0;
        if (!n) continue;
        float r[K] = {0}, agree[K] = {0}, med[3];
        for (int j = 0; j < n; j++) r[j] = std::exp2((cd[j] - cd[0]) * 0.001f);
        for (int c = 0; c < 3; c++) {
            uint8_t s[K];
            for (int j = 0; j < n; j++) s[j] = lo[3 * j + c];
            std::sort(s, s + n);
            med[c] = (s[(n - 1) / 2] + s[n / 2]) * 0.5f;
        }
        for (int j = 0; j < n; j++) {
            float d = (std::fabs(lo[3 * j] - med[0]) + std::fabs(lo[3 * j + 1] - med[1]) + std::fabs(lo[3 * j + 2] - med[2])) / 3;
            agree[j] = n < 3 ? 1.f : std::min(1.f, std::max(0.001f, (45 - d) / 20));
        }
        // each weight less the next one out: nothing jumps where one photo takes another's place
        float wl[K] = {0}, wh[KH] = {0}, sl = 0, sh = 0, r3 = std::pow(r[2], 48.f);
        for (int j = 0; j < std::min(n, K - 1); j++) sl += wl[j] = (r[j] - r[K - 1] + 1e-3f * r[j]) * agree[j];
        for (int j = 0; j < std::min(n, KH); j++) sh += wh[j] = (std::max(std::pow(r[j], 48.f) - r3, 0.f) + 1e-6f * r[j]) * agree[j];
        for (int c = 0; c < 3; c++) {
            float l = 0, h = 0;
            for (int j = 0; j < std::min(n, K - 1); j++) l += wl[j] * lo[3 * j + c];
            for (int j = 0; j < std::min(n, KH); j++) h += wh[j] * hi[3 * j + c];
            out[3 * (size_t)i + c] = (uint8_t)std::lrint(std::min(255.f, std::max(0.f, l / sl + 2 * h / sh)));
        }
    }
}
