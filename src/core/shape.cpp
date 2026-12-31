// The heavy arithmetic of the build, in plain C++ for any 64-bit processor. No threads in here: the caller runs one photo (or layer) per thread.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <queue>
#include <tuple>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
#define WIDE _Pragma("clang loop vectorize(enable) interleave(disable)")  // else short loops are taken apart first, and several numbers at once no longer found
constexpr int R = 5, STEP = 2, M = 40, MAXSRC = 12;  // 11 x 11 patch, every 2nd pixel: 36 samples, and 4 that count nothing (5 times 8 numbers at once)

struct Rng {  // seeded per photo: same photos, same model
    uint32_t s;
    float next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (s >> 8) * (1.0f / 16777216.0f); }
};

struct Src { const uint8_t* img; const float* geo; float A[9], b[3]; float Ai[9], bi[3]; };

struct Patch { float w[M], g[M], sum, mean, var; };

struct Matcher {
    int side, n, best; const uint8_t* ref; Src src[MAXSRC]; float k[4]; const float* prior; float prior_w, geo_w;
    float ox[M], oy[M], near2[M];

    void patch(int x, int y, Patch& p) const {
        float c = ref[y * side + x], sw = 0, sg = 0, sgg = 0;
        for (int m = 0; m < M; m++) {
            int u = std::min(std::max(x + (int)ox[m], 0), side - 1), v = std::min(std::max(y + (int)oy[m], 0), side - 1);
            float g = ref[v * side + u], d = (g - c) * (1 / 24.0f);
            float w = g == 0 ? 0 : near2[m] / (1 + d * d);
            p.g[m] = g; p.w[m] = w; sw += w; sg += w * g; sgg += w * g * g;
        }
        p.sum = sw; p.mean = sg / std::max(sw, 1e-6f); p.var = sgg / std::max(sw, 1e-6f) - p.mean * p.mean;
    }

    float one(const Src& s, const Patch& p, float x, float y, const float* m, float inv) const {  // 0 the same .. 2 opposite
        float H[9];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) H[3 * r + c] = s.A[3 * r + c] + s.b[r] * m[c] * inv;
        float U[M], V[M], G[M], lim = side - 1.001f;
        float hx = H[0] * x + H[1] * y + H[2], hy = H[3] * x + H[4] * y + H[5], hz = H[6] * x + H[7] * y + H[8];
        if (hz <= 1e-6f) return 2;
        // the patch must lie well in front of the other camera; -ffast-math has no safe NaN, so nothing may ever be divided by zero
        if (hz - R * (std::fabs(H[6]) + std::fabs(H[7])) < 0.1f * hz) return 2;
        WIDE for (int i = 0; i < M; i++) {
            float w = 1 / (hz + H[6] * ox[i] + H[7] * oy[i]);
            U[i] = (hx + H[0] * ox[i] + H[1] * oy[i]) * w; V[i] = (hy + H[3] * ox[i] + H[4] * oy[i]) * w;
        }
        bool in = true;
        WIDE for (int i = 0; i < M; i++) in &= (U[i] >= 0) & (V[i] >= 0) & (U[i] < lim) & (V[i] < lim);
        if (!in) return 2;
        int at[M]; uint16_t top[M], low[M];  // in three loops: then only the reading itself goes one by one
        WIDE for (int i = 0; i < M; i++) { int u = (int)U[i], v = (int)V[i]; at[i] = v * side + u; U[i] -= u; V[i] -= v; }
        for (int i = 0; i < M; i++) { std::memcpy(top + i, s.img + at[i], 2); std::memcpy(low + i, s.img + at[i] + side, 2); }
        WIDE for (int i = 0; i < M; i++) {
            float a = (float)(top[i] & 255), b = (float)(top[i] >> 8), c = (float)(low[i] & 255), d = (float)(low[i] >> 8);
            a += U[i] * (b - a); c += U[i] * (d - c); G[i] = a + V[i] * (c - a);
        }
        float sg = 0, sgg = 0, srg = 0;
        WIDE for (int i = 0; i < M; i++) { float wg = p.w[i] * G[i]; sg += wg; sgg += wg * G[i]; srg += wg * p.g[i]; }
        float inv_w = 1 / std::max(p.sum, 1e-6f), mean = sg * inv_w, var = sgg * inv_w - mean * mean, cov = srg * inv_w - mean * p.mean;
        // 4: camera noise in both, so that plain patches never look like a match
        return 1 - cov / std::sqrt((p.var + 4) * (std::max(var, 0.f) + 4));
    }

    float cost(const Patch& p, int x, int y, float d, const float* nn, float limit = 9) const {  // 3: no better than limit
        float rx = (x - k[2]) / k[0], ry = (y - k[3]) / k[1], dot = nn[0] * rx + nn[1] * ry + nn[2];
        if (dot > -0.08f) return 3;
        float m[3] = {nn[0] / k[0], nn[1] / k[1], nn[2] - nn[0] * k[2] / k[0] - nn[1] * k[3] / k[1]}, inv = 1 / (d * dot);
        float c[MAXSRC], sum = 0;  // the best first
        for (int i = 0; i < n; i++) {
            float now = one(src[i], p, (float)x, (float)y, m, inv);
            if (src[i].geo && now < 2) {  // the other photo's own depth there must lead back to this pixel
                const Src& s = src[i]; float e = 3;
                float X = s.A[0] * x + s.A[1] * y + s.A[2] + s.b[0] / d, Y = s.A[3] * x + s.A[4] * y + s.A[5] + s.b[1] / d, Z = s.A[6] * x + s.A[7] * y + s.A[8] + s.b[2] / d;
                int u = (int)(X / Z + 0.5f), v = (int)(Y / Z + 0.5f);
                if (Z > 0 && u >= 0 && v >= 0 && u < side && v < side && s.geo[v * side + u] > 0) {
                    float o = s.geo[v * side + u], bx = X / Z, by = Y / Z;
                    float P = s.Ai[0] * bx + s.Ai[1] * by + s.Ai[2] + s.bi[0] / o, Q = s.Ai[3] * bx + s.Ai[4] * by + s.Ai[5] + s.bi[1] / o, W = s.Ai[6] * bx + s.Ai[7] * by + s.Ai[8] + s.bi[2] / o;
                    if (W > 0) e = std::min(3.0f, std::hypot(P / W - x, Q / W - y));
                }
                now += geo_w * e;
            }
            int j = i;
            for (; j > 0 && c[j - 1] > now; j--) c[j] = c[j - 1];
            c[j] = now; sum = 0;
            for (int q = 0; q < best - (n - 1 - i); q++) sum += c[q];
            if (sum >= limit * best) return 3;  // even if the photos left matched perfectly
        }
        sum /= best;
        if (prior && prior[y * side + x] > 0) {  // where there is little to compare, the form that is already known decides
            float e = std::min(std::fabs(d / prior[y * side + x] - 1) * 25, 1.0f);
            sum += prior_w * e / (1 + p.var * (1 / 100.0f));
        }
        return sum;
    }
};

void facing(Rng& r, const float* ray, float* n) {  // a random direction towards the camera
    for (;;) {
        float a = 2 * r.next() - 1, b = 2 * r.next() - 1, c = 2 * r.next() - 1, q = a * a + b * b + c * c;
        if (q > 1 || q < 0.01f) continue;
        q = 1 / std::sqrt(q); n[0] = a * q; n[1] = b * q; n[2] = c * q;
        if (n[0] * ray[0] + n[1] * ray[1] + n[2] > 0) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
        return;
    }
}
void unit(float* n) { float q = 1 / std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); n[0] *= q; n[1] *= q; n[2] *= q; }
}  // namespace

// Depth (along the camera axis) and normal of every pixel of one photo inside mask, by comparing slanted patches with the n photos around it.
// match: how well the photos fit there by themselves (0 the same, 1 nothing in common).
// A, b: other pixel ~ A (x, y, 1) + b / depth; Ai, bi: the way back. geo: the other photos' depths, or null. depth, normal: start (0 = none) and result.
API void pm_depth(int side, const uint8_t* ref, const uint8_t* mask, const float* k, int n, const uint8_t** imgs, const float* A, const float* b,
                  const float** geo, const float* Ai, const float* bi, const float* prior, float prior_w, float geo_w, float lo, float hi,
                  int sweeps, int best, uint32_t seed, float* depth, float* normal, float* cost, float* match) {
    Matcher t; t.side = side; t.n = std::min(n, MAXSRC); t.best = std::min(best, t.n); t.ref = ref; t.prior = prior; t.prior_w = prior_w; t.geo_w = geo_w;
    std::copy(k, k + 4, t.k);
    for (int i = 0; i < t.n; i++) {
        t.src[i].img = imgs[i]; t.src[i].geo = geo ? geo[i] : nullptr;
        std::copy(A + 9 * i, A + 9 * i + 9, t.src[i].A); std::copy(b + 3 * i, b + 3 * i + 3, t.src[i].b);
        if (geo) { std::copy(Ai + 9 * i, Ai + 9 * i + 9, t.src[i].Ai); std::copy(bi + 3 * i, bi + 3 * i + 3, t.src[i].bi); }
    }
    std::fill(t.ox, t.ox + M, 0.f); std::fill(t.oy, t.oy + M, 0.f); std::fill(t.near2, t.near2 + M, 0.f);
    for (int m = 0, j = -R; j <= R; j += STEP) for (int i = -R; i <= R; i += STEP, m++) { t.ox[m] = i; t.oy[m] = j; t.near2[m] = std::exp(-(i * i + j * j) / (2.0f * R * R)); }
    Rng r{seed * 2654435761u + 12345u};
    Patch p;
    auto ray = [&](int x, int y, float* q) { q[0] = (x - k[2]) / k[0]; q[1] = (y - k[3]) / k[1]; q[2] = 1; };
    for (int y = 0; y < side; y++) for (int x = 0; x < side; x++) {
        int i = y * side + x; cost[i] = 3; match[i] = 2;
        if (!mask[i]) { depth[i] = 0; continue; }
        float q[3]; ray(x, y, q);
        if (!(depth[i] > 0)) { depth[i] = 1 / (1 / hi + r.next() * (1 / lo - 1 / hi)); facing(r, q, normal + 3 * i); }
        else if (normal[3 * i] == 0 && normal[3 * i + 1] == 0 && normal[3 * i + 2] == 0) facing(r, q, normal + 3 * i);
        t.patch(x, y, p);
        cost[i] = t.cost(p, x, y, depth[i], normal + 3 * i);
    }
    for (int s = 0; s < sweeps; s++) {
        int dir = s % 2 ? -1 : 1;
        float range = 0.5f * std::pow(0.35f, (float)s);
        for (int yy = 0; yy < side; yy++) for (int xx = 0; xx < side; xx++) {
            int y = dir > 0 ? yy : side - 1 - yy, x = dir > 0 ? xx : side - 1 - xx, i = y * side + x;
            if (!mask[i]) continue;
            t.patch(x, y, p);
            float q[3], bd = depth[i], bc = cost[i], bn[3] = {normal[3 * i], normal[3 * i + 1], normal[3 * i + 2]};
            ray(x, y, q);
            auto test = [&](float d, const float* nn) {
                if (!(d > lo && d < hi)) return;
                float c = t.cost(p, x, y, d, nn, bc);
                if (c < bc) { bc = c; bd = d; bn[0] = nn[0]; bn[1] = nn[1]; bn[2] = nn[2]; }
            };
            const int nb[3][2] = {{-dir, 0}, {0, -dir}, {s % 4 < 2 ? 5 : -5, -5 * dir}};
            for (auto& o : nb) {  // the neighbour's plane, carried on to this pixel
                int u = x + o[0], v = y + o[1], j = v * side + u;
                if (u < 0 || v < 0 || u >= side || v >= side || !mask[j]) continue;
                float e[3]; ray(u, v, e); const float* nn = normal + 3 * j;
                float a = nn[0] * q[0] + nn[1] * q[1] + nn[2]; if (a > -0.08f) continue;
                test(depth[j] * (nn[0] * e[0] + nn[1] * e[1] + nn[2]) / a, nn);
            }
            float f[3], near_n[3], rd = bd * (1 + range * 0.2f * (2 * r.next() - 1));
            for (int c = 0; c < 3; c++) near_n[c] = bn[c] + range * (2 * r.next() - 1);
            unit(near_n);
            { float keep[3] = {bn[0], bn[1], bn[2]}; test(rd, keep); }
            test(bd, near_n);
            if (s < 3) { facing(r, q, f); test(1 / (1 / hi + r.next() * (1 / lo - 1 / hi)), f); }
            else { float keep[3] = {bn[0], bn[1], bn[2]}; test(bd * (1 + 0.004f * (2 * r.next() - 1)), keep); }
            depth[i] = bd; cost[i] = bc; normal[3 * i] = bn[0]; normal[3 * i + 1] = bn[1]; normal[3 * i + 2] = bn[2];
        }
    }
    t.prior = nullptr;
    for (int i = 0; i < t.n; i++) t.src[i].geo = nullptr;
    for (int y = 0; y < side; y++) for (int x = 0; x < side; x++) if (int i = y * side + x; mask[i]) { t.patch(x, y, p); match[i] = t.cost(p, x, y, depth[i], normal + 3 * i); }
}

// How many of the n other photos' depths agree (within tol of the distance) with each depth of this one.
API void confirm(int side, const float* depth, int n, const float** other, const float* A, const float* b, float tol, uint8_t* count) {
    for (int y = 0; y < side; y++) for (int x = 0; x < side; x++) {
        int i = y * side + x, c = 0; float d = depth[i];
        if (d > 0) for (int j = 0; j < n; j++) {
            const float *a = A + 9 * j, *t = b + 3 * j;
            float X = (a[0] * x + a[1] * y + a[2]) * d + t[0], Y = (a[3] * x + a[4] * y + a[5]) * d + t[1], Z = (a[6] * x + a[7] * y + a[8]) * d + t[2];
            if (Z <= 0) continue;
            int u = (int)std::floor(X / Z + 0.5f), v = (int)std::floor(Y / Z + 0.5f);
            if (u < 0 || v < 0 || u >= side || v >= side) continue;
            float o = other[j][v * side + u];
            c += o > 0 && std::fabs(o / Z - 1) < tol;
        }
        count[i] = (uint8_t)std::min(c, 255);
    }
}

// One layer of the grid. Per photo: P (3 x 4, voxel index -> pixel), depth and its weight (null: outline only; weight < 0: a guess, not measured),
// mask (255 item, 0 background, 128 unknown). Out: value (-1 inside .. 1 air, the surface at 0) times how sure it is, how sure, and how much of that was measured.
API void fuse_layer(int nx, int ny, int z, int n, int side, const float* P, const float** depth, const float** weight, const uint8_t** mask, float trunc, float vague,
                    float cut, float* value, float* sure, float* measured, uint8_t* hull) {
    struct Cell { float s, w, gs, gw, through, guessed, out, known, sees; };  // sees: photos that can tell, the item is not in their way
    Cell* cells = new Cell[(size_t)nx * ny]();
    for (int i = 0; i < n; i++) {
        const float* p = P + 12 * i;
        for (int x = 0; x < nx; x++) {
            float X = p[0] * x + p[2] * z + p[3], Y = p[4] * x + p[6] * z + p[7], Z = p[8] * x + p[10] * z + p[11];
            for (int y = 0; y < ny; y++) {
                float zc = Z + p[9] * y; if (zc <= 0) continue;
                int u = (int)std::floor((X + p[1] * y) / zc + 0.5f), v = (int)std::floor((Y + p[5] * y) / zc + 0.5f);
                Cell& c = cells[(size_t)x * ny + y];
                bool in = u >= 0 && v >= 0 && u < side && v < side;
                uint8_t m = mask[i][std::min(std::max(v, 0), side - 1) * side + std::min(std::max(u, 0), side - 1)];
                if (m != 128) { bool past = m == 0 || !in; c.known += 1; c.out += past; c.sees += past; }
                if (!in || !depth[i]) continue;
                float d = depth[i][v * side + u], w = weight[i][v * side + u];
                if (!(d > 0) || w == 0) continue;
                bool guess = w < 0; w = std::fabs(w);
                float s = (d - zc) / (guess ? vague : trunc);
                c.sees += m == 255 && s >= -1;
                if (s > 1) { if (guess) c.guessed += w * w; else c.through += w; }  // squared: seen from the side, a guess lies too far back and is no sign of air
                else if (s >= -1) {
                    float k = s < 0 ? w * (1 + 0.7f * s) : w;  // behind a surface: less and less sure
                    (guess ? c.gs : c.s) += k * (guess || s > 0 ? s : std::max(-1.0f, 2 * s));  // measured: solid sooner, or the two sides of a thin wall cancel out
                    (guess ? c.gw : c.w) += k;
                }
            }
        }
    }
    for (size_t o = 0; o < (size_t)nx * ny; o++) {
        const Cell& c = cells[o];
        float fade = std::max(0.0f, 1 - 2 * c.w), w = c.w + fade * c.gw, air = c.through + fade * 8 * c.guessed, val, how;  // measured: the guess has no say
        // most photos of a bowl can't see under its belly: there the few that do decide
        bool out = c.known > 0 && (c.out > cut * c.known || (c.out >= 2 && c.out > 0.5f * c.sees));
        hull[o] = out ? 0 : c.sees >= 2 ? 255 : 128;  // 128: hardly any photo can tell
        if (w > 0.3f) { val = (c.s + fade * c.gs + 0.3f * air) / (w + 0.3f * air); how = std::min(w, 3.0f); }
        else if (air > 0.8f) { val = 1; how = 1; }  // two photos that look straight in: often not more look into a hollow
        else { val = out ? 1 : -1; how = 0.15f; }  // no photo sees it: inside, but any measured surface nearby has more say
        value[o] = val * how; sure[o] = how; measured[o] = std::min(c.w + 0.3f * c.through, 1.0f);
    }
    delete[] cells;
}

// Closes the holes that go right through an item (after Aktouf, Bertrand and Perroton, "A three-dimensional holes closing algorithm"). state: 0 air, 1 filled up for now, 2 solid; no 1
// at the edge of the grid. The filling is taken away again from outside, the least likely (field) first, but never where that would join two separate sides of air: what stays is a skin
// over each hole, where a wall is most likely. Dents and corners end up empty again.
API void skin(int nx, int ny, int nz, const float* field, uint8_t* state) {
    int64_t at[27]; uint32_t touch[27] = {};  // where the cells around one are, and which of them touch each other
    for (int i = 0; i < 27; i++) {
        at[i] = ((int64_t)(i / 9 - 1) * ny + i / 3 % 3 - 1) * nz + i % 3 - 1;
        for (int j = 0; j < 27; j++) if (std::abs(i / 9 - j / 9) < 2 && std::abs(i / 3 % 3 - j / 3 % 3) < 2 && std::abs(i % 3 - j % 3) < 2) touch[i] |= 1u << j;
    }
    auto sides = [&](int64_t c) {  // how many separate sides of air there are around it
        uint32_t air = 0; int n = 0;
        for (int i = 0; i < 27; i++) if (!state[c + at[i]]) air |= 1u << i;
        for (; air; n++) {
            uint32_t side = air & (0 - air);
            for (uint32_t last = 0; last != side;) { last = side; for (int i = 0; i < 27; i++) if (last >> i & 1) side |= touch[i] & air; }
            air &= ~side;
        }
        return n;
    };
    typedef std::tuple<float, uint32_t, int64_t> Item;  // between equal ones the first that came: so both sides are taken off evenly
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> next;
    uint32_t n = 0;
    auto look = [&](int64_t c) { state[c] = 3; next.push({field[c], n++, c}); };  // 3: filled, and in the queue
    for (int64_t c = 0; c < (int64_t)nx * ny * nz; c++) if (state[c] == 1 && sides(c) == 1) look(c);
    while (!next.empty()) {
        const int64_t c = std::get<2>(next.top()); next.pop();
        state[c] = sides(c) != 1;
        if (!state[c]) for (int64_t a : at) if (state[c + a] == 1) look(c + a);
    }
}
