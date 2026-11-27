//! The detector's noise: what it is, measured from the scan itself, and the generalized
//! Anscombe transform that makes it the same in every pixel.
//!
//! The model is Poisson–Gaussian (Foi et al. 2008): a stored pixel of mean μ has variance
//! a μ + b. It is measured on quads of patterns: three side by side along a map row (left,
//! middle, right) and the middle's neighbour in the next row, the more alike half of them, each
//! one's brightness matched to the middle's. The middle's second difference m − (l + r) / 2
//! has variance 1.5 v for its mean whatever the signal, as long as the signal changes no more
//! than linearly across the three cells (an orientation's gradient and the beam's travel
//! cancel). Its pixels are binned by the fourth pattern's value (an instrument: binning by
//! the three's own mean would bin by their noise as well, which flattens the line wherever the
//! noise is not pure Poisson), and the line is fitted to the bins' mean variance against their
//! mean (l + m + r) / 3. The same second difference gives the noise of every detector pixel,
//! the offsets each row and column of a pattern shares beyond what correlated pixels give (a
//! camera read line by line), and the noise's correlation between pixels (the screen's spread
//! of the light, binning on the chip, resampling).
//!
//! The exact unbiased inverse (Mäkitalo and Foi 2011, 2013) takes an average of transformed
//! values back to the levels the scan stores: E[f(z) | y] over the Poisson–Gaussian
//! distribution of z, tabulated and inverted. The algebraic inverse of f is biased at low
//! counts; this one is not.
const std = @import("std");
const Pixel = @import("scan.zig").Pixel;
const Allocator = std.mem.Allocator;

/// The generalized Anscombe transform of a stored value under variance a μ + b: 2 / a ×
/// √(a z + 3a² / 8 + b), whose noise has variance about 1. The value itself when a ≤ 0.
pub fn anscombe(z: f32, ab: [2]f32) f32 {
    const a = ab[0];
    if (!(a > 0)) return z;
    return 2.0 / a * @sqrt(@max(a * z + 0.375 * a * a + ab[1], 0));
}

/// `v` rounded to `n` significant figures.
pub fn figures(v: f64, n: u32) f64 {
    if (v == 0 or !std.math.isFinite(v)) return v;
    const e = @floor(@log10(@abs(v))) - @as(f64, @floatFromInt(n - 1));
    // (dividing by a power of ten, which is exact, gives the double nearest the decimal)
    if (e < 0) {
        const scale = std.math.pow(f64, 10, -e);
        return @round(v * scale) / scale;
    }
    const unit = std.math.pow(f64, 10, e);
    return @round(v / unit) * unit;
}

/// Bins of the variance curve.
pub const BINS = 32;

/// A stored pattern's pixels as f64.
pub fn decode(pixel: Pixel, bytes: []const u8, out: []f64) void {
    switch (pixel) {
        .u8 => for (out, bytes[0..out.len]) |*o, v| {
            o.* = @floatFromInt(v);
        },
        .u16 => for (out, 0..) |*o, j| {
            o.* = @floatFromInt(std.mem.readInt(u16, bytes[2 * j ..][0..2], .little));
        },
        .f32 => for (out, 0..) |*o, j| {
            o.* = @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * j ..][0..4], .little)));
        },
    }
}

/// The means of f × f blocks of an h × w image (the remainder dropped) into `out`
/// ((h / f) × (w / f)).
pub fn binDown(img: []const f64, h: usize, w: usize, f: usize, out: []f64) void {
    const bh = h / f;
    const bw = w / f;
    @memset(out[0 .. bh * bw], 0);
    for (0..bh * f) |y| for (0..bw * f) |x| {
        out[(y / f) * bw + x / f] += img[y * w + x];
    };
    const k = 1.0 / @as(f64, @floatFromInt(f * f));
    for (out[0 .. bh * bw]) |*v| v.* *= k;
}

/// The normalized cross-correlation of two images.
pub fn ncc(a: []const f64, b: []const f64) f64 {
    var ma: f64 = 0;
    var mb: f64 = 0;
    for (a, b) |x, y| {
        ma += x;
        mb += y;
    }
    const n: f64 = @floatFromInt(a.len);
    ma /= n;
    mb /= n;
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (a, b) |x, y| {
        ab += (x - ma) * (y - mb);
        aa += (x - ma) * (x - ma);
        bb += (y - mb) * (y - mb);
    }
    return if (aa > 0 and bb > 0) ab / @sqrt(aa * bb) else 0;
}

/// What the noise was measured to be (exports.ze_fit_noise).
pub const Report = extern struct {
    /// variance = a × mean + b, in stored levels
    a: f64 = 0,
    b: f64 = 0,
    /// the standard deviation of the offset each row of a pattern shares, and each column's,
    /// in stored levels (0: none beyond what independent pixels give)
    row_sd: f64 = 0,
    col_sd: f64 = 0,
    /// how much more the rows' means vary than independent pixels would make them (1: no more)
    row_excess: f64 = 0,
    col_excess: f64 = 0,
    /// the noise's correlation with the next pixel along a row, and along a column
    corr_x: f64 = 0,
    corr_y: f64 = 0,
    /// the range of means the line was fitted over
    lo: f64 = 0,
    hi: f64 = 0,
    /// quads read, and used (the more alike half)
    quads: u32 = 0,
    used: u32 = 0,
    /// bins in the curve (exports.ze_noise_curve)
    bins: u32 = 0,
    pad: u32 = 0,
};

/// Lags the noise's correlation is measured to, along a row and along a column.
pub const LAGS = 8;

/// The sums the measurement keeps over the quads it is given: three patterns side by side
/// along a map row (left, middle, right) and the middle's neighbour in the next row, the
/// instrument.
pub const Acc = struct {
    h: u32,
    w: u32,
    /// the pixels taken (inside the mask)
    take: []bool,
    /// levels at or beyond which a pixel is clipped and left out
    clip_lo: f64,
    clip_hi: f64,
    /// the bins: equal widths over [lo, hi] of the instrument's value
    lo: f64,
    hi: f64,
    cnt: [BINS]f64 = @splat(0),
    smu: [BINS]f64 = @splat(0),
    sv: [BINS]f64 = @splat(0),
    /// per pixel: Σ (second difference)² / 1.5, Σ mean, count
    d2: []f64,
    mu: []f64,
    n: []u32,
    /// rows and columns: Σ (a row's mean of the second difference)², Σ its pixels' variance
    /// over its count, how many rows (and as much for columns)
    row_m2: f64 = 0,
    row_v: f64 = 0,
    row_n: f64 = 0,
    row_len: f64 = 0,
    col_m2: f64 = 0,
    col_v: f64 = 0,
    col_n: f64 = 0,
    col_len: f64 = 0,
    /// the second difference with each row's and column's mean taken out: Σ r², count, and
    /// Σ r r' at lags 1 … LAGS along x and along y, with their counts
    r2: f64 = 0,
    r2_n: f64 = 0,
    rx: [LAGS]f64 = @splat(0),
    rx_n: [LAGS]f64 = @splat(0),
    ry: [LAGS]f64 = @splat(0),
    ry_n: [LAGS]f64 = @splat(0),
    used: u32 = 0,
    // scratch
    d: []f64,
    ok: []bool,
    rs: []f64,
    rc: []f64,
    cs: []f64,
    cc: []f64,
    rq: []f64,
    cq: []f64,

    pub fn init(gpa: Allocator, h: u32, w: u32, take: []const bool, clip: [2]f64, range: [2]f64) !Acc {
        const px = @as(usize, h) * w;
        const self: Acc = .{
            .h = h,
            .w = w,
            .take = try gpa.dupe(bool, take),
            .clip_lo = clip[0],
            .clip_hi = clip[1],
            .lo = range[0],
            .hi = range[1],
            .d2 = try gpa.alloc(f64, px),
            .mu = try gpa.alloc(f64, px),
            .n = try gpa.alloc(u32, px),
            .d = try gpa.alloc(f64, px),
            .ok = try gpa.alloc(bool, px),
            .rs = try gpa.alloc(f64, h),
            .rc = try gpa.alloc(f64, h),
            .rq = try gpa.alloc(f64, h),
            .cs = try gpa.alloc(f64, w),
            .cc = try gpa.alloc(f64, w),
            .cq = try gpa.alloc(f64, w),
        };
        @memset(self.d2, 0);
        @memset(self.mu, 0);
        @memset(self.n, 0);
        return self;
    }

    pub fn deinit(self: *Acc, gpa: Allocator) void {
        inline for (.{ "take", "d2", "mu", "n", "d", "ok", "rs", "rc", "rq", "cs", "cc", "cq" }) |f| gpa.free(@field(self, f));
    }

    fn bin(self: *const Acc, v: f64) ?usize {
        if (!(v >= self.lo and v < self.hi)) return null;
        const k: usize = @intFromFloat((v - self.lo) / (self.hi - self.lo) * BINS);
        return @min(k, BINS - 1);
    }

    fn inRange(self: *const Acc, v: f64) bool {
        return v > self.clip_lo and v < self.clip_hi;
    }

    /// Add one quad: left, middle and right along a map row, and `inst`, the middle's neighbour
    /// in the next row (stored values as f64).
    pub fn add(self: *Acc, l: []const f64, m: []const f64, r: []const f64, inst: []const f64) void {
        const px = self.d.len;
        var sl: f64 = 0;
        var sm: f64 = 0;
        var sr: f64 = 0;
        var si: f64 = 0;
        var cnt: f64 = 0;
        for (0..px) |p| {
            const ok = self.take[p] and self.inRange(l[p]) and self.inRange(m[p]) and self.inRange(r[p]) and self.inRange(inst[p]);
            self.ok[p] = ok;
            if (!ok) continue;
            sl += l[p];
            sm += m[p];
            sr += r[p];
            si += inst[p];
            cnt += 1;
        }
        if (cnt < 16 or !(sl > 0) or !(sr > 0) or !(sm > 0) or !(si > 0)) return;
        self.used += 1;
        // the others' brightness matched to the middle's
        const kl = sm / sl;
        const kr = sm / sr;
        const ki = sm / si;
        @memset(self.rs, 0);
        @memset(self.rc, 0);
        @memset(self.rq, 0);
        @memset(self.cs, 0);
        @memset(self.cc, 0);
        @memset(self.cq, 0);
        var dsum: f64 = 0;
        for (0..px) |p| {
            if (!self.ok[p]) continue;
            const a = kl * l[p];
            const b = m[p];
            const c = kr * r[p];
            // the middle's second difference: what changes linearly across the three cells
            // (an orientation's gradient, the beam's travel) cancels; variance 1.5 v
            const d = b - 0.5 * (a + c);
            const mean = (a + b + c) / 3;
            if (self.bin(ki * inst[p])) |k| {
                self.cnt[k] += 1;
                self.smu[k] += mean;
                self.sv[k] += d * d / 1.5;
            }
            self.d[p] = d;
            self.d2[p] += d * d / 1.5;
            self.mu[p] += mean;
            self.n[p] += 1;
            dsum += d;
            const y = p / self.w;
            const x = p % self.w;
            self.rs[y] += d;
            self.rc[y] += 1;
            self.rq[y] += d * d;
            self.cs[x] += d;
            self.cc[x] += 1;
            self.cq[x] += d * d;
        }
        const dmean = dsum / cnt;
        // rows: the variance of their means (the quad's own mean taken out), and of their pixels
        for (0..self.h) |y| {
            const k = self.rc[y];
            if (k < 8) continue;
            const mean = self.rs[y] / k;
            self.row_m2 += (mean - dmean) * (mean - dmean);
            self.row_v += (self.rq[y] / k - mean * mean) * k / (k - 1) / k;
            self.row_n += 1;
            self.row_len += k;
        }
        for (0..self.w) |x| {
            const k = self.cc[x];
            if (k < 8) continue;
            const mean = self.cs[x] / k;
            self.col_m2 += (mean - dmean) * (mean - dmean);
            self.col_v += (self.cq[x] / k - mean * mean) * k / (k - 1) / k;
            self.col_n += 1;
            self.col_len += k;
        }
        // the correlation at each lag, each row's and column's mean taken out
        for (0..px) |p| {
            if (!self.ok[p]) continue;
            const y = p / self.w;
            const x = p % self.w;
            self.d[p] = self.d[p] - self.rs[y] / @max(self.rc[y], 1) - self.cs[x] / @max(self.cc[x], 1) + dmean;
        }
        for (0..px) |p| {
            if (!self.ok[p]) continue;
            self.r2 += self.d[p] * self.d[p];
            self.r2_n += 1;
            const x = p % self.w;
            for (1..LAGS + 1) |lag| {
                if (x + lag < self.w and self.ok[p + lag]) {
                    self.rx[lag - 1] += self.d[p] * self.d[p + lag];
                    self.rx_n[lag - 1] += 1;
                }
                if (p + lag * self.w < px and self.ok[p + lag * self.w]) {
                    self.ry[lag - 1] += self.d[p] * self.d[p + lag * self.w];
                    self.ry_n[lag - 1] += 1;
                }
            }
        }
    }

    /// The line and the rest, from the sums: `curve` gets (mean, variance, count) per bin
    /// (BINS × 3), `map` each pixel's variance against what the line gives for its mean (1:
    /// as the line says; NaN: no data).
    pub fn finish(self: *const Acc, quads: u32, curve: []f32, map: []f32) Report {
        var rep: Report = .{ .quads = quads, .used = self.used, .bins = BINS };
        // weighted least squares: a bin's mean variance has a variance of about 2 v² / count;
        // twice, the second time with the weights the first line gives
        var a: f64 = 0;
        var b: f64 = 0;
        var lo: f64 = std.math.inf(f64);
        var hi: f64 = -std.math.inf(f64);
        for (0..2) |round| {
            var s0: f64 = 0;
            var s1: f64 = 0;
            var s2: f64 = 0;
            var t0: f64 = 0;
            var t1: f64 = 0;
            for (0..BINS) |k| {
                if (self.cnt[k] < 64) continue;
                const mu = self.smu[k] / self.cnt[k];
                const v = self.sv[k] / self.cnt[k];
                const ref = if (round == 0) v else a * mu + b;
                if (!(ref > 0)) continue;
                const wt = self.cnt[k] / (ref * ref);
                s0 += wt;
                s1 += wt * mu;
                s2 += wt * mu * mu;
                t0 += wt * v;
                t1 += wt * mu * v;
                lo = @min(lo, mu);
                hi = @max(hi, mu);
            }
            const det = s0 * s2 - s1 * s1;
            if (!(det > s0 * s0 * 1e-12)) {
                // one level only: no slope to fit
                a = 0;
                b = if (s0 > 0) t0 / s0 else 0;
                break;
            }
            a = (s0 * t1 - s1 * t0) / det;
            b = (s2 * t0 - s1 * t1) / det;
        }
        rep.a = a;
        rep.b = b;
        rep.lo = if (lo <= hi) lo else 0;
        rep.hi = if (lo <= hi) hi else 0;
        for (0..BINS) |k| {
            const c = self.cnt[k];
            curve[3 * k] = if (c > 0) @floatCast(self.smu[k] / c) else std.math.nan(f32);
            curve[3 * k + 1] = if (c > 0) @floatCast(self.sv[k] / c) else std.math.nan(f32);
            curve[3 * k + 2] = @floatCast(c);
        }
        // the correlation at each lag; taking each row's mean out leaves about −1 / (len − 1)
        // in every lag along it, which is added back
        var rho_x: [LAGS]f64 = @splat(0);
        var rho_y: [LAGS]f64 = @splat(0);
        if (self.r2 > 0 and self.row_n > 0 and self.col_n > 0) {
            const v = self.r2 / self.r2_n;
            const wl = self.row_len / self.row_n;
            const hl = self.col_len / self.col_n;
            for (0..LAGS) |k| {
                if (self.rx_n[k] > 0) rho_x[k] = self.rx[k] / self.rx_n[k] / v + 1 / @max(wl - 1, 1);
                if (self.ry_n[k] > 0) rho_y[k] = self.ry[k] / self.ry_n[k] / v + 1 / @max(hl - 1, 1);
            }
            rep.corr_x = rho_x[0];
            rep.corr_y = rho_y[0];
        }
        // rows: what correlated pixels alone give a row's mean, Σ over lags of (1 − k / len) ρ(k),
        // against what it varies by; the excess is the row's own offset (variance 1.5 σ² in the
        // second difference)
        if (self.row_v > 0) {
            const len = self.row_len / self.row_n;
            var f: f64 = 1;
            for (0..LAGS) |k| f += 2 * @max(1 - @as(f64, @floatFromInt(k + 1)) / len, 0) * rho_x[k];
            const expect = self.row_v * f;
            rep.row_excess = self.row_m2 / expect;
            rep.row_sd = @sqrt(@max(self.row_m2 - expect, 0) / self.row_n / 1.5);
        }
        if (self.col_v > 0) {
            const len = self.col_len / self.col_n;
            var f: f64 = 1;
            for (0..LAGS) |k| f += 2 * @max(1 - @as(f64, @floatFromInt(k + 1)) / len, 0) * rho_y[k];
            const expect = self.col_v * f;
            rep.col_excess = self.col_m2 / expect;
            rep.col_sd = @sqrt(@max(self.col_m2 - expect, 0) / self.col_n / 1.5);
        }
        for (map, 0..) |*o, p| {
            const k: f64 = @floatFromInt(self.n[p]);
            if (k < 1) {
                o.* = std.math.nan(f32);
                continue;
            }
            const line = a * self.mu[p] / k + b;
            o.* = if (line > 0) @floatCast(self.d2[p] / k / line) else std.math.nan(f32);
        }
        return rep;
    }
};

/// The exact unbiased inverse of the transform under (a, b): E[f(z) | y] tabulated against the
/// noise-free value y and inverted. b ≥ 0 is taken as read noise (a Gaussian of variance b
/// added to a × Poisson counts); b < 0 as an offset of −b / a levels below a pure Poisson signal.
pub const Inverse = struct {
    a: f64,
    /// read noise in counts², or the offset in levels
    s2: f64,
    offset: f64,
    /// E[f | y] on the grid y = k × STEP, k < N
    ef: [N]f64,

    const STEP = 0.05;
    const N = 1600;

    pub fn init(ab: [2]f64) Inverse {
        const a = ab[0];
        var self: Inverse = .{ .a = a, .s2 = 0, .offset = 0, .ef = undefined };
        if (ab[1] >= 0) self.s2 = ab[1] / (a * a) else self.offset = -ab[1] / a;
        // probabilists' Gauss–Hermite nodes and weights for the read noise (20 points)
        const gh = hermite();
        for (0..N) |k| {
            const y = @as(f64, @floatFromInt(k)) * STEP;
            // Σ over counts j of P(j; y) E_g[2 √(j + g + 3/8 + s²)], g ~ N(0, s²)
            var total: f64 = 0;
            const jmax: usize = @intFromFloat(y + 12 * @sqrt(y + 1) + 20);
            var pj = @exp(-y);
            for (0..jmax + 1) |j| {
                if (j > 0) pj *= y / @as(f64, @floatFromInt(j));
                if (pj < 1e-18 and @as(f64, @floatFromInt(j)) > y) break;
                const base = @as(f64, @floatFromInt(j)) + 0.375 + self.s2;
                var e: f64 = 0;
                if (self.s2 > 0) {
                    const s = @sqrt(self.s2);
                    for (gh.x, gh.w) |x, wt| e += wt * 2 * @sqrt(@max(base + s * x, 0));
                } else {
                    e = 2 * @sqrt(base);
                }
                total += pj * e;
            }
            self.ef[k] = total;
        }
        return self;
    }

    /// The stored level whose noise-free value an average of transformed values `d` (on the
    /// transform's own scale, `anscombe`'s) estimates without bias.
    pub fn level(self: *const Inverse, d: f64) f64 {
        var y: f64 = 0;
        if (!(d > self.ef[0])) {
            y = 0;
        } else if (d >= self.ef[N - 1]) {
            // far out: E[f] ≈ 2 √m − 1 / (4 √m), m = y + 3/8 + s²
            const u = (d + @sqrt(d * d + 2)) / 4;
            y = u * u - 0.375 - self.s2;
        } else {
            var lo: usize = 0;
            var hi: usize = N - 1;
            while (hi - lo > 1) {
                const mid = (lo + hi) / 2;
                if (self.ef[mid] <= d) lo = mid else hi = mid;
            }
            const t = (d - self.ef[lo]) / (self.ef[hi] - self.ef[lo]);
            y = (@as(f64, @floatFromInt(lo)) + t) * STEP;
        }
        return self.a * y + self.offset;
    }

    const Gh = struct { x: [20]f64, w: [20]f64 };

    /// Nodes and weights of the 20-point Gauss–Hermite rule for e^(−x²/2), normalized to sum
    /// to 1 (Golub–Welsch on the Jacobi matrix of the probabilists' Hermite polynomials).
    fn hermite() Gh {
        var out: Gh = undefined;
        // eigenvalues of the symmetric tridiagonal matrix with off-diagonals √k: the nodes;
        // the first eigenvector components squared: the weights (Jacobi rotations)
        const n = 20;
        var m: [n][n]f64 = @splat(@splat(0));
        for (1..n) |k| {
            m[k][k - 1] = @sqrt(@as(f64, @floatFromInt(k)));
            m[k - 1][k] = m[k][k - 1];
        }
        var v: [n][n]f64 = @splat(@splat(0));
        for (0..n) |k| v[k][k] = 1;
        for (0..100) |_| {
            var off: f64 = 0;
            for (0..n) |p| for (p + 1..n) |q| {
                off += m[p][q] * m[p][q];
            };
            if (off < 1e-26) break;
            for (0..n) |p| for (p + 1..n) |q| {
                if (@abs(m[p][q]) < 1e-300) continue;
                const theta = (m[q][q] - m[p][p]) / (2 * m[p][q]);
                const t = std.math.sign(theta) / (@abs(theta) + @sqrt(theta * theta + 1)) + if (theta == 0) @as(f64, 1) else 0;
                const c = 1 / @sqrt(t * t + 1);
                const s = t * c;
                for (0..n) |k| {
                    const mkp = m[k][p];
                    const mkq = m[k][q];
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for (0..n) |k| {
                    const mpk = m[p][k];
                    const mqk = m[q][k];
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for (0..n) |k| {
                    const vkp = v[k][p];
                    const vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            };
        }
        var total: f64 = 0;
        for (0..n) |k| {
            out.x[k] = m[k][k];
            out.w[k] = v[0][k] * v[0][k];
            total += out.w[k];
        }
        for (&out.w) |*wt| wt.* /= total;
        return out;
    }
};

test "the transform's noise is about 1, and the inverse takes an average back without bias" {
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    for ([_][3]f64{ .{ 2.0, 9.0, 4.0 }, .{ 1.0, 0.0, 2.0 }, .{ 0.5, -5.0, 30.0 } }) |c| {
        // a × Poisson(y) + read noise (b ≥ 0) or + an offset (b < 0)
        const a = c[0];
        const b = c[1];
        const y = c[2];
        const inv = Inverse.init(.{ a, b });
        var sum: f64 = 0;
        var sq: f64 = 0;
        const n = 200000;
        for (0..n) |_| {
            // Knuth's product of uniforms (y is small here)
            var k: f64 = 0;
            var p = r.float(f64);
            const lim = @exp(-y);
            while (p > lim) : (k += 1) p *= r.float(f64);
            var z = a * k;
            if (b >= 0) z += @sqrt(b) * r.floatNorm(f64) else z += -b / a;
            const f = anscombe(@floatCast(z), .{ @floatCast(a), @floatCast(b) });
            sum += f;
            sq += f * f;
        }
        const mean = sum / n;
        const v = sq / n - mean * mean;
        const back = inv.level(mean);
        const truth = a * y + (if (b < 0) -b / a else 0);
        try std.testing.expect(@abs(v - 1) < 0.12);
        try std.testing.expect(@abs(back - truth) < 0.02 * truth + 0.02);
    }
}

test "Gauss-Hermite: the rule integrates x² and x⁴ against the normal" {
    const gh = Inverse.hermite();
    var m2: f64 = 0;
    var m4: f64 = 0;
    for (gh.x, gh.w) |x, w| {
        m2 += w * x * x;
        m4 += w * x * x * x * x;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1), m2, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 3), m4, 1e-8);
}
