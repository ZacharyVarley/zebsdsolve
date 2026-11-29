//! 2DTPCA (shaders/tpca.wgsl): a dictionary's components in the t-product's algebra, learned
//! from a sample of the dictionary.
//!
//! A pattern X (h rows of w pixels) goes to its coefficients in two stages, each a t-product
//! with the transpose of an orthonormal tensor basis (Kilmer and Martin's algebra, as 2DTPCA
//! uses it). Stage one transforms each row of pixels along the width: at each of the w / 2 + 1
//! frequencies f of a real signal, the rows' coefficients X̂_f (h complex numbers) are taken to
//! the k leading eigenvectors U_f of their covariance over the sample, Ŷ_f = U_fᴴ X̂_f, and back
//! along the frequencies to a real Y of w columns by k components. Stage two does the same with
//! the columns as its rows, transformed along the components: p eigenvectors of w numbers at
//! each of k / 2 + 1 frequencies, to k × p coefficients. A frequency f > 0 stands for its
//! conjugate as well (U_{C−f} = conj U_f), so each stage is a projection onto orthonormal
//! directions of real patterns: coefficients' inner products are their patterns' within those
//! directions, and entries are matched by them as dictionary PCA's are.
//!
//! A frequency's covariance is h × h (w × w in stage two), where PCA's is of every pixel with
//! every other, so a few hundred patterns estimate it: the components are learned from a small
//! sample of the dictionary. The covariances are summed on the device; the host decomposes them
//! in f64 (Householder reduction to a real tridiagonal, then implicit QL).
const std = @import("std");
const gpu_mod = @import("gpu/gpu.zig");
const shaders = @import("shaders");

const Gpu = gpu_mod.Gpu;
const Buf = gpu_mod.Buf;
const Bind = gpu_mod.Bind;
const Allocator = std.mem.Allocator;
const eigh_mod = @import("eigh.zig");
const Cx = eigh_mod.Cx;
const eigh = eigh_mod.eigh;

const P = extern struct {
    n: u32 = 0,
    r: u32 = 0,
    c: u32 = 0,
    f: u32 = 0,
    j: u32 = 0,
    grid_x: u32 = 1,
    row0: u32 = 0,
    pad: u32 = 0,
};

/// The frequencies of a real signal of `c` samples that are not conjugates of others.
pub fn freqs(c: u32) u32 {
    return c / 2 + 1;
}

/// A phase's learned bases: stage one's [w / 2 + 1][h][k] and stage two's [k / 2 + 1][w][p],
/// complex.
pub const Bases = struct {
    u1: Buf = .{},
    u2: Buf = .{},
    h: u32 = 0,
    w: u32 = 0,
    k: u32 = 0,
    p: u32 = 0,

    pub fn coefficients(self: Bases) u32 {
        return self.k * self.p;
    }

    pub fn release(self: *Bases, g: *Gpu) void {
        g.release(&self.u1);
        g.release(&self.u2);
        self.* = .{};
    }
};

/// One frequency's covariance decomposed: its eigenvalues, largest first, and the leading
/// eigenvectors.
pub const Spectrum = struct {
    /// [f][r]
    vals: []f64,
    /// [f][r][m]
    vecs: []Cx,
    f: u32,
    r: u32,
    m: u32,

    pub fn deinit(self: *Spectrum, gpa: Allocator) void {
        gpa.free(self.vals);
        gpa.free(self.vecs);
    }

    /// The share of the energy that the leading `j` eigenvectors of every frequency hold (a
    /// frequency inside the band counts twice: it stands for its conjugate too).
    pub fn share(self: Spectrum, c: u32, j: u32) f64 {
        var held: f64 = 0;
        var all: f64 = 0;
        for (0..self.f) |f| {
            const wt: f64 = if (f == 0 or 2 * f == c) 1 else 2;
            for (self.vals[f * self.r ..][0..self.r], 0..) |v, i| {
                const e = @max(v, 0);
                all += wt * e;
                if (i < j) held += wt * e;
            }
        }
        return if (all > 0) held / all else 0;
    }
};

pub const Tpca = struct {
    g: *Gpu,
    /// the batch's spectra and coefficients: stage one's along the width, its coefficients as
    /// a real tensor, stage two's along the components
    s1: Buf = .{},
    p1: Buf = .{},
    y: Buf = .{},
    s2: Buf = .{},
    p2: Buf = .{},
    /// the frequencies' covariances being summed
    cov: Buf = .{},

    pub fn init(g: *Gpu) Tpca {
        return .{ .g = g };
    }

    pub fn deinit(self: *Tpca) void {
        inline for (.{ "s1", "p1", "y", "s2", "p2", "cov" }) |f| self.g.release(&@field(self, f));
    }

    fn run(self: *Tpca, comptime entry: []const u8, p0: P, count: u64, binds: []const Bind) void {
        var p = p0;
        const f = Gpu.flat(@intCast((count + 63) / 64));
        p.grid_x = f[0];
        var all: [6]Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(&p));
        @memcpy(all[1..][0..binds.len], binds);
        const pipe = self.g.pipeline("tpca/" ++ entry, shaders.tpca, entry) catch gpu_mod.NO_PIPE;
        self.g.dispatch(pipe, f[0], f[1], 1, all[0 .. binds.len + 1]);
    }

    /// Record: the n tensors of r rows by c columns in `x`, transformed along their columns.
    fn spectrum(self: *Tpca, x: Buf, n: u32, r: u32, c: u32, out: *Buf) void {
        const f = freqs(c);
        self.g.ensure(out, @as(u64, f) * n * r * 8);
        self.run("tdft", .{ .n = n, .r = r, .c = c, .f = f }, @as(u64, f) * n * r, &.{ x.at(1), out.at(3) });
    }

    /// Record: each frequency's coefficients in its leading j eigenvectors.
    fn project1(self: *Tpca, spec: Buf, basis: Buf, n: u32, r: u32, f: u32, j: u32, out: *Buf) void {
        self.g.ensure(out, @as(u64, f) * n * j * 8);
        self.run("tproj", .{ .n = n, .r = r, .f = f, .j = j }, @as(u64, f) * n * j, &.{ spec.at(2), basis.at(4), out.at(3) });
    }

    /// Record: back along the frequencies to n real tensors of c rows by j columns, from row0.
    fn inverse(self: *Tpca, spec: Buf, n: u32, c: u32, j: u32, out: Buf, row0: u32) void {
        self.run("tidft", .{ .n = n, .c = c, .f = freqs(c), .j = j, .row0 = row0 }, @as(u64, n) * c * j, &.{ spec.at(2), out.at(5) });
    }

    /// Record: stage one of the n patterns in `x`, into `y` ([n][w][k]).
    fn stage1(self: *Tpca, b: Bases, x: Buf, n: u32) void {
        self.spectrum(x, n, b.h, b.w, &self.s1);
        self.project1(self.s1, b.u1, n, b.h, freqs(b.w), b.k, &self.p1);
        self.g.ensure(&self.y, @as(u64, n) * b.w * b.k * 4);
        self.inverse(self.p1, n, b.w, b.k, self.y, 0);
    }

    /// Record: the coefficients (k × p each) of the n patterns in `x` into rows row0 … of `out`.
    pub fn project(self: *Tpca, b: Bases, x: Buf, n: u32, out: Buf, row0: u32) void {
        self.stage1(b, x, n);
        self.spectrum(self.y, n, b.w, b.k, &self.s2);
        self.project1(self.s2, b.u2, n, b.w, freqs(b.k), b.p, &self.p2);
        self.inverse(self.p2, n, b.k, b.p, out, row0);
    }

    /// Record: the covariances of f frequencies over r rows, from zero.
    pub fn covBegin(self: *Tpca, r: u32, f: u32) void {
        self.g.ensure(&self.cov, @as(u64, f) * r * r * 8);
        self.g.clear(self.cov);
    }

    fn covAdd(self: *Tpca, spec: Buf, n: u32, r: u32, f: u32) void {
        self.run("tcov", .{ .n = n, .r = r, .f = f }, @as(u64, f) * r * r, &.{ spec.at(2), self.cov.at(6) });
    }

    /// Record: stage one's covariances over the n patterns (h × w) in `x` added to the sums.
    pub fn addPatterns(self: *Tpca, x: Buf, n: u32, h: u32, w: u32) void {
        self.spectrum(x, n, h, w, &self.s1);
        self.covAdd(self.s1, n, h, freqs(w));
    }

    /// Record: stage two's covariances over the n patterns in `x` (through stage one of `b`)
    /// added to the sums.
    pub fn addStage1(self: *Tpca, b: Bases, x: Buf, n: u32) void {
        self.stage1(b, x, n);
        self.spectrum(self.y, n, b.w, b.k, &self.s2);
        self.covAdd(self.s2, n, b.w, freqs(b.k));
    }

    /// The sums' f frequencies (of a signal of c) over r rows decomposed, with the leading m
    /// eigenvectors of each (one readback, then the host's work).
    pub fn solve(self: *Tpca, r: u32, c: u32, m: u32) !Spectrum {
        const g = self.g;
        const gpa = g.gpa;
        const f = freqs(c);
        const rr: usize = @as(usize, r) * r;
        const host = try gpa.alloc(f32, 2 * f * rr);
        defer gpa.free(host);
        g.read(self.cov, 0, std.mem.sliceAsBytes(host));
        try g.wait();
        var out: Spectrum = .{ .vals = try gpa.alloc(f64, f * r), .vecs = try gpa.alloc(Cx, f * @as(usize, r) * m), .f = f, .r = r, .m = m };
        errdefer out.deinit(gpa);
        const a = try gpa.alloc(Cx, rr);
        defer gpa.free(a);
        for (0..f) |fi| {
            const cv = host[2 * fi * rr ..][0 .. 2 * rr];
            // (the first frequency and the middle one are real: their imaginary parts are
            // rounding, and a real basis keeps their coefficients real)
            const real = fi == 0 or 2 * fi == c;
            for (0..r) |i| for (0..r) |j| {
                const x = cv[2 * (i * r + j) ..];
                const y = cv[2 * (j * r + i) ..];
                a[i * r + j] = .{ 0.5 * (@as(f64, x[0]) + y[0]), if (real) 0 else 0.5 * (@as(f64, x[1]) - y[1]) };
            };
            try eigh(gpa, r, a, out.vals[fi * r ..][0..r], out.vecs[fi * @as(usize, r) * m ..][0 .. @as(usize, r) * m], m);
        }
        return out;
    }

    /// Upload the leading j of a spectrum's m eigenvectors as a basis ([f][r][j], f32).
    pub fn upload(self: *Tpca, sp: Spectrum, j: u32, basis: *Buf) !void {
        const g = self.g;
        const host = try g.gpa.alloc(f32, 2 * @as(usize, sp.f) * sp.r * j);
        defer g.gpa.free(host);
        for (0..sp.f) |f| for (0..sp.r) |i| for (0..j) |c| {
            const v = sp.vecs[(f * sp.r + i) * sp.m + c];
            const o = 2 * ((f * sp.r + i) * j + c);
            host[o] = @floatCast(v[0]);
            host[o + 1] = @floatCast(v[1]);
        };
        g.ensure(basis, host.len * 4);
        g.writeSlice(basis.*, 0, f32, host);
    }
};
