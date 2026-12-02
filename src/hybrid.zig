//! The hybrid search (shaders/hybrid.wgsl; its templates by hybrid_templates in
//! detector.wgsl): the schedule.
//!
//! Rotating the crystal about the ray from the source to the pattern centre, the detector's
//! normal, turns the gnomonic pattern rigidly about the pattern centre. So orientations are
//! searched as a crystal direction at the pattern centre (a template each, simulated on a polar
//! grid about it) times every in-plane angle at once (an FFT along the grid's angle): SO(3) as
//! the inverse Hopf fibration's base times its fibre. The directions are the base of Zachary
//! Varley's Hopf grids (hopf.zig): an area-preserving mesh of the sphere, one direction per orbit
//! of the phase's rotations. A template's rays depend only on the detector's orientation, so each
//! pattern is sampled about its own pattern centre, from its own detector position.
//!
//! Per batch: each pattern on the polar grid and each ring's angular spectrum (hy_spec), then
//! per slice of the templates a complex GEMM per angular frequency (hy_gemm)
//! and the inverse FFTs with the NCC's division and the maximum (hy_peak); hy_fold writes each
//! pattern's best as an orientation in the spherical correlation's peak layout, which refinement
//! is seeded from.
const std = @import("std");
const gpu_mod = @import("gpu/gpu.zig");
const shaders = @import("shaders");
const detector = @import("detector.zig");
const spherical = @import("spherical.zig");
const rot = @import("rot.zig");

const Gpu = gpu_mod.Gpu;
const Buf = gpu_mod.Buf;
const Bind = gpu_mod.Bind;

const P = extern struct {
    n: u32 = 0,
    r: u32 = 0,
    m: u32 = 0,
    k: u32 = 0,
    mo: u32 = 0,
    nt: u32 = 0,
    h: u32 = 0,
    w: u32 = 0,
    grid_x: u32 = 1,
    t0: u32 = 0,
    out0: u32 = 0,
    groups: u32 = 0,
    rho0: f32 = 0,
    sw: f32 = 0,
    pad1: f32 = 0,
    pad2: f32 = 0,
    c0: [4]f32 = @splat(0),
    c1: [4]f32 = @splat(0),
    a: [4]f32 = @splat(0),
    e1: [4]f32 = @splat(0),
    e2: [4]f32 = @splat(0),
    mask: [4]f32 = @splat(0),
};

pub const max_slices = 64;

/// Templates a workgroup of the peaks takes: 16 at 256 in-plane angles (hy_peak256), else
/// 2 · 1024 / MO (hy_peak).
fn groupOf(mo: u32) u32 {
    return if (mo == 256) 16 else 2048 / mo;
}
/// memory one intermediate (the batch's polar patterns, spectra, products) may take
const budget: u64 = 128 << 20;

/// What a phase's templates were built for.
pub const Key = struct {
    f: u32,
    n: u32,
    mo: u32,
    kmax: u32,
    antialias: bool,
    level: u32,
    serial: u32,
    h: u32,
    w: u32,
    mask: [3]f32,
    t: [3]f32,
    reach: [4][3]f32,
    c: [9]f32,
    /// a hash of the noise's weights the norms were taken under (0: none)
    weights: u64,
};

/// A phase's templates: their spectra (per slice, [k][ring][template]), their norms under the
/// reference mask at every in-plane angle, and their orientations at angle 0.
pub const Dict = struct {
    slices: [max_slices]Buf = [_]Buf{.{}} ** max_slices,
    n_slices: u32 = 0,
    /// templates a slice (a multiple of 64 and of hy_peak's group)
    per: u32 = 0,
    den: Buf = .{},
    q0: Buf = .{},
    n: u32 = 0,
    r: u32 = 0,
    m: u32 = 0,
    k: u32 = 0,
    mo: u32 = 0,
    rho0: f32 = 0,
    sw: f32 = 0,
    a: [3]f32 = .{ 0, 0, 0 },
    e1: [3]f32 = .{ 0, 0, 0 },
    e2: [3]f32 = .{ 0, 0, 0 },
    key: ?Key = null,

    pub fn release(self: *Dict, g: *Gpu) void {
        for (self.slices[0..self.n_slices]) |*b| g.release(b);
        g.release(&self.den);
        g.release(&self.q0);
        self.* = .{};
    }

    /// Template groups of the peak kernel (groupOf), in all slices.
    fn groups(self: *const Dict) u32 {
        const tpl = groupOf(self.mo);
        var total: u32 = 0;
        for (0..self.n_slices) |s| total += (self.sliceCount(@intCast(s)) + tpl - 1) / tpl;
        return total;
    }

    fn sliceCount(self: *const Dict, s: u32) u32 {
        return @min(self.per, self.n - s * self.per);
    }
};

pub const Hybrid = struct {
    g: *Gpu,
    jw: Buf = .{},
    pspec: Buf = .{},
    prod: Buf = .{},
    part: Buf = .{},
    quats: Buf = .{},

    pub fn init(g: *Gpu) Hybrid {
        return .{ .g = g };
    }

    pub fn deinit(self: *Hybrid) void {
        inline for (.{ "jw", "pspec", "prod", "part", "quats" }) |f| self.g.release(&@field(self, f));
    }

    fn run(self: *Hybrid, comptime entry: []const u8, p0: P, x: u32, y: u32, z: u32, binds: []const Bind) void {
        var p = p0;
        if (p.grid_x == 1) p.grid_x = x;
        var all: [8]Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(&p));
        @memcpy(all[1..][0..binds.len], binds);
        const pipe = self.g.pipeline("hybrid/" ++ entry, shaders.hybrid, entry) catch gpu_mod.NO_PIPE;
        self.g.dispatch(pipe, x, y, z, all[0 .. binds.len + 1]);
    }

    /// A 1-D dispatch over `groups` workgroups.
    fn run1(self: *Hybrid, comptime entry: []const u8, p0: P, groups: u32, binds: []const Bind) void {
        const f = Gpu.flat(groups);
        var p = p0;
        p.grid_x = f[0];
        self.run(entry, p, f[0], f[1], 1, binds);
    }

    fn base(d: *const Dict, fr: spherical.Frame) P {
        return .{
            .r = d.r,
            .m = d.m,
            .k = d.k,
            .mo = d.mo,
            .h = fr.pat_h,
            .w = fr.pat_w,
            .rho0 = d.rho0,
            .sw = d.sw,
            .c0 = .{ fr.c0[0], fr.c0[1], fr.c0[2], 0 },
            .c1 = .{ fr.c1[0], fr.c1[1], fr.c1[2], 0 },
            .a = .{ d.a[0], d.a[1], d.a[2], 0 },
            .e1 = .{ d.e1[0], d.e1[1], d.e1[2], 0 },
            .e2 = .{ d.e2[0], d.e2[1], d.e2[2], 0 },
            .mask = .{ fr.mask[0], fr.mask[1], fr.mask[2], 0 },
        };
    }

    /// Build a phase's templates for the directions `dirs` (crystal frame, `step` radians apart)
    /// under the frame and the reference detector position `t` (pixels): the polar grid one
    /// pixel a ring at the reference distance, out past the mask's far edge for every detector
    /// position in `reach` (the map's corners: the patterns are taken as prep left them,
    /// zero-mean under the mask, which the grid must hold whole to keep them so); the norms
    /// under each pixel's weight `wt` (h × w, the noise's, which prep has put into the patterns;
    /// null: none) as well as the reference mask; `mo` in-plane
    /// angles scored, angular frequencies 0 … kmax kept; each template the mean of 3 × 3
    /// orientations a third of a step apart across its direction when `antialias`.
    pub fn build(self: *Hybrid, det: *detector.Detector, m: detector.MasterGpu, fr: spherical.Frame, t: [3]f32, reach: []const [3]f32, wt: ?[]const f32, dirs: []const rot.Vec3, step: f64, antialias: bool, mo: u32, kmax: u32, d: *Dict) !void {
        const g = self.g;
        const gpa = g.gpa;
        d.release(g);
        const c0: rot.Vec3 = .{ fr.c0[0], fr.c0[1], fr.c0[2] };
        const c1: rot.Vec3 = .{ fr.c1[0], fr.c1[1], fr.c1[2] };
        const tv: rot.Vec3 = .{ t[0], t[1], t[2] };
        var a = rot.normalize(rot.cross(c0, c1));
        if (rot.dot(a, tv) < 0) a = rot.scale(a, -1);
        const e1 = c1;
        const e2 = rot.cross(a, e1);
        const pc_r = -rot.dot(tv, c0);
        const pc_c = -rot.dot(tv, c1);
        const dist = rot.dot(tv, a);
        if (!(dist > 0)) return error.DetectorBehindSource;
        const h: f64 = @floatFromInt(fr.pat_h);
        const w: f64 = @floatFromInt(fr.pat_w);
        // the mask's far edge from each position's pattern centre, in rings (a ring is a pixel
        // at the reference distance, (distance / reference) pixels at another)
        var far: f64 = 0;
        for (reach) |tc| {
            const tq: rot.Vec3 = .{ tc[0], tc[1], tc[2] };
            const r_: f64 = -rot.dot(tq, c0);
            const c_: f64 = -rot.dot(tq, c1);
            const scale = dist / rot.dot(tq, a);
            if (!(scale > 0)) return error.DetectorBehindSource;
            var f: f64 = 0;
            if (fr.mask[2] > 0) {
                f = std.math.hypot(r_ - fr.mask[0], c_ - fr.mask[1]) + @sqrt(@as(f64, fr.mask[2]));
            } else {
                for ([_]f64{ 0, h - 1 }) |rr| for ([_]f64{ 0, w - 1 }) |cc| {
                    f = @max(f, std.math.hypot(r_ - rr, c_ - cc));
                };
            }
            far = @max(far, f * scale);
        }
        const R: u32 = @intFromFloat(@ceil(far) + 1);
        // M samples a ring: the outer ring holds angular frequencies to about πR (a pixel a
        // ring), which fold onto M − πR and up; the K frequencies kept stay clear of them
        const K: u32 = @min(kmax + 1, mo / 2);
        var M: u32 = 128;
        while (M < 1024 and (@as(f64, @floatFromInt(M)) < std.math.pi * @as(f64, @floatFromInt(R)) + @as(f64, @floatFromInt(K)) or M < mo)) M *= 2;
        if (mo > M) return error.BadSetting;
        d.* = .{ .n = @intCast(dirs.len), .r = R, .m = M, .k = K, .mo = mo, .rho0 = @floatCast(1 / dist), .a = .{ @floatCast(a[0]), @floatCast(a[1]), @floatCast(a[2]) }, .e1 = .{ @floatCast(e1[0]), @floatCast(e1[1]), @floatCast(e1[2]) }, .e2 = .{ @floatCast(e2[0]), @floatCast(e2[1]), @floatCast(e2[2]) } };
        const N = d.n;
        if (N == 0) return error.NoDirections;

        // the reference mask on the grid, by area, times the weights (nearest pixel)
        const jw = try gpa.alloc(f32, @as(usize, R) * M);
        defer gpa.free(jw);
        var sw: f64 = 0;
        for (0..R) |j| for (0..M) |s| {
            const th = 2 * std.math.pi * @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(M));
            const off = rot.scale(rot.add(rot.scale(e1, @cos(th)), rot.scale(e2, @sin(th))), @as(f64, @floatFromInt(j)) + 0.5);
            const row = pc_r + rot.dot(off, c0);
            const col = pc_c + rot.dot(off, c1);
            const dr = row - fr.mask[0];
            const dc = col - fr.mask[1];
            const inside = row >= 0 and col >= 0 and row <= h - 1 and col <= w - 1 and (fr.mask[2] <= 0 or dr * dr + dc * dc <= fr.mask[2]);
            var v: f64 = if (inside) @as(f64, @floatFromInt(j)) + 0.5 else 0;
            if (inside) if (wt) |ws| {
                v *= ws[@as(usize, @intFromFloat(@round(row))) * fr.pat_w + @as(usize, @intFromFloat(@round(col)))];
            };
            jw[j * M + s] = @floatCast(v);
            sw += v;
        };
        d.sw = @floatCast(sw);
        g.ensure(&self.jw, jw.len * 4);
        g.writeSlice(self.jw, 0, f32, jw);

        // each direction's orientation at in-plane angle 0 (taking the pattern centre's ray to
        // it), and its sub-orientations across its step
        const nsub: u32 = if (antialias) 9 else 1;
        const q0 = try gpa.alloc([4]f32, N);
        defer gpa.free(q0);
        const qs = try gpa.alloc([4]f32, @as(usize, N) * nsub);
        defer gpa.free(qs);
        for (dirs, 0..) |n0, i| {
            const n = rot.normalize(n0);
            const ax = rot.cross(a, n);
            var q: rot.Quat = .{ 1 + rot.dot(a, n), ax[0], ax[1], ax[2] };
            const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            q = if (qn < 1e-9) .{ 0, e1[0], e1[1], e1[2] } else .{ q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn };
            q0[i] = .{ @floatCast(q[0]), @floatCast(q[1]), @floatCast(q[2]), @floatCast(q[3]) };
            if (!antialias) {
                qs[i] = q0[i];
                continue;
            }
            var t1 = rot.cross(n, .{ 0, 0, 1 });
            if (rot.norm(t1) < 1e-6) t1 = .{ 1, 0, 0 };
            t1 = rot.normalize(t1);
            const t2 = rot.cross(n, t1);
            var s: usize = 0;
            for ([_]f64{ -1, 0, 1 }) |u| for ([_]f64{ -1, 0, 1 }) |v| {
                const phi = rot.scale(rot.add(rot.scale(t1, u), rot.scale(t2, v)), step / 3);
                const sq = rot.qmul(rot.so3Exp(phi), q);
                qs[i * nsub + s] = .{ @floatCast(sq[0]), @floatCast(sq[1]), @floatCast(sq[2]), @floatCast(sq[3]) };
                s += 1;
            };
        }
        g.ensure(&d.q0, @as(u64, N) * 16);
        g.writeSlice(d.q0, 0, [4]f32, q0);
        g.ensure(&self.quats, qs.len * 16);
        g.writeSlice(self.quats, 0, [4]f32, qs);

        // slices of templates whose spectra one binding holds and whose products with 256
        // patterns fit the budget
        const binding = @min(g.lim.max_storage_binding, g.lim.max_buffer);
        const tpl: u64 = groupOf(mo);
        const align_to: u64 = 64 * tpl / std.math.gcd(64, tpl);
        var per: u64 = @min(binding / (@as(u64, K) * R * 8), budget / (@as(u64, K) * 256 * 8));
        per = @max(align_to, per / align_to * align_to);
        per = @min(per, (N + align_to - 1) / align_to * align_to);
        d.per = @intCast(per);
        d.n_slices = @intCast((N + per - 1) / per);
        if (d.n_slices > max_slices) return error.DictionaryTooLarge;
        for (0..d.n_slices) |s| g.ensure(&d.slices[s], @as(u64, K) * R * d.sliceCount(@intCast(s)) * 8);
        g.ensure(&d.den, @as(u64, N) * mo * 4);

        // the templates' real values, a chunk at a time
        const per_t: u64 = @as(u64, R) * M;
        const chunk: u32 = @intCast(@max(1, @min(budget, binding) / (per_t * 4)));
        g.ensure(&det.sims, @as(u64, @min(chunk, N)) * per_t * 4);
        const b0 = base(d, fr);
        for (0..d.n_slices) |si| {
            const s: u32 = @intCast(si);
            const first = s * d.per;
            const cnt = d.sliceCount(s);
            var t0: u32 = 0;
            while (t0 < cnt) : (t0 += chunk) {
                const nt = @min(chunk, cnt - t0);
                if (s + t0 > 0) g.submit();
                det.hybridTemplates(m, fr, d.a, d.e1, d.e2, d.rho0, self.quats, nsub, first + t0, nt, R, M);
                var p = b0;
                p.n = nt;
                p.nt = cnt;
                p.t0 = t0;
                self.run1("hy_rfft", p, nt * R, &.{ det.sims.at(4), d.slices[s].at(5) });
                p.t0 = first + t0;
                self.run1("hy_den", p, (nt * mo + 63) / 64, &.{ det.sims.at(4), self.jw.at(8), d.den.at(3) });
            }
        }
    }

    /// Record: the best (direction, in-plane angle) of each of the n patterns in `pats` (items
    /// in `items`: detector position, pattern index), as an orientation and score in `peaks`
    /// (8 floats a pattern: the orientation, the NCC, the template, the angle).
    pub fn search(self: *Hybrid, d: *const Dict, fr: spherical.Frame, items: Buf, pats: Buf, n: u32, peaks: Buf) void {
        const g = self.g;
        const R = d.r;
        const M = d.m;
        const K = d.k;
        const groups = d.groups();
        const b0 = base(d, fr);
        // patterns a chunk: the polar values, spectra and products within the budget
        var chunk: u64 = budget / (@as(u64, K) * R * 8);
        chunk = @min(chunk, budget / (@as(u64, K) * d.per * 8));
        chunk = std.math.clamp(chunk / 64 * 64, 64, 1024);
        const cb: u32 = @intCast(@min(chunk, n));
        g.ensure(&self.pspec, @as(u64, K) * R * cb * 8);
        g.ensure(&self.prod, @as(u64, K) * cb * d.per * 8);
        g.ensure(&self.part, @as(u64, cb) * groups * 12);
        const tpl = groupOf(d.mo);
        var a0: u32 = 0;
        while (a0 < n) : (a0 += cb) {
            const nb = @min(cb, n - a0);
            var p = b0;
            p.n = nb;
            // (a workgroup takes 1024 / M pairs of rings of a pattern)
            const per_wg = 1024 / M;
            const wgs = nb * (((R + 1) / 2 + per_wg - 1) / per_wg);
            self.run1("hy_spec", p, wgs, &.{ pats.at(1), items.range(2, @as(u64, a0) * 16, @as(u64, nb) * 16), self.pspec.at(5) });
            var gfirst: u32 = 0;
            for (0..d.n_slices) |si| {
                const s: u32 = @intCast(si);
                const cnt = d.sliceCount(s);
                var q = b0;
                q.n = nb;
                q.nt = cnt;
                self.run("hy_gemm", q, (nb + 63) / 64, (cnt + 63) / 64, K, &.{ self.pspec.at(7), d.slices[s].at(6), self.prod.at(9) });
                const ng = (cnt + tpl - 1) / tpl;
                q.t0 = gfirst;
                q.groups = groups;
                // (the slice's first template is gfirst · tpl: slices are whole groups)
                const binds = [_]Bind{ self.prod.at(10), d.den.at(11), self.part.at(12) };
                if (d.mo == 256) self.run("hy_peak256", q, ng, nb, 1, &binds) else self.run("hy_peak", q, ng, nb, 1, &binds);
                gfirst += ng;
            }
            var f = b0;
            f.n = nb;
            f.groups = groups;
            f.out0 = a0;
            self.run1("hy_fold", f, (nb + 63) / 64, &.{ self.part.at(13), d.q0.at(14), peaks.at(15) });
        }
    }
};
