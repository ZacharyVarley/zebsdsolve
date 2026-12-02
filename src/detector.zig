//! The detector side on the GPU: the schedule over shaders/detector.wgsl. Simulated patterns,
//! the sums behind the plane fit, orientation refinement run wholly on the device, mutual
//! information, and dictionary scoring. As elsewhere, calls record work; the caller reads.
const std = @import("std");
const gpu_mod = @import("gpu/gpu.zig");
const shaders = @import("shaders");
const spherical = @import("spherical.zig");

const Gpu = gpu_mod.Gpu;
const Buf = gpu_mod.Buf;
const Bind = gpu_mod.Bind;
pub const Frame = spherical.Frame;

/// Sums per item (detector.wgsl NS).
pub const NS = 43;
/// Floats of a refinement record: orientation (4), NCC, NMI, the size of the last refinement
/// step that improved the match (radians), and one the host fills (how far the NMI stands
/// above chance).
pub const RECORD = 8;

/// An item: detector position for the pattern (pixels), the pattern's index, an orientation.
pub const Pose = extern struct {
    t: [3]f32,
    pat: f32,
    q: [4]f32,
};

const P = extern struct {
    n_items: u32 = 0,
    pat_h: u32 = 0,
    pat_w: u32 = 0,
    side: u32 = 0,
    grid_x: u32 = 1,
    n_chunks: u32 = 1,
    flags: u32 = 0,
    n_bins: u32 = 16,
    n_dict: u32 = 0,
    dict0: u32 = 0,
    n_exp: u32 = 0,
    out0: u32 = 0,
    c0: [4]f32 = @splat(0),
    c1: [4]f32 = @splat(0),
    c2: [4]f32 = @splat(0),
    mask: [4]f32 = @splat(0),
    num: [4]f32 = @splat(0),
    t0: [4]f32 = @splat(0),
    lod: [4]f32 = @splat(0),
    lods: [4]f32 = @splat(0),
    lodx: [4]f32 = @splat(0),
};

/// A phase's master on the device: [north | south] sheets of side × side, at one or more
/// smoothings stacked one after the other (2 · side² texels each, the least smoothed first).
pub const MasterGpu = struct {
    buf: Buf = .{},
    side: u32 = 0,
    /// its gradient on the sphere, a vec4 per sheet pixel
    grad: Buf = .{},
    /// the smoothings stacked: steps lo, lo + stride, …, hi of the ladder sigma = 0.25 · √2^j
    /// master pixels (j = −1: none). Each detector pixel reads the one nearest what its own
    /// footprint averages (detector.wgsl level_of); one smoothing: lo = hi.
    lo: i32 = -1,
    hi: i32 = -1,
    stride: i32 = 1,
    /// whether a pixel's footprint counts, and the extra smoothing (sigma in detector pixels)
    antialias: bool = false,
    extra: f32 = 0,
    /// the pattern centre the smoothings are chosen for: row, column and the source's distance
    /// from the detector, in the patterns' pixels (the geometry's when the engine last
    /// prepared the masters; a fit that moves the source leaves it)
    centre: [3]f32 = .{ 0, 0, 1 },
    /// a detector pixel's solid angle against the geometry's (settings.pixel_angle_deg)
    scale: f32 = 1,

    pub fn sigmaOf(j: i32) f64 {
        return if (j < 0) 0 else 0.25 * std.math.pow(f64, 2, 0.5 * @as(f64, @floatFromInt(j)));
    }

    pub fn levels(self: MasterGpu) u32 {
        return @intCast(@divTrunc(self.hi - self.lo, @max(self.stride, 1)) + 1);
    }

    /// k² of a detector pixel at u (its ray, unnormalized, in pixels; `normal`: the
    /// detector's): its solid angle in master pixels of a master of `side`, whose sheets
    /// spread 2π steradians over side² pixels. level_of's arithmetic, as the rest below.
    pub fn footprint(side: u32, normal: [3]f32, u: [3]f64, scale: f64) f64 {
        const d = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        const sq = @as(f64, @floatFromInt(side)) * @as(f64, @floatFromInt(side)) / (2 * std.math.pi) * scale;
        return @abs(normal[0] * u[0] + normal[1] * u[1] + normal[2] * u[2]) * sq / (d * @sqrt(d));
    }

    /// The smoothing's sigma² (master pixels) for a pixel of footprint k².
    pub fn sigma2Of(k2: f64, antialias: bool, extra: f64) f64 {
        return (if (antialias) @max(k2 - 1, 0) / 12 else 0) + extra * extra * k2;
    }

    /// The step of the ladder nearest a sigma², before it is held to the stacked ones.
    pub fn stepOf(s2: f64) i32 {
        if (!(s2 >= 0.015625)) return -1;
        return @max(@as(i32, @intFromFloat(@round(std.math.log2(16 * s2)))), 0);
    }
};

pub const RefineOptions = struct {
    iters: u32 = 6,
    /// largest rotation of one iteration, radians
    max_step: f32 = 0.035,
    /// the scale of the Gauss–Newton curvature a refinement starts with, times its starting
    /// orientation's NCC, and its bounds (the steps adapt it; see refine_step)
    scale0: f32 = 0.5,
    scale_min: f32 = 0.02,
    scale_max: f32 = 1e4,
    nmi_bins: u32 = 16,
    /// the number `collect` writes into each record's last slot: the batch's, which the host
    /// checks (records without it are an earlier batch's; 0 where nobody checks)
    stamp: u32 = 0,
};

pub const Detector = struct {
    g: *Gpu,
    /// pixels of a pattern one invocation of the sums adds up (settings.refine_pixels)
    chunk_px: u32 = 64,
    /// invocations per workgroup of the sums (settings.wg_refine)
    wg: u32 = shaders.wg_default,
    /// how the plane fit's sums take the master (settings.plane_interp), as detector.wgsl's
    /// flags: 0 bilinear, 4 bicubic, 8 Keys' six-point kernel
    interp: u32 = 0,
    poses: Buf = .{},
    sims: Buf = .{},
    part: Buf = .{},
    sums: Buf = .{},
    state: Buf = .{},
    score: Buf = .{},
    dict_best: Buf = .{},
    /// decoy items, and their mutual information (draw-major)
    decoys: Buf = .{},
    chance: Buf = .{},

    pub fn init(g: *Gpu) Detector {
        return .{ .g = g };
    }

    pub fn deinit(self: *Detector) void {
        inline for (.{ "poses", "sims", "part", "sums", "state", "score", "dict_best", "decoys", "chance" }) |f| self.g.release(&@field(self, f));
    }

    fn pipe(self: *Detector, comptime entry: []const u8) u32 {
        return self.g.pipeline("detector/" ++ entry, shaders.detector, entry) catch gpu_mod.NO_PIPE;
    }

    fn params(self: *const Detector, m: MasterGpu, fr: Frame, n_items: u32) P {
        const hw = fr.pat_h * fr.pat_w;
        // a detector pixel's solid angle in master pixels per unit of L / d³
        const sq: f32 = @floatCast(@as(f64, @floatFromInt(m.side)) * @as(f64, @floatFromInt(m.side)) / (2 * std.math.pi) * m.scale);
        return .{
            .n_items = n_items,
            .pat_h = fr.pat_h,
            .pat_w = fr.pat_w,
            .side = m.side,
            .n_chunks = std.math.clamp((hw + self.chunk_px - 1) / @max(self.chunk_px, 1), 1, 1024),
            .c0 = .{ fr.c0[0], fr.c0[1], fr.c0[2], 0 },
            .c1 = .{ fr.c1[0], fr.c1[1], fr.c1[2], 0 },
            .c2 = .{ fr.c2[0], fr.c2[1], fr.c2[2], 0 },
            .mask = .{ fr.mask[0], fr.mask[1], fr.mask[2], 0 },
            // differences on the sphere a master pixel apart
            .num = .{ @floatCast(@sqrt(2.0 * std.math.pi) / @as(f64, @floatFromInt(@max(m.side, 2)))), 0, 0, 0 },
            .lod = .{ m.centre[0], m.centre[1], m.centre[2], sq },
            .lods = .{ @floatFromInt(m.lo), @floatFromInt(m.hi), @floatFromInt(m.stride), if (m.antialias) 1 else 0 },
            .lodx = .{ m.extra * m.extra, 0, 0, 0 },
        };
    }

    fn run(self: *Detector, comptime entry: []const u8, p0: P, groups: u32, binds: []const Bind) void {
        var p = p0;
        const f = Gpu.flat(groups);
        p.grid_x = f[0];
        var all: [8]Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(&p));
        @memcpy(all[1..][0..binds.len], binds);
        self.g.dispatch(self.pipe(entry), f[0], f[1], 1, all[0 .. binds.len + 1]);
    }

    /// Upload the items.
    pub fn setPoses(self: *Detector, poses: []const Pose) void {
        self.g.ensure(&self.poses, poses.len * @sizeOf(Pose));
        self.g.writeSlice(self.poses, 0, Pose, poses);
    }

    /// Record: simulated patterns of the n items into `sims` (n · h · w).
    pub fn project(self: *Detector, m: MasterGpu, fr: Frame, n: u32) void {
        const hw: u64 = @as(u64, fr.pat_h) * fr.pat_w;
        self.g.ensure(&self.sims, n * hw * 4);
        self.run("project", self.params(m, fr, n), @intCast((n * hw + 255) / 256), &.{ m.buf.at(1), self.poses.at(2), self.sims.at(4) });
    }

    /// Record: the NS sums of each item against its pattern in `pats`, into `sums`.
    pub fn sumsOf(self: *Detector, m: MasterGpu, fr: Frame, pats: Buf, n: u32) void {
        var p = self.params(m, fr, n);
        p.flags = self.interp;
        self.g.ensure(&self.part, @as(u64, n) * p.n_chunks * NS * 4);
        self.g.ensure(&self.sums, @as(u64, n) * NS * 4);
        // (the master's values lie beside its gradient: one table)
        {
            var ps = p;
            const f = Gpu.flat((n * p.n_chunks + self.wg - 1) / self.wg);
            ps.grid_x = f[0];
            const pipe_id = self.g.pipelineWith("detector/sums", shaders.sums_wg, self.wg, shaders.detector_body, "sums") catch gpu_mod.NO_PIPE;
            self.g.dispatch(pipe_id, f[0], f[1], 1, &.{ self.g.uniform(0, std.mem.asBytes(&ps)), self.poses.at(2), pats.at(3), self.part.at(5), m.grad.at(21) });
        }
        self.run("sums_reduce", p, (n * NS + 63) / 64, &.{ self.part.at(6), self.sums.at(7) });
    }

    /// Orientation refinement's partial sums (detector.wgsl sums_rot) into `part`; returns how
    /// many each item's are in (refine_rot_step adds them up). An item's chunks are made a
    /// multiple of the workgroup, so that a workgroup holds one item's and adds them up itself.
    fn rotSums(self: *Detector, m: MasterGpu, fr: Frame, pats: Buf, n: u32) u32 {
        var p = self.params(m, fr, n);
        p.n_chunks = @min(std.mem.alignForward(u32, p.n_chunks, self.wg), 1024);
        const nq = p.n_chunks / self.wg;
        self.g.ensure(&self.part, @as(u64, n) * nq * NS * 4);
        const f = Gpu.flat((n * p.n_chunks + self.wg - 1) / self.wg);
        p.grid_x = f[0];
        const pipe_id = self.g.pipelineWith("detector/sums_rot", shaders.sums_wg, self.wg, shaders.detector_body, "sums_rot") catch gpu_mod.NO_PIPE;
        self.g.dispatch(pipe_id, f[0], f[1], 1, &.{ self.g.uniform(0, std.mem.asBytes(&p)), self.poses.at(2), pats.at(3), self.part.at(5), m.grad.at(21) });
        return nq;
    }

    /// Record: refine the n items' orientations against their patterns, score them (NCC and
    /// NMI), and write one record per item to `records` starting at record `out0`.
    pub fn refine(self: *Detector, m: MasterGpu, fr: Frame, pats: Buf, n: u32, o: RefineOptions, records: Buf, out0: u32) void {
        const g = self.g;
        var p = self.params(m, fr, n);
        p.mask[3] = o.scale0;
        p.num[1] = o.max_step;
        p.num[2] = o.scale_min;
        p.num[3] = o.scale_max;
        p.n_bins = o.nmi_bins;
        p.out0 = out0;
        g.ensure(&self.state, @as(u64, n) * 24 * 4);
        g.ensure(&self.score, @as(u64, n) * 4);
        self.run("refine_init", p, (n + 63) / 64, &.{ self.state.at(9), self.poses.at(10) });
        var it: u32 = 0;
        while (it <= o.iters) : (it += 1) {
            var ps = p;
            ps.n_chunks = self.rotSums(m, fr, pats, n);
            ps.flags = if (it == o.iters) 1 else 0;
            // (a workgroup an item: its sums added up, then its step)
            self.run("refine_rot_step", ps, n, &.{ self.part.at(6), self.state.at(9), self.poses.at(10) });
        }
        self.run("nmi", p, n, &.{ m.buf.at(1), self.poses.at(2), pats.at(3), self.score.at(11) });
        var pc = p;
        pc.flags = o.stamp;
        self.run("collect", pc, (n + 63) / 64, &.{ self.state.at(14), self.score.at(15), records.at(16) });
    }

    /// Record: make the n items from `items` ((t, pattern index) each) and the orientations
    /// that start records `first`, `first + 1`, … of `peaks` (spherical.zig's peaks, or
    /// refinement records: both begin with the orientation).
    pub fn seed(self: *Detector, fr: Frame, items: Buf, peaks: Buf, first: u32, n: u32) void {
        self.g.ensure(&self.poses, @as(u64, n) * @sizeOf(Pose));
        var p = self.params(.{}, fr, n);
        p.out0 = first;
        self.run("seed", p, (n + 63) / 64, &.{ self.poses.at(10), items.at(17), peaks.at(18) });
    }

    /// Record: what mutual information chance gives the n items: each item's pattern against
    /// the master at `draws` random orientations, into `chance` (draws · n values, draw-major).
    pub fn chanceOf(self: *Detector, m: MasterGpu, fr: Frame, pats: Buf, n: u32, draws: u32, nmi_bins: u32) void {
        const g = self.g;
        g.ensure(&self.decoys, @as(u64, n) * @sizeOf(Pose));
        g.ensure(&self.chance, @as(u64, n) * draws * 4);
        var p = self.params(m, fr, n);
        p.n_bins = nmi_bins;
        for (0..draws) |d| {
            p.n_exp = @intCast(d);
            p.dict0 = 0;
            self.run("decoy", p, (n + 63) / 64, &.{ self.poses.at(2), self.decoys.at(10) });
            p.dict0 = @intCast(d * n);
            self.run("nmi", p, n, &.{ m.buf.at(1), self.decoys.at(2), pats.at(3), self.chance.at(11) });
        }
    }

    /// Record: make the n items from `items` and each pattern's dictionary hit.
    pub fn seedDict(self: *Detector, fr: Frame, items: Buf, dict_q: Buf, n: u32) void {
        self.g.ensure(&self.poses, @as(u64, n) * @sizeOf(Pose));
        self.run("seed_dict", self.params(.{}, fr, n), (n + 63) / 64, &.{ self.poses.at(10), items.at(17), dict_q.at(19), self.dict_best.at(20) });
    }

    /// Record: the hybrid search's templates [t0, t0 + nt) into `sims` (nt · rings ·
    /// samples, hybrid.zig): the master on a polar grid about the pattern centre, rings
    /// rho0 apart in gnomonic units, the ray a + ρ (cos θ e1 + sin θ e2), each template the mean
    /// over its `nsub` orientations in `quats` (detector.wgsl dir_templates).
    pub fn hybridTemplates(self: *Detector, m: MasterGpu, fr: Frame, a: [3]f32, e1: [3]f32, e2: [3]f32, rho0: f32, quats: Buf, nsub: u32, t0: u32, nt: u32, rings: u32, samples: u32) void {
        const total: u64 = @as(u64, nt) * rings * samples;
        self.g.ensure(&self.sims, total * 4);
        var p = self.params(m, fr, nt);
        p.c0 = .{ e2[0], e2[1], e2[2], 0 };
        p.c1 = .{ e1[0], e1[1], e1[2], 0 };
        p.c2 = .{ a[0], a[1], a[2], 0 };
        p.n_dict = rings;
        p.n_exp = samples;
        p.dict0 = nsub;
        p.out0 = t0;
        p.lodx[1] = rho0;
        self.run("hybrid_templates", p, @intCast((total + 255) / 256), &.{ m.buf.at(1), self.sims.at(4), quats.at(19) });
    }

    /// Record: reset the dictionary's running best for `n_exp` patterns.
    pub fn dictBegin(self: *Detector, n_exp: u32) !void {
        const g = self.g;
        g.ensure(&self.dict_best, @as(u64, n_exp) * 8);
        const start = try g.gpa.alloc(u32, @as(usize, n_exp) * 2);
        defer g.gpa.free(start);
        for (0..n_exp) |i| {
            start[2 * i] = @bitCast(@as(f32, -3.4e38));
            start[2 * i + 1] = 0;
        }
        g.writeSlice(self.dict_best, 0, u32, start);
    }

    /// Record: simulate dictionary entries [dict0, dict0 + n) of `dict_q` at detector position
    /// `t` into `sims`, zero-mean and unit-norm under the mask: each anti-aliased, the mean of
    /// 27 simulations over its grid step, when `jac` (per entry, the orientation's change over a
    /// third of a step along each of the grid's three axes) is given, else at its orientation
    /// alone. Their mean and norm are taken under the noise's weights `wt` when given (the
    /// patterns carry them: Engine.noiseWeights).
    pub fn dictSims(self: *Detector, m: MasterGpu, fr: Frame, t: [3]f32, dict_q: Buf, jac: ?Buf, wt: ?Buf, n: u32, dict0: u32) void {
        const hw: u64 = @as(u64, fr.pat_h) * fr.pat_w;
        self.g.ensure(&self.sims, n * hw * 4);
        var p = self.params(m, fr, n);
        p.dict0 = dict0;
        p.t0 = .{ t[0], t[1], t[2], 0 };
        const groups: u32 = @intCast((n * hw + 255) / 256);
        if (jac) |j| {
            self.run("project_antialias", p, groups, &.{ m.buf.at(1), self.sims.at(4), dict_q.at(19), j.at(22) });
        } else self.run("project_dict", p, groups, &.{ m.buf.at(1), self.sims.at(4), dict_q.at(19) });
        if (wt) |w| self.run("sim_norm_w", p, n, &.{ self.sims.at(4), w.at(23) }) else self.run("sim_norm", p, n, &.{self.sims.at(4)});
    }
};
