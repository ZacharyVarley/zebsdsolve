//! Toy scans (Engine.synthesize): the microstructure, drawn on the host, and the detector that
//! records it, on the device (shaders/toy.wgsl, which states the camera's arithmetic).
//!
//! The microstructure: toy_grains points scattered over the map, each with a random
//! orientation and phase, and every cell in the grain of the nearest point to its centre
//! (found through a grid of buckets, so that a grain per cell costs no more than a few). A
//! cell's orientation is its grain's, turned by its own small rotation when toy_spread_deg is
//! set; toy_blank of the cells hold no crystal. With toy_spot above 0 the beam's spot is a disc
//! of that diameter (in cells), and a cell near a boundary records the patterns of every grain
//! its spot covers, each by its share of the disc (32 points spread evenly over it): those are
//! the cell's parts. toy_brightness_spread gives each cell a brightness of its own.
const std = @import("std");
const gpu_mod = @import("gpu/gpu.zig");
const shaders = @import("shaders");
const rot = @import("rot.zig");
const Settings = @import("settings.zig").Settings;
const Pixel = @import("scan.zig").Pixel;

const Allocator = std.mem.Allocator;
const Gpu = gpu_mod.Gpu;
const Buf = gpu_mod.Buf;
const Bind = gpu_mod.Bind;

/// How a toy scan stores its pixels: float without a bit depth, else the smallest integer
/// that holds it.
pub fn pixelOf(bits: u32) Pixel {
    return if (bits == 0) .f32 else if (bits <= 8) .u8 else .u16;
}

/// One part of a cell's spot: a grain's crystal at an orientation, with its share of the spot.
pub const Part = struct {
    q: [4]f32,
    phase: u32,
    share: f32,
};

pub const Structure = struct {
    /// cell c's parts are parts[first[c] .. first[c + 1]], the largest share first (none: a
    /// blank cell)
    first: []u32,
    parts: []Part,
    /// per cell, the factor its intensity is scaled by
    bright: []f32,
    /// the most parts any cell has
    layers: u32,

    pub fn deinit(self: *Structure, gpa: Allocator) void {
        gpa.free(self.first);
        gpa.free(self.parts);
        gpa.free(self.bright);
        self.* = undefined;
    }

    /// The share of cell c's spot that holds a crystal (0 for a blank cell, else 1).
    pub fn crystalShare(self: Structure, c: usize) f32 {
        var w: f32 = 0;
        for (self.parts[self.first[c]..self.first[c + 1]]) |p| w += p.share;
        return w;
    }
};

const Grain = struct { x: f64, y: f64, q: rot.Quat, phase: i32 };

/// The grains' points sorted into a grid of square buckets, for nearest-point queries.
const Buckets = struct {
    side: f64,
    nx: usize,
    ny: usize,
    /// bucket b holds grains order[start[b] .. start[b + 1]]
    start: []u32,
    order: []u32,

    fn init(gpa: Allocator, grains: []const Grain, rows: u32, cols: u32) !Buckets {
        const area = @as(f64, @floatFromInt(rows)) * @as(f64, @floatFromInt(cols));
        // about two points a bucket
        const side = @max(@sqrt(2.0 * area / @as(f64, @floatFromInt(grains.len))), 1e-6);
        const nx: usize = @max(1, @as(usize, @intFromFloat(@ceil(@as(f64, @floatFromInt(cols)) / side))));
        const ny: usize = @max(1, @as(usize, @intFromFloat(@ceil(@as(f64, @floatFromInt(rows)) / side))));
        const start = try gpa.alloc(u32, nx * ny + 1);
        errdefer gpa.free(start);
        const order = try gpa.alloc(u32, grains.len);
        errdefer gpa.free(order);
        @memset(start, 0);
        var self: Buckets = .{ .side = side, .nx = nx, .ny = ny, .start = start, .order = order };
        for (grains) |g| start[self.of(g.x, g.y) + 1] += 1;
        for (1..start.len) |b| start[b] += start[b - 1];
        const fill = try gpa.alloc(u32, nx * ny);
        defer gpa.free(fill);
        @memcpy(fill, start[0 .. nx * ny]);
        // (in ascending order of grain within a bucket, as the queries' ties assume)
        for (grains, 0..) |g, i| {
            const b = self.of(g.x, g.y);
            order[fill[b]] = @intCast(i);
            fill[b] += 1;
        }
        return self;
    }

    fn deinit(self: *Buckets, gpa: Allocator) void {
        gpa.free(self.start);
        gpa.free(self.order);
    }

    fn cell(self: Buckets, v: f64, n: usize) usize {
        const k: i64 = @intFromFloat(@floor(v / self.side));
        return @intCast(std.math.clamp(k, 0, @as(i64, @intCast(n)) - 1));
    }

    fn of(self: Buckets, x: f64, y: f64) usize {
        return self.cell(y, self.ny) * self.nx + self.cell(x, self.nx);
    }

    const Near = struct { best: u32, d1: f64, d2: f64 };

    /// The nearest grain to (x, y), the lowest-numbered of those equally near (as a search
    /// of every grain in order would find), with its squared distance and the next nearest's.
    fn nearest(self: Buckets, grains: []const Grain, x: f64, y: f64) Near {
        const bx = self.cell(x, self.nx);
        const by = self.cell(y, self.ny);
        var out: Near = .{ .best = 0, .d1 = std.math.inf(f64), .d2 = std.math.inf(f64) };
        var r: usize = 0;
        while (true) : (r += 1) {
            const x0 = if (bx >= r) bx - r else 0;
            const y0 = if (by >= r) by - r else 0;
            const x1 = @min(bx + r, self.nx - 1);
            const y1 = @min(by + r, self.ny - 1);
            for (y0..y1 + 1) |yy| for (x0..x1 + 1) |xx| {
                // the ring's buckets only (Chebyshev distance r)
                const ring = @max(if (xx > bx) xx - bx else bx - xx, if (yy > by) yy - by else by - yy);
                if (ring != r) continue;
                const b = yy * self.nx + xx;
                for (self.order[self.start[b]..self.start[b + 1]]) |gi| {
                    const g = grains[gi];
                    const d = (g.x - x) * (g.x - x) + (g.y - y) * (g.y - y);
                    if (d < out.d1 or (d == out.d1 and gi < out.best)) {
                        out.d2 = out.d1;
                        out.d1 = d;
                        out.best = gi;
                    } else if (d < out.d2) {
                        out.d2 = d;
                    }
                }
            };
            // every bucket further out lies at least r bucket sides away
            const reach = @as(f64, @floatFromInt(r)) * self.side;
            if (out.d2 <= reach * reach) return out;
            if (x0 == 0 and y0 == 0 and x1 == self.nx - 1 and y1 == self.ny - 1) return out;
        }
    }
};

/// Points spread evenly over the unit disc (Vogel's spiral): a spot's samples.
const SPOT_POINTS = 32;

fn spotPoint(i: usize) [2]f64 {
    const golden = std.math.pi * (3.0 - @sqrt(5.0));
    const r = @sqrt((@as(f64, @floatFromInt(i)) + 0.5) / SPOT_POINTS);
    const t = @as(f64, @floatFromInt(i)) * golden;
    return .{ r * @cos(t), r * @sin(t) };
}

/// Draw the microstructure (settings toy_*) for `n_ph` phases, and write its answer: per cell
/// the orientation (w, x, y, z), the phase (−1: blank) and the grain.
pub fn structure(gpa: Allocator, s: Settings, n_ph: usize, quats: []f32, phase: []i32, grain: []i32) !Structure {
    const n: usize = @as(usize, s.toy_rows) * s.toy_cols;
    var prng = std.Random.DefaultPrng.init(s.toy_seed);
    const r = prng.random();
    const grains = try gpa.alloc(Grain, @min(@as(usize, s.toy_grains), n));
    defer gpa.free(grains);
    for (grains) |*gr| {
        gr.x = r.float(f64) * @as(f64, @floatFromInt(s.toy_cols));
        gr.y = r.float(f64) * @as(f64, @floatFromInt(s.toy_rows));
        // four normal numbers, normalized: uniform over the rotations
        gr.q = rot.qstd(.{ r.floatNorm(f64), r.floatNorm(f64), r.floatNorm(f64), r.floatNorm(f64) });
        gr.phase = @intCast(r.uintLessThan(usize, n_ph));
    }
    var buckets = try Buckets.init(gpa, grains, s.toy_rows, s.toy_cols);
    defer buckets.deinit(gpa);

    const first = try gpa.alloc(u32, n + 1);
    errdefer gpa.free(first);
    var parts: std.ArrayList(Part) = .empty;
    errdefer parts.deinit(gpa);
    const bright = try gpa.alloc(f32, n);
    errdefer gpa.free(bright);
    var layers: u32 = 0;

    // (a rotation vector of three equal normal components has their root-sum-square for its angle)
    const spread = std.math.degreesToRadians(s.toy_spread_deg) / @sqrt(3.0);
    const radius = 0.5 * s.toy_spot;
    var counts: [SPOT_POINTS]struct { g: u32, k: u32 } = undefined;
    for (0..s.toy_rows) |row| for (0..s.toy_cols) |col| {
        const x = @as(f64, @floatFromInt(col)) + 0.5;
        const y = @as(f64, @floatFromInt(row)) + 0.5;
        const near = buckets.nearest(grains, x, y);
        const at = row * s.toy_cols + col;
        var turn: rot.Quat = .{ 1, 0, 0, 0 };
        if (spread > 0) turn = rot.so3Exp(.{ spread * r.floatNorm(f64), spread * r.floatNorm(f64), spread * r.floatNorm(f64) });
        const own = rot.qstd(rot.qmul(turn, grains[near.best].q));
        quats[4 * at ..][0..4].* = .{ @floatCast(own[0]), @floatCast(own[1]), @floatCast(own[2]), @floatCast(own[3]) };
        grain[at] = @intCast(near.best);
        const blank = s.toy_blank > 0 and r.float(f64) < s.toy_blank;
        phase[at] = if (blank) -1 else grains[near.best].phase;
        first[at] = @intCast(parts.items.len);
        if (blank) continue;
        // the spot lies within the grain when the next grain's point is further than the
        // nearest one's by more than its diameter
        const inside = radius == 0 or @sqrt(near.d2) - @sqrt(near.d1) > 2 * radius;
        if (inside) {
            try parts.append(gpa, .{ .q = quats[4 * at ..][0..4].*, .phase = @intCast(phase[at]), .share = 1 });
            layers = @max(layers, 1);
            continue;
        }
        var kinds: usize = 0;
        for (0..SPOT_POINTS) |i| {
            const o = spotPoint(i);
            const g = buckets.nearest(grains, x + radius * o[0], y + radius * o[1]).best;
            var j: usize = 0;
            while (j < kinds and counts[j].g != g) j += 1;
            if (j == kinds) {
                counts[j] = .{ .g = g, .k = 0 };
                kinds += 1;
            }
            counts[j].k += 1;
        }
        // the largest share first (the cell's own grain on a tie)
        std.mem.sort(@TypeOf(counts[0]), counts[0..kinds], near.best, struct {
            fn before(mine: u32, a: @TypeOf(counts[0]), b: @TypeOf(counts[0])) bool {
                if (a.k != b.k) return a.k > b.k;
                if ((a.g == mine) != (b.g == mine)) return a.g == mine;
                return a.g < b.g;
            }
        }.before);
        for (counts[0..kinds]) |ck| {
            // another grain's crystal under the cell's own small rotation
            const q = if (ck.g == near.best) own else rot.qstd(rot.qmul(turn, grains[ck.g].q));
            try parts.append(gpa, .{
                .q = .{ @floatCast(q[0]), @floatCast(q[1]), @floatCast(q[2]), @floatCast(q[3]) },
                .phase = @intCast(grains[ck.g].phase),
                .share = @as(f32, @floatFromInt(ck.k)) / SPOT_POINTS,
            });
        }
        layers = @max(layers, @as(u32, @intCast(kinds)));
    };
    first[n] = @intCast(parts.items.len);

    // brightness from a stream of its own, so the rest of the microstructure stays as it was
    @memset(bright, 1);
    if (s.toy_brightness_spread > 0) {
        var bp = std.Random.DefaultPrng.init(@as(u64, s.toy_seed) ^ 0xB5AD4ECEDA1CE2A9);
        const br = bp.random();
        const sg = s.toy_brightness_spread;
        // lognormal of mean 1
        for (bright) |*b| b.* = @floatCast(@exp(sg * br.floatNorm(f64) - 0.5 * sg * sg));
    }
    return .{ .first = first, .parts = try parts.toOwnedSlice(gpa), .bright = bright, .layers = layers };
}

/// The detector's uniform (toy.wgsl ToyP).
pub const P = extern struct {
    n: u32 = 0,
    px: u32 = 0,
    w: u32 = 0,
    grid_x: u32 = 1,
    c0: u32 = 0,
    seed: u32 = 0,
    bits: u32 = 0,
    flags: u32 = 0,
    a: [4]f32 = @splat(0),
    b: [4]f32 = @splat(0),
};

/// The detector's kernels and their buffers. Calls record work; the caller reads.
pub const Toy = struct {
    g: *Gpu,
    stats: Buf = .{},
    desc: Buf = .{},
    cellv: Buf = .{},
    back: Buf = .{},
    mixed: Buf = .{},
    elec: Buf = .{},
    tmp: Buf = .{},
    out: Buf = .{},

    pub fn init(g: *Gpu) Toy {
        return .{ .g = g };
    }

    pub fn deinit(self: *Toy) void {
        inline for (.{ "stats", "desc", "cellv", "back", "mixed", "elec", "tmp", "out" }) |f| self.g.release(&@field(self, f));
    }

    fn run(self: *Toy, comptime entry: []const u8, p0: P, groups: u64, binds: []const Bind) void {
        var p = p0;
        const f = Gpu.flat(@intCast(@max(groups, 1)));
        p.grid_x = f[0];
        var all: [7]Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(&p));
        @memcpy(all[1..][0..binds.len], binds);
        const pipe = self.g.pipeline("toy/" ++ entry, shaders.toy, entry) catch gpu_mod.NO_PIPE;
        self.g.dispatch(pipe, f[0], f[1], 1, all[0 .. binds.len + 1]);
    }

    /// Room for a chunk of `cells` patterns of `px` pixels.
    pub fn reserve(self: *Toy, cells: u64, px: u64, bpp: u64) void {
        self.g.ensure(&self.mixed, cells * px * 4);
        self.g.ensure(&self.elec, cells * px * 4);
        self.g.ensure(&self.cellv, cells * 8);
        self.g.ensure(&self.out, std.mem.alignForward(u64, cells * px * bpp, 4));
    }

    pub fn setBackground(self: *Toy, back: []const f32) void {
        self.g.ensure(&self.back, back.len * 4);
        self.g.writeSlice(self.back, 0, f32, back);
    }

    /// Record: the darkest pixel and the sum of each of the `n` patterns in `sims`, into
    /// `stats` (2 floats each).
    pub fn measure(self: *Toy, sims: Buf, n: u32, px: u32) void {
        self.g.ensure(&self.stats, @as(u64, n) * 8);
        self.run("stats", .{ .n = n, .px = px }, n, &.{ sims.at(1), self.stats.at(2) });
    }

    /// Record: `mixed[cell[i]] += share[i] × sims[i]` for the n patterns in `sims` (no two of
    /// them for one cell).
    pub fn mix(self: *Toy, sims: Buf, desc: []const u32, n: u32, px: u32) void {
        self.g.ensure(&self.desc, desc.len * 4);
        self.g.writeSlice(self.desc, 0, u32, desc);
        self.run("mix", .{ .n = n, .px = px }, (@as(u64, n) * px + 255) / 256, &.{ sims.at(1), self.mixed.at(2), self.desc.at(3) });
    }

    pub const Camera = struct {
        counts: f32,
        contrast: f32,
        /// the normalization of the simulated patterns: 1 / (mean − darkest), the darkest
        norm_gain: f32,
        low: f32,
        gain: f32,
        bias: f32,
        read_noise: f32,
        row_noise: f32,
        psf: f32,
        bits: u32,
        seed: u32,
    };

    /// Record: the chunk of `k` cells from map cell `c0` on (their mixed patterns in `mixed`,
    /// their crystal shares and brightness in `cellv`, as given) as the camera records them,
    /// into `out`.
    pub fn record(self: *Toy, cam: Camera, cellv: []const [2]f32, c0: u32, k: u32, h: u32, w: u32) void {
        const px = h * w;
        const total = @as(u64, k) * px;
        self.g.writeSlice(self.cellv, 0, [2]f32, cellv);
        var p: P = .{ .n = k, .px = px, .w = w, .c0 = c0, .seed = cam.seed };
        p.a = .{ cam.counts, cam.contrast, cam.norm_gain, cam.low };
        p.flags = if (cam.counts > 0) 0 else 1;
        self.run("count", p, (total + 255) / 256, &.{ self.mixed.at(1), self.elec.at(2), self.cellv.at(4), self.back.at(5) });
        if (cam.psf > 0) {
            self.g.ensure(&self.tmp, total * 4);
            var pb: P = .{ .n = k, .px = px, .w = w };
            pb.b = .{ cam.psf, @min(@ceil(3 * cam.psf), 32), 0, 0 };
            pb.bits = 0;
            self.run("blur", pb, (total + 255) / 256, &.{ self.elec.at(1), self.tmp.at(2) });
            pb.bits = 1;
            self.run("blur", pb, (total + 255) / 256, &.{ self.tmp.at(1), self.elec.at(2) });
        }
        var pc: P = .{ .n = k, .px = px, .w = w, .c0 = c0, .seed = cam.seed, .bits = cam.bits };
        pc.b = .{ cam.gain, cam.bias, cam.read_noise, cam.row_noise };
        const per: u64 = if (cam.bits == 0) 1 else if (cam.bits <= 8) 4 else 2;
        self.run("camera", pc, ((total + per - 1) / per + 255) / 256, &.{ self.elec.at(1), self.out.at(6) });
    }
};
