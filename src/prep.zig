//! Pattern preprocessing on the GPU (shaders/prep.wgsl): patterns in (as stored, or already
//! reduced on the host), filtered patterns out, zero-mean and unit-norm under the mask. The
//! filters run in a fixed order: static background, dynamic background, CLAHE, band pass, then
//! the mask and the normalization, all in one kernel, a workgroup an image (prep_all). CLAHE
//! alone also filters a master pattern's two hemisphere images; a master's other filters act on
//! the sphere (`sphereBlur`, `symmetrize`).
const std = @import("std");
const gpu_mod = @import("gpu/gpu.zig");
const shaders = @import("shaders");
const settings_mod = @import("settings.zig");

const Gpu = gpu_mod.Gpu;
const Buf = gpu_mod.Buf;
const Background = settings_mod.Background;

/// One Gaussian blur (prep.wgsl Blur): direct (bin 0) or from sums over boxes of `bin` pixels.
const BlurP = extern struct {
    radius: u32 = 0,
    bin: u32 = 0,
    cpad: u32 = 0,
    pad0: u32 = 0,
    k: [4]f32 = @splat(0),
};

const P = extern struct {
    n: u32 = 0,
    h: u32 = 0,
    w: u32 = 0,
    grid_x: u32 = 1,
    pixel: u32 = 3,
    flags: u32 = 0,
    tiles: u32 = 1,
    bins: u32 = 2,
    pad_h: u32 = 0,
    pad_w: u32 = 0,
    tile_h: u32 = 1,
    tile_w: u32 = 1,
    stride: u32 = 0,
    at_fine: u32 = 0,
    at_a: u32 = 0,
    at_b: u32 = 0,
    first: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
    pad3: u32 = 0,
    ans: [4]f32 = @splat(0),
    clip: [4]f32 = @splat(0),
    mask: [4]f32 = @splat(0),
    blur: [3]BlurP = @splat(.{}),
};

// prep_all's stages (prep.wgsl F_)
const F_STATIC: u32 = 1;
const F_DYNAMIC: u32 = 2;
const F_DIVIDE: u32 = 4;
const F_CLAHE: u32 = 8;
const F_BANDPASS: u32 = 16;
const F_FINE: u32 = 32;
const F_WEIGHTS: u32 = 64;
const F_NORMALIZE: u32 = 128;

/// The most scratch one dispatch of prep_all takes; a batch that needs more goes in several.
const SCRATCH_BYTES: u64 = 64 << 20;

/// A blur of deviation `sigma` pixels on images of h × w, and the scratch floats its two grids
/// take. A wide one (sigma of 12 pixels or more) is computed from sums over boxes of sigma / 6
/// pixels (prep.wgsl says how, and how close it comes).
fn blurOf(sigma: f64, h: u32, w: u32) struct { p: BlurP, a: u64, b: u64 } {
    const s: u32 = @intFromFloat(@floor(sigma / 6));
    if (s < 2) return .{
        .p = .{ .radius = @intFromFloat(@max(1.0, @ceil(3 * sigma))), .k = .{ @floatCast(1.0 / (2 * sigma * sigma)), 0, 0, 0 } },
        .a = @as(u64, h) * w,
        .b = 0,
    };
    // the variances add: the box's, the coarse blur's and the spread's (deviation s)
    const sf: f64 = @floatFromInt(s);
    const coarse_sigma = @sqrt(sigma * sigma - sf * sf - (sf * sf - 1) / 12);
    const cpad: u32 = 3;
    const hs: u64 = (h + s - 1) / s;
    const ws: u64 = (w + s - 1) / s;
    const hp = hs + 2 * cpad;
    const wp = ws + 2 * cpad;
    return .{
        .p = .{
            .radius = @intFromFloat(@ceil(4 * coarse_sigma)),
            .bin = s,
            .cpad = cpad,
            .k = .{ @floatCast(1.0 / (2 * coarse_sigma * coarse_sigma)), @floatCast(1.0 / (2 * sf * sf)), 0, 0 },
        },
        // (sums and counts side by side)
        .a = 2 * @max(hs * ws, hp * wp),
        .b = 2 * @max(hs * wp, hp * w),
    };
}

pub const Options = struct {
    /// the static background at the images' size, subtracted (null: none)
    static: ?Buf = null,
    dynamic: Background = .none,
    /// sigma of the dynamic background's blur, pixels
    dynamic_sigma: f64 = 0,
    clahe: bool = false,
    clahe_grid: u32 = 4,
    clahe_bins: u32 = 64,
    clahe_clip: f64 = 40,
    bandpass: bool = false,
    /// sigmas in pixels of these images
    bp_fine: f64 = 0,
    bp_coarse: f64 = 0,
    /// mask centre (row, col) and squared radius in pixels (≤ 0: none)
    mask: [3]f32 = .{ 0, 0, 0 },
    /// finish with zero mean and unit norm under the mask (off: the filtered values as they are)
    normalize: bool = true,
    /// the generalized Anscombe transform's a and b at these images' size, applied as they are
    /// unpacked (noise.zig; null: none)
    anscombe: ?[2]f32 = null,
    /// each pixel's weight at the images' size, the last of the filters (Engine.noiseWeights;
    /// null: none)
    weights: ?Buf = null,
};

pub const Prep = struct {
    g: *Gpu,
    /// the master filters' scratch
    tmp: Buf = .{},
    /// prep_all's scratch (each image's grids, CLAHE tables, fine image) and CLAHE histograms
    scratch: Buf = .{},
    hist: Buf = .{},
    /// bound where an input is absent
    dummy: Buf = .{},

    pub fn init(g: *Gpu) Prep {
        return .{ .g = g };
    }

    pub fn deinit(self: *Prep) void {
        self.g.release(&self.tmp);
        self.g.release(&self.scratch);
        self.g.release(&self.hist);
        self.g.release(&self.dummy);
    }

    fn pipe(self: *Prep, comptime entry: []const u8) u32 {
        return self.g.pipeline("prep/" ++ entry, shaders.prep, entry) catch gpu_mod.NO_PIPE;
    }

    /// One invocation a pixel of the batch.
    fn perPixel(self: *Prep, comptime entry: []const u8, p0: P, binds: []const gpu_mod.Bind) void {
        var p = p0;
        const f = Gpu.flat(@intCast((@as(u64, p.n) * p.h * p.w + 255) / 256));
        p.grid_x = f[0];
        var all: [8]gpu_mod.Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(&p));
        @memcpy(all[1..][0..binds.len], binds);
        self.g.dispatch(self.pipe(entry), f[0], f[1], 1, all[0 .. binds.len + 1]);
    }

    /// Record the filter chain on the n images of h × w in `img`, in place: unpacked from `raw`
    /// first (pixel: 0 u8, 1 u16, 2 f32) when it is given. One workgroup takes an image through
    /// every stage (prep.wgsl prep_all).
    fn chain(self: *Prep, raw: ?Buf, pixel: u32, img: Buf, n: u32, h: u32, w: u32, o: Options) void {
        const g = self.g;
        var p: P = .{ .h = h, .w = w, .pixel = if (raw != null) pixel else 3, .mask = .{ o.mask[0], o.mask[1], o.mask[2], 0 } };
        if (raw != null) if (o.anscombe) |ab| {
            p.ans = .{ 1, ab[0], ab[1], 0 };
        };
        // scratch floats an image: the band pass's fine image, then two grids (a, b) the blurs
        // and CLAHE's tables (in a) take in turn
        var fine: u64 = 0;
        var a: u64 = 0;
        var b: u64 = 0;
        if (o.static != null) p.flags |= F_STATIC;
        if (o.dynamic != .none and o.dynamic_sigma > 0) {
            const bl = blurOf(o.dynamic_sigma, h, w);
            p.blur[0] = bl.p;
            a = @max(a, bl.a);
            b = @max(b, bl.b);
            p.flags |= F_DYNAMIC | (if (o.dynamic == .divide) F_DIVIDE else 0);
        }
        var cells: u64 = 0;
        if (o.clahe) {
            p.tiles = o.clahe_grid;
            p.bins = o.clahe_bins;
            p.clip[0] = @floatCast(o.clahe_clip);
            p.pad_h = (p.tiles - h % p.tiles) % p.tiles;
            p.pad_w = (p.tiles - w % p.tiles) % p.tiles;
            p.tile_h = @max(1, (h + p.pad_h) / p.tiles);
            p.tile_w = @max(1, (w + p.pad_w) / p.tiles);
            cells = @as(u64, p.tiles) * p.tiles * p.bins;
            a = @max(a, cells);
            p.flags |= F_CLAHE;
        }
        if (o.bandpass and o.bp_coarse > 0) {
            if (o.bp_fine > 0.05) {
                const bl = blurOf(o.bp_fine, h, w);
                p.blur[1] = bl.p;
                a = @max(a, bl.a);
                b = @max(b, bl.b);
                fine = @as(u64, h) * w;
                p.flags |= F_FINE;
            }
            const bl = blurOf(o.bp_coarse, h, w);
            p.blur[2] = bl.p;
            a = @max(a, bl.a);
            b = @max(b, bl.b);
            p.flags |= F_BANDPASS;
        }
        if (o.weights != null) p.flags |= F_WEIGHTS;
        if (o.normalize) p.flags |= F_NORMALIZE;
        if (p.pixel == 3 and p.flags == 0) return;
        p.at_fine = 0;
        p.at_a = @intCast(fine);
        p.at_b = @intCast(fine + a);
        p.stride = @intCast(fine + a + b);
        const per: u64 = @max(@as(u64, p.stride) * 4, 1);
        const chunk: u32 = @intCast(@max(1, @min(n, SCRATCH_BYTES / per)));
        g.ensure(&self.scratch, @as(u64, chunk) * p.stride * 4);
        // (in workgroup memory when they fit, 1024 levels: prep.wgsl HIST_MAX)
        g.ensure(&self.hist, if (cells > 1024) @as(u64, chunk) * cells * 4 else 16);
        g.ensure(&self.dummy, 16);
        const d = self.dummy;
        var first: u32 = 0;
        while (first < n) : (first += chunk) {
            var pc = p;
            pc.first = first;
            pc.n = @min(chunk, n - first);
            const f = Gpu.flat(pc.n);
            pc.grid_x = f[0];
            g.dispatch(self.pipe("prep_all"), f[0], f[1], 1, &.{
                g.uniform(0, std.mem.asBytes(&pc)),
                (raw orelse d).at(1),
                img.at(2),
                (o.static orelse d).at(3),
                (o.weights orelse d).at(4),
                self.hist.at(5),
                self.scratch.at(6),
            });
        }
    }

    /// Record the filter chain on the n images of h × w in `img` (in place).
    pub fn filter(self: *Prep, img: Buf, n: u32, h: u32, w: u32, o: Options) void {
        self.chain(null, 0, img, n, h, w, o);
    }

    fn msPipe(self: *Prep, comptime entry: []const u8) u32 {
        return self.g.pipeline("mastersph/" ++ entry, shaders.mastersph, entry) catch gpu_mod.NO_PIPE;
    }

    const MsP = extern struct { side: u32, grid_x: u32, radius: u32, n_ops: u32, k: [4]f32 };

    /// Record: Gaussian smoothing on the sphere of the master in `img` ([north | south], side ×
    /// side each) by `sigma` sheet pixels at the pole, in place. Passes of doubling width, each
    /// sampling the last one's output on a lattice fine enough for it.
    pub fn sphereBlur(self: *Prep, img: Buf, side: u32, sigma: f64) void {
        const g = self.g;
        if (!(sigma > 0.05)) return;
        const bytes: u64 = 2 * @as(u64, side) * side * 4;
        g.ensure(&self.tmp, bytes);
        const px_rad = @sqrt(2.0 * std.math.pi) / @as(f64, @floatFromInt(side));
        const f = Gpu.flat(@intCast((bytes / 4 + 255) / 256));
        var left = sigma * sigma;
        var s: f64 = @min(sigma, 2.0);
        var src = img;
        var dst = self.tmp;
        while (left > 1e-6) {
            if (s * s > left or left - s * s < 0.02 * left) s = @sqrt(left);
            left -= s * s;
            // lattice step 0.6 σ, out to ±2.4 σ
            const sr = s * px_rad;
            const p: MsP = .{ .side = side, .grid_x = f[0], .radius = 4, .n_ops = 0, .k = .{ @floatCast(0.6 * sr), @floatCast(1.0 / (2 * sr * sr)), 0, 0 } };
            g.dispatch(self.msPipe("sphere_blur"), f[0], f[1], 1, &.{ g.uniform(0, std.mem.asBytes(&p)), src.at(1), dst.at(2) });
            std.mem.swap(Buf, &src, &dst);
            s *= 2;
        }
        if (src.id != img.id) g.copy(src, 0, img, 0, bytes);
    }

    /// Record: replace the master in `img` by its mean over the point-group operators in `ops`
    /// (three vec4 rows each), in place.
    pub fn symmetrize(self: *Prep, img: Buf, side: u32, ops: Buf, n_ops: u32) void {
        const g = self.g;
        const bytes: u64 = 2 * @as(u64, side) * side * 4;
        g.ensure(&self.tmp, bytes);
        const f = Gpu.flat(@intCast((bytes / 4 + 255) / 256));
        const p: MsP = .{ .side = side, .grid_x = f[0], .radius = 0, .n_ops = n_ops, .k = @splat(0) };
        g.dispatch(self.msPipe("symmetrize"), f[0], f[1], 1, &.{ g.uniform(0, std.mem.asBytes(&p)), img.at(1), self.tmp.at(2), ops.at(3) });
        g.copy(self.tmp, 0, img, 0, bytes);
    }

    /// Record: the gradient on the sphere of the master in `img` at every sheet pixel, into
    /// `out` (a vec4 per pixel, grown to hold them).
    pub fn gradient(self: *Prep, img: Buf, side: u32, out: *Buf) void {
        const g = self.g;
        const n: u64 = 2 * @as(u64, side) * side;
        g.ensure(out, n * 16);
        const f = Gpu.flat(@intCast((n + 255) / 256));
        const p: MsP = .{ .side = side, .grid_x = f[0], .radius = 0, .n_ops = 0, .k = .{ @floatCast(@sqrt(2.0 * std.math.pi) / @as(f64, @floatFromInt(side))), 0, 0, 0 } };
        g.dispatch(self.msPipe("gradient"), f[0], f[1], 1, &.{ g.uniform(0, std.mem.asBytes(&p)), img.at(1), out.at(4) });
    }

    /// Record: unpack the n patterns of h × w in `raw` (pixel: 0 u8, 1 u16, 2 f32) into `dst`,
    /// through the generalized Anscombe transform of (a, b) when `anscombe` is given.
    pub fn load(self: *Prep, raw: Buf, n: u32, h: u32, w: u32, pixel: u32, anscombe: ?[2]f32, dst: Buf) void {
        var p: P = .{ .n = n, .h = h, .w = w, .pixel = pixel };
        if (anscombe) |ab| p.ans = .{ 1, ab[0], ab[1], 0 };
        self.perPixel("load", p, &.{ raw.at(1), dst.at(2) });
    }

    /// Record: unpack the patterns as `load` does, then the filter chain on them.
    pub fn run(self: *Prep, raw: Buf, n: u32, h: u32, w: u32, pixel: u32, o: Options, dst: Buf) void {
        self.chain(raw, pixel, dst, n, h, w, o);
    }
};
