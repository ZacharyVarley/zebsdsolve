//! The results with the patterns, as a kikuchipy h5ebsd file: the h5ebsd format of Jackson et
//! al. (2014) in kikuchipy's own layout, written as its KikuchipyH5EBSDWriter writes it, so
//! that kikuchipy.load reads it as an EBSD signal with its crystal map, its detector and its
//! static background. Nothing of this engine's own is added: kikuchipy takes every group at the
//! top for a scan, and every value it reads is written as it writes it.
//!
//!   /manufacturer "kikuchipy", /version: the kikuchipy release whose layout this is (kikuchipy
//!       reads the version: below 0.12 it takes the azimuthal angle to have the old sign)
//!   /Scan 1/EBSD/Data/patterns: every map cell's pattern as the scan stores it, (cells, rows,
//!       columns), row-major over the map
//!   /Scan 1/EBSD/CrystalMap: an orix crystal map, as orix's crystalmap2dict has it: Bunge
//!       angles (radians) in kikuchipy's frame, which is the engine's; the phase of each cell
//!       (−1 where none was indexed: orix's "not_indexed"); each phase's name, space group,
//!       point group (orix's names), default colour and lattice (with orix's baserot: its
//!       crystal axes X ∥ a, Z ∥ c* on diffpy's standard base); the cells' coordinates; and
//!       as properties the NCC under kikuchipy's name for it, "scores", then "nmi" and "z"
//!   /Scan 1/EBSD/Header: the detector as kikuchipy's EBSDDetector reads it: each pattern's
//!       pattern centre (Bruker's convention, kikuchipy's), the sample tilt, the detector's
//!       tilt, azimuthal and twist angles (in kikuchipy's composition of them, found from the
//!       engine's detector pose), the pixel size, binning 1 (the patterns are as stored), the
//!       map's and the patterns' shapes, the steps; the static background the file stores, in
//!       the patterns' type, or −1 for none
//!   /Scan 1/SEM/Header: the beam energy where the scan gives it; else kikuchipy's defaults
//! Scalars are arrays of one; integers int64 and floats float64 (as numpy gives Python's);
//! strings fixed-length ASCII, a null longer than their text; booleans h5py's enumeration.
//! A scan with no step size (0) is written as kikuchipy writes an uncalibrated one: steps of 1
//! and the crystal map's unit "px".
//!
//! The patterns are not held. `head` is the file but for them, their place at its end; the
//! caller appends them in pieces (`patterns`), as they are read.
const std = @import("std");
const engine = @import("engine.zig");
const rot = @import("rot.zig");
const sym = @import("sym.zig");
const W = @import("io/hdf5_write.zig");
const convention = @import("convention.zig");
const Geometry = @import("geometry.zig").Geometry;

const Engine = engine.Engine;
const Allocator = std.mem.Allocator;

/// The kikuchipy release whose layout this is, and the orix release whose crystal map it holds
/// (the ones it was checked against: kikuchipy.load reads it, orix makes the same crystal map).
pub const kikuchipy_version = "0.13.0";
pub const orix_version = "0.14.3";

/// orix's colours for phases in the order they are listed (matplotlib's tab10), and its
/// not-indexed phase's.
const colours = [_][]const u8{ "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan" };

/// The bytes of one stored pattern.
pub fn patternBytes(e: *const Engine) !u64 {
    const i = try e.info();
    const px: u64 = switch (i.pixel) {
        .u8 => 1,
        .u16 => 2,
        .f32 => 4,
    };
    return @as(u64, i.pat_h) * i.pat_w * px;
}

/// Patterns [first, first + count) of the map as the scan stores them, into `out`
/// (count · patternBytes), little-endian.
pub fn patterns(e: *Engine, first: u64, count: u64, out: []u8) !void {
    const i = try e.info();
    const pb = try patternBytes(e);
    if (first + count > @as(u64, i.rows) * i.cols) return error.OutOfRange;
    if (out.len != count * pb) return error.BadLength;
    switch (e.source) {
        .file => |s| try s.read(first, count, out),
        .memory => |m| @memcpy(out, m.data[@intCast(first * pb)..][0..out.len]),
        .none => return error.NoScan,
    }
}

const Out = struct {
    f: *W.File,

    fn int(self: Out, g: *W.Node, name: []const u8, v: i64) !void {
        _ = try self.f.dataset(g, name, .{ .dtype = W.Type.i64_, .dims = &.{1}, .bytes = std.mem.asBytes(&v) });
    }

    fn num(self: Out, g: *W.Node, name: []const u8, v: f64) !void {
        _ = try self.f.dataset(g, name, .{ .dtype = W.Type.f64_, .dims = &.{1}, .bytes = std.mem.asBytes(&v) });
    }

    /// A string as numpy's "S<len + 1>", in an array of one.
    fn str(self: Out, g: *W.Node, name: []const u8, s: []const u8) !void {
        const a = self.f.arena.allocator();
        const b = try a.alloc(u8, s.len + 1);
        @memcpy(b[0..s.len], s);
        b[s.len] = 0;
        _ = try self.f.dataset(g, name, .{ .dtype = W.Type.ascii(s.len + 1), .dims = &.{1}, .bytes = b });
    }

    fn arr(self: Out, g: *W.Node, name: []const u8, comptime T: type, dims: []const u64, v: []const T) !void {
        const t = switch (T) {
            f64 => W.Type.f64_,
            f32 => W.Type.f32_,
            i64 => W.Type.i64_,
            else => @compileError("type"),
        };
        _ = try self.f.dataset(g, name, .{ .dtype = t, .dims = dims, .bytes = std.mem.sliceAsBytes(v) });
    }

    /// A phase as orix's phase2dict has it.
    fn phase(self: Out, phases: *W.Node, id: i64, name: []const u8, space_group: u32, point_group: u32, colour: []const u8, lattice: ?[6]f64) !void {
        var buf: [24]u8 = undefined;
        const g = try self.f.group(phases, try std.fmt.bufPrint(&buf, "{d}", .{id}));
        try self.str(g, "name", name);
        if (space_group >= 1 and space_group <= 230) try self.int(g, "space_group", space_group) else try self.str(g, "space_group", "None");
        if (point_group >= 1 and point_group <= sym.point_group_names.len) try self.str(g, "point_group", sym.point_group_names[point_group - 1]) else try self.str(g, "point_group", "None");
        try self.str(g, "color", colour);
        const st = try self.f.group(g, "structure");
        const lat = try self.f.group(st, "lattice");
        // (no cell known: diffpy's default, as orix writes a phase without a structure)
        const cell: [6]f64 = if (lattice) |l| (if (validCell(l)) l else .{ 1, 1, 1, 90, 90, 90 }) else .{ 1, 1, 1, 90, 90, 90 };
        try self.arr(lat, "abcABG", f64, &.{6}, &cell);
        const br = baserot(cell);
        try self.arr(lat, "baserot", f64, &.{ 3, 3 }, &br);
        _ = try self.f.group(st, "atoms");
    }
};

fn validCell(l: [6]f64) bool {
    for (l) |v| if (!(v > 0) or !std.math.isFinite(v)) return false;
    return true;
}

/// diffpy's baserot for orix's crystal axes: base = stdbase · baserot, where stdbase is
/// diffpy's standard Cartesian lattice (c along z, b in the y–z plane) and base orix's (a along
/// x, c* along z). Row-major. (Checked against orix on cubic, hexagonal, trigonal, monoclinic
/// and triclinic cells to 1e-13.)
fn baserot(l: [6]f64) [9]f64 {
    const d = std.math.degreesToRadians;
    const a = l[0];
    const b = l[1];
    const c = l[2];
    const ca = @cos(d(l[3]));
    const cb = @cos(d(l[4]));
    const cg = @cos(d(l[5]));
    const sa = @sin(d(l[3]));
    const sb = @sin(d(l[4]));
    const sg = @sin(d(l[5]));
    const v = @sqrt(@max(0, 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg));
    const ar = sa / (a * v);
    const cgr = (ca * cb - cg) / (sa * sb);
    const sgr = @sqrt(@max(0, 1 - cgr * cgr));
    const stdbase: [9]f64 = .{ 1 / ar, -cgr / sgr / ar, cb * a, 0, b * sa, b * ca, 0, 0, c };
    const cy = (ca - cb * cg) / sg;
    const base: [9]f64 = .{ a, 0, 0, b * cg, b * sg, 0, c * cb, c * cy, c * @sqrt(@max(0, 1 - cb * cb - cy * cy)) };
    return rot.matMul(inverse(stdbase), base);
}

fn inverse(m: [9]f64) [9]f64 {
    const det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    const k = 1 / det;
    return .{
        (m[4] * m[8] - m[5] * m[7]) * k, (m[2] * m[7] - m[1] * m[8]) * k, (m[1] * m[5] - m[2] * m[4]) * k,
        (m[5] * m[6] - m[3] * m[8]) * k, (m[0] * m[8] - m[2] * m[6]) * k, (m[2] * m[3] - m[0] * m[5]) * k,
        (m[3] * m[7] - m[4] * m[6]) * k, (m[1] * m[6] - m[0] * m[7]) * k, (m[0] * m[4] - m[1] * m[3]) * k,
    };
}

/// kikuchipy's passive sample-to-detector matrix (its _sample_to_detector_matrix, 0.12 and
/// later): the detector's axes X_d, Y_d, Z_d as rows in the sample frame, starting along the
/// sample's y, z and x, each turned about X_d by −σ (the sample tilt) and then θ (the detector
/// tilt), about Y_d by −ω (azimuthal), about Z_d by −γ (twist); radians, row-major.
fn kikuchipyMatrix(sigma: f64, theta: f64, omega: f64, gamma: f64) [9]f64 {
    var b: [3][3]f64 = .{ .{ 0, 1, 0 }, .{ 0, 0, 1 }, .{ 1, 0, 0 } };
    const axes = [4]usize{ 0, 0, 1, 2 };
    const angles = [4]f64{ -sigma, theta, -omega, -gamma };
    for (axes, angles) |i, angle| {
        const n = @sqrt(b[i][0] * b[i][0] + b[i][1] * b[i][1] + b[i][2] * b[i][2]);
        const u: [3]f64 = .{ b[i][0] / n, b[i][1] / n, b[i][2] / n };
        const c = @cos(angle);
        const s = @sin(angle);
        for (0..3) |j| {
            const v = b[j];
            const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            const x: [3]f64 = .{ u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0] };
            for (0..3) |k| b[j][k] = v[k] * c + x[k] * s + u[k] * dot * (1 - c);
        }
    }
    return .{ b[0][0], b[0][1], b[0][2], b[1][0], b[1][1], b[1][2], b[2][0], b[2][1], b[2][2] };
}

/// kikuchipy's detector tilt, azimuthal and twist (degrees) for the engine's detector pose:
/// kikuchipy's axes are the engine's column direction, its row direction reversed and its
/// normal (at the nominal attitude the two agree with the tilt the detector tilt and the other
/// two 0), and the three angles are those whose kikuchipy matrix is the pose's, by Gauss–Newton
/// from the angles the rotation vector names.
pub fn detectorAngles(geo: *const Geometry) ![3]f64 {
    const R = geo.rotation();
    // the rows: X_d = column, Y_d = −row, Z_d = normal (R's columns)
    const target: [9]f64 = .{ R[1], R[4], R[7], -R[0], -R[3], -R[6], R[2], R[5], R[8] };
    const sigma = std.math.degreesToRadians(geo.sample_tilt_deg);
    var x: [3]f64 = .{ std.math.degreesToRadians(geo.detector_tilt_deg) + geo.rot[1], geo.rot[0], -geo.rot[2] };
    const resid = struct {
        fn of(s: f64, p: [3]f64, t: [9]f64) [9]f64 {
            const m = kikuchipyMatrix(s, p[0], p[1], p[2]);
            var r: [9]f64 = undefined;
            for (0..9) |k| r[k] = m[k] - t[k];
            return r;
        }
    }.of;
    for (0..30) |_| {
        const r = resid(sigma, x, target);
        var J: [9][3]f64 = undefined;
        for (0..3) |k| {
            var p = x;
            var q = x;
            p[k] += 1e-6;
            q[k] -= 1e-6;
            const rp = resid(sigma, p, target);
            const rq = resid(sigma, q, target);
            for (0..9) |i| J[i][k] = (rp[i] - rq[i]) / 2e-6;
        }
        // the normal equations JᵀJ dx = −Jᵀr
        var A: [9]f64 = @splat(0);
        var g: [3]f64 = @splat(0);
        for (0..9) |i| for (0..3) |a| {
            g[a] -= J[i][a] * r[i];
            for (0..3) |c| A[a * 3 + c] += J[i][a] * J[i][c];
        };
        const dx = rot.matVec(inverse(A), g);
        for (0..3) |k| x[k] += dx[k];
        if (@max(@abs(dx[0]), @abs(dx[1]), @abs(dx[2])) < 1e-13) break;
    }
    const r = resid(sigma, x, target);
    for (r) |v| if (!(@abs(v) < 1e-9)) return error.DetectorAngles;
    const deg = std.math.radiansToDegrees;
    return .{ deg(x[0]), deg(x[1]), deg(x[2]) };
}

/// The file but for the patterns, which go at its end (`patterns`, patternBytes each, every
/// map cell's in order). Caller frees.
pub fn head(e: *Engine) ![]u8 {
    const gpa = e.gpa;
    const i = try e.info();
    const n: u64 = @as(u64, i.rows) * i.cols;
    if (e.res.phase.len != n) return error.NoResults;
    var file = try W.File.init(gpa);
    defer file.deinit();
    const o: Out = .{ .f = &file };
    const a = file.arena.allocator();

    try o.str(file.root, "manufacturer", "kikuchipy");
    try o.str(file.root, "version", kikuchipy_version);
    const scan = try file.group(file.root, "Scan 1");
    const ebsd = try file.group(scan, "EBSD");

    // the patterns, at the end
    const ptype: W.Type = switch (i.pixel) {
        .u8 => W.Type.u8_,
        .u16 => W.Type.u16_,
        .f32 => W.Type.f32_,
    };
    const pdims = [_]u64{ n, i.pat_h, i.pat_w };
    _ = try file.deferred(try file.group(ebsd, "Data"), "patterns", ptype, &pdims);

    // the map's coordinates: in micrometres, or as an uncalibrated scan in pixels of the map
    const g = e.resultsGeometry();
    const signs = e.resultsSigns();
    const known = g.step_x_um > 0 and g.step_y_um > 0;
    const dx: f64 = if (known) g.step_x_um else 1;
    const dy: f64 = if (known) g.step_y_um else 1;

    // the crystal map
    {
        const cm = try file.group(ebsd, "CrystalMap");
        try o.str(cm, "manufacturer", "orix");
        try o.str(cm, "version", orix_version);
        const xm = try file.group(cm, "crystal_map");
        const data = try file.group(xm, "data");
        const nn: usize = @intCast(n);
        const e1 = try a.alloc(f64, nn);
        const e2 = try a.alloc(f64, nn);
        const e3 = try a.alloc(f64, nn);
        const xs = try a.alloc(f64, nn);
        const ys = try a.alloc(f64, nn);
        const ids = try a.alloc(i64, nn);
        const pid = try a.alloc(i64, nn);
        const inside = try a.alloc(u8, nn);
        const frame: convention.Frame = .{};
        var unindexed = false;
        for (0..nn) |k| {
            const r = k / i.cols;
            const c = k % i.cols;
            xs[k] = @as(f64, @floatFromInt(c)) * dx;
            ys[k] = @as(f64, @floatFromInt(r)) * dy;
            ids[k] = @intCast(k);
            inside[k] = 1;
            const ph = e.res.phase[k];
            pid[k] = ph;
            if (ph < 0) {
                unindexed = true;
                e1[k] = 0;
                e2[k] = 0;
                e3[k] = 0;
                continue;
            }
            const q = e.res.quat[4 * k ..][0..4];
            const cr = frame.crystalOf(e.phases.items[@intCast(ph)].master.lattice) orelse rot.quat_identity;
            const b = rot.toBunge(frame.toFrame(.{ q[0], q[1], q[2], q[3] }, cr));
            e1[k] = b[0];
            e2[k] = b[1];
            e3[k] = b[2];
        }
        const dims_n = [_]u64{n};
        const dims: []const u64 = &dims_n;
        try o.arr(data, "Phi", f64, dims, e2);
        try o.arr(data, "id", i64, dims, ids);
        _ = try file.dataset(data, "is_in_data", .{ .dtype = W.Type.bool_, .dims = dims, .bytes = inside });
        try o.arr(data, "phase_id", i64, dims, pid);
        try o.arr(data, "phi1", f64, dims, e1);
        try o.arr(data, "phi2", f64, dims, e3);
        try o.arr(data, "x", f64, dims, xs);
        try o.arr(data, "y", f64, dims, ys);
        try o.arr(data, "scores", f32, dims, e.res.ncc);
        try o.arr(data, "nmi", f32, dims, e.res.nmi);
        try o.arr(data, "z", f32, dims, e.res.z);
        const header = try file.group(xm, "header");
        try o.str(header, "grid_type", "square");
        // (orix writes the number of points for both)
        try o.int(header, "nx", @intCast(n));
        try o.int(header, "ny", @intCast(n));
        const phases = try file.group(header, "phases");
        if (unindexed) try o.phase(phases, -1, "not_indexed", 0, 0, "white", null);
        for (e.phases.items, 0..) |*p, k| {
            try o.phase(phases, @intCast(k), p.master.name, p.master.space_group, p.master.point_group, colours[k % colours.len], p.master.lattice);
        }
        try o.int(header, "rotations_per_point", 1);
        try o.str(header, "scan_unit", if (known) "um" else "px");
        try o.num(header, "x_step", dx);
        try o.num(header, "y_step", dy);
    }

    // the detector
    {
        const h = try file.group(ebsd, "Header");
        const angles = try detectorAngles(g);
        try o.num(h, "azimuth_angle", angles[1]);
        try o.num(h, "binning", 1);
        try o.num(h, "detector_pixel_size", if (g.px_um > 0) g.px_um else 1);
        try o.num(h, "elevation_angle", angles[0]);
        try o.int(h, "n_columns", i.cols);
        try o.int(h, "n_rows", i.rows);
        try o.int(h, "pattern_height", i.pat_h);
        try o.int(h, "pattern_width", i.pat_w);
        // each pattern's pattern centre, from the one pose and where its beam stood
        const nn: usize = @intCast(n);
        const pcs = try a.alloc(f64, 3 * nn);
        const R = g.rotation();
        const sz = try e.sizeOf(.full);
        for (0..nn) |k| {
            const pc = Geometry.pcOf(R, try e.placeWithSigns(g, k, .full, signs), sz[0], sz[1]);
            for (0..3) |c| pcs[c * nn + k] = pc[c];
        }
        const map_n = [_]u64{ i.rows, i.cols };
        const map: []const u64 = &map_n;
        try o.arr(h, "pcx", f64, map, pcs[0..nn]);
        try o.arr(h, "pcy", f64, map, pcs[nn .. 2 * nn]);
        try o.arr(h, "pcz", f64, map, pcs[2 * nn ..]);
        try o.num(h, "sample_tilt", g.sample_tilt_deg);
        // the static background the file stores, in the patterns' type; else −1
        const bg: []const f32 = switch (e.source) {
            .file => |s| s.background,
            else => &.{},
        };
        const px: usize = @as(usize, i.pat_h) * i.pat_w;
        if (bg.len == px) {
            const bg_n = [_]u64{ i.pat_h, i.pat_w };
            const bdims: []const u64 = &bg_n;
            switch (i.pixel) {
                .u8 => {
                    const v = try a.alloc(u8, px);
                    for (bg, v) |x, *y| y.* = @intFromFloat(std.math.clamp(@round(x), 0, 255));
                    _ = try file.dataset(h, "static_background", .{ .dtype = W.Type.u8_, .dims = bdims, .bytes = v });
                },
                .u16 => {
                    const v = try a.alloc(u16, px);
                    for (bg, v) |x, *y| y.* = @intFromFloat(std.math.clamp(@round(x), 0, 65535));
                    _ = try file.dataset(h, "static_background", .{ .dtype = W.Type.u16_, .dims = bdims, .bytes = std.mem.sliceAsBytes(v) });
                },
                .f32 => {
                    _ = try file.dataset(h, "static_background", .{ .dtype = W.Type.f32_, .dims = bdims, .bytes = std.mem.sliceAsBytes(bg) });
                },
            }
        } else try o.int(h, "static_background", -1);
        try o.num(h, "step_x", dx);
        try o.num(h, "step_y", dy);
        try o.num(h, "twist_angle", angles[2]);
    }

    // the microscope: the beam energy where the scan gives it, else kikuchipy's defaults
    {
        const sem = try file.group(try file.group(scan, "SEM"), "Header");
        if (std.math.isFinite(i.voltage_kv) and i.voltage_kv > 0) try o.num(sem, "beam_energy", i.voltage_kv) else try o.int(sem, "beam_energy", 0);
        try o.int(sem, "magnification", 0);
        try o.str(sem, "microscope", "");
        try o.int(sem, "working_distance", 0);
    }

    const hd = try file.head(gpa);
    if (hd.tail_len != n * try patternBytes(e) or hd.tail_at != hd.bytes.len) {
        gpa.free(hd.bytes);
        return error.BadLayout;
    }
    return hd.bytes;
}

test "kikuchipy's detector angles: the nominal attitude is the detector tilt, a rotation is found exactly" {
    var g: Geometry = .{ .sample_tilt_deg = 70, .detector_tilt_deg = 4 };
    const a0 = try detectorAngles(&g);
    try std.testing.expectApproxEqAbs(4.0, a0[0], 1e-9);
    try std.testing.expectApproxEqAbs(0.0, a0[1], 1e-9);
    try std.testing.expectApproxEqAbs(0.0, a0[2], 1e-9);
    g.rot = .{ 0.05, -0.08, 0.03 };
    const a1 = try detectorAngles(&g);
    // the rotation vector names them roughly; the composition differs at second order
    try std.testing.expectApproxEqAbs(4.0 + std.math.radiansToDegrees(-0.08), a1[0], 0.5);
    try std.testing.expectApproxEqAbs(std.math.radiansToDegrees(0.05), a1[1], 0.5);
    try std.testing.expectApproxEqAbs(std.math.radiansToDegrees(-0.03), a1[2], 0.5);
}

test "orix's baserot: none for a cubic cell, 30° about z for a hexagonal one" {
    const c = baserot(.{ 3.52, 3.52, 3.52, 90, 90, 90 });
    for (0..9) |k| try std.testing.expectApproxEqAbs(@as(f64, if (k % 4 == 0) 1 else 0), c[k], 1e-12);
    const h = baserot(.{ 2.95, 2.95, 4.68, 90, 90, 120 });
    try std.testing.expectApproxEqAbs(@sqrt(3.0) / 2.0, h[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.5, h[1], 1e-12);
    try std.testing.expectApproxEqAbs(-0.5, h[3], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, h[8], 1e-12);
}
