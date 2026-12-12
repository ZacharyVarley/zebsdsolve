//! The directions a master pattern is simulated for: the pixels of the Lambert square whose
//! direction lies in the point group's fundamental sector or within `reach` pixels of it, on
//! the northern hemisphere, and on the southern one too for a crystal without a centre of
//! symmetry. In row order, the row (ii) outer and the column (jj) inner.
const std = @import("std");
const lambert = @import("../lambert.zig");

/// How far, in pixels, one of the four pixels a direction is sampled between can lie from it:
/// a diagonal step on the Lambert square turns a direction by at most √(π²/2 + 2) times the
/// step (beside the square's diagonals near its centre, where the angle about the pole turns by
/// π/√2 and the colatitude by √2), at any half-width. The master is unfolded from each pixel's
/// equivalent inside the sector, read between the four pixels around it: within this band of
/// the sector, all four are simulated.
pub const reach = @sqrt(std.math.pi * std.math.pi / 2.0 + 2.0);

pub const Grid = struct {
    gpa: std.mem.Allocator,
    halfw: u32,
    /// unit directions in the crystal's Cartesian frame
    khat: [][3]f32,
    /// the pixel each came from: column and row (−halfw … halfw), and the hemisphere (1 north,
    /// −1 south)
    kij: [][3]i32,

    pub fn deinit(self: *Grid) void {
        self.gpa.free(self.khat);
        self.gpa.free(self.kij);
    }

    pub fn init(gpa: std.mem.Allocator, halfw: u32, normals: []const [3]f64, centro: bool) !Grid {
        if (halfw < 2) return error.BadSetting;
        const hw: i32 = @intCast(halfw);
        // the band, in angle, against the normals made unit vectors (the tables' are not all)
        const eps = reach / @as(f64, @floatFromInt(halfw));
        if (normals.len > 8) return error.BadSetting;
        var unit: [8][3]f64 = undefined;
        for (normals, 0..) |n, i| {
            const l = @sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            unit[i] = .{ n[0] / l, n[1] / l, n[2] / l };
        }
        var khat: std.ArrayList([3]f32) = .empty;
        errdefer khat.deinit(gpa);
        var kij: std.ArrayList([3]i32) = .empty;
        errdefer kij.deinit(gpa);
        for (0..@as(usize, if (centro) 1 else 2)) |hemi| {
            const south = hemi == 1;
            var ii = -hw;
            while (ii <= hw) : (ii += 1) {
                var jj = -hw;
                while (jj <= hw) : (jj += 1) {
                    const x = @as(f64, @floatFromInt(ii)) / @as(f64, @floatFromInt(hw));
                    const y = @as(f64, @floatFromInt(jj)) / @as(f64, @floatFromInt(hw));
                    const d = lambert.squareToSphere(x, y, south);
                    var inside = true;
                    for (unit[0..normals.len]) |nrm| inside = inside and d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2] >= -eps;
                    if (!inside) continue;
                    try khat.append(gpa, .{ @floatCast(d[0]), @floatCast(d[1]), @floatCast(d[2]) });
                    try kij.append(gpa, .{ ii, jj, if (south) -1 else 1 });
                }
            }
        }
        return .{ .gpa = gpa, .halfw = halfw, .khat = try khat.toOwnedSlice(gpa), .kij = try kij.toOwnedSlice(gpa) };
    }
};

/// For the tests: one space group of each folding symbol (the 32 point groups, and the second
/// orientation of the five that have two).
fn eachFolding(gpa: std.mem.Allocator) ![]u32 {
    const crystal = @import("crystal.zig");
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(gpa);
    var sg: u32 = 1;
    while (sg <= 230) : (sg += 1) {
        const pg = @import("../sym.zig").pointGroupOfSpaceGroup(sg) orelse continue;
        const name = crystal.foldingSymbol(pg, sg);
        const seen = for (names.items) |n| {
            if (std.mem.eql(u8, n, name)) break true;
        } else false;
        if (seen) continue;
        try names.append(gpa, name);
        try out.append(gpa, sg);
    }
    return out.toOwnedSlice(gpa);
}

/// A cell of that group, of as low a metric as its family allows.
fn testCell(gpa: std.mem.Allocator, sg: u32) !@import("crystal.zig").Cell {
    const crystal = @import("crystal.zig");
    return crystal.Cell.init(gpa, sg, crystal.constrained(sg, .{ 4.1, 5.3, 6.2, 80, 100, 110 }), &.{.{ .z = 14, .xyz = .{ 0.21, 0.37, 0.12 } }});
}

/// How far inside the sector a direction is (its least distance from a bounding plane).
fn margin(d: [3]f64, normals: []const [3]f64) f64 {
    var m: f64 = std.math.inf(f64);
    for (normals) |n| m = @min(m, (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) / @sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
    return m;
}

test "a sector holds an equivalent of every direction, and is 1/|G| of the sphere" {
    const rot = @import("../rot.zig");
    const gpa = std.testing.allocator;
    const groups = try eachFolding(gpa);
    defer gpa.free(groups);
    try std.testing.expectEqual(@as(usize, 37), groups.len);
    // the centres of an equal-area grid's cells on both hemispheres (their share is the area's;
    // the sectors' come within 1.4 %)
    const n = 160;
    for (groups) |sg| {
        var cell = try testCell(gpa, sg);
        defer cell.deinit();
        var inside: usize = 0;
        for (0..2) |hemi| for (0..n) |i| for (0..n) |j| {
            const x = (2 * @as(f64, @floatFromInt(i)) + 1) / n - 1;
            const y = (2 * @as(f64, @floatFromInt(j)) + 1) / n - 1;
            const d = lambert.squareToSphere(x, y, hemi == 1);
            if (cell.normals.len == 0 or margin(d, cell.normals) > 0) inside += 1;
            // some equivalent in the sector, on the northern hemisphere when that alone is stored
            const found = for (cell.pg_ops) |g| {
                const t = rot.matVec(g, d);
                if ((cell.normals.len == 0 or margin(t, cell.normals) >= -1e-9) and (!cell.centro or t[2] >= -1e-9)) break true;
            } else false;
            try std.testing.expect(found);
        };
        const share = @as(f64, @floatFromInt(inside)) / (2 * n * n) * @as(f64, @floatFromInt(cell.pg_ops.len));
        try std.testing.expectApproxEqAbs(@as(f64, 1), share, 0.02);
    }
}

test "the grid holds the four pixels every pixel of the master is read from" {
    // Every pixel of both sheets, its equivalent picked as master.fromSector picks it (the
    // deepest inside the sector), the four pixels that equivalent is read between: each is
    // simulated. (With a band of two pixels against the tables' normals, of length √2 in the
    // cubic groups, m-3m at half-width 101 lacked one of the four for 296 pixels.)
    const rot = @import("../rot.zig");
    const gpa = std.testing.allocator;
    const groups = try eachFolding(gpa);
    defer gpa.free(groups);
    for ([_]u32{ 50, 101 }) |hw| for (groups) |sg| {
        var cell = try testCell(gpa, sg);
        defer cell.deinit();
        var g = try Grid.init(gpa, hw, cell.normals, cell.centro);
        defer g.deinit();
        const side = 2 * hw + 1;
        const last: f64 = @floatFromInt(side - 1);
        const stored = try gpa.alloc(bool, 2 * side * side);
        defer gpa.free(stored);
        @memset(stored, false);
        const h: i32 = @intCast(hw);
        for (g.kij) |k| stored[(@as(usize, if (k[2] < 0) 1 else 0) * side + @as(usize, @intCast(k[1] + h))) * side + @as(usize, @intCast(k[0] + h))] = true;
        const eps = 1.0 / @as(f64, @floatFromInt(hw));
        for (0..2) |hemi| for (0..side) |row| for (0..side) |col| {
            const d = lambert.squareToSphere(2 * @as(f64, @floatFromInt(col)) / last - 1, 2 * @as(f64, @floatFromInt(row)) / last - 1, hemi == 1);
            var rep = d;
            var best: f64 = -std.math.inf(f64);
            var best_in = false;
            for (cell.pg_ops) |op| {
                const t = rot.matVec(op, d);
                var m: f64 = std.math.inf(f64);
                for (cell.normals) |n| m = @min(m, rot.dot(t, n));
                const inside = m >= -eps;
                if ((inside and !best_in) or (inside == best_in and m > best)) {
                    best = m;
                    best_in = inside;
                    rep = t;
                }
                if (cell.normals.len == 0) break;
            }
            const south: usize = if (rep[2] < 0 and !cell.centro) 1 else 0;
            const uv = lambert.sphereToSquare(rep);
            const c0: usize = @intFromFloat(@floor((uv[0] + 1) / 2 * last));
            const r0: usize = @intFromFloat(@floor((uv[1] + 1) / 2 * last));
            for ([_]usize{ r0, @min(r0 + 1, side - 1) }) |r| for ([_]usize{ c0, @min(c0 + 1, side - 1) }) |c| {
                try std.testing.expect(stored[(south * side + r) * side + c]);
            };
        };
    };
}
