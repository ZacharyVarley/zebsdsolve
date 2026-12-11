//! The directions a master pattern is simulated for: the pixels of the Lambert square whose
//! direction lies in the point group's fundamental sector (with a tolerance of two pixels), on
//! the northern hemisphere, and on the southern one too for a crystal without a centre of
//! symmetry. In row order, the row (ii) outer and the column (jj) inner.
const std = @import("std");
const lambert = @import("../lambert.zig");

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
        const eps = 2.0 / @as(f64, @floatFromInt(halfw));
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
                    for (normals) |nrm| inside = inside and d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2] >= -eps;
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
