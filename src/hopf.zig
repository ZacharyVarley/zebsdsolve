//! Directions on the sphere from Zachary Varley's Hopf grids (zxtalori, src/hopf.zig, MIT): the
//! base of the product grid on the inverse Hopf fibration, which the direction search samples.
//!
//! zxtalori's grid points are p = R_z(t) s(v) c R (scalar first, right action p g): the fibre
//! R_z(t) over the base direction π(p) = p⁻¹ z = R⁻¹ c⁻¹ v. The base is an area-preserving mesh of
//! the sphere, invariant under the root group P (an octahedron or icosahedron subdivided at
//! frequency f and carried to the sphere by a Knothe–Rosenblatt map, or equal-area latitude
//! rings for D6): one node v per P-orbit (in the sector at z), and for a group H in P (R H R⁻¹
//! inside P) one c per coset of R H R⁻¹. Here quaternions map sample to crystal and symmetry acts
//! on the left (q = p⁻¹), so the direction at the fibre's axis is q z = R⁻¹ c⁻¹ v, and the
//! direction search's in-plane angle is the fibre: its directions are exactly the grid's base.
//!
//! `points` is the whole grid, for dictionaries of orientations: per orbit of nodes and coset,
//! n / k fibre rotations (n per full fibre, k the node's stabilizer order), alternate layers of
//! the mesh staggered by half a spin step, so every orientation of SO(3)/H appears once.
//!
//! The groups are in zxtalori's standard frames (z the main axis, x a two-fold); `match` finds
//! which one a phase's rotations are and the rotation A with phase = A H A⁻¹, and the directions
//! are returned in the phase's own frame. C1 (no symmetry) is added, on the icosahedral root.
const std = @import("std");
const pi: f64 = std.math.pi;

pub const Group = enum { C1, C2, C3, C4, C6, D2, D3, D4, D6, T, O, I };
pub const max_frequency: u32 = 512;
/// The most orientations `points` makes (zxtalori's limit).
pub const max_count: u64 = 10_000_000;

const Q = [4]f64;
pub const V = [3]f64;
const M = [3][3]f64;

/// The root grid of a group: icosahedral wherever the group embeds in I, the most uniform.
pub fn rootOf(group: Group) Group {
    return switch (group) {
        .C1, .C2, .C3, .D2, .D3, .T, .I => .I,
        .C4, .D4, .O => .O,
        .C6, .D6 => .D6,
    };
}

/// R with R H R⁻¹ inside the root (zxtalori, from so3k.product.embedding).
fn embedding(group: Group) Q {
    return switch (group) {
        .C2, .D2, .T => .{ 0.9619383577839175, 0, 0.2732665289126717, 0 },
        .C3, .D3 => .{ 0.9459753748917731, 0.17451645846277514, 0.2687317799958305, -0.04957646865452023 },
        else => .{ 1, 0, 0, 0 },
    };
}

pub fn order(group: Group) u32 {
    return switch (group) {
        .C1 => 1,
        .C2 => 2,
        .C3 => 3,
        .C4, .D2 => 4,
        .C6, .D3 => 6,
        .D4 => 8,
        .D6, .T => 12,
        .O => 24,
        .I => 60,
    };
}

/// Population of ring j of the D6 grid (j = f is the equator).
fn ringSize(f: u32, j: u32) u32 {
    const mult: u32 = if (j == f) 12 else 6;
    const x = 4 * @as(f64, @floatFromInt(f)) * @sin(pi * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(2 * f)));
    return @max(mult, mult * @as(u32, @intFromFloat(@floor(x / @as(f64, @floatFromInt(mult)) + 0.5))));
}

/// Nodes of the root's sphere mesh at frequency f.
pub fn nodeCount(root: Group, f: u32) u32 {
    switch (root) {
        .O => return 4 * f * f + 2,
        .I => return 10 * f * f + 2,
        else => {
            var total: u32 = 2 + ringSize(f, f);
            for (1..f) |j| total += 2 * ringSize(f, @intCast(j));
            return total;
        },
    }
}

/// Rotations per full fibre, n, of the root grid.
pub fn fibreCount(root: Group, f: u32) u32 {
    return switch (root) {
        .O => if (f < 6) 4 * f else 4 * f - 12 * ((2 * f + 9) / 18),
        .I => 5 * f,
        else => 6 * ((4 * f + 5) / 6),
    };
}

/// Orientations of the frequency-f grid of a group: n |V| / |H|.
pub fn count(group: Group, f: u32) u64 {
    const root = rootOf(group);
    return @as(u64, fibreCount(root, f)) * nodeCount(root, f) / order(group);
}

/// The frequency whose grid's count is nearest `target` by ratio (counts are not monotonic in f
/// for O and its subgroups).
pub fn frequencyForCount(group: Group, target: u64) u32 {
    var best: u32 = 1;
    var score = std.math.inf(f64);
    for (1..max_frequency + 1) |i| {
        const n: f64 = @floatFromInt(count(group, @intCast(i)));
        const s = @abs(@log(n / @as(f64, @floatFromInt(@max(target, 1)))));
        if (s < score) {
            score = s;
            best = @intCast(i);
        }
    }
    return best;
}

/// The frequency whose mesh spacing (√(4π / nodes), radians) is nearest `step` by ratio.
pub fn frequencyFor(group: Group, step: f64) u32 {
    const root = rootOf(group);
    const want = 4 * pi / (step * step);
    var best: u32 = 1;
    var score = std.math.inf(f64);
    for (1..max_frequency + 1) |i| {
        const n: f64 = @floatFromInt(nodeCount(root, @intCast(i)));
        const s = @abs(@log(n / want));
        if (s < score) {
            score = s;
            best = @intCast(i);
        }
    }
    return best;
}

/// The mean spacing of the root's mesh at frequency f, radians.
pub fn spacing(group: Group, f: u32) f64 {
    return @sqrt(4 * pi / @as(f64, @floatFromInt(nodeCount(rootOf(group), f))));
}

fn mul(a: Q, b: Q) Q {
    return .{
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}
fn dot4(a: Q, b: Q) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
fn normalize4(q: Q) Q {
    const s = 1 / @sqrt(dot4(q, q));
    return .{ q[0] * s, q[1] * s, q[2] * s, q[3] * s };
}
fn dot(a: V, b: V) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
fn cross(a: V, b: V) V {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
fn unit(v: V) V {
    const s = 1 / @sqrt(dot(v, v));
    return .{ v[0] * s, v[1] * s, v[2] * s };
}
fn apply(m: M, v: V) V {
    return .{ dot(m[0], v), dot(m[1], v), dot(m[2], v) };
}
fn applyT(m: M, v: V) V {
    return .{
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    };
}
fn matrix(q: Q) M {
    const w = q[0];
    const x = q[1];
    const y = q[2];
    const z = q[3];
    return .{
        .{ 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y) },
        .{ 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x) },
        .{ 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y) },
    };
}
/// v rotated by q.
pub fn rotate(q: Q, v: V) V {
    return apply(matrix(q), v);
}
/// A rotation of 2π / turns about axis.
fn turn(axis: V, turns: f64) Q {
    const a = unit(axis);
    const s = @sin(pi / turns);
    return .{ @cos(pi / turns), a[0] * s, a[1] * s, a[2] * s };
}

/// Group elements in f64, closed from zxtalori's generators and sorted as it sorts them
/// (decreasing scalar part, identity first).
pub const Elements = struct {
    q: [60]Q = undefined,
    n: usize = 0,
    pub fn init(group: Group) Elements {
        const z: V = .{ 0, 0, 1 };
        const x: V = .{ 1, 0, 0 };
        const d: V = .{ 1, 1, 1 };
        var gens: [3]Q = undefined;
        const ng: usize = switch (group) {
            .C1 => 0,
            .C2, .C3, .C4, .C6 => 1,
            .T => 3,
            else => 2,
        };
        switch (group) {
            .C1 => {},
            .C2 => gens[0] = turn(z, 2),
            .C3 => gens[0] = turn(z, 3),
            .C4 => gens[0] = turn(z, 4),
            .C6 => gens[0] = turn(z, 6),
            .D2 => gens = .{ turn(z, 2), turn(x, 2), undefined },
            .D3 => gens = .{ turn(z, 3), turn(x, 2), undefined },
            .D4 => gens = .{ turn(z, 4), turn(x, 2), undefined },
            .D6 => gens = .{ turn(z, 6), turn(x, 2), undefined },
            .T => gens = .{ turn(z, 2), turn(x, 2), turn(d, 3) },
            .O => gens = .{ turn(z, 4), turn(d, 3), undefined },
            .I => gens = .{ turn(z, 5), turn(.{ 2, 0, 1 }, 5), undefined },
        }
        var e = Elements{};
        e.q[0] = .{ 1, 0, 0, 0 };
        e.n = 1;
        var i: usize = 0;
        while (i < e.n) : (i += 1) {
            for (gens[0..ng]) |g| {
                const p = mul(e.q[i], g);
                const known = for (e.q[0..e.n]) |k| {
                    if (@abs(dot4(k, p)) > 1 - 1e-9) break true;
                } else false;
                if (!known) {
                    e.q[e.n] = p;
                    e.n += 1;
                }
            }
        }
        std.debug.assert(e.n == order(group));
        for (e.q[0..e.n]) |*q| {
            q.* = normalize4(q.*);
            if (q[0] < 0) q.* = .{ -q[0], -q[1], -q[2], -q[3] };
        }
        std.sort.insertion(Q, e.q[0..e.n], {}, struct {
            fn less(_: void, a: Q, b: Q) bool {
                return a[0] > b[0];
            }
        }.less);
        return e;
    }
};

// Base polyhedra in zxtalori's vertex and face order.
const octa_faces = [8][3]u8{ .{ 5, 4, 3 }, .{ 5, 4, 0 }, .{ 2, 4, 3 }, .{ 2, 4, 0 }, .{ 1, 5, 0 }, .{ 1, 5, 3 }, .{ 1, 2, 0 }, .{ 1, 2, 3 } };
const ico_faces = [20][3]u8{ .{ 5, 3, 0 }, .{ 1, 3, 0 }, .{ 4, 5, 0 }, .{ 9, 5, 3 }, .{ 7, 1, 3 }, .{ 7, 9, 11 }, .{ 7, 9, 3 }, .{ 10, 4, 5 }, .{ 10, 9, 5 }, .{ 10, 8, 11 }, .{ 10, 9, 11 }, .{ 10, 8, 4 }, .{ 6, 7, 1 }, .{ 6, 7, 11 }, .{ 6, 8, 11 }, .{ 2, 8, 4 }, .{ 2, 1, 0 }, .{ 2, 4, 0 }, .{ 2, 6, 1 }, .{ 2, 6, 8 } };
// The icosahedron's non-polar vertices: ring (±1/√5) and azimuth in degrees.
const ico_ring = [12][2]f64{ .{ -1, 180 }, .{ 1, -144 }, .{ 1, 144 }, .{ -1, -108 }, .{ -1, 108 }, .{ 0, 0 }, .{ 0, 0 }, .{ 1, -72 }, .{ 1, 72 }, .{ -1, -36 }, .{ -1, 36 }, .{ 1, 0 } };

fn vertices(ico: bool) [12]V {
    var v: [12]V = undefined;
    if (!ico) {
        v[0..6].* = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 }, .{ -1, 0, 0 }, .{ 0, -1, 0 }, .{ 0, 0, -1 } };
        return v;
    }
    const r: f64 = 2 / @sqrt(@as(f64, 5));
    for (&v, ico_ring) |*p, ring| {
        const a = ring[1] * pi / 180;
        p.* = .{ r * @cos(a), r * @sin(a), ring[0] / @sqrt(@as(f64, 5)) };
    }
    v[5] = .{ 0, 0, -1 };
    v[6] = .{ 0, 0, 1 };
    return v;
}

/// One symmetry chamber of O_h (octahedron) or I_h (icosahedron): the spherical Voronoi cell of
/// a base point, a triangle with the pole z as a vertex, azimuths [lo, hi] and one far edge, on
/// one flat face of the polyhedron.
const Chamber = struct {
    ops: [120]M = undefined,
    rotated: [120]V = undefined,
    n_ops: usize = 0,
    lo: f64,
    hi: f64,
    normal: V,
    edge: V = undefined,
    source_lo: f64 = 0,
    source_span: f64 = 1,
    target_lo: f64 = 0,
    target_span: f64 = 1,

    fn init(ico: bool, v: [12]V) Chamber {
        const p: V = if (ico) .{ @sin(@as(f64, 0.2)) * @cos(0.1 * pi), @sin(@as(f64, 0.2)) * @sin(0.1 * pi), @cos(@as(f64, 0.2)) } else unit(.{ 1, 2, 3 });
        var c = Chamber{
            .lo = if (ico) 0 else pi / 4,
            .hi = if (ico) pi / 5 else pi / 2,
            .normal = if (ico) unit(.{ v[6][0] + v[11][0] + v[8][0], v[6][1] + v[11][1] + v[8][1], v[6][2] + v[11][2] + v[8][2] }) else unit(.{ 1, 1, 1 }),
        };
        const e = Elements.init(if (ico) .I else .O);
        for (e.q[0..e.n]) |q| {
            var m = matrix(q);
            // exact symmetries, but composition leaves 1 − 4e-16 for 1: snap near-integers, as a
            // residue would open a sliver in the sector planes
            for (&m) |*row| for (row) |*x| {
                if (@abs(x.* - @round(x.*)) < 1e-10) x.* = @round(x.*);
            };
            var neg = m;
            for (&neg) |*row| for (row) |*x| {
                x.* = -x.*;
            };
            c.ops[c.n_ops] = m;
            c.ops[c.n_ops + e.n] = neg;
            c.n_ops += 1;
        }
        c.n_ops *= 2;
        const mid = 0.5 * (c.lo + c.hi);
        var best: f64 = -1;
        for (c.ops[0..c.n_ops], 0..) |m, i| {
            const mp = applyT(m, p);
            c.rotated[i] = mp;
            var h: V = .{ p[0] - mp[0], p[1] - mp[1], p[2] - mp[2] };
            if (@sqrt(dot(h, h)) <= 1e-9) continue;
            h = unit(h);
            // planes through the pole bound the azimuth, not the polar angle
            if (@abs(h[2]) < 1e-12) continue;
            const psi = std.math.atan2(h[2], h[0] * @cos(mid) + h[1] * @sin(mid));
            if (psi > best) {
                best = psi;
                c.edge = h;
            }
        }
        c.source_lo = c.source(c.lo);
        c.source_span = c.source(c.hi) - c.source_lo;
        c.target_lo = c.target(c.lo);
        c.target_span = c.target(c.hi) - c.target_lo;
        return c;
    }
    fn thetaHigh(c: *const Chamber, phi: f64) f64 {
        return pi - std.math.atan2(c.edge[2], c.edge[0] * @cos(phi) + c.edge[1] * @sin(phi));
    }
    // flat-face area per unit azimuth is proportional to 1 / (P cos + Q sin)², whose integral
    // is tan(φ − φ1)
    fn source(c: *const Chamber, phi: f64) f64 {
        const h = c.edge;
        const n = c.normal;
        const p = h[2] * n[0] - n[2] * h[0];
        const q = h[2] * n[1] - n[2] * h[1];
        return (p * @sin(phi) - q * @cos(phi)) / (p * @cos(phi) + q * @sin(phi));
    }
    /// solid angle 1 − cos(θ_high) per unit azimuth, integrated
    fn target(c: *const Chamber, phi: f64) f64 {
        const h = c.edge;
        return phi - std.math.asin(std.math.clamp(-h[0] * @sin(phi) + h[1] * @cos(phi), -1, 1));
    }
    fn targetInverse(c: *const Chamber, fraction: f64) f64 {
        var lo = c.lo;
        var hi = c.hi;
        var x = lo + fraction * (hi - lo);
        for (0..64) |_| {
            const residual = (c.target(x) - c.target_lo) / c.target_span - fraction;
            if (residual < 0) lo = x else hi = x;
            const slope = (1 - @cos(c.thetaHigh(x))) / c.target_span;
            const step = x - residual / slope;
            const next = if (step > lo and step < hi) step else 0.5 * (lo + hi);
            if (@abs(next - x) < 1e-15) return next;
            x = next;
        }
        return x;
    }
    /// The Knothe–Rosenblatt map from the flat faces to the sphere, chamber by chamber.
    fn map(c: *const Chamber, v: V) V {
        var best: usize = 0;
        var score = dot(v, c.rotated[0]);
        for (1..c.n_ops) |g| {
            const s = dot(v, c.rotated[g]);
            if (s > score) {
                score = s;
                best = g;
            }
        }
        const w = apply(c.ops[best], v);
        const phi = std.math.clamp(std.math.atan2(w[1], w[0]), c.lo, c.hi);
        const theta = std.math.atan2(@sqrt(w[0] * w[0] + w[1] * w[1]), w[2]);
        const n = c.normal;
        const a = n[0] * @cos(phi) + n[1] * @sin(phi);
        const t = @tan(theta);
        const tm = @tan(c.thetaHigh(phi));
        const ratio = (t / (n[2] + a * t)) / (tm / (n[2] + a * tm));
        const new_phi = c.targetInverse(std.math.clamp((c.source(phi) - c.source_lo) / c.source_span, 0, 1));
        const new_theta = 2 * std.math.asin(@sqrt(std.math.clamp(ratio * ratio, 0, 1)) * @sin(0.5 * c.thetaHigh(new_phi)));
        const out: V = .{ @sin(new_theta) * @cos(new_phi), @sin(new_theta) * @sin(new_phi), @cos(new_theta) };
        return unit(applyT(c.ops[best], out));
    }
};

const Base = struct {
    nodes: []V,
    /// rows of the flat face lattice from the nearest vertex, or for D6 rings from the nearest pole
    layers: []u32,
    fn deinit(b: Base, gpa: std.mem.Allocator) void {
        gpa.free(b.nodes);
        gpa.free(b.layers);
    }
};

/// The area-mapped frequency-f nodes of every face, each shared node once.
fn polyhedralBase(gpa: std.mem.Allocator, root: Group, f: u32) !Base {
    const ico = root == .I;
    const v = vertices(ico);
    const faces: []const [3]u8 = if (ico) &ico_faces else &octa_faces;
    const chamber = Chamber.init(ico, v);
    const nodes = try gpa.alloc(V, nodeCount(root, f));
    errdefer gpa.free(nodes);
    const layers = try gpa.alloc(u32, nodes.len);
    errdefer gpa.free(layers);
    // a node is identified exactly by its nonzero barycentric weights on polyhedron vertices
    var seen = std.AutoHashMap([6]u16, void).init(gpa);
    defer seen.deinit();
    var at: usize = 0;
    const scale = 1 / @as(f64, @floatFromInt(f));
    for (faces) |face| {
        for (0..f + 1) |i| {
            for (0..f + 1 - i) |j| {
                const weights = [3]usize{ i, j, f - i - j };
                var key = [6]u16{ 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff };
                var pairs: [3][2]u16 = undefined;
                var np: usize = 0;
                for (0..3) |m| {
                    if (weights[m] == 0) continue;
                    pairs[np] = .{ face[m], @intCast(weights[m]) };
                    np += 1;
                }
                std.mem.sort([2]u16, pairs[0..np], {}, struct {
                    fn less(_: void, x: [2]u16, y: [2]u16) bool {
                        return x[0] < y[0];
                    }
                }.less);
                for (pairs[0..np], 0..) |pair, m| key[2 * m ..][0..2].* = pair;
                if ((try seen.getOrPut(key)).found_existing) continue;
                if (at == nodes.len) return error.BaseMeshCount;
                var x: V = .{ 0, 0, 0 };
                for (0..3) |m| {
                    const b = @as(f64, @floatFromInt(weights[m])) * scale;
                    for (0..3) |e| x[e] += b * v[face[m]][e];
                }
                nodes[at] = chamber.map(unit(x));
                layers[at] = f - @as(u32, @intCast(@max(weights[0], @max(weights[1], weights[2]))));
                at += 1;
            }
        }
    }
    if (at != nodes.len) return error.BaseMeshCount;
    return .{ .nodes = nodes, .layers = layers };
}

/// D6-invariant equal-area rings: both poles, 2 f − 2 rings and the equator, each ring at the
/// middle height of a band of area 4π / |V| per node; alternate rings staggered half a step.
fn ringBase(gpa: std.mem.Allocator, f: u32) !Base {
    const total = nodeCount(.D6, f);
    const nodes = try gpa.alloc(V, total);
    errdefer gpa.free(nodes);
    const layers = try gpa.alloc(u32, total);
    errdefer gpa.free(layers);
    nodes[0] = .{ 0, 0, 1 };
    nodes[1] = .{ 0, 0, -1 };
    layers[0] = 0;
    layers[1] = 0;
    var at: usize = 2;
    const size: f64 = @floatFromInt(total);
    var top = 1 - 2 / size;
    for (1..f) |j| {
        const m = ringSize(f, @intCast(j));
        const width = 2 * @as(f64, @floatFromInt(m)) / size;
        const z = top - 0.5 * width;
        const radius = @sqrt(1 - z * z);
        for ([_]f64{ z, -z }) |height| {
            for (0..m) |i| {
                const phi = 2 * pi * (@as(f64, @floatFromInt(i)) + 0.5 * @as(f64, @floatFromInt(j % 2))) / @as(f64, @floatFromInt(m));
                nodes[at] = .{ radius * @cos(phi), radius * @sin(phi), height };
                layers[at] = @intCast(j);
                at += 1;
            }
        }
        top -= width;
    }
    const equator = ringSize(f, f);
    for (0..equator) |i| {
        const phi = 2 * pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(equator));
        nodes[at] = .{ @cos(phi), @sin(phi), 0 };
        layers[at] = f;
        at += 1;
    }
    std.debug.assert(at == total);
    return .{ .nodes = nodes, .layers = layers };
}

fn cell(v: V, offset: [3]i32) [3]i32 {
    var k: [3]i32 = undefined;
    for (0..3) |e| k[e] = @as(i32, @intFromFloat(@round(v[e] * 1e7))) + offset[e];
    return k;
}

/// Each image's place in the sector at z: the cell of the vertex z among the polyhedron's
/// vertices (for D6 the northern hemisphere) at azimuths 0 … 2π / m, m the order of the z axis.
/// On its edges the orbit's node is the one with the largest x, then y.
const Sector = struct {
    poles: [12]V,
    n_poles: usize,
    wedge: f64,
    fn init(root: Group) Sector {
        return switch (root) {
            .O => .{ .poles = vertices(false), .n_poles = 6, .wedge = 2 * pi / 4 },
            .I => .{ .poles = vertices(true), .n_poles = 12, .wedge = 2 * pi / 5 },
            else => blk: {
                var poles: [12]V = undefined;
                poles[0] = .{ 0, 0, 1 };
                poles[1] = .{ 0, 0, -1 };
                break :blk .{ .poles = poles, .n_poles = 2, .wedge = 2 * pi / 6 };
            },
        };
    }
    fn contains(s: *const Sector, w: V) bool {
        for (s.poles[0..s.n_poles]) |p| {
            if (dot(w, p) > w[2] + 1e-11) return false;
        }
        if (@sqrt(w[0] * w[0] + w[1] * w[1]) < 1e-11) return true;
        const az = std.math.atan2(w[1], w[0]);
        return az >= -1e-11 and az <= s.wedge + 1e-11;
    }
};
fn better(a: V, b: V) bool {
    const ax = @round(a[0] * 1e11);
    const bx = @round(b[0] * 1e11);
    if (ax != bx) return ax > bx;
    return @round(a[1] * 1e11) > @round(b[1] * 1e11);
}

/// The base directions of the frequency-f grid of `group` in its standard frame: per orbit of
/// the root's mesh its node v in the sector, and per coset c of R H R⁻¹ in the root, R⁻¹ c⁻¹ v
/// (the direction q z of the grid's points over it; caller frees).
pub fn directions(gpa: std.mem.Allocator, group: Group, f: u32) ![]V {
    if (f < 1 or f > max_frequency) return error.InvalidGridResolution;
    const root = rootOf(group);
    const mesh = if (root == .D6) try ringBase(gpa, f) else try polyhedralBase(gpa, root, f);
    defer mesh.deinit(gpa);
    const nodes = mesh.nodes;
    const root_elements = Elements.init(root);
    const parent = root_elements.q[0..root_elements.n];
    var mats: [60]M = undefined;
    for (parent, 0..) |q, i| mats[i] = matrix(q);
    const group_elements = Elements.init(group);
    const elements = group_elements.q[0..group_elements.n];
    // the cosets c H' of H' = R H R⁻¹ in the root
    const r = embedding(group);
    const r_inverse: Q = .{ r[0], -r[1], -r[2], -r[3] };
    var cosets: [60]Q = undefined;
    var n_cosets: usize = 0;
    var covered = [_]bool{false} ** 60;
    for (parent, 0..) |g, i| {
        if (covered[i]) continue;
        cosets[n_cosets] = g;
        n_cosets += 1;
        for (elements) |h| {
            const member = mul(g, mul(mul(r, h), r_inverse));
            for (parent, 0..) |p, k| {
                if (@abs(dot4(p, member)) > 1 - 1e-9) covered[k] = true;
            }
        }
    }
    if (n_cosets * elements.len != parent.len) return error.GroupNotInRoot;
    // R⁻¹ c⁻¹ for each coset, as the rotation applied to the orbit's node
    var heads: [60]Q = undefined;
    for (cosets[0..n_cosets], 0..) |c, k| heads[k] = mul(r_inverse, .{ c[0], -c[1], -c[2], -c[3] });

    var index = std.AutoHashMap([3]i32, u32).init(gpa);
    defer index.deinit();
    for (nodes, 0..) |v, i| try index.put(cell(v, .{ 0, 0, 0 }), @intCast(i));
    const seen = try gpa.alloc(bool, nodes.len);
    defer gpa.free(seen);
    @memset(seen, false);
    const sector = Sector.init(root);
    var out: std.ArrayList(V) = .empty;
    errdefer out.deinit(gpa);
    for (nodes, 0..) |v, i| {
        if (seen[i]) continue;
        var representative: ?V = null;
        for (mats[0..parent.len]) |m| {
            const image = applyT(m, v);
            const j = index.get(cell(image, .{ 0, 0, 0 })) orelse search: {
                for (0..27) |o| {
                    const offset = [3]i32{ @as(i32, @intCast(o % 3)) - 1, @as(i32, @intCast(o / 3 % 3)) - 1, @as(i32, @intCast(o / 9)) - 1 };
                    if (index.get(cell(image, offset))) |found| break :search found;
                }
                return error.BaseMeshNotInvariant;
            };
            seen[j] = true;
            if (sector.contains(image) and (representative == null or better(image, representative.?))) representative = image;
        }
        const rep = representative orelse return error.OrbitOutsideSector;
        // a node on a symmetry axis repeats across cosets (zxtalori shares its fibre among
        // them); the search takes each direction's whole fibre, so it is kept once
        const first = out.items.len;
        for (heads[0..n_cosets]) |h| {
            const d = unit(rotate(h, rep));
            const known = for (out.items[first..]) |kept| {
                const same = for (elements) |g| {
                    if (dot(rotate(g, d), kept) > 1 - 1e-9) break true;
                } else false;
                if (same) break true;
            } else false;
            if (!known) try out.append(gpa, d);
        }
    }
    return out.toOwnedSlice(gpa);
}

/// A rotation taking each unit vector v to z; a fixed half turn about x at −z.
fn section(v: V) Q {
    const q: Q = .{ 1 + v[2], v[1], -v[0], 0 };
    if (@sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) < 1e-12) return .{ 0, 1, 0, 0 };
    return normalize4(q);
}

/// The frequency-f grid of `group` in its standard frame, as quaternions that map sample to
/// crystal (zxtalori's points p, which act on the right, conjugated: q = p⁻¹), each orientation
/// of SO(3)/H once; with each point the base step (radians) and fibre step its cell spans
/// (caller frees).
pub fn points(gpa: std.mem.Allocator, group: Group, f: u32) ![]Q {
    if (f < 1 or f > max_frequency) return error.InvalidGridResolution;
    const total = count(group, f);
    const root = rootOf(group);
    const mesh = if (root == .D6) try ringBase(gpa, f) else try polyhedralBase(gpa, root, f);
    defer mesh.deinit(gpa);
    const nodes = mesh.nodes;
    const root_elements = Elements.init(root);
    const parent = root_elements.q[0..root_elements.n];
    var mats: [60]M = undefined;
    for (parent, 0..) |q, i| mats[i] = matrix(q);
    const group_elements = Elements.init(group);
    const elements = group_elements.q[0..group_elements.n];
    const r = embedding(group);
    const r_inverse: Q = .{ r[0], -r[1], -r[2], -r[3] };
    var cosets: [60]Q = undefined;
    var n_cosets: usize = 0;
    var covered = [_]bool{false} ** 60;
    for (parent, 0..) |g, i| {
        if (covered[i]) continue;
        cosets[n_cosets] = g;
        n_cosets += 1;
        for (elements) |h| {
            const member = mul(g, mul(mul(r, h), r_inverse));
            for (parent, 0..) |p, k| {
                if (@abs(dot4(p, member)) > 1 - 1e-9) covered[k] = true;
            }
        }
    }
    if (n_cosets * elements.len != parent.len) return error.GroupNotInRoot;
    var index = std.AutoHashMap([3]i32, u32).init(gpa);
    defer index.deinit();
    for (nodes, 0..) |v, i| try index.put(cell(v, .{ 0, 0, 0 }), @intCast(i));
    const seen = try gpa.alloc(bool, nodes.len);
    defer gpa.free(seen);
    @memset(seen, false);
    const n = fibreCount(root, f);
    const sector = Sector.init(root);
    // the fibre rotations R_z(t) of both phases: odd layers are half a spin step on
    const spins = try gpa.alloc(Q, 2 * @as(usize, n));
    defer gpa.free(spins);
    for (0..2) |phase| for (0..n) |j| {
        const t = (2 * pi * @as(f64, @floatFromInt(j)) + pi * @as(f64, @floatFromInt(phase))) / @as(f64, @floatFromInt(n));
        spins[phase * n + j] = .{ @cos(0.5 * t), 0, 0, @sin(0.5 * t) };
    };
    var tails: [60]Q = undefined;
    for (cosets[0..n_cosets], 0..) |c, k| tails[k] = mul(c, r);
    if (total > max_count) return error.GridTooLarge;
    const out = try gpa.alloc(Q, @intCast(total));
    errdefer gpa.free(out);
    var at: usize = 0;
    for (nodes, 0..) |v, i| {
        if (seen[i]) continue;
        // mark the orbit; the stabilizer order is the number of images landing on v
        var stabilizer: u32 = 0;
        var representative: ?V = null;
        for (mats[0..parent.len]) |m| {
            const image = applyT(m, v);
            const j = index.get(cell(image, .{ 0, 0, 0 })) orelse search: {
                for (0..27) |o| {
                    const offset = [3]i32{ @as(i32, @intCast(o % 3)) - 1, @as(i32, @intCast(o / 3 % 3)) - 1, @as(i32, @intCast(o / 9)) - 1 };
                    if (index.get(cell(image, offset))) |found| break :search found;
                }
                return error.BaseMeshNotInvariant;
            };
            seen[j] = true;
            if (j == i) stabilizer += 1;
            if (sector.contains(image) and (representative == null or better(image, representative.?))) representative = image;
        }
        if (n % stabilizer != 0) return error.FibreNotDivisible;
        const s = section(representative orelse return error.OrbitOutsideSector);
        var heads: [60]Q = undefined;
        for (tails[0..n_cosets], 0..) |t, k| heads[k] = mul(s, t);
        const row = spins[(mesh.layers[i] % 2) * n ..][0 .. n / stabilizer];
        if (at + row.len * n_cosets > total) return error.ProductCount;
        for (row) |spin| for (heads[0..n_cosets]) |h| {
            const p = mul(spin, h);
            out[at] = .{ p[0], -p[1], -p[2], -p[3] };
            at += 1;
        };
    }
    if (at != total) return error.ProductCount;
    return out;
}

/// The left factor of points with a phase's frame: the phase's orientation is a q (the grid's
/// in the standard frame); a direction is a d.
pub fn intoFrame(a: Q, q: Q) Q {
    return mul(a, q);
}

// ── a phase's rotations as one of the standard groups ──

pub const Match = struct {
    group: Group,
    /// A with the phase's rotations = A H A⁻¹ (H in its standard frame)
    a: Q,
};

/// Which standard group the rotations (unit quaternions, either sign) are, and the rotation
/// taking its frame to theirs: the main axis to z, a two-fold (T: a two-fold; O: a four-fold)
/// to x, checked element by element.
pub fn match(rotations: []const [4]f64) !Match {
    const n = rotations.len;
    // each element's axis and order
    var axes: [64]V = undefined;
    var orders: [64]u32 = undefined;
    var k: usize = 0;
    for (rotations) |q| {
        const w = @min(@abs(q[0]), 1.0);
        const s = @sqrt(@max(1 - w * w, 0));
        if (s < 1e-6) continue;
        const angle = 2 * std.math.acos(w);
        const ord: u32 = @intFromFloat(@round(2 * pi / angle));
        var ax: V = .{ q[1] / s, q[2] / s, q[3] / s };
        if (q[0] < 0) ax = .{ -ax[0], -ax[1], -ax[2] };
        if (k < axes.len) {
            axes[k] = ax;
            orders[k] = ord;
            k += 1;
        }
    }
    var top: u32 = 1;
    for (orders[0..k]) |o| top = @max(top, o);
    const group: Group = switch (n) {
        1 => .C1,
        2 => .C2,
        3 => .C3,
        4 => if (top == 4) .C4 else .D2,
        6 => if (top == 6) .C6 else .D3,
        8 => .D4,
        12 => if (top == 6) .D6 else .T,
        24 => .O,
        60 => .I,
        else => return error.UnknownRotationGroup,
    };
    if (group == .C1) return .{ .group = .C1, .a = .{ 1, 0, 0, 0 } };
    // the axes to align: z the highest order (T: a two-fold), x a perpendicular one of the
    // order the standard frame puts on x (two-fold; O: four-fold)
    const z_order: u32 = switch (group) {
        .T => 2,
        else => top,
    };
    const x_order: u32 = switch (group) {
        .O => 4,
        .D2, .D3, .D4, .D6, .T => 2,
        else => 0,
    };
    const ref = Elements.init(group);
    for (0..k) |zi| {
        if (orders[zi] != z_order) continue;
        const zv = unit(axes[zi]);
        var xs: [65]?V = undefined;
        var nx: usize = 0;
        if (x_order == 0) {
            // any perpendicular
            const t: V = if (@abs(zv[0]) < 0.9) .{ 1, 0, 0 } else .{ 0, 1, 0 };
            xs[0] = unit(cross(cross(zv, t), zv));
            nx = 1;
        } else {
            for (0..k) |xi| {
                if (orders[xi] != x_order or @abs(dot(axes[xi], zv)) > 1e-6) continue;
                xs[nx] = unit(axes[xi]);
                nx += 1;
            }
        }
        for (xs[0..nx]) |maybe| {
            for ([_]f64{ 1, -1 }) |sg| {
                const xv0 = maybe.?;
                const xv: V = .{ sg * xv0[0], sg * xv0[1], sg * xv0[2] };
                const yv = cross(zv, xv);
                const a = fromColumns(xv, yv, zv);
                // every A h A⁻¹ among the rotations
                const ok = for (ref.q[0..ref.n]) |h| {
                    const c = mul(mul(a, h), .{ a[0], -a[1], -a[2], -a[3] });
                    const found = for (rotations) |q| {
                        if (@abs(dot4(c, q)) > 1 - 1e-6) break true;
                    } else false;
                    if (!found) break false;
                } else true;
                if (ok) return .{ .group = group, .a = a };
            }
        }
    }
    return error.UnknownRotationGroup;
}

/// The unit quaternion of the rotation matrix with these columns.
fn fromColumns(x: V, y: V, z: V) Q {
    const m00 = x[0];
    const m11 = y[1];
    const m22 = z[2];
    const tr = m00 + m11 + m22;
    var q: Q = undefined;
    if (tr > 0) {
        const s = @sqrt(tr + 1) * 2;
        q = .{ 0.25 * s, (y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s };
    } else if (m00 > m11 and m00 > m22) {
        const s = @sqrt(1 + m00 - m11 - m22) * 2;
        q = .{ (y[2] - z[1]) / s, 0.25 * s, (y[0] + x[1]) / s, (z[0] + x[2]) / s };
    } else if (m11 > m22) {
        const s = @sqrt(1 + m11 - m00 - m22) * 2;
        q = .{ (z[0] - x[2]) / s, (y[0] + x[1]) / s, 0.25 * s, (z[1] + y[2]) / s };
    } else {
        const s = @sqrt(1 + m22 - m00 - m11) * 2;
        q = .{ (x[1] - y[0]) / s, (z[0] + x[2]) / s, (z[1] + y[2]) / s, 0.25 * s };
    }
    return normalize4(q);
}

test "hopf directions: counts, unit length, one per orbit of the root's mesh times the cosets" {
    const gpa = std.testing.allocator;
    for ([_]Group{ .C1, .C2, .C3, .C4, .C6, .D2, .D3, .D4, .D6, .T, .O }) |g| {
        const f: u32 = 6;
        const d = try directions(gpa, g, f);
        defer gpa.free(d);
        for (d) |v| try std.testing.expectApproxEqAbs(@as(f64, 1), @sqrt(dot(v, v)), 1e-12);
        // about |V| / |H| directions (orbits with a stabilizer give fewer)
        const nv: f64 = @floatFromInt(nodeCount(rootOf(g), f));
        const want = nv / @as(f64, @floatFromInt(order(g)));
        try std.testing.expect(@as(f64, @floatFromInt(d.len)) >= want and @as(f64, @floatFromInt(d.len)) <= want * 1.2 + 4);
        if (g == .C1) try std.testing.expectEqual(nodeCount(.I, f), @as(u32, @intCast(d.len)));
        // no two directions are images of each other under the group
        const e = Elements.init(g);
        for (d, 0..) |u, i| {
            for (d[i + 1 ..]) |w| {
                for (e.q[0..e.n]) |h| {
                    const img = rotate(h, w);
                    try std.testing.expect(dot(img, u) < 1 - 1e-9);
                }
            }
        }
    }
}

test "hopf match: a standard group rotated is found with its rotation" {
    for ([_]Group{ .C2, .C3, .C4, .C6, .D2, .D3, .D4, .D6, .T, .O }) |g| {
        const e = Elements.init(g);
        const a = normalize4(.{ 0.8, 0.3, -0.4, 0.33 });
        var rots: [60][4]f64 = undefined;
        for (e.q[0..e.n], 0..) |h, i| rots[i] = mul(mul(a, h), .{ a[0], -a[1], -a[2], -a[3] });
        const m = try match(rots[0..e.n]);
        try std.testing.expectEqual(g, m.group);
        for (e.q[0..e.n]) |h| {
            const c = mul(mul(m.a, h), .{ m.a[0], -m.a[1], -m.a[2], -m.a[3] });
            const found = for (rots[0..e.n]) |q| {
                if (@abs(dot4(c, q)) > 1 - 1e-6) break true;
            } else false;
            try std.testing.expect(found);
        }
    }
}

test "hopf directions cover the sphere: every direction is near an image of one" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    for ([_]Group{ .C1, .C2, .C4, .D2, .D3, .D6, .T, .O }) |g| {
        const f: u32 = 8;
        const d = try directions(gpa, g, f);
        defer gpa.free(d);
        const e = Elements.init(g);
        var worst: f64 = 0;
        for (0..500) |_| {
            const u = unit(.{ r.floatNorm(f64), r.floatNorm(f64), r.floatNorm(f64) });
            var best: f64 = -1;
            for (d) |w| for (e.q[0..e.n]) |h| {
                best = @max(best, dot(rotate(h, w), u));
            };
            worst = @max(worst, std.math.acos(@min(best, 1)));
        }
        try std.testing.expect(worst < 0.8 * spacing(g, f));
    }
}

test "hopf points: n |V| / |H| orientations, none equivalent to another" {
    const gpa = std.testing.allocator;
    for ([_]Group{ .C1, .C2, .D2, .D4, .D6, .T, .O }) |g| {
        const f: u32 = 3;
        const q = try points(gpa, g, f);
        defer gpa.free(q);
        try std.testing.expectEqual(count(g, f), q.len);
        const e = Elements.init(g);
        for (q, 0..) |a, i| {
            try std.testing.expectApproxEqAbs(@as(f64, 1), @sqrt(dot4(a, a)), 1e-12);
            for (q[i + 1 ..]) |b| for (e.q[0..e.n]) |h| {
                try std.testing.expect(@abs(dot4(mul(h, a), b)) < 1 - 1e-9);
            };
        }
    }
}
