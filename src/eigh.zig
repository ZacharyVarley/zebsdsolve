//! A Hermitian matrix's eigenvalues and leading eigenvectors, in f64 on the host (2DTPCA's
//! covariances, one per frequency).
const std = @import("std");
const Allocator = std.mem.Allocator;

/// a complex number (re, im)
pub const Cx = [2]f64;

inline fn cmul(a: Cx, b: Cx) Cx {
    return .{ a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0] };
}

/// conj(a) b
inline fn cjmul(a: Cx, b: Cx) Cx {
    return .{ a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0] };
}

/// The eigenvalues of the n × n Hermitian `a` (row-major; overwritten) into `vals`, largest
/// first, and the eigenvectors of the leading m into `vecs` ([n][m]: column j is the j-th).
/// The reduction is LAPACK's (zhetd2, lower): Householder reflections H_i = I − τ_i v_i v_iᴴ
/// whose β is real, so that Qᴴ A Q is a real symmetric tridiagonal T; T's eigenvectors come
/// from implicit QL (tql2), and Q takes them to A's. A real `a` gives real eigenvectors.
pub fn eigh(gpa: Allocator, n: usize, a: []Cx, vals: []f64, vecs: []Cx, m: usize) !void {
    std.debug.assert(m <= n and a.len >= n * n and vals.len >= n and vecs.len >= n * m);
    if (n == 0) return;
    const d = try gpa.alloc(f64, n);
    defer gpa.free(d);
    const e = try gpa.alloc(f64, n);
    defer gpa.free(e);
    const tau = try gpa.alloc(Cx, n);
    defer gpa.free(tau);
    // reflector i's vector (1 at row i + 1) in row i
    const v = try gpa.alloc(Cx, n * n);
    defer gpa.free(v);
    const x = try gpa.alloc(Cx, n);
    defer gpa.free(x);
    @memset(e, 0);
    @memset(tau, .{ 0, 0 });
    for (0..n) |i| a[i * n + i][1] = 0;
    var i: usize = 0;
    while (i + 1 < n) : (i += 1) {
        const c0 = i + 1;
        const alpha = a[c0 * n + i];
        var xn2: f64 = 0;
        for (c0 + 1..n) |r| xn2 += a[r * n + i][0] * a[r * n + i][0] + a[r * n + i][1] * a[r * n + i][1];
        if (xn2 == 0 and alpha[1] == 0) {
            e[i] = alpha[0];
        } else {
            const nrm = @sqrt(alpha[0] * alpha[0] + alpha[1] * alpha[1] + xn2);
            const beta = if (alpha[0] >= 0) -nrm else nrm;
            const t: Cx = .{ (beta - alpha[0]) / beta, -alpha[1] / beta };
            // 1 / (α − β)
            const den: Cx = .{ alpha[0] - beta, alpha[1] };
            const dd = den[0] * den[0] + den[1] * den[1];
            const s: Cx = .{ den[0] / dd, -den[1] / dd };
            const vi = v[i * n ..][0..n];
            vi[c0] = .{ 1, 0 };
            for (c0 + 1..n) |r| vi[r] = cmul(s, a[r * n + i]);
            tau[i] = t;
            e[i] = beta;
            // x = τ A₂₂ v, then x − ½ τ (xᴴ v) v, then A₂₂ − v xᴴ − x vᴴ
            for (c0..n) |r| {
                var acc: Cx = .{ 0, 0 };
                const row = a[r * n ..][0..n];
                for (c0..n) |c| {
                    const p = cmul(row[c], vi[c]);
                    acc[0] += p[0];
                    acc[1] += p[1];
                }
                x[r] = cmul(t, acc);
            }
            var xv: Cx = .{ 0, 0 };
            for (c0..n) |r| {
                const p = cjmul(x[r], vi[r]);
                xv[0] += p[0];
                xv[1] += p[1];
            }
            const al = cmul(.{ -0.5 * t[0], -0.5 * t[1] }, xv);
            for (c0..n) |r| {
                const p = cmul(al, vi[r]);
                x[r][0] += p[0];
                x[r][1] += p[1];
            }
            for (c0..n) |r| {
                const row = a[r * n ..][0..n];
                const vr = vi[r];
                const xr = x[r];
                for (c0..n) |c| {
                    // v_r conj(x_c) + x_r conj(v_c)
                    const p = cjmul(x[c], vr);
                    const q = cjmul(vi[c], xr);
                    row[c][0] -= p[0] + q[0];
                    row[c][1] -= p[1] + q[1];
                }
            }
        }
        d[i] = a[i * n + i][0];
    }
    d[n - 1] = a[(n - 1) * n + n - 1][0];
    e[n - 1] = 0;
    // T's eigenvectors, column j in z[j n ..]
    const z = try gpa.alloc(f64, n * n);
    defer gpa.free(z);
    @memset(z, 0);
    for (0..n) |j| z[j * n + j] = 1;
    try tql2(n, d, e, z);
    const order = try gpa.alloc(u32, n);
    defer gpa.free(order);
    for (order, 0..) |*o, j| o.* = @intCast(j);
    std.sort.pdq(u32, order, d, struct {
        fn gt(dv: []f64, p: u32, q: u32) bool {
            return dv[p] > dv[q];
        }
    }.gt);
    for (order, 0..) |o, j| vals[j] = d[o];
    for (0..m) |j| {
        const zc = z[@as(usize, order[j]) * n ..][0..n];
        for (0..n) |r| x[r] = .{ zc[r], 0 };
        // Q z = H_0 H_1 … H_{n−2} z
        var ii: usize = n - 1;
        while (ii > 0) {
            ii -= 1;
            const t = tau[ii];
            if (t[0] == 0 and t[1] == 0) continue;
            const vi = v[ii * n ..][0..n];
            var s: Cx = .{ 0, 0 };
            for (ii + 1..n) |r| {
                const p = cjmul(vi[r], x[r]);
                s[0] += p[0];
                s[1] += p[1];
            }
            const ts = cmul(t, s);
            for (ii + 1..n) |r| {
                const p = cmul(ts, vi[r]);
                x[r][0] -= p[0];
                x[r][1] -= p[1];
            }
        }
        for (0..n) |r| vecs[r * m + j] = x[r];
    }
}

/// The eigenvalues (into d) and eigenvectors (columns of z, each contiguous: z[j n + row]) of
/// the symmetric tridiagonal matrix with diagonal d and subdiagonal e[0 … n − 2] (e[n − 1] is 0
/// and e is overwritten): implicit QL with Wilkinson's shift (tql2; Numerical Recipes' tqli).
fn tql2(n: usize, d: []f64, e: []f64, z: []f64) !void {
    const eps = std.math.floatEps(f64);
    var l: usize = 0;
    while (l < n) : (l += 1) {
        var iter: u32 = 0;
        while (true) {
            var m = l;
            while (m + 1 < n) : (m += 1) {
                const dd = @abs(d[m]) + @abs(d[m + 1]);
                if (@abs(e[m]) <= eps * dd) break;
            }
            if (m == l) break;
            iter += 1;
            if (iter > 90) return error.EigenNoConvergence;
            var g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            var r = std.math.hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + if (g >= 0) r else -r);
            var s: f64 = 1;
            var c: f64 = 1;
            var p: f64 = 0;
            var i: usize = m;
            var early = false;
            while (i > l) {
                i -= 1;
                const f = s * e[i];
                const b = c * e[i];
                r = std.math.hypot(f, g);
                e[i + 1] = r;
                if (r == 0) {
                    d[i + 1] -= p;
                    e[m] = 0;
                    early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                const z0 = z[i * n ..][0..n];
                const z1 = z[(i + 1) * n ..][0..n];
                for (z0, z1) |*a0, *a1| {
                    const ff = a1.*;
                    a1.* = s * a0.* + c * ff;
                    a0.* = c * a0.* - s * ff;
                }
            }
            if (early) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0;
        }
    }
}

fn checkEigh(n: usize, m: usize, real: bool, seed: u64) !void {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const a0 = try gpa.alloc(Cx, n * n);
    defer gpa.free(a0);
    // B Bᴴ for a random B: Hermitian, positive semidefinite, with a spread of eigenvalues
    const b = try gpa.alloc(Cx, n * n);
    defer gpa.free(b);
    for (b) |*x| x.* = .{ rnd.floatNorm(f64), if (real) 0 else rnd.floatNorm(f64) };
    for (0..n) |i| for (0..n) |j| {
        var acc: Cx = .{ 0, 0 };
        for (0..n) |t| {
            const p = cmul(b[i * n + t], .{ b[j * n + t][0], -b[j * n + t][1] });
            acc[0] += p[0] / @as(f64, @floatFromInt(t + 1));
            acc[1] += p[1] / @as(f64, @floatFromInt(t + 1));
        }
        a0[i * n + j] = acc;
    };
    const a = try gpa.dupe(Cx, a0);
    defer gpa.free(a);
    const vals = try gpa.alloc(f64, n);
    defer gpa.free(vals);
    const vecs = try gpa.alloc(Cx, n * m);
    defer gpa.free(vecs);
    try eigh(gpa, n, a, vals, vecs, m);
    var trace: f64 = 0;
    var sum: f64 = 0;
    for (0..n) |i| trace += a0[i * n + i][0];
    for (vals[0..n], 0..) |v, i| {
        sum += v;
        if (i > 0) try std.testing.expect(vals[i - 1] >= v);
    }
    try std.testing.expectApproxEqRel(trace, sum, 1e-10);
    for (0..m) |j| {
        // A v = λ v
        var err: f64 = 0;
        for (0..n) |r| {
            var acc: Cx = .{ 0, 0 };
            for (0..n) |c| {
                const p = cmul(a0[r * n + c], vecs[c * m + j]);
                acc[0] += p[0];
                acc[1] += p[1];
            }
            const dr = acc[0] - vals[j] * vecs[r * m + j][0];
            const di = acc[1] - vals[j] * vecs[r * m + j][1];
            err += dr * dr + di * di;
            if (real) try std.testing.expectEqual(@as(f64, 0), vecs[r * m + j][1]);
        }
        try std.testing.expect(@sqrt(err) < 1e-9 * @abs(vals[0]));
        // orthonormal
        for (0..m) |q| {
            var dot: Cx = .{ 0, 0 };
            for (0..n) |r| {
                const p = cjmul(vecs[r * m + j], vecs[r * m + q]);
                dot[0] += p[0];
                dot[1] += p[1];
            }
            try std.testing.expectApproxEqAbs(@as(f64, if (q == j) 1 else 0), dot[0], 1e-10);
            try std.testing.expectApproxEqAbs(@as(f64, 0), dot[1], 1e-10);
        }
    }
}

test "eigh: a Hermitian matrix's eigenvalues, largest first, and its leading eigenvectors" {
    try checkEigh(1, 1, false, 1);
    try checkEigh(2, 2, false, 2);
    try checkEigh(9, 4, false, 3);
    try checkEigh(60, 16, false, 4);
    try checkEigh(33, 33, false, 5);
}

test "eigh: a real symmetric matrix has real eigenvectors" {
    try checkEigh(12, 6, true, 6);
    try checkEigh(61, 20, true, 7);
}
