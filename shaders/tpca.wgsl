// 2DTPCA: a dictionary's components in the t-product's algebra (after common.wgsl). A batch is
// a stack of real tensors T[n][r][c] (items, rows, columns), transformed along the columns: of C
// columns, the F = C / 2 + 1 frequencies a real signal has (the rest are their conjugates).
// Stage one takes the patterns themselves (rows of pixels, transformed along the width) to
// components per frequency; stage two takes those coefficients with the pattern's width as its
// rows, transformed along the components.
//
//   tdft    T̂[f][n][r] = Σ_c T[n][r][c] e^(−2πi f c / C)
//   tcov    cov[f][a][b] += Σ_n T̂[f][n][a] conj(T̂[f][n][b]): each frequency's covariance over
//           the rows, which the host decomposes
//   tproj   P[f][n][j] = Σ_r conj(U[f][r][j]) T̂[f][n][r]: each frequency's coefficients in its
//           leading eigenvectors
//   tidft   the real signal of those coefficients again along the columns, written with the
//           column as the row and the component as the column: out[row0 + n][c][j]

struct TpcaP {
    // items, rows, columns, frequencies (C / 2 + 1)
    n: u32,
    r: u32,
    c: u32,
    f: u32,
    // components per frequency
    j: u32,
    grid_x: u32,
    // tidft: the first output item
    row0: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> tp: TpcaP;
@group(0) @binding(1) var<storage, read> t_real: array<f32>;
@group(0) @binding(2) var<storage, read> t_spec: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> t_spec_out: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> t_basis: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> t_real_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> t_cov: array<vec2<f32>>;


// (TAU from common.wgsl)
// e^(2πi t / C) for t in [0, C): exactly 1 and −1 at t = 0 and t = C / 2, so that the transforms
// of the first and the middle frequency of a real signal are real
fn twiddle(t: u32, c: u32) -> vec2<f32> {
    if (t == 0u) { return vec2<f32>(1.0, 0.0); }
    if (2u * t == c) { return vec2<f32>(-1.0, 0.0); }
    let a = TAU * f32(t) / f32(c);
    return vec2<f32>(cos(a), sin(a));
}

@compute @workgroup_size(64)
fn tdft(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let id = flat_id(wid, lid, tp.grid_x, 64u);
    if (id >= tp.f * tp.n * tp.r) { return; }
    let r = id % tp.r;
    let n = (id / tp.r) % tp.n;
    let f = id / (tp.r * tp.n);
    let base = (n * tp.r + r) * tp.c;
    var acc = vec2<f32>(0.0);
    var t = 0u;
    for (var c = 0u; c < tp.c; c = c + 1u) {
        let w = twiddle(t, tp.c);
        // e^(−iθ)
        acc = acc + t_real[base + c] * vec2<f32>(w.x, -w.y);
        t = t + f;
        if (t >= tp.c) { t = t - tp.c; }
    }
    t_spec_out[id] = acc;
}

@compute @workgroup_size(64)
fn tcov(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let id = flat_id(wid, lid, tp.grid_x, 64u);
    if (id >= tp.f * tp.r * tp.r) { return; }
    let b = id % tp.r;
    let a = (id / tp.r) % tp.r;
    let f = id / (tp.r * tp.r);
    var acc = vec2<f32>(0.0);
    for (var n = 0u; n < tp.n; n = n + 1u) {
        let o = (f * tp.n + n) * tp.r;
        let x = t_spec[o + a];
        let y = t_spec[o + b];
        acc = acc + vec2<f32>(x.x * y.x + x.y * y.y, x.y * y.x - x.x * y.y);
    }
    t_cov[id] = t_cov[id] + acc;
}

@compute @workgroup_size(64)
fn tproj(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let id = flat_id(wid, lid, tp.grid_x, 64u);
    if (id >= tp.f * tp.n * tp.j) { return; }
    let j = id % tp.j;
    let n = (id / tp.j) % tp.n;
    let f = id / (tp.j * tp.n);
    let xo = (f * tp.n + n) * tp.r;
    let uo = f * tp.r * tp.j + j;
    var acc = vec2<f32>(0.0);
    for (var r = 0u; r < tp.r; r = r + 1u) {
        let u = t_basis[uo + r * tp.j];
        let x = t_spec[xo + r];
        acc = acc + vec2<f32>(u.x * x.x + u.y * x.y, u.x * x.y - u.y * x.x);
    }
    t_spec_out[id] = acc;
}

@compute @workgroup_size(64)
fn tidft(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let id = flat_id(wid, lid, tp.grid_x, 64u);
    if (id >= tp.n * tp.c * tp.j) { return; }
    let j = id % tp.j;
    let c = (id / tp.j) % tp.c;
    let n = id / (tp.j * tp.c);
    var acc = 0.0;
    var t = 0u;
    for (var f = 0u; f < tp.f; f = f + 1u) {
        let x = t_spec[(f * tp.n + n) * tp.j + j];
        let w = twiddle(t, tp.c);
        // the first frequency and (C even) the middle one once, the others with their conjugates
        let m = select(2.0, 1.0, f == 0u || 2u * f == tp.c);
        acc = acc + m * (x.x * w.x - x.y * w.y);
        t = t + c;
        if (t >= tp.c) { t = t - tp.c; }
    }
    t_real_out[((tp.row0 + n) * tp.c + c) * tp.j + j] = acc / f32(tp.c);
}
