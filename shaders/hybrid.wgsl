// The hybrid search (after common.wgsl; hybrid.zig): a dictionary of crystal directions at the
// pattern centre, and the in-plane angle about it by FFT. Rotating the crystal about the ray
// from the source to the pattern centre (the detector's normal) turns the gnomonic pattern
// rigidly about the pattern centre: on a polar grid about it (ring j at gnomonic radius
// (j + ½) ρ0, M samples a ring) that rotation is a cyclic shift. A template per crystal direction
// at the pattern centre (hybrid_templates, in detector.wgsl) then serves every in-plane angle, and
// the NCC at all of them is, per angular frequency k, Σ_ring conj(P̂[k][ring]) T̂[k][ring],
// followed by one inverse FFT over k.
//
//   hy_spec    each pattern on the grid about its own pattern centre (from its detector
//               position), weighted by area × the mask, and each ring's angular spectrum, the
//               first K frequencies, [item][k][ring]: two rings to a complex FFT
//   hy_rfft    the same for the templates' real values, [k][ring][item]
//   hy_den     each template's norm under the reference mask at every in-plane angle (the mask
//               does not turn with the pattern)
//   hy_gemm    G[k][b][n] = Σ_ring conj(P[b][k][ring]) T[k][ring][n], a complex GEMM per k
//               (workgroup_id.z), 64 patterns by 64 templates a workgroup
//   hy_peak    2 · (1024 / MO) templates of one pattern a workgroup: their MO-point inverse
//               FFTs two to a complex FFT (both outputs are real), divided by M × the norm, the
//               best of them all
//   hy_peak256 the same for MO = 256, 16 templates a workgroup: each FFT as 16 × 16, a
//               16-point DFT in registers, the twiddles, one exchange through workgroup memory,
//               a 16-point DFT again
//   hy_fold    per pattern, the best of the template groups, as an orientation:
//               q0[n] ⊗ (a turn of γ about the pattern centre's ray)

struct HyP {
    // items, rings, samples a ring, frequencies kept (0 … k − 1)
    n: u32,
    r: u32,
    m: u32,
    k: u32,
    // in-plane angles scored, templates (in this slice), pattern height and width
    mo: u32,
    nt: u32,
    h: u32,
    w: u32,
    grid_x: u32,
    // hy_rfft/hy_den: the first template's index; hy_peak: the slice's first template group
    t0: u32,
    // hy_fold: the first output item
    out0: u32,
    // hy_peak, hy_fold: template groups in all slices
    groups: u32,
    rho0: f32,
    // Σ area × mask (reference)
    sw: f32,
    pad1: f32,
    pad2: f32,
    // the detector's row and column directions (unit, pixels), the pattern centre's ray a and
    // the in-plane pair e1, e2 (e1 × e2 = a), all in the sample frame
    c0: vec4<f32>,
    c1: vec4<f32>,
    a: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
    // mask centre (row, col), squared radius (≤ 0: none)
    mask: vec4<f32>,
};

@group(0) @binding(0) var<uniform> dq: HyP;
@group(0) @binding(1) var<storage, read> d_pats: array<f32>;
@group(0) @binding(2) var<storage, read> d_items: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> d_real: array<f32>;
@group(0) @binding(4) var<storage, read> d_real_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> d_spec: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> d_tspec: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> d_pspec: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> d_jw: array<f32>;
@group(0) @binding(9) var<storage, read_write> d_g: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read> d_g_in: array<vec2<f32>>;
@group(0) @binding(11) var<storage, read> d_den: array<f32>;
@group(0) @binding(12) var<storage, read_write> d_part: array<u32>;
@group(0) @binding(13) var<storage, read> d_part_in: array<u32>;
@group(0) @binding(14) var<storage, read> d_q0: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> d_peaks: array<f32>;

fn in_mask_d(row: f32, col: f32) -> bool {
    let dr = row - dq.mask.x;
    let dc = col - dq.mask.y;
    return dq.mask.z <= 0.0 || dr * dr + dc * dc <= dq.mask.z;
}

var<workgroup> fx: array<vec2<f32>, 1024>;
var<workgroup> tw: array<vec2<f32>, 512>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn log2u(n: u32) -> u32 {
    return 31u - countLeadingZeros(n);
}

// the pattern at (row, col), bilinear, and 0 outside the detector or the mask
fn ring_value(base: u32, row: f32, col: f32) -> f32 {
    if (row < 0.0 || col < 0.0 || row > f32(dq.h - 1u) || col > f32(dq.w - 1u) || !in_mask_d(row, col)) {
        return 0.0;
    }
    let r0 = min(u32(row), dq.h - 2u);
    let c0 = min(u32(col), dq.w - 2u);
    let fr = row - f32(r0);
    let fc = col - f32(c0);
    let o = base + r0 * dq.w + c0;
    return mix(mix(d_pats[o], d_pats[o + 1u], fc), mix(d_pats[o + dq.w], d_pats[o + dq.w + 1u], fc), fr);
}

// The patterns' spectra: a workgroup takes 1024 / M pairs of rings of one pattern, each pair one
// complex FFT (ring 2i the real part, ring 2i + 1 the imaginary), sampled straight into
// workgroup memory. The values are (j + ½) × the mask × the pattern as prep left it: zero-mean
// and unit-norm under the mask, and the grid reaches past the mask for every pattern of the
// map (hybrid.zig), so near enough so under the grid's area weights too (the NCC's numerator
// wants the pattern centred; its norm is the same for every template).
@compute @workgroup_size(256)
fn hy_spec(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let m = dq.m;
    let per = 1024u / m;
    let pairs = (dq.r + 1u) / 2u;
    let groups = (pairs + per - 1u) / per;
    let id = wid.y * dq.grid_x + wid.x;
    if (id >= dq.n * groups) { return; }
    let b = id / groups;
    let g0 = (id % groups) * per;
    let it = d_items[b];
    let t = it.xyz;
    // the pattern centre (row, col) and the source's distance, pixels
    let pc = vec3<f32>(-dot(t, dq.c0.xyz), -dot(t, dq.c1.xyz), dot(t, dq.a.xyz));
    // a ring point's offset (row, col) per unit of ρ cos θ and of ρ sin θ
    let dr = pc.z * vec2<f32>(dot(dq.e1.xyz, dq.c0.xyz), dot(dq.e2.xyz, dq.c0.xyz));
    let dc = pc.z * vec2<f32>(dot(dq.e1.xyz, dq.c1.xyz), dot(dq.e2.xyz, dq.c1.xyz));
    let base = u32(it.w) * dq.h * dq.w;
    let bits = log2u(m);
    let half_m = m / 2u;
    for (var i = lid; i < half_m; i = i + 256u) {
        let ang = -TAU * f32(i) / f32(m);
        tw[i] = vec2<f32>(cos(ang), sin(ang));
    }
    workgroupBarrier();
    for (var i = lid; i < per * m; i = i + 256u) {
        let p = i / m;
        let s = i % m;
        let j = 2u * (g0 + p);
        // (cos θ, sin θ) of sample s: the table holds e^(−iθ) for the first half turn
        let e = select(tw[s % half_m], -tw[s % half_m], s >= half_m);
        let cs = vec2<f32>(e.x, -e.y);
        var z = vec2<f32>(0.0);
        if (j < dq.r) {
            let rho = (f32(j) + 0.5) * dq.rho0;
            z.x = (f32(j) + 0.5) * ring_value(base, pc.x + rho * dot(dr, cs), pc.y + rho * dot(dc, cs));
            if (j + 1u < dq.r) {
                let rho1 = rho + dq.rho0;
                z.y = (f32(j) + 1.5) * ring_value(base, pc.x + rho1 * dot(dr, cs), pc.y + rho1 * dot(dc, cs));
            }
        }
        fx[p * m + (reverseBits(s) >> (32u - bits))] = z;
    }
    workgroupBarrier();
    var st = 2u;
    loop {
        if (st > m) { break; }
        let half = st / 2u;
        let step = m / st;
        for (var bi = lid; bi < per * half_m; bi = bi + 256u) {
            let p = bi / half_m;
            let bb = bi % half_m;
            let pos = bb % half;
            let i = p * m + (bb / half) * st + pos;
            let u = cmul(tw[pos * step], fx[i + half]);
            fx[i + half] = fx[i] - u;
            fx[i] = fx[i] + u;
        }
        workgroupBarrier();
        st = st * 2u;
    }
    // the two rings' spectra from Z[k] = A[k] + i B[k], A and B real: A[k] = (Z[k] + conj Z[−k]) / 2,
    // B[k] = (Z[k] − conj Z[−k]) / 2i; a ring's frequencies next to each other's
    let kr = dq.k * 2u;
    for (var i = lid; i < per * kr; i = i + 256u) {
        let p = i / kr;
        let odd = i % 2u;
        let k = (i % kr) / 2u;
        let j = 2u * (g0 + p) + odd;
        if (j < dq.r) {
            let z = fx[p * m + k];
            let w = fx[p * m + (m - k) % m];
            let zc = vec2<f32>(w.x, -w.y);
            let d = z - zc;
            d_spec[(b * dq.k + k) * dq.r + j] = select(0.5 * (z + zc), vec2<f32>(0.5 * d.y, -0.5 * d.x), odd == 1u);
        }
    }
}

// each ring's spectrum (radix-2, workgroup memory), the first K frequencies into
// d_spec[(k · R + ring) · nt + t0 + item] (patterns: nt = n, t0 = 0)
@compute @workgroup_size(64)
fn hy_rfft(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let row = wid.y * dq.grid_x + wid.x;
    if (row >= dq.n * dq.r) { return; }
    let bits = log2u(dq.m);
    for (var i = lid; i < dq.m; i = i + 64u) {
        fx[reverseBits(i) >> (32u - bits)] = vec2<f32>(d_real_in[row * dq.m + i], 0.0);
    }
    workgroupBarrier();
    var s = 2u;
    loop {
        if (s > dq.m) { break; }
        let half = s / 2u;
        for (var b = lid; b < dq.m / 2u; b = b + 64u) {
            let pos = b % half;
            let i = (b / half) * s + pos;
            let ang = -TAU * f32(pos) / f32(s);
            let t = cmul(vec2<f32>(cos(ang), sin(ang)), fx[i + half]);
            fx[i + half] = fx[i] - t;
            fx[i] = fx[i] + t;
        }
        workgroupBarrier();
        s = s * 2u;
    }
    let item = row / dq.r;
    let j = row % dq.r;
    for (var k = lid; k < dq.k; k = k + 64u) {
        d_spec[(k * dq.r + j) * dq.nt + dq.t0 + item] = fx[k];
    }
}

// the inverse of the template's norm under the reference mask (d_jw: area × mask) at each of
// MO angles, templates t0 … of a chunk of the real templates
@compute @workgroup_size(64)
fn hy_den(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let id = flat_id(wid, lid, dq.grid_x, 64u);
    if (id >= dq.n * dq.mo) { return; }
    let t = id / dq.mo;
    let sh = (id % dq.mo) * (dq.m / dq.mo);
    var s1 = 0.0;
    var s2 = 0.0;
    let base = t * dq.r * dq.m;
    for (var j = 0u; j < dq.r; j = j + 1u) {
        for (var m = 0u; m < dq.m; m = m + 1u) {
            let w = d_jw[j * dq.m + m];
            if (w != 0.0) {
                let v = d_real_in[base + j * dq.m + (m + sh) % dq.m];
                s1 = s1 + w * v;
                s2 = s2 + w * v * v;
            }
        }
    }
    d_real[(dq.t0 + t) * dq.mo + id % dq.mo] = inverseSqrt(max(s2 - s1 * s1 / dq.sw, 1e-20));
}

// (the patterns' rows 65 apart: their tile is written eight rings of a pattern at a time)
var<workgroup> ga: array<vec2<f32>, 520>;
var<workgroup> gb: array<vec2<f32>, 512>;

// a thread's four templates sixteen apart: a warp's reads of the templates' tile then fall on
// consecutive words
fn put4(b: u32, n0: u32, k: u32, re: vec4<f32>, im: vec4<f32>) {
    if (b >= dq.n) { return; }
    let o = (k * dq.n + b) * dq.nt;
    if (n0 < dq.nt) { d_g[o + n0] = vec2<f32>(re.x, im.x); }
    if (n0 + 16u < dq.nt) { d_g[o + n0 + 16u] = vec2<f32>(re.y, im.y); }
    if (n0 + 32u < dq.nt) { d_g[o + n0 + 32u] = vec2<f32>(re.z, im.z); }
    if (n0 + 48u < dq.nt) { d_g[o + n0 + 48u] = vec2<f32>(re.w, im.w); }
}

@compute @workgroup_size(256)
fn hy_gemm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b0 = wid.x * 64u;
    let n0 = wid.y * 64u;
    let k = wid.z;
    let tx = lid % 16u;
    let ty = lid / 16u;
    let lr = lid % 64u;
    let lj = lid / 64u;
    var r0 = vec4<f32>(0.0);
    var i0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var i1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    var i2 = vec4<f32>(0.0);
    var r3 = vec4<f32>(0.0);
    var i3 = vec4<f32>(0.0);
    // (rings too small to hold frequency k, π(j + ½) < k at a pixel a ring, hold only the
    // interpolation's residue: skipped, whole blocks of eight)
    let js = (u32(max(f32(k) / 3.14159265 - 0.5, 0.0)) / 8u) * 8u;
    for (var j0 = js; j0 < dq.r; j0 = j0 + 8u) {
        for (var h = 0u; h < 2u; h = h + 1u) {
            let jj = lj + 4u * h;
            let j = j0 + jj;
            var vb = vec2<f32>(0.0);
            if (j < dq.r && n0 + lr < dq.nt) { vb = d_tspec[(k * dq.r + j) * dq.nt + n0 + lr]; }
            gb[jj * 64u + lr] = vb;
            // (the patterns' tile eight rings of a pattern at a time: [b][k][ring])
            let pa = lid + 256u * h;
            let pb = pa / 8u;
            let pj = j0 + pa % 8u;
            var va = vec2<f32>(0.0);
            if (pj < dq.r && b0 + pb < dq.n) { va = d_pspec[((b0 + pb) * dq.k + k) * dq.r + pj]; }
            ga[(pa % 8u) * 65u + pb] = va;
        }
        workgroupBarrier();
        for (var jj = 0u; jj < 8u; jj = jj + 1u) {
            let ab = jj * 65u + ty * 4u;
            let tb = jj * 64u + tx;
            let t0 = gb[tb];
            let t1 = gb[tb + 16u];
            let t2 = gb[tb + 32u];
            let t3 = gb[tb + 48u];
            let tre = vec4<f32>(t0.x, t1.x, t2.x, t3.x);
            let tim = vec4<f32>(t0.y, t1.y, t2.y, t3.y);
            // conj(a) t
            let a0 = ga[ab];
            r0 = r0 + a0.x * tre + a0.y * tim;
            i0 = i0 + a0.x * tim - a0.y * tre;
            let a1 = ga[ab + 1u];
            r1 = r1 + a1.x * tre + a1.y * tim;
            i1 = i1 + a1.x * tim - a1.y * tre;
            let a2 = ga[ab + 2u];
            r2 = r2 + a2.x * tre + a2.y * tim;
            i2 = i2 + a2.x * tim - a2.y * tre;
            let a3 = ga[ab + 3u];
            r3 = r3 + a3.x * tre + a3.y * tim;
            i3 = i3 + a3.x * tim - a3.y * tre;
        }
        workgroupBarrier();
    }
    let b = b0 + ty * 4u;
    let n = n0 + tx;
    put4(b, n, k, r0, i0);
    put4(b + 1u, n, k, r1, i1);
    put4(b + 2u, n, k, r2, i2);
    put4(b + 3u, n, k, r3, i3);
}

var<workgroup> pv: array<f32, 256>;
var<workgroup> pg: array<u32, 256>;

@compute @workgroup_size(256)
fn hy_peak(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let ng = wid.x;
    let b = wid.y;
    let mo = dq.mo;
    let half_mo = mo / 2u;
    let bits = log2u(mo);
    let ffts = 1024u / mo;
    let tpl = 2u * ffts;
    let n0 = ng * tpl;
    for (var i = lid; i < half_mo; i = i + 256u) {
        let ang = TAU * f32(i) / f32(mo);
        tw[i] = vec2<f32>(cos(ang), sin(ang));
    }
    for (var i = lid; i < 1024u; i = i + 256u) { fx[i] = vec2<f32>(0.0); }
    workgroupBarrier();
    for (var i = lid; i < ffts * dq.k; i = i + 256u) {
        let f = i % ffts;
        let k = i / ffts;
        let na = n0 + 2u * f;
        var ga2 = vec2<f32>(0.0);
        var gb2 = vec2<f32>(0.0);
        if (na < dq.nt) { ga2 = d_g_in[(k * dq.n + b) * dq.nt + na]; }
        if (na + 1u < dq.nt) { gb2 = d_g_in[(k * dq.n + b) * dq.nt + na + 1u]; }
        // ga + i gb at k; at −k the conjugates' sum conj(ga) + i conj(gb)
        fx[f * mo + (reverseBits(k) >> (32u - bits))] = vec2<f32>(ga2.x - gb2.y, ga2.y + gb2.x);
        if (k > 0u && 2u * k < mo) {
            fx[f * mo + (reverseBits(mo - k) >> (32u - bits))] = vec2<f32>(ga2.x + gb2.y, gb2.x - ga2.y);
        }
    }
    workgroupBarrier();
    var s = 2u;
    loop {
        if (s > mo) { break; }
        let half = s / 2u;
        let tstep = mo / s;
        for (var bi = lid; bi < ffts * half_mo; bi = bi + 256u) {
            let f = bi / half_mo;
            let bb = bi % half_mo;
            let pos = bb % half;
            let i = f * mo + (bb / half) * s + pos;
            let t = cmul(tw[pos * tstep], fx[i + half]);
            fx[i + half] = fx[i] - t;
            fx[i] = fx[i] + t;
        }
        workgroupBarrier();
        s = s * 2u;
    }
    let per = 256u / tpl;
    let t = lid / per;
    let q = lid % per;
    let n = n0 + t;
    let f = t / 2u;
    var lv = -3.0e38;
    var lg = 0u;
    if (n < dq.nt) {
        for (var gi = q; gi < mo; gi = gi + per) {
            let z = fx[f * mo + gi];
            let c = select(z.x, z.y, (t & 1u) == 1u);
            let v = c * d_den[(dq.t0 * tpl + n) * mo + gi] / f32(dq.m);
            if (v > lv) { lv = v; lg = gi; }
        }
    }
    pv[lid] = lv;
    pg[lid] = (t << 16u) | lg;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (lid < st && pv[lid + st] > pv[lid]) { pv[lid] = pv[lid + st]; pg[lid] = pg[lid + st]; }
        workgroupBarrier();
    }
    if (lid == 0u) {
        // the slice's groups follow the earlier slices' (t0: its first group)
        let o = (b * dq.groups + dq.t0 + ng) * 3u;
        d_part[o] = bitcast<u32>(pv[0]);
        d_part[o + 1u] = dq.t0 * tpl + n0 + (pg[0] >> 16u);
        d_part[o + 2u] = pg[0] & 0xffffu;
    }
}

// ── the peaks at 256 in-plane angles ──
// c[b + 16 a] = Σ_r e^(2πi ra / 16) · e^(2πi rb / 256) · Σ_m Z[r + 16 m] e^(2πi mb / 16): thread r
// of an FFT takes the inner sums (a 16-point DFT of its Z[r + 16 m]), then thread b the outer.

struct C4 { y0: vec2<f32>, y1: vec2<f32>, y2: vec2<f32>, y3: vec2<f32> };
struct C16 {
    x0: vec2<f32>, x1: vec2<f32>, x2: vec2<f32>, x3: vec2<f32>,
    x4: vec2<f32>, x5: vec2<f32>, x6: vec2<f32>, x7: vec2<f32>,
    x8: vec2<f32>, x9: vec2<f32>, x10: vec2<f32>, x11: vec2<f32>,
    x12: vec2<f32>, x13: vec2<f32>, x14: vec2<f32>, x15: vec2<f32>,
};

fn imul(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.y, a.x);
}

// y_k = Σ_m a_m i^(mk)
fn fft4i(a0: vec2<f32>, a1: vec2<f32>, a2: vec2<f32>, a3: vec2<f32>) -> C4 {
    let t0 = a0 + a2;
    let t1 = a0 - a2;
    let t2 = a1 + a3;
    let t3 = imul(a1 - a3);
    return C4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

const W1 = vec2<f32>(0.92387953251, 0.38268343236);
const W2 = vec2<f32>(0.70710678119, 0.70710678119);
const W3 = vec2<f32>(0.38268343236, 0.92387953251);
const W6 = vec2<f32>(-0.70710678119, 0.70710678119);

// X_a = Σ_m x_m e^(2πi ma / 16), as 4 × 4 (m = m1 + 4 m2, a = a1 + 4 a2)
fn dft16i(v: C16) -> C16 {
    let u0 = fft4i(v.x0, v.x4, v.x8, v.x12);
    let u1 = fft4i(v.x1, v.x5, v.x9, v.x13);
    let u2 = fft4i(v.x2, v.x6, v.x10, v.x14);
    let u3 = fft4i(v.x3, v.x7, v.x11, v.x15);
    let r0 = fft4i(u0.y0, u1.y0, u2.y0, u3.y0);
    let r1 = fft4i(u0.y1, cmul(u1.y1, W1), cmul(u2.y1, W2), cmul(u3.y1, W3));
    let r2 = fft4i(u0.y2, cmul(u1.y2, W2), imul(u2.y2), cmul(u3.y2, W6));
    // (ω⁹ = −ω)
    let r3 = fft4i(u0.y3, cmul(u1.y3, W3), cmul(u2.y3, W6), -cmul(u3.y3, W1));
    return C16(r0.y0, r1.y0, r2.y0, r3.y0, r0.y1, r1.y1, r2.y1, r3.y1, r0.y2, r1.y2, r2.y2, r3.y2, r0.y3, r1.y3, r2.y3, r3.y3);
}

// Z[k] of templates na (real part) and na + 1 (imaginary) of pattern b: G at k for k < K, the
// conjugates' at 256 − k for 256 − k < K, else 0
fn zin(b: u32, na: u32, k: u32) -> vec2<f32> {
    let kk = select(256u - k, k, k < 128u);
    if (kk >= dq.k || (k >= 128u && kk == 0u)) { return vec2<f32>(0.0); }
    let o = (kk * dq.n + b) * dq.nt + na;
    var ga = vec2<f32>(0.0);
    var gb = vec2<f32>(0.0);
    if (na < dq.nt) { ga = d_g_in[o]; }
    if (na + 1u < dq.nt) { gb = d_g_in[o + 1u]; }
    // ga + i gb at k; at −k the conjugates' sum conj(ga) + i conj(gb)
    return select(vec2<f32>(ga.x + gb.y, gb.x - ga.y), vec2<f32>(ga.x - gb.y, ga.y + gb.x), k < 128u);
}

fn keep(lv: ptr<function, f32>, lg: ptr<function, u32>, v: f32, g: u32) {
    if (v > *lv) {
        *lv = v;
        *lg = g;
    }
}

// the exchange between the passes: 8 FFTs of 16 × 16, element (b, r) of FFT f at
// f · 256 + b · 16 + (r + b) % 16 (a row's threads in distinct banks either way)
var<workgroup> px: array<vec2<f32>, 2048>;

fn pxi(f: u32, b: u32, r: u32) -> u32 {
    return f * 256u + b * 16u + ((r + b) & 15u);
}

@compute @workgroup_size(128)
fn hy_peak256(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let ng = wid.x;
    let b = wid.y;
    let f = lid / 16u;
    let r = lid % 16u;
    // the group's first template, and this FFT's two
    let n0 = ng * 16u;
    let na = n0 + 2u * f;
    // pass one: thread r's inner DFT, times e^(2πi r b / 256)
    var y = dft16i(C16(zin(b, na, r), zin(b, na, r + 16u), zin(b, na, r + 32u), zin(b, na, r + 48u),
        zin(b, na, r + 64u), zin(b, na, r + 80u), zin(b, na, r + 96u), zin(b, na, r + 112u),
        zin(b, na, r + 128u), zin(b, na, r + 144u), zin(b, na, r + 160u), zin(b, na, r + 176u),
        zin(b, na, r + 192u), zin(b, na, r + 208u), zin(b, na, r + 224u), zin(b, na, r + 240u)));
    let ang = TAU * f32(r) / 256.0;
    let w1 = vec2<f32>(cos(ang), sin(ang));
    let w2 = cmul(w1, w1);
    let w3 = cmul(w2, w1);
    let w4 = cmul(w2, w2);
    let w5 = cmul(w4, w1);
    let w6 = cmul(w4, w2);
    let w7 = cmul(w4, w3);
    let w8 = cmul(w4, w4);
    px[pxi(f, 0u, r)] = y.x0;
    px[pxi(f, 1u, r)] = cmul(y.x1, w1);
    px[pxi(f, 2u, r)] = cmul(y.x2, w2);
    px[pxi(f, 3u, r)] = cmul(y.x3, w3);
    px[pxi(f, 4u, r)] = cmul(y.x4, w4);
    px[pxi(f, 5u, r)] = cmul(y.x5, w5);
    px[pxi(f, 6u, r)] = cmul(y.x6, w6);
    px[pxi(f, 7u, r)] = cmul(y.x7, w7);
    px[pxi(f, 8u, r)] = cmul(y.x8, w8);
    px[pxi(f, 9u, r)] = cmul(y.x9, cmul(w8, w1));
    px[pxi(f, 10u, r)] = cmul(y.x10, cmul(w8, w2));
    px[pxi(f, 11u, r)] = cmul(y.x11, cmul(w8, w3));
    px[pxi(f, 12u, r)] = cmul(y.x12, cmul(w8, w4));
    px[pxi(f, 13u, r)] = cmul(y.x13, cmul(w8, w5));
    px[pxi(f, 14u, r)] = cmul(y.x14, cmul(w8, w6));
    px[pxi(f, 15u, r)] = cmul(y.x15, cmul(w8, w7));
    workgroupBarrier();
    // pass two: thread b (= r here) takes the angles b + 16 a
    let bb = r;
    let c = dft16i(C16(px[pxi(f, bb, 0u)], px[pxi(f, bb, 1u)], px[pxi(f, bb, 2u)], px[pxi(f, bb, 3u)],
        px[pxi(f, bb, 4u)], px[pxi(f, bb, 5u)], px[pxi(f, bb, 6u)], px[pxi(f, bb, 7u)],
        px[pxi(f, bb, 8u)], px[pxi(f, bb, 9u)], px[pxi(f, bb, 10u)], px[pxi(f, bb, 11u)],
        px[pxi(f, bb, 12u)], px[pxi(f, bb, 13u)], px[pxi(f, bb, 14u)], px[pxi(f, bb, 15u)]));
    // divided by M × the norm (d_den holds its inverse), the best of the thread's 32
    var lv = -3.0e38;
    var lg = 0u;
    let da = (dq.t0 * 16u + na) * 256u + bb;
    let ok_a = na < dq.nt;
    let ok_b = na + 1u < dq.nt;
    let inv_m = 1.0 / f32(dq.m);
    let ga_ = ((2u * f) << 16u) | bb;
    let gb_ = ((2u * f + 1u) << 16u) | bb;
    if (ok_a) { keep(&lv, &lg, c.x0.x * d_den[da + 0u] * inv_m, ga_ | 0u); }
    if (ok_b) { keep(&lv, &lg, c.x0.y * d_den[da + 256u] * inv_m, gb_ | 0u); }
    if (ok_a) { keep(&lv, &lg, c.x1.x * d_den[da + 16u] * inv_m, ga_ | 16u); }
    if (ok_b) { keep(&lv, &lg, c.x1.y * d_den[da + 272u] * inv_m, gb_ | 16u); }
    if (ok_a) { keep(&lv, &lg, c.x2.x * d_den[da + 32u] * inv_m, ga_ | 32u); }
    if (ok_b) { keep(&lv, &lg, c.x2.y * d_den[da + 288u] * inv_m, gb_ | 32u); }
    if (ok_a) { keep(&lv, &lg, c.x3.x * d_den[da + 48u] * inv_m, ga_ | 48u); }
    if (ok_b) { keep(&lv, &lg, c.x3.y * d_den[da + 304u] * inv_m, gb_ | 48u); }
    if (ok_a) { keep(&lv, &lg, c.x4.x * d_den[da + 64u] * inv_m, ga_ | 64u); }
    if (ok_b) { keep(&lv, &lg, c.x4.y * d_den[da + 320u] * inv_m, gb_ | 64u); }
    if (ok_a) { keep(&lv, &lg, c.x5.x * d_den[da + 80u] * inv_m, ga_ | 80u); }
    if (ok_b) { keep(&lv, &lg, c.x5.y * d_den[da + 336u] * inv_m, gb_ | 80u); }
    if (ok_a) { keep(&lv, &lg, c.x6.x * d_den[da + 96u] * inv_m, ga_ | 96u); }
    if (ok_b) { keep(&lv, &lg, c.x6.y * d_den[da + 352u] * inv_m, gb_ | 96u); }
    if (ok_a) { keep(&lv, &lg, c.x7.x * d_den[da + 112u] * inv_m, ga_ | 112u); }
    if (ok_b) { keep(&lv, &lg, c.x7.y * d_den[da + 368u] * inv_m, gb_ | 112u); }
    if (ok_a) { keep(&lv, &lg, c.x8.x * d_den[da + 128u] * inv_m, ga_ | 128u); }
    if (ok_b) { keep(&lv, &lg, c.x8.y * d_den[da + 384u] * inv_m, gb_ | 128u); }
    if (ok_a) { keep(&lv, &lg, c.x9.x * d_den[da + 144u] * inv_m, ga_ | 144u); }
    if (ok_b) { keep(&lv, &lg, c.x9.y * d_den[da + 400u] * inv_m, gb_ | 144u); }
    if (ok_a) { keep(&lv, &lg, c.x10.x * d_den[da + 160u] * inv_m, ga_ | 160u); }
    if (ok_b) { keep(&lv, &lg, c.x10.y * d_den[da + 416u] * inv_m, gb_ | 160u); }
    if (ok_a) { keep(&lv, &lg, c.x11.x * d_den[da + 176u] * inv_m, ga_ | 176u); }
    if (ok_b) { keep(&lv, &lg, c.x11.y * d_den[da + 432u] * inv_m, gb_ | 176u); }
    if (ok_a) { keep(&lv, &lg, c.x12.x * d_den[da + 192u] * inv_m, ga_ | 192u); }
    if (ok_b) { keep(&lv, &lg, c.x12.y * d_den[da + 448u] * inv_m, gb_ | 192u); }
    if (ok_a) { keep(&lv, &lg, c.x13.x * d_den[da + 208u] * inv_m, ga_ | 208u); }
    if (ok_b) { keep(&lv, &lg, c.x13.y * d_den[da + 464u] * inv_m, gb_ | 208u); }
    if (ok_a) { keep(&lv, &lg, c.x14.x * d_den[da + 224u] * inv_m, ga_ | 224u); }
    if (ok_b) { keep(&lv, &lg, c.x14.y * d_den[da + 480u] * inv_m, gb_ | 224u); }
    if (ok_a) { keep(&lv, &lg, c.x15.x * d_den[da + 240u] * inv_m, ga_ | 240u); }
    if (ok_b) { keep(&lv, &lg, c.x15.y * d_den[da + 496u] * inv_m, gb_ | 240u); }
    workgroupBarrier();
    px[lid] = vec2<f32>(lv, bitcast<f32>(lg));
    workgroupBarrier();
    if (lid < 16u) {
        var bv = px[lid * 8u];
        for (var i = 1u; i < 8u; i = i + 1u) {
            let o = px[lid * 8u + i];
            if (o.x > bv.x) { bv = o; }
        }
        px[128u + lid] = bv;
    }
    workgroupBarrier();
    if (lid == 0u) {
        var bv = px[128u];
        for (var i = 1u; i < 16u; i = i + 1u) {
            let o = px[128u + i];
            if (o.x > bv.x) { bv = o; }
        }
        let g = bitcast<u32>(bv.y);
        // the slice's groups follow the earlier slices' (t0: its first group)
        let o = (b * dq.groups + dq.t0 + ng) * 3u;
        d_part[o] = bitcast<u32>(bv.x);
        d_part[o + 1u] = dq.t0 * 16u + n0 + (g >> 16u);
        d_part[o + 2u] = g & 0xffffu;
    }
}

@compute @workgroup_size(64)
fn hy_fold(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = flat_id(wid, lid, dq.grid_x, 64u);
    if (b >= dq.n) { return; }
    var bv = -3.0e38;
    var bn = 0u;
    var bg = 0u;
    for (var g = 0u; g < dq.groups; g = g + 1u) {
        let o = (b * dq.groups + g) * 3u;
        let v = bitcast<f32>(d_part_in[o]);
        if (v > bv) { bv = v; bn = d_part_in[o + 1u]; bg = d_part_in[o + 2u]; }
    }
    // the orientation: the template's, turned by γ about the pattern centre's ray (first)
    let gam = TAU * f32(bg) / f32(dq.mo);
    let r = vec4<f32>(cos(0.5 * gam), sin(0.5 * gam) * dq.a.xyz);
    let q = qmul(d_q0[bn], r);
    let o = (dq.out0 + b) * 8u;
    d_peaks[o] = q.x;
    d_peaks[o + 1u] = q.y;
    d_peaks[o + 2u] = q.z;
    d_peaks[o + 3u] = q.w;
    // (the NCC: the patterns' norm under the grid's weights is about √(M / 2π), prep's unit
    // norm over the detector's area)
    d_peaks[o + 4u] = bv * sqrt(TAU / f32(dq.m));
    d_peaks[o + 5u] = f32(bn);
    d_peaks[o + 6u] = gam;
    d_peaks[o + 7u] = 0.0;
}
