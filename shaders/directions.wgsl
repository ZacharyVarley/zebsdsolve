// The direction search (after common.wgsl; directions.zig). Rotating the crystal about the ray
// from the source to the pattern centre (the detector's normal) turns the gnomonic pattern
// rigidly about the pattern centre: on a polar grid about it (ring j at gnomonic radius
// (j + ½) ρ0, M samples a ring) that rotation is a cyclic shift. A template per crystal direction
// at the pattern centre (dir_templates, in detector.wgsl) then serves every in-plane angle, and
// the NCC at all of them is, per angular frequency k, Σ_ring conj(P̂[k][ring]) T̂[k][ring],
// followed by one inverse FFT over k.
//
//   dir_polar   each pattern on the grid about its own pattern centre (from its detector
//               position), weighted by area × the mask, zero-mean and unit-norm under it
//   dir_rfft    each ring's angular spectrum, the first K frequencies, [k][ring][item]
//   dir_den     each template's norm under the reference mask at every in-plane angle (the mask
//               does not turn with the pattern)
//   dir_gemm    G[k][b][n] = Σ_ring conj(P[k][ring][b]) T[k][ring][n], a complex GEMM per k
//               (workgroup_id.z), 64 patterns by 64 templates a workgroup
//   dir_peak    2 · (1024 / MO) templates of one pattern a workgroup: their MO-point inverse
//               FFTs two to a complex FFT (both outputs are real), divided by M × the norm, the
//               best of them all
//   dir_fold    per pattern, the best of the template groups, as an orientation:
//               q0[n] ⊗ (a turn of γ about the pattern centre's ray)

struct DirP {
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
    // dir_rfft/dir_den: the first template's index; dir_peak: the slice's first template group
    t0: u32,
    // dir_fold: the first output item
    out0: u32,
    // dir_peak, dir_fold: template groups in all slices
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

@group(0) @binding(0) var<uniform> dq: DirP;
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

fn ring_xy(j: u32, s: u32) -> vec2<f32> {
    let rho = (f32(j) + 0.5) * dq.rho0;
    let th = TAU * f32(s) / f32(dq.m);
    return vec2<f32>(rho * cos(th), rho * sin(th));
}

fn in_mask_d(row: f32, col: f32) -> bool {
    let dr = row - dq.mask.x;
    let dc = col - dq.mask.y;
    return dq.mask.z <= 0.0 || dr * dr + dc * dc <= dq.mask.z;
}

var<workgroup> red: array<vec4<f32>, 256>;

// a pattern's value at the ring point (j, s) about its own pattern centre, and whether the mask
// holds it
fn polar_value(base: u32, pc: vec3<f32>, j: u32, s: u32) -> vec2<f32> {
    let g = ring_xy(j, s);
    // the point's offset on the detector, in pixels, along the row and column directions
    let off = pc.z * (g.x * dq.e1.xyz + g.y * dq.e2.xyz);
    let row = pc.x + dot(off, dq.c0.xyz);
    let col = pc.y + dot(off, dq.c1.xyz);
    if (row < 0.0 || col < 0.0 || row > f32(dq.h - 1u) || col > f32(dq.w - 1u) || !in_mask_d(row, col)) {
        return vec2<f32>(0.0, 0.0);
    }
    let r0 = min(u32(row), dq.h - 2u);
    let c0 = min(u32(col), dq.w - 2u);
    let fr = row - f32(r0);
    let fc = col - f32(c0);
    let o = base + r0 * dq.w + c0;
    let v = mix(mix(d_pats[o], d_pats[o + 1u], fc), mix(d_pats[o + dq.w], d_pats[o + dq.w + 1u], fc), fr);
    return vec2<f32>(v, 1.0);
}

@compute @workgroup_size(256)
fn dir_polar(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.y * dq.grid_x + wid.x;
    if (b >= dq.n) { return; }
    let it = d_items[b];
    let t = it.xyz;
    // the pattern centre (row, col) and the source's distance, pixels
    let dist = dot(t, dq.a.xyz);
    let pc = vec3<f32>(-dot(t, dq.c0.xyz), -dot(t, dq.c1.xyz), dist);
    let base = u32(it.w) * dq.h * dq.w;
    let per = dq.r * dq.m;
    var acc = vec4<f32>(0.0);
    for (var s = lid; s < per; s = s + 256u) {
        let j = s / dq.m;
        let pv = polar_value(base, pc, j, s % dq.m);
        let a = (f32(j) + 0.5) * pv.y;
        acc = acc + vec4<f32>(a, a * pv.x, a * pv.x * pv.x, 0.0);
    }
    red[lid] = acc;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (lid < st) { red[lid] = red[lid] + red[lid + st]; }
        workgroupBarrier();
    }
    let tot = red[0];
    let mean = tot.y / max(tot.x, 1e-20);
    let nrm = sqrt(max(tot.z - tot.y * tot.y / max(tot.x, 1e-20), 1e-20));
    for (var s = lid; s < per; s = s + 256u) {
        let j = s / dq.m;
        let pv = polar_value(base, pc, j, s % dq.m);
        d_real[b * per + s] = (f32(j) + 0.5) * pv.y * (pv.x - mean) / nrm;
    }
}

var<workgroup> fx: array<vec2<f32>, 1024>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn log2u(n: u32) -> u32 {
    return 31u - countLeadingZeros(n);
}

// each ring's spectrum (radix-2, workgroup memory), the first K frequencies into
// d_spec[(k · R + ring) · nt + t0 + item] (patterns: nt = n, t0 = 0)
@compute @workgroup_size(64)
fn dir_rfft(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// the template's norm under the reference mask (d_jw: area × mask) at each of MO angles,
// templates t0 … of a chunk of the real templates
@compute @workgroup_size(64)
fn dir_den(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
    d_real[(dq.t0 + t) * dq.mo + id % dq.mo] = sqrt(max(s2 - s1 * s1 / dq.sw, 1e-20));
}

var<workgroup> ga: array<vec2<f32>, 512>;
var<workgroup> gb: array<vec2<f32>, 512>;

fn put4(b: u32, n0: u32, k: u32, re: vec4<f32>, im: vec4<f32>) {
    if (b >= dq.n) { return; }
    let o = (k * dq.n + b) * dq.nt;
    if (n0 < dq.nt) { d_g[o + n0] = vec2<f32>(re.x, im.x); }
    if (n0 + 1u < dq.nt) { d_g[o + n0 + 1u] = vec2<f32>(re.y, im.y); }
    if (n0 + 2u < dq.nt) { d_g[o + n0 + 2u] = vec2<f32>(re.z, im.z); }
    if (n0 + 3u < dq.nt) { d_g[o + n0 + 3u] = vec2<f32>(re.w, im.w); }
}

@compute @workgroup_size(256)
fn dir_gemm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
    for (var j0 = 0u; j0 < dq.r; j0 = j0 + 8u) {
        for (var h = 0u; h < 2u; h = h + 1u) {
            let jj = lj + 4u * h;
            let j = j0 + jj;
            var va = vec2<f32>(0.0);
            var vb = vec2<f32>(0.0);
            if (j < dq.r) {
                if (b0 + lr < dq.n) { va = d_pspec[(k * dq.r + j) * dq.n + b0 + lr]; }
                if (n0 + lr < dq.nt) { vb = d_tspec[(k * dq.r + j) * dq.nt + n0 + lr]; }
            }
            ga[jj * 64u + lr] = va;
            gb[jj * 64u + lr] = vb;
        }
        workgroupBarrier();
        for (var jj = 0u; jj < 8u; jj = jj + 1u) {
            let ab = jj * 64u + ty * 4u;
            let tb = jj * 64u + tx * 4u;
            let t0 = gb[tb];
            let t1 = gb[tb + 1u];
            let t2 = gb[tb + 2u];
            let t3 = gb[tb + 3u];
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
    let n = n0 + tx * 4u;
    put4(b, n, k, r0, i0);
    put4(b + 1u, n, k, r1, i1);
    put4(b + 2u, n, k, r2, i2);
    put4(b + 3u, n, k, r3, i3);
}

var<workgroup> tw: array<vec2<f32>, 512>;
var<workgroup> pv: array<f32, 256>;
var<workgroup> pg: array<u32, 256>;

@compute @workgroup_size(256)
fn dir_peak(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
            let v = c / (f32(dq.m) * d_den[(dq.t0 * tpl + n) * mo + gi]);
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

@compute @workgroup_size(64)
fn dir_fold(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
    d_peaks[o + 4u] = bv;
    d_peaks[o + 5u] = f32(bn);
    d_peaks[o + 6u] = gam;
    d_peaks[o + 7u] = 0.0;
}
