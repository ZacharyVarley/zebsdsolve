// A toy scan's detector (toy.zig), after common.wgsl: the simulated patterns of a chunk of
// map cells become what a camera would record of them.
//
//   stats   per simulated pattern, its darkest pixel and its sum (the scan's normalization)
//   mix     a cell's pattern as the share-weighted sum of the patterns its spot covers (one
//           component a dispatch per cell: the host sends the components layer by layer)
//   count   the intensity, (1 − contrast) × background + contrast × the normalized pattern,
//           times the cell's brightness, as electrons: a Poisson draw at counts × intensity
//   blur    the screen's spread of each electron's light, a Gaussian along rows or columns
//   camera  bias + gain × light + the row's offset + read noise, rounded to whole levels and
//           clipped to the bit depth when there is one, packed as the scan stores it
//
// Every random number comes from a hash of (seed, what it is for, cell, pixel or row) and a
// counter, never from a sequence, so a cell's noise does not depend on how the map was cut
// into chunks or on the device's order of work.

struct ToyP {
    // patterns (stats, mix) or cells (count, camera) this dispatch covers
    n: u32,
    px: u32,
    // pixels across a pattern (rows are px / w long)
    w: u32,
    grid_x: u32,
    // the chunk's first cell in the map: what the random numbers are keyed by
    c0: u32,
    seed: u32,
    // camera: 0 float, else the bit depth (u8 up to 8, u16 up to 16); blur: 1 along columns
    bits: u32,
    // count: 1 = no shot noise, the intensity itself
    flags: u32,
    // count: counts (mean electrons a pixel), contrast, gain (1 / (mean − darkest)), darkest
    a: vec4<f32>,
    // camera: gain, bias, read noise, row noise (levels); blur: sigma, radius (pixels)
    b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> tp: ToyP;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> desc: array<u32>;
@group(0) @binding(4) var<storage, read> cellv: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> back: array<f32>;
@group(0) @binding(6) var<storage, read_write> packed: array<u32>;

// ── random numbers ──

// Wellons' lowbias32: a 32-bit integer hash with no detectable bias between its input and
// output bits.
fn hash(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

const SHOT: u32 = 1u;
const READ: u32 = 2u;
const ROW: u32 = 3u;

fn key(purpose: u32, cell: u32, at: u32) -> u32 {
    return hash(hash(hash(tp.seed ^ (purpose * 0x9e3779b9u)) ^ cell) ^ at);
}

// The i-th uniform number of a key's stream, in (0, 1).
fn unif(k: u32, i: u32) -> f32 {
    return (f32(hash(k + i * 0x9e3779b9u) >> 8u) + 0.5) * (1.0 / 16777216.0);
}

// A standard normal number (Box–Muller) from draws i and i + 1 of a key's stream.
fn normal(k: u32, i: u32) -> f32 {
    return sqrt(-2.0 * log(unif(k, i))) * cos(TAU * unif(k, i + 1u));
}

// log k! for k < 10
fn log_fact_small(k: u32) -> f32 {
    switch (k) {
        case 0u, 1u: { return 0.0; }
        case 2u: { return 0.69314718; }
        case 3u: { return 1.79175947; }
        case 4u: { return 3.17805383; }
        case 5u: { return 4.78749174; }
        case 6u: { return 6.57925121; }
        case 7u: { return 8.52516136; }
        case 8u: { return 10.6046029; }
        default: { return 12.8018275; }
    }
}

// log P(k; λ), written so that it keeps its digits at large λ: for k ≥ 10 as
// −λ g((k − λ) / λ) − ½ log 2πk − (Stirling's remainder), with g(x) = (1 + x) log(1 + x) − x
// (Loader's deviance, a series near 0). `dk` is k − λ, taken exactly by the caller.
fn log_poisson(k: f32, dk: f32, lam: f32, log_lam: f32) -> f32 {
    if (k < 10.0) { return -lam + k * log_lam - log_fact_small(u32(k)); }
    let x = dk / lam;
    var g = 0.0;
    if (abs(x) < 0.25) {
        // Σ_{n ≥ 2} (−x)ⁿ / (n (n − 1))
        var t = x * x;
        var s = 0.0;
        for (var n = 2u; n < 14u; n = n + 1u) {
            let nf = f32(n);
            s = s + t / (nf * (nf - 1.0));
            t = -t * x;
        }
        g = s;
    } else {
        g = (1.0 + x) * log(1.0 + x) - x;
    }
    let r = 1.0 / k;
    let stirling = r * (1.0 / 12.0 - r * r * (1.0 / 360.0 - r * r / 1260.0));
    return -lam * g - 0.5 * log(TAU * k) - stirling;
}

// A Poisson draw of mean λ: by inversion of its distribution for small means, by Hörmann's
// transformed rejection (PTRS, 1993) from 12 on. k is taken as ⌊λ⌋ + an offset so that it
// stays exact in f32 up to 2²⁴.
fn poisson(k0: u32, lam: f32) -> f32 {
    if (!(lam > 0.0)) { return 0.0; }
    if (lam < 12.0) {
        let u = unif(k0, 0u);
        var p = exp(-lam);
        var s = p;
        var k = 0.0;
        let cap = lam + 20.0 * sqrt(lam) + 20.0;
        while (u > s && k < cap) {
            k = k + 1.0;
            p = p * lam / k;
            s = s + p;
        }
        return k;
    }
    let slam = sqrt(lam);
    let log_lam = log(lam);
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    let li = floor(lam);
    let lf = lam - li;
    for (var it = 0u; it < 64u; it = it + 1u) {
        let u = unif(k0, 2u * it) - 0.5;
        let v = unif(k0, 2u * it + 1u);
        let us = 0.5 - abs(u);
        let kr = floor((2.0 * a / us + b) * u + lf + 0.43);
        let k = li + kr;
        if (us >= 0.07 && v <= vr) { return k; }
        if (k < 0.0 || (us < 0.013 && v > us)) { continue; }
        if (log(v) + log(inv_alpha) - log(a / (us * us) + b) <= log_poisson(k, kr - lf, lam, log_lam)) { return k; }
    }
    return li;
}

// ── kernels ──

var<workgroup> lows: array<f32, 256>;
var<workgroup> sums: array<f32, 256>;

// One workgroup a pattern of src: dst[2i] its darkest pixel, dst[2i + 1] its sum.
@compute @workgroup_size(256)
fn stats(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = wid.y * tp.grid_x + wid.x;
    var lo = 3.0e38;
    var s = 0.0;
    if (i < tp.n) {
        for (var p = lid; p < tp.px; p = p + 256u) {
            let v = src[i * tp.px + p];
            lo = min(lo, v);
            s = s + v;
        }
    }
    lows[lid] = lo;
    sums[lid] = s;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) {
            lows[lid] = min(lows[lid], lows[lid + off]);
            sums[lid] = sums[lid] + sums[lid + off];
        }
        workgroupBarrier();
    }
    if (lid == 0u && i < tp.n) {
        dst[2u * i] = lows[0];
        dst[2u * i + 1u] = sums[0];
    }
}

// dst[cell] += share × src[pattern]: desc holds (cell in the chunk, share's bits) per pattern.
@compute @workgroup_size(256)
fn mix(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = flat_id(wid, lid, tp.grid_x, 256u);
    if (t >= tp.n * tp.px) { return; }
    let i = t / tp.px;
    let p = t - i * tp.px;
    let cell = desc[2u * i];
    let share = bitcast<f32>(desc[2u * i + 1u]);
    dst[cell * tp.px + p] = dst[cell * tp.px + p] + share * src[i * tp.px + p];
}

// src: the mixed patterns of the chunk's cells; cellv per cell: (the crystal's share of its
// spot, its brightness). dst: electrons.
@compute @workgroup_size(256)
fn count(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = flat_id(wid, lid, tp.grid_x, 256u);
    if (t >= tp.n * tp.px) { return; }
    let c = t / tp.px;
    let p = t - c * tp.px;
    let cv = cellv[c];
    // the crystal's part normalized (darkest 0, mean 1), the rest of the spot flat at 1
    let signal = tp.a.z * (src[t] - tp.a.w * cv.x) + (1.0 - cv.x);
    let intensity = max(cv.y * ((1.0 - tp.a.y) * back[p] + tp.a.y * signal), 0.0);
    if (tp.flags == 1u) {
        dst[t] = intensity;
    } else {
        dst[t] = poisson(key(SHOT, tp.c0 + c, p), tp.a.x * intensity);
    }
}

// A Gaussian of sigma tp.b.x pixels, out to tp.b.y, along rows (bits 0) or columns (bits 1);
// the taps that fall off the pattern are left out and the rest weighed up to 1.
@compute @workgroup_size(256)
fn blur(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = flat_id(wid, lid, tp.grid_x, 256u);
    if (t >= tp.n * tp.px) { return; }
    let c = t / tp.px;
    let p = t - c * tp.px;
    let h = tp.px / tp.w;
    let y = i32(p / tp.w);
    let x = i32(p % tp.w);
    let r = i32(tp.b.y);
    let k = -0.5 / (tp.b.x * tp.b.x);
    var acc = 0.0;
    var wsum = 0.0;
    for (var d = -r; d <= r; d = d + 1) {
        var yy = y;
        var xx = x;
        if (tp.bits == 1u) { yy = y + d; } else { xx = x + d; }
        if (yy < 0 || yy >= i32(h) || xx < 0 || xx >= i32(tp.w)) { continue; }
        let wt = exp(k * f32(d * d));
        acc = acc + wt * src[c * tp.px + u32(yy) * tp.w + u32(xx)];
        wsum = wsum + wt;
    }
    dst[t] = acc / wsum;
}

fn recorded(f: u32) -> f32 {
    let c = f / tp.px;
    let p = f - c * tp.px;
    let cell = tp.c0 + c;
    var z = tp.b.y + tp.b.x * src[f];
    if (tp.b.z > 0.0) { z = z + tp.b.z * normal(key(READ, cell, p), 0u); }
    if (tp.b.w > 0.0) { z = z + tp.b.w * normal(key(ROW, cell, p / tp.w), 0u); }
    if (tp.bits > 0u) { z = clamp(round(z), 0.0, f32((1u << tp.bits) - 1u)); }
    return z;
}

// One invocation a word of the output: 1 float, 2 u16 or 4 u8 pixels (little-endian), the
// chunk's patterns back to back.
@compute @workgroup_size(256)
fn camera(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let word = flat_id(wid, lid, tp.grid_x, 256u);
    let total = tp.n * tp.px;
    var per = 1u;
    if (tp.bits > 0u && tp.bits <= 8u) { per = 4u; } else if (tp.bits > 8u) { per = 2u; }
    if (word * per >= total) { return; }
    if (per == 1u) {
        packed[word] = bitcast<u32>(recorded(word));
        return;
    }
    let width = 32u / per;
    var v = 0u;
    for (var j = 0u; j < per; j = j + 1u) {
        let f = word * per + j;
        if (f < total) { v = v | (u32(recorded(f)) << (j * width)); }
    }
    packed[word] = v;
}
