// Pattern preprocessing on a batch of images [n][h][w] of f32 (after common.wgsl). The same
// kernel filters experimental patterns and, as two images, a master pattern's hemispheres.
//
//   load       stored pixels (8 or 16 bit integers or f32, packed in words) → f32, through
//              the generalized Anscombe transform when it is asked for (noise.zig)
//   prep_all   a workgroup an image, the whole chain in order: load (as above) and the static
//              background; the dynamic background (a Gaussian blur, subtracted or divided out);
//              CLAHE; the band pass (the difference of two blurs); the noise's weights; zero
//              mean and unit norm under the circular mask. Each stage goes over the image in
//              turn, and the image and its scratch stay in cache from one stage to the next,
//              where a kernel a stage streamed the whole batch through memory each time.

// One Gaussian blur. Direct (bin 0): taps out to `radius` pixels each side, weights
// exp(−d² k.x). Wide: from sums over boxes of `bin` pixels (see blur), the coarse grid with a
// margin of `cpad` cells, its blur reaching `radius` pixels at exp(−d² k.x), the spread back
// over the pixels at exp(−d² k.y).
struct Blur {
    radius: u32,
    bin: u32,
    cpad: u32,
    pad0: u32,
    k: vec4<f32>,
};

struct PrepP {
    n: u32,
    h: u32,
    w: u32,
    grid_x: u32,
    // pixel type to load (0: u8, 1: u16, 2: f32; 3: the images hold their values already)
    pixel: u32,
    // the stages (F_ below)
    flags: u32,
    // CLAHE: tiles per side and histogram levels
    tiles: u32,
    bins: u32,
    // CLAHE: rows and columns of reflected padding that make the image a whole number of
    // tiles, and a tile's size
    pad_h: u32,
    pad_w: u32,
    tile_h: u32,
    tile_w: u32,
    // scratch: floats an image, and where among them the band pass's fine image, a blur's
    // two grids (a, b) and CLAHE's tables (at a) start
    stride: u32,
    at_fine: u32,
    at_a: u32,
    at_b: u32,
    // the dispatch's first image in the batch (scratch and histograms are the dispatch's own)
    first: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    // load: x 1 for the generalized Anscombe transform, y its a, z its b
    ans: vec4<f32>,
    // CLAHE: x the clip limit (multiples of the mean count per level)
    clip: vec4<f32>,
    // mask centre (row, col), squared radius in pixels (≤ 0: none)
    mask: vec4<f32>,
    // the dynamic background's blur, the band pass's fine and coarse ones
    blur: array<Blur, 3>,
};

const F_STATIC: u32 = 1u;
const F_DYNAMIC: u32 = 2u;
const F_DIVIDE: u32 = 4u;
const F_CLAHE: u32 = 8u;
const F_BANDPASS: u32 = 16u;
const F_FINE: u32 = 32u;
const F_WEIGHTS: u32 = 64u;
const F_NORMALIZE: u32 = 128u;

@group(0) @binding(0) var<uniform> pp: PrepP;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> img: array<f32>;
// the static background, an image
@group(0) @binding(3) var<storage, read> other: array<f32>;
// the noise's weights, an image
@group(0) @binding(4) var<storage, read> wts: array<f32>;
@group(0) @binding(5) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> scr: array<f32>;

// Stored pixel i of the batch as f32, through the transform when it is asked for.
fn unpack(i: u32) -> f32 {
    var v = 0.0;
    if (pp.pixel == 0u) {
        v = f32((raw[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
    } else if (pp.pixel == 1u) {
        v = f32((raw[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);
    } else {
        v = bitcast<f32>(raw[i]);
    }
    if (pp.ans.x > 0.5 && pp.ans.y > 0.0) {
        let a = pp.ans.y;
        v = 2.0 / a * sqrt(max(a * v + 0.375 * a * a + pp.ans.z, 0.0));
    }
    return v;
}

@compute @workgroup_size(256)
fn load(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let tid = flat_id(wid, lid, pp.grid_x, 256u);
    if (tid >= pp.n * pp.h * pp.w) { return; }
    img[tid] = unpack(tid);
}

var<workgroup> red: array<vec2<f32>, 256>;

// The workgroup's sum of v, its extremes (min of x, max of y).
fn reduce_sum(lid: u32, v: vec2<f32>) -> vec2<f32> {
    red[lid] = v;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) { red[lid] = red[lid] + red[lid + off]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn reduce_ext(lid: u32, v: vec2<f32>) -> vec2<f32> {
    red[lid] = v;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) { red[lid] = vec2<f32>(min(red[lid].x, red[lid + off].x), max(red[lid].y, red[lid + off].y)); }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn sget2(o: u32) -> vec2<f32> {
    return vec2<f32>(scr[o], scr[o + 1u]);
}

fn sput2(o: u32, v: vec2<f32>) {
    scr[o] = v.x;
    scr[o + 1u] = v.y;
}

// The direct blur's weights exp(−d² / 2σ²) at btab[d + BLUR_MID], zero beyond the radius; the
// direct path is under 12 pixels of deviation (prep.zig), so its radius under 37, and an
// invocation's taps reach 3 further.
const BLUR_MID: i32 = 48;
var<workgroup> btab: array<f32, 97>;
// The wide blur's weights where the cells are whole: the coarse blur's by the cells' distance
// (ctab[Δ + CT_MID]), the spread's by a pixel's place in its cell and the cell (stab)
const CT_MID: i32 = 63;
const ST_MAX: u32 = 128u;
var<workgroup> ctab: array<f32, 127>;
var<workgroup> stab: array<f32, ST_MAX>;

fn blur_weights(j: u32, lid: u32) {
    workgroupBarrier();
    let r = i32(pp.blur[j].radius);
    for (var i = i32(lid); i < 2 * BLUR_MID + 1; i = i + 256) {
        let d = i - BLUR_MID;
        btab[i] = select(0.0, exp(-f32(d * d) * pp.blur[j].k.x), abs(d) <= r);
    }
    workgroupBarrier();
}

// Centre (in pixels) and width of coarse cell `jr` along an axis of n pixels, cells of s;
// cells outside the image are whole.
fn cell(jr: i32, n: u32, s: u32) -> vec2<f32> {
    let lo = jr * i32(s);
    var hi = lo + i32(s);
    if (jr >= 0 && lo < i32(n)) { hi = min(hi, i32(n)); }
    return vec2<f32>(0.5 * f32(lo + hi - 1), f32(hi - lo));
}

// What a blur does with pixel i's blurred value v: the dynamic background subtracted or
// divided out (kind 0), kept as the band pass's fine image (1), or the band pass's coarse one
// taken from the fine one (2).
fn deliver(kind: u32, ib: u32, sb: u32, i: u32, v: f32) {
    switch kind {
        case 0u: {
            if ((pp.flags & F_DIVIDE) != 0u) {
                img[ib + i] = img[ib + i] / max(v, 1e-6);
            } else {
                img[ib + i] = img[ib + i] - v;
            }
        }
        case 1u: {
            scr[sb + pp.at_fine + i] = v;
        }
        default: {
            var f = img[ib + i];
            if ((pp.flags & F_FINE) != 0u) { f = scr[sb + pp.at_fine + i]; }
            img[ib + i] = f - v;
        }
    }
}

// Blur j of the image (at ib; its scratch at sb), each pixel's value to deliver(kind).
//
// Direct: separable, an invocation blurring four neighbouring pixels along the axis (each pixel
// it reads serves the four sums, each still adding its taps in the order of d), renormalized
// at the edges.
//
// Wide: a Gaussian costs its width in taps at every pixel, twice, and a dynamic background's
// is a sixth of the pattern wide. But a Gaussian of deviation σ is so smooth that sums over
// boxes of s = σ / 6 pixels hold all it needs: the pixels are summed over boxes, the box sums
// blurred on their own coarse grid (rows, then columns) and spread back over the pixels by a
// narrow Gaussian of deviation s (rows, then columns); the variances of the box, the coarse
// blur and the spread add up to σ². Sums of pixels and counts of pixels travel side by side
// and are divided at the end, which is the renormalization at the edges; the coarse grid
// carries a margin of cells outside the image so that the spread is never cut off there. On
// real patterns the result lies within 0.2 % (rms) of the Gaussian carried to 6 σ, closer
// than the direct blur, which stops at 3 σ, comes to it (0.5 %).
fn blur(j: u32, kind: u32, lid: u32, ib: u32, sb: u32) {
    let h = pp.h;
    let w = pp.w;
    let s = pp.blur[j].bin;
    let ga = sb + pp.at_a;
    let gb = sb + pp.at_b;
    if (s == 0u) {
        blur_weights(j, lid);
        let r = i32(pp.blur[j].radius);
        // rows into grid a
        let wq = (w + 3u) / 4u;
        for (var q = lid; q < h * wq; q = q + 256u) {
            let line = (q / wq) * w;
            let c0 = i32((q % wq) * 4u);
            var s0 = vec2<f32>(0.0, 0.0);
            var s1 = vec2<f32>(0.0, 0.0);
            var s2 = vec2<f32>(0.0, 0.0);
            var s3 = vec2<f32>(0.0, 0.0);
            let x0 = max(c0 - r, 0);
            // the four outputs' weights at x: g(x − c0), g(x − c0 − 1), … (each step reads one)
            var g1 = btab[x0 - c0 - 1 + BLUR_MID];
            var g2 = btab[x0 - c0 - 2 + BLUR_MID];
            var g3 = btab[x0 - c0 - 3 + BLUR_MID];
            for (var x = x0; x <= min(c0 + 3 + r, i32(w) - 1); x = x + 1) {
                let v = img[ib + line + u32(x)];
                let g0 = btab[x - c0 + BLUR_MID];
                s0 = s0 + vec2<f32>(g0 * v, g0);
                s1 = s1 + vec2<f32>(g1 * v, g1);
                s2 = s2 + vec2<f32>(g2 * v, g2);
                s3 = s3 + vec2<f32>(g3 * v, g3);
                g3 = g2;
                g2 = g1;
                g1 = g0;
            }
            let at = ga + line + u32(c0);
            scr[at] = s0.x / s0.y;
            if (c0 + 1 < i32(w)) { scr[at + 1u] = s1.x / s1.y; }
            if (c0 + 2 < i32(w)) { scr[at + 2u] = s2.x / s2.y; }
            if (c0 + 3 < i32(w)) { scr[at + 3u] = s3.x / s3.y; }
        }
        storageBarrier();
        // columns, delivered
        let hq = (h + 3u) / 4u;
        for (var q = lid; q < hq * w; q = q + 256u) {
            let col = q % w;
            let r0 = i32((q / w) * 4u);
            var s0 = vec2<f32>(0.0, 0.0);
            var s1 = vec2<f32>(0.0, 0.0);
            var s2 = vec2<f32>(0.0, 0.0);
            var s3 = vec2<f32>(0.0, 0.0);
            let y0 = max(r0 - r, 0);
            var g1 = btab[y0 - r0 - 1 + BLUR_MID];
            var g2 = btab[y0 - r0 - 2 + BLUR_MID];
            var g3 = btab[y0 - r0 - 3 + BLUR_MID];
            for (var y = y0; y <= min(r0 + 3 + r, i32(h) - 1); y = y + 1) {
                let v = scr[ga + u32(y) * w + col];
                let g0 = btab[y - r0 + BLUR_MID];
                s0 = s0 + vec2<f32>(g0 * v, g0);
                s1 = s1 + vec2<f32>(g1 * v, g1);
                s2 = s2 + vec2<f32>(g2 * v, g2);
                s3 = s3 + vec2<f32>(g3 * v, g3);
                g3 = g2;
                g2 = g1;
                g1 = g0;
            }
            let at = u32(r0) * w + col;
            deliver(kind, ib, sb, at, s0.x / s0.y);
            if (r0 + 1 < i32(h)) { deliver(kind, ib, sb, at + w, s1.x / s1.y); }
            if (r0 + 2 < i32(h)) { deliver(kind, ib, sb, at + 2u * w, s2.x / s2.y); }
            if (r0 + 3 < i32(h)) { deliver(kind, ib, sb, at + 3u * w, s3.x / s3.y); }
        }
        storageBarrier();
        return;
    }
    let cpad = pp.blur[j].cpad;
    let ws = (w + s - 1u) / s;
    let hs = (h + s - 1u) / s;
    let wp = ws + 2u * cpad;
    let hp = hs + 2u * cpad;
    let reach = f32(pp.blur[j].radius);
    let kc = pp.blur[j].k.x;
    let ks = pp.blur[j].k.y;
    // the last cell along an axis is cut short where the image is not a whole number of
    // cells; the weights that involve it are computed where they are needed, the others read
    let cut_x = (w % s) != 0u;
    let cut_y = (h % s) != 0u;
    let last_x = i32(ws) - 1;
    let last_y = i32(hs) - 1;
    let nu = 2u * cpad + 1u;
    let st_ok = s * nu <= ST_MAX;
    workgroupBarrier();
    for (var i = i32(lid); i < 2 * CT_MID + 1; i = i + 256) {
        let d = f32((i - CT_MID) * i32(s));
        ctab[i] = exp(-d * d * kc);
    }
    if (st_ok) {
        for (var i = lid; i < s * nu; i = i + 256u) {
            // pixel m of its cell, cell u of the 2 cpad + 1 about it
            let d = f32(i / nu) - (f32((i32(i % nu) - i32(cpad)) * i32(s)) + 0.5 * f32(s - 1u));
            stab[i] = f32(s) * exp(-d * d * ks);
        }
    }
    workgroupBarrier();
    // box sums [hs][ws] into a
    for (var t = lid; t < hs * ws; t = t + 256u) {
        let jj = t % ws;
        let i = t / ws;
        let r1 = min((i + 1u) * s, h);
        let c1 = min((jj + 1u) * s, w);
        var acc = 0.0;
        for (var y = i * s; y < r1; y = y + 1u) {
            for (var x = jj * s; x < c1; x = x + 1u) { acc = acc + img[ib + y * w + x]; }
        }
        sput2(ga + 2u * t, vec2<f32>(acc, f32((r1 - i * s) * (c1 - jj * s))));
    }
    storageBarrier();
    // along the rows, onto the grid with its margin: [hs][wp] into b
    for (var t = lid; t < hs * wp; t = t + 256u) {
        let line = t / wp;
        let jr = i32(t % wp) - i32(cpad);
        let c = cell(jr, w, s).x;
        let j0 = max(i32(floor((c - reach) / f32(s))), 0);
        let j1 = min(i32(floor((c + reach) / f32(s))), i32(ws) - 1);
        let row = ga + 2u * line * ws;
        var acc = vec2<f32>(0.0, 0.0);
        if (cut_x && jr == last_x) {
            for (var jc = j0; jc <= j1; jc = jc + 1) {
                let d = cell(jc, w, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(row + 2u * u32(jc));
            }
        } else {
            let jw = select(j1, min(j1, last_x - 1), cut_x);
            for (var jc = j0; jc <= jw; jc = jc + 1) {
                acc = acc + ctab[jc - jr + CT_MID] * sget2(row + 2u * u32(jc));
            }
            if (cut_x && j1 == last_x) {
                let d = cell(last_x, w, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(row + 2u * u32(last_x));
            }
        }
        sput2(gb + 2u * t, acc);
    }
    storageBarrier();
    // along the columns: [hp][wp] into a
    for (var t = lid; t < hp * wp; t = t + 256u) {
        let col = t % wp;
        let ir = i32(t / wp) - i32(cpad);
        let c = cell(ir, h, s).x;
        let i0 = max(i32(floor((c - reach) / f32(s))), 0);
        let i1 = min(i32(floor((c + reach) / f32(s))), i32(hs) - 1);
        var acc = vec2<f32>(0.0, 0.0);
        if (cut_y && ir == last_y) {
            for (var ic = i0; ic <= i1; ic = ic + 1) {
                let d = cell(ic, h, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(gb + 2u * (u32(ic) * wp + col));
            }
        } else {
            let iw = select(i1, min(i1, last_y - 1), cut_y);
            for (var ic = i0; ic <= iw; ic = ic + 1) {
                acc = acc + ctab[ic - ir + CT_MID] * sget2(gb + 2u * (u32(ic) * wp + col));
            }
            if (cut_y && i1 == last_y) {
                let d = cell(last_y, h, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(gb + 2u * (u32(last_y) * wp + col));
            }
        }
        sput2(ga + 2u * t, acc);
    }
    storageBarrier();
    // spread along the rows, each pixel column from the cpad cells either side of its own:
    // [hp][w] into b
    for (var t = lid; t < hp * w; t = t + 256u) {
        let x = t % w;
        let base = (t / w) * wp;
        let own = x / s;
        let m = (x % s) * nu;
        var acc = vec2<f32>(0.0, 0.0);
        for (var u = 0u; u < nu; u = u + 1u) {
            let jr = i32(own + u) - i32(cpad);
            var g = 0.0;
            if (st_ok && !(cut_x && jr == last_x)) {
                g = stab[m + u];
            } else {
                let cw = cell(jr, w, s);
                let d = f32(x) - cw.x;
                g = cw.y * exp(-d * d * ks);
            }
            acc = acc + g * sget2(ga + 2u * (base + own + u));
        }
        sput2(gb + 2u * t, acc);
    }
    storageBarrier();
    // and along the columns, delivered
    for (var t = lid; t < h * w; t = t + 256u) {
        let x = t % w;
        let y = t / w;
        let own = y / s;
        let m = (y % s) * nu;
        var acc = vec2<f32>(0.0, 0.0);
        for (var u = 0u; u < nu; u = u + 1u) {
            let ir = i32(own + u) - i32(cpad);
            var g = 0.0;
            if (st_ok && !(cut_y && ir == last_y)) {
                g = stab[m + u];
            } else {
                let cw = cell(ir, h, s);
                let d = f32(y) - cw.x;
                g = cw.y * exp(-d * d * ks);
            }
            acc = acc + g * sget2(gb + 2u * ((own + u) * w + x));
        }
        deliver(kind, ib, sb, t, acc.x / acc.y);
    }
    storageBarrier();
}

// CLAHE. The image is stretched to [0, 1] between its extremes and padded by reflection at
// its top and left to a whole number of tiles; each tile's histogram is clipped and what was
// cut is spread over its levels; a pixel takes the equalized value from the tables of the four
// tiles whose centres are nearest (bilinearly between those centres, the outer tables held
// beyond them, as OpenCV and scikit-image place them), each read between its two nearest levels.
fn clahe_reflect(i: u32, n: u32, pad: u32) -> u32 {
    if (n <= 1u) { return 0u; }
    var x = i32(i) - i32(pad);
    if (x < 0) { x = -x; }
    if (x >= i32(n)) { x = 2 * i32(n) - 2 - x; }
    return u32(clamp(x, 0, i32(n) - 1));
}

fn level(local: bool, hb: u32, i: u32) -> u32 {
    if (local) { return atomicLoad(&hsh[i]); }
    return atomicLoad(&hist[hb + i]);
}

// the histograms in workgroup memory when the tiles' levels fit (CLAHE's defaults: 1024; more
// workgroup memory costs every stage occupancy)
const HIST_MAX: u32 = 1024u;
var<workgroup> hsh: array<atomic<u32>, HIST_MAX>;

fn clahe(lid: u32, ib: u32, sb: u32, l: u32) {
    let h = pp.h;
    let w = pp.w;
    let hw = h * w;
    var ext = vec2<f32>(3.4e38, -3.4e38);
    for (var i = lid; i < hw; i = i + 256u) {
        let v = img[ib + i];
        ext = vec2<f32>(min(ext.x, v), max(ext.y, v));
    }
    let e = reduce_ext(lid, ext);
    let lo = e.x;
    let k = 1.0 / max(e.y - lo, 1e-20);
    // this image's histograms, from nothing
    let nt = pp.tiles * pp.tiles;
    let local = nt * pp.bins <= HIST_MAX;
    let hb = l * nt * pp.bins;
    for (var t = lid; t < nt * pp.bins; t = t + 256u) {
        if (local) { atomicStore(&hsh[t], 0u); } else { atomicStore(&hist[hb + t], 0u); }
    }
    workgroupBarrier();
    storageBarrier();
    let hp = h + pp.pad_h;
    let wp = w + pp.pad_w;
    for (var t = lid; t < hp * wp; t = t + 256u) {
        let py = t / wp;
        let px = t % wp;
        let oy = clahe_reflect(py, h, pp.pad_h);
        let ox = clahe_reflect(px, w, pp.pad_w);
        let v = clamp((img[ib + oy * w + ox] - lo) * k, 0.0, 1.0);
        let bin = u32(clamp(v * f32(pp.bins - 1u), 0.0, f32(pp.bins - 1u)));
        let tile = (py / pp.tile_h) * pp.tiles + px / pp.tile_w;
        if (local) { atomicAdd(&hsh[tile * pp.bins + bin], 1u); } else { atomicAdd(&hist[hb + tile * pp.bins + bin], 1u); }
    }
    workgroupBarrier();
    storageBarrier();
    // each tile's table, into the scratch
    let cb = sb + pp.at_a;
    let voxels = f32(max(pp.tile_h * pp.tile_w, 1u));
    let nb = f32(pp.bins);
    let limit = max(pp.clip.x * voxels / nb, 1.0);
    for (var t = lid; t < nt; t = t + 256u) {
        let base = t * pp.bins;
        var sumc = 0.0;
        for (var i = 0u; i < pp.bins; i = i + 1u) { sumc = sumc + min(f32(level(local, hb, base + i)), limit); }
        // what the clip cut, spread evenly; the remainder one count each to the first levels
        let clipped = voxels - sumc;
        let residual = i32(clipped - nb * floor(clipped / nb));
        let redist = (clipped - f32(residual)) / nb;
        var acc = 0.0;
        for (var i = 0u; i < pp.bins; i = i + 1u) {
            var c = min(f32(level(local, hb, base + i)), limit) + redist;
            if (i32(i) < residual) { c = c + 1.0; }
            acc = acc + c;
            scr[cb + base + i] = clamp(acc / voxels, 0.0, 1.0);
        }
    }
    storageBarrier();
    for (var i = lid; i < hw; i = i + 256u) {
        let row = i / w;
        let col = i % w;
        let v = clamp((img[ib + i] - lo) * k, 0.0, 1.0);
        let last = f32(pp.tiles - 1u);
        let gy = clamp((f32(row + pp.pad_h) + 0.5) / f32(pp.tile_h) - 0.5, 0.0, last);
        let gx = clamp((f32(col + pp.pad_w) + 0.5) / f32(pp.tile_w) - 0.5, 0.0, last);
        let y0 = u32(floor(gy));
        let x0 = u32(floor(gx));
        let y1 = min(y0 + 1u, pp.tiles - 1u);
        let x1 = min(x0 + 1u, pp.tiles - 1u);
        let fy = gy - f32(y0);
        let fx = gx - f32(x0);
        let bf = v * f32(pp.bins - 1u);
        let b0 = u32(clamp(floor(bf), 0.0, f32(pp.bins - 2u)));
        let fb = bf - f32(b0);
        let b1 = b0 + 1u;
        let i00 = cb + (y0 * pp.tiles + x0) * pp.bins;
        let i10 = cb + (y0 * pp.tiles + x1) * pp.bins;
        let i01 = cb + (y1 * pp.tiles + x0) * pp.bins;
        let i11 = cb + (y1 * pp.tiles + x1) * pp.bins;
        let c00 = mix(scr[i00 + b0], scr[i00 + b1], fb);
        let c10 = mix(scr[i10 + b0], scr[i10 + b1], fb);
        let c01 = mix(scr[i01 + b0], scr[i01 + b1], fb);
        let c11 = mix(scr[i11 + b0], scr[i11 + b1], fb);
        img[ib + i] = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    }
    storageBarrier();
}

fn masked(i: u32) -> bool {
    let dr = f32(i / pp.w) - pp.mask.x;
    let dc = f32(i % pp.w) - pp.mask.y;
    return pp.mask.z <= 0.0 || dr * dr + dc * dc <= pp.mask.z;
}

// Each pixel's departure from the image's weighted mean under the mask, times its weight (the
// noise's matched filter, Engine.noiseWeights: the weighted correlation's centring). A plain
// product would print the weights' own shape on an image whose level is not zero, as CLAHE's is.
fn weigh(lid: u32, ib: u32) {
    let hw = pp.h * pp.w;
    var acc = vec2<f32>(0.0, 0.0);
    for (var i = lid; i < hw; i = i + 256u) {
        if (masked(i)) { acc = acc + wts[i] * vec2<f32>(img[ib + i], 1.0); }
    }
    let t = reduce_sum(lid, acc);
    let mean = t.x / max(t.y, 1e-30);
    for (var i = lid; i < hw; i = i + 256u) { img[ib + i] = wts[i] * (img[ib + i] - mean); }
}

// Zero mean and unit norm under the mask, zero outside it.
fn normalize(lid: u32, ib: u32) {
    let hw = pp.h * pp.w;
    var acc = vec2<f32>(0.0, 0.0);
    for (var i = lid; i < hw; i = i + 256u) {
        if (masked(i)) { acc = acc + vec2<f32>(img[ib + i], 1.0); }
    }
    let t = reduce_sum(lid, acc);
    let mean = t.x / max(t.y, 1.0);
    var ss = 0.0;
    for (var i = lid; i < hw; i = i + 256u) {
        var v = 0.0;
        if (masked(i)) { v = img[ib + i] - mean; }
        img[ib + i] = v;
        ss = ss + v * v;
    }
    let inv = inverseSqrt(max(reduce_sum(lid, vec2<f32>(ss, 0.0)).x, 1e-30));
    for (var i = lid; i < hw; i = i + 256u) { img[ib + i] = img[ib + i] * inv; }
}

@compute @workgroup_size(256)
fn prep_all(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let l = wid.y * pp.grid_x + wid.x;
    if (l >= pp.n) { return; }
    let hw = pp.h * pp.w;
    let ib = (pp.first + l) * hw;
    let sb = l * pp.stride;
    if (pp.pixel < 3u || (pp.flags & F_STATIC) != 0u) {
        for (var i = lid; i < hw; i = i + 256u) {
            var v = 0.0;
            if (pp.pixel < 3u) { v = unpack(ib + i); } else { v = img[ib + i]; }
            if ((pp.flags & F_STATIC) != 0u) { v = v - other[i]; }
            img[ib + i] = v;
        }
        storageBarrier();
    }
    if ((pp.flags & F_DYNAMIC) != 0u) { blur(0u, 0u, lid, ib, sb); }
    if ((pp.flags & F_CLAHE) != 0u) { clahe(lid, ib, sb, l); }
    if ((pp.flags & F_BANDPASS) != 0u) {
        if ((pp.flags & F_FINE) != 0u) { blur(1u, 1u, lid, ib, sb); }
        blur(2u, 2u, lid, ib, sb);
    }
    if ((pp.flags & F_WEIGHTS) != 0u) {
        weigh(lid, ib);
        storageBarrier();
    }
    if ((pp.flags & F_NORMALIZE) != 0u) { normalize(lid, ib); }
}
