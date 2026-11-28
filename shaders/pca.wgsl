// A dictionary in fewer numbers per pattern than it has pixels (after common.wgsl). The
// simulated patterns of a dictionary lie close to a subspace of fewer dimensions than they have
// pixels; its basis W (k rows of p pixels, orthonormal) is learned from a sample of the
// dictionary by Oja's rule, and patterns are then matched by their k coefficients.
//
//   project      Y = X Wᵀ: the coefficients of n patterns (dictionary entries or experimental);
//                with W for X, W Wᵀ (k × k), which the host factors to make the rows
//                orthonormal again
//   accumulate   Oja's step W ← W + η (Yᵀ X) / n on a batch of dictionary patterns
//   rotate       W ← L⁻¹ W, with L⁻¹ lower triangular from that factor
//   energy       each component's sum of squared coefficients over a set of patterns
//   nearest      per experimental pattern and slice of the dictionary, the entry whose
//                coefficients have the largest inner product with its own
//   nearest_fold the best of the slices, folded into a running best

struct PcaP {
    // rows of X (patterns), pixels per pattern, components
    n: u32,
    p: u32,
    k: u32,
    grid_x: u32,
    // project: the first output row; match: the index of the first dictionary entry bound
    row0: u32,
    // match: dictionary entries bound
    n_dict: u32,
    // nearest: entries per slice of the dictionary; nearest_fold: slices
    pad0: u32,
    pad1: u32,
    // accumulate: η / n
    eta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pc: PcaP;
// patterns [n][p]; in match, the dictionary's coefficients [n_dict][k]
@group(0) @binding(1) var<storage, read> px: array<f32>;
// the basis [k][p]
@group(0) @binding(2) var<storage, read> pw: array<f32>;
@group(0) @binding(3) var<storage, read_write> py: array<f32>;
@group(0) @binding(4) var<storage, read> py_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> pw_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> pgram: array<f32>;
@group(0) @binding(7) var<storage, read> prot: array<f32>;
// per experimental pattern: best score (f32 bits), dictionary index
@group(0) @binding(8) var<storage, read_write> pbest: array<u32>;

// project and accumulate are tiled like nearest (below): 64 by 64 outputs per workgroup, the
// sum taken 16 terms at a time through workgroup memory, 4 by 4 outputs per invocation.

// Y = X Wᵀ over tiles of 64 rows of X by 64 components (workgroup_id .x, .y), into rows row0 …
// of py. With W bound for X as well it is W Wᵀ, the Gram matrix the host factors.
@compute @workgroup_size(256)
fn project(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let e0 = wid.x * 64u;
    let k0 = wid.y * 64u;
    let tx = lid % 16u;
    let ty = lid / 16u;
    let lr = lid / 4u;
    let lc = (lid % 4u) * 4u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var i0 = 0u; i0 < pc.p; i0 = i0 + 16u) {
        for (var m = 0u; m < 4u; m = m + 1u) {
            let i = i0 + lc + m;
            var va = 0.0;
            var vb = 0.0;
            if (i < pc.p) {
                if (e0 + lr < pc.n) { va = px[(e0 + lr) * pc.p + i]; }
                if (k0 + lr < pc.k) { vb = pw[(k0 + lr) * pc.p + i]; }
            }
            ta[(lc + m) * 64u + lr] = va;
            tb[(lc + m) * 64u + lr] = vb;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let ab = kk * 64u + ty * 4u;
            let bb = kk * 64u + tx * 4u;
            let b = vec4<f32>(tb[bb], tb[bb + 1u], tb[bb + 2u], tb[bb + 3u]);
            acc0 = acc0 + ta[ab] * b;
            acc1 = acc1 + ta[ab + 1u] * b;
            acc2 = acc2 + ta[ab + 2u] * b;
            acc3 = acc3 + ta[ab + 3u] * b;
        }
        workgroupBarrier();
    }
    let c = k0 + tx * 4u;
    store4(e0 + ty * 4u, c, acc0);
    store4(e0 + ty * 4u + 1u, c, acc1);
    store4(e0 + ty * 4u + 2u, c, acc2);
    store4(e0 + ty * 4u + 3u, c, acc3);
}

// row e of the output, components c … c + 3 (those that exist)
fn store4(e: u32, c: u32, v: vec4<f32>) {
    if (e >= pc.n) { return; }
    let o = (pc.row0 + e) * pc.k + c;
    if (c < pc.k) { py[o] = v.x; }
    if (c + 1u < pc.k) { py[o + 1u] = v.y; }
    if (c + 2u < pc.k) { py[o + 2u] = v.z; }
    if (c + 3u < pc.k) { py[o + 3u] = v.w; }
}

// Oja's step W ← W + η Yᵀ X over tiles of 64 components by 64 pixels (workgroup_id .x, .y),
// the sum over the n patterns 16 at a time.
@compute @workgroup_size(256)
fn accumulate(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let c0 = wid.x * 64u;
    let q0 = wid.y * 64u;
    let tx = lid % 16u;
    let ty = lid / 16u;
    // the tile loads: pattern lid / 16 of the block, columns 4 (lid % 16) …, contiguous
    let li = lid / 16u;
    let lj = (lid % 16u) * 4u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var i0 = 0u; i0 < pc.n; i0 = i0 + 16u) {
        let i = i0 + li;
        for (var m = 0u; m < 4u; m = m + 1u) {
            var va = 0.0;
            var vb = 0.0;
            if (i < pc.n) {
                if (c0 + lj + m < pc.k) { va = py_in[i * pc.k + c0 + lj + m]; }
                if (q0 + lj + m < pc.p) { vb = px[i * pc.p + q0 + lj + m]; }
            }
            ta[li * 64u + lj + m] = va;
            tb[li * 64u + lj + m] = vb;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let ab = kk * 64u + ty * 4u;
            let bb = kk * 64u + tx * 4u;
            let b = vec4<f32>(tb[bb], tb[bb + 1u], tb[bb + 2u], tb[bb + 3u]);
            acc0 = acc0 + ta[ab] * b;
            acc1 = acc1 + ta[ab + 1u] * b;
            acc2 = acc2 + ta[ab + 2u] * b;
            acc3 = acc3 + ta[ab + 3u] * b;
        }
        workgroupBarrier();
    }
    let q = q0 + tx * 4u;
    step4(c0 + ty * 4u, q, acc0);
    step4(c0 + ty * 4u + 1u, q, acc1);
    step4(c0 + ty * 4u + 2u, q, acc2);
    step4(c0 + ty * 4u + 3u, q, acc3);
}

// component c, pixels q … q + 3 (those that exist): W + η (Yᵀ X)
fn step4(c: u32, q: u32, v: vec4<f32>) {
    if (c >= pc.k) { return; }
    let o = c * pc.p + q;
    if (q < pc.p) { pw_out[o] = pw[o] + pc.eta.x * v.x; }
    if (q + 1u < pc.p) { pw_out[o + 1u] = pw[o + 1u] + pc.eta.x * v.y; }
    if (q + 2u < pc.p) { pw_out[o + 2u] = pw[o + 2u] + pc.eta.x * v.z; }
    if (q + 3u < pc.p) { pw_out[o + 3u] = pw[o + 3u] + pc.eta.x * v.w; }
}

@compute @workgroup_size(64)
fn rotate(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let tid = flat_id(wid, lid, pc.grid_x, 64u);
    if (tid >= pc.k * pc.p) { return; }
    let c = tid / pc.p;
    let pix = tid % pc.p;
    var acc = 0.0;
    for (var j = 0u; j <= c; j = j + 1u) { acc = acc + prot[c * pc.k + j] * pw[j * pc.p + pix]; }
    pw_out[tid] = acc;
}

// Each component's squared coefficients over the n rows of py_in, added to its sum in pgram.
@compute @workgroup_size(64)
fn energy(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let c = flat_id(wid, lid, pc.grid_x, 64u);
    if (c >= pc.k) { return; }
    var acc = 0.0;
    for (var i = 0u; i < pc.n; i = i + 1u) {
        let v = py_in[i * pc.k + c];
        acc = acc + v * v;
    }
    pgram[c] = pgram[c] + acc;
}

// nearest: tiles of 64 experimental patterns by 64 dictionary entries, the components taken 16
// at a time through workgroup memory (each coefficient read from the buffers once per tile,
// not once per pair); an invocation holds 4 patterns by 4 entries. A workgroup walks one slice
// of the dictionary (workgroup_id.y) and leaves each pattern's best entry in it for
// nearest_fold, so a batch of a few hundred patterns still spreads over the whole device.
var<workgroup> ta: array<f32, 1024>;
var<workgroup> tb: array<f32, 1024>;
var<workgroup> tbi: array<u32, 1024>;

// per (slice, experimental pattern): best inner product (f32 bits), dictionary index
@group(0) @binding(9) var<storage, read_write> ppart: array<u32>;
@group(0) @binding(10) var<storage, read> ppart_in: array<u32>;

fn better(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    return v > bv || (v == bv && i < bi);
}

// entries d … d + 3 (those below hi) into a running best
fn take4(bv: ptr<function, f32>, bi: ptr<function, u32>, a: vec4<f32>, d: u32, hi: u32) {
    if (d < hi && a.x > *bv) { *bv = a.x; *bi = d; }
    if (d + 1u < hi && a.y > *bv) { *bv = a.y; *bi = d + 1u; }
    if (d + 2u < hi && a.z > *bv) { *bv = a.z; *bi = d + 2u; }
    if (d + 3u < hi && a.w > *bv) { *bv = a.w; *bi = d + 3u; }
}

@compute @workgroup_size(256)
fn nearest(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    // pc.pad0: entries per slice (a multiple of 64)
    let p0 = wid.x * 64u;
    let d_lo = wid.y * pc.pad0;
    let d_hi = min(d_lo + pc.pad0, pc.n_dict);
    let tx = lid % 16u;
    let ty = lid / 16u;
    // the tile loads: row lid / 4 of the tile, components 4 (lid % 4) … of the block
    let lr = lid / 4u;
    let lc = (lid % 4u) * 4u;
    var bv0 = -3.4e38;
    var bv1 = -3.4e38;
    var bv2 = -3.4e38;
    var bv3 = -3.4e38;
    var bi0 = 0u;
    var bi1 = 0u;
    var bi2 = 0u;
    var bi3 = 0u;
    for (var d0 = d_lo; d0 < d_hi; d0 = d0 + 64u) {
        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);
        for (var c0 = 0u; c0 < pc.k; c0 = c0 + 16u) {
            let pa = p0 + lr;
            let db = d0 + lr;
            for (var m = 0u; m < 4u; m = m + 1u) {
                let c = c0 + lc + m;
                var va = 0.0;
                var vb = 0.0;
                if (c < pc.k) {
                    if (pa < pc.n) { va = py_in[pa * pc.k + c]; }
                    if (db < d_hi) { vb = px[db * pc.k + c]; }
                }
                ta[(lc + m) * 64u + lr] = va;
                tb[(lc + m) * 64u + lr] = vb;
            }
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                let ab = kk * 64u + ty * 4u;
                let bb = kk * 64u + tx * 4u;
                let b = vec4<f32>(tb[bb], tb[bb + 1u], tb[bb + 2u], tb[bb + 3u]);
                acc0 = acc0 + ta[ab] * b;
                acc1 = acc1 + ta[ab + 1u] * b;
                acc2 = acc2 + ta[ab + 2u] * b;
                acc3 = acc3 + ta[ab + 3u] * b;
            }
            workgroupBarrier();
        }
        let d = d0 + tx * 4u;
        take4(&bv0, &bi0, acc0, d, d_hi);
        take4(&bv1, &bi1, acc1, d, d_hi);
        take4(&bv2, &bi2, acc2, d, d_hi);
        take4(&bv3, &bi3, acc3, d, d_hi);
    }
    // the 16 invocations that share a pattern: their bests side by side, then the best of them
    tb[(ty * 4u) * 16u + tx] = bv0;
    tb[(ty * 4u + 1u) * 16u + tx] = bv1;
    tb[(ty * 4u + 2u) * 16u + tx] = bv2;
    tb[(ty * 4u + 3u) * 16u + tx] = bv3;
    tbi[(ty * 4u) * 16u + tx] = bi0;
    tbi[(ty * 4u + 1u) * 16u + tx] = bi1;
    tbi[(ty * 4u + 2u) * 16u + tx] = bi2;
    tbi[(ty * 4u + 3u) * 16u + tx] = bi3;
    workgroupBarrier();
    if (lid < 64u && p0 + lid < pc.n) {
        var v = tb[lid * 16u];
        var i = tbi[lid * 16u];
        for (var t = 1u; t < 16u; t = t + 1u) {
            if (better(tb[lid * 16u + t], tbi[lid * 16u + t], v, i)) {
                v = tb[lid * 16u + t];
                i = tbi[lid * 16u + t];
            }
        }
        let o = (wid.y * pc.n + p0 + lid) * 2u;
        ppart[o] = bitcast<u32>(v);
        ppart[o + 1u] = i;
    }
}

// per experimental pattern: the best of the slices' bests, folded into the running best (the
// entries' indices from row0)
@compute @workgroup_size(64)
fn nearest_fold(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let e = flat_id(wid, lid, pc.grid_x, 64u);
    if (e >= pc.n) { return; }
    var v = bitcast<f32>(ppart_in[e * 2u]);
    var i = ppart_in[e * 2u + 1u];
    // pc.pad1: slices
    for (var s = 1u; s < pc.pad1; s = s + 1u) {
        let o = (s * pc.n + e) * 2u;
        if (better(bitcast<f32>(ppart_in[o]), ppart_in[o + 1u], v, i)) {
            v = bitcast<f32>(ppart_in[o]);
            i = ppart_in[o + 1u];
        }
    }
    if (v > bitcast<f32>(pbest[e * 2u])) {
        pbest[e * 2u] = bitcast<u32>(v);
        pbest[e * 2u + 1u] = pc.row0 + i;
    }
}
