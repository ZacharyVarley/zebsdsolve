#!/usr/bin/env python3
"""The Python API on the GPU, against ground truth.

    python tests/test_api.py            (installed wheel, or a checkout after `zig build`)

The scans and master patterns are the repository's testdata/ ($ZEBSDSOLVE_TESTDATA when the test
runs from elsewhere, as CI does against an installed wheel).

Synthetic: patterns simulated from the nickel master at known orientations under a known
geometry, with noise. Indexing must recover the orientations, at the stored size and reduced;
the pattern-centre vote and the plane fit must recover the geometry from a wrong start; two
candidate phases must be told apart; patterns of pure noise must not be accepted, in one pass
or in sweeps; averaging with neighbours (NLPAR) must be the method as written out in NumPy
here, quiet a noisy map, and leave a grain one cell wide its own patterns.
Real: the nickel scan (kikuchipy's `nickel_ebsd_large`), against the orientations and the
pattern centre kikuchipy refined for it; and its filters against their definitions (CLAHE as
the kernels do it, written out in NumPy here).

Scores come from f32 arithmetic on the GPU: every comparison here has a tolerance.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
try:
    import zebsdsolve as ze
except ImportError:
    sys.path.insert(0, str(ROOT / "python"))
    import zebsdsolve as ze

DATA = Path(os.environ.get("ZEBSDSOLVE_TESTDATA", ROOT / "testdata"))
NI = DATA / "nickel" / "Ni_master_20kV.npz"
GAN = DATA / "gan" / "GaN_master_20kV.npz"
SCAN = DATA / "nickel" / "patterns_v2.h5"

failures = []


def check(name, ok, info=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'  ' + info if info else ''}", flush=True)
    if not ok:
        failures.append(name)


def random_quaternions(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.astype(np.float32)


def synthetic(s, rng, rows, cols, pc, phases, noise):
    """A scan of rows × cols simulated 60 × 60 patterns: (patterns, true quaternions, true phase)."""
    n = rows * cols
    s.set_patterns(np.zeros((rows, cols, 60, 60), np.float32))
    s.set_geometry(pc=pc, sample_tilt_deg=70, detector_tilt_deg=0, px_um=70 * 8, step_x_um=20, step_y_um=20)
    q = random_quaternions(rng, n)
    truth = rng.integers(0, phases, n)
    sims = np.empty((n, 60, 60), np.float32)
    for p in range(phases):
        m = truth == p
        if m.any():
            sims[m] = s.simulate(q[m], cells=np.arange(n)[m], phase=p)
    sims += noise * sims.std() * rng.normal(size=sims.shape).astype(np.float32)
    return sims.reshape(rows, cols, 60, 60), q, truth


def unit(a, mask=None):
    """Zero mean and unit norm (under a mask), as the engine leaves filtered patterns."""
    m = np.ones(a.shape, bool) if mask is None else mask
    out = np.where(m, a - a[m].mean(), 0).astype(np.float64)
    return out / np.sqrt((out ** 2).sum())


def clahe_reference(img, grid, bins, clip):
    """CLAHE as the kernels define it (shaders/prep.wgsl), in
    float32 where the kernels' rounding decides a histogram level."""
    f = np.float32
    h, w = img.shape
    lo, hi = f(img.min()), f(img.max())
    v = np.clip((img.astype(f) - lo) * (f(1) / max(hi - lo, f(1e-20))), 0, 1).astype(f)
    pad_h, pad_w = (grid - h % grid) % grid, (grid - w % grid) % grid
    th, tw = max(1, (h + pad_h) // grid), max(1, (w + pad_w) // grid)

    def reflect(i, n, pad):
        x = i - pad
        x = np.where(x < 0, -x, x)
        x = np.where(x >= n, 2 * n - 2 - x, x)
        return np.clip(x, 0, n - 1)

    py, px = np.arange(h + pad_h), np.arange(w + pad_w)
    padded = v[reflect(py, h, pad_h)][:, reflect(px, w, pad_w)]
    level = np.clip(np.floor(padded * f(bins - 1)), 0, bins - 1).astype(int)
    hist = np.zeros((grid, grid, bins))
    np.add.at(hist, (np.broadcast_to((py // th)[:, None], level.shape), np.broadcast_to((px // tw)[None, :], level.shape), level), 1)
    voxels = th * tw
    limit = max(clip * voxels / bins, 1.0)
    c = np.minimum(hist, limit)
    clipped = voxels - c.sum(-1)
    residual = (clipped - bins * np.floor(clipped / bins)).astype(int)
    c = c + ((clipped - residual) / bins)[..., None] + (np.arange(bins) < residual[..., None])
    cdf = np.clip(np.cumsum(c, -1) / voxels, 0, 1)
    gy = np.clip((np.arange(h) + pad_h + 0.5) / th - 0.5, 0, grid - 1)
    gx = np.clip((np.arange(w) + pad_w + 0.5) / tw - 0.5, 0, grid - 1)
    y0, x0 = np.floor(gy).astype(int), np.floor(gx).astype(int)
    y1, x1 = np.minimum(y0 + 1, grid - 1), np.minimum(x0 + 1, grid - 1)
    fy, fx = (gy - y0)[:, None], (gx - x0)[None, :]
    bf = v * f(bins - 1)
    b0 = np.clip(np.floor(bf), 0, bins - 2).astype(int)
    fb = bf - b0

    def look(yy, xx):
        t = cdf[yy[:, None], xx[None, :]]
        return np.take_along_axis(t, b0[..., None], -1)[..., 0] * (1 - fb) + np.take_along_axis(t, b0[..., None] + 1, -1)[..., 0] * fb

    return (look(y0, x0) * (1 - fx) + look(y0, x1) * fx) * (1 - fy) + (look(y1, x0) * (1 - fx) + look(y1, x1) * fx) * fy


def gauss_reference(img, sigma):
    """A Gaussian blur carried as far as the image goes, renormalized at the edges."""
    out = img.astype(np.float64)
    for axis, n in enumerate(img.shape):
        x = np.arange(n)
        g = np.exp(-(x[:, None] - x[None, :]) ** 2 / (2 * sigma ** 2))
        g /= g.sum(1, keepdims=True)
        out = g @ out if axis == 0 else out @ g.T
    return out


def nlpar_reference(pats, radius, passes, lam):
    """Non-local pattern averaging as shaders/nlpar.wgsl states it, over a whole map
    (rows, cols, h, w) at once: every pass on the patterns the last one left, each average
    carrying its shares of the stored patterns so that the noise in a difference is known.
    Returns the averages and those shares (rows, cols, side, side)."""
    R, C = pats.shape[:2]
    P = pats.reshape(R, C, -1).astype(np.float64)
    n = P.shape[-1]
    reach = radius * passes
    W = 2 * reach + 1
    window = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if (dy, dx) != (0, 0)]
    nearest = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]

    def shifted(a, dy, dx, fill, axes=(0, 1)):
        """out[i] = a[i + (dy, dx)] along the two axes, `fill` where that leaves the array."""
        out = np.full(a.shape, fill, a.dtype)
        src, dst = [slice(None)] * a.ndim, [slice(None)] * a.ndim
        for ax, d in zip(axes, (dy, dx)):
            m = a.shape[ax]
            src[ax], dst[ax] = slice(max(d, 0), m + min(d, 0)), slice(max(-d, 0), m + min(-d, 0))
        out[tuple(dst)] = a[tuple(src)]
        return out

    inside = np.ones((R, C), bool)
    least = np.min([np.where(shifted(inside, *o, False), ((P - shifted(P, *o, 0.0)) ** 2).mean(-1), np.inf) for o in nearest], axis=0)
    sigma2 = 0.5 * np.where(np.isfinite(least), least, 0.0)
    # the noise of the stored pattern at each offset from each cell, and each pattern's shares
    noise_at = np.stack([np.stack([shifted(sigma2, uy, ux, 0.0) for ux in range(-reach, reach + 1)], -1) for uy in range(-reach, reach + 1)], -2)
    shares = np.zeros((R, C, W, W))
    shares[:, :, reach, reach] = 1
    for _ in range(passes):
        acc, total, new = P.copy(), np.ones((R, C)), shares.copy()
        for o in window:
            theirs = shifted(shifted(shares, *o, 0.0), -o[0], -o[1], 0.0, axes=(2, 3))
            e = ((shares - theirs) ** 2 * noise_at).sum((2, 3))
            d = ((P - shifted(P, *o, 0.0)) ** 2).mean(-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                w = np.where(d <= e, 1.0, np.where(e > 0, np.exp(-np.sqrt(n / 2) * (d / e - 1) / lam ** 2), 0.0))
            w = np.where(shifted(inside, *o, False), w, 0.0)
            acc += w[..., None] * shifted(P, *o, 0.0)
            new += w[..., None, None] * theirs
            total += w
        P, shares = acc / total[..., None], new / total[..., None, None]
    return P.reshape(pats.shape), shares


def main():
    rng = np.random.default_rng(7)
    t_all = time.perf_counter()
    s = ze.Solver()
    print("adapter:", s.adapter, " version:", ze.__version__, flush=True)

    # ── settings ──
    try:
        s.configure(no_such_option=1)
        check("an unknown setting is refused", False)
    except ze.Error:
        check("an unknown setting is refused", True)
    try:
        s.configure(bandwidth=3)
        check("a setting out of range is refused", False)
    except ze.Error:
        check("a setting out of range is refused", s.settings["bandwidth"] == 64)

    # ── synthetic, one phase ──
    check("the hybrid search is the default method", s.settings["method"] == "hybrid", s.settings["method"])
    s.configure(static_background="none", dynamic_background="none", method="spherical")
    s.add_phase(NI)
    ph = s.phases[0]
    check("the nickel master loads", ph["point_group"] == 32 and ph["laue"] == "m-3m" and ph["side"] == 501, str(ph))
    m = s.master(0)
    check("the master is normalized over the sphere", abs(float(m.mean())) < 1e-3 and abs(float(m.std()) - 1) < 1e-3)

    pc_true = (0.44, 0.24, 0.53)
    pats, q_true, _ = synthetic(s, rng, 8, 12, pc_true, 1, noise=1.0)
    s.set_patterns(pats)
    t0 = time.perf_counter()
    r = s.index()
    dis = np.degrees(s.disorientation(r["quaternions"].reshape(-1, 4), q_true))
    check("spherical indexing recovers the orientations", np.median(dis) < 0.15 and dis.max() < 1.0,
          f"median {np.median(dis):.3f}°, max {dis.max():.3f}°, mean NCC {r['ncc'].mean():.3f}, {time.perf_counter() - t0:.2f} s")
    check("every cell is indexed, in the fundamental zone", (r["phase"] == 0).all() and (r["quaternions"][..., 0] >= np.cos(np.radians(62.81) / 2) - 1e-4).all())

    s.configure(refine=False)
    r0 = s.index()
    dis0 = np.degrees(s.disorientation(r0["quaternions"].reshape(-1, 4), q_true))
    check("the spherical peak alone is within the grid's reach", np.median(dis0) < 1.5 and np.percentile(dis0, 95) < 3, f"median {np.median(dis0):.3f}°")
    s.configure(refine=True)

    s.configure(method="dictionary", dict_grid=50)
    rd = s.index()
    disd = np.degrees(s.disorientation(rd["quaternions"].reshape(-1, 4), q_true))
    check("dictionary indexing recovers the orientations", np.median(disd) < 0.2 and (disd < 1).mean() > 0.9, f"median {np.median(disd):.3f}°, within 1°: {100 * (disd < 1).mean():.0f} %")
    s.configure(method="pca", dict_grid=50)
    rp = s.index()
    disp = np.degrees(s.disorientation(rp["quaternions"].reshape(-1, 4), q_true))
    learned = [e["text"] for e in s.events() if e["kind"] == "log" and "components" in e["text"]]
    check("a dictionary matched in its leading components recovers them too", np.median(disp) < 0.2 and (disp < 1).mean() > 0.9 and len(learned) == 1,
          f"median {np.median(disp):.3f}°, within 1°: {100 * (disp < 1).mean():.0f} %; {learned[0] if learned else ''}")
    rp2 = s.index()
    check("the components are learned once", not any("components" in e["text"] for e in s.events() if e["kind"] == "log") and np.allclose(rp2["quaternions"], rp["quaternions"], atol=1e-5))
    # as many components as hold 98 % of the dictionary's variance, at most 1024; learned from a
    # sample of 8192 of its entries
    held = [float(v) for v in __import__("re").findall(r"components: (\d+) hold ([\d.]+) %", learned[0])[0]] if learned else [0, 0]
    check("the components kept are those that hold the dictionary", 16 <= held[0] <= 1024 and (held[1] >= 98 or held[0] == 1024) and "from 8192 of" in learned[0], learned[0] if learned else "")
    # entries at their orientations alone (not anti-aliased) index too
    s.configure(dict_antialias=False)
    rq = s.index()
    disq = np.degrees(s.disorientation(rq["quaternions"].reshape(-1, 4), q_true))
    check("a dictionary of entries at their orientations alone recovers them", np.median(disq) < 0.2 and (disq < 1).mean() > 0.9, f"median {np.median(disq):.3f}°, within 1°: {100 * (disq < 1).mean():.0f} %")
    s.configure(dict_antialias=True)

    # the hybrid search: a dictionary of the directions of the base of the Hopf grid of O (281
    # directions 2.5° apart), every in-plane angle by FFT, each pattern about its own pattern centre
    s.configure(method="hybrid")
    rdr = s.index()
    disr = np.degrees(s.disorientation(rdr["quaternions"].reshape(-1, 4), q_true))
    said = [e["text"] for e in s.events() if e["kind"] == "log" and e["text"].startswith("hybrid:")]
    check("the hybrid search recovers the orientations", np.median(disr) < 0.2 and (disr < 1).mean() > 0.9 and len(said) == 1 and "Hopf grid of O" in said[0],
          f"median {np.median(disr):.3f}°, within 1°: {100 * (disr < 1).mean():.0f} %; {said[0] if said else ''}")
    s.index()
    check("its templates are built once", not any(e["text"].startswith("hybrid:") for e in s.events() if e["kind"] == "log"))

    # A region indexed under the geometry and phases of the results on the map adds to them;
    # one indexed under others replaces them, so that the map (and every export of it) holds
    # one geometry and one set of phases.
    def replaced():
        return sum("its results are replaced" in e["text"] for e in s.events() if e["kind"] == "log")

    g = s.geometry
    s.set_geometry(pc=(g["pc"][0] + 0.005, g["pc"][1], g["pc"][2]))
    s.configure(roi_x=0, roi_y=0, roi_w=6, roi_h=8)
    s.index()
    left = s.results()["phase"] >= 0
    n_moved = replaced()
    s.configure(roi_x=6)
    s.index()
    both = s.results()["phase"] >= 0
    n_same = replaced()
    s.clear_phases()
    s.add_phase(NI)
    s.configure(roi_x=0)
    s.index()
    again = s.results()["phase"] >= 0
    n_phases = replaced()
    s.set_geometry(pc=g["pc"])
    s.configure(roi_w=0, roi_h=0)
    check("a region indexed under another geometry or other phases replaces the map's results, under the same adds to them",
          left[:, :6].all() and not left[:, 6:].any() and n_moved == 1 and both.all() and n_same == 0 and again[:, :6].all() and not again[:, 6:].any() and n_phases == 1,
          f"pattern centre moved: {left.sum()} of {left.size} cells kept; same again on the right: {both.sum()}; the phase added again: {again.sum()}")
    s.configure(method="spherical")

    # the static background as the patterns' own average: random orientations average flat
    s.configure(static_background="average")
    ra = s.index()
    disa = np.degrees(s.disorientation(ra["quaternions"].reshape(-1, 4), q_true))
    check("subtracting the average pattern leaves the orientations", np.median(disa) < 0.15 and disa.max() < 1.0, f"median {np.median(disa):.3f}°")
    s.configure(static_background="none")

    # ── reduced patterns ──
    s.configure(binning=2)
    check("binning halves the pattern the search sees", s.pattern_shape == (30, 30) and s.shape(full=True) == (60, 60) and s.pattern(5).shape == (30, 30) and s.pattern(5, full=True).shape == (60, 60))
    raw2, raw1 = s.pattern(5, processed=False), s.pattern(5, processed=False, full=True)
    check("a binned pattern is the mean of its blocks", np.allclose(raw2, raw1.reshape(30, 2, 30, 2).mean((1, 3)), atol=1e-4))
    rb = {}
    for mode in ("none", "scores", "refine"):
        s.configure(full_resolution=mode)
        rb[mode] = s.index()
        rb[mode]["dis"] = np.degrees(s.disorientation(rb[mode]["quaternions"].reshape(-1, 4), q_true))
    check("a search on binned patterns, refined at the stored size, loses nothing",
          np.median(rb["refine"]["dis"]) < 0.15 and rb["refine"]["dis"].max() < 1.0 and np.median(rb["none"]["dis"]) < 0.4 and np.allclose(rb["scores"]["dis"], rb["none"]["dis"], atol=0.05),
          f"median {np.median(rb['none']['dis']):.3f}° all binned, {np.median(rb['refine']['dis']):.3f}° refined at the stored size (it was {np.median(dis):.3f}° without binning)")
    check("scores taken at the stored size are the stored size's", abs(float(rb["scores"]["ncc"].mean() - rb["none"]["ncc"].mean())) > 1e-3 and rb["refine"]["ncc"].mean() > rb["scores"]["ncc"].mean() - 1e-3,
          f"mean NCC {rb['none']['ncc'].mean():.3f} binned, {rb['scores']['ncc'].mean():.3f} scored at the stored size, {rb['refine']['ncc'].mean():.3f} refined there")
    s.configure(binning=1.5, full_resolution="none")
    rr = s.index()
    disr = np.degrees(s.disorientation(rr["quaternions"].reshape(-1, 4), q_true))
    check("a factor that is not whole resamples by area", s.pattern_shape == (40, 40) and np.median(disr) < 0.3, f"60 → 40 pixels, median {np.median(disr):.3f}°")
    s.configure(binning=1)

    # ── acceptance, and sweeps ──
    # a third of the cells hold nothing but noise: no orientation fits them better than chance
    noise_cells = rng.choice(pats.shape[0] * pats.shape[1], 32, replace=False)
    mixed = pats.copy().reshape(-1, 60, 60)
    mixed[noise_cells] = rng.normal(size=(32, 60, 60)).astype(np.float32)
    s.set_patterns(mixed.reshape(pats.shape))
    is_noise = np.zeros(mixed.shape[0], bool)
    is_noise[noise_cells] = True
    r1 = s.index()
    z = r1["z"].ravel()
    cells = np.arange(len(z))
    one = s.index_cells(cells)
    check("matches stand far above chance, noise does not", z[~is_noise].min() > 15 and z[is_noise].max() < 8 and (r1["sweep"].ravel() >= 0).tolist() == (~is_noise).tolist()
          and np.degrees(one["step"][0][~is_noise]).max() < 0.2,
          f"z of the patterns {z[~is_noise].min():.1f} … {np.median(z[~is_noise]):.1f} (median), of the noise at most {z[is_noise].max():.1f}")
    s.configure(sweeps=3, sweep_bandwidth=16)
    check("sweeps climb to the bandwidth", [p[0] for p in s.sweep_plan] == [16, 32, 64], f"bandwidths {[p[0] for p in s.sweep_plan]}")
    visits = []
    r3 = s.index(lambda st: visits.append((st["sweep"], st["done"], st["total"])))
    sw = r3["sweep"].ravel()
    dis3 = np.degrees(s.disorientation(r3["quaternions"].reshape(-1, 4)[~is_noise], q_true[~is_noise]))
    last = [t for k, _, t in visits if k == 2]
    check("sweeps index what one pass does, visiting less at the full bandwidth", (sw[~is_noise] >= 0).all() and (sw[is_noise] < 0).all() and np.median(dis3) < 0.15 and dis3.max() < 1.0 and bool(last) and last[-1] < len(sw) // 2,
          f"accepted in sweeps 1, 2, 3: {[int((sw == k).sum()) for k in range(3)]}, never: {int((sw < 0).sum())} (the noise); median {np.median(dis3):.3f}°; the last sweep saw {last[-1] if last else '?'} of {len(sw)}")
    # a cheap first sweep of another kind: the dictionary's components, then the correlation
    s.configure(sweeps=2, sweep_method="pca", sweep_dict_grid=40)
    check("sweeps mix methods", [p[2] for p in s.sweep_plan] == ["pca", "spherical"], str(s.sweep_plan))
    rm = s.index()
    swm = rm["sweep"].ravel()
    dism = np.degrees(s.disorientation(rm["quaternions"].reshape(-1, 4)[~is_noise], q_true[~is_noise]))
    check("dictionary components first, the correlation for the rest", (swm[~is_noise] >= 0).all() and (swm[is_noise] < 0).all() and (swm == 0).sum() > 40 and np.median(dism) < 0.15 and dism.max() < 1.0,
          f"accepted by the components: {int((swm == 0).sum())}, by the correlation: {int((swm == 1).sum())}, never: {int((swm < 0).sum())} (the noise); median {np.median(dism):.3f}°")
    s.configure(sweeps=1, sweep_method="same")
    s.set_patterns(pats)

    # the fits, from a wrong start (the vote on 5 × 5 patterns: the map is 8 × 12)
    s.configure(fit_grid=5)
    s.set_geometry(pc=(0.50, 0.32, 0.58))
    f = s.fit_pc()
    e = np.abs(np.array(f["pc"]) - pc_true)
    check("the pattern-centre vote finds the centre", e.max() < 0.012 and f["score"] > f["start_score"],
          f"pc {np.round(f['pc'], 4)}, error {np.round(e, 4)}, mean NCC {f['start_score']:.3f} → {f['score']:.3f}, {f['n_candidates']} candidates")
    scores, x, y, z = s.pc_scores()
    check("the votes are returned with their axes", scores.shape == (len(z), len(y), len(x)) and np.isfinite(scores).all())
    levels = s.pc_levels()
    last = levels[-1]
    # (the grid's choice is the ballots': the densest place of the patterns' best candidates)
    iz, iy, ix = (int(round(v)) for v in last["peak"][::-1])
    cast = sum(int((p >= 0.85 * p.max()).sum() >= 12) for p in last["pattern_scores"])
    check("each pattern casts ballots and the densest place wins", last["density"].shape == last["scores"].shape and last["ballots"] == 12 * cast and 0 < last["inliers"] <= last["ballots"]
          and last["pattern_scores"].shape == (25, *last["scores"].shape) and np.allclose(last["pattern_scores"].mean(0), last["scores"], atol=1e-5)
          and np.abs(np.array(np.unravel_index(int(np.argmax(last["density"])), last["density"].shape)) - (iz, iy, ix)).max() <= 2,
          f"{last['ballots']} ballots, {last['inliers']} of them by the winner")
    check("every grid of the search is kept", len(levels) >= 3 and np.array_equal(last["scores"], scores) and last["winner"] == (ix, iy, iz)
          and last["pattern_best"].shape == (25, 3) and np.isfinite(last["pattern_ncc"]).all()
          and np.ptp(levels[0]["x"]) > np.ptp(last["x"]),
          f"{len(levels)} grids, x spans {np.ptp(levels[0]['x']):.3f} → {np.ptp(last['x']):.4f}; {int((last['pattern_best'] == last['winner']).all(1).sum())} of 25 patterns score highest at the last winner")
    # the mean of the patterns' scores, the rule the ballots replace, still to be had
    s.set_geometry(pc=(0.50, 0.32, 0.58))
    s.configure(pc_vote="mean")
    fm = s.fit_pc()
    lm = s.pc_levels()[-1]
    check("the mean vote is still there", lm["density"] is None and lm["winner"] == tuple(int(v) for v in np.unravel_index(int(np.argmax(lm["scores"])), lm["scores"].shape)[::-1])
          and np.abs(np.array(fm["pc"]) - pc_true).max() < 0.02, f"error {np.round(np.abs(np.array(fm['pc']) - pc_true), 4)}")
    s.configure(pc_vote="ballots")
    # from the vote, every pattern of this 8 × 12 map refined by itself, its source with it, and
    # the plane through their source points: the beam hardly travels here (20 µm steps, 560 µm
    # pixels), so the plane's slopes are not told, but its source at the map's middle is
    s.set_geometry(pc=f["pc"])
    s.configure(plane_stride=1)
    p = s.fit_plane()
    e = np.abs(np.array(p["pc"]) - pc_true)
    check("the plane fit refines the centre", e.max() < 0.002 and p["ncc"] >= p["start_ncc"] and p["start_pc"] == f["pc"],
          f"pc {np.round(p['pc'], 5)}, error {np.round(e, 5)}, mean NCC {p['start_ncc']:.4f} → {p['ncc']:.4f}, {p['iterations']} rounds")
    cells, phs, quats, ncc = s.fit_patterns()
    d_own = np.degrees(s.disorientation(quats, q_true[cells.astype(int)]))
    rp = s.index()
    d = np.degrees(s.disorientation(rp["quaternions"].reshape(-1, 4), q_true))
    check("indexed where the plane puts the sources, the orientations are the true ones", len(cells) == 96 and np.median(d) < 0.15,
          f"median {np.median(d):.3f}° (the fit patterns' own, each with its own source: {np.median(d_own):.3f}°)")

    # neither vote replaces a fitted plane, nor the record of the last search, when every
    # candidate is nearer than pc_z_min
    before_geometry = s.geometry
    before_scores = s.pc_scores()
    before_levels = s.pc_levels()
    before_patterns = s.fit_patterns()
    before_points = s.plane_points()
    refused = []
    for vote in ("mean", "ballots"):
        s.configure(pc_vote=vote, pc_z_min=1)
        try:
            s.fit_pc()
        except ze.Error as err:
            if "NoPcCandidates" in str(err):
                refused.append(vote)
            else:
                raise
    check("a PC grid below the minimum leaves geometry and fit outputs intact",
          refused == ["mean", "ballots"] and s.geometry == before_geometry
          and all(np.array_equal(a, b) for a, b in zip(s.pc_scores(), before_scores))
          and len(s.pc_levels()) == len(before_levels)
          and all(len(level["pattern_best"]) == len(level["pattern_scores"])
                  and all(np.array_equal(level[k], previous[k]) for k in ("pattern_scores", "pattern_best", "pattern_ncc"))
                  for level, previous in zip(s.pc_levels(), before_levels))
          and all(np.array_equal(a, b) for a, b in zip(s.fit_patterns(), before_patterns))
          and all(np.array_equal(s.plane_points()[k], v) for k, v in before_points.items()))
    s.configure(pc_z_min=0.1)
    s.configure(plane_stride=2)
    s.set_geometry(pc=p["pc"], rot=(0, 0, 0))

    # the plane of source points (Winkelmann et al. 2020; kikuchipy's fit_pc): every fit pattern's
    # own source point, and the transformation of the scan's indices through them. Nothing is
    # asked of the steps, the pixel size or the tilt: the plane says them. Here the detector is
    # rotated (also about its normal) on a map wide enough for the beam's travel to show it (a
    # tenth of the pattern), and the fit is told nothing of it.
    rng_pose = np.random.default_rng(11)
    rot_true = np.radians((1.0, -2.0, 1.5))
    s.set_patterns(np.zeros((20, 20, 60, 60), np.float32))
    s.set_geometry(pc=pc_true, rot=tuple(rot_true), sample_tilt_deg=70, detector_tilt_deg=0, px_um=560, step_x_um=200, step_y_um=200)
    qs = rng_pose.normal(size=(400, 4))
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    sims = s.simulate(qs, cells=np.arange(400))
    s.set_patterns((sims + 0.5 * sims.std() * rng_pose.normal(size=sims.shape)).reshape(20, 20, 60, 60).astype(np.float32))
    s.configure(fit_grid=9, plane_stride=1, plane_patterns_max=0)
    s.set_geometry(pc=(0.45, 0.23, 0.54), rot=(0, 0, 0), px_um=560)
    pl = s.fit_plane()
    gp = s.geometry
    pts = s.plane_points()
    b = np.column_stack([pts["cells"] % 20, pts["cells"] // 20, np.ones(len(pts["cells"]))]).astype(float)
    on_plane = np.abs((b @ pl["plane"].T)[:, :3] - pts["fit"]).max()
    ws = pl["said"]
    e_said = np.abs(np.degrees(ws["rot"]) - np.degrees(rot_true)).max()
    rx = s.index()
    d_nom = np.degrees(s.disorientation(rx["quaternions"].reshape(-1, 4), qs))
    check("a plane is fitted through the fit patterns' own source points", pl["kind"] == "affine" and gp["plane_kind"] == "affine" and np.allclose(gp["plane"], pl["plane"]) and gp["rot"] == [0, 0, 0] and pl["frame"] == "nominal"
          and e_said < 0.3 and np.abs(np.array(pl["pc"]) - pc_true).max() < 0.001 and gp["pc"] == pl["pc"] and np.abs(np.array(ws["step"]) - 1).max() < 0.02 and abs(np.degrees(ws["skew"])) < 0.5
          and all(v > 0 for v in ws["rot_se"]) and abs(ws["sample_tilt_deg"] - 72) < 0.3 and len(pts["cells"]) == 400 and pts["used"].sum() == pl["n_used"] >= 380 and on_plane < 1e-9 and pl["ncc"] > pl["start_ncc"]
          and 2 < np.median(d_nom) < 3.5,
          f"azimuthal, tilt, scan rotation {np.round(np.degrees(ws['rot']), 2)} ± {np.round(np.degrees(ws['rot_se']), 2)}° for {np.round(np.degrees(rot_true), 1)}; steps {np.round(ws['step'], 3)}; source {np.round(pl['pc'], 5)}; {pl['n_used']} of {pl['n_patterns']} patterns, scatter {np.round(pl['rmsd'], 5)}; "
          f"with the sample frame as the tilts say, orientations a median {np.median(d_nom):.2f}° from the true ones (the detector's rotation)")
    # the sample frame can follow the plane: orientations are then in the frame the plane has
    s.configure(plane_frame="follow", plane_kind="projective")
    s.set_geometry(pc=(0.45, 0.23, 0.54), rot=(0, 0, 0), px_um=560)
    pf2 = s.fit_plane()
    rx = s.index()
    d_fol = np.degrees(s.disorientation(rx["quaternions"].reshape(-1, 4), qs))
    check("the sample frame can follow the plane, and the plane can be projective", pf2["kind"] == "projective" and pf2["frame"] == "follow" and np.abs(np.degrees(s.geometry["rot"]) - np.degrees(rot_true)).max() < 0.3
          and np.allclose(s.geometry["rot"], pf2["said"]["rot"]) and np.median(d_fol) < 0.3 and np.abs(pf2["plane"][3, :2]).max() < 1e-3 and abs(pf2["plane"][3, 2] - 1) < 1e-12,
          f"the geometry's detector rotation {np.round(np.degrees(s.geometry['rot']), 2)}°; orientations a median {np.median(d_fol):.3f}° from the true ones; the plane's projective row {np.round(1e5 * pf2['plane'][3, :2], 2)} e-5")
    s.configure(plane_frame="nominal", plane_kind="affine")
    # a pattern centre set by hand and the vote go back to one pattern centre and the scan's steps
    s.set_geometry(pc=(0.45, 0.23, 0.54))
    off_by_hand = s.geometry["plane_kind"]
    s.fit_plane()
    s.set_geometry(rot=(0, 0, 0))
    still = s.geometry["plane_kind"]
    s.fit_pc()
    check("the plane goes when the pattern centre is set or voted for", off_by_hand == "none" and still == "affine" and s.geometry["plane_kind"] == "none")
    # the automatic fit, told a pattern centre well off: the vote, then the plane from there
    s.set_geometry(pc=(0.47, 0.21, 0.56), rot=(0, 0, 0))
    a = s.fit_geometry()
    e_rot = np.abs(np.degrees(a["said"]["rot"]) - np.degrees(rot_true)).max()
    e_pc = np.abs(np.array(a["pc"]) - pc_true).max()
    e_vote = np.abs(np.array(a["start_pc"]) - pc_true).max()
    check("the automatic fit is the vote, then the plane", e_rot < 0.3 and e_pc < 0.001 and e_vote < 0.01 and a["start_pc"] != [0.47, 0.21, 0.56] and s.geometry["plane_kind"] == "affine" and len(s.pc_levels()) >= 3,
          f"the vote's pattern centre within {e_vote:.4f}, the plane's within {e_pc:.5f}; azimuthal, tilt, scan rotation within {e_rot:.3f}°")
    again = s.fit_geometry()
    check("run again, the automatic fit gives the same fit", again["pc"] == a["pc"] and np.array_equal(again["plane"], a["plane"]), f"source {np.round(again['pc'], 5)} both times")
    # the master taken by a higher-order kernel, resampled: the same place
    s.configure(plane_interp="keys6", plane_master_auto=False, plane_master_px=1.0)
    s.set_geometry(pc=(0.45, 0.23, 0.54), rot=(0, 0, 0), px_um=560)
    bc = s.fit_plane()
    s.configure(plane_interp="bicubic", plane_master_auto=True, plane_master_px=0)
    e_rot = np.abs(np.degrees(bc["said"]["rot"]) - np.degrees(rot_true)).max()
    e_pc = np.abs(np.array(bc["pc"]) - pc_true).max()
    check("the plane fit can take a resampled master by a higher-order kernel", e_rot < 0.3 and e_pc < 0.001 and bc["ncc"] > bc["start_ncc"], f"rotations within {e_rot:.3f}°, pc within {e_pc:.5f}, mean NCC {bc['ncc']:.4f}")
    # the pixel size is not the plane's business: given wrong, the plane is where it was, and
    # it says the beam went 400 / 560 of what the steps and that pixel size say
    s.set_geometry(pc=(0.45, 0.23, 0.54), rot=(0, 0, 0), px_um=400)
    small = s.fit_plane()
    e_rot = np.abs(np.degrees(small["said"]["rot"]) - np.degrees(rot_true)).max()
    check("a wrong pixel size leaves the plane where it was", e_rot < 0.3 and np.abs(np.array(small["pc"]) - pc_true).max() < 0.001 and np.abs(np.array(small["said"]["step"]) - 400 / 560).max() < 0.02 and s.geometry["px_um"] == 400,
          f"400 µm for 560: rotations within {e_rot:.3f}°, steps {np.round(small['said']['step'], 3)} of what they say (400/560 = {400 / 560:.3f})")
    # none given: the scan's own (these patterns came from memory and have none), else the
    # detector's width over the pattern's pixels
    s.set_geometry(px_um=0)
    check("no pixel size is the detector's width over the pattern's", abs(s.geometry["px_um"] - 1000 * s.settings["detector_width_mm"] / 60) < 1e-9 and not s.scan["has_px"], f"{s.geometry['px_um']:.0f} µm")
    s.configure(fit_grid=5, plane_stride=2, plane_patterns_max=4096)
    s.set_geometry(rot=(0, 0, 0), step_x_um=200, step_y_um=200)

    # ── averaging with neighbours (NLPAR) ──
    # two grains, and a third one cell wide running through each of them, under noise six times
    # the patterns' own contrast
    rows, cols = 14, 20
    s.set_patterns(np.zeros((rows, cols, 60, 60), np.float32))
    s.set_geometry(pc=pc_true, sample_tilt_deg=70, detector_tilt_deg=0, px_um=70 * 8, step_x_um=2, step_y_um=2)
    grain = np.zeros((rows, cols), int)
    grain[:, 10:] = 1
    grain[:, 4] = 2
    grain[7, 12:18] = 2
    q_grain = random_quaternions(rng, 3)[grain.ravel()]
    clean = s.simulate(q_grain, cells=np.arange(rows * cols)).reshape(rows, cols, 60, 60)
    noisy = (128 + 50 * clean / clean.std() + 300 * rng.normal(size=clean.shape)).astype(np.float32)
    s.set_patterns(noisy)
    s.set_geometry(pc=pc_true)
    thin = grain.ravel() == 2
    s.configure(mask=False)
    d = ze.Solver().settings
    check("the averaging's defaults are the published method", (d["nlpar"], d["nlpar_radius"], d["nlpar_iterations"], d["nlpar_lambda"]) == (False, 3, 1, 0.7), "off; when on, one pass over 7 × 7 at lambda 0.7")
    worst = worst_raw = worst_shares = 0.0
    views = []
    # (against the reference: the averaging alone, the noise's weights set aside)
    s.configure(noise_weights=False)
    for radius, passes, lam in ((1, 3, 0.7), (2, 2, 0.9), (3, 1, 0.7)):
        s.configure(nlpar=True, nlpar_radius=radius, nlpar_iterations=passes, nlpar_lambda=lam)
        ref, shares = nlpar_reference(noisy, radius, passes, lam)
        for cell in (0, cols - 1, 4 * cols + 4, 7 * cols + 14, 6 * cols + 10, rows * cols - 1):
            worst = max(worst, float(np.abs(s.pattern(cell) - unit(ref[cell // cols, cell % cols])).max()))
            # the average before the filters, and what the engine says went into it
            worst_raw = max(worst_raw, float(np.abs(s.pattern(cell, "averaged") - ref[cell // cols, cell % cols]).max()) / float(noisy.std()))
            v = s.nlpar_view()
            mine = shares[cell // cols, cell % cols]
            worst_shares = max(worst_shares, float(np.abs(np.nan_to_num(v["shares"]) - mine).max()))
            views.append(v["shares"].shape == mine.shape and abs(v["own"] - mine[mine.shape[0] // 2, mine.shape[1] // 2]) < 1e-5 and 0 < v["left"] < 1 and v["noise"] > 0
                         # (no share where the window leaves the map)
                         and np.isnan(v["shares"]).any() == (min(cell // cols, cell % cols, rows - 1 - cell // cols, cols - 1 - cell % cols) < radius * passes))
    check("neighbour averaging is the method as written", worst < 2e-5, f"largest difference from the reference {worst:.1e} (pixels are about {1 / 60:.3f}), for 3 passes of 3 × 3, 2 of 5 × 5 and 1 of 7 × 7")
    check("a pattern can be looked at averaged and not yet filtered, with what went into it", worst_raw < 1e-5 and worst_shares < 1e-5 and all(views),
          f"the unfiltered averages differ from the reference by at most {worst_raw:.1e} of the patterns' spread, each one's shares of its neighbours by {worst_shares:.1e}")
    s.configure(mask=True, nlpar=False, noise_weights=True)
    s.pattern(0)
    check("a pattern not averaged has no such account", s.nlpar_view() is None and np.array_equal(s.pattern(5, "averaged"), s.pattern(5, False)))

    def averaged(**kw):
        s.configure(**kw)
        r = s.index()
        d = np.degrees(s.disorientation(r["quaternions"].reshape(-1, 4), q_grain))
        said = [e["text"] for e in s.events() if e["kind"] == "log" and "averaging" in e["text"]]
        left = float(said[0].split(" % of it left")[0].split()[-1]) if said else 100.0
        return r, d, left

    r0, d0, _ = averaged()
    ra, da, left = averaged(nlpar=True, nlpar_radius=1, nlpar_iterations=3, nlpar_lambda=0.7)
    check("it quiets the patterns and keeps a grain one cell wide", left < 60 and ra["ncc"].mean() > 1.5 * r0["ncc"].mean() and (da[thin] < 1).sum() >= max((d0[thin] < 1).sum(), 0.9 * thin.sum()) and (da < 1).mean() >= (d0 < 1).mean(),
          f"{left:.0f} % of the noise left; mean NCC {r0['ncc'].mean():.3f} → {ra['ncc'].mean():.3f}; within 1°: {100 * (d0 < 1).mean():.1f} % → {100 * (da < 1).mean():.1f} %, of the thin grain's {int(thin.sum())} cells {int((d0[thin] < 1).sum())} → {int((da[thin] < 1).sum())}")
    rw, dw, left_w = averaged(nlpar_radius=3, nlpar_iterations=1)
    check("one wide pass at the same lambda averages the thin grain away", (dw[thin] < 1).mean() < (da[thin] < 1).mean(),
          f"one pass of 7 × 7: {left_w:.0f} % of the noise left, of the thin grain's cells {int((dw[thin] < 1).sum())} are still its own")
    rb, db, _ = averaged(nlpar_radius=1, nlpar_iterations=3, batch=37)
    apart = np.degrees(s.disorientation(ra["quaternions"].reshape(-1, 4), rb["quaternions"].reshape(-1, 4)))
    check("the averages do not depend on the batch", apart.max() < 0.02 and np.abs(ra["ncc"] - rb["ncc"]).max() < 1e-3, f"batches of 256 and of 37: at most {apart.max():.4f}° and {np.abs(ra['ncc'] - rb['ncc']).max():.1e} in NCC apart")
    s.configure(nlpar=False, batch=256)

    # ── synthetic, two phases ──
    s.add_phase(GAN)
    gan = s.phases[1]
    check("the GaN master loads (hexagonal, polar)", gan["point_group"] == 25 and gan["laue"] == "6/mmm" and gan["side"] == 301, str(gan))
    pats, q_true, ph_true = synthetic(s, rng, 6, 10, pc_true, 2, noise=1.5)
    s.set_patterns(pats)
    for by in ("nmi", "ncc"):
        s.configure(phase_by=by)
        r = s.index()
        right = r["phase"].ravel() == ph_true
        dis = np.empty(len(ph_true))
        for k in (0, 1):
            mk = ph_true == k
            dis[mk] = np.degrees(s.disorientation(r["quaternions"].reshape(-1, 4)[mk], q_true[mk], phase=k))
        check(f"two phases are told apart by {by}", right.mean() > 0.97 and np.median(dis[right]) < 0.3, f"{100 * right.mean():.0f} % right, median {np.median(dis[right]):.3f}°")
    ni, gan = s.phases
    # an orientation and its stored form are the same orientation: they simulate the same pattern.
    # For GaN that takes the rotations of 6mm itself (six about c), not its Laue class's twelve,
    # half of which would flip the polar axis
    qs = rng.normal(size=(200, 4)).astype(np.float32)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)

    def same(ph):
        a, b = s.simulate(qs, phase=ph), s.simulate(s.reduce(qs, phase=ph)[0], phase=ph)
        a = a - a.mean((1, 2), keepdims=True)
        b = b - b.mean((1, 2), keepdims=True)
        return float(((a * b).sum((1, 2)) / np.sqrt((a * a).sum((1, 2)) * (b * b).sum((1, 2)))).min())
    flipped = qs.astype(np.float64) @ np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])  # q · (a 180° rotation about the crystal's x) … as (w, x, y, z) rows
    d_flip = np.degrees(s.disorientation(flipped, qs, phase=1))
    check("a polar crystal's orientations are reduced by its own rotations", same(0) > 0.995 and same(1) > 0.995 and d_flip.min() > 1,
          f"patterns of an orientation and of its stored form correlate at least {same(0):.4f} (nickel), {same(1):.4f} (GaN); GaN flipped about x is {d_flip.min():.0f}° to {d_flip.max():.0f}° away, not 0")
    # a toy scan from the two masters: a seed is a scan, and its answer comes with it
    s.set_geometry(pc=(0.45, 0.25, 0.52), rot=(0, 0, 0), px_um=0)
    toy = s.synthesize(toy_seed=7, toy_rows=20, toy_cols=28, toy_height=60, toy_width=60, toy_grains=12, toy_counts=20)
    first = s.pattern(5, processed=False).copy()
    again = s.synthesize()
    same_scan = np.array_equal(toy["quaternions"], again["quaternions"]) and np.array_equal(toy["phase"], again["phase"]) and np.abs(s.pattern(5, processed=False) - first).max() < 1e-4 * np.abs(first).max()
    other = s.synthesize(toy_seed=8)
    s.synthesize(toy_seed=7)
    rt = s.index()
    found = rt["phase"].ravel()
    ok_ph = found == toy["phase"].ravel()
    dt = np.full(found.size, np.nan)
    for k in (0, 1):
        mk = ok_ph & (found == k)
        dt[mk] = np.degrees(s.disorientation(rt["quaternions"].reshape(-1, 4)[mk], toy["quaternions"].reshape(-1, 4)[mk], phase=k))
    grains = len(np.unique(toy["quaternions"].reshape(-1, 4), axis=0))
    # the convention the exports write in, and finding it again from what they wrote: one planted
    # (the sample's axes exchanged, active angles, GaN's crystal axes on a*), written to a .ctf,
    # read back and identified against the results; nickel and GaN told apart by their labels.
    # The .ang is the engine's frame whatever convention is in use, and either format's crystal
    # axes are its maker's: GaN's X on a in the .ang, on a* in the .ctf
    planted = {"axes": [2, -1, 3], "active": True, "crystal": "x_astar_z_c"}
    def read_ctf(path):
        lines = open(path, encoding="utf-8").read().splitlines()
        at = next(i for i, l in enumerate(lines) if l.startswith("Phase\tX\tY"))
        return lines[1], np.loadtxt(lines[at + 1:], delimiter="\t", ndmin=2)
    with tempfile.TemporaryDirectory() as d:
        own = {"ang": os.path.join(d, "own.ang"), "ctf": os.path.join(d, "own.ctf")}
        for p in own.values():
            s.export(p)
        s.frame = planted
        s.export(os.path.join(d, "planted.ang"))
        s.export(os.path.join(d, "planted.ctf"))
        prj, cols_ctf = read_ctf(os.path.join(d, "planted.ctf"))
        own_prj, own_ctf = read_ctf(own["ctf"])
        own_text = open(own["ang"], encoding="utf-8").read()
        same_ang = own_text == open(os.path.join(d, "planted.ang"), encoding="utf-8").read()
        own_ang = np.loadtxt(own["ang"], comments="#", usecols=(0, 1, 2), ndmin=2)
    def bunge_matrix(e):
        (c1, c, c2), (s1, s_, s2) = np.cos(e).T, np.sin(e).T
        return np.stack([c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s_,
                         -c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s_,
                         s1 * s_, -c1 * s_, c], -1).reshape(-1, 3, 3)
    # the turn the .ctf's crystal axes make on the .ang's, by phase (a* is 30° from a toward b)
    c30, s30 = np.sqrt(3) / 2, 0.5
    on_astar = np.array([[c30, s30, 0], [-s30, c30, 0], [0, 0, 1]])
    off = {}
    for k in (0, 1):
        mk = found == k
        g_ang, g_ctf = bunge_matrix(own_ang[mk]), bunge_matrix(np.radians(own_ctf[mk, 5:8]))
        off[k] = np.abs(g_ctf - (on_astar if k == 1 else np.eye(3)) @ g_ang).max()
    check("the .ang is the engine's frame whatever convention is set; a hexagonal phase has X on a in it and on a* in the .ctf",
          same_ang and "# FRAME: X +x Y +y Z +z, passive, X||a Z||c*\n" in own_text and "X +x Y +y Z +z, passive, X||a* Z||c" in own_prj
          and max(off.values()) < 1e-4, f".ang unchanged {same_ang}; {own_prj}; largest difference by phase {off}")
    written = s.frame["text"]
    s.frame = None
    labels = np.where(cols_ctf[:, 0] == 0, -1, cols_ctf[:, 0]).astype(np.int32)
    pf = s.identify_frame(np.radians(cols_ctf[:, 5:8]), labels)
    check("a planted convention is found again from the .ctf it was written in", pf["frame"]["axes"] == planted["axes"] and pf["frame"]["active"]
          and pf["frame"]["crystal"] == "x_astar_z_c" and pf["installed"] and np.degrees(np.linalg.norm(pf["misorientation"])) < 0.01
          and s.frame["axes"] == planted["axes"] and pf["matched"] == [1, 2] and written in prj and pf["median_deg"] < 0.01 and pf["runner_up_deg"] > 5,
          f"{pf['frame']['text']}; median {pf['median_deg']:.4f}°, misorientation left {np.degrees(np.linalg.norm(pf['misorientation'])):.4f}°, the next convention {pf['runner_up_deg']:.1f}°, phases matched to labels {pf['matched']}")
    # counted electrons: whole numbers, 20 a pixel on average, as noisy as counts are
    raw = np.stack([s.pattern(c, processed=False) for c in range(0, 560, 7)])
    counted = np.array_equal(raw, np.round(raw)) and raw.min() >= 0 and abs(raw.mean() - 20) < 1.5
    s.synthesize(toy_counts=0)
    clean = np.stack([s.pattern(c, processed=False) for c in range(0, 560, 7)])
    lam = (clean - clean.min()) * 20 / (clean.mean() - clean.min())
    shot = float(((raw - lam) ** 2).mean() / lam.mean())
    s.synthesize(toy_counts=20)
    check("a toy scan is made from a seed, with its answer", s.scan["rows"] == 20 and s.scan["cols"] == 28 and s.scan["pattern_shape"] == (60, 60) and same_scan and not np.array_equal(other["quaternions"], toy["quaternions"])
          and 2 <= grains <= 12 and set(np.unique(toy["phase"])) <= {0, 1} and ok_ph.mean() > 0.97 and np.nanmedian(dt) < 0.3 and counted and 0.85 < shot < 1.15,
          f"{grains} grains of {len(np.unique(toy['phase']))} phases, {raw.mean():.1f} electrons a pixel, noise variance {shot:.2f} × the mean; indexed: phase right for {100 * ok_ph.mean():.1f} %, median {np.nanmedian(dt):.3f}° from the answer")
    # the camera: a gain and a bias, read noise per pixel and per row, a bit depth; then the beam's
    # spot, which mixes the grains where it straddles a boundary and leaves the answer as it was
    s.synthesize(toy_gain=2, toy_bias=50, toy_read_noise=3, toy_row_noise=2, toy_bits=12)
    cam = np.stack([s.pattern(c, processed=False) for c in range(0, 560, 7)]).astype(np.float64)
    resid = cam - (50 + 2 * lam)
    cam_var = float((resid ** 2).mean() / (4 * lam + 9 + 4 + 1 / 12).mean())
    row_var = float(resid.mean(-1).var() / (4 + (4 * lam.mean() + 9 + 1 / 12) / 60))
    cam_kind = s.scan["dtype"], bool(np.array_equal(cam, np.round(cam)))
    spot = s.synthesize(toy_gain=1, toy_bias=0, toy_read_noise=0, toy_row_noise=0, toy_bits=0, toy_counts=0, toy_spot=1.5)
    spotted = np.stack([s.pattern(c, processed=False) for c in range(0, 560, 7)]).astype(np.float64)
    affine = []
    for a, b in zip(clean.reshape(len(clean), -1).astype(np.float64), spotted.reshape(len(spotted), -1)):
        k = np.polyfit(a, b, 1)
        affine.append(np.abs(b - np.polyval(k, a)).max() < 1e-4 * np.abs(b).max())
    mixed = 1 - float(np.mean(affine))
    # the detector's noise measured from the scan, against the camera that made it; then the
    # generalized Anscombe transform: indexed as well, and the averaged view back in stored levels
    s.synthesize(toy_counts=10, toy_gain=2, toy_bias=0, toy_read_noise=3, toy_row_noise=1, toy_bits=0, toy_spot=0)
    # (a Stop with nothing running does not stop the next call)
    s.cancel()
    nz = s.fit_noise()
    noise_ok = abs(nz["a"] - 2) < 0.1 and abs(nz["b"] - 10) < 1 and abs(nz["row_sd"] - 1) < 0.15 and nz["col_sd"] < 0.2 and abs(nz["corr_x"]) < 0.03
    # (the settings stay 0: the scan's own line is used, which the transform measures itself)
    set_ab = (s.settings["noise_a"], s.settings["noise_b"])
    s.configure(anscombe=True, nlpar=True)
    ra = s.index()
    # indexed, each phase is measured on its own cells: one camera made both
    by_phase = s.fit_noise()["phases"]
    oka = ra["phase"].ravel() == toy["phase"].ravel()
    da = np.full(oka.size, np.nan)
    for k in (0, 1):
        mk = oka & (ra["phase"].ravel() == k)
        da[mk] = np.degrees(s.disorientation(ra["quaternions"].reshape(-1, 4)[mk], toy["quaternions"].reshape(-1, 4)[mk], phase=k))
    level = np.mean([s.pattern(c, processed="averaged").mean() / s.pattern(c, processed=False).mean() for c in range(0, 560, 37)])
    noise_map = s.pattern(0, processed="noise")
    s.configure(anscombe=False, nlpar=False, toy_gain=1, toy_read_noise=0, toy_row_noise=0)
    check("the detector's noise is measured from the scan, and the patterns indexed through the Anscombe transform",
          noise_ok and set_ab == (0, 0) and oka.mean() > 0.97 and np.nanmedian(da) < 0.3
          and abs(level - 1) < 0.02 and 0.8 < np.median(noise_map[noise_map > 0]) < 1.2,
          f"variance {nz['a']:.3f} × mean + {nz['b']:.2f} (made with 2 and 9, rows' offsets 1: {nz['row_sd']:.2f}); through the transform: phase right for "
          f"{100 * oka.mean():.1f} %, median {np.nanmedian(da):.3f}°; the averaged view's level {level:.4f} × the stored one's")
    check("once indexed, each phase's noise is measured on its own cells",
          sorted(p["phase"] for p in by_phase) == [0, 1] and all(abs(p["a"] - 2) < 0.2 and abs(p["b"] - 10) < 2 for p in by_phase),
          "; ".join(f"phase {p['phase']}: {p['a']:.3f} × mean + {p['b']:.2f} from {p['used']} quads" for p in by_phase))
    s.synthesize(toy_counts=20, toy_spot=0)
    check("a toy camera records with its gain, bias, read and row noise and bit depth; a spot mixes the grains at their boundaries",
          cam_kind == ("uint16", True) and 0.85 < cam_var < 1.15 and 0.7 < row_var < 1.3 and np.array_equal(spot["quaternions"], toy["quaternions"]) and 0.05 < mixed < 0.6,
          f"{cam_kind[0]}, variance {cam_var:.2f} × the model's, rows' offsets {row_var:.2f} × theirs; with a spot of 1.5 cells, {100 * mixed:.0f} % of the cells mix grains")
    # the same as an experiment on fitting: a detector rotated and a wide map (the true geometry),
    # an orientation per cell, a tenth of the cells blank, patterns that are mostly background,
    # not square, counted twice over with different noise; then the geometry moved off, for the
    # plane fit to bring back (the sample frame following the plane, which then has the rotation)
    true_rot = np.radians((0.5, -1.0, 1.0))
    s.set_geometry(pc=(0.45, 0.25, 0.52), rot=tuple(true_rot), px_um=560, step_x_um=150, step_y_um=150)
    exp = dict(toy_seed=11, toy_rows=18, toy_cols=24, toy_height=60, toy_width=72, toy_grains=18 * 24, toy_blank=0.1, toy_contrast=0.3, toy_background_sigma=0.4, toy_counts=200)
    t5 = s.synthesize(toy_noise_seed=5, **exp)
    p5 = s.pattern(3, processed=False).copy()
    t6 = s.synthesize(toy_noise_seed=6)
    recount = np.array_equal(t5["quaternions"], t6["quaternions"]) and np.array_equal(t5["phase"], t6["phase"]) and not np.array_equal(s.pattern(3, processed=False), p5)
    blank = t6["phase"].ravel() < 0
    s.set_geometry(pc=(0.46, 0.24, 0.53), rot=(0, 0, 0))
    # (every cell: on a map this small, every second one leaves the rotations twice as uncertain)
    s.configure(plane_frame="follow", plane_stride=1)
    pf = s.fit_plane()
    s.configure(plane_frame="nominal", plane_stride=2)
    e_pc = np.abs(np.array(pf["pc"]) - t6["geometry"]["pc"]).max()
    e_rot = np.degrees(np.abs(np.array(pf["rot"]) - t6["geometry"]["rot"]).max())
    rx = s.index()
    acc = rx["sweep"].ravel() >= 0
    okx = rx["phase"].ravel() == t6["phase"].ravel()
    dx = np.full(blank.size, np.nan)
    for k in (0, 1):
        mk = okx & (t6["phase"].ravel() == k)
        dx[mk] = np.degrees(s.disorientation(rx["quaternions"].reshape(-1, 4)[mk], t6["quaternions"].reshape(-1, 4)[mk], phase=k))
    check("a toy scan can be an experiment on fitting", s.scan["pattern_shape"] == (60, 72) and 0.05 < blank.mean() < 0.16 and recount and len(np.unique(t6["grain"])) > 300
          and np.allclose(t6["geometry"]["rot"], true_rot) and e_pc < 0.002 and e_rot < 0.5 and not acc[blank].any() and acc[~blank].mean() > 0.9 and np.nanmedian(dx) < 0.5,
          f"{100 * blank.mean():.0f} % blank cells, none accepted ({100 * acc[~blank].mean():.0f} % of the crystals are); the plane fit from 0.01 off and no rotation: pattern centre within {e_pc:.5f}, rotation within {e_rot:.3f}°; orientations a median {np.nanmedian(dx):.3f}° from the answer")
    # a threshold no match reaches: the plane fit takes the matches above chance instead, which
    # leave the blank cells out (after #17); on noise alone (its background subtracted, as by
    # default: left on it, the master can find the background's hump and stand above chance),
    # too few of those, and it fits nothing
    s.configure(accept_z=1e6, plane_stride=1)
    s.set_geometry(pc=(0.46, 0.24, 0.53), rot=(0, 0, 0), plane_kind="none")
    pz = s.fit_plane()
    e_z = np.abs(np.array(pz["pc"]) - t6["geometry"]["pc"]).max()
    pts = s.plane_points()
    on_blank = blank[pts["cells"].astype(np.int64)]
    blank_in, crystal_in = pts["used"][on_blank].mean(), pts["used"][~on_blank].mean()
    was = {k: s.settings[k] for k in ("static_background", "dynamic_background")}
    s.configure(toy_contrast=0.001, toy_counts=1, static_background="average", dynamic_background="subtract")
    s.synthesize()
    try:
        noise_fit = s.fit_plane()
        none_fitted, noise_said = False, f"{noise_fit['n_used']} of {noise_fit['n_patterns']} fitted"
    except ze.Error as err:
        none_fitted, noise_said = "TooFewFitPatterns" in str(err), str(err).split(": ")[-1]
    s.configure(accept_z=15, plane_stride=2, **was)
    check("with no match accepted, the plane fit takes those above chance, and none without them",
          blank_in < 0.15 and crystal_in > 0.9 and e_z < 0.003 and none_fitted,
          f"{100 * crystal_in:.0f} % of the crystals' fit patterns took part and {100 * blank_in:.0f} % of the blank cells'; pattern centre within {e_z:.5f}; on noise alone: {noise_said}")
    s.configure(toy_blank=0, toy_contrast=1, toy_background_sigma=0, toy_noise_seed=0, toy_counts=20, toy_height=60, toy_width=60, toy_grains=24)
    # a map too faint to tell the source's path (the benchmark's "faint"): Auto takes one centre,
    # the pattern centre where its fit patterns stand, not the vote's
    f = ze.Solver()
    try:
        f.add_phase(NI)
        truth = (0.46, 0.27, 0.55)
        f.set_geometry(pc=truth, rot=(0, 0, 0), sample_tilt_deg=70, detector_tilt_deg=0, px_um=0, step_x_um=2, step_y_um=2)
        f.synthesize(toy_seed=3, toy_rows=24, toy_cols=32, toy_grains=40, toy_blank=0, toy_spread_deg=0, toy_height=60, toy_width=60, toy_counts=3, toy_contrast=0.2, toy_background_sigma=0.4)
        f.set_geometry(pc=(0.472, 0.26, 0.562), plane_kind="none")
        a = f.fit_geometry()
        e_auto = np.abs(np.array(a["pc"]) - truth).max()
        e_vote = np.abs(np.array(a["start_pc"]) - truth).max()
        on_steps = f.geometry["plane_kind"] == "none"
    finally:
        f.close()
    # (the vote's own error on this map is 0.002 to 0.014 from one noise draw to another)
    check("one centre keeps the scan's steps and takes its fit patterns' pattern centre", a["model"] == "centre" and on_steps and e_auto < 0.002 and e_vote > e_auto,
          f"{a['model']}: within {e_auto:.5f}, the vote {e_vote:.5f}")
    check("the masters' symmetries shape the search", ni["n_fold"] == 4 and ni["inversion"] and gan["n_fold"] in (2, 6) and not gan["inversion"], f"nickel: order {ni['n_fold']} about z, inversion; GaN: order {gan['n_fold']} at least, none")
    s.close()

    # ── the real scan ──
    s = ze.Solver()
    s.open(SCAN)
    info = s.scan
    check("the nickel scan opens", info["rows"] == 55 and info["cols"] == 75 and info["pattern_shape"] == (60, 60) and info["format"] == "kikuchipy h5ebsd" and info["has_background"] and info["has_pc"], str(info))
    pc_file = np.array(s.geometry["pc"])
    check("its geometry comes from the file", np.allclose(pc_file, (0.42326, 0.21363, 0.50207), atol=1e-4) and s.geometry["sample_tilt_deg"] == 70)
    raw = s.pattern(0, processed=False)
    proc = s.pattern(0, processed=True)
    check("patterns come as stored and filtered", raw.shape == (60, 60) and 0 <= raw.min() and raw.max() <= 255 and abs(float(proc.sum())) < 1e-2 and abs(float((proc ** 2).sum()) - 1) < 1e-3)

    # the filters against their definitions, one at a time on stored pixels (the noise's weights,
    # which come after them, set aside)
    s.configure(noise_weights=False)
    cells = s.lattice(1024)
    avg = np.mean([s.pattern(int(c), processed=False) for c in cells], axis=0)
    s.configure(static_background="average", dynamic_background="none", mask=False, static_patterns=1024)
    lattice_ok = len(cells) > 900 and np.abs(s.pattern(7) - unit(s.pattern(7, processed=False) - avg)).max() < 1e-4
    # by default, every pattern (up to 65 536), with its variance about it
    s.configure(static_patterns=0)
    every = np.mean([s.pattern(c, processed=False) for c in range(4125)], axis=0)
    s.fit_noise()
    bs = s.background_stats()
    check("the static background is the average pattern", lattice_ok and bs["taken"] == bs["cells"] == 4125 and np.abs(s.pattern(0, "background") - every).max() < 1e-3
          and 0 < bs["error_ratio"] < 0.1 and np.all(bs["curve"][bs["curve"][:, 2] > 0, 1] > 0),
          f"over {len(cells)} patterns of a lattice, or by default all {bs['taken']}: its own noise {100 * bs['error_ratio']:.1f} % of a pattern's")
    s.configure(static_patterns=1024)
    bg = s.pattern(0, "background")
    s.configure(static_background="none", dynamic_background="subtract")
    try:
        s.pattern(0, "background")
        refused = False
    except Exception:
        refused = True
    check("the background subtracted can be looked at (and is refused when there is none)", np.abs(bg - avg).max() < 1e-3 * float(np.abs(avg).max()) and refused)
    s.configure(static_patterns=0)
    # the dynamic background is a Gaussian blur of the pattern: a narrow one tap by tap out to
    # three sigma, a wide one from sums over boxes of pixels (prep.wgsl)
    stored = s.pattern(7, processed=False).astype(np.float64)
    off = {}
    for frac in (0.15, 0.3, 0.5):
        s.configure(dynamic_sigma=frac)
        off[frac] = float(np.sqrt(((s.pattern(7) - unit(stored - gauss_reference(stored, frac * 60))) ** 2).sum()))
    check("the dynamic background is a Gaussian blur", off[0.15] < 0.02 and off[0.3] < 0.01 and off[0.5] < 0.01,
          "rms difference from the blur carried to the edges, as a share of the filtered pattern: " + ", ".join(f"{100 * v:.2f} % at sigma {k * 60:g} px" for k, v in off.items()))
    # CLAHE on the stored pattern itself, the same input on the device and in NumPy: on a
    # filtered one their rounding can differ enough to move a pixel to the next histogram level
    s.configure(dynamic_sigma=0.15, dynamic_background="none")
    before = s.pattern(7, processed=False).astype(np.float32)
    worst = 0.0
    for grid, bins, clip in ((4, 64, 40.0), (7, 32, 2.0), (8, 128, 40.0)):
        s.configure(clahe=True, clahe_grid=grid, clahe_bins=bins, clahe_clip=clip)
        worst = max(worst, float(np.abs(s.pattern(7) - unit(clahe_reference(before, grid, bins, clip))).max()))
    check("CLAHE is the reference's", worst < 2e-4, f"largest difference from the reference {worst:.1e} (pixels are about {1 / 60:.3f})")
    s.configure(mask=True, clahe_grid=4, clahe_bins=64, clahe_clip=40)
    inside = (np.arange(60)[:, None] - 29.5) ** 2 + (np.arange(60)[None, :] - 29.5) ** 2 <= 30 ** 2
    check("the mask comes last", np.abs(s.pattern(7) - unit(clahe_reference(before, 4, 64, 40.0), inside)).max() < 2e-4 and (s.pattern(7)[~inside] == 0).all())
    s.configure(static_background="average", dynamic_background="subtract", clahe=False, noise_weights=True)
    mean, std = s.pattern_stats()
    check("pattern statistics give an overview", mean.shape == (55, 75) and abs(float(mean[0, 0]) - raw.mean()) < 1e-2 and (std > 0).all())
    s.add_phase(NI)
    # the vote on the real scan, from a wrong start: the ballots land where the scan's own
    # centre is, the mean of the scores a ridge away from it (on 5 × 5 patterns: with 10 × 10,
    # the default, the mean is off by 0.006 to 0.007 and the ballots by 0.004 to 0.006)
    off = {}
    s.configure(fit_grid=5)
    for rule in ("ballots", "mean"):
        s.configure(pc_vote=rule)
        s.set_geometry(pc=(0.36, 0.16, 0.46))
        off[rule] = float(np.abs(np.array(s.fit_pc()["pc"]) - pc_file).max())
    s.configure(pc_vote="ballots", fit_grid=10)
    s.set_geometry(pc=pc_file)
    check("ballots find the nickel scan's centre where the mean vote does not", off["ballots"] < 0.006 and off["mean"] > 2 * off["ballots"], f"off by {off['ballots']:.4f} against {off['mean']:.4f}")
    q_ref = np.fromfile(DATA / "nickel" / "reference_quaternions.f32", "<f4").reshape(-1, 4)
    seen = []
    t0 = time.perf_counter()
    r = s.index(lambda st: seen.append((st["done"], st["total"])))
    dt = time.perf_counter() - t0
    dis = np.degrees(s.disorientation(r["quaternions"].reshape(-1, 4), q_ref))
    check("the nickel scan indexes as kikuchipy refined it", np.median(dis) < 0.6 and (dis < 3).mean() > 0.97 and r["ncc"].mean() > 0.45,
          f"median {np.median(dis):.3f}° apart, within 3°: {100 * (dis < 3).mean():.1f} %, mean NCC {r['ncc'].mean():.3f}, {4125 / dt:.0f} patterns/s")
    # the master smoothed against aliasing per detector pixel: simulated patterns against each
    # pixel as the true average over its footprint (8 × 8 times the pixels, unsmoothed, averaged)
    a = ze.Solver()
    try:
        a.add_phase(NI)
        q8 = np.random.default_rng(2).normal(size=(12, 4))
        q8 = (q8 / np.linalg.norm(q8, axis=1, keepdims=True)).astype(np.float32)

        def sim(h, antialias):
            a.set_patterns(np.zeros((1, 12, h, h), np.float32))
            a.set_geometry(pc=(0.5, 0.3, 0.6), sample_tilt_deg=70, detector_tilt_deg=0, px_um=0, rot=(0, 0, 0), plane_kind="none")
            a.configure(master_antialias=antialias, master_smooth=0, clahe=False, mask=True)
            return a.simulate(q8, cells=np.arange(12), phase=0).astype(np.float64)

        truth = sim(480, False).reshape(12, 60, 8, 60, 8).mean((2, 4))
        inside = (np.arange(60)[:, None] - 29.5) ** 2 + (np.arange(60)[None, :] - 29.5) ** 2 <= 30 ** 2

        def miss(x):
            x = x[:, inside] - x[:, inside].mean(1, keepdims=True)
            t = truth[:, inside] - truth[:, inside].mean(1, keepdims=True)
            return float(1 - ((x * t).sum(1) / np.sqrt((x * x).sum(1) * (t * t).sum(1))).mean())

        none = miss(sim(60, False))
        aa = miss(sim(60, True))
        sm = a.smoothing()
    finally:
        a.close()
    check("the master is smoothed against aliasing as much as each detector pixel's footprint needs",
          aa < none / 10 and aa < 2.5e-3 and sm["levels"] >= 2 and sm["k_near"] > 1.5 * sm["k_far"] and sm["sigma_near"] > sm["sigma_far"] > 0,
          f"1 − NCC against the pixels' true averages {aa:.1e} (unsmoothed {none:.1e}); footprint {sm['k_near']:.2f} to {sm['k_far']:.2f} master pixels, sigma {sm['sigma_near']:.2f} to {sm['sigma_far']:.2f}, {sm['levels']} smoothings")
    check("progress is reported as indexing goes", len(seen) >= 2 and all(a[0] < b[0] for a, b in zip(seen, seen[1:])) and seen[-1] == (4125, 4125), f"{seen}")
    # kikuchipy's orientations are in the frame this engine computes in: identified, they take
    # its axes with next to no misorientation left, and nothing else comes close
    kf = s.identify_frame(s.reduce(q_ref)[1], np.zeros(len(q_ref), np.int32))
    s.frame = None
    k_mis = np.degrees(np.linalg.norm(kf["misorientation"]))
    check("kikuchipy's orientations are found in the engine's frame", kf["frame"]["axes"] == [1, 2, 3] and not kf["frame"]["active"] and kf["installed"]
          and k_mis < 0.3 and kf["median_deg"] < 0.6 and kf["runner_up_deg"] > 10,
          f"{kf['frame']['text']}; median {kf['median_deg']:.3f}°, misorientation left {k_mis:.3f}° (changing {np.degrees(np.linalg.norm(kf['misorientation_rows'])):.3f}° over the rows, {np.degrees(np.linalg.norm(kf['misorientation_cols'])):.3f}° over the columns), the next convention {kf['runner_up_deg']:.1f}°")
    check("nearly every match is accepted", (r["sweep"] >= 0).mean() > 0.98 and np.median(r["z"]) > 30, f"{100 * (r['sweep'] >= 0).mean():.1f} % at z ≥ {s.settings['accept_z']:g}, median z {np.median(r['z']):.1f}")
    # acceptance: one threshold for the scan. Chance is measured once, on a sample; z is the
    # NMI on that scale whatever the batch; and an absolute NMI can be the threshold instead
    med, spread = s.chance()
    zs = (r["nmi"] - med) / spread
    s.configure(batch=97)
    rb = s.index()
    s.configure(batch=256, accept_nmi=0.05)
    ra = s.index()
    s.configure(accept_nmi=0)
    check("acceptance is one threshold for the scan, not a batch's", 0.005 < med < 0.03 and 0 < spread < 0.005 and np.abs(zs - r["z"]).max() < 1e-3 * np.abs(r["z"]).max()
          and np.array_equal(rb["z"], r["z"]) and np.array_equal(rb["sweep"], r["sweep"]),
          f"chance NMI {med:.4f} ± {spread:.4f}: z {s.settings['accept_z']:g} is NMI {med + s.settings['accept_z'] * spread:.4f}; batches of 97 and 256 accept the same cells")
    acc = ra["sweep"] >= 0
    check("or an absolute mutual information", acc.mean() > 0.95 and (ra["nmi"][acc] >= 0.05).all() and not acc[ra["nmi"] < 0.05].any(), f"NMI ≥ 0.05 accepts {100 * acc.mean():.1f} %")
    s.configure(ipf_colors="classic")  # (the default is the paper's key by direction)
    rgba = s.map("ipf_z")
    check("maps are images", rgba.shape == (55, 75, 4) and (rgba[..., 3] == 255).all() and s.map("ncc").shape == (55, 75, 4) and s.map("z").shape == (55, 75, 4) and s.map("sweep").shape == (55, 75, 4))
    key, box = s.ipf_key(0, 128)
    k = 127 / (box[2] - box[0])
    at = lambda x, y: key[127 - int(round(y * k)), int(round(x * k))]  # noqa: E731
    check("the inverse pole figure colours come with their key", key.shape == (128, 128, 4) and np.allclose(box, (0, 0, np.sqrt(2) - 1, (np.sqrt(3) - 1) / 2), atol=1e-6)
          and tuple(at(0.004, 0.001)[:3] > 128) == (True, False, False) and tuple(at(0.405, 0.004)[:3] > 128) == (False, True, False) and tuple(at(0.36, 0.352)[:3] > 128) == (False, False, True)
          and key[0, 0, 3] == 0 and 0.3 < (key[..., 3] > 0).mean() < 0.5,
          "the cubic triangle: red at [001], green at [101], blue at [111], nothing outside it")

    # the other colouring: white at the triangle's centre, the same corners
    s.configure(ipf_colors="hue")
    hue, _ = s.ipf_key(0, 128)
    s.configure(ipf_colors="classic")
    at = lambda x, y: hue[127 - int(round(y * k)), int(round(x * k))]  # noqa: E731
    check("or white at the sector's centre", (at(0.264, 0.118)[:3] > 225).all() and tuple(at(0.004, 0.001)[:3] > 128) == (True, False, False) and tuple(at(0.405, 0.004)[:3] > 128) == (False, True, False)
          and tuple(at(0.36, 0.352)[:3] > 128) == (False, False, True) and not np.array_equal(hue, key) and np.array_equal(hue[..., 3], key[..., 3]),
          f"centre {tuple(int(v) for v in at(0.264, 0.118)[:3])}")

    # the keys of Nolze and Hielscher: a light gray centre and the same corners; and by the
    # rotations alone, the triangle beside its mirror image, one centre light and the other dark
    def at_box(img, box, x, y):
        k2 = 127 / max(box[2] - box[0], box[3] - box[1])
        return img[127 - int(round((y - box[1]) * k2)), int(round((x - box[0]) * k2))]
    s.configure(ipf_colors="perfect")
    pk, pbox = s.ipf_key(0, 128)
    s.configure(ipf_colors="perfect_rotation")
    rk, rbox = s.ipf_key(0, 128)
    lk, lbox = s.ipf_key(0, 128, lower=True)
    dark_map = s.map("ipf_z")
    s.configure(ipf_colors="classic")
    mid = at_box(pk, pbox, 0.2585, 0.1162)[:3].astype(int)
    check("the paper's key by direction: a gray centre, the same corners", np.abs(mid - 223).max() < 8 and np.allclose(pbox, box, atol=1e-6)
          and tuple(at_box(pk, pbox, 0.004, 0.001)[:3] > 128) == (True, False, False) and tuple(at_box(pk, pbox, 0.405, 0.004)[:3] > 128) == (False, True, False)
          and tuple(at_box(pk, pbox, 0.36, 0.352)[:3] > 128) == (False, False, True), f"centre {tuple(int(v) for v in mid)}")
    light = at_box(rk, rbox, 0.2585, 0.1162)[:3].astype(int)
    dark = at_box(rk, rbox, 0.1162, 0.2585)[:3].astype(int)
    check("and by orientation: the triangle and its mirror image, light and dark", np.allclose(rbox, (0, 0, np.sqrt(2) - 1, np.sqrt(2) - 1), atol=1e-6) and light.min() > 200 and dark.max() < 60
          and lbox == (0, 0, 0, 0) and lk[..., 3].max() == 0 and (dark_map[..., :3].max(-1) < 140).mean() > 0.05 and not np.array_equal(dark_map, rgba),
          f"centres {tuple(int(v) for v in light)} and {tuple(int(v) for v in dark)}; {100 * (dark_map[..., :3].max(-1) < 140).mean():.0f} % of the map's cells on the dark side")

    # an orientation as the results store one: in the fundamental zone, with its Bunge angles
    qz, eu = s.reduce(q_ref[:50])
    again, _ = s.reduce(qz)
    stored = r["quaternions"].reshape(-1, 4)[:50]
    check("orientations reduce to the fundamental zone", np.degrees(s.disorientation(qz, q_ref[:50])).max() < 1e-3 and np.abs(again - qz).max() < 1e-6 and np.isfinite(eu).all()
          and np.abs(s.reduce(stored)[0] - stored).max() < 1e-6 and np.abs(r["euler"].reshape(-1, 3)[:50] - s.reduce(stored)[1]).max() < 1e-5,
          "as the results are stored, and their Bunge angles the results' own")

    # any cells can be indexed without storing, with the settings' search or one given
    some = np.arange(0, 4125, 207)
    a = s.index_cells(some)
    b = s.index_cells(some, method="spherical", bandwidth=32)
    was = s.settings["method"]
    s.configure(method="spherical", bandwidth=32)
    c = s.index_cells(some)
    # (a bandwidth given with the hybrid search as the settings' method: it has none to change)
    s.configure(method="hybrid", bandwidth=64)
    h = s.index_cells(some, bandwidth=32)
    s.configure(method=was)
    near = np.degrees(s.disorientation(a["quaternions"][0], r["quaternions"].reshape(-1, 4)[some]))
    check("cells can be indexed on the spot, with a search of their own", np.median(near) < 0.05 and np.array_equal(b["quaternions"], c["quaternions"]) and not np.array_equal(a["quaternions"], b["quaternions"])
          and np.isfinite(h["quaternions"]).all()
          and np.array_equal(s.results()["quaternions"], r["quaternions"]),
          f"{len(some)} cells: median {np.median(near):.4f}° from what indexing stored; at bandwidth 32 as the setting would give")

    # a cell under another pattern centre, the one in use staying: what setting that centre,
    # indexing the cell and simulating it would give
    before = s.geometry
    pc0 = np.array(before["pc"])
    s.set_geometry(plane_kind="affine", plane=[[0, 0, v] for v in pc0] + [[0, 0, 1]])
    with_plane = s.geometry
    other, cell = pc0 + [0.01, -0.01, 0.005], int(some[7])
    u = s.cell_under(cell, pc=other)
    kept = s.geometry == with_plane
    s.set_geometry(pc=other)
    v = s.index_cells([cell], method="spherical", bandwidth=s.settings["fit_bandwidth"])
    sim_v = s.simulate(v["quaternions"][0, 0], cells=[cell], phase=0)
    s.set_geometry(**before)
    check("a cell can be indexed and simulated under another pattern centre, the fitted plane staying", kept and np.allclose(u["quaternion"], v["quaternions"][0, 0])
          and abs(u["ncc"] - float(v["ncc"][0, 0])) < 1e-6 and np.abs(u["simulation"].ravel() - np.asarray(sim_v).ravel()).max() < 1e-6,
          f"NCC {u['ncc']:.4f} there, as setting it gives")

    # tuning: the fastest batch size and cutting-up of the work for this machine, by a few
    # timed trials on a sample; the stored results stay as they are and the orientations do
    # not depend on it
    kept = s.results()["quaternions"].copy()
    calls = []
    t0 = time.perf_counter()
    tuned = s.tune(lambda done: calls.append(done))
    took = time.perf_counter() - t0
    said = tuned["summary"].split()
    rt = s.index()
    apart = np.degrees(s.disorientation(rt["quaternions"].reshape(-1, 4), r["quaternions"].reshape(-1, 4)))
    check("tuning picks its settings by the clock and leaves the results alone", np.array_equal(kept, r["quaternions"]) and tuned["summary"].startswith("tuned on")
          and 5 <= int(said[5]) <= 16 and all(s.settings[k] == v for k, v in tuned["after"].items()) and np.percentile(apart, 99) < 0.05,
          f"{took:.1f} s; {tuned['summary']}; indexed again, 99 % of the orientations within {np.percentile(apart, 99):.4f}°")
    s.configure(**tuned["before"])
    # the sample is sized by what the search costs: 4096 patterns for the hybrid search (as for
    # the spherical correlation at bandwidth 64), a quarter of that at a bandwidth whose
    # orientation grid is twice as fine
    was = s.settings["method"]
    s.configure(method="spherical", bandwidth=96)
    t0 = time.perf_counter()
    high = s.tune()
    took96 = time.perf_counter() - t0
    check("the higher the bandwidth, the fewer patterns a trial indexes", was == "hybrid" and int(said[2]) == 54 * 75 and int(high["summary"].split()[2]) == 13 * 75,
          f"{said[2]} patterns by the hybrid search, {high['summary'].split()[2]} by the spherical correlation at bandwidth 96 ({took96:.1f} s, its tables and masters built on the way)")
    s.configure(method=was, bandwidth=64, **high["before"])

    # two sweeps: bandwidth 32 for what it can index, 64 for the rest
    s.configure(sweeps=2, sweep_bandwidth=32)
    t0 = time.perf_counter()
    r2 = s.index()
    dt2 = time.perf_counter() - t0
    dis2 = np.degrees(s.disorientation(r2["quaternions"].reshape(-1, 4), q_ref))
    first = float((r2["sweep"] == 0).mean())
    check("two sweeps index the nickel scan as one pass does", np.median(dis2) < 0.6 and (dis2 < 3).mean() > 0.965 and first > 0.8 and (r2["sweep"] >= 0).mean() > 0.98,
          f"median {np.median(dis2):.3f}°, within 3°: {100 * (dis2 < 3).mean():.1f} %, {100 * first:.1f} % accepted at bandwidth 32, {4125 / dt2:.0f} patterns/s")
    s.configure(sweeps=1)

    # the master filtered as the patterns are: CLAHE and the band pass keep the scan indexable
    s.configure(clahe=True, bandpass=True)
    rf = s.index()
    disf = np.degrees(s.disorientation(rf["quaternions"].reshape(-1, 4), q_ref))
    check("CLAHE and the band pass act on the master too", (disf < 3).mean() > 0.97 and rf["ncc"].mean() > r["ncc"].mean(), f"within 3°: {100 * (disf < 3).mean():.1f} %, mean NCC {rf['ncc'].mean():.3f} (it was {r['ncc'].mean():.3f} without them)")
    s.configure(clahe=False, bandpass=False)
    r = s.index()
    out = Path(tempfile.mkdtemp(prefix="zebsdsolve-"))
    s.export(out / "nickel.ang")
    s.export(out / "nickel.ctf")
    ang = [l for l in (out / "nickel.ang").read_text().splitlines() if not l.startswith("#")]
    ctf = (out / "nickel.ctf").read_text().splitlines()
    check("the results export as .ang and .ctf", len(ang) == 4125 and len(ang[0].split()) == 10 and ctf[0] == "Channel Text File" and len(ctf) == 4125 + 15, f"{len(ang)} and {len(ctf)} lines")

    # the noise's weights, the matched filter for bands that are a modulation of the background:
    # the nickel scan made dimmer (read noise of 6 levels added to its patterns as stored, a fast
    # camera's) is accepted more when weighed; the weights lean toward the bright pixels; the same
    # under CLAHE, which they take more of too (weighed about each pattern's weighted mean)
    g = s.geometry
    dim = np.stack([s.pattern(c, processed=False) for c in range(4125)])
    dim = (dim + np.random.default_rng(6).normal(0, 6, dim.shape)).astype(np.float32)
    w = ze.Solver()
    w.add_phase(NI)
    w.set_patterns(dim.reshape(55, 75, 60, 60))
    w.set_geometry(pc=g["pc"], sample_tilt_deg=g["sample_tilt_deg"], detector_tilt_deg=g["detector_tilt_deg"], px_um=0)
    accepted = {}
    for on in (False, True):
        w.configure(noise_weights=on)
        accepted[on] = float((w.index()["z"] >= 15).mean())
    wmap = w.pattern(0, "weights")
    lit = wmap[wmap > 0]
    w.configure(clahe=True)
    same_under_clahe = bool(np.array_equal(w.pattern(0, "weights"), wmap))
    for on in (False, True):
        w.configure(noise_weights=on)
        accepted[("clahe", on)] = float((w.index()["z"] >= 15).mean())
    nzw = w.noise()
    w.close()
    check("the noise's weights take more of a dim scan", accepted[True] > accepted[False] + 0.05 and lit.max() > 1.2 and lit.min() < 0.6 and same_under_clahe and accepted[("clahe", True)] > accepted[("clahe", False)] + 0.03,
          f"read noise added: {nzw['a']:.4f} × mean + {nzw['b']:.1f}; accepted {100 * accepted[False]:.1f} % unweighted, {100 * accepted[True]:.1f} % weighed (weights {lit.min():.2f} … {lit.max():.2f}); under CLAHE {100 * accepted[('clahe', False)]:.1f} % and {100 * accepted[('clahe', True)]:.1f} %")

    # the dictionary's components against the spherical correlation on the nickel scan with read
    # noise of 14 levels added (CLAHE on): as many components as hold the dictionary, its entries
    # anti-aliased, find what the correlation finds, as does the hybrid search; 256 components, or
    # entries at their orientations alone, lose matches to the noise
    noisy = np.stack([s.pattern(c, processed=False) for c in range(4125)])
    noisy = (noisy + np.random.default_rng(14).normal(0, 14, noisy.shape)).astype(np.float32)
    w = ze.Solver()
    w.add_phase(NI)
    w.set_patterns(noisy.reshape(55, 75, 60, 60))
    w.set_geometry(pc=g["pc"], sample_tilt_deg=g["sample_tilt_deg"], detector_tilt_deg=g["detector_tilt_deg"], px_um=0)
    w.configure(clahe=True)
    within = {}
    for label, cfg in [("spherical", dict(method="spherical")), ("pca", dict(method="pca")), ("hybrid", dict(method="hybrid")), ("256", dict(method="pca", pca_components=256)), ("point", dict(method="pca", pca_components=0, dict_antialias=False))]:
        w.configure(**cfg)
        dn = np.degrees(w.disorientation(w.index()["quaternions"].reshape(-1, 4), q_ref))
        within[label] = float((dn < 1).mean())
    w.close()
    check("the dictionary's components find under noise what the correlation finds", within["pca"] > within["spherical"] - 0.02 and within["hybrid"] > within["spherical"] - 0.02 and within["256"] < within["pca"] - 0.2 and within["point"] < within["pca"] - 0.01,
          "within 1° of kikuchipy's: " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in within.items()))

    # a region of interest, then the fits from a wrong pattern centre
    s.configure(roi_x=10, roi_y=5, roi_w=20, roi_h=8)
    s.index()
    check("a region of interest indexes only itself", int((s.results()["phase"] >= 0).sum()) == 4125)  # earlier results stay
    s.configure(roi_x=0, roi_y=0, roi_w=0, roi_h=0)
    s.set_geometry(pc=(0.50, 0.30, 0.55))
    p = s.fit_geometry()
    e = np.abs(np.array(p["pc"]) - pc_file)
    check("the fits recover the nickel scan's pattern centre", e.max() < 0.004,
          f"vote {np.round(p['start_pc'], 4)}, plane {np.round(p['pc'], 5)}, {np.round(e, 5)} from kikuchipy's, mean NCC {p['ncc']:.4f}")
    # the automatic fit checks the simpler models as well and takes the simplest the map
    # supports: over the whole map the plane; on a strip six columns wide, which says nothing
    # across its columns, a tilt line (PCx the same everywhere, PCy and PCz along the rows)
    s.configure(roi_x=34, roi_y=0, roi_w=6, roi_h=55, plane_kind="projective")
    s.set_geometry(pc=pc_file)
    t = s.fit_geometry()
    P = np.array(s.geometry["plane"], dtype=np.float64).reshape(-1)
    s.configure(roi_x=0, roi_y=0, roi_w=0, roi_h=0, plane_kind="affine")
    e_line = np.abs(np.array(t["pc"]) - pc_file).max()
    check("the automatic fit takes the simplest model the map supports: the plane, or on a narrow strip a tilt line",
          p["model"] == "affine" and set(p["models"]) == {"centre", "line", "affine"} and t["model"] == "line" and t["kind"] == s.geometry["plane_kind"] == "affine"
          and np.allclose(P[[0, 1, 3, 6]], 0) and not np.allclose(P[[4, 7]], 0) and e_line < 0.004,
          "whole map: " + ", ".join(f"{m} ×{v['cv'] / min(x['cv'] for x in p['models'].values()):.2f}" for m, v in p["models"].items())
          + "; strip: " + ", ".join(f"{m} ×{v['cv'] / min(x['cv'] for x in t['models'].values()):.2f}" for m, v in t["models"].items()) + f"; its centre {e_line:.4f} from kikuchipy's")
    ev = s.events()
    check("events are queued for the caller", any(x["kind"] == "pc" for x in ev) and any(x["kind"] == "progress" and x["stage"] == "plane" for x in ev))

    # a projective plane through the source points of a 3 × 3 patch, which hardly move: they do
    # not tell its slopes, which stay near zero, and the source at the map's middle near the
    # affine plane's (it was 10⁵ away)
    mid = {}
    for kind in ("affine", "projective"):
        s.set_geometry(pc=pc_file, plane_kind="none")
        s.configure(roi_x=32, roi_y=20, roi_w=3, roi_h=3, plane_method="points", plane_kind=kind, plane_stride=1)
        mid[kind] = np.array(s.fit_plane()["pc"])
    w = np.array(s.geometry["plane"])[3]
    spread = max(abs(w @ (c, r, 1) / (w @ (37, 27, 1)) - 1) for c in (0, 74) for r in (0, 54))
    gap = np.abs(mid["projective"] - mid["affine"]).max()
    check("a projective plane through points that hardly move keeps its slopes near zero", spread < 0.02 and gap < 0.003,
          f"the denominator {spread:.4f} from the middle at the corners; the middle's source {gap:.5f} from the affine plane's")
    # the joint fit holds them as well: its denominator moved half its value on the 3 × 3 patch,
    # and on a 12 × 12 one went through zero inside the map (there the points' fit moves it 0.06)
    spread, gap = {}, {}
    for patch in ((32, 20, 3), (30, 20, 12)):
        mid = {}
        for kind in ("affine", "projective"):
            s.set_geometry(pc=pc_file, plane_kind="none")
            s.configure(roi_x=patch[0], roi_y=patch[1], roi_w=patch[2], roi_h=patch[2], plane_method="joint", plane_kind=kind, plane_stride=1)
            mid[kind] = np.array(s.fit_plane()["pc"])
        w = np.array(s.geometry["plane"])[3]
        spread[patch[2]] = max(abs(w @ (c, r, 1) / (w @ (37, 27, 1)) - 1) for c in (0, 74) for r in (0, 54))
        gap[patch[2]] = np.abs(mid["projective"] - mid["affine"]).max()
    check("the joint fit keeps a projective plane's slopes near zero too", spread[3] < 0.02 and spread[12] < 0.2 and max(gap.values()) < 0.003,
          "; ".join(f"{k} × {k}: the denominator {spread[k]:.4f} from the middle at the corners, the middle's source {gap[k]:.5f} from the affine plane's" for k in spread))

    # the joint projective fit from one pattern centre for every cell (no steps, no plane): the
    # starting sources do not tell the projective row
    s.configure(roi_x=32, roi_y=20, roi_w=3, roi_h=3, plane_method="joint", plane_kind="projective", plane_stride=1, plane_iters=15)
    s.set_geometry(pc=(0.5, 0.25, 0.5), plane_kind="none", step_x_um=0, step_y_um=0)
    joint = s.fit_plane()
    check("the joint projective fit can start at a constant pattern centre",
          joint["kind"] == "projective" and np.isfinite(joint["plane"]).all() and joint["ncc"] > joint["start_ncc"])

    s.close()

    # ── a master pattern simulated from a crystal ──
    s = ze.Solver()
    # the CIF reader: operators listed in a non-standard setting (C2 written with unique axis c,
    # on the basis (c, a, b)), the group from the sites of a P1 file, and a file that contradicts
    # itself. (From operators listed on a sheared basis the reader, as ebsdsim's does, makes the
    # operators standard but leaves the cell unreduced: a valid C2 cell, not the conventional one.)
    c2 = [((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0)), ((-1, 0, 0, 0, 1, 0, 0, 0, -1), (0, 0, 0)),
          ((1, 0, 0, 0, 1, 0, 0, 0, 1), (0.5, 0.5, 0)), ((-1, 0, 0, 0, 1, 0, 0, 0, -1), (0.5, 0.5, 0))]
    P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    Pi = np.linalg.inv(P)
    xyz = lambda W, w: ",".join("".join(f"{'+-'[int(c < 0)]}{'xyz'[j]}" for j, c in enumerate(row) if c).lstrip("+") + (f"+{t % 1:.4g}" if t % 1 else "") for row, t in zip(W, w))
    cell_std = (5.1, 3.2, 6.3, 90.0, 104.0, 90.0)
    G = (lambda a, b, c, al, be, ga: np.array([[a * a, a * b * np.cos(np.radians(ga)), a * c * np.cos(np.radians(be))], [a * b * np.cos(np.radians(ga)), b * b, b * c * np.cos(np.radians(al))], [a * c * np.cos(np.radians(be)), b * c * np.cos(np.radians(al)), c * c]]))(*cell_std)
    G2 = P.T @ G @ P
    ln = np.sqrt(np.diag(G2))
    ang = lambda i, j: np.degrees(np.arccos(G2[i, j] / (ln[i] * ln[j])))
    sites = [("Al", (0.0, 0.0, 0.0)), ("O", (0.31, 0.0, 0.27)), ("O", (0.12, 0.41, 0.66))]
    cif = "data_c2_nonstandard\n" + "".join(f"_cell_length_{k} {v:.6f}\n" for k, v in zip("abc", ln)) + f"_cell_angle_alpha {ang(1, 2):.6f}\n_cell_angle_beta {ang(0, 2):.6f}\n_cell_angle_gamma {ang(0, 1):.6f}\n"
    cif += "loop_\n_space_group_symop_operation_xyz\n" + "".join(f"'{xyz(np.rint(Pi @ np.array(W).reshape(3, 3) @ P).astype(int), Pi @ np.array(w))}'\n" for W, w in c2)
    cif += "loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n" + "".join(f"{e}{i} {x:.6f} {y:.6f} {z:.6f}\n" for i, (e, p0) in enumerate(sites) for x, y, z in [(Pi @ np.array(p0)) % 1])
    c = s.set_crystal(cif.encode())
    vol = lambda cl: np.prod(cl[:3]) * np.sqrt(1 - sum(np.cos(np.radians(cl[3:])) ** 2) + 2 * np.prod(np.cos(np.radians(cl[3:]))))
    check("a CIF in a non-standard setting reads into the standard one", c["space_group"] == 5 and c["reading"]["setting"] != "standard" and abs(vol(c["cell"]) - vol(cell_std)) < 1e-6
          and [q["multiplicity"] for q in c["sites"]] == [2, 4, 4] and sorted(np.round(c["cell"][:3], 6)) == sorted(np.round(cell_std[:3], 6)),
          f"{c['reading']['symmetry_provenance']}; {c['reading']['setting']}; cell {np.round(c['cell'], 4).tolist()}")
    p1 = ("data_ni_p1\n_cell_length_a 3.524\n_cell_length_b 3.524\n_cell_length_c 3.524\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
          "_symmetry_space_group_name_H-M 'P 1'\nloop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
          "Ni1 0 0 0\nNi2 0.5 0.5 0\nNi3 0.5 0 0.5\nNi4 0 0.5 0.5\n")
    c = s.set_crystal(p1.encode())
    check("a P1 CIF's group comes from its sites", c["space_group"] == 225 and len(c["sites"]) == 1 and c["sites"][0]["multiplicity"] == 4, c["reading"]["symmetry_provenance"])
    try:
        s.set_crystal(cif.replace("data_c2_nonstandard\n", "data_c2_nonstandard\n_space_group_IT_number 2\n").encode())
        check("a CIF that contradicts itself is refused, saying why", False)
    except ze.Error as e:
        check("a CIF that contradicts itself is refused, saying why", "space group 5 but it declares IT number 2" in str(e), str(e))
    # a crystal changed in place: a cubic cell's a carries b and c with it; a site's B
    s.set_crystal({"space_group": 225, "cell": [3.5] * 3 + [90, 90, 90], "sites": [{"symbol": "Ni", "xyz": [0, 0, 0], "b_iso": 0.5}]})
    e1 = s.edit_crystal(cell=(3.524, 3.0, 3.1, 80, 90, 90), sites=[{"b_iso": 0.35}])
    try:
        s.edit_crystal(sites=[{"b_iso": -1}])
        refused = False
    except ze.Error:
        refused = True
    check("a crystal's free lattice parameters and a site's B can be changed", e1["cell"] == [3.524, 3.524, 3.524, 90, 90, 90] and abs(e1["sites"][0]["b_iso"] - 0.35) < 1e-12 and e1["free"] == [True, False, False, False, False, False] and refused,
          f"cell {e1['cell']}, B {e1['sites'][0]['b_iso']}")
    # the bundled nickel master is ebsdsim's (its rank 20, no correction): the same crystal,
    # simulated here under its settings, at the default rank (3) with the correction
    s.set_crystal({"space_group": 225, "cell": [3.47514587] * 3 + [90, 90, 90], "sites": [{"symbol": "Ni", "xyz": [0, 0, 0], "b_iso": 0.5}]})
    # (ebsdsim has no weak beams in its intensity: c2 off to compare like with like; the default, 40, sits at 0.9977 from it)
    s.configure(sim_voltage_kv=20, sim_tilt_deg=70, sim_halfw=250, sim_dmin_nm=0.05, sim_c_weak=0)
    t0 = time.perf_counter()
    sm = s.simulate_master()
    dt = time.perf_counter() - t0
    mine = s.simulated_master()
    s.add_phase(NI)
    theirs = s.master(0)
    r = float(np.corrcoef(mine.ravel(), theirs.ravel())[0, 1])
    check("a simulated master is ebsdsim's", sm["failed"] == 0 and mine.shape == (2, 501, 501) and r > 0.999,
          f"correlation {r:.5f} over both hemispheres, {sm['n_k']} directions, {sm['n_bins_run']} of {sm['n_bins']} bins (ebsdsim: 7), at most {sm['max_beams']} beams, {dt:.2f} s")
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "sim.npz"
        s.save_simulation(npz)
        s.clear_phases()
        k = s.add_simulated_phase("Ni simulated")
        s.add_phase(npz)
        same = np.array_equal(s.master(k), s.master(k + 1))
    check("a simulation saved as .npz reads back as it was", same and s.phases[k]["side"] == 501 and s.phases[k + 1]["voltage_kv"] == 20)
    # A saved master's metadata is strict JSON and holds what kikuchipy rebuilds the crystal
    # from: each site's position and B (Å²), and the CIF's name, which names the phase. A
    # flat master (no reflections inside d_min) measures no change: null, not infinity.
    def bad_constant(c):
        raise ValueError(f"{c} is not JSON")

    def saved_meta(path):
        return json.loads(bytes(np.load(path)["meta_json"].tobytes()), parse_constant=bad_constant)

    # (the app's GaN preset, written here: the test runs on its own, away from the repository)
    gan_cif = ("data_GaN\n_space_group_name_H-M_alt 'P 63 m c'\n_space_group_IT_number 186\n"
               "_cell_length_a 3.1890\n_cell_length_b 3.1890\n_cell_length_c 5.1850\n"
               "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 120\n"
               "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n"
               "Ga1 Ga 0.333333 0.666667 0.000000 1\nN1 N 0.333333 0.666667 0.377000 1\n")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "GaN.cif").write_text(gan_cif)
        xtal = s.set_crystal(Path(tmp) / "GaN.cif")
        s.configure(sim_halfw=40, sim_dmin_nm=0.05)
        s.simulate_master()
        s.save_simulation(Path(tmp) / "gan.npz")
        m = saved_meta(Path(tmp) / "gan.npz")
        sites = m["cell"]["sites"]
        sites_ok = len(sites) == len(xtal["sites"]) and all(
            np.allclose(a["fract"], b["xyz"], atol=1e-12) and abs(a["b_iso_angstrom_sq"] - b["b_iso"]) < 1e-12 and abs(a["b_iso_angstrom_sq"] - 100 * a["b_iso_nm_sq"]) < 1e-12
            for a, b in zip(sites, xtal["sites"]))
        try:
            import kikuchipy as kp
            phase = kp.load(Path(tmp) / "gan.npz").phase
            kp_ok, kp_said = phase.name == "GaN" and len(phase.structure) == 2, f"kikuchipy reads phase {phase.name!r}, {len(phase.structure)} atoms"
        except ImportError:
            kp_ok, kp_said = True, "kikuchipy (with ebsdsim) not installed: not read"
        s.set_crystal({"space_group": 225, "cell": [3.524] * 3 + [90, 90, 90], "sites": [{"symbol": "Ni", "xyz": [0, 0, 0]}]})
        s.configure(sim_dmin_nm=0.25)
        s.simulate_master()
        s.save_simulation(Path(tmp) / "flat.npz")
        flat = saved_meta(Path(tmp) / "flat.npz")
    check("a saved master's metadata is JSON and holds the crystal kikuchipy rebuilds",
          m["source"] == "GaN.cif" and m["engine"].startswith("zebsdsolve ") and sites_ok and kp_ok and flat["last_relative_change"] is None and flat["source"] is None,
          f"source {m['source']!r}, {len(sites)} sites with fract and B in Å²; {kp_said}; a flat master's change {flat['last_relative_change']}")
    s.close()
    # the real scan indexed with the simulated master, CLAHE on
    s = ze.Solver()
    s.open(SCAN)
    s.configure(clahe=True)
    s.set_crystal({"space_group": 225, "cell": [3.47514587] * 3 + [90, 90, 90], "sites": [{"symbol": "Ni", "xyz": [0, 0, 0], "b_iso": 0.5}]})
    s.configure(sim_halfw=250)
    s.simulate_master()
    s.add_simulated_phase("Ni")
    r = s.index()
    dis = np.degrees(s.disorientation(r["quaternions"].reshape(-1, 4), q_ref))
    check("the nickel scan indexes with a simulated master", np.median(dis) < 0.6 and (dis < 3).mean() > 0.97,
          f"median {np.median(dis):.3f}° from kikuchipy's, within 3°: {100 * (dis < 3).mean():.1f} %, mean NCC {r['ncc'].mean():.3f}, accepted {100 * (r['sweep'] >= 0).mean():.1f} %")
    # its exports name the crystal's cell (Å, degrees), not placeholders
    with tempfile.TemporaryDirectory() as d:
        s.export(os.path.join(d, "x.ang"))
        s.export(os.path.join(d, "x.ctf"))
        ang = open(os.path.join(d, "x.ang"), encoding="latin-1").read()
        ctf = open(os.path.join(d, "x.ctf"), encoding="latin-1").read()
    ang_cell = next((l for l in ang.splitlines() if l.startswith("# LatticeConstants")), "")
    ctf_cell = next((l for l in ctf.splitlines() if l.startswith("3.475")), "")
    check("a simulated phase exports with its lattice parameters", "3.47514587" in ang_cell and " 90.00000000" in ang_cell and "90.00000000;90.00000000;90.00000000" in ctf_cell,
          f"ANG: {ang_cell.split(None, 2)[-1].strip()}; CTF: {ctf_cell.split(chr(9))[0]} {ctf_cell.split(chr(9))[1] if chr(9) in ctf_cell else ''}")
    s.close()

    # ── a master whose axes are not the tables': monoclinic with the unique axis b ──
    # Its two-fold is about y. Reduced by the tables' 2 (about z), a pose would become another
    # orientation with another pattern; every pose kept must be reduced by the master's own
    # rotations, and so simulate the pattern it was fitted to (found by Tijmenvermeij, #3).
    s = ze.Solver()
    s.configure(master_smooth=0, static_background="none", dynamic_background="none", mask=False, clahe=False, bandwidth=32, refine_iters=8,
                sim_halfw=32, sim_dmin_nm=0.12, sim_bin_kev=5, sim_c_weak=0,
                toy_seed=17, toy_rows=3, toy_cols=4, toy_height=40, toy_width=40, toy_grains=12, toy_counts=0, toy_contrast=1, batch=12, sweeps=1)
    s.set_crystal({"space_group": 10, "cell": [3.5, 4.5, 5.5, 90, 105, 90],
                   "sites": [{"symbol": "Al", "xyz": [0.17, 0.23, 0.31], "b_iso": 0.5}, {"symbol": "Cu", "xyz": [0.29, 0.11, 0.43], "b_iso": 0.5}]})
    s.simulate_master()
    s.add_simulated_phase("C2/m unique b")
    s.set_geometry(pc=(0.45, 0.3, 0.6), px_um=0)
    s.synthesize()

    def qmul(a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
        w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
        return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)

    def same_pattern(a, b):
        """The least correlation, cell by cell, of two stacks of patterns."""
        return min(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]) for x, y in zip(a, b))

    def pose_apart(a, b):
        """Degrees between rotations, sign aside, no symmetry allowed (from the vector part of
        a b⁻¹: an arc cosine near 1 loses half the digits of an f32 quaternion)."""
        b = np.asarray(b, np.float64) * np.array([1, -1, -1, -1.0])
        m = qmul(a, b)
        return np.degrees(2 * np.arctan2(np.linalg.norm(m[..., 1:], axis=-1), np.abs(m[..., 0])))

    raw = s.index_cells(np.arange(12))["quaternions"][0]
    r = s.index()
    q = r["quaternions"].reshape(-1, 4).astype(np.float64)
    half_y, half_z = np.array([0, 0, 1, 0.0]), np.array([0, 0, 0, 1.0])
    kept = same_pattern(s.simulate(q), s.simulate(raw))
    by_y = same_pattern(s.simulate(qmul(half_y, q)), s.simulate(q))
    by_z = max(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for a, b in zip(s.simulate(qmul(half_z, q)), s.simulate(q)))
    moved = pose_apart(q, raw)
    check("a master with its unique axis b keeps the pose it was fitted with, reduced about b",
          (r["phase"] == 0).all() and kept > 0.999 and by_y > 0.99 and by_z < 0.9
          and all(m < 0.05 or abs(m - 180) < 0.05 or pose_apart(q[i], qmul(half_y, raw[i])) < 0.05 for i, m in enumerate(moved)),
          f"stored and fitted poses simulate patterns correlating at least {kept:.4f}; a 180° rotation about b leaves them {by_y:.4f}, about c {by_z:.2f} at most; "
          f"{int((pose_apart(q, raw) > 1).sum())} of 12 stored as their equivalent about b")
    qz, _ = s.reduce(q)
    d_sym = np.degrees(s.disorientation(qmul(half_y, q), q))
    d_c = np.degrees(s.disorientation(qmul(half_z, q), q))
    check("its explicit reduction and disorientation are about b too",
          pose_apart(qz, q).max() < 1e-3 and d_sym.max() < 1e-3 and d_c.min() > 1,
          f"reduced as stored (to {pose_apart(qz, q).max():.1e}°); a 180° rotation about b is {d_sym.max():.1e}° away, about c {d_c.min():.0f}°")
    # the export's Bunge angles are those of the stored poses (the engine's convention, here in NumPy)
    with tempfile.TemporaryDirectory() as d:
        s.export(os.path.join(d, "x.ang"))
        rows_ang = np.loadtxt(os.path.join(d, "x.ang"), comments="#", usecols=(0, 1, 2), ndmin=2)
    p1, P, p2 = rows_ang.T
    sig, dlt = 0.5 * (p1 + p2), 0.5 * (p1 - p2)
    q_ang = np.stack([np.cos(P / 2) * np.cos(sig), -np.sin(P / 2) * np.cos(dlt), -np.sin(P / 2) * np.sin(dlt), -np.cos(P / 2) * np.sin(sig)], -1)
    check("its ANG export writes the stored poses", rows_ang.shape == (12, 3) and pose_apart(q_ang, q).max() < 1e-3,
          f"{rows_ang.shape[0]} rows, {pose_apart(q_ang, q).max():.1e}° from the stored poses")
    # the pattern-centre vote and the plane fit keep poses that simulate their patterns
    s.configure(fit_grid=4, fit_bandwidth=32, pc_steps=1, pc_steps_z=1, pc_levels=1, refine=False)
    s.fit_pc()
    cells, phases, qf, _ = s.fit_patterns()
    vote = same_pattern(s.simulate(qf, cells=cells), s.simulate(s.index_cells(cells, method="spherical", bandwidth=32)["quaternions"][0], cells=cells))
    s.configure(plane_stride=1, plane_iters=3, accept_z=0, accept_step_deg=180, refine=True)
    s.fit_plane()
    cells, phases, qp, _ = s.fit_patterns()
    plane = same_pattern(s.simulate(qp, cells=cells), [s.pattern(int(c), processed=False) for c in cells])
    check("its fits keep poses that simulate their patterns", (phases == 0).all() and vote > 0.999 and plane > 0.99,
          f"the vote's poses against the search's: at least {vote:.4f}; the plane fit's against the patterns: at least {plane:.4f}")
    s.close()

    # a region of interest belongs to its scan: the next one opens on the whole map
    with ze.Solver() as s2:
        s2.configure(roi_x=3, roi_y=2, roi_w=5, roi_h=4)
        s2.open(SCAN)
        roi = [s2.settings[k] for k in ("roi_x", "roi_y", "roi_w", "roi_h")]
    check("a scan opens on the whole map", roi == [0, 0, 0, 0], f"region after opening: {roi}")

    # ── the plain functions ──
    res = ze.index(SCAN, [NI], roi_x=0, roi_y=0, roi_w=30, roi_h=10, batch=128)
    check("ze.index returns a Result", res.quaternions.shape == (55, 75, 4) and int((res.phase >= 0).sum()) == 300 and res.z.shape == (55, 75) and res.phases[0]["name"] == "Ni_master_20kV")
    pats3 = ze.load_patterns(SCAN, cells=[0, 1, 2])
    check("ze.load_patterns reads patterns", pats3.shape == (3, 60, 60))

    print(f"api {'OK' if not failures else 'FAILED: ' + ', '.join(failures)}  ({time.perf_counter() - t_all:.1f} s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
