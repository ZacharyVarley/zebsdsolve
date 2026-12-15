"""zebsdsolve: EBSD pattern-centre fitting and indexing on the GPU (Zig + WGSL over WebGPU).

The plain functions in :mod:`zebsdsolve.api` (re-exported here) cover the common workflow::

    import zebsdsolve as ze

    result = ze.index("scan.h5", ["Ni.npz"], fit="geometry", bandwidth=64)
    result.quaternions, result.ncc, result.phase       # per map cell
    result.geometry["pc"], result.geometry["rot"]      # the fitted pattern centre and detector rotation

`Solver` is the engine itself, for when the steps are driven one at a time (as the web app does):
open a scan, add phases, look at patterns, fit the pattern centre, fit the plane of source points,
index.

Conventions: quaternions are (w, x, y, z) and map sample directions to crystal directions;
Bunge angles are radians. The geometry is one pose of the detector and, for each pattern, the
point of the sample the beam stood on: by the scan's steps from the map's centre, or, once a
plane of source points is fitted (`fit_plane`), where that plane says. The pattern centre (Bruker
convention: x from the left and y from the top in fractions of the pattern's width and height, z
in fractions of its height) is the source's place at the map's centre. Map cells are numbered
row-major.
"""
import ctypes
import json
import os

import numpy as np

from . import _native as _n

__version__ = "0.2.9"

_lib = None
_wgpu = None

LAUE = {1: "-1", 2: "2/m", 3: "mmm", 4: "4/m", 5: "4/mmm", 6: "-3", 7: "-3m", 8: "6/m", 9: "6/mmm", 10: "m-3", 11: "m-3m"}
# What the geometry's plane of source points is (`fit_plane`).
PLANE_KINDS = ("none", "affine", "projective")
PLANE_MODELS = ("centre", "line", "affine", "projective")
METHODS = ("spherical", "dictionary", "pca", "hybrid")
MAPS = {"ipf_x": 0, "ipf_y": 1, "ipf_z": 2, "ncc": 3, "nmi": 4, "phase": 5, "z": 6, "sweep": 7}


class Error(RuntimeError):
    """An engine call failed; the message says which and why."""


def _load():
    global _lib, _wgpu
    if _lib is None:
        _lib, _wgpu = _n.load()
        if _lib.ze_version().decode() != __version__:
            raise Error(f"library version {_lib.ze_version().decode()} does not match the package's {__version__}")
    return _lib


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def _ptr(a, t):
    return a.ctypes.data_as(t)


class Solver:
    """One engine on one GPU device. Close it (or use it as a context manager) to free the device."""

    def __init__(self):
        lib = _load()
        self._lib = lib
        self._e = lib.ze_create(_wgpu.encode())
        if not self._e:
            buf = ctypes.create_string_buffer(512)
            n = lib.ze_create_error(buf, 512)
            raise Error(buf.raw[:n].decode() or "engine creation failed")

    def close(self):
        if getattr(self, "_e", None):
            self._lib.ze_destroy(self._e)
            self._e = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ── plumbing ──

    def _error(self):
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.ze_error(self._e, buf, 1024)
        return buf.raw[:n].decode(errors="replace")

    def _check(self, rc, what):
        err = self._error()
        if rc < 0 or err:
            raise Error(f"{what}: {err or rc}")
        return rc

    @property
    def adapter(self):
        """The GPU adapter's description."""
        buf = ctypes.create_string_buffer(256)
        n = self._lib.ze_adapter(self._e, buf, 256)
        return buf.raw[:n].decode(errors="replace")

    def events(self):
        """Progress events queued since the last call, as a list of dicts."""
        out = []
        buf = ctypes.create_string_buffer(1 << 16)
        while True:
            n = self._lib.ze_events(self._e, buf, len(buf))
            if n == 0:
                break
            out += [json.loads(line) for line in buf.raw[:n].decode(errors="replace").splitlines() if line]
        return out

    def cancel(self):
        """Ask a running fit or indexing to stop at its next step."""
        self._lib.ze_cancel(self._e)

    # ── settings and geometry ──

    def configure(self, **settings):
        """Set options by name (src/settings.zig lists them all, with what they mean)."""
        if settings:
            j = json.dumps(settings).encode()
            self._check(self._lib.ze_configure(self._e, j, len(j)), "configure")
        return self

    @property
    def settings(self):
        """Every option's current value."""
        cap = 8192
        buf = ctypes.create_string_buffer(cap)
        n = self._lib.ze_settings(self._e, buf, cap)
        if n > cap:
            buf = ctypes.create_string_buffer(n)
            n = self._lib.ze_settings(self._e, buf, n)
        return json.loads(buf.raw[:n].decode())

    @property
    def geometry(self):
        """The detector geometry: a dict with pc (3), sample_tilt_deg, detector_tilt_deg, rot (3,
        rotation vector, radians, in the detector's own axes: azimuthal about its row direction,
        tilt about its column direction, twist about its normal), px_um, step_x_um, step_y_um.

        px_um is the size of one stored pattern pixel on the detector: the scan file's, or one
        set by hand, or (when neither says) the detector's width, the setting
        `detector_width_mm`, over the pattern's pixels across. With the scan's steps it says
        how far the beam moved between patterns, in pixels.

        plane_kind ("none", "affine", "projective") and plane (4 rows of 3): where the beam stood for
        each map cell once `fit_plane` has run. ``np.array(plane) @ (column, row, 1)`` is
        ``w * (PCx, PCy, PCz, 1)``, the source's place for that cell in pattern-centre
        coordinates (the matrix of Winkelmann et al. 2020 and of kikuchipy's `fit_pc`). With a
        plane, `pc` is the plane at the map's middle and the steps and the pixel size say
        nothing of where the beam stood."""
        g = _n.Geometry()
        self._lib.ze_get_geometry(self._e, ctypes.byref(g))
        return {
            "pc": list(g.pc), "sample_tilt_deg": g.sample_tilt_deg, "detector_tilt_deg": g.detector_tilt_deg,
            "rot": list(g.rot), "px_um": g.px_um, "step_x_um": g.step_x_um, "step_y_um": g.step_y_um,
            "plane_kind": PLANE_KINDS[g.plane_kind], "plane": [list(g.plane[3 * k:3 * k + 3]) for k in range(4)],
        }

    def _geometry_with(self, fields):
        """The geometry in use with the given fields changed, as the native struct."""
        g = _n.Geometry()
        self._lib.ze_get_geometry(self._e, ctypes.byref(g))
        for k, v in fields.items():
            if k in ("pc", "rot"):
                setattr(g, k, (ctypes.c_double * 3)(*[float(x) for x in v]))
            elif k == "plane":
                setattr(g, k, (ctypes.c_double * 12)(*[float(x) for x in np.asarray(v, dtype=np.float64).reshape(12)]))
            elif k == "plane_kind":
                g.plane_kind = PLANE_KINDS.index(v) if isinstance(v, str) else int(v)
            elif hasattr(g, k):
                setattr(g, k, float(v))
            else:
                raise Error(f"geometry has no field {k!r}")
        return g

    def set_geometry(self, **fields):
        """Set any of the geometry's fields, e.g. ``set_geometry(pc=(0.5, 0.2, 0.5), px_um=70)``.
        ``px_um=0`` puts the pixel size back to the scan's own, or the one its detector's width gives."""
        g = self._geometry_with(fields)
        self._lib.ze_set_geometry(self._e, ctypes.byref(g))
        return self

    def cell_under(self, cell, bandwidth=None, full=False, **fields):
        """Index one map cell and simulate it under another geometry than the one in use, which
        stays as it is: the fields given change it as for `set_geometry`, e.g.
        ``cell_under(c, pc=file_pc)`` to set two pattern centres side by side. The spherical
        correlation at `bandwidth` (the pattern-centre fit's, `fit_bandwidth`, unless given), then
        the refinement. Returns the best phase's {phase, quaternion, ncc, nmi, simulation}."""
        g = self._geometry_with(fields)
        n_ph = self._lib.ze_phase_count(self._e)
        recs = np.empty(n_ph * 8, np.float32)
        h, w = self.shape(full)
        sim = np.empty(h * w, np.float32)
        bw = int(bandwidth or self.settings["fit_bandwidth"])
        p = self._check(self._lib.ze_cell_under(self._e, int(cell), ctypes.byref(g), bw, 1 if full else 0, _ptr(recs, _n.f32p), recs.size, _ptr(sim, _n.f32p), sim.size), "cell_under")
        r = recs.reshape(n_ph, 8)[p]
        return {"phase": int(p), "quaternion": r[:4].copy(), "ncc": float(r[4]), "nmi": float(r[5]), "simulation": sim.reshape(h, w)}

    # ── scan ──

    def open(self, *paths):
        """Open a scan file, and any side files it needs after it. NORDIF's Pattern.dat needs its
        Setting.txt, which is picked up from beside it when not given; an EDAX .up1 / .up2 can take
        its scan's .ang (the map's shape, the steps, image quality and the pattern centre). The
        region of interest goes back to the whole map. A file that stores processed and
        unprocessed patterns side by side (an Oxford acquisition can) is read as the setting
        `stored_patterns` says; `scan["pattern_kinds"]` names the kinds it stores."""
        paths = [str(p) for p in paths]
        if len(paths) == 1 and paths[0].lower().endswith(".dat"):
            side = os.path.join(os.path.dirname(paths[0]), "Setting.txt")
            if os.path.isfile(side):
                paths.append(side)
        joined = "\n".join(paths).encode()
        self._check(self._lib.ze_open_scan(self._e, joined, len(joined)), "open")
        self._opened = [os.path.abspath(p) for p in paths]
        return self

    def synthesize(self, **settings):
        """Make a toy scan from the phases loaded, in place of any scan open, and return its
        answer: a dict with quaternions (rows, cols, 4), phase (rows, cols; −1: a blank cell),
        grain (rows, cols) and geometry (the geometry it was simulated under, which is its true
        one: set it before this call, and move it afterwards to give a fit something to find).

        Keywords are settings. The microstructure, from `toy_seed`: `toy_rows` × `toy_cols`
        cells cut into `toy_grains` grains (1: a single crystal), each with a random orientation
        and phase; `toy_spread_deg` rotates every cell a little within its grain; `toy_blank` is
        the share of cells holding no crystal. The detector: patterns of `toy_height` ×
        `toy_width` pixels, `toy_contrast` of whose intensity is the simulation and the rest a
        background (flat, or a hump of `toy_background_sigma` × the width); `toy_spot`, the
        beam's spot (a disc of that diameter in cells: a cell near a boundary records every grain
        it covers, by its share); `toy_brightness_spread`, a brightness per cell. The counting: a
        Poisson draw per pixel at a mean of `toy_counts` electrons (0: none). The camera: the
        light spread by a Gaussian of `toy_psf` pixels, then `toy_bias` + `toy_gain` × light + a
        row offset of `toy_row_noise` (fresh for every row of every pattern) + read noise of
        `toy_read_noise`, rounded and clipped to `toy_bits` when set (stored as uint8 or uint16).
        All of the noise comes from `toy_noise_seed` (0: from `toy_seed`), so one microstructure
        can be recorded many times."""
        if settings:
            self.configure(**settings)
        st = self.settings
        rows, cols = st["toy_rows"], st["toy_cols"]
        n = rows * cols
        q = np.empty(4 * n, np.float32)
        ph = np.empty(n, np.int32)
        gr = np.empty(n, np.int32)
        geometry = self.geometry
        i32p = ctypes.POINTER(ctypes.c_int32)
        self._check(self._lib.ze_synthesize(self._e, _ptr(q, _n.f32p), ph.ctypes.data_as(i32p), gr.ctypes.data_as(i32p), n), "synthesize")
        return {"quaternions": q.reshape(rows, cols, 4), "phase": ph.reshape(rows, cols), "grain": gr.reshape(rows, cols), "geometry": geometry}

    def set_patterns(self, patterns):
        """Take patterns from an array: (rows, cols, h, w) or (n, h, w), uint8, uint16 or float32."""
        a = np.asarray(patterns)
        if a.ndim == 3:
            a = a[None]
        if a.ndim != 4:
            raise Error("patterns must be (rows, cols, h, w) or (n, h, w)")
        if a.dtype == np.uint8:
            pixel = 0
        elif a.dtype == np.uint16:
            pixel = 1
        else:
            a = a.astype(np.float32)
            pixel = 2
        a = np.ascontiguousarray(a)
        rows, cols, h, w = a.shape
        self._check(self._lib.ze_set_patterns(self._e, a.ctypes.data, a.nbytes, pixel, rows, cols, h, w), "set_patterns")
        return self

    @property
    def scan(self):
        """What the scan is: map and pattern shape, pixel type, format, what metadata it carries."""
        s = _n.ScanInfo()
        self._lib.ze_scan_info(self._e, ctypes.byref(s))
        buf = ctypes.create_string_buffer(64)
        n = self._lib.ze_scan_format(self._e, buf, 64)
        fmt = buf.raw[:n].decode()
        return {
            "rows": s.rows, "cols": s.cols, "pattern_shape": (s.pat_h, s.pat_w), "dtype": ["uint8", "uint16", "float32"][s.pixel],
            "format": fmt, "has_background": bool(s.has_background), "has_pc": bool(s.has_pc), "has_px": bool(s.has_px),
            "voltage_kv": s.voltage_kv or None, "bytes": int(s.bytes),
            "pattern_kinds": tuple(k for b, k in ((1, "processed"), (2, "unprocessed")) if s.pattern_kinds & b),
            "unprocessed": bool(s.pattern_kinds & 4),
        }

    def shape(self, full=False):
        """(height, width) of a pattern: reduced by the `binning` setting, or (`full`) as stored."""
        out = (ctypes.c_uint32 * 2)()
        self._check(self._lib.ze_pattern_shape(self._e, int(full), out), "pattern_shape")
        return int(out[0]), int(out[1])

    @property
    def pattern_shape(self):
        """(height, width) of a pattern as the search sees it: reduced by the `binning` setting."""
        return self.shape()

    def pattern(self, cell, processed=True, full=False):
        """One pattern as float32 (h, w), at the reduced size (the `binning` setting) or (`full`)
        the stored one. `processed`: True, as it is indexed (averaged with its neighbours when
        `nlpar` is on, then filtered); False, as it is stored; "averaged", averaged with its
        neighbours and not filtered (in stored levels: with `anscombe` on, by the transform's exact
        unbiased inverse); "background", not the cell's pattern but the static background
        subtracted from every pattern (an error when `static_background` subtracts none);
        "noise", not a pattern but each detector pixel's noise against the line the last
        `fit_noise` measured (1: as the line says; 0: not measured); "weights", not a pattern but
        each pixel's weight from the noise (`noise_weights`; 1 everywhere when there are none)."""
        h, w = self.shape(full)
        out = np.empty(h * w, np.float32)
        stage = {"averaged": 2, "background": 3, "noise": 4, "weights": 5}.get(processed, None) if isinstance(processed, str) else None
        if stage is None:
            stage = int(bool(processed))
        self._check(self._lib.ze_pattern(self._e, int(cell), stage, int(full), _ptr(out, _n.f32p), out.size), "pattern")
        return out.reshape(h, w)

    def nlpar_view(self):
        """What averaging with its neighbours (`nlpar`) did to the pattern `pattern` last
        returned: a dict with its `noise` as stored (standard deviation a pixel), the share of
        that noise the average keeps (`left`), the share of the average that is the pattern
        itself (`own`), and `shares`, the average's shares of the stored patterns around it
        (side × side, the pattern itself in the middle, NaN outside the map). None when the
        pattern was not averaged."""
        out = np.empty(3, np.float32)
        side = self._lib.ze_nlpar_view(self._e, _ptr(out, _n.f32p), None, 0)
        if side == 0:
            return None
        shares = np.empty(side * side, np.float32)
        self._lib.ze_nlpar_view(self._e, _ptr(out, _n.f32p), _ptr(shares, _n.f32p), shares.size)
        return {"noise": float(out[0]), "left": float(out[1]), "own": float(out[2]), "shares": shares.reshape(side, side)}

    def lattice(self, n):
        """About `n` map cells on a lattice over the whole map (every cell when it has no more):
        the cells the static background is averaged over, and a quick preview's."""
        count = self._check(self._lib.ze_lattice(self._e, int(n), None, 0), "lattice")
        out = np.empty(count, np.uint64)
        self._check(self._lib.ze_lattice(self._e, int(n), _ptr(out, _n.u64p), count), "lattice")
        return out

    @property
    def pixel_angle(self):
        """Angular width of one stored detector pixel as the master filters take it, degrees:
        the `pixel_angle_deg` setting, or the pixel at the pattern centre when that is 0."""
        return float(self._lib.ze_pixel_angle(self._e))

    def smoothing(self):
        """How the first phase's master is smoothed against aliasing, for the patterns as
        refinement compares them (settings `master_antialias`, `master_smooth`): a dict of
        k_near, k_far, the master pixels across a detector pixel's footprint nearest the
        pattern centre and farthest from it; sigma_near, sigma_far, the Gaussian's sigma each
        reads there (master pixels: the k × k box's spread less a master pixel's own, with the
        extra smoothing); levels, how many smoothings a factor √2 apart the master is kept at
        (each pixel reads the nearest); side, the master's. None without a scan or a phase."""
        r = _n.Smoothing()
        if self._check(self._lib.ze_smoothing(self._e, ctypes.byref(r)), "smoothing") == 1:
            return None
        return {"k_near": r.k_near, "k_far": r.k_far, "sigma_near": r.sigma_near, "sigma_far": r.sigma_far,
                "levels": r.levels, "side": r.side, "steps": (r.lo, r.hi, r.stride)}

    def pattern_stats(self, cells=None):
        """(mean, standard deviation) of the stored patterns of the given map cells (all of them
        by default, shaped (rows, cols)): maps of either show the microstructure before indexing."""
        s = self.scan
        whole = cells is None
        c = np.arange(s["rows"] * s["cols"], dtype=np.uint64) if whole else np.ascontiguousarray(cells, dtype=np.uint64).reshape(-1)
        out = np.empty(2 * len(c), np.float32)
        step = 4096
        for i in range(0, len(c), step):
            part = np.ascontiguousarray(c[i:i + step])
            o = out[2 * i:2 * (i + len(part))]
            self._check(self._lib.ze_pattern_stats(self._e, _ptr(part, _n.u64p), len(part), _ptr(o, _n.f32p), o.size), "pattern_stats")
        mean, std = out[0::2], out[1::2]
        return (mean.reshape(s["rows"], s["cols"]), std.reshape(s["rows"], s["cols"])) if whole else (mean, std)

    def stored_overview(self):
        """Stored acquisition quality map, or None; never computes pattern statistics."""
        n = self._check(self._lib.ze_scan_overview(self._e, None, 0), "stored_overview")
        if not n:
            return None
        values = np.empty(n, dtype=np.float32)
        self._check(self._lib.ze_scan_overview(self._e, _ptr(values, _n.f32p), n), "stored_overview")
        kind = self._lib.ze_scan_overview_kind(self._e)
        label = {1: "Band contrast", 2: "Image quality", 3: "Radon quality", 4: "Pattern quality"}[kind]
        info = self.scan
        return {"kind": kind, "label": label, "values": values.reshape(info["rows"], info["cols"])}

    # ── phases ──

    def add_phase(self, path):
        """Add a candidate phase from a master pattern (ebsdsim .npz or EMsoft .h5); returns its index."""
        p = str(path).encode()
        return self._check(self._lib.ze_add_phase(self._e, p, len(p)), "add_phase")

    def clear_phases(self):
        self._lib.ze_clear_phases(self._e)

    @property
    def phases(self):
        """The candidate phases, each a dict."""
        out = []
        for i in range(self._lib.ze_phase_count(self._e)):
            p = _n.PhaseInfo()
            self._check(self._lib.ze_phase_info(self._e, i, ctypes.byref(p)), "phase_info")
            out.append({
                "name": p.name.decode(errors="replace"), "side": p.side, "point_group": p.point_group, "space_group": p.space_group,
                "laue": LAUE.get(p.laue, "?"), "voltage_kv": p.voltage_kv,
                "n_fold": p.n_fold, "mirror": bool(p.mirror), "inversion": bool(p.inversion),
            })
        return out

    def master(self, phase=0):
        """The phase's master pattern as the search compares patterns with it (smoothed, and
        filtered as the patterns are): (2, side, side), north then south."""
        side = self.phases[phase]["side"]
        out = np.empty(2 * side * side, np.float32)
        self._check(self._lib.ze_master_image(self._e, phase, _ptr(out, _n.f32p), out.size), "master")
        return out.reshape(2, side, side)

    def simulate(self, quaternions, cells=None, phase=0, full=False):
        """Simulated patterns (n, h, w) of a phase at the given orientations, each as the map cell
        `cells[k]` would record it (the map's reference cell, its centre, by default), at the
        reduced size or (`full`) the stored one."""
        q = _f32(quaternions).reshape(-1, 4)
        n = len(q)
        if cells is None:
            s = self.scan
            cells = np.full(n, (s["rows"] // 2) * s["cols"] + s["cols"] // 2 if s["rows"] else 0)
        c = np.ascontiguousarray(cells, dtype=np.uint64).reshape(-1)
        h, w = self.shape(full)
        out = np.empty(n * h * w, np.float32)
        self._check(self._lib.ze_simulate(self._e, phase, _ptr(c, _n.u64p), _ptr(q, _n.f32p), n, int(full), _ptr(out, _n.f32p), out.size), "simulate")
        return out.reshape(n, h, w)

    # ── fits ──

    def fit_pc(self):
        """Fit the pattern centre by the voting search (settings fit_grid, pc_*). The geometry takes
        the result; returns a dict with pc, start, score, start_score, n_patterns, n_candidates, at_border."""
        r = _n.PcResult()
        self._check(self._lib.ze_fit_pc(self._e, ctypes.byref(r)), "fit_pc")
        return {
            "pc": list(r.pc), "start": list(r.start), "score": r.score, "start_score": r.start_score,
            "n_patterns": r.n_patterns, "n_candidates": r.n_candidates, "levels": r.levels, "at_border": bool(r.at_border),
        }

    @staticmethod
    def _noise_dict(r, curve):
        return {
            "a": r.a, "b": r.b, "row_sd": r.row_sd, "col_sd": r.col_sd, "row_excess": r.row_excess, "col_excess": r.col_excess,
            "corr_x": r.corr_x, "corr_y": r.corr_y, "range": (r.lo, r.hi), "quads": r.quads, "used": r.used,
            "curve": curve.reshape(-1, 3),
        }

    def fit_noise(self):
        """Measure the detector's noise from the scan: quads of patterns, three side by side along a
        map row and the middle's neighbour in the next row (settings `noise_quads`, on a lattice
        over the map), the more alike half, every stored pixel; and, once the scan is indexed
        with more than one phase, each phase's from quads of four cells indexed as it. The line
        variance = a × mean + b (stored levels) is what the generalized Anscombe transform
        (`anscombe`) works with while the settings `noise_a` and `noise_b` are 0 (the transform
        fits it on first need). Returns `noise()`."""
        r = _n.NoiseReport()
        self._check(self._lib.ze_fit_noise(self._e, ctypes.byref(r)), "fit_noise")
        return self.noise()

    def noise(self):
        """The detector's noise as last fitted (None before a fit): a dict of a, b; row_sd and
        col_sd, the offset each row (column) of a pattern shares beyond what its pixels' noise
        gives; row_excess, col_excess, how many times more the rows' (columns') means vary than
        independent pixels would make them; corr_x, corr_y, the noise's correlation with the next
        pixel along a row (column); range, the means the line was fitted over; quads, used;
        curve (bins, 3): mean, variance, pixels per bin; phases, a list of the same for each
        phase measured on its own cells (with its index, "phase"). pattern(cell, "noise")
        gives each detector pixel's noise against the scan's line."""
        r = _n.NoiseReport()
        if self._check(self._lib.ze_noise_report(self._e, ctypes.byref(r)), "noise") == 1:
            return None
        n = self._lib.ze_noise_curve(self._e, None, 0)
        curve = np.empty(n, np.float32)
        self._lib.ze_noise_curve(self._e, _ptr(curve, _n.f32p), n)
        out = self._noise_dict(r, curve)
        out["phases"] = []
        for i in range(self._lib.ze_noise_phase_count(self._e)):
            rp = _n.NoiseReport()
            c = np.empty(n, np.float32)
            p = self._lib.ze_noise_phase(self._e, i, ctypes.byref(rp), _ptr(c, _n.f32p), n)
            out["phases"].append({"phase": int(p), **self._noise_dict(rp, c)})
        return out

    def background_stats(self):
        """The static background as averaged (static_background "average"; None otherwise): a
        dict of taken, the patterns averaged (of cells, the map's); error_ratio, the average's own
        noise against one pattern's (from the noise model; 0 without one); range, its levels;
        curve (bins, 3): per bin of its levels, the mean level, the patterns' variance about the
        average there (signal and noise), and the pixels."""
        r = _n.BackgroundStats()
        curve = np.empty(96, np.float32)
        if self._check(self._lib.ze_background_stats(self._e, ctypes.byref(r), _ptr(curve, _n.f32p), curve.size), "background_stats") == 1:
            return None
        return {"taken": r.taken, "cells": r.cells, "error_ratio": r.error_ratio, "range": (r.lo, r.hi), "curve": curve[:3 * r.bins].reshape(-1, 3)}

    def pc_scores(self):
        """The last search level's votes: (scores[nz, ny, nx], pcx values, pcy values, pcz values)."""
        shape = (ctypes.c_uint32 * 3)()
        n = self._lib.ze_pc_scores(self._e, shape, None, 0, None, 0)
        nz, ny, nx = (int(v) for v in shape)
        axes = np.empty(nx + ny + nz, np.float64)
        scores = np.empty(max(n, 0), np.float32)
        self._lib.ze_pc_scores(self._e, shape, _ptr(axes, _n.f64p), axes.size, _ptr(scores, _n.f32p), scores.size)
        return scores.reshape(nz, ny, nx), axes[:nx], axes[nx:nx + ny], axes[nx + ny:]

    def pc_levels(self):
        """Every grid the last pattern-centre search scored, in order: a list of dicts with
        scores[nz, ny, nx] (the fit patterns' mean score per candidate), the candidates' x, y, z,
        the winner (ix, iy, iz: the candidate nearest the grid's choice), walked (the grid then
        moved onto a winner at its border), per fit pattern the candidate it scored highest
        under (pattern_best, rows of (ix, iy, iz)), its score there (pattern_ncc) and its score
        under every candidate (pattern_scores[n, nz, ny, nx]); and, when ballots decided
        (`pc_vote`), their density[nz, ny, nx], the choice in candidate steps (peak: x, y, z),
        and how many ballots were cast and how many lay near the choice (ballots, inliers)."""
        out = []
        for i in range(self._lib.ze_pc_level_count(self._e)):
            shape = (ctypes.c_uint32 * 3)()
            info = (ctypes.c_uint32 * 2)()
            n = self._lib.ze_pc_level(self._e, i, shape, info, None, 0, None, 0, None, None, 0)
            nz, ny, nx = (int(v) for v in shape)
            axes = np.empty(nx + ny + nz, np.float64)
            scores = np.empty(n, np.float32)
            per = np.empty(self._lib.ze_pc_level_scores(self._e, i, None, 0), np.float32)
            n_pat = per.size // n
            best = np.empty(n_pat, np.uint32)
            ncc = np.empty(n_pat, np.float32)
            self._lib.ze_pc_level(self._e, i, shape, info, _ptr(axes, _n.f64p), axes.size, _ptr(scores, _n.f32p), n, _ptr(best, _n.u32p), _ptr(ncc, _n.f32p), n_pat)

            def split(c):
                return np.stack([c % nx, (c // nx) % ny, c // (nx * ny)], -1)

            self._lib.ze_pc_level_scores(self._e, i, _ptr(per, _n.f32p), per.size)
            out.append({"scores": scores.reshape(nz, ny, nx), "x": axes[:nx], "y": axes[nx:nx + ny], "z": axes[nx + ny:],
                        "pattern_scores": per.reshape(-1, nz, ny, nx),
                        **self._pc_ballots(i, (nz, ny, nx)),
                        "winner": tuple(int(v) for v in split(np.array(int(info[0])))), "walked": bool(info[1]),
                        "pattern_best": split(best.astype(np.int64)), "pattern_ncc": ncc})
        return out

    def _pc_ballots(self, i, shape):
        info = np.empty(5, np.float64)
        n = self._lib.ze_pc_level_ballots(self._e, i, None, 0, _ptr(info, _n.f64p))
        den = np.empty(n, np.float32)
        self._lib.ze_pc_level_ballots(self._e, i, _ptr(den, _n.f32p), n, _ptr(info, _n.f64p))
        return {"density": den.reshape(shape) if n else None, "peak": tuple(float(v) for v in info[:3]), "ballots": int(info[3]), "inliers": int(info[4])}

    def fit_plane(self):
        """Fit the plane of source points: where the beam stood for every map cell, as the
        detector sees it (Winkelmann, Nolze, Cios, Tokarski and Bała, Materials 13 (2020) 2816;
        kikuchipy's `EBSDDetector.fit_pc`).

        Each fit pattern (every `plane_stride`-th cell each way, at most `plane_patterns_max`)
        is first fitted by itself: its orientation and the place of its own source against
        the detector, six unknowns a pattern, from the geometry as it stands (a source may
        move `plane_trust` pattern heights). Then the transformation of the scan's indices
        that passes through those points is fitted by least squares: `plane_kind` "affine"
        (nine numbers) or "projective" (eleven, its two slopes held near zero unless the
        points tell them). `plane_weights` "information" weighs each
        point by how sharply its own pattern tells it, which is what lets thousands of small
        patterns stand in for a few large calibration patterns; "equal" weighs them alike, as
        kikuchipy does. Points further than `plane_outlier` robust standard deviations from
        the plane are left out and the plane fitted again.

        Nothing is asked of the scan's steps, the detector's pixel size or the tilts. The
        geometry takes the plane (`geometry["plane"]`), and indexing then puts every pattern's
        source where the plane says. `plane_frame` "nominal" leaves the sample frame the
        orientations are in where it was; "follow" takes it from the plane (its normal the
        plane's, its x along the scan's rows). `fit_pc` and a pattern centre set by hand go
        back to one pattern centre and the scan's steps.

        Returns a dict: plane (4 × 3), kind, frame, pc (the source at the map's middle), start_pc
        (the pattern centre the fit began from), rot
        (the geometry's detector rotation now), n_patterns, n_used, rmsd (of the used points about the
        plane: PCx, PCy, PCz), ncc and start_ncc (the fit patterns' mean score, each at its
        own best, and before), iterations, and `said`: what the plane says of the geometry,
        each with its standard error (`*_se`, from leaving out one block of the map at a
        time): rot (the sample's frame against the nominal one: azimuthal, tilt, and the scan
        rotation; radians), sample_tilt_deg (the sample tilt that tilt makes),
        step (the beam's travel for a row and for a column, as a factor on what the steps and
        the pixel size say; 0 when either is unknown), skew (the scan's directions off a right angle, radians)."""
        r = _n.PlaneResult()
        self._check(self._lib.ze_fit_plane(self._e, ctypes.byref(r)), "fit_plane")
        return self._plane_result(r)

    def fit_geometry(self):
        """The automatic fit, from the geometry as it was given (by the scan or by
        `set_geometry`; what earlier fits left is not used, so the same scan and settings give
        the same fit): the vote for the pattern centre (`fit_pc`), then the fit patterns' own
        source points from there, and of the ways they may move over the scan the simplest the
        map supports: one centre (with the scan's steps), a tilt line (PCx the same
        everywhere, PCy and PCz along the rows) or the plane (`plane_kind`). Each is asked where
        a block of the map stands from the others; `models` gives each one's error so (`cv`,
        and `cv_se`, the standard error of its difference from the best), `model` the one taken.
        Otherwise the dict `fit_plane` returns; its start_pc is the vote's pattern centre."""
        r = _n.PlaneResult()
        self._check(self._lib.ze_fit_auto(self._e, ctypes.byref(r)), "fit_geometry")
        return self._plane_result(r)

    def _plane_result(self, r):
        g = self.geometry
        return {
            "plane": np.array(r.plane, dtype=np.float64).reshape(4, 3), "kind": PLANE_KINDS[r.kind], "frame": ("nominal", "follow")[r.frame],
            "model": PLANE_MODELS[r.model], "method": ("joint", "points")[r.method],
            "models": {m: {"cv": r.cv[i], "cv_se": r.cv_se[i]} for i, m in enumerate(PLANE_MODELS) if r.compared and r.cv[i] > 0},
            "pc": list(r.pc), "pc_se": list(r.pc_se), "start_pc": list(r.start_pc), "rot": list(r.rot),
            "n_patterns": r.n_patterns, "n_used": r.n_used, "rmsd": list(r.rmsd), "ncc": r.ncc, "start_ncc": r.start_ncc, "iterations": r.iterations,
            "said": {
                "rot": list(r.said_rot), "rot_se": list(r.said_rot_se),
                "sample_tilt_deg": g["sample_tilt_deg"] - float(np.degrees(r.said_rot[1])), "sample_tilt_se_deg": float(np.degrees(r.said_rot_se[1])),
                "step": list(r.step), "step_se": list(r.step_se), "skew": r.skew, "skew_se": r.skew_se, "blocks": r.blocks,
            },
        }

    def plane_points(self):
        """The source points the last `fit_plane` measured, a fit pattern each: a dict of
        arrays: cells, pc (n × 3: where each pattern's own fit put its source, in
        pattern-centre coordinates), fit (n × 3: where the plane has it), ncc, used (whether
        it took part in the plane's fit)."""
        n = self._lib.ze_plane_points(self._e, None, 0)
        buf = (_n.PlanePoint * max(n, 1))()
        self._lib.ze_plane_points(self._e, buf, n)
        a = np.frombuffer(buf, dtype=np.dtype([("cell", "<u8"), ("pc", "<f8", 3), ("fit", "<f8", 3), ("ncc", "<f8"), ("used", "<u4"), ("pad", "<u4")]))[:n]
        return {"cells": a["cell"].copy(), "pc": a["pc"].copy(), "fit": a["fit"].copy(), "ncc": a["ncc"].copy(), "used": a["used"].astype(bool)}

    # ── master patterns simulated (src/simulate.zig) ──

    def set_crystal(self, crystal):
        """Set the crystal to simulate a master pattern for: a CIF (its path, or its text as
        bytes), which the engine reads into its International Tables standard setting (refusing,
        with the reason, a file that disagrees with itself); or a dict already in that setting,
        {"space_group": n, "cell": (a, b, c, α, β, γ) in Å and degrees, "sites": [{"symbol":
        "Ni" or "z": 28, "xyz": (x, y, z), "occupancy": 1, "b_iso": Å²}, …], "source": a file
        name (optional)}. A CIF's file name (not its folders) is written as a saved master's
        "source", which kikuchipy names the phase after. Returns the crystal as the engine has
        it (see `crystal`)."""
        if isinstance(crystal, dict):
            text = json.dumps(crystal).encode()
            self._check(self._lib.ze_sim_set_crystal(self._e, text, len(text)), "set_crystal")
        else:
            if isinstance(crystal, (bytes, bytearray)):
                text, source = bytes(crystal), b""
            else:
                with open(crystal, "rb") as f:
                    text = f.read()
                source = os.path.basename(os.fspath(crystal)).encode()
            self._check(self._lib.ze_sim_read_cif(self._e, text, len(text), source, len(source)), "set_crystal")
        return self.crystal()

    def edit_crystal(self, cell=None, sites=None):
        """Change the crystal set: `cell`, (a, b, c, α, β, γ) in Å and degrees (what the
        crystal family ties follows the free parameters: b = a for a hexagonal crystal, and so
        on); `sites`, one dict a site in order, each with its "occupancy" and "b_iso" (Å²; the
        Debye-Waller factor), either left out to keep it. How the crystal was read is kept.
        Returns the crystal as the engine has it (see `crystal`)."""
        edit = {}
        if cell is not None:
            edit["cell"] = [float(v) for v in cell]
        if sites is not None:
            edit["sites"] = [{k: float(v) for k, v in s.items() if k in ("occupancy", "b_iso")} for s in sites]
        text = json.dumps(edit).encode()
        self._check(self._lib.ze_sim_edit_crystal(self._e, text, len(text)), "edit_crystal")
        return self.crystal()

    def crystal(self):
        """The crystal set: space_group, name (its short H-M symbol), point_group (as the
        master is folded by), centring, centrosymmetric, cell (Å, degrees) and which of its
        parameters are free (`free`, six booleans), volume_nm3, density
        (g/cm³), average_z and average_a (the energy model's inputs), sites (symbol, z, xyz in
        the asymmetric unit, occupancy, b_iso in Å², multiplicity), and reading (from a CIF:
        where the symmetry came from, the setting applied, and what the file declared; else
        None)."""
        n = self._lib.ze_sim_crystal(self._e, None, 0)
        self._check(-1 if n < 0 else 0, "crystal")
        buf = (ctypes.c_ubyte * n)()
        self._lib.ze_sim_crystal(self._e, ctypes.cast(buf, ctypes.c_void_p), n)
        return json.loads(bytes(buf))

    def simulate_master(self):
        """Simulate the crystal's master pattern under the settings sim_* (the energy model's
        bins, each direction of the fundamental sector solved on the GPU). The engine keeps it: `simulated_master`, `add_simulated_phase` and
        `save_simulation` use it. Returns a dict: n_k (directions), n_sites, n_g (reflections),
        n_bins and n_bins_run (energy bins given and solved), max_beams and max_weak (the most
        beams a direction solved, and followed as weak beams), overflow (directions with more strong
        beams than one can solve, 512, whose others were followed as weak beams), failed
        (directions whose solve failed), stopped (on sim_stop), halfw, rank, last_change."""
        r = _n.SimSummary()
        self._check(self._lib.ze_sim_run(self._e, ctypes.byref(r)), "simulate_master")
        return {k: (bool(getattr(r, k)) if k == "stopped" else getattr(r, k)) for k, _ in r._fields_}

    def simulated_master(self):
        """The last simulation's master: (2, side, side) Lambert sheets, north then south,
        normalized to zero mean and unit variance."""
        side = self._lib.ze_sim_sheets(self._e, None, 0)
        self._check(side if side < 0 else 0, "simulated_master")
        out = np.empty(2 * side * side, np.float32)
        self._lib.ze_sim_sheets(self._e, _ptr(out, _n.f32p), out.size)
        return out.reshape(2, side, side)

    def add_simulated_phase(self, name="simulated"):
        """Add the last simulation as a candidate phase; returns its index."""
        b = name.encode()
        i = self._lib.ze_sim_add_phase(self._e, b, len(b))
        self._check(i if i < 0 else 0, "add_simulated_phase")
        return i

    def save_simulation(self, path):
        """Write the last simulation as an .npz in ebsdsim's layout (which ebsdsim and this
        engine both read). Returns the path."""
        n = self._lib.ze_sim_npz(self._e, None, 0)
        self._check(-1 if n < 0 else 0, "save_simulation")
        buf = (ctypes.c_ubyte * n)()
        self._lib.ze_sim_npz(self._e, ctypes.cast(buf, ctypes.c_void_p), n)
        with open(path, "wb") as f:
            f.write(bytes(buf))
        return path

    def fit_patterns(self):
        """The patterns of the last fit: (cells, phases, quaternions (n, 4), ncc)."""
        n = self._lib.ze_fit_patterns(self._e, None, None, None, None, 0)
        cells = np.empty(n, np.uint64)
        phases = np.empty(n, np.int32)
        quats = np.empty(4 * n, np.float32)
        ncc = np.empty(n, np.float32)
        self._lib.ze_fit_patterns(self._e, _ptr(cells, _n.u64p), _ptr(phases, _n.i32p), _ptr(quats, _n.f32p), _ptr(ncc, _n.f32p), n)
        return cells, phases, quats.reshape(n, 4), ncc

    # ── indexing ──

    def index_cells(self, cells, method=None, bandwidth=None, dict_grid=None):
        """Index the given map cells without storing anything: a dict of arrays shaped
        (phases, n[, 4]): quaternions, ncc, nmi, step (the rotation of the last refinement step
        that improved the match, radians: small once the refinement has settled) and z (how far
        the NMI stands above chance, in chance's standard deviations). The search is the
        settings' (`method`, `bandwidth`, `dict_grid`) unless given here."""
        c = np.ascontiguousarray(cells, dtype=np.uint64).reshape(-1)
        n_ph = self._lib.ze_phase_count(self._e)
        out = np.empty(n_ph * len(c) * 8, np.float32)
        if method is None and bandwidth is None and dict_grid is None:
            self._check(self._lib.ze_index_cells(self._e, _ptr(c, _n.u64p), len(c), _ptr(out, _n.f32p), out.size), "index_cells")
        else:
            st = self.settings
            m = METHODS.index(method if method is not None else st["method"])
            self._check(self._lib.ze_index_cells_by(self._e, _ptr(c, _n.u64p), len(c), m, int(bandwidth or st["bandwidth"]), int(dict_grid or st["dict_grid"]),
                                                    _ptr(out, _n.f32p), out.size), "index_cells")
        r = out.reshape(n_ph, len(c), 8)
        return {"quaternions": r[..., :4].copy(), "ncc": r[..., 4].copy(), "nmi": r[..., 5].copy(), "step": r[..., 6].copy(), "z": r[..., 7].copy()}

    def tune(self, progress=None):
        """Fit how the work is cut up to this machine and this scan. A sample of the region is
        indexed and timed, and `batch`, `refine_pixels`, `wg_refine` and `wg_fft` each in turn
        climb from the value they have: doubled while that is faster, else halved while that
        is. The sample is sized by the bandwidth (8192 patterns up to 32, 4096 up to 64, 1024 up
        to 128, 128 beyond), so a trial stays a fraction of a second: about ten trials, seconds
        in all. Nothing stored is touched, and neither the orientations found nor which matches
        are accepted depend on these settings. Returns the settings before and after and the
        engine's summary. `progress(calls_done)` is called after each timed call; return False
        from it to stop (the best so far stays)."""
        import time

        keys = ("batch", "refine_pixels", "wg_refine", "wg_fft")
        before = {k: self.settings[k] for k in keys}
        self._check(self._lib.ze_tune_begin(self._e), "tune")
        done = 0
        while True:
            t = time.perf_counter()
            rc = self._lib.ze_tune_trial(self._e)
            seconds = time.perf_counter() - t
            if rc != 0:
                # a value this machine cannot run (out of memory, say) just loses
                message = self._error()
                if "Cancelled" in message:
                    raise Error("tune: " + message)
                seconds = -1.0
            done += 1
            more = self._lib.ze_tune_report(self._e, seconds)
            if not more or (progress is not None and progress(done) is False):
                break
        said = [e["text"] for e in self.events() if e["kind"] == "log" and e["text"].startswith("tuned on")]
        return {"before": before, "after": {k: self.settings[k] for k in keys}, "summary": said[-1] if said else ""}

    def chance(self, phase=0):
        """What normalized mutual information chance gives on this scan for a phase: (median,
        spread), measured once on a sample of the region's patterns against simulations at
        random orientations, the same for every pattern. z in the results is the NMI on that
        scale; with `accept_nmi` 0 a match is accepted at median + accept_z × spread, and
        `accept_nmi` above 0 is an absolute threshold in its place."""
        out = np.empty(2, np.float32)
        self._check(self._lib.ze_chance(self._e, int(phase), _ptr(out, _n.f32p)), "chance")
        return float(out[0]), float(out[1])

    def index_begin(self):
        """Start indexing the region of interest; `index_step` then does a few batches at a time."""
        self._check(self._lib.ze_index_begin(self._e), "index")

    def index_step(self):
        """Index the next few batches (about 4096 patterns, two batches at a time on the GPU);
        returns the number of cells left to visit (0: done)."""
        return self._check(self._lib.ze_index_step(self._e), "index")

    @property
    def index_status(self):
        """Where indexing stands: the sweep in progress (of `sweeps`) and what it searches with,
        the patterns done and in it, the cells of the region and how many are accepted."""
        st = _n.IndexStatus()
        self._lib.ze_index_status(self._e, ctypes.byref(st))
        out = {k: int(getattr(st, k)) for k in ("sweep", "sweeps", "bandwidth", "dict_grid", "done", "total", "region", "accepted")}
        out["method"] = METHODS[st.method]
        return out

    @property
    def sweep_plan(self):
        """What each sweep searches with, in order: a list of (bandwidth, dictionary grid, method)."""
        out = (ctypes.c_uint32 * 3)()
        plan = []
        for i in range(self.settings["sweeps"]):
            self._lib.ze_sweep(self._e, i, out)
            plan.append((int(out[0]), int(out[1]), METHODS[out[2]]))
        return plan

    def index(self, progress=None):
        """Index the region of interest (settings roi_*, the whole map by default), a few batches
        at a time, in settings.sweeps sweeps. `progress(status)` is called after each step
        (index_step) with `index_status`; return False from it to stop."""
        self.index_begin()
        while True:
            left = self.index_step()
            if progress is not None and progress(self.index_status) is False:
                break
            if left == 0:
                break
        return self.results()

    def results(self):
        """The stored results per map cell: a dict of arrays shaped (rows, cols[, k]):
        quaternions (4), euler (3, Bunge, radians), ncc, nmi, phase (−1: not indexed), z (how far
        the NMI stands above chance, standard deviations) and sweep (the sweep that found an
        accepted match, one at or above the threshold (`accept_nmi`, or `accept_z`) whose refinement had settled; −1: none did, and
        the cell holds the best there was)."""
        s = self.scan
        rows, cols = s["rows"], s["cols"]
        n = rows * cols

        def get(kind, dtype, k):
            a = np.empty(n * k, dtype)
            self._check(self._lib.ze_results(self._e, kind, a.ctypes.data, a.nbytes), "results")
            return a.reshape((rows, cols, k) if k > 1 else (rows, cols))

        return {
            "quaternions": get(0, np.float32, 4), "euler": get(4, np.float32, 3),
            "ncc": get(1, np.float32, 1), "nmi": get(2, np.float32, 1), "phase": get(3, np.int32, 1),
            "z": get(5, np.float32, 1), "sweep": get(6, np.int32, 1),
        }

    def map(self, kind="ipf_z"):
        """A result map as RGBA uint8 (rows, cols, 4): ipf_x, ipf_y, ipf_z, ncc, nmi, phase, z or sweep."""
        s = self.scan
        out = np.empty(s["rows"] * s["cols"] * 4, np.uint8)
        self._check(self._lib.ze_map(self._e, MAPS[kind], _ptr(out, _n.u8p), out.size), "map")
        return out.reshape(s["rows"], s["cols"], 4)

    def ipf_key(self, phase=0, size=256, lower=False):
        """The key to a phase's inverse pole figure colours, as the settings have them
        (`ipf_colors`: "classic", "hue", "perfect" or "perfect_rotation"): (rgba, box). `rgba` is uint8 (size, size, 4): the crystal
        directions that stand for all the others, in stereographic projection with the crystal's
        x to the right ([001] at the origin), transparent outside them. That is the triangle
        between [001], [101] and [111] for the cubic classes, a wedge from the c axis for any
        other, and twice either under a key that gives a class a light and a dark half. `box` is
        that region's bounding box in the projection (x0, y0, x1, y1), drawn from the image's
        lower left corner. `lower` asks for the region's part in the lower hemisphere instead,
        which only "perfect_rotation" has, and only for the classes of a single rotation axis
        (2/m, 4/m, 6/m, -3, -1): for the others the image is empty and the box all zero."""
        out = np.empty(size * size * 4, np.uint8)
        box = np.empty(6, np.float32)
        self._check(self._lib.ze_ipf_key(self._e, int(phase), int(size), int(bool(lower)), _ptr(out, _n.u8p), out.size, _ptr(box, _n.f32p)), "ipf_key")
        return out.reshape(size, size, 4), tuple(float(v) for v in box[:4])

    def stored_orientations(self):
        """The orientations the scan file stores from its maker's indexing, as it stores them:
        {"euler": (rows, cols, 3) Bunge angles in radians, "phase": (rows, cols) labels, −1 where
        not indexed}, or None when it stores none. Which frame they are in is
        `identify_frame`'s to find."""
        s = self.scan
        n = s["rows"] * s["cols"]
        e = np.empty((n, 3), np.float64)
        ph = np.empty(n, np.int32)
        if not self._check(self._lib.ze_stored_orientations(self._e, _ptr(e, _n.f64p), _ptr(ph, _n.i32p), n), "stored_orientations"):
            return None
        return {"euler": e.reshape(s["rows"], s["cols"], 3), "phase": ph.reshape(s["rows"], s["cols"])}

    def identify_frame(self, euler=None, phase=None):
        """The reference frame convention a maker's orientations are in, found against the
        results: from `euler` (Bunge angles, radians, (rows, cols, 3) or (n, 3), one per map
        cell) and `phase` (a label per cell, any integers, negative where not indexed), or with
        neither the scan file's own. Every convention of the sample's axes, the rotation's sense
        and the crystal's axes on the lattice is tried, cell by cell under each phase's own
        symmetry.

        Returns a dict: `frame` (as `frame` has it), `cells` compared, `within` (the fraction
        within 2°), `median_deg`, `runner_up_deg` (the best other convention's median: how
        clearly this one was told), `matched` (the reference's label for each phase),
        `installed` (the .ctf and .h5oina take the convention when it was told clearly: median under 5°,
        and the best other's at least twice that and 5° more), and the misorientation left
        between the reference and these results, which no convention removes and nothing
        applies: `misorientation` (rotation vector, radians, about the engine's x toward the
        detector, y the tilt axis, z out of the surface: the rotation of the sample axes that
        takes these results closest to the reference, at the map's middle),
        `misorientation_rows` and `misorientation_cols` (how much it changes from the first row
        to the last and from the first column to the last) and `misorientation_cells` (the cells
        it was measured on, those within a few degrees). A misorientation that changes over the
        map says the two geometries place the pattern centre differently as the beam moves; one
        that does not, that their detector orientations or pattern centres differ, or that
        either indexed less well."""
        cap = 8192
        buf = ctypes.create_string_buffer(cap)
        if euler is None:
            n = self._check(self._lib.ze_identify_frame(self._e, None, None, 0, buf, cap), "identify_frame")
        else:
            e = np.ascontiguousarray(np.asarray(euler, np.float64).reshape(-1, 3))
            ph = np.ascontiguousarray(np.asarray(phase, np.int32).reshape(-1))
            if len(ph) != len(e):
                raise Error("identify_frame: euler and phase differ in length")
            n = self._check(self._lib.ze_identify_frame(self._e, _ptr(e, _n.f64p), _ptr(ph, _n.i32p), len(ph), buf, cap), "identify_frame")
        return json.loads(buf.raw[:n].decode())

    @property
    def frame(self):
        """The reference frame convention the .ctf (its sample axes and sense; its crystal axes
        are always X on a*, Z on c) and .h5oina write orientations in. The .ang and .h5 are
        always in the engine's own. `axes` (the
        convention's sample X, Y, Z as the engine's axes, 1 x on the surface toward the
        detector, 2 y the tilt axis, 3 z out of the surface, negative reversed), `active`,
        `crystal` (x_a_z_cstar, the masters' own; x_astar_z_c; y_b_z_cstar; y_bstar_z_c) and
        `text`, a line naming it. The engine's own (kikuchipy's) until identified
        (`identify_frame`) or set; a new scan resets it."""
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.ze_frame(self._e, buf, 1024)
        return json.loads(buf.raw[:n].decode())

    @frame.setter
    def frame(self, value):
        j = b"" if value is None else json.dumps({k: v for k, v in dict(value).items() if k != "text"}).encode()
        self._check(self._lib.ze_set_frame(self._e, j, len(j)), "set_frame")

    def export(self, path):
        """Write the results by the path's extension: an EDAX .ang or an HKL .ctf, their
        orientations in `frame`; a kikuchipy h5ebsd (.h5, .hdf5 or .h5ebsd: the h5ebsd format
        of Jackson et al. 2014 as kikuchipy writes it, which kikuchipy.load reads as an EBSD
        signal): every pattern as the scan stores it, the results as an orix crystal map
        (Bunge angles in kikuchipy's frame, the engine's; "scores" the NCC, then "nmi" and "z";
        phase -1 where none was indexed), the detector with each pattern's pattern centre,
        the file's static background where it stores one; or, for a scan opened from an Oxford
        .h5oina, an .h5oina made
        from it: its header, maps and other data copied (not its patterns, nor anything else of
        more than 64 values a map cell), its indexing replaced by these results, their
        orientations in the convention found from its own (`identify_frame`, done here when no
        convention is set), each cell's pattern centre in Oxford's convention, and this engine's
        scores under /zebsdsolve."""
        ext = str(path).rsplit(".", 1)[-1].lower()
        target = os.path.abspath(str(path))
        if any(os.path.exists(target) and os.path.exists(p) and os.path.samefile(target, p) for p in getattr(self, "_opened", [])):
            raise Error("export: the file would replace the scan it is made from")
        if ext in ("h5", "hdf5", "h5ebsd"):
            n = self._check(self._lib.ze_export_h5ebsd(self._e, None, 0), "export")
            buf = ctypes.create_string_buffer(n)
            self._check(self._lib.ze_export_h5ebsd(self._e, buf, n), "export")
            scan = self.scan
            cells = scan["rows"] * scan["cols"]
            pb = self._check(self._lib.ze_export_h5ebsd_patterns(self._e, 0, 1, None, 0), "export")
            # the patterns after the rest, read about 64 MiB at a time
            step = max(1, (64 << 20) // max(pb, 1))
            chunk = ctypes.create_string_buffer(step * pb)
            with open(path, "wb") as f:
                f.write(buf.raw[:n])
                for first in range(0, cells, step):
                    k = min(step, cells - first)
                    self._check(self._lib.ze_export_h5ebsd_patterns(self._e, first, k, chunk, k * pb), "export")
                    f.write(chunk.raw[: k * pb])
            return
        if ext == "h5oina":
            n = self._check(self._lib.ze_export_h5oina(self._e, None, 0), "export")
            buf = ctypes.create_string_buffer(n)
            self._check(self._lib.ze_export_h5oina(self._e, buf, n), "export")
            with open(path, "wb") as f:
                f.write(buf.raw[:n])
            return
        kind = {"ang": 0, "ctf": 1}.get(ext)
        if kind is None:
            raise Error("export writes .ang, .ctf, .h5 (kikuchipy h5ebsd) or .h5oina")
        n = self._check(self._lib.ze_export(self._e, kind, None, 0), "export")
        buf = ctypes.create_string_buffer(n)
        self._check(self._lib.ze_export(self._e, kind, buf, n), "export")
        with open(path, "wb") as f:
            f.write(buf.raw[:n])

    def reduce(self, quaternions, phase=0):
        """Orientations as the results store them: (quaternions, euler), each quaternion's
        representative in the phase's fundamental zone and its Bunge angles (radians). The zone
        is that of the proper rotations of the phase's point group (for GaN, 6mm, the six about
        c: not its Laue class's twelve, half of which flip the polar axis)."""
        q = _f32(quaternions).reshape(-1, 4).copy()
        euler = np.empty((len(q), 3), np.float64)
        for i in range(len(q)):
            self._lib.ze_reduce(self._e, phase, _ptr(q[i:i + 1], _n.f32p), _ptr(euler[i:i + 1], _n.f64p))
        return q, euler

    def disorientation(self, a, b, phase=0):
        """Smallest rotation between orientations a and b (arrays of quaternions) under the
        phase's symmetry, radians."""
        qa = _f32(a).reshape(-1, 4)
        qb = _f32(b).reshape(-1, 4)
        out = np.empty(len(qa), np.float64)
        for i in range(len(qa)):
            out[i] = self._lib.ze_disorientation(self._e, phase, _ptr(qa[i:i + 1], _n.f32p), _ptr(qb[i:i + 1], _n.f32p))
        return out

    # ── tests and profiling ──

    def _compile_wgsl(self, code, entry):
        """Build one kernel; None when it builds, else the compiler's message."""
        msg = ctypes.create_string_buffer(4096)
        c = code.encode()
        en = entry.encode()
        n = self._lib.ze_compile_wgsl(self._e, c, len(c), en, len(en), msg, 4096)
        return None if n == 0 else msg.raw[:n].decode(errors="replace")

    def gpu_counts(self):
        """GPU traffic since the last call: dispatches, submits, reads, waits."""
        out = (ctypes.c_uint32 * 4)()
        self._lib.ze_gpu_counts(self._e, out)
        return dict(zip(("dispatches", "submits", "reads", "waits"), (int(v) for v in out)))

    def profile(self, on=True):
        """Time every dispatch on the GPU from now on; `profile_report()` prints the totals."""
        return bool(self._lib.ze_profile(self._e, int(on)))

    def profile_report(self):
        buf = ctypes.create_string_buffer(1 << 16)
        n = self._lib.ze_profile_report(self._e, buf, len(buf))
        return buf.raw[:n].decode()


def shader_modules():
    """The engine's WGSL modules as {name: source}, the text it compiles."""
    lib = _load()
    out = {}
    i = 0
    while True:
        name = ctypes.create_string_buffer(64)
        n = lib.ze_shader(i, name, 64, None, 0)
        if n == 0:
            return out
        buf = ctypes.create_string_buffer(n)
        lib.ze_shader(i, name, 64, buf, n)
        out[name.value.decode()] = buf.raw[:n].decode()
        i += 1


from .api import index, fit_pattern_center, fit_plane, load_patterns, Result  # noqa: E402,F401
