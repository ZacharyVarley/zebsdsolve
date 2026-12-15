//! The engine's C ABI, shared by the native library (Python, ctypes) and the browser module
//! (web/zebsdsolve.js). Root-specific functions (creation, allocation) live in native_api.zig
//! and web_api.zig. Every call returns 0 (or a count or size) on success and a negative code on
//! failure; ze_error says why. Calls that wait for the GPU or read the scan block natively and
//! suspend in the browser.
//!
//! Result structs are mirrored in web/zebsdsolve.js (byte offsets) and python/zebsdsolve/
//! _native.py (ctypes.Structure): append fields at the end and update all three together.
const std = @import("std");
const engine = @import("engine.zig");
const gpu_mod = @import("gpu/gpu.zig");
const scan_mod = @import("scan.zig");
const sym = @import("sym.zig");
const rot = @import("rot.zig");
const pcfit = @import("pcfit.zig");
const planefit = @import("planefit.zig");
const output = @import("output.zig");
const convention = @import("convention.zig");
const noise = @import("noise.zig");

const Engine = engine.Engine;

fn failed(e: *Engine, what: []const u8, err: anyerror) i32 {
    // the HDF5 reader says which feature it met and does not cover
    if (err == error.UnsupportedHdf5 and scan_mod.last_why.len != 0) {
        e.fail("{s}: this HDF5 file uses a feature the reader does not cover: {s}", .{ what, scan_mod.last_why });
    } else e.fail("{s}: {s}", .{ what, @errorName(err) });
    return -1;
}

export fn ze_adapter(e: *Engine, buf: [*]u8, cap: usize) usize {
    const s = e.dev.info();
    const n = @min(s.len, cap);
    @memcpy(buf[0..n], s[0..n]);
    return n;
}

/// The last error of this engine (or the GPU) into buf; returns its length.
export fn ze_error(e: *Engine, buf: [*]u8, cap: usize) usize {
    return e.takeError(buf[0..cap]);
}

/// Apply settings overrides (a JSON object; see settings.zig).
export fn ze_configure(e: *Engine, json: [*]const u8, len: usize) i32 {
    e.configure(json[0..len]) catch |err| return failed(e, "configure", err);
    return 0;
}

/// The current settings as JSON into buf; returns the full length (retry with a larger buf if
/// it exceeds cap).
export fn ze_settings(e: *Engine, buf: [*]u8, cap: usize) usize {
    const j = e.set.toJson(e.gpa) catch return 0;
    defer e.gpa.free(j);
    @memcpy(buf[0..@min(cap, j.len)], j[0..@min(cap, j.len)]);
    return j.len;
}

/// Queued progress events (native), newline-separated JSON; returns the bytes copied.
export fn ze_events(e: *Engine, buf: [*]u8, cap: usize) usize {
    return e.events.take(buf[0..cap]);
}

/// Ask the running fit or indexing to stop at its next step (it keeps what it has). Every call
/// that starts work clears the request first, so a Stop that comes after its job ended does not
/// stop the next one; ze_index_step and ze_tune_trial go on with their job and keep it.
export fn ze_cancel(e: *Engine) void {
    e.cancel.set(true);
}

// ── scan ──

/// Open a scan: `paths` holds one or more names separated by '\n', the pattern file first.
export fn ze_open_scan(e: *Engine, paths: [*]const u8, len: usize) i32 {
    var list: [8][]const u8 = undefined;
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, paths[0..len], '\n');
    while (it.next()) |p| {
        if (n == list.len) break;
        list[n] = p;
        n += 1;
    }
    e.openScan(list[0..n]) catch |err| return failed(e, "open_scan", err);
    e.geo_given = e.geo;
    return 0;
}

/// Take rows · cols patterns of h × w pixels from memory (pixel: 0 u8, 1 u16, 2 f32), row-major.
export fn ze_set_patterns(e: *Engine, data: [*]const u8, len: usize, pixel: u32, rows: u32, cols: u32, h: u32, w: u32) i32 {
    if (pixel > 2) return failed(e, "set_patterns", error.UnsupportedPixelType);
    e.setPatterns(data[0..len], @enumFromInt(pixel), rows, cols, h, w) catch |err| return failed(e, "set_patterns", err);
    e.geo_given = e.geo;
    return 0;
}

/// Make a toy scan from the phases loaded (settings toy_*), in place of any scan open: grains
/// with random orientations and phases, simulated under the present geometry (which is so its
/// true geometry), laid on a background and counted as electrons. The answer goes to `quats`
/// (4 f32 per cell), `phase` (i32 per cell; −1: a blank cell) and `grain` (i32 per cell); n is
/// toy_rows · toy_cols.
export fn ze_synthesize(e: *Engine, quats: [*]f32, phase: [*]i32, grain: [*]i32, n: usize) i32 {
    e.cancel.set(false);
    e.synthesize(quats[0 .. 4 * n], phase[0..n], grain[0..n]) catch |err| return failed(e, "synthesize", err);
    e.geo_given = e.geo;
    return 0;
}

export fn ze_close_scan(e: *Engine) void {
    e.closeScan();
}

export fn ze_scan_info(e: *Engine, out: *engine.ScanInfo) void {
    out.* = e.scanInfo();
}

/// The scan's format name into buf; returns its length.
export fn ze_scan_format(e: *Engine, buf: [*]u8, cap: usize) usize {
    const s: []const u8 = switch (e.source) {
        .file => |f| f.formatName(),
        .memory => "memory",
        .none => "",
    };
    const n = @min(s.len, cap);
    @memcpy(buf[0..n], s[0..n]);
    return n;
}

export fn ze_get_geometry(e: *Engine, out: *engine.Geometry) void {
    // (the geometry in use, also while a cell is indexed under another: ze_cell_under)
    out.* = e.geo_home orelse e.geo;
}

/// A geometry a caller gives (to set, or to index a cell under) as the engine takes it, against
/// `was`, the one in use.
fn asGiven(e: *Engine, in: *const engine.Geometry, was: *const engine.Geometry) engine.Geometry {
    var g = in.*;
    // (no pixel size: the scan's own, or the one its detector's width gives)
    if (!(g.px_um > 0)) g.px_um = e.defaultPx();
    // (a pattern centre set by hand is one for the whole map again, the scan's steps saying how
    // the beam went from it: the plane it was read from goes, unless a plane comes with it)
    if (!std.meta.eql(in.pc, was.pc) and std.meta.eql(in.plane, was.plane) and in.plane_kind == was.plane_kind) g.plane_kind = 0;
    return g;
}

export fn ze_set_geometry(e: *Engine, in: *const engine.Geometry) void {
    // what the caller changed is given; what it passed back as it read it (a fit's result
    // among it) is not
    const home = if (e.geo_home) |*h| h else &e.geo;
    const was = home.*;
    const g = asGiven(e, in, &was);
    if (!std.meta.eql(in.pc, was.pc)) e.geo_given.pc = in.pc;
    if (!std.meta.eql(in.rot, was.rot)) e.geo_given.rot = in.rot;
    if (in.sample_tilt_deg != was.sample_tilt_deg) e.geo_given.sample_tilt_deg = in.sample_tilt_deg;
    if (in.detector_tilt_deg != was.detector_tilt_deg) e.geo_given.detector_tilt_deg = in.detector_tilt_deg;
    if (g.px_um != was.px_um) e.geo_given.px_um = g.px_um;
    if (in.step_x_um != was.step_x_um) e.geo_given.step_x_um = in.step_x_um;
    if (in.step_y_um != was.step_y_um) e.geo_given.step_y_um = in.step_y_um;
    home.* = g;
}

// ── phases ──

/// Add a candidate phase from a master pattern file; returns its index.
export fn ze_add_phase(e: *Engine, path: [*]const u8, len: usize) i32 {
    const i = e.addPhase(path[0..len]) catch |err| return failed(e, "add_phase", err);
    return @intCast(i);
}

// ── master patterns simulated (simulate.zig) ──

const crystal_mod = @import("sim/crystal.zig");
const cif_mod = @import("sim/cif.zig");
const simulate_mod = @import("simulate.zig");
const sim_tables = @import("sim/tables.zig");

/// Set the crystal to simulate from a CIF's text (sim/cif.zig: taken into the standard setting;
/// a file that disagrees with itself is refused, the last error saying why). `source` names the
/// file (its name, e.g. "GaN.cif", or empty), written as a saved master's "source".
export fn ze_sim_read_cif(e: *Engine, text: [*]const u8, len: usize, source: [*]const u8, source_len: usize) i32 {
    var arena: std.heap.ArenaAllocator = .init(e.gpa);
    defer arena.deinit();
    var r: cif_mod.Reader = .{ .arena = arena.allocator() };
    const s = r.read(text[0..len]) catch |err| {
        if (err != error.Symmetry) return failed(e, "sim_read_cif", err);
        e.fail("sim_read_cif: {s}", .{r.why()});
        return -1;
    };
    const sites = arena.allocator().alloc(crystal_mod.Site, s.sites.len) catch |err| return failed(e, "sim_read_cif", err);
    for (s.sites, sites) |a, *b| {
        if (a.z == 0 or a.z > sim_tables.n_elements) {
            e.fail("sim_read_cif: {s} (site {s}) has no tabulated scattering factors (elements 1 to {d} have)", .{ a.symbol, a.label, sim_tables.n_elements });
            return -1;
        }
        b.* = .{ .z = a.z, .xyz = a.xyz, .occupancy = a.occupancy, .b_iso = a.u_iso * 8 * std.math.pi * std.math.pi };
    }
    var cell = crystal_mod.Cell.init(e.gpa, s.number, s.cell, sites) catch |err| return failed(e, "sim_read_cif", err);
    cell.reading = cif_mod.account(&s, e.gpa) catch |err| {
        cell.deinit();
        return failed(e, "sim_read_cif", err);
    };
    cell.source = e.gpa.dupe(u8, source[0..source_len]) catch |err| {
        cell.deinit();
        return failed(e, "sim_read_cif", err);
    };
    if (e.crystal) |*c| c.deinit();
    e.crystal = cell;
    return 0;
}

/// Set the crystal to simulate from JSON, already in its standard setting: {"space_group": n,
/// "cell": [a, b, c, α, β, γ] (Å, degrees), "sites": [{"z": Z or "symbol": "Ni", "xyz": [x,
/// y, z], "occupancy": 1, "b_iso": Å²}, …], "source": the file it came from (optional)}.
export fn ze_sim_set_crystal(e: *Engine, json: [*]const u8, len: usize) i32 {
    const Site = struct { z: u32 = 0, symbol: []const u8 = "", xyz: [3]f64, occupancy: f64 = 1, b_iso: f64 = 0 };
    const In = struct { space_group: u32, cell: [6]f64, sites: []const Site, source: []const u8 = "" };
    const parsed = std.json.parseFromSlice(In, e.gpa, json[0..len], .{ .ignore_unknown_fields = true }) catch |err| return failed(e, "sim_set_crystal", err);
    defer parsed.deinit();
    const sites = e.gpa.alloc(crystal_mod.Site, parsed.value.sites.len) catch |err| return failed(e, "sim_set_crystal", err);
    defer e.gpa.free(sites);
    for (parsed.value.sites, 0..) |s, i| {
        var z = s.z;
        if (z == 0) {
            for (sim_tables.symbols, 1..) |sy, zi| if (std.ascii.eqlIgnoreCase(sy, s.symbol)) {
                z = @intCast(zi);
            };
        }
        if (z == 0) return failed(e, "sim_set_crystal", error.UnknownElement);
        sites[i] = .{ .z = z, .xyz = s.xyz, .occupancy = s.occupancy, .b_iso = s.b_iso };
    }
    var cell = crystal_mod.Cell.init(e.gpa, parsed.value.space_group, parsed.value.cell, sites) catch |err| return failed(e, "sim_set_crystal", err);
    cell.source = e.gpa.dupe(u8, parsed.value.source) catch |err| {
        cell.deinit();
        return failed(e, "sim_set_crystal", err);
    };
    if (e.crystal) |*c| c.deinit();
    e.crystal = cell;
    return 0;
}

/// Change the crystal set: {"cell": [a, b, c, α, β, γ] (Å, degrees; what its family ties
/// follows the free parameters), "sites": [{"occupancy": …, "b_iso": Å²}, …] (one a site, in
/// order; either may be left out)}; how it was read is kept.
export fn ze_sim_edit_crystal(e: *Engine, json: [*]const u8, len: usize) i32 {
    const c = if (e.crystal) |*x| x else return failed(e, "sim_edit_crystal", error.NoCrystal);
    const SiteEdit = struct { occupancy: ?f64 = null, b_iso: ?f64 = null };
    const In = struct { cell: ?[6]f64 = null, sites: ?[]const SiteEdit = null };
    const parsed = std.json.parseFromSlice(In, e.gpa, json[0..len], .{ .ignore_unknown_fields = true }) catch |err| return failed(e, "sim_edit_crystal", err);
    defer parsed.deinit();
    const deg = 180.0 / std.math.pi;
    var cell: [6]f64 = .{ c.a * 10, c.b * 10, c.c * 10, c.alpha * deg, c.beta * deg, c.gamma * deg };
    if (parsed.value.cell) |given| cell = crystal_mod.constrained(c.space_group, given);
    for (cell[0..3]) |v| if (!(v > 0 and v < 1000)) {
        e.fail("sim_edit_crystal: a, b and c must be positive (Å)", .{});
        return -1;
    };
    for (cell[3..6]) |v| if (!(v > 0 and v < 180)) {
        e.fail("sim_edit_crystal: the angles must be between 0 and 180°", .{});
        return -1;
    };
    const sites = e.gpa.alloc(crystal_mod.Site, c.sites.len) catch |err| return failed(e, "sim_edit_crystal", err);
    defer e.gpa.free(sites);
    for (c.sites, sites) |s, *o| o.* = .{ .z = s.z, .xyz = s.xyz, .occupancy = s.occupancy, .b_iso = s.b_nm2 * 100 };
    if (parsed.value.sites) |edits| {
        if (edits.len != sites.len) {
            e.fail("sim_edit_crystal: {d} sites given, the crystal has {d}", .{ edits.len, sites.len });
            return -1;
        }
        for (edits, sites) |x, *o| {
            if (x.occupancy) |v| {
                if (!(v > 0 and v <= 1)) {
                    e.fail("sim_edit_crystal: an occupancy is a share, above 0 and at most 1", .{});
                    return -1;
                }
                o.occupancy = v;
            }
            if (x.b_iso) |v| {
                if (!(v > 0 and v < 100)) {
                    e.fail("sim_edit_crystal: a B factor is positive (Å²)", .{});
                    return -1;
                }
                o.b_iso = v;
            }
        }
    }
    var next = crystal_mod.Cell.init(e.gpa, c.space_group, cell, sites) catch |err| return failed(e, "sim_edit_crystal", err);
    next.reading = e.gpa.dupe(u8, c.reading) catch |err| {
        next.deinit();
        return failed(e, "sim_edit_crystal", err);
    };
    next.source = e.gpa.dupe(u8, c.source) catch |err| {
        next.deinit();
        return failed(e, "sim_edit_crystal", err);
    };
    c.deinit();
    e.crystal = next;
    return 0;
}

/// The crystal set, as JSON (crystal.zig's Cell.json): its length in bytes (copied when `cap`
/// suffices), or −1 when there is none.
export fn ze_sim_crystal(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const c = if (e.crystal) |*x| x else return failed(e, "sim_crystal", error.NoCrystal);
    const bytes = c.json(e.gpa) catch |err| return failed(e, "sim_crystal", err);
    defer e.gpa.free(bytes);
    if (out) |o| if (cap >= bytes.len) @memcpy(o[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

/// The crystal's cell (`cells` of them along each lattice vector) as the app draws it (sim/cellframe.zig info), as JSON: its length in
/// bytes (copied when `cap` suffices), or −1.
export fn ze_cell_info(e: *Engine, cells: u32, out: ?[*]u8, cap: usize) i64 {
    const c = if (e.crystal) |*x| x else return failed(e, "cell_info", error.NoCrystal);
    const bytes = @import("sim/cellframe.zig").info(e.gpa, c, cells) catch |err| return failed(e, "cell_info", err);
    defer e.gpa.free(bytes);
    if (out) |o| if (cap >= bytes.len) @memcpy(o[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

/// The crystal's cell in a picture for the app (cellview.zig): `view_rot` the view's rotation into
/// the crystal's Cartesian frame (row-major 3 × 3), `zoom` 1 fitting the cell to the shorter
/// side, `highlight` what to pick out (1–3 the edge a, b, c; 4–6 the angle α, β, γ; 16 + k the
/// atoms of site k; 0 nothing); `width` × `height` RGBA8 pixels into `out` (`len` u32).
export fn ze_cell_view(e: *Engine, view_rot: [*]const f32, zoom: f32, highlight: u32, cells: u32, width: u32, height: u32, out: [*]u32, len: usize) i32 {
    @import("cellview.zig").render(e, view_rot[0..9].*, zoom, highlight, cells, width, height, out[0..len]) catch |err| return failed(e, "cell_view", err);
    return 0;
}

/// How the energy model spreads the backscattered electrons over energy and depth for the
/// crystal under the settings (sim_voltage_kv, sim_tilt_deg, sim_bin_kev), as JSON
/// (sim/energy.zig describe): its length in bytes (copied when `cap` suffices), or −1.
export fn ze_sim_energy(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const c = if (e.crystal) |*x| x else return failed(e, "sim_energy", error.NoCrystal);
    const s = &e.set;
    const bytes = @import("sim/energy.zig").describe(e.gpa, c.density, c.average_z, c.average_a, s.sim_tilt_deg, s.sim_voltage_kv, s.sim_bin_kev) catch |err| return failed(e, "sim_energy", err);
    defer e.gpa.free(bytes);
    if (out) |o| if (cap >= bytes.len) @memcpy(o[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

/// Simulate the crystal's master pattern under the settings (sim_*); the engine keeps it.
export fn ze_sim_run(e: *Engine, out: *simulate_mod.Summary) i32 {
    const c = if (e.crystal) |*x| x else return failed(e, "sim_run", error.NoCrystal);
    const s = simulate_mod.run(e, c) catch |err| return failed(e, "sim_run", err);
    if (e.sim) |*x| x.deinit();
    e.sim = s;
    out.* = s.summary;
    return 0;
}

/// The last simulation's master as two Lambert sheets (north, then south), side × side each,
/// normalized to zero mean and unit variance. Returns the side (the sheets copied when `cap`
/// floats suffice), or −1.
export fn ze_sim_sheets(e: *Engine, out: ?[*]f32, cap: usize) i32 {
    const s = if (e.sim) |*x| x else return failed(e, "sim_sheets", error.NoSimulation);
    var m = s.master(e.gpa, "") catch |err| return failed(e, "sim_sheets", err);
    defer m.deinit();
    if (out) |o| if (cap >= m.raw.len) @memcpy(o[0..m.raw.len], m.raw);
    return @intCast(m.side);
}

/// Add the last simulation's master as a candidate phase named `name`; returns its index.
export fn ze_sim_add_phase(e: *Engine, name: [*]const u8, len: usize) i32 {
    const s = if (e.sim) |*x| x else return failed(e, "sim_add_phase", error.NoSimulation);
    var m = s.master(e.gpa, name[0..len]) catch |err| return failed(e, "sim_add_phase", err);
    const i = e.addMaster(m) catch |err| {
        m.deinit();
        return failed(e, "sim_add_phase", err);
    };
    return @intCast(i);
}

/// The last simulation as an .npz file (ebsdsim's layout). Returns its size in bytes (the
/// bytes copied when `cap` suffices), or −1.
export fn ze_sim_npz(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const s = if (e.sim) |*x| x else return failed(e, "sim_npz", error.NoSimulation);
    const bytes = s.npz(e.gpa) catch |err| return failed(e, "sim_npz", err);
    defer e.gpa.free(bytes);
    if (out) |o| if (cap >= bytes.len) @memcpy(o[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

export fn ze_clear_phases(e: *Engine) void {
    e.clearPhases();
}

export fn ze_phase_count(e: *Engine) u32 {
    return @intCast(e.phases.items.len);
}

export fn ze_phase_info(e: *Engine, index: u32, out: *engine.PhaseInfo) i32 {
    out.* = e.phaseInfo(index) catch |err| return failed(e, "phase_info", err);
    return 0;
}

/// A master in a picture for the app (sphereview.zig): `source` a phase (≥ 0) or the last
/// simulation (−1); `stored` 1 a phase's master as loaded, 0 as patterns are compared with it;
/// `bin` and `site`, for the simulation, one energy bin's and one site's alone (−1: all);
/// `projection` 0 globe, 1 Lambert, 2 stereographic, 3 joint Lambert; `view_rot` the view's
/// rotation into the crystal's frame (row-major 3 × 3, then four more numbers: the picture's pan
/// across and down in shorter sides, the hemispheres shown (0 both, 1 upper, 2 lower), 1 for the
/// upper less the lower's inversion); `width` × `height` RGBA8 pixels into
/// `out` (`len` u32).
export fn ze_sphere_view(e: *Engine, source: i32, stored: u32, bin: i32, site: i32, projection: u32, view_rot: [*]const f32, zoom: f32, width: u32, height: u32, out: [*]u32, len: usize) i32 {
    if (projection > 3) return failed(e, "sphere_view", error.UnknownKind);
    @import("sphereview.zig").render(e, source, stored != 0, bin, site, @enumFromInt(projection), view_rot[0..9].*, view_rot[9..13].*, zoom, width, height, out[0..len]) catch |err| return failed(e, "sphere_view", err);
    return 0;
}

/// The phase's master after the master filters: [north | south], side × side f32 each.
export fn ze_master_image(e: *Engine, phase: u32, out: [*]f32, len: usize) i32 {
    e.masterImage(phase, out[0..len]) catch |err| return failed(e, "master_image", err);
    return 0;
}

// ── patterns ──

/// (height, width) of a pattern: reduced by settings.binning, or (`full`) as stored.
export fn ze_pattern_shape(e: *Engine, full: u32, out: *[2]u32) i32 {
    out.* = e.patternShape(e.viewLevel(full != 0)) catch |err| return failed(e, "pattern_shape", err);
    return 0;
}

/// One pattern (map cell index, row-major) as f32, reduced or (`full`) at stored size, at a
/// stage of the pipeline: `processed` 0 as it is stored, 1 as it is indexed (averaged with its
/// neighbours when settings.nlpar, then filtered), 2 averaged with its neighbours and not
/// filtered; 3 not the cell's pattern but the static background subtracted from every pattern
/// (settings.static_background; an error when none is); 4 not a pattern but each detector
/// pixel's noise against the last noise fit's line (an error before one); 5 not a pattern but
/// each pixel's weight from the noise (settings.noise_weights; 1 everywhere when there are
/// none). With settings.anscombe, 2 comes back in stored levels by the exact unbiased inverse.
export fn ze_pattern(e: *Engine, cell: u64, processed: u32, full: u32, out: [*]f32, len: usize) i32 {
    e.cancel.set(false);
    if (processed > 5) return failed(e, "pattern", error.UnknownKind);
    e.pattern(cell, @enumFromInt(processed), e.viewLevel(full != 0), out[0..len]) catch |err| return failed(e, "pattern", err);
    return 0;
}

/// What averaging with its neighbours did to the pattern ze_pattern last returned: its noise
/// as stored (standard deviation a pixel), the share of that noise the average keeps and the
/// share of the average that is the pattern itself into `out`; the average's shares of the
/// stored patterns around it into `shares`, side × side, row-major, the pattern itself in the
/// middle (NaN outside the map). Returns side (written when `cap` suffices); 0 when the
/// pattern was not averaged.
export fn ze_nlpar_view(e: *Engine, out: *[3]f32, shares: ?[*]f32, cap: usize) u32 {
    const side = e.nl_view_side;
    if (side == 0) return 0;
    out.* = .{ @floatCast(e.nl_view.noise), @floatCast(e.nl_view.left), @floatCast(e.nl_view.own) };
    if (shares) |s| if (cap >= e.nl_view_shares.len) @memcpy(s[0..e.nl_view_shares.len], e.nl_view_shares);
    return side;
}

/// About `want` cells on a lattice over the whole map (the lattice the static background is
/// averaged over, and a preview's): returns how many, written when `cap` suffices.
export fn ze_lattice(e: *Engine, want: u32, out: [*]u64, cap: usize) i64 {
    const cells = e.lattice(want) catch |err| return failed(e, "lattice", err);
    defer e.gpa.free(cells);
    if (cap >= cells.len) @memcpy(out[0..cells.len], cells);
    return @intCast(cells.len);
}

/// Angular width of one stored detector pixel as the master filters take it, degrees
/// (settings.pixel_angle_deg, or from the geometry when that is 0); 0 without a scan.
export fn ze_pixel_angle(e: *Engine) f64 {
    return std.math.radiansToDegrees(e.pixelAngle(.full));
}

/// How the first phase's master is smoothed against aliasing (Engine.Smoothing); 1 without a
/// scan or a phase.
export fn ze_smoothing(e: *Engine, out: *Engine.Smoothing) i32 {
    out.* = e.smoothing() catch |err| switch (err) {
        error.NoScan, error.NoPhases => return 1,
        else => return failed(e, "smoothing", err),
    };
    return 0;
}

/// Mean and standard deviation of the stored patterns of n cells (2 f32 per cell).
export fn ze_pattern_stats(e: *Engine, cells: [*]const u64, n: usize, out: [*]f32, len: usize) i32 {
    e.cancel.set(false);
    e.patternStats(cells[0..n], out[0..len]) catch |err| return failed(e, "pattern_stats", err);
    return 0;
}

/// Stored scalar quality kind: 0 absent, 1 BC, 2 IQ, 3 Radon quality, 4 pattern quality.
export fn ze_scan_overview_kind(e: *Engine) u32 {
    return @intFromEnum(e.storedOverviewKind());
}

/// Query the stored scalar map size without reading values; fill returns the
/// same count. No pattern pixels are read and no quality map means zero.
export fn ze_scan_overview(e: *Engine, out: ?[*]f32, cap: usize) i64 {
    const n = e.storedOverviewCount();
    if (out) |p| {
        if (cap < n) return failed(e, "scan_overview", error.BufferTooSmall);
        if (n != 0) e.readStoredOverview(p[0..n]) catch |err| return failed(e, "scan_overview", err);
    }
    return @intCast(n);
}

/// Simulated patterns of a phase: n cells with n orientations (4 f32 each: w, x, y, z), at the
/// reduced size or (`full`) the stored one.
export fn ze_simulate(e: *Engine, phase: u32, cells: [*]const u64, quats: [*]const f32, n: usize, full: u32, out: [*]f32, len: usize) i32 {
    e.cancel.set(false);
    e.simulate(phase, cells[0..n], quats[0 .. 4 * n], e.viewLevel(full != 0), out[0..len]) catch |err| return failed(e, "simulate", err);
    return 0;
}

// ── fits ──

/// Measure the detector's noise from the scan (Engine.fitNoise): settings noise_a and noise_b
/// take the line.
export fn ze_fit_noise(e: *Engine, out: *noise.Report) i32 {
    e.cancel.set(false);
    out.* = e.fitNoise() catch |err| return failed(e, "fit_noise", err);
    return 0;
}

/// The last noise fit's curve, (mean, variance, pixels) per bin, into `out` when `cap` holds it;
/// returns how many floats (0: no fit yet).
export fn ze_noise_curve(e: *Engine, out: ?[*]f32, cap: usize) u32 {
    const c = e.noiseCurve() orelse return 0;
    if (out) |o| if (cap >= c.len) @memcpy(o[0..c.len], c);
    return @intCast(c.len);
}

/// The scan's noise as last fitted (no new fit): 0, or 1 when there is none yet.
export fn ze_noise_report(e: *Engine, out: *noise.Report) i32 {
    if (!e.noise_fitted) return 1;
    out.* = e.noise_report;
    return 0;
}

/// How many phases the last noise fit measured on their own cells (after indexing).
export fn ze_noise_phase_count(e: *Engine) u32 {
    return @intCast(e.noise_phases.items.len);
}

/// The i-th phase's noise: its report and, when `cap` holds it, its curve ((mean, variance,
/// pixels) per bin); returns the phase's index, or -1.
export fn ze_noise_phase(e: *Engine, i: u32, out: *noise.Report, curve: ?[*]f32, cap: usize) i32 {
    if (i >= e.noise_phases.items.len) return -1;
    const p = &e.noise_phases.items[i];
    out.* = p.rep;
    if (curve) |c| if (cap >= p.curve.len) @memcpy(c[0..p.curve.len], &p.curve);
    return @intCast(p.phase);
}

/// The static background as averaged (Engine.BackgroundStats), with its curve ((mean level,
/// the patterns' variance about the average, pixels) per bin) when `cap` holds it: 0, or 1
/// when the static background is not the patterns' average.
export fn ze_background_stats(e: *Engine, out: *Engine.BackgroundStats, curve: ?[*]f32, cap: usize) i32 {
    e.cancel.set(false);
    var c: [noise.BINS * 3]f32 = undefined;
    out.* = e.backgroundStats(&c) catch |err| switch (err) {
        error.NoAverage, error.NoScan => return 1,
        else => return failed(e, "background_stats", err),
    };
    if (curve) |o| if (cap >= c.len) @memcpy(o[0..c.len], &c);
    return 0;
}

/// Fit the pattern centre by the search of settings pc_*; the geometry takes the result.
export fn ze_fit_pc(e: *Engine, out: *pcfit.Result) i32 {
    // (the fits' patterns go unweighted: Engine.noiseWeights)
    e.unweighted = true;
    defer e.unweighted = false;
    out.* = pcfit.run(e) catch |err| return failed(e, "fit_pc", err);
    return 0;
}

/// The last search level's score volume: counts along (z, y, x) into `shape`, the candidates'
/// pattern-centre values into `axes` (x values, then y, then z), the scores (z-major) into
/// `scores`. Returns the number of scores, or what it would be when the buffers are too small.
export fn ze_pc_scores(e: *Engine, shape: *[3]u32, axes: [*]f64, axes_cap: usize, scores: [*]f32, cap: usize) i32 {
    const nx = e.pc_axes[0].len;
    const ny = e.pc_axes[1].len;
    const nz = e.pc_axes[2].len;
    shape.* = .{ @intCast(nz), @intCast(ny), @intCast(nx) };
    if (axes_cap >= nx + ny + nz and cap >= e.pc_scores.len) {
        @memcpy(axes[0..nx], e.pc_axes[0]);
        @memcpy(axes[nx..][0..ny], e.pc_axes[1]);
        @memcpy(axes[nx + ny ..][0..nz], e.pc_axes[2]);
        @memcpy(scores[0..e.pc_scores.len], e.pc_scores);
    }
    return @intCast(e.pc_scores.len);
}

/// How many grids the last pattern-centre search scored (its levels, and the moves of a grid
/// whose winner was on its border).
export fn ze_pc_level_count(e: *Engine) u32 {
    return @intCast(e.pc_history.items.len);
}

/// Grid `i` of the last search: counts along (z, y, x) into `shape`; its candidates' values
/// (x, then y, then z) into `axes`; the mean vote per candidate (z-major) into `scores`; per
/// fit pattern, the candidate it scored highest under into `pat_best` and its score there into
/// `pat_ncc`; (winner's index, 1 if the grid then moved onto it) into `info`. Returns the number
/// of scores (written when every capacity suffices), or −1 past the last grid.
export fn ze_pc_level(e: *Engine, i: u32, shape: *[3]u32, info: *[2]u32, axes: ?[*]f64, axes_cap: usize, scores: ?[*]f32, cap: usize, pat_best: ?[*]u32, pat_ncc: ?[*]f32, pat_cap: usize) i32 {
    if (i >= e.pc_history.items.len) return -1;
    const l = &e.pc_history.items[i];
    const nx = l.axes[0].len;
    const ny = l.axes[1].len;
    const nz = l.axes[2].len;
    shape.* = .{ @intCast(nz), @intCast(ny), @intCast(nx) };
    info.* = .{ l.best, l.walked };
    if (axes_cap >= nx + ny + nz and cap >= l.scores.len and pat_cap >= l.pat_best.len) {
        @memcpy(axes.?[0..nx], l.axes[0]);
        @memcpy(axes.?[nx..][0..ny], l.axes[1]);
        @memcpy(axes.?[nx + ny ..][0..nz], l.axes[2]);
        @memcpy(scores.?[0..l.scores.len], l.scores);
        @memcpy(pat_best.?[0..l.pat_best.len], l.pat_best);
        @memcpy(pat_ncc.?[0..l.pat_ncc.len], l.pat_ncc);
    }
    return @intCast(l.scores.len);
}

/// Grid `i` of the last search, pattern by pattern: every fit pattern's own best correlation
/// under every candidate (pattern-major, each pattern's candidates z-major as the mean votes
/// are). Returns the number of values (written when `cap` suffices), or −1 past the last grid.
export fn ze_pc_level_scores(e: *Engine, i: u32, out: ?[*]f32, cap: usize) i32 {
    if (i >= e.pc_history.items.len) return -1;
    const s = e.pc_history.items[i].pat_scores;
    if (out) |o| if (cap >= s.len) @memcpy(o[0..s.len], s);
    return @intCast(s.len);
}

/// Grid `i` of the last search as the ballots decided it (settings.pc_vote): the density of
/// the patterns' ballots per candidate (z-major) into `out`, and into `info` where the grid's
/// choice lies in candidate steps along x, y, z, the ballots cast and those within the inlier
/// radius of the choice. Returns the number of densities (0 when the mean vote decided; `info`
/// is filled either way), or −1 past the last grid.
export fn ze_pc_level_ballots(e: *Engine, i: u32, out: ?[*]f32, cap: usize, info: *[5]f64) i32 {
    if (i >= e.pc_history.items.len) return -1;
    const l = &e.pc_history.items[i];
    info.* = .{ l.peak[0], l.peak[1], l.peak[2], @floatFromInt(l.ballots), @floatFromInt(l.inliers) };
    if (out) |o| if (cap >= l.density.len) @memcpy(o[0..l.density.len], l.density);
    return @intCast(l.density.len);
}

/// The vote for the pattern centre and then the plane of source points, from the geometry as
/// it was given (planefit.auto); the geometry takes the result.
export fn ze_fit_auto(e: *Engine, out: *planefit.PlaneResult) i32 {
    e.unweighted = true;
    defer e.unweighted = false;
    out.* = planefit.auto(e) catch |err| return failed(e, "fit_auto", err);
    return 0;
}

/// Fit the plane of source points (planefit.plane): each fit pattern's own source point, and
/// the affine or projective transformation of the scan's indices through them. The geometry
/// takes the plane.
export fn ze_fit_plane(e: *Engine, out: *planefit.PlaneResult) i32 {
    e.unweighted = true;
    defer e.unweighted = false;
    out.* = planefit.plane(e) catch |err| return failed(e, "fit_plane", err);
    return 0;
}

/// The source points the last plane fit measured (planefit.PlanePoint). Returns how many there
/// are (copied when `cap` suffices).
export fn ze_plane_points(e: *Engine, out: ?[*]planefit.PlanePoint, cap: usize) usize {
    const t = e.plane_points.items;
    if (out) |o| {
        if (cap >= t.len) @memcpy(o[0..t.len], t);
    }
    return t.len;
}

/// The fit patterns of the last fit: their cells, phases, orientations (4 f32) and scores.
/// Returns how many there are (copied when every capacity suffices).
export fn ze_fit_patterns(e: *Engine, cells: [*]u64, phases: [*]i32, quats: [*]f32, ncc: [*]f32, cap: usize) i32 {
    const n = e.fit_cells.len;
    if (cap >= n and e.fit_quats.len == 4 * n) {
        @memcpy(cells[0..n], e.fit_cells);
        @memcpy(phases[0..n], e.fit_phase);
        @memcpy(quats[0 .. 4 * n], e.fit_quats);
        @memcpy(ncc[0..n], e.fit_ncc);
    }
    return @intCast(n);
}

// ── indexing ──

/// Start indexing the region of interest (settings roi_*; the whole map by default).
export fn ze_index_begin(e: *Engine) i32 {
    e.indexBegin() catch |err| return failed(e, "index_begin", err);
    return 0;
}

/// Index the next few batches of the sweep in progress (two at a time on the device, none left
/// in flight when it returns). Returns the number of cells left to visit (0: done; a sweep that
/// ends hands the cells it did not accept to the next), or a negative code. ze_index_status
/// says where it stands.
export fn ze_index_step(e: *Engine) i64 {
    const left = e.indexStep() catch |err| return failed(e, "index_step", err);
    return @intCast(left);
}

/// Tune how the work is cut up (settings batch, refine_pixels, wg_refine, wg_fft) to this
/// machine and scan. The engine has no clock, so the caller times the trials: ze_tune_begin,
/// then ze_tune_trial (time it) and ze_tune_report(seconds, or a negative number if the call
/// failed) until the report returns 0; the settings then hold the fastest values. The map's
/// results are not touched.
export fn ze_tune_begin(e: *Engine) i32 {
    e.tuneBegin() catch |err| return failed(e, "tune", err);
    return 0;
}

export fn ze_tune_trial(e: *Engine) i32 {
    e.tuneTrial() catch |err| return failed(e, "tune", err);
    return 0;
}

export fn ze_tune_report(e: *Engine, seconds: f64) i32 {
    return @intFromBool(e.tuneReport(seconds));
}

/// What mutual information chance gives on this scan for a phase (measured now if what the
/// scores depend on has changed): its median and spread into `out`. Every match's z is its
/// NMI on that scale, and with settings.accept_nmi 0 a match is accepted at
/// out[0] + accept_z · out[1].
export fn ze_chance(e: *Engine, phase: u32, out: *[2]f32) i32 {
    e.cancel.set(false);
    e.calibrate() catch |err| return failed(e, "chance", err);
    if (phase >= e.chance_med.len) return failed(e, "chance", error.NoSuchPhase);
    out.* = .{ e.chance_med[phase], e.chance_spread[phase] };
    return 0;
}

export fn ze_index_status(e: *Engine, out: *engine.IndexStatus) void {
    out.* = e.indexStatus();
}

/// What sweep `i` (0-based) of settings.sweeps searches with: (bandwidth, dictionary grid,
/// method in settings.Method's order).
export fn ze_sweep(e: *Engine, i: u32, out: *[3]u32) void {
    const s = e.set.sweep(i);
    out.* = .{ s.bandwidth, s.dict_grid, @intFromEnum(s.method) };
}

/// Index given cells without touching the stored results: one record per phase per cell
/// (8 f32 each: orientation w x y z, NCC, NMI, the size of the last refinement step that
/// improved the match in radians, and the NMI's distance above chance in chance's standard
/// deviations), phase-major.
export fn ze_index_cells(e: *Engine, cells: [*]const u64, n: usize, out: [*]f32, len: usize) i32 {
    e.cancel.set(false);
    const n_ph = e.phases.items.len;
    if (len != n_ph * n * 8) return failed(e, "index_cells", error.BadLength);
    const recs: []engine.Record = @as([*]engine.Record, @ptrCast(@alignCast(out)))[0 .. n_ph * n];
    e.indexCells(cells[0..n], e.searchOf(), recs) catch |err| return failed(e, "index_cells", err);
    return 0;
}

/// One cell indexed and simulated under the geometry `geo` instead of the one in use, which is
/// left as it is (two pattern centres set side by side): a record per phase into `recs` (8 f32
/// each, as ze_index_cells; the spherical correlation at `bandwidth`, then the refinement) and
/// the best phase's simulation into `sim`, at the reduced size or (`full`) the stored one.
/// Returns that phase.
export fn ze_cell_under(e: *Engine, cell: u64, geo: *const engine.Geometry, bandwidth: u32, full: u32, recs: [*]f32, n_recs: usize, sim: [*]f32, len: usize) i32 {
    e.cancel.set(false);
    const n_ph = e.phases.items.len;
    if (n_ph == 0 or n_recs != n_ph * 8) return failed(e, "cell_under", error.BadLength);
    if (bandwidth < 8 or bandwidth > 256) return failed(e, "cell_under", error.BadSetting);
    const was = e.geo_home orelse e.geo;
    const g = asGiven(e, geo, &was);
    const rs = @as([*]engine.Record, @ptrCast(@alignCast(recs)))[0..n_ph];
    const p = e.cellUnder(cell, g, bandwidth, e.viewLevel(full != 0), rs, sim[0..len]) catch |err| return failed(e, "cell_under", err);
    return @intCast(p);
}

/// ze_index_cells with the search given instead of the settings': `method` in
/// settings.Method's order, the spherical correlation's bandwidth, the dictionary's grid.
export fn ze_index_cells_by(e: *Engine, cells: [*]const u64, n: usize, method: u32, bandwidth: u32, dict_grid: u32, out: [*]f32, len: usize) i32 {
    e.cancel.set(false);
    const n_ph = e.phases.items.len;
    if (len != n_ph * n * 8) return failed(e, "index_cells", error.BadLength);
    if (method >= @typeInfo(@FieldType(engine.Search, "method")).@"enum".fields.len or bandwidth < 8 or bandwidth > 256 or dict_grid < 2 or dict_grid > 200) return failed(e, "index_cells", error.BadSetting);
    const recs: []engine.Record = @as([*]engine.Record, @ptrCast(@alignCast(out)))[0 .. n_ph * n];
    e.indexCells(cells[0..n], .{ .method = @enumFromInt(method), .bandwidth = bandwidth, .dict_grid = dict_grid }, recs) catch |err| return failed(e, "index_cells", err);
    return 0;
}

/// Results per map cell (row-major), by kind: 0 orientations (4 f32 per cell: w, x, y, z),
/// 1 NCC, 2 NMI (f32), 3 phase (i32, −1: not indexed), 4 Bunge angles (3 f32, radians: those of
/// the stored quaternions, each in its phase's fundamental zone),
/// 5 the NMI's distance above chance (f32, standard deviations), 6 the sweep that found an
/// accepted match (i32, −1: none). Returns the number of values written.
export fn ze_results(e: *Engine, kind: u32, out: [*]u8, len: usize) i64 {
    const n = e.res.ncc.len;
    const src: []const u8 = switch (kind) {
        0 => std.mem.sliceAsBytes(e.res.quat),
        1 => std.mem.sliceAsBytes(e.res.ncc),
        2 => std.mem.sliceAsBytes(e.res.nmi),
        3 => std.mem.sliceAsBytes(e.res.phase),
        5 => std.mem.sliceAsBytes(e.res.z),
        6 => std.mem.sliceAsBytes(e.res.sweep),
        4 => {
            if (len < n * 12) return failed(e, "results", error.BufferTooSmall);
            const o: []f32 = @as([*]f32, @ptrCast(@alignCast(out)))[0 .. 3 * n];
            for (0..n) |i| {
                const q = e.res.quat[4 * i ..][0..4];
                const ph = e.res.phase[i];
                if (ph < 0) {
                    for (0..3) |k| o[3 * i + k] = 0;
                    continue;
                }
                const b = rot.toBunge(.{ q[0], q[1], q[2], q[3] });
                for (0..3) |k| o[3 * i + k] = @floatCast(b[k]);
            }
            return @intCast(3 * n);
        },
        else => return failed(e, "results", error.UnknownKind),
    };
    if (len < src.len) return failed(e, "results", error.BufferTooSmall);
    @memcpy(out[0..src.len], src);
    return @intCast(src.len / 4);
}

/// A map as RGBA8, rows × cols: kind 0–2 inverse pole figure of sample x, y, z; 3 NCC;
/// 4 NMI; 5 phase; 6 the NMI's distance above chance; 7 the sweep that accepted each cell.
export fn ze_map(e: *Engine, kind: u32, out: [*]u8, len: usize) i32 {
    output.map(e, kind, out[0..len]) catch |err| return failed(e, "map", err);
    return 0;
}

/// The key to a phase's inverse pole figure colours, as the settings have them (ipf_colors), as
/// RGBA8, size × size: the directions that stand for all the
/// others, in stereographic projection with the crystal's x to the right, transparent outside
/// them. `lower` = 0 gives their part in the upper hemisphere ([001] at the origin), 1 their
/// part in the lower one, which only some keys have (output.ipfKey). `box` receives the part's
/// bounding box in the projection (x0, y0, x1, y1; all zero where there is none), drawn from
/// the image's lower left corner at (size − 1) / its longer side pixels per unit, and then the
/// two azimuths, in degrees, of a wedge about the c axis (NaN for the cubic classes' polygons).
export fn ze_ipf_key(e: *Engine, phase: u32, size: u32, lower: u32, out: [*]u8, len: usize, box: *[6]f32) i32 {
    if (phase >= e.phases.items.len) return failed(e, "ipf_key", error.NoSuchPhase);
    const key = e.ipfKeyOf(phase);
    output.ipfKey(&key, lower != 0, size, out[0..len], box) catch |err| return failed(e, "ipf_key", err);
    return 0;
}

/// The results as a text file: kind 0 EDAX .ang, 1 HKL .ctf. Returns the size; the bytes are
/// written when cap suffices.
export fn ze_export(e: *Engine, kind: u32, buf: ?[*]u8, cap: usize) i64 {
    const text = output.exportText(e, kind) catch |err| return failed(e, "export", err);
    defer e.gpa.free(text);
    if (buf) |b| if (cap >= text.len) @memcpy(b[0..text.len], text);
    return @intCast(text.len);
}

/// The results as an Oxford .h5oina made from the acquisition the scan was opened from
/// (h5oina.zig). With a null buf it makes the file and returns its size, holding it for the
/// next call, which copies it into buf (when cap suffices) and lets it go.
export fn ze_export_h5oina(e: *Engine, buf: ?[*]u8, cap: usize) i64 {
    if (buf == null or e.export_held.len == 0) {
        e.gpa.free(e.export_held);
        e.export_held = &.{};
        e.export_held = @import("h5oina.zig").write(e) catch |err| return failed(e, "export_h5oina", err);
    }
    const n = e.export_held.len;
    if (buf) |b| {
        if (cap < n) return failed(e, "export_h5oina", error.BufferTooSmall);
        @memcpy(b[0..n], e.export_held);
        e.gpa.free(e.export_held);
        e.export_held = &.{};
    }
    return @intCast(n);
}

/// The results with the patterns as a kikuchipy h5ebsd file (kikuchipy_h5ebsd.zig), but for
/// the patterns, which go at its end (ze_export_h5ebsd_patterns). With a null buf it makes it
/// and returns its size, holding it for the next call, which copies it into buf (when cap
/// suffices) and lets it go.
export fn ze_export_h5ebsd(e: *Engine, buf: ?[*]u8, cap: usize) i64 {
    if (buf == null or e.export_held.len == 0) {
        e.gpa.free(e.export_held);
        e.export_held = &.{};
        e.export_held = @import("kikuchipy_h5ebsd.zig").head(e) catch |err| return failed(e, "export_h5ebsd", err);
    }
    const n = e.export_held.len;
    if (buf) |b| {
        if (cap < n) return failed(e, "export_h5ebsd", error.BufferTooSmall);
        @memcpy(b[0..n], e.export_held);
        e.gpa.free(e.export_held);
        e.export_held = &.{};
    }
    return @intCast(n);
}

/// The kikuchipy h5ebsd file's patterns [first, first + count) as the scan stores them, to
/// follow its head and each other. Returns their size; they are read into buf when cap
/// suffices.
export fn ze_export_h5ebsd_patterns(e: *Engine, first: u64, count: u64, buf: ?[*]u8, cap: usize) i64 {
    const k = @import("kikuchipy_h5ebsd.zig");
    const n = count * (k.patternBytes(e) catch |err| return failed(e, "export_h5ebsd", err));
    if (buf) |b| {
        if (cap < n) return failed(e, "export_h5ebsd", error.BufferTooSmall);
        k.patterns(e, first, count, b[0..@intCast(n)]) catch |err| return failed(e, "export_h5ebsd", err);
    }
    return @intCast(n);
}

fn frameJson(w: *std.Io.Writer, f: convention.Frame) !void {
    try w.writeAll("{\"axes\":");
    try std.json.Stringify.value(f.axes, .{}, w);
    try w.print(",\"active\":{},\"crystal\":\"{s}\",\"text\":", .{ f.active, @tagName(f.crystal) });
    var line: [256]u8 = undefined;
    var lw = std.Io.Writer.fixed(&line);
    try f.describe(&lw);
    try std.json.Stringify.value(lw.buffered(), .{}, w);
    try w.writeByte('}');
}

/// The frame a maker's orientations are in, found against the results (convention.zig): from
/// `euler` (Bunge, radians, 3 per map cell) and `phase` (a label per cell, negative: not
/// indexed), or with null the scan file's own. Writes JSON (under 1 KB) into buf and returns its
/// length: the frame, how well it holds, and whether the exports took it.
export fn ze_identify_frame(e: *Engine, euler: ?[*]const f64, phase: ?[*]const i32, n: u64, buf: [*]u8, cap: usize) i64 {
    const ref: ?convention.Reference = if (euler) |eu| blk: {
        const ph = phase orelse return failed(e, "identify_frame", error.MissingPhases);
        const m: usize = @intCast(n);
        break :blk .{ .euler = eu[0 .. 3 * m], .phase = ph[0..m] };
    } else null;
    const got = e.identifyFrame(ref) catch |err| return failed(e, "identify_frame", err);
    const f = got.found;
    var out: std.Io.Writer.Allocating = .init(e.gpa);
    defer out.deinit();
    const w = &out.writer;
    (blk: {
        w.writeAll("{\"frame\":") catch |err| break :blk err;
        frameJson(w, f.frame) catch |err| break :blk err;
        w.print(",\"cells\":{d},\"within\":{d},\"median_deg\":{d},\"runner_up_deg\":{d},\"installed\":{},\"misorientation_cells\":{d},\"misorientation\":", .{ f.cells, f.within, f.median_deg, f.runner_up_deg, got.installed, f.misorientation_cells }) catch |err| break :blk err;
        std.json.Stringify.value(f.misorientation, .{}, w) catch |err| break :blk err;
        w.writeAll(",\"misorientation_rows\":") catch |err| break :blk err;
        std.json.Stringify.value(f.misorientation_rows, .{}, w) catch |err| break :blk err;
        w.writeAll(",\"misorientation_cols\":") catch |err| break :blk err;
        std.json.Stringify.value(f.misorientation_cols, .{}, w) catch |err| break :blk err;
        w.writeAll(",\"matched\":") catch |err| break :blk err;
        std.json.Stringify.value(f.matched[0..@min(e.phases.items.len, convention.max_phases)], .{}, w) catch |err| break :blk err;
        w.writeByte('}') catch |err| break :blk err;
    }) catch |err| return failed(e, "identify_frame", err);
    const text = out.written();
    if (cap < text.len) return failed(e, "identify_frame", error.BufferTooSmall);
    @memcpy(buf[0..text.len], text);
    return @intCast(text.len);
}

/// The orientations the scan file stores from its maker's indexing, as it stores them (scan.zig
/// storedOrientations): Bunge angles (radians, 3 per map cell) into `euler` and a phase label
/// per cell (−1: not indexed) into `phase`, n cells each. Returns 1, or 0 when the file stores
/// none.
export fn ze_stored_orientations(e: *Engine, euler: [*]f64, phase: [*]i32, n: u64) i32 {
    const s = switch (e.source) {
        .file => |s| s,
        else => return 0,
    };
    var got = (s.storedOrientations(e.gpa) catch |err| return failed(e, "stored_orientations", err)) orelse return 0;
    defer got.deinit(e.gpa);
    if (got.phase.len != n) return failed(e, "stored_orientations", error.BadLength);
    @memcpy(euler[0 .. 3 * got.phase.len], got.euler);
    @memcpy(phase[0..got.phase.len], got.phase);
    return 1;
}

/// The convention the .ctf and .h5oina write orientations in, as JSON (axes, active, crystal and a
/// line describing it); returns its length (copied when cap suffices).
export fn ze_frame(e: *Engine, buf: [*]u8, cap: usize) usize {
    var line: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&line);
    frameJson(&w, e.convention) catch return 0;
    const text = w.buffered();
    @memcpy(buf[0..@min(cap, text.len)], text[0..@min(cap, text.len)]);
    return text.len;
}

/// Set the convention the .ctf and .h5oina write in: JSON as `ze_frame` gives it (axes, active,
/// crystal; others ignored), or empty for the engine's own.
export fn ze_set_frame(e: *Engine, json: [*]const u8, len: usize) i32 {
    if (len == 0) {
        e.convention = .{};
        return 0;
    }
    const parsed = std.json.parseFromSlice(convention.Frame, e.gpa, json[0..len], .{ .ignore_unknown_fields = true }) catch |err| return failed(e, "set_frame", err);
    defer parsed.deinit();
    if (!parsed.value.valid()) return failed(e, "set_frame", error.InvalidFrame);
    e.convention = parsed.value;
    return 0;
}

/// An orientation as the results store one: `q` is replaced by its representative in the
/// phase's fundamental zone (the equivalent of the smallest rotation, among those the proper
/// rotations its master obeys give, about the master's own axes), and `euler` receives that
/// quaternion's Bunge angles, radians.
export fn ze_reduce(e: *Engine, phase: u32, q: *[4]f32, euler: *[3]f64) void {
    const ops: []const rot.Quat = if (phase < e.phases.items.len) e.phases.items[phase].master.rotations() else sym.operators(.c1);
    const r = sym.toFz(.{ q[0], q[1], q[2], q[3] }, ops);
    for (0..4) |k| q[k] = @floatCast(r[k]);
    euler.* = rot.toBunge(r);
}

/// Smallest rotation between two orientations under a phase's symmetry (the proper rotations
/// its master obeys, about its own axes), radians.
export fn ze_disorientation(e: *Engine, phase: u32, a: *const [4]f32, b: *const [4]f32) f64 {
    const ops: []const rot.Quat = if (phase < e.phases.items.len) e.phases.items[phase].master.rotations() else sym.operators(.c1);
    return sym.disorientation(.{ a[0], a[1], a[2], a[3] }, .{ b[0], b[1], b[2], b[3] }, ops);
}

// ── tests and profiling ──

/// Build a compute pipeline from WGSL source (tests/check_shaders.py): 0 when it builds, else
/// the length of the compiler's message written to msg (at least 1). Native only (−1 on the web).
export fn ze_compile_wgsl(e: *Engine, code: [*]const u8, code_len: usize, entry: [*]const u8, entry_len: usize, msg: [*]u8, cap: usize) i32 {
    if (comptime gpu_mod.is_web) {
        return -1;
    } else {
        _ = e.g.dev.createPipeline(code[0..code_len], entry[0..entry_len]) catch {
            const m = e.g.dev.failMessage();
            const src = if (m.len > 0) m else "failed";
            const n = @min(src.len, cap);
            @memcpy(msg[0..n], src[0..n]);
            _ = e.g.dev.takeError();
            return @intCast(@max(n, 1));
        };
        return 0;
    }
}

/// The WGSL of a shader module by index (the same text the engine compiles); returns its
/// length, 0 past the last module. `name` receives the module's name.
export fn ze_shader(index: u32, name: [*]u8, name_cap: usize, buf: ?[*]u8, cap: usize) usize {
    const shaders = @import("shaders");
    inline for (shaders.modules, 0..) |m, i| {
        if (i == index) {
            const nm: []const u8 = m[0];
            const code: []const u8 = m[1];
            const k = @min(nm.len, name_cap - 1);
            @memcpy(name[0..k], nm[0..k]);
            name[k] = 0;
            if (buf) |b| if (cap >= code.len) @memcpy(b[0..code.len], code);
            return code.len;
        }
    }
    return 0;
}

/// GPU traffic since the last call: dispatches, submits, reads, waits (round trips).
export fn ze_gpu_counts(e: *Engine, out: *[4]u32) void {
    const c = e.g.countsTake();
    out.* = .{ c.dispatches, c.submits, c.reads, c.waits };
}

/// Time every dispatch on the GPU from now on (native; 0 when unavailable).
export fn ze_profile(e: *Engine, on: u32) i32 {
    return @intFromBool(e.g.setProfile(on != 0));
}

/// GPU time per pipeline since the last call, slowest first, as text; returns its length.
export fn ze_profile_report(e: *Engine, buf: [*]u8, cap: usize) usize {
    return e.g.profileReport(buf[0..cap]);
}
