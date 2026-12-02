//! Every option of the pipeline, with the app's defaults. Front ends set them with a JSON
//! object (ze_configure): keys are these field names, enums are their names as strings; absent
//! keys keep their current value. A new option goes here first; both front ends pick it up by
//! name. The detector geometry is not an option: it is the engine's state (geometry.zig), set
//! from the scan file, by hand, or by the fits.
const std = @import("std");

pub const Static = enum { none, average, file };
pub const Background = enum { none, subtract, divide };
pub const Method = enum { spherical, dictionary, pca, @"2dtpca", directions };
/// What the sweeps before the last search with: the last one's method, or one of their own.
pub const SweepMethod = enum { same, spherical, dictionary, pca, @"2dtpca", directions };
pub const PhaseBy = enum { nmi, ncc };
/// How the fit patterns' scores under the candidate pattern centres become one choice.
pub const PcVote = enum { ballots, mean };
/// The transformation a plane of source points is fitted as (plane.zig).
pub const PlaneKind = enum { affine, projective };
/// Which sample frame the orientations are in once a plane is fitted.
pub const PlaneFrame = enum { nominal, follow };
/// How the measured source points are weighed in the plane's fit.
pub const PlaneWeights = enum { equal, information };
/// How the plane's numbers are found: from all the fit patterns at once, each one's orientation
/// following (`joint`), or through each pattern's own source point (`points`).
pub const PlaneMethod = enum { joint, points };
/// How the plane fit samples the master pattern.
pub const Interp = enum { bilinear, bicubic, keys6 };
/// How inverse pole figure colours are assigned (sym.Colors).
pub const IpfColors = @import("sym.zig").Colors;
/// Which stages work on patterns at their stored size rather than the reduced one.
pub const FullResolution = enum { none, scores, refine };
/// Which patterns are read from a file that stores two kinds side by side.
pub const StoredPatterns = enum { processed, unprocessed };

pub const Settings = struct {
    // ── scan ──
    /// Map shape and pattern size for files that do not record them (raw streams); 0: as the
    /// file says.
    map_rows: u32 = 0,
    map_cols: u32 = 0,
    pattern_height: u32 = 0,
    pattern_width: u32 = 0,
    /// Which patterns are read from a file that stores two kinds side by side (an Oxford
    /// acquisition's Processed and Unprocessed Patterns): processed, as the acquisition
    /// prepared them, or unprocessed, the detector's own values (with their own static
    /// background). A file with one kind is read as it is. Taken when a scan is opened.
    stored_patterns: StoredPatterns = .processed,
    /// Which way the beam moves on the sample as the map index grows, in the sample frame the
    /// detector geometry is given in (x down the tilted surface toward the detector, y along
    /// the detector's columns): +1 or −1 along y for a column step, along x for a row step.
    /// −1, −1 is kikuchipy's convention (rows run up the slope, away from the detector).
    scan_x_sign: i32 = -1,
    scan_y_sign: i32 = -1,
    /// Region of the map to index, in map cells (0 width or height: the whole map).
    roi_x: u32 = 0,
    roi_y: u32 = 0,
    roi_w: u32 = 0,
    roi_h: u32 = 0,

    // ── a toy scan (Engine.synthesize) ──
    /// A scan made from the phases loaded, with a known answer, for trying things on and for
    /// comparing ways of fitting the geometry. It is simulated under the geometry as it stands
    /// when it is made (pattern centre, tilts, detector rotation, pixel size and steps: those
    /// are its true geometry, and the beam travels across it as they say).
    ///
    /// The microstructure, drawn from toy_seed: a map of toy_rows × toy_cols cells cut into
    /// toy_grains grains (each cell belongs to the nearest of that many points scattered over
    /// the map; 1 is a single crystal, as many as there are cells is an orientation per cell),
    /// every grain with an orientation and a phase drawn at random.
    toy_seed: u32 = 1,
    toy_rows: u32 = 48,
    toy_cols: u32 = 64,
    toy_grains: u32 = 24,
    /// Within a grain, every cell is rotated from the grain's orientation by a small random
    /// rotation of this root-mean-square angle, degrees (0: a grain has one orientation).
    toy_spread_deg: f64 = 0,
    /// The share of cells that hold no crystal at all (a pore, a scratch): their patterns are
    /// the background alone, and their true phase is −1.
    toy_blank: f64 = 0,
    /// The patterns' size, pixels.
    toy_height: u32 = 60,
    toy_width: u32 = 60,
    /// The detector: every pixel's intensity is (1 − toy_contrast) × a smooth background +
    /// toy_contrast × the simulated pattern, both scaled to a mean of 1 (the pattern with the
    /// scan's darkest pixel at 0). 1 is the simulation alone; a real detector's patterns are
    /// mostly background. The background is flat, or with toy_background_sigma above 0 a
    /// Gaussian hump over the detector's centre of that sigma (a fraction of its width).
    toy_contrast: f64 = 1,
    toy_background_sigma: f64 = 0,
    /// Shot noise: the intensities are scaled to a mean of toy_counts electrons a pixel and
    /// every pixel is a Poisson draw at its own (its variance is its mean, so fewer counts are
    /// a noisier scan). 0: no noise, the intensities themselves. The draws come from
    /// toy_noise_seed, or from toy_seed when that is 0, so the one microstructure can be
    /// counted again and again.
    toy_counts: f64 = 20,
    toy_noise_seed: u32 = 0,
    /// The beam's spot: a disc of this diameter, in cells. A cell near a grain boundary records
    /// the patterns of every grain its spot covers, each by its share of the disc; its answer
    /// is the grain at its centre. 0: a point, every cell one crystal.
    toy_spot: f64 = 0,
    /// Each cell's intensity scaled by a factor of its own, lognormal of mean 1 with this
    /// spread of its logarithm (as the beam current, the surface and the crystal's channelling
    /// make a real scan's patterns brighter and dimmer). 0: every cell alike.
    toy_brightness_spread: f64 = 0,
    /// The camera: the screen spreads each electron's light by a Gaussian of toy_psf pixels
    /// (0: none); a pixel then reads toy_bias + toy_gain × its light + its row's offset (a
    /// normal draw of toy_row_noise for every row of every pattern, as a camera read line by
    /// line gives) + read noise (a normal draw of toy_read_noise), all in the levels the scan
    /// stores. With toy_bits above 0 the reading is rounded to a whole level and clipped to
    /// 0 .. 2^bits − 1, and stored as 8 or 16-bit integers; 0 keeps it a float.
    toy_psf: f64 = 0,
    toy_gain: f64 = 1,
    toy_bias: f64 = 0,
    toy_row_noise: f64 = 0,
    toy_read_noise: f64 = 0,
    toy_bits: u32 = 0,

    // ── the detector ──
    /// Width of the detector, millimetres: what a scan gets a pixel size from when its file
    /// records none and none is set by hand (geometry.px_um), the width over the pattern's
    /// stored pixels across. 24 mm is 480 pixels of 50 µm, the commonest detector; a 60-pixel
    /// pattern is then taken as binned eight times, 400 µm a pixel.
    detector_width_mm: f64 = 24,

    // ── resolution ──
    /// Patterns are reduced by this factor as they are read, on the CPU: each pixel of the
    /// reduced pattern is the average of the detector area it covers (reduce.zig). A whole
    /// factor is binning; any other is area resampling. The reduced pattern has
    /// floor(size / binning) pixels each way.
    binning: f64 = 1,
    /// What still works on the patterns as stored once they are reduced:
    ///   none    nothing: the fits, the search, the refinement and the scores use the reduced size
    ///   scores  the final scores (NCC, NMI) and with them the choice of phase and acceptance
    ///   refine  the refinement too (and the pose fit, which is one)
    full_resolution: FullResolution = .none,

    // ── the detector's noise ──
    /// The noise of a stored pixel against its mean: variance = noise_a × mean + noise_b, in the
    /// levels the scan stores. Shot noise makes the first term (noise_a is the levels an
    /// electron's worth of signal makes, times the screen's and camera's own excess); read
    /// noise, quantization and a camera's offset the second (an offset d below the signal
    /// makes it −noise_a × d). Set by hand, or 0: the scan's own, measured from it
    /// (Engine.fitNoise; on first need when the transform is on).
    noise_a: f64 = 0,
    noise_b: f64 = 0,
    /// The generalized Anscombe transform (Murtagh, Starck and Bijaoui 1995): every pattern, as
    /// it is read, becomes 2 / a × √(a z + 3a² / 8 + b) (a, b: noise_a and noise_b, divided by
    /// the pixels a reduced pixel averages), whose noise is the same in every pixel whatever
    /// its mean. The averaging, the backgrounds, the filters and the correlation then work on
    /// it. It evens out the noise, but a pattern's bands are a modulation of its background, so
    /// the even noise is not what the correlation needs: on real scans it changes nothing, at
    /// any noise level tried (noise_weights is what weighs the pixels). Nothing before the
    /// noise is known.
    anscombe: bool = false,
    /// Each pixel weighed by the noise, for the correlation that tells the orientation best (a
    /// matched filter). A pattern's bands are a modulation of its background, so once the static
    /// background is taken away a pixel's signal is in proportion to its expected level μ (the
    /// patterns' average there), while its noise variance is a μ + b (the scan's line, times
    /// the pixel's own measured factor): the weight is μ / (a μ + b); μ² / (a μ + b) when the
    /// dynamic background divides; μ / σ(μ) through the Anscombe transform, whose noise is the
    /// same everywhere. Under shot noise alone every pixel weighs the same and nothing changes;
    /// the brighter pixels count for more as read noise takes over. Not under CLAHE, whose
    /// equalization remaps the levels the weights are worked out from, nor in the geometry
    /// fits; indexing and the scores use them. The noise is measured on first need; with none
    /// known, no weights.
    noise_weights: bool = true,
    /// Quads of patterns the noise is measured on (fitNoise): three side by side along a map
    /// row and the middle's neighbour in the next row, their middles on a lattice over the
    /// map; fewer for large patterns.
    noise_quads: u32 = 512,

    // ── averaging with neighbours (before every filter) ──
    /// Non-local pattern averaging (NLPAR; Brewick, Wright and Rowenhorst 2019): each pattern
    /// is replaced by a weighted mean of itself and its neighbours in the map, a neighbour
    /// weighing as much as it looks like the same pattern under other noise.
    nlpar: bool = false,
    /// Neighbours out to this many map cells each way take part in a pass. One pass over 3
    /// cells each way (7 × 7) is the published method, and the default.
    nlpar_radius: u32 = 3,
    /// Passes. 1: the published method, a single averaging. More: each pass works on the
    /// patterns the one before left, with the weights decided anew from them (and from exactly
    /// how much noise is left in each: nlpar.wgsl). A pattern then reaches nlpar_radius ×
    /// nlpar_iterations cells (at most 8), but only through neighbours it resembles at every
    /// step, so a grain a cell or two wide is not averaged into the grains around it, as one
    /// pass over a wide window can do while the weights are still noisy: several passes of
    /// radius 1 in place of one of radius 3.
    nlpar_iterations: u32 = 1,
    /// How fast a neighbour's weight falls as it differs by more than noise explains:
    /// exp(−d / λ²), d counting standard deviations of what noise alone would give. Smaller:
    /// only near-identical neighbours count.
    nlpar_lambda: f64 = 0.7,

    // ── pattern filters (applied in this order) ──
    /// The static background, subtracted: the average of patterns spread over the whole map
    /// (`average`), or the one the file stores (`file`).
    static_background: Static = .average,
    /// How many patterns the average is taken over, on a lattice over the map (all of them
    /// when the map has fewer). 0: every pattern, up to 65 536 (Engine.static_auto).
    static_patterns: u32 = 0,
    /// A Gaussian-blurred copy of each pattern as its own background; the blur's sigma is
    /// dynamic_sigma × the pattern's width.
    dynamic_background: Background = .subtract,
    dynamic_sigma: f64 = 0.15,
    /// Contrast-limited adaptive histogram equalization: clahe_grid × clahe_grid tiles, each
    /// equalized over clahe_bins levels with its histogram clipped at clahe_clip times the
    /// mean bin count.
    clahe: bool = false,
    clahe_grid: u32 = 4,
    clahe_bins: u32 = 64,
    clahe_clip: f64 = 40,
    /// Band pass: the difference of Gaussians of these sigmas, in pixels of the pattern as
    /// stored (so the band is the same on the detector at every binning).
    bandpass: bool = false,
    bp_fine: f64 = 1,
    bp_coarse: f64 = 8,
    /// Circular mask; its radius is mask_radius × half the pattern's smaller side.
    mask: bool = true,
    mask_radius: f64 = 1,

    // ── master patterns ──
    // The master is filtered as the patterns are, on the sphere: CLAHE and the band pass are
    // applied to it whenever they are applied to the patterns, at the sizes the patterns'
    // filters have when a detector pixel is given its angular width.
    /// Angular width of one stored detector pixel, degrees. 0: from the geometry, the pixel at
    /// the pattern centre: 1 / (pcz · pattern height) radians.
    pixel_angle_deg: f64 = 0,
    /// A detector pixel averages the master over its footprint, k × k master pixels (k from
    /// the pixel's solid angle: largest at the pattern centre, smaller towards the edges by
    /// cos^1.5 of the angle off the detector's normal). Each pixel reads the master smoothed by
    /// the Gaussian that makes a sample the average over that footprint, sigma² = (k² − 1) / 12
    /// master pixels (a k × k box's variance less a master pixel's own; none where a pixel is
    /// no larger than a master pixel): the nearest of smoothings a factor √2 apart, as many as
    /// the pattern's pixels span. Off: the master as sampled at pixel centres.
    master_antialias: bool = true,
    /// More smoothing on top, as a sigma in pixels of the pattern being compared (the same on
    /// the detector everywhere: a screen's or a lens's spread). 0: none.
    master_smooth: f64 = 0,

    // ── spherical indexing ──
    /// Harmonic bandwidth L of the correlation when indexing: how fine a detail of the pattern
    /// on the sphere takes part. The orientation grid has the next power of two ≥ 2L − 1
    /// points per 360° (64 for L ≤ 32, 128 for L ≤ 64, 256 for L ≤ 128), and the cost follows
    /// its cube.
    bandwidth: u32 = 64,

    // ── pattern-centre fit ──
    /// Bandwidth of the correlation in the pattern-centre vote (and for the plane fit's starting
    /// orientations). The patterns' surfaces sharpen with it: on the nickel scan the vote lands
    /// within 0.003 of the pattern centre at 64, within 0.002 at 96 at seven times the cost,
    /// and 0.02 to 0.04 off at 32.
    fit_bandwidth: u32 = 64,
    /// Patterns on a fit_grid × fit_grid lattice over the region of interest.
    fit_grid: u32 = 5,
    /// Candidates per axis and the search's half-widths (fractions of the pattern, Bruker
    /// convention), around the current pattern centre.
    pc_steps: u32 = 9,
    pc_span: f64 = 0.1,
    pc_steps_z: u32 = 5,
    pc_span_z: f64 = 0.06,
    /// How a grid's winner is chosen from each fit pattern's own best correlation under every
    /// candidate:
    ///   ballots  every pattern casts a ballot at each of its `pc_top_k` best candidates (those
    ///            scoring at least `pc_gate` × its own best), the ballots are spread by a
    ///            Gaussian of sigma `pc_kde_sigma` (a fraction of the pattern, like the pattern
    ///            centre: the same width on every grid, and never under 0.75 of a candidate
    ///            step), and the densest place wins: where the most patterns agree, whatever
    ///            the patterns that disagree score elsewhere
    ///   mean     the candidate whose scores, averaged over the patterns, are highest
    pc_vote: PcVote = .ballots,
    pc_top_k: u32 = 12,
    pc_gate: f64 = 0.85,
    pc_kde_sigma: f64 = 0.015,
    /// The winner is then refined once to the weighted centre of the ballots within this
    /// distance of it (a fraction of the pattern), and found again among those alone.
    pc_inlier_radius: f64 = 0.04,
    /// A ballot only where a pattern's score is the highest within a cube of this many
    /// candidates a side (non-maximum suppression); 0 or 1: any of its best candidates.
    pc_nms: u32 = 0,
    /// The nearest a candidate may put the detector to the source (z, in pattern heights). Under
    /// it a candidate gets no score: as z falls toward 0 the detector fills the whole
    /// hemisphere, the window's normalization loses its footing, and a search let loose there
    /// runs away after scores that are not correlations.
    pc_z_min: f64 = 0.1,
    /// Searches, each centred on the last one's best with spans × pc_shrink.
    pc_levels: u32 = 3,
    pc_shrink: f64 = 0.35,

    // ── the plane of source points (planefit.zig, plane.zig) ──
    /// The transformation of the scan's indices that the fit patterns' source points are
    /// fitted as: `affine` (nine numbers: the scan a parallelogram on a plane) or
    /// `projective` (eleven: the beam deflected from a pivot onto the tilted sample, so that
    /// the scan's parallels need not stay parallel; its two slopes held near zero unless the
    /// points tell them, plane.slope_prior). Winkelmann et al. 2020; kikuchipy's fit_pc.
    plane_kind: PlaneKind = .affine,
    /// The sample frame orientations are in once a plane is fitted: `nominal` leaves it
    /// where the tilts and the detector's rotation have it; `follow` takes it from the plane
    /// (its normal the plane's, its x along the scan's rows), as kikuchipy sets its sample
    /// tilt from the plane.
    plane_frame: PlaneFrame = .nominal,
    /// How the measured points are weighed: `equal`, each alike (as kikuchipy fits a few
    /// good patterns); `information`, each by how sharply its own pattern tells it (the
    /// curvature of its score over its source's place, its orientation following), which is
    /// what makes many small patterns worth a few large ones: a small pattern tells its
    /// source's distance far better than where it stands across the detector.
    plane_weights: PlaneWeights = .information,
    /// `joint`: the model's numbers (3 for one centre, 5 a tilt line, 9 or 11 the plane) fitted
    /// to all the fit patterns at once, by Gauss–Newton on their mean NCC with each pattern's
    /// orientation profiled out: no pattern ever has a source of its own, so a pattern whose
    /// source and rotation its own features can hardly tell apart adds what it does tell and no
    /// more. `points`: Winkelmann et al.'s and kikuchipy's way, each pattern fitted by itself
    /// over its source and its rotation (six unknowns), then the model through those source points.
    /// `points` by default: on synthetic scans the two are equally accurate, and `joint`'s
    /// points for comparing the models are one step from the model fitted to every pattern,
    /// the held-out ones too, which leans the comparison toward the full model.
    plane_method: PlaneMethod = .points,
    /// The plane's patterns: every plane_stride-th cell each way, no more than
    /// plane_patterns_max (the stride is widened until they are; 0: no such limit).
    plane_stride: u32 = 2,
    plane_patterns_max: u32 = 4096,
    /// A pattern's source may be moved this far from where it starts, in pattern heights; one
    /// that ends at that edge is left out of the plane (kikuchipy's trust region).
    plane_trust: f64 = 0.05,
    /// A measured point further from the fitted plane than this many robust standard
    /// deviations of them all is left out and the plane fitted again. 0: none is.
    plane_outlier: f64 = 4,
    /// Most steps of the patterns' own refinement.
    plane_iters: u32 = 60,
    /// How the plane fit samples the master pattern (indexing and refinement are bilinear):
    ///   bilinear  four texels, with a gradient that is a finite difference a master pixel wide
    ///   bicubic   Catmull–Rom over sixteen texels, with that surface's own derivative: a score
    ///             that is smooth across the master's pixels and a gradient that is exactly
    ///             its slope
    ///   keys6     Keys' six-point kernel over thirty-six texels, an order more accurate
    plane_interp: Interp = .bicubic,
    /// The plane fit's own copy of the master is resampled so that one of its pixels is this
    /// many detector pixels wide at the pattern centre, each new pixel a tent-weighted average
    /// of the master's about it (the sheets are equal-area, so that is an average over the
    /// sphere): the master then holds no detail finer than the patterns can show.
    /// 0: the master as it is. Used when plane_master_auto is off.
    plane_master_px: f64 = 0,
    /// The fit chooses that width itself when it starts: of 0, 0.5, 1, 1.5 and 2 detector
    /// pixels, the one under which its patterns' mean NCC is highest (each with its
    /// orientations settled there). How sharp the patterns are at the scale of a pixel differs
    /// from scan to scan, and so does the width that suits them; the log says which was taken.
    plane_master_auto: bool = true,

    // ── master patterns simulated from a crystal (simulate.zig; ebsdsim's method) ──
    /// The beam's energy (kV) and the sample's tilt (degrees): what the energy model takes,
    /// with the crystal's density and composition, to spread the backscattered electrons over
    /// energy loss and depth.
    sim_voltage_kv: f64 = 20,
    sim_tilt_deg: f64 = 70,
    /// The energy-loss bins' width, keV: each bin is solved at its own voltage and weighted
    /// by the share of electrons the energy model puts in it.
    sim_bin_kev: f64 = 1,
    /// Reflections down to this spacing, nm.
    sim_dmin_nm: f64 = 0.05,
    /// The master's Lambert sheets are 2 · sim_halfw + 1 pixels a side; the directions solved
    /// are those of the point group's fundamental sector.
    sim_halfw: u32 = 500,
    /// The beams of a direction: the reflections whose excitation error, over their coupling
    /// to the others, is least, as many as the direction with the most under sim_c_strong
    /// has (Bethe's criterion); a reflection over sim_c_cutoff is never one, nor one reached
    /// only by double diffraction whose |s| is over sim_dbdiff_cutoff (nm⁻¹).
    sim_c_strong: f64 = 20,
    /// Bethe's weak beams: the reflections after the strong ones whose |s|/coupling is within
    /// this are not solved for but followed by perturbation (their amplitudes from the strong
    /// beams', folded into the strong beams' equations and counted in the intensity). At or
    /// below sim_c_strong: none (but a direction's strong beams past what a direction can solve,
    /// 512, are always followed so).
    sim_c_weak: f64 = 40,
    sim_c_cutoff: f64 = 200,
    sim_dbdiff_cutoff: f64 = 1,
    /// The rank of the depth integral's Krylov subspace (1–16): its columns are the Cayley
    /// steps of one repeated pole, and the integral is solved exactly on them. With
    /// sim_correct, 2–4 already does better than 8 without it.
    sim_rank: u32 = 3,
    /// Correct the subspace's estimate of each intensity by its dual-weighted residual (the
    /// dual taken diagonal off the 30 beams where the residual is largest, exact on them):
    /// the error left is second order, at about the cost of one more intensity pass.
    sim_correct: bool = true,
    /// Energy bins are taken from the least loss up, until one changes the pattern (each
    /// normalized to its range) by less than this, relatively; 0: every bin.
    sim_stop: f64 = 0.01,

    // ── orientation refinement on the detector ──
    refine: bool = true,
    refine_iters: u32 = 8,
    /// Largest rotation one iteration may take, degrees.
    refine_step: f64 = 2,

    // ── phases ──
    /// How the phase is chosen between each phase's best orientation.
    phase_by: PhaseBy = .nmi,
    nmi_bins: u32 = 16,

    // ── maps ──
    /// Inverse pole figure colours (sym.Colors): `classic`; `hue`, white at the sector's centre
    /// and the hue at an even rate round it; `perfect`, the keys of Nolze and Hielscher (2016)
    /// for the Laue class; `perfect_rotation`, theirs for the class's proper rotations, which
    /// tell a direction from its opposite.
    ipf_colors: IpfColors = .perfect,

    // ── indexing ──
    /// How each pattern's orientation is first found, before refinement:
    ///   spherical   the correlation over all orientations, each pattern from its own source
    ///               point
    ///   dictionary  inner products with the simulated patterns of a grid of orientations,
    ///               pixel by pixel, simulated for the source point at the map's centre
    ///   pca         the same dictionary kept as its leading components (learned by Oja's rule
    ///               from a sample of it) and matched in those: the dictionary is simulated
    ///               once, and a comparison costs a component, not a pixel
    ///   2dtpca      the same with 2DTPCA's components (tpca.zig): the t-product's along the
    ///               pattern's width, then along those components, learned from a far smaller
    ///               sample (`tpca_sample`)
    ///   directions  a template per crystal direction at the pattern centre, from a Hopf grid's
    ///               base (hopf.zig), every in-plane angle about the pattern centre at once by
    ///               FFT (directions.zig); each pattern sampled about its own pattern centre
    method: Method = .spherical,
    /// Dictionary: its size. The orientations are a Hopf grid of the phase's rotations
    /// (hopf.zig, Zachary Varley's zxtalori), every orientation modulo them once and never cut at
    /// the zone's boundary, as many as a cubochoric grid of this many points per half edge holds,
    /// (2 · dict_grid + 1)³ / |rotations|: at 50, 43,700 orientations of a cubic phase, 2.2°
    /// apart across the direction and 2.9° along the fibre (the log gives each).
    dict_grid: u32 = 50,
    /// Anti-aliasing of the dictionary in orientation: each entry is the mean of 3 × 3 × 3
    /// simulations spread over its grid step (its orientation and those a third of a step from
    /// it along the grid's three axes and their combinations: two across its direction, one along
    /// its fibre), a box filter before the grid samples, rather than the simulation at its orientation alone. A pattern's orientation
    /// lies anywhere within the step; the mean is the template that correlates best with it on
    /// the whole. On the nickel scan with read noise of 14 levels added (CLAHE on, grid 40) the
    /// best entry found the orientation within 3° for 84 % of the patterns where entries at their
    /// orientation alone found it for 76 %, and the means need a third of the components.
    dict_antialias: bool = true,
    /// Directions: their spacing, degrees. The Hopf grid of the phase's rotations whose mesh is
    /// nearest that spacing is taken (its frequency and count are logged).
    dir_spacing_deg: f64 = 2.5,
    /// Directions: in-plane angles scored about the pattern centre, a power of two (256: 1.4°
    /// apart).
    dir_angles: u32 = 256,
    /// Directions: the angular frequencies of each ring about the pattern centre kept, 0 … this
    /// (below half the in-plane angles). Finer detail far from the pattern centre needs more;
    /// the cost grows in proportion.
    dir_frequencies: u32 = 64,
    /// Patterns read and indexed per step.
    batch: u32 = 256,

    // ── how the work is cut up (speed only: the orientations found do not depend on these) ──
    // The defaults suit every GPU reasonably. `tune` measures this machine and this scan and
    // sets `batch` above, `refine_pixels` and the two workgroup sizes to what runs fastest.
    /// Memory the correlation's spectra may take per dispatch, MiB: how many patterns of a
    /// batch are correlated at once.
    tile_mb: u32 = 256,
    /// Pixels of a pattern that one GPU invocation adds up in refinement (at most: orientation
    /// refinement rounds a pattern's share of invocations up to whole workgroups of
    /// `wg_refine`). Fewer: more invocations at once, and more partial sums to gather.
    refine_pixels: u32 = 64,
    /// Invocations per workgroup of the kernels built on the line FFT (the correlation's
    /// spectrum and transforms) and of refinement's sums: powers of two from 16 to 256. Each
    /// other value is one more compile of those kernels on this machine.
    wg_fft: u32 = 64,
    wg_refine: u32 = 64,

    // ── sweeps ──
    /// Passes over the region. With more than one, the first is cheap (a low bandwidth or a
    /// coarse dictionary) and each later one costs more and takes only the patterns no earlier
    /// one indexed acceptably; the last runs at `bandwidth` / `dict_grid`. 1: one pass.
    sweeps: u32 = 1,
    /// The first sweep's bandwidth and dictionary grid; the ones between it and the last are
    /// spaced by equal ratios.
    sweep_bandwidth: u32 = 32,
    sweep_dict_grid: u32 = 20,
    /// What the sweeps before the last search with (`same`: as the last does, `method`). A
    /// cheap search first and the spherical correlation for what it leaves is the usual mix.
    sweep_method: SweepMethod = .same,
    /// Components kept of a dictionary for `pca`, coefficients for `2dtpca` (k × p, k = p =
    /// the square root when given). 0: as many as hold 98 % of the dictionary's variance, at most
    /// 1024 for PCA and 2048 for 2DTPCA (fewer when the device's largest buffer cannot hold that
    /// many for every entry); for 2DTPCA, k holds 99 % in the first stage and p the rest. 2DTPCA
    /// holds less in as many coefficients (91 % in 32 × 32 of a grid of 50 where PCA's 1024 hold
    /// 97 %), and its learning costs about the same for any number. Each entry is a unit pattern,
    /// so the share its components keep is the share of its pattern; a match lost in what is
    /// left is lost to noise first.
    pca_components: u32 = 0,
    /// Passes of Oja's rule over the sample of the dictionary the components are learned from
    /// (8192 entries, or 8 per component when more).
    pca_epochs: u32 = 2,
    /// Dictionary entries 2DTPCA's components are learned from (the first of its shuffled
    /// order). A frequency's covariance is over a pattern's rows (or its width), not its pixels,
    /// so a few hundred estimate it.
    tpca_sample: u32 = 512,
    /// A match is accepted, and its pattern left out of later sweeps, when its normalized mutual
    /// information with its simulation is at least `accept_nmi`: an absolute threshold, the
    /// same for every pattern. 0: the threshold comes from a calibration instead, made once for
    /// the scan and also the same for every pattern: a sample of the region's patterns is
    /// scored against simulations at random orientations, and the threshold is that chance
    /// level plus `accept_z` times its spread (the log says what NMI that is). z in the results
    /// is the NMI on that scale.
    accept_nmi: f64 = 0,
    accept_z: f64 = 15,
    /// … and when its refinement had settled: when the last step that improved it rotated the
    /// crystal by no more than this, degrees. A match whose iterations ran out on the way is
    /// left for the next sweep, which starts it closer.
    accept_step_deg: f64 = 0.2,

    /// Apply a JSON object of overrides. Unknown keys are an error (so typos are caught).
    pub fn apply(self: *Settings, gpa: std.mem.Allocator, json: []const u8) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.ExpectedObject,
        };
        var next = self.*;
        var it = obj.iterator();
        outer: while (it.next()) |kv| {
            inline for (@typeInfo(Settings).@"struct".fields) |f| {
                if (std.mem.eql(u8, kv.key_ptr.*, f.name)) {
                    @field(next, f.name) = try std.json.parseFromValueLeaky(f.type, gpa, kv.value_ptr.*, .{});
                    continue :outer;
                }
            }
            return error.UnknownSetting;
        }
        try next.check();
        self.* = next;
    }

    /// Reject values the pipeline cannot run with (rather than clamping them silently).
    pub fn check(self: *const Settings) !void {
        if (!(self.binning >= 1 and self.binning <= 64)) return error.BadSetting;
        if (self.bandwidth < 8 or self.bandwidth > 256 or self.fit_bandwidth < 8 or self.fit_bandwidth > 256) return error.BadSetting;
        if (self.clahe_grid < 1 or self.clahe_grid > 16 or self.clahe_bins < 2 or self.clahe_bins > 256 or !(self.clahe_clip > 0)) return error.BadSetting;
        if (self.fit_grid < 1 or self.fit_grid > 31) return error.BadSetting;
        if (!(self.detector_width_mm > 0)) return error.BadSetting;
        if (self.plane_stride < 1 or self.plane_iters < 1 or !(self.plane_trust > 0) or !(self.plane_outlier >= 0)) return error.BadSetting;
        if (!(self.plane_master_px >= 0)) return error.BadSetting;
        if (self.pc_steps < 1 or self.pc_steps > 65 or self.pc_steps_z < 1 or self.pc_steps_z > 65) return error.BadSetting;
        if (self.pc_levels < 1 or self.pc_levels > 8) return error.BadSetting;
        if (!(self.pc_z_min >= 0)) return error.BadSetting;
        if (self.toy_rows < 1 or self.toy_rows > 4096 or self.toy_cols < 1 or self.toy_cols > 4096 or self.toy_grains < 1) return error.BadSetting;
        if (self.toy_height < 8 or self.toy_height > 1024 or self.toy_width < 8 or self.toy_width > 1024) return error.BadSetting;
        if (!(self.toy_spread_deg >= 0) or !(self.toy_blank >= 0 and self.toy_blank <= 1) or !(self.toy_contrast > 0 and self.toy_contrast <= 1) or !(self.toy_background_sigma >= 0)) return error.BadSetting;
        if (!(self.toy_counts >= 0 and self.toy_counts <= 1e6)) return error.BadSetting;
        if (!(self.toy_spot >= 0 and self.toy_spot <= 16) or !(self.toy_brightness_spread >= 0 and self.toy_brightness_spread <= 2)) return error.BadSetting;
        if (!(self.toy_psf >= 0 and self.toy_psf <= 10) or !(self.toy_gain > 0 and self.toy_gain <= 1e4) or !(@abs(self.toy_bias) <= 1e6)) return error.BadSetting;
        if (!(self.toy_row_noise >= 0 and self.toy_row_noise <= 1e6) or !(self.toy_read_noise >= 0 and self.toy_read_noise <= 1e6) or self.toy_bits > 16) return error.BadSetting;
        if (!(self.noise_a >= 0 and self.noise_a <= 1e9) or !(@abs(self.noise_b) <= 1e12) or self.noise_quads < 8 or self.noise_quads > 65536) return error.BadSetting;
        if (self.pc_top_k < 1 or self.pc_top_k > 256 or !(self.pc_gate >= 0 and self.pc_gate <= 1) or !(self.pc_kde_sigma > 0 and self.pc_kde_sigma <= 1) or !(self.pc_inlier_radius > 0) or self.pc_nms > 9) return error.BadSetting;
        if (self.nmi_bins < 2 or self.nmi_bins > 32) return error.BadSetting;
        if (self.batch < 1 or self.batch > 4096) return error.BadSetting;
        for ([_]u32{ self.wg_fft, self.wg_refine }) |wg| {
            if (wg < 16 or wg > 256 or !std.math.isPowerOfTwo(wg)) return error.BadSetting;
        }
        if (self.tile_mb < 8 or self.tile_mb > 8192 or self.refine_pixels < 8 or self.refine_pixels > 65536) return error.BadSetting;
        if (self.dict_grid < 2 or self.dict_grid > 200) return error.BadSetting;
        if (self.sweeps < 1 or self.sweeps > 6) return error.BadSetting;
        if ((self.pca_components != 0 and (self.pca_components < 4 or self.pca_components > 2048)) or self.pca_epochs < 1 or self.pca_epochs > 16) return error.BadSetting;
        if (self.tpca_sample < 16 or self.tpca_sample > 65536) return error.BadSetting;
        if (!(self.dir_spacing_deg >= 0.5 and self.dir_spacing_deg <= 15)) return error.BadSetting;
        if (self.dir_angles < 64 or self.dir_angles > 1024 or (self.dir_angles & (self.dir_angles - 1)) != 0) return error.BadSetting;
        if (self.dir_frequencies < 8 or 2 * self.dir_frequencies >= self.dir_angles) return error.BadSetting;
        if (self.sweep_bandwidth < 8 or self.sweep_bandwidth > 256 or self.sweep_dict_grid < 2 or self.sweep_dict_grid > 200) return error.BadSetting;
        if (self.nlpar_radius < 1 or self.nlpar_iterations < 1 or self.nlpar_radius * self.nlpar_iterations > 8 or !(self.nlpar_lambda > 0)) return error.BadSetting;
        if (@abs(self.scan_x_sign) != 1 or @abs(self.scan_y_sign) != 1) return error.BadSetting;
        if (!(self.mask_radius > 0) or !(self.dynamic_sigma > 0) or !(self.bp_fine >= 0) or !(self.bp_coarse > self.bp_fine)) return error.BadSetting;
        if (!(self.pixel_angle_deg >= 0) or !(self.master_smooth >= 0) or !(self.accept_step_deg > 0) or !(self.accept_nmi >= 0 and self.accept_nmi <= 1)) return error.BadSetting;
        if (!(self.sim_voltage_kv > 0) or !(self.sim_bin_kev > 0) or !(self.sim_dmin_nm > 0) or !(self.sim_tilt_deg >= 0 and self.sim_tilt_deg <= 90)) return error.BadSetting;
        if (self.sim_halfw < 8 or self.sim_halfw > 2000 or self.sim_rank < 1 or self.sim_rank > 16) return error.BadSetting;
        if (!(self.sim_c_strong > 0) or !(self.sim_c_weak >= 0) or !(self.sim_c_cutoff >= self.sim_c_strong) or !(self.sim_dbdiff_cutoff >= 0) or !(self.sim_stop >= 0)) return error.BadSetting;
    }

    /// Bandwidth and dictionary grid of sweep `i` of `sweeps`: the first sweep's values, the
    /// last's (`bandwidth`, `dict_grid`), and equal ratios between.
    pub fn sweep(self: *const Settings, i: u32) struct { bandwidth: u32, dict_grid: u32, method: Method } {
        if (self.sweeps <= 1 or i + 1 >= self.sweeps) return .{ .bandwidth = self.bandwidth, .dict_grid = self.dict_grid, .method = self.method };
        const method: Method = switch (self.sweep_method) {
            .same => self.method,
            .spherical => .spherical,
            .dictionary => .dictionary,
            .pca => .pca,
            .@"2dtpca" => .@"2dtpca",
            .directions => .directions,
        };
        const f = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(self.sweeps - 1));
        const between = struct {
            fn of(a: u32, b: u32, t: f64) u32 {
                const x: f64 = @floatFromInt(a);
                const y: f64 = @floatFromInt(b);
                return @intFromFloat(@round(x * std.math.pow(f64, y / x, t)));
            }
        }.of;
        return .{ .bandwidth = between(self.sweep_bandwidth, self.bandwidth, f), .dict_grid = between(self.sweep_dict_grid, self.dict_grid, f), .method = method };
    }

    /// The settings as JSON (caller frees).
    pub fn toJson(self: *const Settings, gpa: std.mem.Allocator) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(gpa);
        errdefer out.deinit();
        try std.json.Stringify.value(self.*, .{}, &out.writer);
        return out.toOwnedSlice();
    }
};

test "apply" {
    var s: Settings = .{};
    try s.apply(std.testing.allocator, "{\"bandwidth\":88,\"clahe\":true,\"method\":\"dictionary\",\"static_background\":\"file\",\"binning\":2.5}");
    try std.testing.expectEqual(@as(u32, 88), s.bandwidth);
    try std.testing.expect(s.clahe);
    try std.testing.expectEqual(Method.dictionary, s.method);
    try std.testing.expectEqual(Static.file, s.static_background);
    try std.testing.expectEqual(@as(f64, 2.5), s.binning);
    try std.testing.expectError(error.InvalidEnumTag, s.apply(std.testing.allocator, "{\"full_resolution\":\"all\"}"));
    try std.testing.expectError(error.UnknownSetting, s.apply(std.testing.allocator, "{\"nope\":1}"));
    // a rejected value leaves the settings as they were
    try std.testing.expectError(error.BadSetting, s.apply(std.testing.allocator, "{\"bandwidth\":4,\"binning\":2}"));
    try std.testing.expectEqual(@as(f64, 2.5), s.binning);
    const j = try s.toJson(std.testing.allocator);
    defer std.testing.allocator.free(j);
    try std.testing.expect(std.mem.indexOf(u8, j, "\"method\":\"dictionary\"") != null);
}

test "sweeps climb to the final bandwidth and dictionary" {
    var s: Settings = .{ .sweeps = 3, .sweep_bandwidth = 32, .bandwidth = 128, .sweep_dict_grid = 10, .dict_grid = 40 };
    try std.testing.expectEqual(@as(u32, 32), s.sweep(0).bandwidth);
    try std.testing.expectEqual(@as(u32, 64), s.sweep(1).bandwidth);
    try std.testing.expectEqual(@as(u32, 128), s.sweep(2).bandwidth);
    try std.testing.expectEqual(@as(u32, 20), s.sweep(1).dict_grid);
    s.sweeps = 1;
    try std.testing.expectEqual(@as(u32, 128), s.sweep(0).bandwidth);
}
