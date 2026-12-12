# Changelog

What changed in each release, newest first. Work lands under an **Unreleased** heading; a release renames that
heading to the version and date, and the release workflow publishes the section as the release's
notes.

## Unreleased

### Changed

- **The simulator's tests need nothing outside the repository.** Those that held the scattering factors, the energy model's bins and the sectors' sizes to ebsdsim's numbers are replaced by checks against what each rests on. The elastic scattering factors are Doyle and Turner's relativistic Hartree–Fock table, which Weickenmeier and Kohl fitted (Acta Cryst. A24 (1968) 390): fourteen atoms, He to U, to sin θ / λ = 2 Å⁻¹, within 3 % and 0.5 % on average. Each energy bin's depth is the free flight from an electron's last elastic event, β = 0.982 / λ_el with the screened Rutherford path the Monte Carlo used (1.8 % on average); electrons lose less in heavier crystals, at steeper tilts and from slower beams; and wider bins keep the network's electrons and depths. Every point group's sector holds an equivalent of every direction and is 1/|G| of the sphere. The scattering factor's comments gave its lengths in nm; they are Å.

### Fixed

- **An `.h5oina` lists the engine's phases alone.** The header's `Phases` were the acquisition's, copied, with the engine's added only where no acquisition phase covered the same cells: a phase the engine indexed was listed as the acquisition had it (AZtec's Ti: space group 0, a 2.954 Å, c 4.729 Å) and not as the master it was indexed with (194, 2.9508 Å, 4.6855 Å), and the acquisition's phases the engine did not index stayed listed with no cells. MTEX pairs a file's phases with its `Phase` values by position when they are as many, so then it read the cells with no solution as a phase at Euler (0, 0, 0). `Phases` now holds the engine's, numbered 1.. in its order, each as its master has it, and `Phase` numbers them so (0 with no solution); the acquisition's go to `/zebsdsolve/Left Out`.
- **A map holds one geometry and one set of phases.** Regions indexed one after another add up on the map, and the exports write all of it under the geometry and phases of the moment, so a region indexed under an earlier pattern centre was written as if under the later one, and a result's phase index could name another phase after the phases were cleared and added again. A region indexed under another geometry or other phases now replaces what the map held (the log says so); under the same, regions still add up. #21 (by [Tijmenvermeij](https://github.com/Tijmenvermeij)) found this and exported only the latest region instead, which left the map showing more than the exports wrote.
- **kikuchipy reads a saved simulation.** A simulated master saved as `.npz` lacked each site's position (`fract`) and B in Å² (`b_iso_angstrom_sq`), which kikuchipy's reader rebuilds the crystal from, so it refused every such file; they are written now, as ebsdsim writes them. The file's `source` is the name of the CIF the crystal was read from, which kikuchipy names the phase after (it was "zebsdsolve", now in `engine` with the version), or null for a crystal set otherwise. `ze_sim_read_cif` takes that name after the text: `Solver.set_crystal` passes a CIF path's file name (not its folders), the app the file's or preset's, and `set_crystal`'s JSON may carry `"source"`. A master whose pattern is flat, with no reflections inside `sim_dmin_nm`, wrote its last relative change as `inf`, which no JSON reader accepts; it is null.
- **A compound's energy bins come from the mean atomic number and weight of its atoms.** The energy model takes the crystal's mean Z and A, which its Monte Carlo corpus took over the atoms of each cell; they were divided by the number of sites listed as well, as ebsdsim divides them. Every crystal with more than one site listed was simulated as a much lighter one: GaN as Z̄ 9.5 for 19, corundum 5 for 10, alexandrite (six sites) 1.48 for 8.86. At 20 kV and 70° GaN's top bin holds 0.223 of the electrons for 0.119, its depth 7.9 nm for 9.2; alexandrite's 0.113 for 0.048, 15.1 nm for 18.3. The means are now Σ Z·occupancy·multiplicity over Σ occupancy·multiplicity, so two half-occupied sites on the same positions count as one atom. Crystals with one site (nickel, silicon, iron) are unchanged, as is every density; masters of compounds simulated before, and the Z̄ and Ā they record, carry the old bins.
- **A simulated cubic master is read between simulated pixels along its sector's edges.** Every pixel of a master is read from its equivalent inside the point group's sector, between the four pixels around it, so the directions simulated are the sector's and a band around it. The band was two pixels against the sector's planes as tabulated, and the cubic groups' planes have normals of length √2, which left it 1.4 pixels on those edges: m-3m at half-width 101 lacked one of the four pixels for 296 of its pixels, and those were read from the other three. The band is now √(π²/2 + 2) ≈ 2.63 pixels against unit normals, the farthest one of the four pixels can lie from a direction on the Lambert square, for every group and half-width. A cubic crystal simulates 3.9 % more directions at half-width 250 and 2.0 % at 500, other groups 1.6 % or fewer.
- **A simulated master of an oblique cell has every reflection down to `sim_dmin_nm`.** The reflections were counted in a box that reached along h only as far as (h00) stays above d_min (and k, l likewise), as ebsdsim counts them; in a hexagonal or monoclinic cell that left out reflections inside d_min, and some of a reflection's symmetry equivalents but not others. GaN at 0.05 nm lost 68 of 1520, (6 −3 0) among them while (3 3 0) was kept. The box now reaches a / d_min (b, c likewise), which holds them all. GaN's master moves by a correlation of 0.9986 (half-width 300), a monoclinic cell with β 120° by 0.9990; cubic, tetragonal and orthorhombic cells are unchanged, and a simulation takes about 5 % longer. The test that held the potential's tables to ebsdsim's numbers is replaced by two that need nothing outside: the reflections are those a far larger box finds, and every reflection's equivalents are reflections with the same |U|. Found in #30 (by [Tijmenvermeij](https://github.com/Tijmenvermeij)).

## 0.2.9 — 2026-12-02

### Changed

- **Refinement takes six iterations** (`refine_iters`; it was 8). Its first step takes the Gauss–Newton matrix times half the correlation it starts from, where it took the matrix itself and stepped too short (on real patterns the curvature is a third of the matrix or less). Six iterations then leave orientations as precise as eight did: the spread of neighbouring orientations inside grains on the nickel scan, the same with read noise of 14 levels added, and a region of the 80 × 80 Bruker scan (CLAHE on) is 0.0918°, 0.5419° and 0.5088° by the hybrid search where eight left 0.0920°, 0.5424° and 0.5093°, and every method finds as many within 1° (the hybrid search 87.2 % on the noisy nickel scan, 87.1 % before). Indexing the Bruker scan natively takes a tenth less GPU time (6.34 ms per 1000 patterns, 7.07 before). From the spherical correlation's starts at bandwidth 32, a median 2.4° off, six iterations leave a fifth of the nickel scan unsettled for a second sweep where eight left 4 %; the sweeps end where they did.
- **The pattern filters run as one kernel**, a workgroup an image taking it through every filter in turn (static and dynamic background, CLAHE, band pass, the noise's weights, normalization), where fourteen kernels each went over the whole batch; CLAHE's histograms are in workgroup memory and the blurs' weights in tables. The patterns are bit for bit the same. Indexing the 80 × 80 Bruker scan natively (CLAHE on) the filters take 1.27 ms per 1000 patterns where they took 1.65, and the scan indexes at 147 000 patterns a second where it indexed 133 000; in the browser, 65 600 a second at the default batch of 256 (56 000 before this and the six iterations).
- **A match's refinement counts as settled** when the last step that improved it, or a shorter one tried after it that did not, was under `accept_step_deg`; it was the last that improved it alone. Near the optimum the gains fall below what the NCC resolves and steps fail by chance, which left finished matches unaccepted: at six iterations 0.6 % of the nickel scan's, within 0.016° of where more iterations take them. Now the nickel scan accepts 99.30 % (98.98 % before), with CLAHE on 99.18 % (97.82 %), the Bruker region 24.91 % (23.59 %); z alone allows 99.30 %, 99.18 % and 25.85 %. The plane fit leaves out the patterns indexing would not accept, so it keeps those too.
- **The hybrid search is the default method**, and the methods are listed as hybrid, spherical, dictionary PCA, dictionary. On the nickel scan with read noise of 14 levels added (CLAHE on) it finds 87.1 % of the patterns within 1° after refinement where the spherical correlation finds 84.3 %, and its kernels take 1.6 ms per 1000 patterns where the spherical correlation's take 11.5 ms; on the 80 × 80 Bruker scan, natively, it indexes 140 000 patterns a second where the spherical correlation indexes 58 000. The pattern-centre vote and the plane fit still score with the spherical correlation (`fit_bandwidth`).
- **Dictionaries are Hopf grids** (plain and PCA): the orientations are Zachary Varley's Hopf grid of the phase's rotations (zxtalori), every orientation modulo them once and never cut at the zone's boundary, where they were a cubochoric grid cut to the fundamental zone. `dict_grid` keeps its size: as many orientations as the cubochoric grid of that many points per half edge held. Anti-aliasing follows the grid's axes, two across each entry's direction and one along its fibre. On the nickel scan with read noise of 14 levels added the components now find 83.6 % of the patterns within 1° after refinement (81.1 % on the cubochoric grid; unweighted); as stored, 98.2 % (97.9 %).
- **The hybrid search** (`method: "hybrid"`): a dictionary of crystal directions at the pattern centre, and every in-plane angle about the pattern centre at once by FFT (a complex GEMM per angular frequency, then batched inverse FFTs), each pattern sampled about its own pattern centre. The directions are the base of Zachary Varley's Hopf grids (zxtalori), an area-preserving mesh of the sphere invariant under the phase's rotations, one direction per orbit (`hybrid_spacing_deg`, 2.5° by default; `hybrid_angles`, `hybrid_frequencies`). On the nickel scan with read noise of 14 levels added it finds 87.1 % of the patterns within 1° after refinement where the spherical correlation finds 84.3 % (CLAHE on, the noise's weights on); as stored, 98.1 % and 98.0 %. Its kernels take 1.6 ms per 1000 patterns on 60 × 60 and on 80 × 80 patterns, where the spherical correlation's take 11.5 ms on the nickel scan: each pattern sampled and its rings' spectra taken in one kernel, two rings to a complex FFT; the GEMM skipping the rings too small to hold a frequency; the 256 in-plane angles' inverse FFTs as 16 × 16 in registers; as many samples a ring as keep the kept frequencies clear of aliasing (256 on the 80 × 80 scan, where 512 were taken). Over their knobs (bandwidth, spacing) on the same patterns: on the noisy nickel scan the hybrid search at 2.5° finds more than the spherical correlation at bandwidth 64 in a seventh of the time, and at 1.25° what it finds at 128 (88.5 % and 88.6 %) in a thirtieth; on toy scans of forsterite (mmm) and ZrO₂ (2/m) it finds more in a fifteenth of the time or less (forsterite 88.7 % at 1.5° in 19 ms per 1000 patterns, the spherical correlation 82.2 % at bandwidth 128 in 305 ms).
- **Dictionary PCA finds what the spherical correlation finds.** The dictionary is anti-aliased in orientation (`dict_antialias`, on): each entry is the mean of 3 × 3 × 3 simulations over its grid step, a third of a step apart along each cubochoric axis; the components kept are as many as hold 98 % of the dictionary's variance (`pca_components` 0, the new default: at most 1024 learned, fewer when the device cannot hold them; it was 256), learned by Oja's rule from a sample of 8192 entries rather than from every entry, and the grid is 50 by default (it was 30, about 4° between neighbours). On the nickel scan with read noise of 14 levels added (CLAHE on) the components find 81.3 % of the patterns within 1° of kikuchipy's orientations where the spherical correlation finds 81.8 % and 256 components of a grid of 40 found 30 %; as stored, 97.9 % and 98.0 %. 256 components held 43 % of a 60 × 60 dictionary's variance, and under noise that loses the match; centring or normalizing the components otherwise changed nothing. The 4125 patterns take 0.08 s, the components about 1.1 s to learn. Details in docs/how-it-works.md, with what was tried and did not help (a smoothed master, re-scoring the best entries).
- **The app reads a scan in pieces, and ahead.** Chrome charges each read of a file about what reading a megabyte takes, so a batch's patterns are read as up to eight pieces of 0.75 to 4 MiB, and the run of the file after them ahead of the search (up to 64 MiB). One read a batch held indexing the 80 × 80 Bruker scan to about 50 000 patterns a second, 62 % of the time spent reading. Now the batch's own cost in the browser sets the pace: 56 000 a second at the default batch of 256 by the hybrid search, CLAHE on; 67 000 at 512, where **Tune speed** takes it; 77 000 at 1024 (headless Chrome, RTX 5070; natively 138 000 at 256).
- **Both dictionaries match through one tiled kernel**, 64 patterns by 64 entries per workgroup and the dictionary in slices: the plain dictionary of grid 40 indexes the nickel scan in 0.19 s where it took 6.5 s. The components are learned and projected through tiled kernels too.
- **The grid's spacing is described as it is**: neighbours about 120° / grid apart (it said 45° / grid).

- **The app's stage is laid out again.** The map and the selected pattern stand side by side, and under both a bench the window's width holds the step's own views, coming back to the one last shown on each (Data: the master; Patterns: the background and the master; Geometry: the search and the plane; Index: z and the master). The pattern is four tiles of the pattern's own shape: the pattern, its simulation, the two against each other, and its numbers. A narrow window stacks the panes at usable heights and scrolls. The comparison under the file's pattern centre moved there from the search's view: the simulation can be the one under the file's centre, or the two in turn, and the NCC under each is among the numbers. The map's bar holds the scan's own maps beside the results': the file's quality map, named as the file names it, and **contrast**, calculated when first chosen (the overview's selector and **calculate contrast** are gone). The static background and each pixel's noise left the pattern's stages for the background view; the noise curve's key is drawn beside it in place of a sentence under it.
- **The Anscombe transform is described as what it does**: it evens out the noise, but the bands scale with the background, so on real scans it changed nothing at any noise level tried; the weights above are what the correlation needs. It stays off.
- **The export's buttons are `.ang`, `.ctf` and `.h5`**: the formats other programs read. The project `.json` (this app's own) joins `.h5oina` under **other**, which a scan opens without results.
- **The bench's views are drawn to one plan.** Each view's controls sit on the bench's bar after the views' names (the search's tier, what it shows, the slices' axis and the per-pattern marks; the plane's trends or colour and its marks' key; the master's choice, stage, hemispheres and projection, on the Simulate step too), and what the view shows is summed up at the bar's right end, where captions under the views said it before. The search's slices are each named by their place on the axis they step along, with the other two axes' ranges under them; the plane's panels have round values up their sides; the z histogram has its axes, its threshold named, each phase's share stacked in its colour, and the few cells beyond its window counted over its ends rather than piled into its end bars; the noise curve's scale is the patterns' (the static background's own noise, decades under them, is drawn where it falls within it and its factor given in the key), and the noise map's caption holds its colour bar. A picture's caption sits on the picture, which keeps its shape: a wide pattern's four tiles are packed together in the middle of the pane rather than spread over it.

- **The master is smoothed against aliasing per detector pixel** (`master_antialias`, on). Each pixel reads the master smoothed by the Gaussian that makes a sample the average over its own footprint, sigma² = (k² − 1) / 12 master pixels for a footprint of k × k: largest at the pattern centre, smaller towards the edges, none where a pixel is no larger than a master pixel. The master is kept at smoothings a factor √2 apart, and each pixel reads the nearest. `master_smooth` is now smoothing on top of that, 0 by default (it was the whole smoothing, 0.3 pattern pixels everywhere). On the nickel scan (CLAHE on) the median distance from kikuchipy's orientations goes from 0.328° to 0.318°; against the true average over each pixel's footprint, simulated patterns of 60 × 60 come 3.6 times closer. The app's Patterns › Master is no longer folded away, and says each pixel's footprint and sigma at the pattern centre and farthest from it.
- **The static background is the average of every pattern**, up to 65 536 spread over the map (`static_patterns` 0, the new default; it was 1024). Its own noise is in every pattern; on a 301 101-pattern EDAX scan the 1024-pattern average was off by half a pattern's noise.
- **The noise is measured without asking** and is engine state: `fit_noise` no longer writes `noise_a` and `noise_b`, which now replace the scan's own line only when set (0: the scan's). The app measures it as a scan opens; the transform measures it on first need. It is measured over every stored pixel, not inside the mask.

- **Toy scans are made on the device.** The counting and everything after it run in a kernel of their own instead of on the CPU, which took nine tenths of the time: a 100 × 100 scan of 120 × 120 patterns now takes 0.26 s where it took 8.7 s, and the default one 0.03 s where it took 0.7 s (RTX 5070). The noise is drawn differently, so a seed makes another scan than before; the microstructure and the answer are the same.

### Added

- **Noise weights** (`noise_weights`, on): the noise's matched filter for bands that are a modulation of the background, as a weighted correlation. Each pixel of a filtered pattern, about the pattern's weighted mean, is weighed by its light over its noise variance, (μ − d) / (a μ + b), μ the patterns' average there, a and b the scan's noise line, d the camera's offset the line bounds: the same for every pixel under shot noise alone, leaning toward the bright pixels as read noise takes over. The dictionaries' entries and the hybrid search's templates take their norms under the same weights. With CLAHE off, the nickel scan made dimmer with 6 levels of read noise is accepted at 49.7 % where unweighted 35.8 %, its orientations closer within grains (0.192° against 0.202°); as stored, 0.081° against 0.084°; the EDAX scan, under shot noise, unchanged. Under CLAHE as well: with read noise of 14 levels added to the nickel scan, the share within 1° after refinement rises from 81.3 % to 84.3 % by the spherical correlation and from 83.6 % to 87.1 % by the hybrid search; the EDAX scan with 8 levels added is accepted at 82.0 % where unweighted 78.1 %. Not in the geometry fits (no clear gain). The background view's second picture shows them (**weights**), `pattern(cell, "weights")` in Python.
- **Export as kikuchipy's h5ebsd** (`.h5`; `Solver.export("x.h5")`, the app's **.h5** beside `.ang` and `.ctf`): the open format of Jackson et al. (2014) in kikuchipy's layout, dataset by dataset as its writer lays it out, which `kikuchipy.load` reads as an EBSD signal. Every pattern as the scan stores it; the results as an orix crystal map (Bunge angles in kikuchipy's frame, which is the engine's, whatever frame the `.ang` takes; each phase's space group, point group and lattice; `scores` the NCC, then `nmi` and `z`; phase −1 where none was indexed); the detector with each pattern's pattern centre and the tilt, azimuthal and twist angles in kikuchipy's composition of them; the static background the file stores. Nothing of the engine's own is added. The patterns are written after the rest, read in pieces, so a scan larger than memory exports (a 750 × 750 Bruker scan of 80 × 80 patterns, 3.65 GB, in about 5 s in the browser and 4 s in Python). kikuchipy's simulations from the file match the engine's at an NCC of 1.0000 on the nickel scan, with the detector at its nominal attitude and turned off it. The engine's HDF5 writer gains ASCII strings, booleans as h5py writes them, and a dataset written after the rest.
- **A camera for toy scans** (`toy_psf`, `toy_gain`, `toy_bias`, `toy_read_noise`, `toy_row_noise`, `toy_bits`): the screen's spread of each electron's light, the camera's gain and level with no light, read noise per pixel and per row of every pattern, and a bit depth that rounds, clips and stores the scan as 8 or 16-bit integers.
- **The beam's spot and each cell's brightness** (`toy_spot`, `toy_brightness_spread`): a cell near a grain boundary records every grain its spot covers, by its share; every cell can have a brightness of its own.
- Grains for toy scans are found through a grid of buckets, so a grain per cell no longer costs the square of the cells.
- **The detector's noise, measured from the scan** (`Solver.fit_noise`, the app's **Fit noise** under Patterns): the Poisson–Gaussian line variance = a × mean + b into the settings `noise_a` and `noise_b`, from the second differences of quads of neighbouring patterns binned by a fourth (so that read noise does not flatten the line); the offsets each row and column of a pattern shares beyond its pixels' noise; the noise's correlation between neighbouring pixels; and each detector pixel's noise against the line. On toys it finds the camera it was made with; how four real detectors came out is in docs/how-it-works.md.
- **Each phase's noise**: once a scan is indexed with more than one phase, the noise fit measures each on quads of four cells indexed as it (`Solver.noise()["phases"]`), since a phase's screen yield, and so its shot noise, can differ.
- **The noise drawn**: the app's **background** view (Patterns, under the map) shows the static background as it is subtracted, each detector pixel's noise against the scan's line, and each pixel's variance against its mean on logarithmic axes (a photon transfer curve) with the scan's line, each phase's, the patterns' variance about the static background and that average's own noise. `Solver.noise()`, `Solver.background_stats()` and `Solver.smoothing()` give the same in Python.
- **The generalized Anscombe transform** (`anscombe`): every pattern, as it is read, made to have the same noise in every pixel before the averaging, the backgrounds, the filters and the correlation; the averaged view comes back in stored levels by the exact unbiased inverse. It helps where the noise is shot noise and the patterns' brightness varies much over the detector, and changes little on the detectors measured so far. Off by default.

### Fixed

- **A plane fit on a scan whose file gives no step size** (a Bruker h5ebsd with XSTEP and YSTEP 0) no longer reports the beam's travel as `inf ± nan` in the log and in the app's Fit details: with no step or no pixel size there is nothing to compare the travel with, and it is left out (`step` 0 in `Solver.fit_plane()`'s reading). The log's comparison of the models gives their misfits in scientific notation; at three decimals they read 0.000.

## 0.2.8 — 2026-11-26

0.2.5 and 0.2.6 reached PyPI, but during an outage GitHub failed their releases (an upload
answered HTTP 500) and their site's deployments, so neither has a GitHub Release and the site
stayed on 0.2.4. 0.2.7, the same again, failed its tests on the macOS runner and was not
published. 0.2.8 has their fixes and two of its own.

### Fixed

- In the app: indexing's rate read as little as a sixteenth of what it was. Since 0.2.4 a step
  indexes several batches, and the readout counted one; it now counts what each step indexed.
- In the app: the map redrawn during indexing held the device up a quarter of the time on a
  large scan (750 × 750 patterns of 80 × 80: 16.2 s, now 12.1 s, 46 000 patterns a second in
  Chrome on an RTX 5070, where the native library takes 9.4 s). It still follows indexing,
  every 250 ms, or less often where drawing it would take more than a twentieth of the time.
- Indexing could keep an earlier batch's results as a later batch's, with no error, where the
  device read a batch back without having run it: once, on the macOS test runner, dictionary
  indexing returned the orientations of the spherical search run before it. Each batch's
  records now carry the batch's number, and a batch whose records come back without it fails
  (`DeviceSkippedBatch`) instead of being stored.
- Dictionary indexing gives the device its search a chunk at a time (about 64 MiB of simulated
  patterns each), not a batch's whole dictionary in one submission, so no one submission keeps
  a slow device busy for long. It is as fast as before.

## 0.2.4 — 2026-11-24

### Changed

- **Indexing is 2.5 to 2.8 times as fast.** Sustained, after a warm-up, with CLAHE on, on an
  RTX 5070: 65 200 patterns a second of 60 × 60 (from 23 000) and 18 300 of 240 × 320 (from
  7 400). The orientations are those of 0.2.3 to within 0.024°, their medians from the answers
  on `scripts/bench.py` within its noise, and the geometry fits are faster too. Nothing
  is tuned to one GPU; every kernel stays within WebGPU's default limits and binds at most six
  storage buffers. Where the time went:
  - The correlation's spectrum transforms two orders m′ at once (one even in k, one odd: the
    halves of one complex FFT), each workgroup sums for two patterns and four orders m that
    share the tables' rows, and its accumulators are named variables rather than an array
    (which the compiler had kept in memory): 62 ms to 23 ms on 4096 patterns of 60 × 60.
  - The transforms along c and a and the search for the peak run on an (item, b) slab in a
    workgroup's memory (`a_peak_m`), where the spectrum went to memory three times more: 67 ms
    to 16 ms. The FFT runs its radix-2 stages in pairs and keeps its points apart in the memory's
    banks.
  - Patterns go onto the sphere without the grid being stored: the window's sums, then each
    ring with its mirror in the equator as one complex FFT, of which only the orders below the
    bandwidth are kept (`sphere.wgsl` rings): 12.5 ms to 5.8 ms.
  - The dynamic background's blur takes four pixels an invocation, from a table of its weights:
    3.9 ms to 1.7 ms, the same result.
  - Orientation refinement's sums are a kernel of their own; an invocation takes every n-th
    pixel, so that neighbouring invocations read neighbouring pixels and texels, and a
    workgroup adds up its own before one fused step: 72 ms to 30 ms on 2048 patterns of
    240 × 320.
  - Two batches are in flight: each is recorded and submitted while the device works on the
    one before, and an `index_step` call indexes a few batches (about 4096 patterns), so
    `progress` comes after each step rather than each batch. Uploads made meanwhile go through
    staging buffers the device keeps: a queue write of a whole batch takes an allocation of
    its own, which held the queue up.
- **`tests/check_shaders.py`** holds kernels to six storage buffers, as macOS runners have been.

## 0.2.3 — 2026-11-24

### Added

- **`scripts/bench.py`**: a fixed set of synthetic scans with their answers (the engine's toy
  scans from fixed seeds, over pattern sizes from 60 × 60 to 240 × 320, noise, faint bands,
  a rotated detector, a wide map, a hexagonal phase, two phases with blank cells, a start far
  off), on which the vote, the plane fit, Auto and indexing are measured against the answer.
  `--root` runs another checkout and `--compare` sets runs side by side: changes to the fits
  and to indexing are decided on it.

- **Reference frames found from the data.** A convention (the sample's axes as signed axes of
  the frame the engine computes in, kikuchipy's; passive or active angles; the crystal's axes
  on the lattice, X ∥ a or X ∥ a\* and the like) is described as data, never by a maker's name,
  and `identify_frame()` finds the one a scan file's own stored orientations are in. What is
  left is a misorientation (`misorientation`, and how it changes over the rows and the
  columns), reported and never applied: it is where the two geometries or indexings differ.
  On an Oxford, a Bruker and an EDAX acquisition the makers' orientations lie a median 0.20°,
  1.16° and 0.76° from the engine's. Oxford's sample and crystal axes come out as #13 (by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)) had them from Oxford's documentation and
  MTEX. `.ang` and `.ctf` write in the convention found (or set: `Solver.frame`, the selector
  under Export, a project file) and name it in their headers; `stored_orientations()` gives a
  file's own as stored. The readers keep them for Oxford, Bruker and EDAX h5ebsd and the `.ang`
  beside a UP file. See [docs/conventions.md](docs/conventions.md).
- **The detector orientation an Oxford file stores** (`Detector Orientation Euler`) is read
  into the geometry, as #13 read it. Left out, the engine's orientations on an AZtec map lay
  3.4° from AZtec's; with it, 0.10°.
- **An Oxford acquisition's scan turn** (`Scanning Rotation Angle`): unturned, the beam went
  the other way from what the scan signs say, along both directions, as #13 (by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)) found on Oxford's files; at a half turn,
  as they say (on an AZtec map so, the cells' pattern centres agree with AZtec's to 2 × 10⁻⁶).
  Where a file's own per-pattern pattern centres move measurably, they decide.
- **Processed or unprocessed patterns** from a file that stores both side by side, as an
  Oxford acquisition can: the setting `stored_patterns` (in the app, "patterns" under the
  scan's facts, which opens the scan again with the other kind) reads the processed ones, as
  the acquisition prepared them, or the detector's own, signed 16-bit values widened to f32
  exactly, each with its own static background. A file with one kind is read as it is;
  `scan["pattern_kinds"]` names the kinds a file stores (#15, by
  [Tijmenvermeij](https://github.com/Tijmenvermeij), whose reader this is).
- **A menu** in the app (the three bars left of the name): opening and saving, the theme
  (dark, light, or as the system is set), and **View conventions**, which draws each reference
  frame and pattern-centre convention (the lab with the sample's axes over the engine's, and
  the pattern as stored with where its pattern centre is measured from), the scan's own once
  identified among them.
- **`.h5oina` export** of a scan opened from an Oxford acquisition (`solver.export("x.h5oina")`,
  and among the other formats under Export): the acquisition's groups, datasets and attributes copied (not its
  patterns, nor spectra), its indexing replaced by these results in the convention found from
  its own orientations, each cell's pattern centre in Oxford's convention, and the engine's
  scores under `/zebsdsolve`. On an Oxford zirconium map its orientations lie a median 0.20°
  from AZtec's, and its header's detector orientation is the geometry's. The file is written by the engine's own HDF5 writer, in both the browser and
  Python, so neither needs an HDF5 library; the HDF5 reader now reads attributes. After #13 (by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)), which wrote it from the front ends, and
  as it found Oxford's files to need: an earlier processing's solutions left out; the
  acquisition's other measures of its indexing (mean angular deviation, bands and the like)
  kept, cleared; its own detector orientation and tilt kept under
  `/zebsdsolve/OriginalCalibration`, the geometry's written in their place; an acquisition
  that already holds this writer's results, or whose cells' positions do not follow its raster,
  refused; strings variable-length UTF-8, as AZtec and #13 write them.

### Changed

- **Auto's one centre** keeps the scan's steps as before, but its pattern centre is now where
  the fit patterns stand on average, less where the steps put them, not the vote's. On the
  benchmark's faint map, the only one that takes one centre, the pattern centre comes within
  0.0008 of the answer, not 0.008, and indexing within 1° goes from 69 % to 97 % (median
  0.91° → 0.34°). The app shows the plane after it, as after any other model.
- **Full size for: everything** is gone (`full_resolution` `"all"`): it ran the search, the
  refinement and the scores on the patterns as stored while the reduced size was only looked
  at, which is what `binning` 1 does without reading every pattern twice. A project or a
  script that sets it is refused; set `binning` 1 instead (#19, by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- The inverse pole figure keys' gradients are no longer settings: `ipf_lightness` and
  `ipf_gray` are gone, and the Nolze–Hielscher keys use the λ_L and λ_S of a quarter each that
  the paper recommends, so a map's key is always one others draw. The key itself is still a
  choice (`ipf_colors`).
- The Index step shows the method's own parameters under it, and changes them as the method
  changes (the bandwidth for spherical indexing, the grid for a dictionary, and the grid,
  components and Oja passes for its components); the sweeps are under Advanced, with the early
  sweeps' parameters likewise.
- Rotations are named as rotations: the detector's angles away from its nominal attitude are
  azimuthal, tilt and twist (kikuchipy's names), and the plane fit reports the scan rotation.

### Fixed

- In the app: the log's times no longer wrap onto a second line; a lattice parameter tied to
  another reads as the one it follows (3.524, not 3.5240 beside it); the crystal's facts wrap
  instead of being cut off, as do wide readouts (a sweep plan, the plane fit's misfits); the
  pattern centre in use reads to the four places the file's does; the z histogram says how many
  of the cells above the threshold were accepted (acceptance also asks the refinement to have
  settled, so the two counts can differ); the pattern-centre search's legend shows its marks in
  the light theme; the plane fit's panel titles no longer run into their numbers in a narrower
  window; the beam's step directions are under Geometry, Advanced (every scan's geometry uses
  them), not under Raw stream; the conventions drawing's labels keep off each other and its
  lines; every choice draws the same caret, and a setting's value reads as text beside its
  muted label; the map's region and key tools and the fit-pattern toggle wait for a scan; the
  plane fit's distance map keeps its edge squares inside the map; the readout of the cell under
  the pointer keeps its room, so the map's bar no longer shifts when the pointer moves onto an
  indexed cell in a narrower window (after #20, by [Tijmenvermeij](https://github.com/Tijmenvermeij));
  the page has an icon.
- `.ctf` and `.ang` wrote a hexagonal phase with the masters' crystal axes (X ∥ a), 30° about c
  from Oxford's (X ∥ a\*), and in a sample frame rotated 90° from Oxford's and Bruker's: on an
  Oxford map of zirconium the `.ctf` lay a median 84° from AZtec's own orientations. A scan
  that stores its maker's orientations now exports in the convention found from them (0.20°
  there, with the file's detector orientation read); the header says which.
- A Bruker h5ebsd whose patterns were clipped (`UnClippedPatternHeight` above `PatternHeight`)
  has its PCY read as a fraction of the height before clipping, from the top: Esprit's own
  per-pattern pattern centres agree with its tilts and step only so, and the patterns put
  their pattern centre 2 px from it (9 px from the reading before). On a ferrite map the
  misorientation to Esprit's orientations fell from 1.75° to 1.02°.

- A pattern-centre search whose every candidate lay nearer than `pc_z_min` installed a centre
  anyway (below zero on the nickel scan, from a fitted plane and `pc_z_min` 1), and a search
  that failed had already dropped the fitted plane and the last search's record. The search now
  refuses a grid with nothing it may score (`NoPcCandidates`) or no pattern's ballot
  (`NoPcSupport`), and keeps the geometry, the plane, the record and the fit patterns until it
  has a centre to put in their place; the slices nearer than `pc_z_min` are no longer scored at
  all. Identical results on every case of `scripts/bench.py` (#16, by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- What NMI chance gives (the scale z is read on, and so acceptance) was measured once and kept
  while the settings, the geometry and the phases stayed as they were, even when another scan
  was opened or a toy scan made: a scan could be read on the last one's scale. It is measured
  again for each scan.
- A plane fit for which fewer than three fit patterns had a match that would be accepted fitted
  all of them, so on a map mostly of cells with no crystal (pores, a phase with no master, the
  sample's edge) their chance matches set the plane. It now fits the matches that stand above
  chance (z ≥ 3), and refuses (`TooFewFitPatterns`) when fewer than three, or than a tenth of
  the fit patterns, do: on a faint map 60 % blank in `scripts/bench.py` the pattern centre came
  out 0.0072 off before and 0.0009 now; on noise alone nothing is fitted. #17 (by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)) refused the fit outright, which on faint
  maps that the fallback rescues left Auto failing. A background left uncorrected can lift
  noise above chance, and the fallback then fits it, as before.
- The plane fit's patterns, each taken to its own best, stopped as soon as a round gained
  nothing, so a round in which every pattern's step overshot ended the fit before any had
  tried the smaller step its damping now asked for. Such a round now goes again; otherwise the
  fit stops as before, so it takes no more rounds and gives the same results on every case of
  `scripts/bench.py`. `zig build test` now runs the plane fit's host-side test too. After #18,
  by [Tijmenvermeij](https://github.com/Tijmenvermeij), whose own retry let each pattern run
  until it alone had settled: the same results in two to three times the rounds.
- **Auto fit geometry**, asked for a projective plane, said projective when it took a tilt line
  and installed it as the affine plane it is (#10, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- The joint fit of a projective plane stopped with `TooFewFitPatterns` when it started from one
  pattern centre for every cell (no steps, no plane) (#11, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- `cell_under(c, pc=…)` after a plane fit kept the plane and so ignored the centre given; it now
  takes the centre as `set_geometry` would (#12, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- In the browser, a GPU device lost during indexing failed a pending readback with a `mapAsync`
  error and left the page working on a dead device. The app now says the device is lost, stops
  GPU work and keeps the orientations already indexed for `.ang` and `.ctf` export; the log
  records the adapter, bandwidth, batch and tile size (#14, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- A projective plane through source points that hardly move (a small region of interest) took
  its two slopes from their noise, the plane's other numbers making up for them where the points
  were and nowhere else: on a 3 × 3 region of the nickel example the source at the map's middle
  came out at (130857, −40056, 83901). The slopes are now held near zero unless the points tell
  them (a prior of a tenth on how far they move the denominator from the map's middle to its
  edge, against the points' own scatter), and a plane whose denominator falls below a tenth of
  its middle's anywhere on the map is refused. Small regions now give the affine plane; the
  nickel example's whole map barely moves, and what its plane says of the detector's rotation
  varies across blocks of the map by 15° at most instead of 199°.
- The joint fit (`plane_method="joint"`) of a projective plane had no such hold: on a 12 × 12
  region of the nickel example (CLAHE on) its denominator went through zero inside the map. It
  now holds the slopes the same way, the prior weighed against its pseudo-points' scatter, and
  takes no step past the same bound; the denominator moves under 2 % there, and 15 % rather
  than 17 % over the whole map.

## 0.2.2 — 2026-11-18

### Added

- **Auto fit geometry** takes the simplest model of how the source moves over the scan that the
  map supports: one pattern centre, a tilt line (PCx the same everywhere, PCy and PCz along the
  rows) or the plane, compared by their error on 6 × 6 blocks of the map left out of the fit,
  the simplest within one standard error of the best. On the nickel example the whole map takes
  the plane and a strip six columns wide the tilt line. `fit_geometry()` reports the model and
  each one's error (`model`, `models`).
- The plane can be fitted to all the fit patterns at once, each pattern's orientation
  following, instead of through each pattern's own source point (`plane_method` `joint`; the
  per-pattern fit stays the default: on simulated scans the two are equally accurate, and the
  joint fit's points lean the comparison of models toward the full plane).
- An EDAX `.up1` / `.up2` can be opened with its scan's `.ang`, which gives the map's shape, the
  steps, the image quality map and the pattern centre: select or drop the two together, add the
  `.ang` from the scan facts after the `.up1` / `.up2`, or `Solver.open("scan.up1", "scan.ang")`.
  The `.ang` must match the patterns cell for cell (#8, by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- The map shows the quality the scan file stores for each pattern (Oxford's band contrast,
  EDAX's image quality, Bruker's Radon quality) the moment the file opens, read without reading
  a pattern; a file that stores none shows the patterns' contrast as before, and
  **calculate contrast** gives it for any file. `Solver.stored_overview()` in Python
  (#5, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- Indexing says how long it has left (#9, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- A cell can be indexed and simulated under another geometry than the one in use, which stays
  as it is: `Solver.cell_under(cell, pc=…)` in Python, `cellUnder` in JavaScript.

### App

- The settings are short names beside their values, two to a row, under plain section names,
  with what is rarely changed folded under **Advanced**; a fit's or indexing's results are a
  small table of names and values.
- Geometry: the pattern centre the file gave, the one in use (typed in to set it) and their
  difference in one table; the search's range, slices and tiers first. The dock shows the
  selected pattern beside its simulations under the two centres in turn, each with its own
  refined orientation, and the search's tiers as a volume and as every slice along one axis.
  The plane's view shows each coordinate's trend along the rows and the columns, or the three
  as one colour over the map (x and y as hue, z as lightness) for the fit, the patterns' own
  values and their difference.
- The map's IPF colours are chosen beside it once a map is indexed (the axis, and the key), with
  a key to show or hide; the key is Nolze and Hielscher's by default.
- The dock follows the step: the search and the plane on Geometry, the master on Data and
  Patterns, the matches above chance on Index.

### Changed

- A chunked HDF5 scan's first pattern no longer waits for the whole chunk index: the reader
  reads only the paths through the chunk tree to the chunks a read needs (keeping the inner
  nodes), where it read every leaf first. On a 501 × 601 EDAX scan of one chunk per pattern the
  first pattern reads 40 KB in 9 reads instead of 16 MB in 5,384, which over a network share or
  from a server is the difference between at once and a wait. Found by
  [Tijmenvermeij](https://github.com/Tijmenvermeij) (#6).
- `ipf_colors` defaults to `perfect` (Nolze and Hielscher's key) instead of `classic`.

### Fixed

- EDAX's pattern centre, read from an EDAX h5ebsd file and written to `.ang`, scaled y and z by
  the pattern's width; EDAX measures y in fractions of its height and z of its smaller side.
  Square patterns were unaffected; on rectangular ones the pattern centre was wrong. An `.ang`
  written by 0.2.1 or earlier is read as it was written (found through #8).
- A region of interest drawn on one scan stayed in force on the next, which could quietly limit
  its fits and indexing; a scan now opens on the whole map, in Python as in the app, and a
  project opened with its scan keeps its own region (#9, by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- EDAX `.up1` / `.up2` files of version 3 and later had their map size and steps read one byte
  early, so a rectangular scan could open as one row with wrong steps; a file that ends partway
  through a pattern, or whose header is cut short, is refused (#7, by
  [Tijmenvermeij](https://github.com/Tijmenvermeij)).
- `closeScan()` in the JavaScript module closed the scan at once, even under a call still waiting
  on the file's bytes; it now waits for the calls before it, as every other call does (#6).

## 0.2.1 — 2026-11-11

### Fixed

- Orientations were reduced to the fundamental zone by the point group's rotations as tables
  write them (the unique axis along z, a two-fold along x), whatever axes the master pattern's
  crystal was set up with. For a master in another setting (a monoclinic crystal with the
  unique axis b; trigonal P-31m against P-3m1; EMsoft's overlap masters of twins) a stored
  orientation, its Euler angles in the exports, and the fits' poses could be another
  orientation, simulating another pattern, though the match itself was right. Each master's
  symmetry is now measured, when it is loaded, from the operators its file gives or its space
  group and cell imply, kept only where its intensities obey them; orientations are reduced
  about the master's own axes, and the dictionary, `reduce`, disorientations and the inverse
  pole figure colours follow the same rotations. Nothing changes for masters in the usual
  setting (the bundled nickel and GaN); results indexed with others before should be indexed
  again. Found by [Tijmenvermeij](https://github.com/Tijmenvermeij) (#3).
- `zig build test` now runs the symmetry module's own tests, which it had left out.
- In the app, switching a master pattern off or on, or adding one, left patterns indexed on the
  spot naming phases by their old places in the list, and a pattern being drawn while the list
  was rebuilt could look up a phase no longer there. The pattern view could then draw the wrong
  phase's simulation, or fail with "Cannot read properties of undefined". Both are dropped now
  whenever the list changes.

## 0.2.0 — 2026-11-10

### Geometry

- The detector's geometry is fitted as a vote on the pattern centre and then a plane of source
  points: how the beam's source moves over the scan. The SE(3) pose fit is removed.
- The bundled nickel scan's `detector_pixel_size` is set to 70 µm (the file had 1, kikuchipy's
  value for unknown); see `testdata/README.md`.

### Simulator

- Master patterns are simulated natively from a CIF file (the app's Simulate tab and the Python
  API's `simulate`): a CIF reader, the Joy Monte Carlo energy and depth distribution from a small
  surrogate network, and a dynamical solve per energy bin.
- Bethe weak beams enter both the strong-beam matrix and the intensity. The weak-beam cutoff c₂ is
  exposed and defaults to 40, and the correction is on by default.
- The number of beams is limited by the device's workgroup memory (512, 1024 or 1536 beams for 16,
  32 or 48 KiB), not fixed at 512; each energy bin is compiled at the smallest size that fits, and
  strong beams past capacity are followed as weak beams.
- Per-site Debye–Waller factors and the Bethe cutoffs are editable; `edit_crystal` in the Python
  API.
- A simulated master can be added as a phase or saved as `.npz`.

### App

- Master view: globe, Lambert, stereographic and joint (single-square) Lambert projections, with
  zoom and pan; one hemisphere for centrosymmetric crystals and an N − S′ difference for the
  others; a stereogram mode (distance and eye separation, default 0.5 m and 60 mm); several masters
  can be switched between and toggled on or off; Ctrl + scroll rotates about the north pole.
- Crystal pane: the unit cell drawn by the engine, with an optional 3 × 3 × 3 supercell, a, b and c
  views over the picture, and a lock to the master's rotation.
- Energy and depth charts run from the beam's energy down to 0, with arrow-key navigation and an
  integrated view.
- The region of interest is drawn as a box on the map; the map takes arrow keys.
- The pattern stage (stored, filtered, background) and difference or split are chosen in place;
  the static background can be viewed.
- The Patterns tab is laid out as one card per processing step; the Simulate panel is reorganised
  with the run and its result at the top.
- What the file reader found and the simulator's summaries go to the log.

### Fixed

- Spherical indexing could give a pattern a wrong orientation and a low NCC depending on the GPU
  work before it: a dispatch's two uniform blocks could be split by the arena filling up, the
  first then overwritten before it ran (#2, by [Tijmenvermeij](https://github.com/Tijmenvermeij)). The master view's dispatch is
  guarded the same way.
- ANG and CTF exports write each phase's lattice parameters, read from ebsdsim and EMsoft masters
  and taken from the crystal for simulated ones, in place of `1 1 1 90 90 90`; a phase whose
  master carries none is refused (#1, by [Tijmenvermeij](https://github.com/Tijmenvermeij)).

## 0.1.0 — 2026-10-08

First release: indexing EBSD scans by dictionary matching against master patterns on the GPU
(Zig and WebGPU), as a browser app and a Python package.
