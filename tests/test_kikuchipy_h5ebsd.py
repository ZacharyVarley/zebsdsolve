"""The results with the patterns, exported as a kikuchipy h5ebsd (numpy, h5py, native build).

The nickel scan is indexed and written to .h5, once as the scan has its detector and once with
the detector turned off its nominal attitude. Read back with h5py, the file has kikuchipy's
layout, dataset by dataset as kikuchipy 0.13's writer lays it out (a file kikuchipy wrote is the
reference: the names, types and shapes below are its); its patterns are the scan's as stored,
its static background the file's; its crystal map holds the engine's orientations (passive
Bunge angles in kikuchipy's frame, computed back here from their definition), phases and scores;
its pattern centre is the geometry's at the map's reference cell; and kikuchipy's detector
matrix, built here from kikuchipy's definition with the angles in the file, is the engine's
detector pose. Where kikuchipy is installed, kikuchipy.load reads the file.
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from zebsdsolve import Solver  # noqa: E402

DATA = Path(os.environ.get("ZEBSDSOLVE_TESTDATA", ROOT / "testdata"))
SCAN = DATA / "nickel" / "patterns_v2.h5"
NI = DATA / "nickel" / "Ni_master_20kV.npz"
ROWS, COLS, H, W = 55, 75, 60, 60
N = ROWS * COLS

# kikuchipy's layout: (numpy dtype, shape) of every dataset ("group" for a group)
LAYOUT = {
    "manufacturer": ("|S10", (1,)),
    "version": (None, (1,)),
    "Scan 1": "group",
    "Scan 1/EBSD": "group",
    "Scan 1/EBSD/Data": "group",
    "Scan 1/EBSD/Data/patterns": ("|u1", (N, H, W)),
    "Scan 1/EBSD/CrystalMap": "group",
    "Scan 1/EBSD/CrystalMap/manufacturer": ("|S5", (1,)),
    "Scan 1/EBSD/CrystalMap/version": (None, (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/data": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/data/Phi": ("<f8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/id": ("<i8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/is_in_data": ("|b1", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/phase_id": ("<i8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/phi1": ("<f8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/phi2": ("<f8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/x": ("<f8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/y": ("<f8", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/scores": ("<f4", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/nmi": ("<f4", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/data/z": ("<f4", (N,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/header/grid_type": ("|S7", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/nx": ("<i8", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/ny": ("<i8", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/color": ("|S9", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/name": (None, (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/point_group": ("|S5", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/space_group": ("<i8", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/structure": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/structure/atoms": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/structure/lattice": "group",
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/structure/lattice/abcABG": ("<f8", (6,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/phases/0/structure/lattice/baserot": ("<f8", (3, 3)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/rotations_per_point": ("<i8", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/scan_unit": ("|S3", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/x_step": ("<f8", (1,)),
    "Scan 1/EBSD/CrystalMap/crystal_map/header/y_step": ("<f8", (1,)),
    "Scan 1/EBSD/Header": "group",
    "Scan 1/EBSD/Header/azimuth_angle": ("<f8", (1,)),
    "Scan 1/EBSD/Header/binning": ("<f8", (1,)),
    "Scan 1/EBSD/Header/detector_pixel_size": ("<f8", (1,)),
    "Scan 1/EBSD/Header/elevation_angle": ("<f8", (1,)),
    "Scan 1/EBSD/Header/n_columns": ("<i8", (1,)),
    "Scan 1/EBSD/Header/n_rows": ("<i8", (1,)),
    "Scan 1/EBSD/Header/pattern_height": ("<i8", (1,)),
    "Scan 1/EBSD/Header/pattern_width": ("<i8", (1,)),
    "Scan 1/EBSD/Header/pcx": ("<f8", (ROWS, COLS)),
    "Scan 1/EBSD/Header/pcy": ("<f8", (ROWS, COLS)),
    "Scan 1/EBSD/Header/pcz": ("<f8", (ROWS, COLS)),
    "Scan 1/EBSD/Header/sample_tilt": ("<f8", (1,)),
    "Scan 1/EBSD/Header/static_background": ("|u1", (H, W)),
    "Scan 1/EBSD/Header/step_x": ("<f8", (1,)),
    "Scan 1/EBSD/Header/step_y": ("<f8", (1,)),
    "Scan 1/EBSD/Header/twist_angle": ("<f8", (1,)),
    "Scan 1/SEM": "group",
    "Scan 1/SEM/Header": "group",
    "Scan 1/SEM/Header/beam_energy": (None, (1,)),
    "Scan 1/SEM/Header/magnification": ("<i8", (1,)),
    "Scan 1/SEM/Header/microscope": ("|S1", (1,)),
    "Scan 1/SEM/Header/working_distance": ("<i8", (1,)),
}


def passive(q):
    """The matrices of v -> q v q* ((w, x, y, z) rows): sample to crystal."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def from_bunge(e):
    """The passive matrices of Bunge angles: g = Rz(phi2) Rx(Phi) Rz(phi1)."""
    p1, big, p2 = e[:, 0], e[:, 1], e[:, 2]
    c1, s1, c, s, c2, s2 = np.cos(p1), np.sin(p1), np.cos(big), np.sin(big), np.cos(p2), np.sin(p2)
    return np.stack([
        np.stack([c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s], -1),
        np.stack([-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s], -1),
        np.stack([s1 * s, -c1 * s, c], -1)], -2)


def rotation(v):
    """The rotation by the rotation vector v (Rodrigues)."""
    th = np.linalg.norm(v)
    if th == 0:
        return np.eye(3)
    k = np.asarray(v) / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx


def kikuchipy_matrix(sigma, theta, omega, gamma):
    """kikuchipy's passive sample-to-detector matrix, from its definition: the detector's axes
    (rows), starting along the sample's y, z and x, turned about the first by -sigma then theta,
    about the second by -omega, about the third by -gamma (each about its axis as turned)."""
    b = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    for i, angle in zip([0, 0, 1, 2], [-sigma, theta, -omega, -gamma]):
        b = b @ rotation(b[i] * angle).T
    return b


def engine_pose(geo):
    """The engine's detector axes (row, column, normal) in the sample frame, as columns
    (geometry.zig: the nominal attitude, then the rotation vector in the detector's axes)."""
    a = np.radians(geo["detector_tilt_deg"] - geo["sample_tilt_deg"])
    s, c = np.sin(a), np.cos(a)
    return np.array([[-s, 0, c], [0, 1, 0], [-c, 0, -s]]) @ rotation(geo["rot"])


class KikuchipyH5ebsd(unittest.TestCase):
    def export(self, **geometry):
        s = Solver()
        s.open(str(SCAN))
        s.add_phase(str(NI))
        if geometry:
            s.set_geometry(**geometry)
        r = s.index()
        d = tempfile.mkdtemp(prefix="zebsdsolve-h5ebsd-")
        path = os.path.join(d, "nickel.h5")
        s.export(path)
        return s, r, path

    def check_file(self, s, r, path):
        geo = s.geometry
        with h5py.File(path, "r") as f:
            # kikuchipy's layout, dataset by dataset
            seen = {}
            f.visititems(lambda name, obj: seen.__setitem__(name, "group" if isinstance(obj, h5py.Group) else (obj.dtype.str, obj.shape)))
            for name, want in LAYOUT.items():
                self.assertIn(name, seen)
                if want == "group" or want[0] is None:
                    self.assertEqual(want == "group", seen[name] == "group", name)
                    continue
                self.assertEqual(want, seen[name], name)
            self.assertEqual(set(seen), set(LAYOUT), "nothing more, nothing less")
            self.assertEqual(f["manufacturer"][0], b"kikuchipy")
            self.assertEqual(f["Scan 1/EBSD/CrystalMap/manufacturer"][0], b"orix")
            # (h5py reads an enumeration of FALSE 0 and TRUE 1 over a byte, and only that, as numpy's bool)
            self.assertTrue(f["Scan 1/EBSD/CrystalMap/crystal_map/data/is_in_data"][()].all())
            cm = f["Scan 1/EBSD/CrystalMap/crystal_map"]
            hd = f["Scan 1/EBSD/Header"]
            # the patterns as stored, the static background the file's
            pats = f["Scan 1/EBSD/Data/patterns"]
            for c in (0, 1234, N - 1):
                np.testing.assert_array_equal(pats[c].astype(np.float32), s.pattern(c, processed=False, full=True))
            s.configure(static_background="file")
            np.testing.assert_array_equal(hd["static_background"][()].astype(np.float32), s.pattern(0, processed="background", full=True))
            # the orientations: passive Bunge angles in kikuchipy's frame (the engine's), the phases, the scores
            e = np.stack([cm["data/phi1"][()], cm["data/Phi"][()], cm["data/phi2"][()]], -1)
            q = r["quaternions"].reshape(-1, 4).astype(np.float64)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            self.assertLess(np.abs(from_bunge(e) - passive(q)).max(), 1e-5)
            np.testing.assert_array_equal(cm["data/phase_id"][()], r["phase"].ravel())
            np.testing.assert_array_equal(cm["data/scores"][()], r["ncc"].ravel().astype(np.float32))
            self.assertEqual(cm["header/phases/0/point_group"][0], b"m-3m")
            self.assertEqual(int(cm["header/phases/0/space_group"][0]), 225)
            np.testing.assert_allclose(cm["header/phases/0/structure/lattice/baserot"][()], np.eye(3), atol=1e-12)
            np.testing.assert_allclose(cm["data/x"][()].reshape(ROWS, COLS)[0, :3], [0, geo["step_x_um"], 2 * geo["step_x_um"]])
            # the pattern centre: the geometry's at the map's reference cell (its middle)
            pc = np.stack([hd["pcx"][()], hd["pcy"][()], hd["pcz"][()]], -1)
            np.testing.assert_allclose(pc[ROWS // 2, COLS // 2], geo["pc"], atol=1e-9)
            # kikuchipy's detector matrix with the file's angles is the engine's pose
            m = kikuchipy_matrix(np.radians(hd["sample_tilt"][0]), np.radians(hd["elevation_angle"][0]), np.radians(hd["azimuth_angle"][0]), np.radians(hd["twist_angle"][0]))
            R = engine_pose(geo)
            np.testing.assert_allclose(m, np.stack([R[:, 1], -R[:, 0], R[:, 2]]), atol=1e-9)
            self.assertEqual(float(hd["sample_tilt"][0]), geo["sample_tilt_deg"])
        try:
            import kikuchipy as kp
        except ImportError:
            return
        sig = kp.load(path)
        self.assertEqual(sig.data.shape, (ROWS, COLS, H, W))
        self.assertEqual(sig.xmap.shape, (ROWS, COLS))
        self.assertEqual(sig.detector.pc.shape, (ROWS, COLS, 3))

    def test_nominal(self):
        s, r, path = self.export()
        self.check_file(s, r, path)
        with h5py.File(path, "r") as f:
            hd = f["Scan 1/EBSD/Header"]
            self.assertAlmostEqual(float(hd["elevation_angle"][0]), s.geometry["detector_tilt_deg"], places=9)
            self.assertAlmostEqual(float(hd["azimuth_angle"][0]), 0.0, places=9)
            self.assertAlmostEqual(float(hd["twist_angle"][0]), 0.0, places=9)
        s.close()

    def test_turned_detector(self):
        s, r, path = self.export(detector_tilt_deg=3.0, rot=[0.02, -0.03, 0.015])
        self.check_file(s, r, path)
        s.close()


if __name__ == "__main__":
    unittest.main()
