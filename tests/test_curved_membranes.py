"""Membranes with one curvature or two: the fit (MemPrO -c), its shape (membrane_height) and the build (-curv_xy)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mempro"))
import curved_shape  # noqa: E402
from curved_shape import CurvedMembrane, roll, unroll  # noqa: E402
from mempro.MemPrO import membrane_height, torus_patch  # noqa: E402

# dome, bowl, ridge, trough, unequal, saddle, flat (1/nm)
SHAPES = ((0.1, 0.1), (-0.1, -0.1), (0.12, 0.0), (0.0, -0.12), (-0.16, -0.11), (0.1, -0.08), (0.0, 0.0))


def helices(path, curv_x, curv_y, spread, turn=None):
    """Writes a protein (Martini beads, A) of transmembrane helices, each along the normal of a membrane with these
    curvatures (1/A), spaced evenly over it out to spread (A) from its middle along x and y."""
    seq = ["LYS", "SER"] + ["LEU", "ALA", "LEU", "VAL"] * 5 + ["LEU", "SER", "ASP"]
    rows, serial, chain = [], 0, 0
    for u in np.arange(-spread[0], spread[0] + 1, 15.0):
        for v in np.arange(-spread[1], spread[1] + 1, 15.0):
            up = chain % 2 * 2 - 1
            for i, name in enumerate(seq):
                h = up * 1.5 * (i - len(seq) / 2 + 0.5)
                ang = np.radians(100 * i)
                for bead, r in (("BB", 2.3),) + ((("SC1", 5.0),) if name != "ALA" else ()):
                    at = np.array([[u + r * np.cos(ang), v + r * np.sin(ang), h]])
                    xyz = roll(at / 10, 10 * curv_x, 10 * curv_y)[0] * 10
                    serial += 1
                    rows.append((serial, bead, name, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"[chain % 62],
                                 i + 1, xyz if turn is None else turn @ xyz))
            chain += 1
    with open(path, "w") as f:
        for n, bead, name, c, i, xyz in rows:
            f.write("ATOM  %5d  %-3s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00\n" % (n, bead, name, c, i, *xyz))
        f.write("END\n")


class TestShape(unittest.TestCase):
    def test_height_is_the_distance_to_the_membrane(self):
        rng = np.random.default_rng(0)
        for kx, ky in SHAPES:
            flat = np.column_stack((rng.uniform(-6, 6, (200, 2)), rng.uniform(-3, 3, 200)))
            xyz = roll(flat, kx, ky)
            np.testing.assert_allclose(unroll(xyz, kx, ky), flat, atol=1e-6)
            h = np.asarray(membrane_height(10 * xyz, kx / 10, ky / 10))
            np.testing.assert_allclose(h, 10 * flat[:, 2], atol=2e-3)

    def test_equal_curvatures_are_a_sphere(self):
        xyz = np.random.default_rng(1).uniform(-40, 40, (200, 3))
        for k in (0.01, -0.01):
            sphere = np.sign(k) * (np.linalg.norm(xyz + [0, 0, 1 / k], axis=1) - 100)
            np.testing.assert_allclose(np.asarray(membrane_height(xyz, k, k)), sphere, atol=1e-3)

    def test_dummy_membrane_lies_on_the_midplane(self):
        for kx, ky in SHAPES:
            xyz, normals = torus_patch(0.3, 60, kx / 10, ky / 10)
            np.testing.assert_allclose(np.asarray(membrane_height(xyz, kx / 10, ky / 10)), 0, atol=2e-3)
            np.testing.assert_allclose(np.asarray(membrane_height(xyz + 5 * normals, kx / 10, ky / 10)), 5, atol=2e-3)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-9)


class TestLeastBending(unittest.TestCase):
    def test_patch_is_kept_and_the_box_is_filled(self):
        ang = np.linspace(0, 2 * np.pi, 60)
        ring = np.stack((4 * np.cos(ang), 4 * np.sin(ang), 0 * ang), axis=1)
        for kx, ky in SHAPES:
            m = CurvedMembrane(kx, ky, protein=roll(ring, kx, ky), quiet=True)
            gx, gy = np.meshgrid(m.x, m.y, indexing="ij")
            on = np.stack((gx, gy, m.z), axis=-1)[m.patch]
            np.testing.assert_allclose(unroll(on, kx, ky)[:, 2], 0, atol=1e-6)
            # no steps, across the edges of the periodic box either
            for axis in (0, 1):
                step = np.abs(np.roll(m.z, -1, axis) - m.z).max()
                self.assertLess(step, 1.2 * m.d[axis] * np.tan(np.radians(curved_shape.MAX_SLOPE)))

    def test_the_free_membrane_bends_no_more_than_the_patch(self):
        # a protein 16 nm across in a membrane of radius 11 nm, as 21JT, an ATP synthase dimer
        ang = np.linspace(0, 2 * np.pi, 60)
        ring = np.stack((8 * np.cos(ang), 8 * np.sin(ang), 0 * ang), axis=1)
        m = CurvedMembrane(0.09, 0.09, protein=roll(ring, 0.09, 0.09), quiet=True)
        self.assertLess(max(m.box), 26)
        self.assertLess(np.percentile(abs(m.mean[~m.patch]), 95), 1.15 * 0.09)


class TestBuild(unittest.TestCase):
    def build(self, *args):
        folder = tempfile.mkdtemp(prefix="insane_xy_")
        self.addCleanup(shutil.rmtree, folder, True)
        out = subprocess.run([sys.executable, os.path.join(ROOT, "mempro", "Insane4MemPrO.py"), "-l", "POPC", "-sol", "W",
                              "-z", "16", "-o", "sys.gro", "-p", "topol.top", *args], cwd=folder, capture_output=True, text=True)
        return out, os.path.join(folder, "sys.gro")

    def test_lipids_follow_the_shape(self):
        for pair in ("0.1,0.1", "0.12,0", "-0.16,-0.1", "0.1,-0.08"):
            kx, ky = (float(c) for c in pair.split(","))
            out, gro = self.build("-curv_xy", pair)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            with open(gro) as f:
                lines = f.read().split("\n")
            n = int(lines[1])
            xyz = np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in lines[2:2 + n] if r[10:15].strip() == "PO4"])
            box = [float(v) for v in lines[2 + n].split()[:2]]
            xyz[:, 0] -= box[0] / 2
            xyz[:, 1] -= box[1] / 2
            xyz = xyz[np.hypot(xyz[:, 0], xyz[:, 1]) < 2.5]
            # the system is moved in z: find the midplane, with the leaflets 3.3 nm apart about it, as in a flat membrane
            def scatter(z0):
                h = unroll(xyz - [0, 0, z0], kx, ky)[:, 2]
                return h, abs(h).std() + 10 * (min((h > 0).sum(), (h < 0).sum()) < 0.3 * len(h))
            h = scatter(min(np.arange(0, 16, 0.05), key=lambda z: scatter(z)[1]))[0]
            self.assertAlmostEqual(np.median(h[h > 0]) - np.median(h[h < 0]), 3.29, delta=0.15, msg=pair)
            self.assertLess(abs(h).std(), 0.25, msg=pair)

    def test_the_box_is_as_tall_as_the_membrane_needs(self):
        out, gro = self.build("-curv_xy", "0.1,0.1", "-z", "1")
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
        with open(gro) as f:
            lines = f.read().split("\n")
        n = int(lines[1])
        z = [float(r[36:44]) for r in lines[2:2 + n] if r[5:10].strip() == "POPC"]
        height = float(lines[2 + n].split()[2])
        self.assertGreater(height - (max(z) - min(z)), 3)
        self.assertLess(height - (max(z) - min(z)), 6)

    def test_one_way_of_giving_the_curvature(self):
        for args in (("-curv_xy", "0.1,0.1", "-curv", "0.1,0.1,1"), ("-curv_xy", "0.1")):
            self.assertNotEqual(self.build(*args)[0].returncode, 0)


class TestFit(unittest.TestCase):
    """MemPrO -c finds the shape a protein was made for."""

    def fit(self, curv_x, curv_y, spread, *args):
        folder = tempfile.mkdtemp(prefix="mempro_c_")
        self.addCleanup(shutil.rmtree, folder, True)
        c, s = np.cos(1.1), np.sin(1.1)
        turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        helices(os.path.join(folder, "p.pdb"), curv_x, curv_y, spread, turn)
        out = subprocess.run([sys.executable, os.path.join(ROOT, "mempro", "MemPrO.py"), "-f", "p.pdb", "-c", "-side", "off", "-o", "out",
                              "-seed", "1", *args], cwd=folder, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
        with open(os.path.join(folder, "out", "Rank_1", "info_rank_1.txt")) as f:
            info = f.read()
        kind = re.search(r"Membrane shape \(-cs\): (.*?) \(", info).group(1)
        return kind, sorted((abs(float(v)) for v in re.search(r"x and y[^:]*: *(\S+) (\S+)", info).groups()), reverse=True), info

    def test_flat_protein_is_not_fitted_with_curves(self):
        kind, curvs, info = self.fit(0, 0, (15, 15))
        self.assertEqual((kind, curvs), ("flat", [0, 0]))
        self.assertIn("No curved membrane was tried", info)

    def test_ridge(self):
        kind, curvs, info = self.fit(0.012, 0, (60, 30))
        self.assertEqual(kind, "two curvatures", info)
        self.assertAlmostEqual(curvs[0], 0.012, delta=0.002)
        self.assertLess(curvs[1], 0.003)

    def test_sphere(self):
        kind, curvs, info = self.fit(0.011, 0.011, (45, 45))
        for c in curvs:
            self.assertAlmostEqual(c, 0.011, delta=0.002)


if __name__ == "__main__":
    unittest.main()
