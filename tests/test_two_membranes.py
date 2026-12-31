"""
Tests of the starts a -dm search takes from the protein's transmembrane segments (mempro/two_membranes.py).

    python -m unittest discover -s tests -p "test_two_membranes.py"

The searches on whole complexes are in test_dual_membrane.py (MEMPRO_SLOW_TESTS=1).
"""

import gzip
import os
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mempro"))
import two_membranes  # noqa: E402


def helix(at, axis=(0, 0, 1.0), n=26, name="LEU"):
    axis = np.array(axis) / np.linalg.norm(axis)
    a = np.cross(axis, [1.0, 0.1, 0]); a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    k = np.arange(n)[:, None]
    xyz = np.array(at) + axis * 1.5 * (k - (n - 1) / 2) + 2.3 * (np.cos(np.radians(100 * k)) * a + np.sin(np.radians(100 * k)) * b)
    return xyz, [name] * n


def barrel(at, strands=16, radius=12.5, tilt=38.0, n=11):
    """Strands on a cylinder along z, each tilted by the same angle and paired with the next."""
    out = []
    for s in range(strands):
        h = 3.3 * np.cos(np.radians(tilt)) * (np.arange(n) - (n - 1) / 2) * (1 if s % 2 else -1)
        turn = 2 * np.pi * s / strands + h * np.tan(np.radians(tilt)) / radius
        out.append(np.c_[radius * np.cos(turn), radius * np.sin(turn), h] + np.array(at))
    return np.concatenate(out), ["THR"] * (strands * n)


def together(*parts):
    return np.concatenate([p[0] for p in parts]), [r for p in parts for r in p[1]]


def turned(xyz, seed):
    q = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    return xyz @ (q * np.sign(np.linalg.det(q))).T, (q * np.sign(np.linalg.det(q)))


def data(folder, name):
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as f:
        f.write(gzip.open(os.path.join(ROOT, "tests", "data", folder, name), "rt").read())
    try:
        return two_membranes.read_backbone(f.name)
    finally:
        os.unlink(f.name)


class Segments(unittest.TestCase):
    def test_a_barrel_is_a_closed_ring(self):
        xyz, _ = turned(barrel((5, 5, 0))[0], 1)
        found = two_membranes.barrels(xyz)
        self.assertEqual([b[2] for b in found], [16])
        # with a quarter of its strands missing it is an open sheet
        self.assertEqual(two_membranes.barrels(xyz[: 11 * 7]), [])

    def test_a_helix_needs_to_be_hydrophobic(self):
        self.assertEqual(len(two_membranes.helices(*helix((0, 0, 0)))[0]), 1)
        self.assertEqual(len(two_membranes.helices(*helix((0, 0, 0), name="LYS"))[0]), 0)

    def test_barrel_over_the_side_of_its_helices(self):
        # barrel in the outer membrane, 130 A up and 50 A to one side; helices in the inner one
        parts = [barrel((50, 0, 130))] + [helix((14 * i, 14 * j, 0), (0.1 * i, 0.1 * j, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        xyz, names = together(*parts)
        for seed in range(4):
            x, r = turned(xyz, seed)
            found = two_membranes.starts(x, names)
            (normal, inner, outer), _ = max(found, key=lambda f: f[0][0] @ r[:, 2])
            self.assertGreater(normal @ r[:, 2], np.cos(np.radians(8)))
            self.assertAlmostEqual(outer - inner, 130, delta=8)

    def test_two_belts_of_helices(self):
        belt = [helix((25 * np.cos(a), 25 * np.sin(a), z)) for z in (0, 76) for a in np.arange(0, 6.2, 0.6)]
        x, r = turned(together(*belt)[0], 3)
        ((normal, inner, outer), _), = two_membranes.starts(x, together(*belt)[1])
        self.assertGreater(abs(normal @ r[:, 2]), 0.99)
        self.assertAlmostEqual(outer - inner, 76, delta=2)

    def test_one_membrane_gives_no_starts(self):
        self.assertEqual(two_membranes.starts(*together(*[helix((12 * i, 0, 3 * i)) for i in range(8)])), [])
        self.assertEqual(two_membranes.starts(*helix((0, 0, 0), name="LYS")), [])

    def test_known_complexes(self):
        for folder, name, strands, apart in (("MacAB-TolC", "5NIK-cg.pdb.gz", 12, 272), ("AcrAB-TolC", "cpx_4264-cg.pdb.gz", 12, 275),
                                             ("TOC-TIC", "7XZI-cg.pdb.gz", 16, 132)):
            xyz, names = data(folder, name)
            self.assertGreaterEqual(two_membranes.barrels(xyz)[0][2], strands)
            gaps = [outer - inner for (_, inner, outer), _ in two_membranes.starts(xyz, names)]
            self.assertLess(min(abs(g - apart) for g in gaps), 12, (folder, gaps))


class Frame(unittest.TestCase):
    """What -dm puts along z before its search: the long axis, or the segments' normal where that is far from it."""

    def turned(self, xyz, normals):
        import jax.numpy as jnp
        from mempro import MemPrO
        p = types.SimpleNamespace(**{k: jnp.asarray(xyz) for k in ("surface_poses", "poses", "all_poses", "spheres")}, normals=0)
        angle, used = MemPrO.PDB_helper.align_long_axis(p, normals)
        return np.asarray(p.all_poses), used

    def setUp(self):
        sys.path.insert(0, ROOT)
        self.points = np.random.default_rng(1).uniform(-1, 1, (4000, 3))

    def test_two_channels_side_by_side(self):
        # wider (x) than tall (z): the long axis lies in the membranes, and the segments' normal stays along z
        box = self.points * [80, 40, 65]
        out, used = self.turned(box, [np.array([0, 0, 1.0])])
        self.assertTrue(used)
        self.assertLess(np.abs(out - box).max(), 0.01)

    def test_a_long_complex(self):
        # 20 degrees from its long axis, the segments leave it as it is without them
        box = self.points * [40, 40, 150]
        tilted = np.array([np.sin(np.radians(20)), 0, np.cos(np.radians(20))])
        a, used = self.turned(box, [tilted])
        self.assertFalse(used)
        self.assertLess(np.abs(a - self.turned(box, [])[0]).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
