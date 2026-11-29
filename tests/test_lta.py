"""
Tests for building lipoteichoic acid (LT05, LT10, LT15, LT20) with Insane4MemPrO.

Run from the repository root with:  python -m unittest discover tests
"""

import filecmp
import os
import re
import unittest

import numpy as np

from test_insane4mempro import ROOT, build

LTA_DIR = os.path.join(ROOT, "mempro", "LTA_Components")
LENGTHS = {"LT05": 5, "LT10": 10, "LT15": 15, "LT20": 20}
CHARGES = {"LT05": -2, "LT10": -5, "LT15": -7, "LT20": -10}


def itp_atoms(name):
    """Bead names and total charge of an LTA topology."""
    names, charge, sec = [], 0.0, None
    with open(os.path.join(LTA_DIR, name + "_martini3.itp")) as f:
        for line in f:
            s = line.split(";")[0].strip()
            m = re.match(r"\[\s*(\w+)\s*\]", s)
            if m:
                sec = m.group(1)
                continue
            if sec == "atoms" and s:
                p = s.split()
                names.append(p[4])
                charge += float(p[6])
    return names, charge


def read_gro(path):
    """Returns ({resid: (resname, [(bead, xyz)])}, box)."""
    with open(path) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    mols = {}
    for l in lines[2:-1]:
        key = int(l[:5]), l[5:10].strip()
        mols.setdefault(key, []).append((l[10:15].strip(), np.array([float(l[20 + 8 * k:28 + 8 * k]) for k in range(3)])))
    return mols, np.array([float(x) for x in lines[-1].split()[:3]])


class TestLTATopologies(unittest.TestCase):
    def test_bead_counts_and_charges(self):
        for name, n in LENGTHS.items():
            names, charge = itp_atoms(name)
            # 16 anchor beads; per unit PO GR AL (odd) or PO GR + 4 GlcNAc beads (even); one virtual site per GlcNAc; 2 anchor virtual sites
            expect = 16 + sum(3 if u % 2 else 6 for u in range(1, n + 1)) + n // 2 + 2
            self.assertEqual(len(names), expect, name)
            self.assertEqual(len(set(names)), len(names), name + " bead names must be unique")
            self.assertAlmostEqual(charge, CHARGES[name], places=6, msg=name)


class TestLTABuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        itps = []
        for name in LENGTHS:
            itps += ["-lipid_itp", os.path.join(LTA_DIR, name + "_martini3.itp")]
        cls.log, cls.counts, gro = build(["-x", "10", "-y", "10", "-z", "30", "-u", "POPG:6", "-u", "LT05:1", "-u", "LT10:1",
                                          "-u", "LT15:1", "-u", "LT20:1", "-l", "POPE:3", "-l", "POPG:1"] + itps)
        cls.gro = gro
        cls.mols, cls.box = read_gro(gro)

    def lta(self, name):
        return [beads for (resid, resname), beads in self.mols.items() if resname == name]

    def test_all_lengths_built_with_itp_bead_order(self):
        self.assertNotIn("different bead names", self.log)
        for name in LENGTHS:
            mols = self.lta(name)
            self.assertGreater(len(mols), 0, name)
            names, _ = itp_atoms(name)
            for beads in mols:
                self.assertEqual([b for b, _ in beads], names, name)

    def test_backbone_is_continuous(self):
        # PO-GR bonds are 0.36-0.38 nm; reversed interpolation or a path offset stretches them about 2x
        for name, n in LENGTHS.items():
            for beads in self.lta(name):
                pos = dict(beads)
                d = []
                for u in range(1, n + 1):
                    d.append(np.linalg.norm(pos["PO%02d" % u] - pos["GR%02d" % u]))
                    if u < n:
                        d.append(np.linalg.norm(pos["GR%02d" % u] - pos["PO%02d" % (u + 1)]))
                self.assertLess(max(d), 0.6, name)

    def test_lt20_is_not_wrapped(self):
        # The full head group must stay on the placement path: about 17 nm, inside the box
        for beads in self.lta("LT20"):
            z = np.array([x[2] for _, x in beads])
            self.assertGreater(z.max() - z.min(), 14.0)
            self.assertLess(z.max() - z.min(), 20.0)

    def test_anchor_sugars_clear_of_other_lipids(self):
        # The Glc2 anchor reaches onto the neighbours' head groups; those lipids are removed so that a back-mapping
        # does not build a head group through a sugar ring
        anchor = ("S1A", "S1B", "S1C", "S2A", "S2B", "S2C")
        sugars = np.array([x for (resid, resname), beads in self.mols.items() if resname in LENGTHS for b, x in beads if b in anchor])
        others = np.array([x for (resid, resname), beads in self.mols.items() if resname in ("POPE", "POPG") for _, x in beads])
        d = sugars[:, None, :] - others[None, :, :]
        d[..., :2] -= self.box[:2] * np.round(d[..., :2] / self.box[:2])
        # Insane4MemPrO checks 0.35 nm before writing; the .gro keeps 0.001 nm per coordinate
        self.assertGreaterEqual(np.linalg.norm(d, axis=2).min(), 0.35 - 0.002)

    def test_topology_includes_lta(self):
        # Each LTA in the system is included after the Martini files, from a copy next to the topology
        top_dir = os.path.dirname(self.gro)
        with open(os.path.join(top_dir, "topol.top")) as f:
            includes = re.findall(r'^#include "([^"]+)"', f.read(), re.M)
        lta = [name + "_martini3.itp" for name in LENGTHS if self.counts.get(name, 0)]
        self.assertEqual(includes[-len(lta):], lta)
        for inc in lta:
            self.assertTrue(filecmp.cmp(os.path.join(top_dir, inc), os.path.join(LTA_DIR, inc), shallow=False), inc)
    def test_lta_clear_of_each_other(self):
        # LTA head groups all have the same shape, so neighbours put beads on top of each other at the same height
        # (down to 0.005 nm, which CG minimisation cannot undo) unless one is turned
        ltas = [np.array([x for _, x in beads]) for (resid, resname), beads in self.mols.items() if resname in LENGTHS]
        closest = np.inf
        for i in range(len(ltas)):
            for j in range(i + 1, len(ltas)):
                d = ltas[i][:, None, :] - ltas[j][None, :, :]
                d[..., :2] -= self.box[:2] * np.round(d[..., :2] / self.box[:2])
                closest = min(closest, np.linalg.norm(d, axis=2).min())
        # Insane4MemPrO checks 0.2 nm before writing; the .gro keeps 0.001 nm per coordinate
        self.assertGreaterEqual(closest, 0.2 - 0.002)

    def test_counts_match_coordinates(self):
        built = {}
        for (resid, resname) in self.mols:
            built[resname] = built.get(resname, 0) + 1
        for name in ("POPE", "POPG") + tuple(LENGTHS):
            self.assertEqual(built.get(name, 0), self.counts.get(name, 0), name)

    def test_neutral(self):
        q = -self.counts.get("POPG", 0) + sum(CHARGES[n] * self.counts.get(n, 0) for n in LENGTHS)
        q += self.counts.get("NA", 0) - self.counts.get("CL", 0)
        self.assertEqual(q, 0)



class TestLTAIncludesWithoutLipidItp(unittest.TestCase):
    def test_shipped_topology_included(self):
        # Without -lipid_itp, the topology shipped in mempro/LTA_Components is copied and included
        log, counts, gro = build(["-x", "8", "-y", "8", "-z", "25", "-u", "POPG:4", "-u", "LT10:1", "-l", "POPG:1"])
        top_dir = os.path.dirname(gro)
        with open(os.path.join(top_dir, "topol.top")) as f:
            top = f.read()
        self.assertIn('#include "LT10_martini3.itp"', top)
        self.assertNotIn("LT20_martini3.itp", top)
        self.assertTrue(filecmp.cmp(os.path.join(top_dir, "LT10_martini3.itp"), os.path.join(LTA_DIR, "LT10_martini3.itp"), shallow=False))


if __name__ == "__main__":
    unittest.main()
