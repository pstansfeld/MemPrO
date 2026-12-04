"""
Tests for reading .gro and mmCIF inputs (mempro/structure_io.py).

Run from the repository root with:  python -m unittest discover tests
The QmcA structures are written out as .gro and .cif, read back, and loaded by MemPrO, which must give the same
beads as loading the PDB.
"""

import gzip
import os
import shutil
import tempfile
import unittest

import numpy as np

from mempro import structure_io
from mempro.MemPrO import PDB_helper, Reses, detect_symmetry_axis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QMCA = os.path.join(ROOT, "tests", "data", "QmcA", "QmcA.pdb.gz")
QMCA_CG = os.path.join(ROOT, "tests", "data", "QmcA", "QmcA-cg.pdb.gz")


def pdb_atoms(path):
    """(name, resname, chain, resid, xyz, b) of the ATOM lines of a gzipped PDB."""
    atoms = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("ATOM"):
                atoms.append((line[12:16].strip(), line[17:20].strip(), line[21], int(line[22:26]),
                              [float(line[30:38]), float(line[38:46]), float(line[46:54])], float(line[60:66])))
    return atoms


def write_gro(atoms, path, extra=(), precision=3):
    """atoms (and extra, e.g. solvent) as a .gro file, coordinates in nm."""
    width = precision + 5
    rows = list(atoms) + list(extra)
    with open(path, "w") as out:
        out.write("test\n%5d\n" % len(rows))
        for serial, (name, resname, _chain, resid, xyz, _b) in enumerate(rows, 1):
            out.write("%5d%-5s%5s%5d" % (resid % 100000, resname, name, serial % 100000) +
                      "".join("%*.*f" % (width, precision, v / 10) for v in xyz) + "\n")
        out.write("%10.5f%10.5f%10.5f\n" % (10, 10, 10))


def write_cif(atoms, path, chain_names=None, extra_rows=""):
    with open(path, "w") as out:
        out.write("data_test\n#\nloop_\n")
        for col in ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
                    "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z",
                    "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id",
                    "pdbx_PDB_model_num"):
            out.write("_atom_site.%s\n" % col)
        for serial, (name, resname, chain, resid, xyz, b) in enumerate(atoms, 1):
            chain = (chain_names or {}).get(chain, chain)
            quoted = '"%s"' % name if "'" in name else name
            out.write("ATOM %d %s %s . %s %s %d ? %.3f %.3f %.3f 1.00 %.2f %d %s %s %s 1\n"
                      % (serial, name[0], quoted, resname, chain, resid, *xyz, b, resid, resname, chain, quoted))
        out.write(extra_rows)
        out.write("#\nloop_\n_pdbx_struct_oper_list.id\n1\n#\n")


class TestStructureIO(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.atoms = pdb_atoms(QMCA)
        cls.cg_atoms = pdb_atoms(QMCA_CG)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def ungzip(self, src, name):
        with gzip.open(src, "rt") as fh, open(self.path(name), "w") as out:
            out.write(fh.read())
        return self.path(name)

    def load(self, fn, weights=False):
        helper = PDB_helper(fn, weights, 0, np.array([]), False, False)
        helper.load_pdb()
        return helper

    def assert_same_load(self, pdb, other, tol, weights=False):
        a = self.load(pdb, weights)
        b = self.load(other, weights)
        self.assertEqual(a.poses.shape, b.poses.shape)
        np.testing.assert_array_equal(np.asarray(a.bead_types), np.asarray(b.bead_types))
        np.testing.assert_array_equal(np.asarray(a.reses), np.asarray(b.reses))
        np.testing.assert_allclose(np.asarray(a.poses), np.asarray(b.poses), atol=tol)
        np.testing.assert_allclose(np.asarray(a.b_vals), np.asarray(b.b_vals), atol=1e-6)

    def test_format_from_suffix(self):
        self.assertEqual(structure_io.structure_format("a/b.GRO"), "gro")
        self.assertEqual(structure_io.structure_format("b.cif"), "cif")
        self.assertEqual(structure_io.structure_format("b.mmcif"), "cif")
        self.assertEqual(structure_io.structure_format("b.pdb"), "pdb")

    def test_pdb_used_as_it_is(self):
        self.assertEqual(structure_io.as_pdb("x.pdb", self.tmp), "x.pdb")

    def test_atomistic_gro_loads_as_pdb(self):
        gro = self.path("QmcA.gro")
        # Water and ions in the .gro are not protein
        solvent = [("OW", "SOL", "", 1, [1.0, 2.0, 3.0], 0), ("NA", "NA", "", 2, [4.0, 5.0, 6.0], 0)]
        write_gro(self.atoms, gro, extra=solvent)
        pdb = structure_io.as_pdb(gro, self.tmp, list(Reses))
        read = structure_io.read_gro(gro, list(Reses))
        self.assertEqual(sum(a["record"] == "HETATM" for a in read), 2)
        # .gro positions are to 0.01 A
        self.assert_same_load(self.ungzip(QMCA, "QmcA.pdb"), pdb, tol=6e-3)

    def test_cg_gro_loads_as_pdb(self):
        gro = self.path("QmcA-cg.gro")
        write_gro(self.cg_atoms, gro, precision=4)
        pdb = structure_io.as_pdb(gro, self.tmp, list(Reses))
        self.assertFalse(self.load(pdb).detect_atomistic())
        self.assert_same_load(self.ungzip(QMCA_CG, "QmcA-cg.pdb"), pdb, tol=6e-4)

    def test_gro_chains_from_residue_numbering(self):
        atoms = [a for a in self.atoms if a[2] == "A" and a[3] <= 30]
        gro = self.path("two.gro")
        write_gro(atoms + atoms, gro)
        chains = [a["chain"] for a in structure_io.read_gro(gro, list(Reses))]
        self.assertEqual(sorted(set(chains)), ["A", "B"])
        self.assertEqual(chains.count("A"), len(atoms))

    def test_gro_histidine_variants(self):
        gro = self.path("his.gro")
        write_gro([("CA", "HSD", "A", 1, [0, 0, 0], 0), ("CA", "HIE", "A", 2, [3.8, 0, 0], 0)], gro)
        read = structure_io.read_gro(gro, list(Reses))
        self.assertEqual([a["resname"] for a in read], ["HIS", "HIS"])
        self.assertTrue(all(a["record"] == "ATOM" for a in read))

    def test_cif_loads_as_pdb_with_bfactors(self):
        cif = self.path("QmcA.cif")
        write_cif(self.atoms, cif)
        pdb = structure_io.as_pdb(cif, self.tmp, list(Reses))
        self.assert_same_load(self.ungzip(QMCA, "QmcA.pdb"), pdb, tol=1e-5, weights=True)

    def test_cif_long_chain_names_alt_locs_and_models(self):
        atoms = [a for a in self.atoms if a[2] == "A" and a[3] <= 3]
        n = len(atoms)
        name, resname, chain, resid, xyz, b = atoms[1]
        extra = (
            # Second alternate location of an atom with a first: dropped
            "ATOM 9001 C %s B %s A %d ? 0 0 0 1.00 5.00 %d %s AA %s 1\n" % (name, resname, resid, resid, resname, name) +
            # A ligand, and an atom of a second model: dropped from the protein / ignored
            "HETATM 9002 C C1 . LIG B . ? 1 1 1 1.00 5.00 1 LIG BB C1 1\n"
            "ATOM 9003 N N . MET A 1 ? 1 1 1 1.00 5.00 1 MET AA N 2\n")
        cif = self.path("alt.cif")
        write_cif(atoms, cif, chain_names={"A": "AA"}, extra_rows=extra)
        with open(cif) as fh:
            text = fh.read()
        # Give the copied atom an alternate location A
        text = text.replace("ATOM 2 %s %s . " % (name[0], name), "ATOM 2 %s %s A " % (name[0], name), 1)
        with open(cif, "w") as fh:
            fh.write(text)
        read = structure_io.read_cif(cif)
        self.assertEqual(len(read), n + 1)
        self.assertEqual([a["record"] for a in read].count("HETATM"), 1)
        self.assertEqual(sorted(set(a["chain"] for a in read)), ["A", "B"])

    def test_cif_quoted_atom_names(self):
        tokens = structure_io._cif_tokens("""ATOM 1 O "O5'" 'it''s' x'y . """)
        self.assertEqual(tokens, ["ATOM", "1", "O", "O5'", "it''s", "x'y", "."])

    def test_symmetry_from_cif_chains(self):
        # Four copies of a chain around z, as chains named Ch1..Ch4
        rng = np.random.default_rng(0)
        points = rng.normal(size=(30, 3)) * 5
        atoms = []
        for k in range(4):
            angle = k * np.pi / 2
            rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            for resid, p in enumerate(points @ rot.T, 1):
                atoms.append(("CA", "ALA", "Ch%d" % (k + 1), resid, list(p), 20.0))
        cif = self.path("c4.cif")
        write_cif(atoms, cif)
        pdb = structure_io.as_pdb(cif, self.tmp, list(Reses))
        _axis, order, rmsd = detect_symmetry_axis(pdb)
        self.assertEqual(order, 4)
        self.assertLess(rmsd, 1e-2)

    def test_no_protein_is_an_error(self):
        gro = self.path("water.gro")
        write_gro([("OW", "SOL", "", 1, [1, 2, 3], 0)], gro)
        with self.assertRaisesRegex(ValueError, "no protein atoms"):
            structure_io.as_pdb(gro, self.tmp, list(Reses))


if __name__ == "__main__":
    unittest.main()
