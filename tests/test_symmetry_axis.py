import os
import tempfile
import unittest

import numpy as np

from mempro.MemPrO import PDB_helper, detect_symmetry_axis


class TestSymmetryAxis(unittest.TestCase):
    def write_cyclic_assembly(self, order, distort=False, renumber=False):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(40, 3))*5
        path = tempfile.NamedTemporaryFile(mode="w",suffix=".pdb",delete=False)
        serial = 0
        for chain_index in range(order):
            angle = chain_index*2*np.pi/order
            rot = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
            chain_points = points@rot.T
            if distort and chain_index:
                chain_points += rng.normal(scale=5,size=chain_points.shape)
            names = np.random.default_rng(1).choice(["ALA","LEU","GLY","SER","LYS"],size=40)
            first = chain_index if renumber else 0
            for resid,(name,point) in enumerate(list(zip(names,chain_points))[first:],1):
                serial += 1
                path.write("ATOM  %5d  CA  %3s %1s%4d    %8.3f%8.3f%8.3f  1.00 20.00           C\n"
                    %(serial,name,chr(ord("A")+chain_index),resid,*point))
        path.close()
        return path.name

    def test_detects_cyclic_axis_from_matching_chains(self):
        path = self.write_cyclic_assembly(4)
        try:
            axis,order,rmsd = detect_symmetry_axis(path)
        finally:
            os.unlink(path)
        self.assertEqual(order,4)
        self.assertAlmostEqual(abs(axis[2]),1.0,places=6)
        self.assertLess(rmsd,1e-5)

    def test_matches_chains_that_start_at_different_residues(self):
        path = self.write_cyclic_assembly(3,renumber=True)
        try:
            axis,order,rmsd = detect_symmetry_axis(path)
        finally:
            os.unlink(path)
        self.assertEqual(order,3)
        self.assertAlmostEqual(abs(axis[2]),1.0,places=6)
        self.assertLess(rmsd,0.01)

    def test_rejects_chains_without_cyclic_symmetry(self):
        path = self.write_cyclic_assembly(3,distort=True)
        try:
            with self.assertRaisesRegex(ValueError,"no sufficiently similar|do not support"):
                detect_symmetry_axis(path)
        finally:
            os.unlink(path)

    def test_skips_matching_chains_without_symmetry_to_find_valid_assembly(self):
        rng = np.random.default_rng(42)
        path = tempfile.NamedTemporaryFile(mode="w",suffix=".pdb",delete=False)
        serial = 0
        unrelated = rng.normal(size=(40,3))*5
        cyclic = rng.normal(size=(40,3))*12
        assemblies = [("A",unrelated),("B",unrelated)]
        for chain_index in range(3):
            angle = chain_index*2*np.pi/3
            rot = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
            assemblies.append((chr(ord("C")+chain_index),cyclic@rot.T))
        for chain,points in assemblies:
            for resid,point in enumerate(points,1):
                serial += 1
                path.write("ATOM  %5d  CA  ALA %1s%4d    %8.3f%8.3f%8.3f  1.00 20.00           C\n"
                    %(serial,chain,resid,*point))
        path.close()
        try:
            axis,order,_ = detect_symmetry_axis(path.name)
        finally:
            os.unlink(path.name)
        self.assertEqual(order,3)
        self.assertAlmostEqual(abs(axis[2]),1.0,places=6)

    def write_filament(self, subunits, antiparallel=True):
        # protofilaments along x (51 A rise, as in MreB); an antiparallel partner strand related by a twofold about z
        rng = np.random.default_rng(7)
        points = np.cumsum(rng.normal(scale=2.2,size=(80,3)),axis=0)
        points -= points.mean(axis=0)
        twofold = np.diag([-1.0,-1.0,1.0])
        strands = [points] + ([points@twofold.T + [0.0,30.0,0.0]] if antiparallel else [])
        path = tempfile.NamedTemporaryFile(mode="w",suffix=".pdb",delete=False)
        serial,chain = 0,0
        for strand in strands:
            for subunit in range(subunits):
                for resid,point in enumerate(strand + [51.0*subunit,0.0,0.0],1):
                    serial += 1
                    path.write("ATOM  %5d  CA  ALA %1s%4d    %8.3f%8.3f%8.3f  1.00 20.00           C\n"
                        %(serial,chr(ord("A")+chain),resid,*point))
                chain += 1
        path.close()
        return path.name

    def test_antiparallel_double_filament_is_c2_about_the_normal(self):
        for subunits in (1,2,3):
            path = self.write_filament(subunits)
            try:
                axis,order,rmsd = detect_symmetry_axis(path)
            finally:
                os.unlink(path)
            # the twofold between the strands, not the number of chains (2, 4, 6)
            self.assertEqual(order,2)
            self.assertAlmostEqual(abs(axis[2]),1.0,places=6)
            self.assertLess(rmsd,1e-5)

    def test_single_filament_has_no_axis(self):
        # subunits related only by translation carry no rotation axis
        path = self.write_filament(3,antiparallel=False)
        try:
            with self.assertRaisesRegex(ValueError,"do not support"):
                detect_symmetry_axis(path)
        finally:
            os.unlink(path)

    def test_alignment_maps_axis_to_membrane_normal_and_preserves_distances(self):
        helper = PDB_helper("", False, 0, np.empty((0, 2)), False, False)
        helper.surface_poses = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        helper.poses = helper.surface_poses.copy()
        helper.all_poses = helper.surface_poses.copy()
        helper.spheres = helper.surface_poses.copy()
        helper.normals = np.empty((0, 3))
        before = np.linalg.norm(helper.poses[:, None] - helper.poses[None, :], axis=2)

        angle = helper.align_symmetry_axis([1.0, 0.0, 0.0])

        self.assertAlmostEqual(angle, 90.0)
        np.testing.assert_allclose(helper.surface_poses[0], [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.norm(helper.poses[:, None] - helper.poses[None, :], axis=2), before,
        )

    def test_symmetry_of_a_part_is_told_from_that_of_the_whole(self):
        ring = self.write_cyclic_assembly(8)
        self.addCleanup(os.remove, ring)
        axis, order, rmsd, shared = detect_symmetry_axis(ring, whole=True)
        self.assertEqual((order, shared), (8, 1.0))
        # the ring beside a much larger chain that it is not related to, as a c-ring in an ATP synthase
        with open(ring) as f:
            lines = f.read().splitlines()
        rng = np.random.default_rng(3)
        for resid, point in enumerate(rng.normal(size=(900, 3))*20+[60, 0, 0], 1):
            lines.append("ATOM  %5d  CA  %3s %1s%4d    %8.3f%8.3f%8.3f  1.00 20.00           C"%(resid, "TRP", "Z", resid, *point))
        with open(ring, "w") as f:
            f.write("\n".join(lines)+"\n")
        axis, order, rmsd, shared = detect_symmetry_axis(ring, whole=True)
        self.assertEqual(order, 8)
        self.assertLess(shared, 0.5)


if __name__ == "__main__":
    unittest.main()
