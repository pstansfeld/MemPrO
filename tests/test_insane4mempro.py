"""
Regression tests for Insane4MemPrO membrane building and mempro-leaflets.

Run from the repository root with:  python -m unittest discover tests
Each test builds a small system in a temporary directory (a few seconds each).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSANE = os.path.join(ROOT, "mempro", "Insane4MemPrO.py")
LEAFLETS = os.path.join(ROOT, "mempro", "leaflet_check.py")
sys.path.insert(0, os.path.join(ROOT, "mempro"))
import leaflet_check  # noqa: E402

IONS = ["-sol", "W", "-negi_c0", "CL", "-posi_c0", "NA"]
TMP_DIRS = []


def tearDownModule():
    for d in TMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


def build(args, ions=True):
    """Builds a system and returns (log, molecule counts, path of the .gro)."""
    tmp = tempfile.mkdtemp(prefix="insane_test_")
    TMP_DIRS.append(tmp)
    cmd = [sys.executable, INSANE] + args + (IONS if ions else ["-sol", "W"]) + ["-o", "sys.gro", "-p", "topol.top"]
    out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
    log = out.stdout + out.stderr
    if out.returncode != 0:
        raise AssertionError("Insane4MemPrO failed:\n" + log[-3000:])
    counts = {}
    with open(os.path.join(tmp, "topol.top")) as f:
        mols = f.read().split("[ molecules ]")[1]
    for line in mols.splitlines():
        parts = line.split()
        if len(parts) == 2 and not line.startswith(";"):
            counts[parts[0]] = counts.get(parts[0], 0) + int(parts[1])
    return log, counts, os.path.join(tmp, "sys.gro")


def leaflet_counts(log):
    """(upper, lower) lipid counts for each membrane, from the build log."""
    return [tuple(map(int, m)) for m in re.findall(r"; (\d+) lipids in upper leaflet, (\d+) lipids in lower leaflet", log)]


def leaflet_areas(log):
    return [tuple(map(float, m)) for m in re.findall(r"Lipid area \(nm\^2\): upper leaflet (\S+), lower leaflet (\S+)", log)]


class TestDeformation(unittest.TestCase):
    def test_square_grid_follows_memprod_deformation(self):
        # A synthetic MemPrOD output (-def): the midplane raised by 5 A in a bump at the box centre, constant thickness.
        # Lipids on the default square grid follow it, as on rings: the deformation is applied per lipid from its x, y.
        data = tempfile.mkdtemp(prefix="insane_def_")
        TMP_DIRS.append(data)
        lin = np.linspace(-50, 50, 34)
        gx, gy = np.meshgrid(lin, lin, indexing="ij")
        pos = np.stack([5.0 * np.exp(-(gx ** 2 + gy ** 2) / (2 * 15.0 ** 2)), np.full(gx.shape, 30.0)], axis=-1)
        for name, arr in (("Membrane_pos", pos), ("Rotation_matrix", np.eye(3)), ("Z_change", np.array(0.0)),
                          ("Xlin", lin), ("Ylin", lin)):
            np.savez(os.path.join(data, name + ".npz"), arr)
        for grid in ([], ["-grid", "circular"]):
            log, counts, gro = build(["-x", "10", "-y", "10", "-z", "12", "-l", "POPE", "-def", data + "/"] + grid, ions=False)
            with open(gro) as f:
                lines = f.read().split("\n")
            n = int(lines[1])
            rows = [r for r in lines[2:2 + n] if r[5:10].strip() == "POPE" and r[10:15].strip() == "PO4"]
            box = np.array([float(v) for v in lines[2 + n].split()[:3]])
            xyz = np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows])
            r = np.hypot(xyz[:, 0] - box[0] / 2, xyz[:, 1] - box[1] / 2)
            mid = np.median(xyz[:, 2])
            for leaf in (xyz[:, 2] > mid, xyz[:, 2] < mid):
                rise = xyz[leaf & (r < 1.0), 2].mean() - xyz[leaf & (r > 4.0), 2].mean()
                # 0.5 nm at the centre, falling to about 0.47 nm on average within 1 nm and under 0.03 nm beyond 4 nm
                self.assertAlmostEqual(rise, 0.45, delta=0.1, msg=grid)


class TestSolventAtBoxEdge(unittest.TestCase):
    def test_protein_past_the_box_edge(self):
        # A column in the membrane with an arm above it that reaches past the box edge: marking the arm on the solvent
        # grid gave "IndexError: index 25 is out of bounds". Its cells wrap round, as for the other beads.
        for axis in (0, 1):
            points = [(x, y, z) for x in (-0.5, 0, 0.5) for y in (-0.5, 0, 0.5) for z in np.arange(-3, 3.1, 0.4)]
            arm = [[0.4 * i, 0.0, 2.8] for i in range(15)]
            points += [tuple(p) if axis == 0 else (p[1], p[0], p[2]) for p in arm]
            tmp = tempfile.mkdtemp(prefix="insane_edge_")
            TMP_DIRS.append(tmp)
            with open(os.path.join(tmp, "prot.pdb"), "w") as f:
                for i, (x, y, z) in enumerate(points):
                    f.write("ATOM  %5d  BB  LEU A%4d    %8.3f%8.3f%8.3f  1.00  0.00\n" % (i + 1, i + 1, 10 * x, 10 * y, 10 * z))
                f.write("END\n")
            out = subprocess.run([sys.executable, INSANE, "-f", "prot.pdb", "-x", "10", "-y", "10", "-z", "10", "-l", "POPE",
                                  "-sol", "W", "-o", "sys.gro", "-p", "topol.top"], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, (out.stdout + out.stderr)[-2000:])
            with open(os.path.join(tmp, "sys.gro")) as f:
                rows = f.read().strip().split("\n")[2:]
            box = np.array([float(v) for v in rows[-1].split()[:3]])
            xyz = {n: np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows[:-1] if r[10:15].strip() == n])
                   for n in ("BB", "W")}
            self.assertTrue(np.any(xyz["BB"][:, axis] >= box[axis]))        # the case tested
            gap = xyz["W"][:, None, :] - xyz["BB"][None, :, :]
            gap -= box * np.round(gap / box)
            self.assertGreater(np.linalg.norm(gap, axis=2).min(), 0.1)      # no water on the arm, either side of the edge


def write_deformation(folder, bump, zch=0.0, centre=None):
    """A synthetic MemPrOD Membrane_Data folder: the midplane raised by bump (A) in a Gaussian at the centre, constant
    thickness, the membrane moved by zch (A); centre (A) marks MemPrOD -dm output for one membrane of two."""
    os.makedirs(folder, exist_ok=True)
    lin = np.linspace(-50, 50, 34)
    gx, gy = np.meshgrid(lin, lin, indexing="ij")
    pos = np.stack([bump * np.exp(-(gx ** 2 + gy ** 2) / (2 * 15.0 ** 2)), np.full(gx.shape, 30.0)], axis=-1)
    for name, arr in (("Membrane_pos", pos), ("Rotation_matrix", np.eye(3)), ("Z_change", np.array(zch)),
                      ("Xlin", lin), ("Ylin", lin)):
        np.savez(os.path.join(folder, name + ".npz"), arr)
    if centre is not None:
        np.savez(os.path.join(folder, "Membrane_centre.npz"), np.array(centre))
    return folder + "/"


class TestDeformationTwoMembranes(unittest.TestCase):
    def run_insane(self, extra):
        tmp = tempfile.mkdtemp(prefix="insane_test_")
        TMP_DIRS.append(tmp)
        out = subprocess.run([sys.executable, INSANE, "-x", "10", "-y", "10", "-z", "30", "-ps", "8", "-l", "POPE", "-sol", "W",
                              "-o", "sys.gro", "-p", "topol.top"] + extra, cwd=tmp, capture_output=True, text=True)
        return out, os.path.join(tmp, "sys.gro")

    def test_single_membrane_data_refused(self):
        # MemPrOD's single-membrane output would be applied to both membranes and its z shift would move the protein
        data = write_deformation(os.path.join(tempfile.mkdtemp(prefix="insane_def_"), "Membrane_Data"), 5.0)
        out, _ = self.run_insane(["-def", data])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("is MemPrOD output for a single membrane", out.stdout + out.stderr)

    def test_each_membrane_follows_its_own_deformation(self):
        # MemPrOD -dm output: the membrane at -8 nm raised by 5 A at the centre, the one at +8 nm lowered by 5 A and
        # moved up by 3 A as a whole (Z_change)
        root = tempfile.mkdtemp(prefix="insane_def_")
        TMP_DIRS.append(root)
        inner = write_deformation(os.path.join(root, "Inner", "Membrane_Data"), 5.0, 0.0, -80.0)
        outer = write_deformation(os.path.join(root, "Outer", "Membrane_Data"), -5.0, 3.0, 80.0)
        out, gro = self.run_insane(["-def", inner, "-def_o", outer])
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
        flat, flat_gro = self.run_insane([])
        def leaflets(path):
            """Phosphate heights (nm) of each of the four leaflets, bottom up, within 1 nm of the box centre (x,y) and
            beyond 4 nm of it."""
            with open(path) as f:
                lines = f.read().split("\n")
            n = int(lines[1])
            rows = [r for r in lines[2:2 + n] if r[5:10].strip() == "POPE" and r[10:15].strip() == "PO4"]
            box = np.array([float(v) for v in lines[2 + n].split()[:3]])
            xyz = np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows])
            r = np.hypot(xyz[:, 0] - box[0] / 2, xyz[:, 1] - box[1] / 2)
            z = np.sort(xyz[:, 2])
            gaps = np.sort(z[np.argsort(np.diff(z))[-3:]] + np.sort(np.diff(z))[-3:] / 2)
            layer = np.searchsorted(gaps, xyz[:, 2])
            return [(xyz[(layer == k) & (r < 1.0), 2].mean(), xyz[(layer == k) & (r > 4.0), 2].mean()) for k in range(4)]
        deformed, flat_layers = leaflets(gro), leaflets(flat_gro)
        # Each leaflet of the membrane at -ps rises over its bump, each of the one at +ps sinks
        for k, bump in ((0, 0.5), (1, 0.5), (2, -0.5), (3, -0.5)):
            near, far = deformed[k]
            self.assertAlmostEqual(near - far, 0.9 * bump, delta=0.12, msg="leaflet %d" % k)
        # The membrane at +ps is moved 0.3 nm further from the one at -ps (its Z_change); the system is recentred
        # in z afterwards, so the separation is what is compared
        separation = lambda layers: (layers[2][1] + layers[3][1]) / 2 - (layers[0][1] + layers[1][1]) / 2
        self.assertAlmostEqual(separation(deformed) - separation(flat_layers), 0.3, delta=0.08)


class TestDeformationCurved(unittest.TestCase):
    """MemPrOD's deformations of a curved membrane (Curvature.npz): heights along the sphere's normal, on a grid of
    distances along the sphere from the z axis."""

    ARGS = ["-x", "20", "-y", "20", "-z", "20", "-l", "POPC", "-curv_ext", "6"]
    CURV = 0.01  # 1/A: a radius of 100 A

    def data(self, sign, curvature=True):
        folder = tempfile.mkdtemp(prefix="insane_curved_")
        TMP_DIRS.append(folder)
        data = write_deformation(folder, 0.0)
        # raised by 6 A and thinned by a third in a patch centred 40 A along the sphere, towards +x
        lin = np.linspace(-80, 80, 54)
        gx, gy = np.meshgrid(lin, lin, indexing="ij")
        bump = np.exp(-((gx - 40) ** 2 + gy ** 2) / (2 * 12.0 ** 2))
        np.savez(os.path.join(folder, "Membrane_pos.npz"), np.stack([6 * bump, 30 - 10 * bump], axis=-1))
        for name in ("Xlin", "Ylin"):
            np.savez(os.path.join(folder, name + ".npz"), lin)
        if curvature:
            np.savez(os.path.join(folder, "Curvature.npz"), sign * self.CURV)
        return data

    def heights(self, gro, sign):
        """Distance along the sphere towards +x and across, and height along its normal (A), of each phosphate."""
        with open(gro) as f:
            lines = f.read().split("\n")
        n = int(lines[1])
        rows = [r for r in lines[2:2 + n] if r[10:15].strip() == "PO4"]
        xyz = 10 * np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows])
        xyz[:, :2] -= 5 * np.array([float(v) for v in lines[2 + n].split()[:2]])
        # the system is recentred in z: the sphere's centre is where both leaflets away from the patch are concentric
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        away = (r < 45) & (xyz[:, 0] < 0)
        def spread(z0):
            rho = np.sort(np.hypot(r[away], xyz[away, 2] - z0))
            cut = np.argmax(np.diff(rho)) + 1
            return rho[:cut].std() + rho[cut:].std(), (rho[:cut].mean() + rho[cut:].mean()) / 2
        z0 = min(np.arange(-60, 260, 0.5) if sign < 0 else np.arange(-160, 160, 0.5),
                 key=lambda z: spread(z)[0] + (0 if abs(spread(z)[1] - 100) < 8 else 1e3))
        theta = np.arctan2(r, sign * (xyz[:, 2] - z0))
        rho = np.hypot(r, xyz[:, 2] - z0)
        return 100 * theta * xyz[:, 0] / r, 100 * theta * xyz[:, 1] / r, sign * (rho - spread(z0)[1])

    def test_patch_is_raised_and_thinned_along_the_normal(self):
        for sign in (1, -1):
            log, counts, gro = build(self.ARGS + ["-def", self.data(sign)], ions=False)
            self.assertIn("Curvature from MemPrOD's data", log)
            u, v, h = self.heights(gro, sign)
            # Every phosphate within 70 A is fitted at once: +/- half the thickness, the height of the patch and its
            # thinning, both following the bump. (The few lipids at its centre, 5 to 8 of them, differ too much from one
            # build to the next: raised by 4.7 to 6.5 A in 20 builds, where the fit gave 5.6 to 6.6)
            bump = np.exp(-((u - 40) ** 2 + v ** 2) / (2 * 12.0 ** 2))
            side = np.where(h > 6 * bump, 1, -1)
            near = np.hypot(u, v) < 70
            half, raised, thinned, _ = np.linalg.lstsq(np.c_[side, bump, side * bump, np.ones(len(h))][near], h[near], rcond=None)[0]
            self.assertAlmostEqual(raised, 6.0, delta=1.2, msg="sign %d" % sign)
            self.assertAlmostEqual(thinned / half, -1 / 3, delta=0.08, msg="sign %d" % sign)

    def test_curvatures_that_disagree_are_refused(self):
        for data, curv in ((self.data(1), "0.1,0.1,-1"), (self.data(1), "0.05,0.1,1"), (self.data(1, False), "0.1,0.1,1")):
            with self.assertRaises(AssertionError):
                build(self.ARGS + ["-def", data, "-curv", curv], ions=False)


class TestDeformationThinning(unittest.TestCase):
    def test_thinned_leaflets_do_not_interpenetrate(self):
        # MemPrOD thins the membrane near a protein by moving each leaflet's reference plane towards the midplane.
        # The tails must shorten with it: unscaled, they reached through the midplane, so beads of opposite leaflets
        # landed on top of each other (CCD2MD 1QD6: 0.01 nm apart, infinite force in the first CG minimisation).
        data = tempfile.mkdtemp(prefix="insane_thin_")
        TMP_DIRS.append(data)
        lin = np.linspace(-50, 50, 34)
        gx, gy = np.meshgrid(lin, lin, indexing="ij")
        thick = 30.0 * (1 - 0.35 * np.exp(-(gx ** 2 + gy ** 2) / (2 * 15.0 ** 2)))  # 35% thinner at the centre
        pos = np.stack([np.zeros(gx.shape), thick], axis=-1)
        for name, arr in (("Membrane_pos", pos), ("Rotation_matrix", np.eye(3)), ("Z_change", np.array(0.0)),
                          ("Xlin", lin), ("Ylin", lin)):
            np.savez(os.path.join(data, name + ".npz"), arr)
        log, counts, gro = build(["-x", "10", "-y", "10", "-z", "10", "-l", "DPPC", "-def", data + "/"], ions=False)
        with open(gro) as f:
            lines = f.read().split("\n")
        n = int(lines[1])
        box = np.array([float(v) for v in lines[2 + n].split()[:3]])
        rows = [r for r in lines[2:2 + n] if r[5:10].strip() == "DPPC"]
        resid = np.array([int(r[:5]) for r in rows])
        xyz = np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows])
        po4 = {i: z for i, z, r in zip(resid, xyz[:, 2], rows) if r[10:15].strip() == "PO4"}
        mid = np.median(list(po4.values()))
        upper = np.array([po4[i] > mid for i in resid])
        tails = np.array([r[10:15].strip() in ("C4A", "C4B") for r in rows])
        # every tail end stays on its own side of the midplane
        self.assertTrue(np.all(xyz[tails & upper, 2] > mid), xyz[tails & upper, 2].min() - mid)
        self.assertTrue(np.all(xyz[tails & ~upper, 2] < mid), xyz[tails & ~upper, 2].max() - mid)
        # and no bead of one leaflet sits within 0.1 nm of a bead of the other
        tree = cKDTree(np.mod(xyz, box), boxsize=box)
        close = [(i, j) for i, j in tree.query_pairs(0.1) if upper[i] != upper[j]]
        self.assertEqual(close, [])


class TestPeptidoglycan(unittest.TestCase):
    def test_pg_layer_from_shipped_components(self):
        # A PG layer between two membranes, built in an empty folder: Insane4MemPrO finds the NAM, NAG and peptide
        # components it ships with (mempro/PG_Components) and writes PGL.itp
        tmp = tempfile.mkdtemp(prefix="insane_pg_")
        TMP_DIRS.append(tmp)
        out = subprocess.run([sys.executable, INSANE, "-x", "10", "-y", "10", "-z", "25", "-ps", "7", "-l", "POPE",
                              "-sol", "W", "-pgl", "1", "-pgl_z", "0", "-o", "sys.gro", "-p", "topol.top", "-o_f", "./"],
                             cwd=tmp, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
        self.assertTrue(os.path.exists(os.path.join(tmp, "PGL.itp")))
        with open(os.path.join(tmp, "sys.gro")) as f:
            resnames = {line[5:10].strip() for line in f.read().split("\n")[2:-2]}
        self.assertTrue({"NAM", "NAG"} <= resnames)
        self.assertFalse(any(name.endswith(".itp") and name != "PGL.itp" for name in os.listdir(tmp)))

    def test_cross_link_beads(self):
        # Cross-links join a donor stem to the acceptor's mDAP D-centre (bead 7): 3-4 links from the tetrapeptide's
        # D-Ala4 (UPEP bead 8), 3-3 links from the tripeptide's mDAP L-centre (UUPEP bead 5). Every 3-4 link written
        # after the first 3-3 one used to start from bead 7. Each acceptor's bead 7 is charged (Q5n, -1), as is the
        # D-Ala4 carboxylate (bead 8) of a tetrapeptide that donates no link, so every stem carries its all-atom charge,
        # and the system is still neutral
        tmp = tempfile.mkdtemp(prefix="insane_pgx_")
        TMP_DIRS.append(tmp)
        out = subprocess.run([sys.executable, INSANE, "-x", "14", "-y", "14", "-z", "25", "-ps", "7", "-l", "POPE",
                              "-pgl", "2", "-pgl_z", "0", "-per33", "1", "-sol", "W", "-posi_c1", "NA", "-negi_c1", "CL", "-o", "sys.gro", "-p", "topol.top",
                              "-o_f", "./"], cwd=tmp, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
        atoms, links, glycosidic, sec = [], [], [], None
        with open(os.path.join(tmp, "PGL.itp")) as f:
            for line in f:
                t = line.strip()
                if t.startswith("["):
                    sec = t
                elif t and not t.startswith(";"):
                    p = t.split()
                    if sec == "[ atoms ]":
                        atoms.append((int(p[2]), p[3], p[4], p[1], float(p[6])))
                    elif sec in ("[ bonds ]", "[ constraints ]"):
                        a, b = atoms[int(p[0]) - 1], atoms[int(p[1]) - 1]
                        if a[0] != b[0] and a[1].endswith("PEP") and b[1].endswith("PEP"):
                            links.append((a[1] + ":" + a[2], b[2], int(p[1]) - 1, a[0], b[0]))
                        if a[0] != b[0] and a[1] in ("NAG", "NAM") and b[1] in ("NAG", "NAM"):
                            glycosidic.append(((a[0], a[1], a[2]), (b[0], b[1], b[2])))
        # glycosidic bonds join one sugar's C1 (bead 1) to the next one's O4 side (bead 4), periodic strand closures
        # included (from the last sugar to the first): no bead takes part in two. Closures used to join the first
        # sugar's bead 1 to the last one's bead 4
        self.assertGreater(len(glycosidic), 10)
        ends = []
        for a, b in glycosidic:
            self.assertNotEqual(a[1], b[1], (a, b))
            self.assertEqual(sorted([a[2], b[2]]), ["B1", "B4"], (a, b))
            ends += [a, b]
        self.assertEqual(len(ends), len(set(ends)))
        self.assertLess(len(glycosidic), len({a[0] for a in atoms if a[1] in ("NAG", "NAM")}) + 1)
        # 23 to 34 in 8 builds (a 10 nm sheet had 4 to 11, and sometimes only one of the two kinds)
        self.assertGreater(len(links), 5)
        self.assertTrue(all(d in ("UPEP:B8", "UUPEP:B5") and acc == "B7" for d, acc, *_ in links), links)
        # -per33 1 still leaves some 3-4 links (8 of 8 builds had both kinds)
        self.assertTrue({"UPEP:B8", "UUPEP:B5"} <= {d for d, *_ in links}, links)
        acceptors = {i for _, _, i, _, _ in links}
        self.assertEqual(len(acceptors), len(links))
        for i, a in enumerate(atoms):
            if a[1].endswith("PEP") and a[2] == "B7":
                self.assertEqual((a[3], a[4]), ("Q5n", -1.0) if i in acceptors else ("P6", 0.0))
        # per stem: the iGlu carboxylate (-1), a free C-terminal carboxylate unless the stem donates a link (-1), and
        # one more per link it accepts (-1); a tetrapeptide that is only a 3-3 acceptor gets a charged bead 8
        donors = {r for *_, r, _ in links}
        accepted = {}
        for *_, r in links:
            accepted[r] = accepted.get(r, 0) + 1
        stems = {}
        for a in atoms:
            if a[1].endswith("PEP"):
                stems.setdefault(a[0], [a[1], 0.0, None])[1] += a[4]
                if a[1] == "UPEP" and a[2] == "B8":
                    stems[a[0]][2] = (a[3], a[4])
        free_tetrapeptides = 0
        for r, (name, q, b8) in stems.items():
            self.assertAlmostEqual(q, -1 - (r not in donors) - accepted.get(r, 0), places=3, msg=(r, name))
            if name == "UPEP":
                self.assertEqual(b8, ("SP2", 0.0) if r in donors else ("Q5n", -1.0))
                free_tetrapeptides += r not in donors
        self.assertGreater(free_tetrapeptides, 0)
        # PGL's charge plus the ions Insane added
        with open(os.path.join(tmp, "topol.top")) as f:
            mols = dict(l.split()[:2] for l in f.read().split("[ molecules ]")[1].splitlines()[2:] if l.strip())
        total = sum(a[4] for a in atoms) + int(mols.get("NA", 0)) - int(mols.get("CL", 0))
        self.assertAlmostEqual(total, 0, places=3)


class TestFlatFilling(unittest.TestCase):
    def test_flat_leaflet_gets_box_area_over_apl(self):
        log, counts, _ = build(["-x", "12", "-y", "10", "-z", "10", "-l", "POPE"])
        self.assertEqual(leaflet_counts(log), [(207, 207)])  # 120 nm^2 / 0.58
        self.assertEqual(counts["POPE"], 414)

    def test_circular_grid_same_count(self):
        log, counts, _ = build(["-x", "12", "-y", "10", "-z", "10", "-l", "POPE", "-grid", "circular"])
        self.assertEqual(leaflet_counts(log), [(207, 207)])

    def test_square_grid_packs_evenly(self):
        # The default square grid leaves no beads of neighbouring lipids on top of each other (closer than 0.15 nm) in
        # either leaflet of an outer membrane; concentric rings leave many, most in the KLA leaflet. Full-size KLA
        # (1.32 nm across in a 1.67 nm^2 site) always touches its neighbours at 0.40 nm, which minimisation resolves
        def contacts(grid):
            args = ["-x", "12", "-y", "10", "-z", "12", "-u", "KLA", "-l", "POPE:7", "-l", "POPG:2", "-l", "CARD:1"]
            log, counts, gro = build(args + (["-grid", grid] if grid else []), ions=False)
            with open(gro) as f:
                lines = f.read().split("\n")
            n = int(lines[1])
            rows = [r for r in lines[2:2 + n] if r[5:10].strip() in ("KLA", "POPE", "POPG", "CARD")]
            box = np.array([float(v) for v in lines[2 + n].split()[:3]])
            xyz = np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows]) % box
            ids = np.array([int(r[:5]) for r in rows])
            upper = np.array([r[5:10].strip() == "KLA" for r in rows])
            out = []
            for leaf in (upper, ~upper):
                pairs = np.array(list(cKDTree(xyz[leaf], boxsize=box).query_pairs(0.15)))
                out.append(int((ids[leaf][pairs[:, 0]] != ids[leaf][pairs[:, 1]]).sum()) if len(pairs) else 0)
            return counts, out
        counts_square, square = contacts(None)
        counts_rings, rings = contacts("circular")
        lipids = ("KLA", "POPE", "POPG", "CARD")
        self.assertEqual([counts_square[k] for k in lipids], [counts_rings[k] for k in lipids])
        self.assertEqual(max(square), 0)
        self.assertGreater(rings[0], 10)

    def test_kla_keeps_its_shape(self):
        # Every KLA keeps the bead spacing of the molecule: in the CHARMM36 Kdo2-lipid A the closest two real beads
        # (GM1, GM3) are 0.21 nm apart. A template squeezed laterally (MemPrO 0.9.5) put them 0.08 nm apart, and no
        # minimisation of the built system converged
        log, counts, gro = build(["-x", "8", "-y", "8", "-z", "12", "-u", "KLA", "-l", "POPE"], ions=False)
        with open(gro) as f:
            lines = f.read().split("\n")
        n = int(lines[1])
        mols = {}
        for r in lines[2:2 + n]:
            if r[5:10].strip() == "KLA" and not r[10:15].strip().startswith("VS"):
                mols.setdefault(int(r[:5]), []).append([float(r[20:28]), float(r[28:36]), float(r[36:44])])
        self.assertEqual(len(mols), counts["KLA"])
        for xyz in mols.values():
            xyz = np.array(xyz)
            d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)[np.triu_indices(len(xyz), 1)]
            self.assertGreater(d.min(), 0.18)
            lateral = np.sqrt(np.ptp(xyz[:, 0]) * np.ptp(xyz[:, 1]))
            self.assertGreater(lateral, 1.0)   # 1.32 nm in the molecule; 0.5 nm when squeezed

    def test_explicit_area(self):
        log, counts, _ = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPE", "-a", "0.7"])
        self.assertEqual(leaflet_counts(log), [(143, 143)])  # 100 / 0.7

    def test_mixed_leaflet_fills_box_area(self):
        log, counts, _ = build(["-x", "15", "-y", "15", "-z", "10", "-l", "POPE:7", "-l", "POPG:2", "-l", "CARD:1"])
        for up, lo in leaflet_areas(log):
            self.assertAlmostEqual(up, 225, delta=2)
            self.assertAlmostEqual(lo, 225, delta=2)
        # composition ratio kept, cardiolipin counted per lipid
        self.assertAlmostEqual(counts["POPE"] / counts["CARD"], 7, delta=0.3)
        area = (counts["POPE"] * 0.58 + counts["POPG"] * 0.64 + counts["CARD"] * 1.30) / 2
        self.assertAlmostEqual(area, 225, delta=3)

    def test_apl_override(self):
        log, counts, _ = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPE", "-apl", "POPE:0.5"])
        self.assertEqual(leaflet_counts(log), [(200, 200)])

    def test_temperature_and_m3(self):
        log, _, _ = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPC", "-temp", "310", "-apl_ff", "m3"])
        self.assertIn("Area per lipid (nm^2): upper 0.612, lower 0.612", log)


class TestDoubleMembraneAndCurvature(unittest.TestCase):
    def test_outer_membrane_lipid_a(self):
        log, counts, _ = build(["-x", "20", "-y", "20", "-z", "40", "-ps", "10", "-l", "POPE:8", "-l", "POPG:1", "-l", "CARD:1",
                                "-uo", "LIPA", "-negi_c1", "CL", "-posi_c1", "NA", "-negi_c2", "CL", "-posi_c2", "NA:1", "-posi_c2", "CA:4"])
        self.assertEqual(counts["LIPA"], 256)  # 400 / 1.56
        for up, lo in leaflet_areas(log):
            self.assertAlmostEqual(up / lo, 1, delta=0.01)

    def test_reversed_curvature_keeps_leaflet_areas(self):
        # Previously each leaflet was built with the other's density when the curvature was reversed
        log, _, _ = build(["-x", "30", "-y", "30", "-z", "25", "-l", "POPE", "-u", "POPG", "-au", "0.9", "-curv", "0.13,0.1,-1"])
        (up, lo), = leaflet_areas(log)
        self.assertAlmostEqual(up / lo, 1, delta=0.05)

    def test_short_return_arc_does_not_crash(self):
        build(["-x", "25", "-y", "25", "-z", "20", "-l", "POPE", "-curv", "0.1,0.3,-1"])


class TestIonsAndBalancing(unittest.TestCase):
    def test_no_ions_warns_instead_of_crashing(self):
        log, counts, _ = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPE:8", "-l", "POPG:2"], ions=False)
        self.assertIn("WARNING: Compartment 0 is left with a net charge", log)

    def test_asym_counts_lipids(self):
        log, _, _ = build(["-x", "15", "-y", "15", "-z", "10", "-l", "POPE:7", "-l", "POPG:2", "-l", "CARD:1", "-asym", "20"])
        (up, lo), = leaflet_counts(log)
        self.assertEqual(lo - up, 20)

    def test_balance_number(self):
        log, _, _ = build(["-x", "15", "-y", "15", "-z", "10", "-l", "POPE", "-u", "LIPA", "-balance", "number",
                           "-posi_c0", "CA"])
        (up, lo), = leaflet_counts(log)
        self.assertEqual(up, lo)

    def test_mismatch_warning(self):
        log, _, _ = build(["-x", "15", "-y", "15", "-z", "10", "-l", "POPE", "-asym", "30"])
        self.assertIn("WARNING: The leaflet lipid areas differ by more than 5%", log)


class TestLipidAreas(unittest.TestCase):
    def setUp(self):
        self.areas = leaflet_check.load_lipid_areas(INSANE)

    def test_table_and_fallbacks(self):
        get = self.areas["get_apl"]
        self.assertEqual(get("POPE"), 0.58)
        self.assertEqual(get("POPC.o"), 0.64)  # variant takes parent value
        self.assertEqual(get("XXPC"), 0.64)  # PC class
        self.assertEqual(get("DMPC"), 0.60)  # lipidome benchmark (experiment)
        self.assertEqual(get("DLPC"), 0.74)  # lipidome 18:2 PC, from the Martini 3 bilayers
        self.assertEqual(get("DLPC.o"), 0.61)  # Martini 3.0 12:0 PC
        self.assertAlmostEqual(get("DOEC"), 0.67 * 1.015)  # ether, from DOPC
        self.assertAlmostEqual(get("POLE"), 0.58 * 1.05)  # plasmalogen, from POPE
        self.assertEqual(get("NCER"), 0.40)  # ceramide class
        self.assertEqual(get("PSM"), 0.60)
        self.assertEqual(get("POP6"), 0.66)  # PI(4,5)P2
        self.assertEqual(get("XXXX"), 0.60)  # default

    def test_adjustments_skip_lps_and_sterols(self):
        self.areas["adjust_apls"](323.0, "m3")
        get = self.areas["get_apl"]
        self.assertAlmostEqual(get("POPC"), 0.64 * 1.05 * 0.94, places=6)
        self.assertEqual(get("LIPA"), 1.56)
        self.assertEqual(get("CHL1"), 0.40)


def membrane_charge(log):
    return float(re.search(r"; Charge of membrane: (\S+)", log).group(1))


def residue_beads(gro, resname):
    """Bead names of the first residue with the given name in a .gro file."""
    with open(gro) as f:
        lines = f.read().splitlines()[2:-1]
    beads, first = [], None
    for line in lines:
        if line[5:10].strip() == resname:
            if first is None:
                first = line[0:5]
            if line[0:5] != first:
                break
            beads.append(line[10:15].strip())
    return beads


class TestLipidome(unittest.TestCase):
    def test_lipidome_classes_build_with_itp_bead_names(self):
        log, counts, gro = build(["-x", "12", "-y", "12", "-z", "12", "-l", "POPC:4", "-l", "PSM:2", "-l", "CHOL:2", "-l", "DOEC:1",
                                  "-l", "POLE:1", "-u", "NCER:1", "-u", "TOCL:1", "-u", "DO2B:1", "-u", "DOTAP:1", "-u", "POPC:6"])
        for name in ("PSM", "CHOL", "DOEC", "POLE", "NCER", "TOCL", "DO2B", "DOTAP"):
            self.assertGreater(counts.get(name, 0), 0, name)
        # Bead names as in the Martini 3 lipidome itp files
        self.assertEqual(residue_beads(gro, "DOEC"), "NC3 PO4 ET1 ET2 C1A D2A C3A C4A C1B D2B C3B C4B".split())
        self.assertEqual(residue_beads(gro, "POLE"), "NH3 PO4 GL1 PL2 C1A D2A C3A C4A C1B C2B C3B C4B".split())
        self.assertEqual(residue_beads(gro, "PSM"), "NC3 PO4 OH1 AM2 T1A C2A C3A C4A C1B C2B C3B C4B".split())
        self.assertEqual(residue_beads(gro, "NCER")[:3], ["COH", "OH1", "AM2"])
        self.assertEqual(residue_beads(gro, "TOCL")[:4], ["GLC", "PO41", "GL11", "GL21"])
        expected = -2 * counts["TOCL"] - counts["DO2B"] + counts["DOTAP"]
        self.assertEqual(membrane_charge(log), expected)

    def test_phosphoinositide_charges(self):
        # PIPs were previously missing from the charge table, so they were not neutralised
        log, counts, gro = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPC:8", "-l", "POP6:1", "-l", "SAPI:1"])
        self.assertEqual(membrane_charge(log), -4 * counts["POP6"] - counts["SAPI"])
        self.assertEqual(residue_beads(gro, "POP6"), "C1 C2 C3 C4 PO4 P4 P5 GL1 GL2 C1A D2A C3A C4A C1B C2B C3B C4B".split())

    def test_lipid_a_and_cardiolipin_charges(self):
        log, counts, _ = build(["-x", "12", "-y", "12", "-z", "12", "-l", "POPE:6", "-l", "CDL0:1", "-l", "CDL1:1", "-l", "CDL2:1",
                                "-u", "LIPA", "-posi_c0", "CA"])
        self.assertEqual(membrane_charge(log), -4 * counts["LIPA"] - counts["CDL1"] - 2 * counts["CDL2"])

    def test_lipid_itp_definitions_and_warning(self):
        tmp = tempfile.mkdtemp(prefix="insane_itp_")
        TMP_DIRS.append(tmp)
        itp = os.path.join(tmp, "lipids.itp")
        with open(itp, "w") as f:
            # A new lipid defined by its ;@INSANE line, and a POPC whose bead names differ from the template
            f.write(";@INSANE alhead=S P, allink=E E, altail=CCCC CCCC, alname=XXES, charge=-1.0\n"
                    "[ moleculetype ]\nXXES 1\n[ atoms ]\n")
            for i, b in enumerate("CNO PO4 ET1 ET2 C1A C2A C3A C4A C1B C2B C3B C4B".split()):
                f.write("%d C1 1 XXES %s %d %s\n" % (i + 1, b, i + 1, "-1.0" if b == "PO4" else "0"))
            f.write("[ moleculetype ]\nPOPC 1\n[ atoms ]\n1 Q1 1 POPC NC3 1 1.0\n2 Q5 1 POPC PHO 2 -1.0\n")
        log, counts, gro = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPC:1", "-l", "XXES:1", "-lipid_itp", itp])
        self.assertGreater(counts["XXES"], 0)
        self.assertEqual(residue_beads(gro, "XXES"), "CNO PO4 ET1 ET2 C1A C2A C3A C4A C1B C2B C3B C4B".split())
        self.assertEqual(membrane_charge(log), -counts["XXES"])
        self.assertIn("WARNING: The bead names of POPC", log)

    def test_lipid_itp_bead_names_by_position(self):
        """Martini 3 lipidome CARD has no ;@INSANE line and renamed beads; the names come from the itp."""
        tmp = tempfile.mkdtemp(prefix="insane_itp_")
        TMP_DIRS.append(tmp)
        itp = os.path.join(tmp, "card.itp")
        beads = ("GLC PO41 GL11 GL21 C1A1 D2A1 C3A1 C4A1 C1B1 C2B1 C3B1 C4B1 "
                 "PO42 GL12 GL22 C1A2 D2A2 C3A2 C4A2 C1B2 C2B2 C3B2 C4B2").split()
        with open(itp, "w") as f:
            f.write("[ moleculetype ]\nCARD 1\n[ atoms ]\n")
            for i, b in enumerate(beads):
                f.write("%d C1 1 CARD %s %d %s\n" % (i + 1, b, i + 1, "-1.0" if b.startswith("PO") else "0"))
        log, counts, gro = build(["-x", "10", "-y", "10", "-z", "10", "-l", "POPE:9", "-l", "CARD:1", "-lipid_itp", itp])
        self.assertGreater(counts["CARD"], 0)
        self.assertEqual(residue_beads(gro, "CARD"), beads)
        self.assertNotIn("WARNING: The bead names of CARD", log)


class TestProteinCharge(unittest.TestCase):
    """A lipoprotein chain: CYST has a neutral N-terminus, so the C-terminal -1 is not cancelled as residue names assume."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="insane_charge_")
        TMP_DIRS.append(self.dir)
        resnames = ["CYST"] + ["LEU"] * 19
        with open(os.path.join(self.dir, "prot.pdb"), "w") as f:
            for i, r in enumerate(resnames):
                f.write("ATOM  %5d  BB  %-4sA%4d    %8.3f%8.3f%8.3f  1.00  0.00\n" % (i + 1, r, i + 1, 50.0, 50.0, -28.5 + 3 * i))
            f.write("END\n")
        with open(os.path.join(self.dir, "chain.itp"), "w") as f:
            f.write("[ moleculetype ]\nchain 1\n\n[ atoms ]\n")
            for i, r in enumerate(resnames):
                f.write("%d P5 %d %s BB %d %s\n" % (i + 1, i + 1, r, i + 1, "-1" if i == len(resnames) - 1 else "0.0"))

    def write_top(self, copies):
        top = os.path.join(self.dir, "prot.top")
        with open(top, "w") as f:
            f.write('#include "martini.itp"\n#include "chain.itp"\n\n[ molecules ]\nchain %d\n' % copies)
        return top

    def ions(self, extra):
        log, counts, _ = build(["-f", os.path.join(self.dir, "prot.pdb"), "-x", "10", "-y", "10", "-z", "10", "-l", "POPE"] + extra)
        return log, counts.get("NA", 0) - counts.get("CL", 0)

    def test_residue_names_miss_terminus(self):
        log, excess = self.ions([])
        self.assertIn("Charge of protein: 0.0", log)
        self.assertEqual(excess, 0)

    def test_charge_from_topology(self):
        log, excess = self.ions(["-p_top", self.write_top(1)])
        self.assertIn("Charge of protein: -1.0", log)
        self.assertEqual(excess, 1)

    def test_mismatched_topology_falls_back(self):
        log, excess = self.ions(["-p_top", self.write_top(2)])
        self.assertIn("do not match the 20 protein beads", log)
        self.assertIn("Charge of protein: 0.0", log)


class TestLeafletCheck(unittest.TestCase):
    def run_check(self, gro):
        out = subprocess.run([sys.executable, LEAFLETS, gro, "-insane", INSANE], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_symmetric_and_asymmetric(self):
        _, _, gro = build(["-x", "15", "-y", "15", "-z", "10", "-l", "POPE:7", "-l", "POPG:2", "-l", "CARD:1"])
        self.assertIn("no change suggested", self.run_check(gro))
        _, _, gro = build(["-x", "15", "-y", "15", "-z", "10", "-l", "POPE:7", "-l", "POPG:2", "-l", "CARD:1", "-asym", "30"])
        self.assertIn("-asym -30", self.run_check(gro))

    def test_lipid_out_of_the_membrane(self):
        # A lipid pulled out into the water must not become a leaflet (or a membrane) of its own
        _, _, gro = build(["-x", "15", "-y", "15", "-z", "20", "-l", "POPE"])
        with open(gro) as f:
            lines = f.read().splitlines()
        atoms = lines[2:-1]
        resids = sorted({l[0:5] for l in atoms if l[5:10].strip() == "POPE"}, key=int)
        height = {r: max(float(l[36:44]) for l in atoms if l[0:5] == r) for r in resids}
        # The highest lipid 4.6 nm further up (a gap larger than between the leaflets' heads), the lowest 8 nm down
        # (beyond the gap that separates membranes)
        moved = {max(resids, key=height.get): 4.6, min(resids, key=height.get): -8.0}
        for i, l in enumerate(atoms):
            if l[0:5] in moved and l[5:10].strip() == "POPE":
                atoms[i] = "%s%8.3f%s" % (l[:36], float(l[36:44]) + moved[l[0:5]], l[44:])
        with open(gro, "w") as f:
            f.write("\n".join(lines[:2] + atoms + lines[-1:]) + "\n")
        out = self.run_check(gro)
        self.assertNotIn("Membrane 2", out)
        self.assertIn("no change suggested", out)


if __name__ == "__main__":
    unittest.main()
