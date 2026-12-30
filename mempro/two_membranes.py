"""Starting positions for a protein that crosses two membranes (MemPrO -dm), from its transmembrane segments.

The search from a grid of directions starts every direction at one separation and depth, estimated along z. A lopsided
complex can miss its pose altogether: the TOC-TIC supercomplex 7VCF, whose barrels are not above its helices, was placed
in both chloroplast membranes from 1 of 60 starts and from none of the default 36. So the segments themselves give a
few more starts: hydrophobic helices and transmembrane beta-barrels are found in the backbone, and

  barrels and helices   the barrels go in the outer membrane and the helices in the inner one (efflux pumps, TOC-TIC), with
                        the normal along the helices, along the barrels, or between the two;
  helices alone         two belts of helices, at least MIN_APART apart along their common direction, go in one membrane
                        each (gap junctions).

They are starts and no more: each is minimised with the rest, and the potential decides between the results.
"""
import numpy as np

WINDOW = 18          # residues of a membrane-spanning helix
KD = dict(ILE=4.5, VAL=4.2, LEU=3.8, PHE=2.8, CYS=2.5, MET=1.9, ALA=1.8, GLY=-0.4, THR=-0.7, SER=-0.8, TRP=-0.9,
          TYR=-1.3, PRO=-1.6)
STRAND = 6           # residues, at least
MIN_STRANDS = 8      # of a barrel
MIN_APART = 40.0     # A between the centres of the two membranes, in a start
MIN_CLEAR = 35.0     # and in a pose: nearer, they are one membrane twice
BELT = 12.0          # A either side of a membrane's centre: the middles of the segments in it
ALIKE = 12.0         # degrees: starts closer than this and at the same heights (within 6 A) are one


def read_backbone(path):
    """(positions, residue names) of the BB beads, or CA atoms of an atomistic structure, in file order."""
    found = {"BB": ([], []), "CA": ([], [])}
    with open(path) as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM") and line[16] in " A" and line[12:16].strip() in found and line[17:20] != "DUM":
                try:
                    p = [float(line[i:i + 8]) for i in (30, 38, 46)]
                except ValueError:
                    continue
                xyz, names = found[line[12:16].strip()]
                xyz.append(p)
                names.append(line[17:20].strip())
    xyz, names = max(found.values(), key=lambda f: len(f[0]))
    return np.array(xyz, dtype=float).reshape(-1, 3), names


def _runs(flag, joined, least):
    out, i = [], 0
    while i < len(flag):
        j = i
        if flag[i]:
            while j + 1 < len(flag) and flag[j + 1] and joined[j]:
                j += 1
            if j - i + 1 >= least:
                out.append((i, j + 1))
        i = j + 1
    return out


def helices(xyz, names):
    """(middle, axis) of the most hydrophobic WINDOW residues of each hydrophobic helix that long."""
    n = len(xyz)
    if n < WINDOW:
        return np.zeros((0, 3)), np.zeros((0, 3))
    joined = np.linalg.norm(np.diff(xyz, axis=0), axis=1) < 4.6
    turn3, turn4 = (np.linalg.norm(xyz[k:] - xyz[:-k], axis=1) for k in (3, 4))
    helical = np.zeros(n, bool)
    for i in range(n - 4):
        if 3.8 < turn3[i] < 6.3 and 4.8 < turn4[i] < 7.4 and joined[i:i + 4].all():
            helical[i:i + 5] = True
    kd = np.array([KD.get(r, -3.5) for r in names])
    middle, axis = [], []
    for i, j in _runs(helical, joined, WINDOW):
        mean = [kd[k:k + WINDOW].mean() for k in range(i, j - WINDOW + 1)]
        k = i + int(np.argmax(mean))
        if max(mean) >= 1:
            v = xyz[k + WINDOW - 4:k + WINDOW].mean(0) - xyz[k:k + 4].mean(0)
            middle.append(xyz[k:k + WINDOW].mean(0))
            axis.append(v / np.linalg.norm(v))
    return np.array(middle).reshape(-1, 3), np.array(axis).reshape(-1, 3)


def strands(xyz):
    """(first, one past the last) of each stretch of at least STRAND residues in extended conformation."""
    n = len(xyz)
    if n < STRAND:
        return []
    joined = np.linalg.norm(np.diff(xyz, axis=0), axis=1) < 4.6
    step2 = np.linalg.norm(xyz[2:] - xyz[:-2], axis=1)
    extended = np.zeros(n, bool)
    for i in range(n - 2):
        if 5.8 < step2[i] < 7.6 and joined[i] and joined[i + 1]:
            extended[i + 1] = True
    return _runs(extended, joined, STRAND)


def common_axis(axes):
    """The direction closest to all of AXES, whichever way each runs, and how well they keep to it (1: parallel)."""
    values, vectors = np.linalg.eigh(axes.T @ axes)
    return vectors[:, -1], float(np.sqrt(values[-1] / len(axes)))


def barrels(xyz):
    """(centre, axis, strands) of each closed ring of paired strands, the most strands first."""
    found = strands(xyz)
    if len(found) < MIN_STRANDS:
        return []
    mid = np.array([xyz[i:j].mean(0) for i, j in found])
    way = np.array([xyz[j - 2:j].mean(0) - xyz[i:i + 2].mean(0) for i, j in found])
    way /= np.linalg.norm(way, axis=1)[:, None]
    # paired: at least three residues of one strand within 6.5 A of the other
    link = np.zeros((len(found),) * 2, bool)
    for a in range(len(found)):
        for b in range(a + 1, len(found)):
            if abs(way[a] @ way[b]) > 0.5 and np.linalg.norm(mid[a] - mid[b]) < 25:
                pa, pb = xyz[slice(*found[a])], xyz[slice(*found[b])]
                close = np.linalg.norm(pa[:, None] - pb[None], axis=2).min(1) < 6.5
                link[a, b] = link[b, a] = close.sum() >= 3
    left, out = set(range(len(found))), []
    while left:
        group, new = set(), {min(left)}
        while new:
            group |= new
            new = {b for a in new for b in np.flatnonzero(link[a]) if b in left} - group
        left -= group
        group = np.array(sorted(group))
        for _ in range(6):                    # leave out strands of other domains that pair with the barrel's
            if len(group) < MIN_STRANDS:
                break
            axis, order = common_axis(way[group])
            beads = np.concatenate([xyz[slice(*found[g])] for g in group])
            flat = np.eye(3) - np.outer(axis, axis)
            # the axis passes through the point nearest to equally far from every residue (a circle fitted in the plane)
            u = np.linalg.svd(flat)[0][:, :2]
            p = beads @ u
            fit = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
            radius = np.sqrt(max(fit[2] + fit[0] ** 2 + fit[1] ** 2, 0))
            off = np.array([np.abs(np.linalg.norm(xyz[slice(*found[g])] @ u - fit[:2], axis=1) - radius).mean() for g in group])
            along = mid[group] @ axis
            good = (off < 5) & (np.abs(along - np.median(along)) < 20)
            if good.all():
                q = mid[group] @ u - fit[:2]
                angle = np.sort(np.arctan2(q[:, 1], q[:, 0]))
                gap = np.max(np.diff(np.r_[angle, angle[0] + 2 * np.pi]))
                if 6 < radius < 35 and gap < np.radians(110) and order > 0.5:
                    out.append((u @ fit[:2] + axis * np.median(along), axis, len(group)))
                break
            group = group[good]
    return sorted(out, key=lambda b: -b[2])


def middles(xyz, names):
    """(the middles of the hydrophobic helices, those of the barrels)"""
    return helices(xyz, names)[0], np.array([b[0] for b in barrels(xyz)]).reshape(-1, 3)


def belt(heights):
    """Centre of the most populated belt, 2 BELT thick, and which of HEIGHTS are in it."""
    best = max(heights, key=lambda h: (np.sum(np.abs(heights - h) < BELT), -np.abs(heights - h)[np.abs(heights - h) < BELT].sum()))
    inside = np.abs(heights - best) < BELT
    return float(np.mean(heights[inside])), inside


def starts(xyz, names):
    """[(normal, height of the inner membrane, of the outer), what]: the normal points from the inner membrane to the outer."""
    middle, axis = helices(xyz, names)
    rings = barrels(xyz)
    out = []

    def add(normal, heads, tails, what):
        normal = normal / np.linalg.norm(normal)
        inner, outer = belt(tails @ normal)[0], float(np.average(heads[0] @ normal, weights=heads[1]))
        if outer < inner:
            normal, inner, outer = -normal, -inner, -outer
        if outer - inner >= MIN_APART and not any(
                np.degrees(np.arccos(min(1, normal @ n))) < ALIKE and abs(inner - i) < 6 and abs(outer - o) < 6 for (n, i, o), _ in out):
            out.append(((normal, inner, outer), what))

    if len(middle) and rings:
        for use, which in ((rings, "barrels"), (rings[:1], "largest barrel")):
            heads = np.array([r[0] for r in use]), np.array([r[2] for r in use], float)
            nb = common_axis(np.array([r[1] for r in use]))[0]
            for tails, ways, those in ((middle, axis, "helices"),):
                nh = common_axis(ways)[0]
                nh = nh * (1 if nh @ nb >= 0 else -1)
                add(nb + nh, heads, tails, f"between the {which} and the {those}")
                add(nh, heads, tails, f"along the {those}")
                add(nb, heads, tails, f"along the {which}")
                # the normal for which the helices' middles are level, kept near the segments' own directions
                level = belt(tails @ nh)[1]
                if level.sum() >= 3:
                    c = tails[level] - tails[level].mean(0)
                    m = c.T @ c / level.sum() / BELT ** 2 - ways[level].T @ ways[level] / level.sum() - np.outer(nb, nb)
                    n = np.linalg.eigh(m)[1][:, 0]
                    add(n, heads, tails, f"with the {those} level, and the {which}")
    elif len(middle) >= 4:
        n = common_axis(axis)[0]
        h = middle @ n
        low, inside = belt(h)
        rest = np.abs(h - low) >= MIN_APART - BELT
        if rest.sum() >= 2:
            other = middle[rest]
            high, _ = belt(other @ n)
            if abs(high - low) >= MIN_APART:
                add(n, (other[np.abs(other @ n - high) < BELT], None), middle[inside], "two belts of helices")
    return out
