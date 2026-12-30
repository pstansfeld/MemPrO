"""Membranes with two curvatures (Insane4MemPrO -curv_xy; MemPrO -c -cs two).

MemPrO fits a protein with a patch of membrane whose midplane passes through the origin, level there, with one curvature
along x and another along y: a patch of a torus (a sphere where the two are equal, a ridge where one is 0, a saddle where
their signs differ). Here that patch is kept around the protein, and the rest of a periodic box is filled with the
membrane that bends least: the shape that minimises the Helfrich energy, bending plus a small tension, for the patch's
position and slope at its edge. A bowl then levels out all round it and a ridge carries on through the box.

Lengths are in nm and curvatures in 1/nm, above 0 where the membrane falls away from the z axis.
"""

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, cKDTree

# How far beyond the protein the fitted patch is kept, and how steep it may get (degrees from level)
PATCH_MARGIN = 1.0
MAX_SLOPE = 65.0
# Room around the patch for the membrane to level out in. With 4 nm the free membrane bends no more than the patch does
# (21JT, radius 11 nm: mean curvature 0.18 against 0.18 /nm for 95% of it; 0.11 with 7 nm), and the system is a third smaller
RELAX_ROOM = 4.0
# sqrt(bending modulus/tension): bends die away over this length
RELAX_LENGTH = 6.0


def _across(a, h, k):
    """Distance along a circle through the origin with its centre at -1/k, and height above it, for a along and h across."""
    if abs(k) < 1e-9:
        return a, h
    return np.arctan2(k * a, 1 + k * h) / k, (k * (a * a + h * h) + 2 * h) / (1 + np.hypot(k * a, 1 + k * h))


def _off(s, h, k):
    """Back from _across."""
    if abs(k) < 1e-9:
        return s, h
    return (1 + k * h) * np.sin(k * s) / k, ((1 + k * h) * np.cos(k * s) - 1) / k


def _spread(gauss, u, v):
    """Factors that make u, v the direction and distance from the origin, to second order (as in MemPrOD)."""
    a, b = gauss * u * u / 3, gauss * v * v / 6
    return (1 + b, 1 / (1 + a)) if gauss > 0 else (1 / (1 - b), 1 - a)


def unroll(xyz, kx, ky):
    """Coordinates about the patch: distances along it from the z axis, and the height along its normal. The same as
    MemPrOD's, so that its maps can be read here."""
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if kx == ky and kx != 0:
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        arc, h = _across(r, xyz[:, 2], kx)
        by = np.where(r > 1e-9, arc / np.maximum(r, 1e-9), 1.0)
        return np.stack((xyz[:, 0] * by, xyz[:, 1] * by, h), axis=1)
    v, h = _across(xyz[:, 1], xyz[:, 2], ky)
    u, h = _across(xyz[:, 0], h, kx)
    fu, fv = _spread(kx * ky, u, v)
    return np.stack((u * fu, v * fv, h), axis=1)


def roll(uvh, kx, ky):
    """Back from unroll."""
    uvh = np.asarray(uvh, dtype=float).reshape(-1, 3)
    u, v = uvh[:, 0], uvh[:, 1]
    if kx == ky and kx != 0:
        arc = np.hypot(u, v)
        r, z = _off(arc, uvh[:, 2], kx)
        by = np.where(arc > 1e-9, r / np.maximum(arc, 1e-9), 1 + kx * uvh[:, 2])
        return np.stack((u * by, v * by, z), axis=1)
    for _ in range(60):
        fu, fv = _spread(kx * ky, u, v)
        u, v = (u + uvh[:, 0] / fu) / 2, (v + uvh[:, 1] / fv) / 2
    x, h = _off(u, uvh[:, 2], kx)
    y, z = _off(v, h, ky)
    return np.stack((x, y, z), axis=1)


def _patch_height(x, y, kx, ky, slope=MAX_SLOPE):
    """Height of the patch at x, y, and where it is steeper than slope (or not there at all)."""
    sx = kx * x
    ok = np.abs(sx) < 0.999
    cx = np.sqrt(1 - np.clip(sx, -0.999, 0.999) ** 2)
    h = -kx * x * x / (1 + cx)
    rho = 1 + ky * h
    ok &= rho > 0.05
    rho = np.maximum(rho, 0.05)
    sy = ky * y / rho
    ok &= np.abs(sy) < 0.999
    cy = np.sqrt(1 - np.clip(sy, -0.999, 0.999) ** 2)
    z = h * cy - ky * (y / rho) ** 2 / (1 + cy)
    return z, ok & (cx * cy >= np.cos(np.radians(slope)))


class CurvedMembrane:
    """The midplane of a membrane with curvatures kx, ky around a protein, in a box centred on the z axis.

    protein: its beads, placed about the origin; box: at least this wide (x, y). self.box is the size used."""

    def __init__(self, kx, ky, protein=None, box=(0.0, 0.0), fixed_box=(False, False), extent=3.0, spacing=0.4, quiet=False):
        self.kx, self.ky = float(kx), float(ky)
        corners = self._reach(protein, extent)
        self.reach = np.abs(corners).max(axis=0)
        need = 2 * (self.reach + RELAX_ROOM)
        #A ridge carries on along its length, so it needs no room to level out in there
        for i, k in enumerate((self.kx, self.ky)):
            if abs(k) < 1e-4:
                need[i] = 2 * self.reach[i] + 2
        self.box = np.array([b if f else max(b, n) for b, n, f in zip(box, need, fixed_box)], dtype=float)
        if not quiet:
            for name, b, n in zip("xy", self.box, need):
                if b < n - 1e-6:
                    print("WARNING: -%s %.1f nm leaves the curved membrane little room to level out in (%.1f nm would)" % (name, b, n))
        self.n = np.maximum(np.ceil(self.box / spacing).astype(int), 8)
        self.d = self.box / self.n
        self.x = (np.arange(self.n[0]) + 0.5) * self.d[0] - self.box[0] / 2
        self.y = (np.arange(self.n[1]) + 0.5) * self.d[1] - self.box[1] / 2
        gx, gy = np.meshgrid(self.x, self.y, indexing="ij")
        z, ok = _patch_height(gx, gy, self.kx, self.ky)
        hull = ConvexHull(corners)
        inside = np.all(hull.equations[:, 0, None, None] * gx + hull.equations[:, 1, None, None] * gy
                        + hull.equations[:, 2, None, None] <= 0, axis=0)
        self.patch = inside & ok
        self.z = self._relax(np.where(self.patch, z, 0.0))
        self._derivatives()

    def _reach(self, protein, extent):
        """Corners (x, y) of the patch kept: round the protein's beads near the membrane, or extent (nm) with no protein."""
        ang = np.linspace(0, 2 * np.pi, 25)[:-1]
        ring = np.stack((np.cos(ang), np.sin(ang)), axis=1)
        if protein is None or len(protein) == 0:
            return extent * ring
        flat = unroll(protein, self.kx, self.ky)
        near = flat[np.abs(flat[:, 2]) < 2.0]
        if len(near) < 3:
            return extent * ring
        on = roll(np.column_stack((near[:, :2], np.zeros(len(near)))), self.kx, self.ky)
        on = on[_patch_height(on[:, 0], on[:, 1], self.kx, self.ky, MAX_SLOPE)[1]]
        if len(on) < 3:
            return extent * ring
        hull = on[ConvexHull(on[:, :2]).vertices, :2]
        return (hull[:, None] + PATCH_MARGIN * ring[None]).reshape(-1, 2)

    def _relax(self, z):
        """The free cells' heights: least bending, from the linear (small slope) answer to the full one."""
        free = ~self.patch
        if not free.any():
            return z
        nx, ny = self.n
        size = nx * ny
        ind = np.arange(size).reshape(nx, ny)
        rows, cols, vals = [], [], []
        for axis, d in ((0, self.d[0]), (1, self.d[1])):
            for shift, w in ((1, 1.0), (-1, 1.0), (0, -2.0)):
                rows.append(ind.ravel())
                cols.append(np.roll(ind, shift, axis).ravel())
                vals.append(np.full(size, w / d ** 2))
        lap = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)).tocsr()
        op = (lap.T @ lap - lap / RELAX_LENGTH ** 2).tocsr()
        f, p = np.where(free.ravel())[0], np.where(~free.ravel())[0]
        flat = z.ravel().copy()
        flat[f] = spsolve((op[f][:, f] + 1e-9 * identity(len(f))).tocsc(), -op[f][:, p] @ flat[p])
        dx, dy = self.d

        def energy(v):
            h = flat.copy()
            h[f] = v
            h = h.reshape(nx, ny)
            r = lambda a, i, j: np.roll(np.roll(a, -i, 0), -j, 1)
            zx, zy = (r(h, 1, 0) - r(h, -1, 0)) / (2 * dx), (r(h, 0, 1) - r(h, 0, -1)) / (2 * dy)
            zxx, zyy = (r(h, 1, 0) + r(h, -1, 0) - 2 * h) / dx ** 2, (r(h, 0, 1) + r(h, 0, -1) - 2 * h) / dy ** 2
            zxy = (r(h, 1, 1) + r(h, -1, -1) - r(h, 1, -1) - r(h, -1, 1)) / (4 * dx * dy)
            a, b, g = 1 + zy ** 2, 1 + zx ** 2, 1 + zx ** 2 + zy ** 2
            top = a * zxx - 2 * zx * zy * zxy + b * zyy
            #(2H)^2 sqrt(g) = top^2 g^(-5/2), and the area
            e = np.sum(top ** 2 * g ** -2.5 + g ** 0.5 / RELAX_LENGTH ** 2)
            c = 2 * top * g ** -2.5
            by_g = -2.5 * top ** 2 * g ** -3.5 + 0.5 * g ** -0.5 / RELAX_LENGTH ** 2
            gxx, gyy, gxy = c * a, c * b, -2 * c * zx * zy
            gx = c * (-2 * zy * zxy + 2 * zx * zyy) + by_g * 2 * zx
            gy = c * (-2 * zx * zxy + 2 * zy * zxx) + by_g * 2 * zy
            grad = (r(gx, -1, 0) - r(gx, 1, 0)) / (2 * dx) + (r(gy, 0, -1) - r(gy, 0, 1)) / (2 * dy)
            grad += (r(gxx, -1, 0) + r(gxx, 1, 0) - 2 * gxx) / dx ** 2 + (r(gyy, 0, -1) + r(gyy, 0, 1) - 2 * gyy) / dy ** 2
            grad += (r(gxy, -1, -1) + r(gxy, 1, 1) - r(gxy, -1, 1) - r(gxy, 1, -1)) / (4 * dx * dy)
            return e, grad.ravel()[f]
        self._energy = energy
        res = minimize(energy, flat[f], jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 4000, "maxcor": 30, "ftol": 1e-10})
        flat[f] = res.x
        self.bending = float(res.fun)
        return flat.reshape(nx, ny)

    def _derivatives(self):
        dx, dy = self.d
        h = self.z
        r = lambda i, j: np.roll(np.roll(h, -i, 0), -j, 1)
        zx, zy = (r(1, 0) - r(-1, 0)) / (2 * dx), (r(0, 1) - r(0, -1)) / (2 * dy)
        zxx, zyy = (r(1, 0) + r(-1, 0) - 2 * h) / dx ** 2, (r(0, 1) + r(0, -1) - 2 * h) / dy ** 2
        zxy = (r(1, 1) + r(-1, -1) - r(1, -1) - r(-1, 1)) / (4 * dx * dy)
        g = 1 + zx ** 2 + zy ** 2
        #Curvatures above 0 for a dome, as kx and ky are
        self.mean = -((1 + zy ** 2) * zxx - 2 * zx * zy * zxy + (1 + zx ** 2) * zyy) / (2 * g ** 1.5)
        self.gauss = (zxx * zyy - zxy ** 2) / g ** 2
        self.area = np.sqrt(g) * dx * dy
        self.normal = np.stack((-zx, -zy, np.ones_like(zx)), axis=-1) / np.sqrt(g)[..., None]

    def _read(self, field, x, y, order=1):
        at = [(np.asarray(x) + self.box[0] / 2) / self.d[0] - 0.5, (np.asarray(y) + self.box[1] / 2) / self.d[1] - 0.5]
        shape = np.shape(at[0])
        return ndimage.map_coordinates(field, [np.ravel(c) for c in at], order=order, mode="grid-wrap").reshape(shape)

    def height(self, x, y):
        """Height of the midplane at x, y (periodic)."""
        return self._read(self.z, x, y, 3)

    def normals(self, x, y):
        n = np.stack([self._read(self.normal[..., i], x, y) for i in range(3)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def leaflet_area(self, h):
        """Area of the surface h (nm) from the midplane, along the normal."""
        return self.area * np.maximum(1 + 2 * h * self.mean + h * h * self.gauss, 0.05)

    def leaflet(self, h, area, rng):
        """Evenly spaced sites on the surface h from the midplane, one per area (nm^2), and the upward normals there.

        Six times as many are drawn at random by area, and the most crowded are taken out one at a time."""
        weight = self.leaflet_area(h).ravel()
        total = int(round(weight.sum() / area))
        many = 6 * total
        cell = rng.choice(len(weight), size=many, p=weight / weight.sum())
        i, j = np.unravel_index(cell, self.z.shape)
        x = self.x[i] + (rng.random(many) - 0.5) * self.d[0]
        y = self.y[j] + (rng.random(many) - 0.5) * self.d[1]
        normal = self.normals(x, y)
        sites = np.column_stack((x, y, self.height(x, y))) + h * normal
        reach = 2 * np.sqrt(area / (2 * np.sqrt(3)))
        #Periodic images across x and y (z is far from its own)
        low = np.append(-self.box / 2, sites[:, 2].min() - 5)
        period = np.append(self.box, sites[:, 2].max() - sites[:, 2].min() + 10)
        tree = cKDTree(np.mod(sites - low, period), boxsize=period * (1 + 1e-9))
        pairs = tree.sparse_distance_matrix(tree, reach, output_type="coo_matrix")
        off = pairs.row != pairs.col
        crowd = np.maximum(1 - pairs.data[off] / reach, 0) ** 8
        near = coo_matrix((crowd, (pairs.row[off], pairs.col[off])), shape=(many, many)).tocsr()
        load = np.asarray(near.sum(axis=1)).ravel()
        alive = np.ones(many, dtype=bool)
        for _ in range(many - total):
            k = int(np.argmax(load))
            alive[k] = False
            s = slice(near.indptr[k], near.indptr[k + 1])
            load[near.indices[s]] -= near.data[s]
            load[k] = -np.inf
        keep = np.where(alive)[0]
        return sites[keep], normal[keep]

    def distance(self, points, step=0.25):
        """Signed distance (nm) of points from the midplane, above 0 on the upper side; to about 0.02 nm near it."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        nx, ny = np.ceil(self.box / step).astype(int)
        gx, gy = np.meshgrid((np.arange(-8, nx + 8) + 0.5) * self.box[0] / nx - self.box[0] / 2,
                             (np.arange(-8, ny + 8) + 0.5) * self.box[1] / ny - self.box[1] / 2, indexing="ij")
        gx, gy = gx.ravel(), gy.ravel()
        surface = np.column_stack((gx, gy, self.height(gx, gy)))
        normal = self.normals(gx, gy)
        wrapped = points.copy()
        wrapped[:, :2] -= self.box * np.round(points[:, :2] / self.box)
        dist, at = cKDTree(surface).query(wrapped)
        above = np.einsum("ij,ij->i", wrapped - surface[at], normal[at])
        return np.where(dist < 1.5, above, np.sign(above) * dist)

    def describe(self):
        most = np.abs(self.mean[~self.patch]).max() if (~self.patch).any() else 0.0
        return ("curvatures %.4f and %.4f 1/nm along x and y over a patch %.1f by %.1f nm, levelling out in a box of %.1f by %.1f nm "
                "(rise %.1f nm, tightest mean curvature outside the patch %.3f 1/nm)"
                % (self.kx, self.ky, 2 * self.reach[0], 2 * self.reach[1], self.box[0], self.box[1], np.ptp(self.z), most))
