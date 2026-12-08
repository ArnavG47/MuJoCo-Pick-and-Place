"""Flex target for the suction-cup model: ray casting against a soft object and spreading a
suction force over its surface.

Why this file exists
--------------------
MuJoCo 3.16's adhesion actuator applies no force through flex contacts, so a suction cup cannot
hold a soft object (assets/objects/soft/, built by src/make_soft_objects.py) the way it holds a
rigid one. src/suction.py models the vacuum cup itself (seal, pressure, F = p * A); it needs two
things from the object, which `FlexTarget` provides:

    ray(data, origin, direction)    where is the object's surface along a line?  (seal / leak test)
    apply_pressure(data, ...)       pull the surface patch under the cup lip with a given force

How a soft object moves in MuJoCo (dof="trilinear" or "quadratic")
------------------------------------------------------------------
The flex is not moved vertex by vertex. A small grid of *node bodies* (2x2x2 = 8 nodes for
trilinear, 3x3x3 = 27 for quadratic) spans the object's bounding box. Each node body has three
slide joints (world x, y, z), so the object has 24 or 81 degrees of freedom however fine its mesh.
Every mesh vertex sits at a fixed blend of the node positions:

    x_v = sum_n  W[v, n] * x_n          (metres, world frame)

W[v, n] depends only on the vertex's reference position inside the node box (model.flex_vert0,
already normalised to [0, 1] per axis): a product of 1-D Lagrange polynomials, one per axis
(linear for trilinear, quadratic for quadratic). Each row of W sums to 1.

Forces go the other way through the same weights (principle of virtual work): a force f_v at
vertex v becomes W[v, n] * f_v on node n. Because each row of W sums to 1, the node forces add up
to exactly the total vertex force, and they have the same moment about any point (the blend is
linear, so sum_n W[v, n] * x_n = x_v).

Speed notes (this runs every 1 ms physics step)
-----------------------------------------------
- np.take(V, idx, axis=0) is ~7x faster than V[idx] for row gathers here, and min/max over a short
  axis (shape (T, 3) -> (T,)) is slow, so the code keeps one index array per triangle corner and
  uses np.minimum / np.maximum on whole columns.
- ray/rays first keep only the triangles whose 2-D bounding box (seen along the ray) overlaps
  the rays, then run the exact ray/triangle test on those few.
- The per-direction pass over the whole surface (vertices rotated into the ray frame, triangle
  bounding boxes, projected areas) is cached and reused while data.flexvert_xpos is unchanged,
  so one time step's rim rays, centre ray and apply_pressure share it (see FlexTarget._frame).
- apply_pressure only looks at the triangles touching the vertices under the lip, via a
  precomputed vertex -> triangle table.

Units: metres, newtons, seconds, kilograms throughout.
"""
import os
import re

import numpy as np
import mujoco

SOFT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "objects", "soft")


# --------------------------------------------------------------------------- scene helper
def flex_scene_xml(name, pos=(0, 0, 0), coarse=True):
    """Return the <flexcomp ...>...</flexcomp> element of soft object `name`, ready to paste into a
    scene's <worldbody>.

    name    folder name under assets/objects/soft/, e.g. "sponge", "polybag_small"
    pos     (x, y, z) in metres: where the flexcomp is placed. The meshes are built with their
            lowest point at z = 0, so pos=(x, y, 0.001) sets the object just above a floor at z = 0.
    coarse  True -> object_coarse.xml (fewer vertices, faster; use for batch trials)

    The mesh file path is made absolute so the XML works from any directory. Remember the scene
    needs <option integrator="discrete"/>, and the element must be in the XML string before
    MjSpec.from_string() / MjModel.from_xml_string() (MjSpec.attach() drops flexes).
    """
    folder = os.path.abspath(os.path.join(SOFT_DIR, name))
    path = os.path.join(folder, "object_coarse.xml" if coarse else "object.xml")
    with open(path) as fh:
        text = fh.read()
    match = re.search(r"<flexcomp\b.*?</flexcomp>", text, re.S)
    if match is None:
        raise ValueError(f"no <flexcomp> element in {path}")
    elem = match.group(0)
    elem = re.sub(r'\bfile="([^"]+)"', lambda m: f'file="{os.path.join(folder, m.group(1))}"', elem, count=1)
    pos_txt = " ".join(f"{float(p):.6g}" for p in pos)
    elem = re.sub(r'\bpos="[^"]*"', f'pos="{pos_txt}"', elem, count=1)
    return elem


# --------------------------------------------------------------------------- interpolation
def _lagrange_1d(u, order):
    """1-D Lagrange basis on equally spaced nodes in [0, 1].
    u: (N,) reference coordinates.  order 1 -> nodes {0, 1};  order 2 -> nodes {0, 0.5, 1}.
    Returns (N, order + 1); each row sums to 1."""
    if order == 1:
        return np.stack([1.0 - u, u], axis=1)
    if order == 2:
        return np.stack([2.0 * (u - 0.5) * (u - 1.0),
                         -4.0 * u * (u - 1.0),
                         2.0 * u * (u - 0.5)], axis=1)
    raise ValueError(f"unsupported interpolation order {order}")


def interpolation_weights(model, flex_id):
    """Dense (nvert, nnode) matrix W with  flexvert_xpos = W @ node_positions  for flex `flex_id`.

    model.flex_interp is 1 for dof="trilinear" and 2 for dof="quadratic".
    Node n = (i * k1 + j) * k1 + k for grid index (i, j, k) along (x, y, z), k1 = order + 1
    (x is the slowest index), which is the order of model.flex_nodebodyid."""
    order = int(model.flex_interp[flex_id])
    if order == 0:
        raise ValueError("flex has no interpolated dofs (dof='full'); FlexTarget needs trilinear/quadratic")
    va, nv = model.flex_vertadr[flex_id], model.flex_vertnum[flex_id]
    u = model.flex_vert0[va:va + nv]                       # (nv, 3) reference coords in [0, 1]
    bx, by, bz = (_lagrange_1d(u[:, a], order) for a in range(3))
    W = np.einsum("vi,vj,vk->vijk", bx, by, bz).reshape(nv, -1)
    assert W.shape[1] == model.flex_nodenum[flex_id]
    return W


# --------------------------------------------------------------------------- small vector helpers
# np.cross / np.einsum carry ~10 us of fixed overhead per call, which dominates for the few dozen
# vectors handled per step, so these use plain element-wise arithmetic instead.
def _cross(a, b):
    """Row-wise cross product of (N, 3) arrays (b may also be a single (3,) vector)."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def _dot(a, b):
    """Row-wise dot product of (N, 3) arrays -> (N,)."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


# --------------------------------------------------------------------------- ray frame
def _ray_frame(D):
    """(3, 3) matrix with columns (e1, e2, D): e1, e2 are unit vectors perpendicular to the unit
    ray direction D and to each other. X @ frame gives, per point, its 2-D position as seen looking
    along D (columns 0, 1) and its depth along D (column 2), all in metres."""
    dx, dy, dz = float(D[0]), float(D[1]), float(D[2])
    if abs(dx) < 0.9:                     # e1 = D x (1, 0, 0)
        e1 = (0.0, dz, -dy)
    else:                                 # e1 = D x (0, 1, 0)
        e1 = (-dz, 0.0, dx)
    n = (e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2) ** 0.5
    e1 = (e1[0] / n, e1[1] / n, e1[2] / n)
    e2 = (dy * e1[2] - dz * e1[1], dz * e1[0] - dx * e1[2], dx * e1[1] - dy * e1[0])   # D x e1
    return np.array([[e1[0], e2[0], dx], [e1[1], e2[1], dy], [e1[2], e2[2], dz]])


# --------------------------------------------------------------------------- target
class FlexTarget:
    """One soft object (flex) as a suction target.

    Parameters
    ----------
    model     mujoco.MjModel containing the flex
    flex_id   index of the flex (e.g. mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "sponge"))
    layer     m. In apply_pressure, only vertices within `layer` (measured along the cup axis) of
              the closest qualifying vertex count as "the surface facing the cup". This keeps folds
              lower down in a crumpled bag from receiving force. Default 8 mm.
    weighting "projected" (default) or "surface": how apply_pressure shares the force between the
              vertices under the lip; see pressure_weights.

    Precomputed (constant for the run):
      tris        (T, 3) int   surface triangles, as indices into this flex's vertices (0..nvert-1),
                               ordered so the right-hand normal points out of the object
      W           (nvert, nnode) interpolation weights (see module docstring)
      node_body   (nnode,) int body id of each node
      node_jnt    (nnode, 3) int joint ids of each node's 3 slide joints
      node_dof    (nnode, 3) int dof address (index into qvel) of those joints
      node_axes   (nnode, 3, 3) world direction of each of those joints (constant: nodes only slide)
      mass        kg, total mass of the object (sum of node body masses)

    After apply_pressure, `last_ids` / `last_weights` hold the vertices that received force and
    their share of it (handy for drawing the patch).
    """

    def __init__(self, model, flex_id, layer=0.008, weighting="projected"):
        if model.flex_dim[flex_id] != 3:
            raise ValueError("FlexTarget expects a dim=3 (solid) flex")
        self.model = model
        self.flex_id = flex_id
        self.layer = float(layer)
        if weighting not in ("projected", "surface"):
            raise ValueError("weighting must be 'projected' or 'surface'")
        self.weighting = weighting
        self._cache = None                                   # see _frame()
        self.vadr = int(model.flex_vertadr[flex_id])
        self.nvert = int(model.flex_vertnum[flex_id])

        # surface: for dim=3 the shell list holds the boundary triangles (flex-local vertex ids)
        sa, sn = model.flex_shelldataadr[flex_id], model.flex_shellnum[flex_id]
        self.tris = model.flex_shell[sa:sa + 3 * sn].reshape(sn, 3).astype(np.int64)
        ref = mujoco.MjData(model)                           # reference (initial) state
        mujoco.mj_forward(model, ref)
        self._orient_outwards(ref)
        self._t0, self._t1, self._t2 = (np.ascontiguousarray(self.tris[:, k]) for k in range(3))
        self._tcorner = np.concatenate([self._t0, self._t1, self._t2])   # all 1st corners, then 2nd, then 3rd
        self.surf_verts = np.unique(self.tris)               # vertices on the surface (sorted)
        self.is_surf = np.zeros(self.nvert, bool)            # True for surface vertices
        self.is_surf[self.surf_verts] = True

        # vertex -> triangle table, padded with -1: row v lists the triangles that have v as a corner
        T = len(self.tris)
        tri_of = np.repeat(np.arange(T), 3)
        order = np.argsort(self.tris.ravel(), kind="stable")
        vert_sorted = self.tris.ravel()[order]
        counts = np.bincount(vert_sorted, minlength=self.nvert)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        rank = np.arange(3 * T) - starts[vert_sorted]
        self.vert_tris = np.full((self.nvert, counts.max()), -1, np.int64)
        self.vert_tris[vert_sorted, rank] = tri_of[order]

        # vertex -> node weights
        self.W = interpolation_weights(model, flex_id)

        # node bodies and their slide-joint dofs
        na, nn = model.flex_nodeadr[flex_id], model.flex_nodenum[flex_id]
        self.node_body = model.flex_nodebodyid[na:na + nn].copy()
        self.node_jnt = np.zeros((nn, 3), np.int64)
        for n, b in enumerate(self.node_body):
            if model.body_jntnum[b] != 3:
                raise ValueError(f"node body {b} has {model.body_jntnum[b]} joints, expected 3 slide joints")
            j0 = model.body_jntadr[b]
            for a in range(3):
                if model.jnt_type[j0 + a] != mujoco.mjtJoint.mjJNT_SLIDE:
                    raise ValueError("node joints must be slide joints")
                self.node_jnt[n, a] = j0 + a
        self.node_dof = model.jnt_dofadr[self.node_jnt]
        self.mass = float(model.body_mass[self.node_body].sum())
        # world direction of each node joint, (nnode, 3 joints, 3). Node bodies only slide, never
        # rotate, so these are constant. (In practice world x, y, z, even for a rotated flexcomp.)
        self.node_axes = ref.xaxis[self.node_jnt.ravel()].reshape(-1, 3, 3).copy()
        self.last_ids, self.last_weights = None, None

    # ------------------------------------------------------------------ setup helpers
    def _orient_outwards(self, ref):
        """Flip all triangles if their normals point inwards (checked once at the reference shape in
        MjData `ref`: the signed volume enclosed by an outward-facing closed surface is positive)."""
        V = ref.flexvert_xpos[self.vadr:self.vadr + self.nvert]
        a, b, c = V[self.tris[:, 0]], V[self.tris[:, 1]], V[self.tris[:, 2]]
        signed_vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
        if signed_vol < 0:
            self.tris = self.tris[:, ::-1].copy()

    # ------------------------------------------------------------------ geometry
    def verts(self, data):
        """(nvert, 3) current vertex positions of this flex, metres, world frame (a view, do not modify).
        MuJoCo updates data.flexvert_xpos in mj_step / mj_forward."""
        return data.flexvert_xpos[self.vadr:self.vadr + self.nvert]

    def _frame(self, data, direction):
        """Everything about the current surface that depends only on the viewing direction, cached.

        Rotates all vertices into the ray frame (e1, e2, D) of unit `direction` D (see _ray_frame).
        Returns a dict with
          F            (3, 3) the frame matrix (world -> frame: x_frame = x_world @ F)
          VF           (3, nvert) frame coordinates of every vertex: rows e1, e2, depth along D (m)
          X, Y, Z      (3 corners, T) the same for every triangle corner
          xlo .. yhi   (T,) 2-D bounding box of each triangle as seen along D (m)
          den          (T,) 2 x signed projected area of each triangle (m^2) = (outward normal . D)
                       x 2 x area. Negative when the triangle faces the viewer, i.e. its outward
                       normal points back against D (toward the ray origin / the cup).
          den_pad      den with one extra 0 at the end (index -1), used for vert_tris padding
        The result is reused while the direction and data.flexvert_xpos are exactly unchanged (an
        exact array comparison, so it can never go stale), so the rim rays, the centre ray and
        apply_pressure of one time step share one pass over the surface."""
        D = np.asarray(direction, float)
        D = D / np.sqrt(D @ D)
        key = (float(D[0]), float(D[1]), float(D[2]))
        V = self.verts(data)
        c = self._cache
        if c is not None and c["key"] == key and np.array_equal(c["V"], V):
            return c
        T = len(self.tris)
        F = _ray_frame(D)
        VF = (V @ F).T                                          # (3, nvert)
        X, Y, Z = np.take(VF, self._tcorner, axis=1).reshape(3, 3, T)
        den = (X[1] - X[0]) * (Y[2] - Y[0]) - (Y[1] - Y[0]) * (X[2] - X[0])
        c = dict(key=key, V=V.copy(), F=F, VF=VF, X=X, Y=Y, Z=Z, den=den,
                 den_pad=np.append(den, 0.0),                   # extra 0 for the -1 padding in vert_tris
                 xlo=np.minimum(np.minimum(X[0], X[1]), X[2]), xhi=np.maximum(np.maximum(X[0], X[1]), X[2]),
                 ylo=np.minimum(np.minimum(Y[0], Y[1]), Y[2]), yhi=np.maximum(np.maximum(Y[0], Y[1]), Y[2]))
        self._cache = c
        return c

    def _cast(self, data, origins, direction, both_sides=False):
        """Shared ray caster. origins (R, 3) m, direction (3,) unit vector.
        Returns t (R,) m (np.inf = miss), tri (R,) triangle index (-1 = miss), bary (R, 3)
        barycentric weights of the hit point on that triangle's corners (zeros on a miss).

        Method (gives the same answer as the classic Moller-Trumbore ray/triangle test, but needs
        fewer numpy calls):
          1. Look along the ray (the cached _frame): a ray becomes one 2-D point (its e1, e2
             coordinates) plus a start depth along D.
          2. Keep only triangles whose 2-D bounding box overlaps the box around all ray points,
             then the (ray, triangle) pairs whose box contains that ray's point.
          3. For each pair: 2-D barycentric coordinates (w0, w1, w2) of the ray point. All >= 0
             means the ray passes through the triangle; the hit depth is w0*d0 + w1*d1 + w2*d2
             (corner depths), so t = hit depth - ray start depth.
          4. Per ray, the smallest t >= 0 wins.
        both_sides=False only tests triangles that face the ray (outward normal . D < 0). A ray
        that starts outside the object always enters through such a triangle, so the answer is
        the same and the bags' many bottom triangles are skipped. both_sides=True also tests the
        back faces, so a ray starting inside the object returns where it exits."""
        O = np.atleast_2d(np.asarray(origins, float))
        R = len(O)
        fr = self._frame(data, direction)
        X, Y, Z = fr["X"], fr["Y"], fr["Z"]
        xlo, xhi, ylo, yhi = fr["xlo"], fr["xhi"], fr["ylo"], fr["yhi"]
        o = O @ fr["F"]                                         # (R, 3) rays in the frame
        ox, oy, oz = o[:, 0:1], o[:, 1:2], o[:, 2:3]            # (R, 1) each
        t_out = np.full(R, np.inf)
        tri_out = np.full(R, -1)
        bary_out = np.zeros((R, 3))

        # 2. bounding-box prefilter
        eps = 1e-9
        near = ((xlo <= ox.max() + eps) & (xhi >= ox.min() - eps) &
                (ylo <= oy.max() + eps) & (yhi >= oy.min() - eps))
        near = np.flatnonzero(near if both_sides else near & (fr["den"] < 0))
        if len(near) == 0:
            return t_out, tri_out, bary_out
        if R > 1:
            r_idx, k = np.nonzero((ox >= xlo[near] - eps) & (ox <= xhi[near] + eps) &
                                  (oy >= ylo[near] - eps) & (oy <= yhi[near] + eps))
            t_idx = near[k]
        else:
            r_idx, t_idx = np.zeros(len(near), np.int64), near
        # 3. 2-D barycentric test on each (ray, triangle) pair
        ax_, bx_, cx_ = X[:, t_idx]
        ay_, by_, cy_ = Y[:, t_idx]
        az_, bz_, cz_ = Z[:, t_idx]
        den = fr["den"][t_idx]                                  # 2 x projected (signed) area
        good = np.abs(den) > 1e-20                              # skip triangles seen edge-on
        inv = np.where(good, 1.0 / np.where(good, den, 1.0), 0.0)
        wx, wy = ox[r_idx, 0] - ax_, oy[r_idx, 0] - ay_
        u = (wx * (cy_ - ay_) - wy * (cx_ - ax_)) * inv         # weight of corner 1
        v = ((bx_ - ax_) * wy - (by_ - ay_) * wx) * inv         # weight of corner 2
        tol = 1e-12
        t = (1.0 - u - v) * az_ + u * bz_ + v * cz_ - oz[r_idx, 0]   # depth of hit - depth of origin
        hit = np.flatnonzero(good & (u >= -tol) & (v >= -tol) & (u + v <= 1 + tol) & (t >= 0))
        if len(hit) == 0:
            return t_out, tri_out, bary_out
        # 4. nearest hit per ray
        r_idx, t_idx, t, u, v = r_idx[hit], t_idx[hit], t[hit], u[hit], v[hit]
        np.minimum.at(t_out, r_idx, t)
        best = np.flatnonzero(t == t_out[r_idx])                # the pair(s) that achieved the minimum
        rr = r_idx[best]
        tri_out[rr] = t_idx[best]
        bary_out[rr] = np.stack([1.0 - u[best] - v[best], u[best], v[best]], axis=1)
        return t_out, tri_out, bary_out

    def rays(self, data, origins, direction, both_sides=False):
        """Batched ray cast for several rays sharing one direction (e.g. the rim rays of a cup;
        much cheaper than calling ray() in a loop).

        origins    (R, 3) start points, m, world frame
        direction  (3,) unit vector
        both_sides False (default): only surface facing the ray counts, i.e. the first point where
                   a ray from outside enters the object. Start rays outside the object (e.g. a few
                   mm behind the cup lip); a ray starting inside sees only surface further on.
                   True: back faces count too, so a ray starting inside returns where it exits.
        Returns (R,) distances in metres along `direction` to the first surface hit
        (>= -flex_radius, see below), np.inf where a ray misses. Uses the current
        data.flexvert_xpos, so call it after mj_step / mj_forward.

        The distance is to the surface the cup actually touches: MuJoCo collides a flex as its
        mesh grown by the flexcomp's radius (model.flex_radius, 1 mm for our objects), so a cup
        lip resting on the object sits that far off the bare mesh. The radius is taken off the
        hit on the bare mesh; without that, every lip gap read 1 mm too big. A ray that starts
        inside that 1 mm layer gives a value down to -flex_radius."""
        t = self._cast(data, origins, direction, both_sides)[0]
        return t - self.model.flex_radius[self.flex_id]     # m; a miss stays np.inf

    def ray(self, data, origin, direction, both_sides=False):
        """Distance in metres along unit `direction` from `origin` (world, m) to the first hit on this
        object's surface, or None if the ray misses. `both_sides` as in rays(). Uses the current
        data.flexvert_xpos, so call it after mj_step / mj_forward. For several rays with the same
        direction, rays() is faster."""
        t = self._cast(data, np.asarray(origin, float)[None], direction, both_sides)[0][0]
        t = t - self.model.flex_radius[self.flex_id]         # m, to the grown surface, as in rays()
        return None if np.isinf(t) else float(t)

    # ------------------------------------------------------------------ forces
    def pressure_weights(self, data, center, axis, radius):
        """Which vertices carry the suction force, and what share each gets.

        center  (3,) m, world: centre of the cup lip
        axis    (3,) unit vector along the cup axis, pointing from the cup toward the object
        radius  m: lip radius

        A vertex qualifies if
          1. its distance from the cup axis is <= radius (i.e. inside the lip, seen along the axis),
          2. the surface around it faces the cup (area-weighted outward normal . axis < 0): it is on
             the near side, not on the far side of the object, which projects into the same circle,
          3. it lies within `self.layer` (along the axis) of the closest qualifying vertex.

        Weight (self.weighting):
          "projected" (default)  1/3 of the area of each adjacent triangle *as seen along the axis*
                                 (m^2). A uniform pressure p pulls each bit of surface along the axis
                                 with p x (its area projected onto the lip plane), so this is the
                                 uniform-pressure share of an axial force; on a face square to the
                                 axis it equals the true area. It also comes free with the cached
                                 ray frame, so it is cheap.
          "surface"              1/3 of the true area of each adjacent triangle (m^2). Gives steep
                                 or wrinkled parts of the patch more than their axial share. Slower.
        Returns (vertex ids (k,), weights (k,) summing to 1), or (None, None) if nothing qualifies.
        """
        fr = self._frame(data, axis)
        VF = fr["VF"]
        c = np.asarray(center, float) @ fr["F"]              # centre in the frame
        dx, dy = VF[0] - c[0], VF[1] - c[1]
        cand = np.flatnonzero((dx * dx + dy * dy <= radius * radius) & self.is_surf)
        if len(cand) == 0:
            return None, None

        # den of the adjacent triangles: 2 x projected area x sign(normal . axis)
        vt = np.take(self.vert_tris, cand, axis=0)           # (k, maxdeg); padding -1 picks den_pad[-1] = 0
        nd = np.take(fr["den_pad"], vt).sum(axis=1)          # (k,) 2 x (area-weighted normal . axis)
        keep = nd < 0                                        # facing the cup
        cand, vt, nd = cand[keep], vt[keep], nd[keep]
        if len(cand) == 0:
            return None, None
        h = VF[2, cand]                                      # depth along the axis, m
        keep = h <= h.min() + self.layer                     # nearest layer only
        cand, vt, nd = cand[keep], vt[keep], nd[keep]

        if self.weighting == "projected":
            area = -nd / 6.0                                 # m^2, net projected area share
        else:
            V = self.verts(data)
            valid = vt >= 0
            tid = np.where(valid, vt, 0).ravel()
            p0 = np.take(V, self._t0[tid], axis=0)
            fn = _cross(np.take(V, self._t1[tid], axis=0) - p0, np.take(V, self._t2[tid], axis=0) - p0)
            area = (np.sqrt(_dot(fn, fn)).reshape(vt.shape) * valid).sum(axis=1) / 6.0
        total = area.sum()
        if total <= 0:
            return None, None
        return cand, area / total

    def apply_pressure(self, data, center, axis, radius, force_vec, xfrc):
        """Spread a total force over the surface patch under the cup lip and ADD it to `xfrc`.

        data       mujoco.MjData (vertex positions are read from data.flexvert_xpos)
        center     (3,) m, world: centre of the cup lip
        axis       (3,) unit vector, cup axis pointing from the cup toward the object
        radius     m: lip radius (vertices farther than this from the axis get no force)
        force_vec  (3,) N, world: total force on the object. For suction this is roughly
                   -p * A * axis (p = vacuum in Pa, A = cup area in m^2), i.e. toward the cup.
        xfrc       (nbody, 6) body-force array to add into, laid out like data.xfrc_applied.
                   The caller zeroes it each step if it should not accumulate.

        Each qualifying vertex (see pressure_weights) gets force_vec * (its area share), which
        approximates a uniform pressure over the patch. If no vertex qualifies (e.g. the lip only
        sees a sharp edge), the force goes to the three corners of the triangle hit by the ray
        from `center` along `axis`, split by the barycentric coordinates of the hit point.
        Returns True if force was applied, False if not even the centre ray hits the object.

        Vertex forces become node forces through W (f_node = W^T f_vertex), so the node forces sum
        to force_vec and have the same moment as the vertex forces. Each node force goes on its
        node body (xfrc rows node_body, force part). The node only slides, so MuJoCo keeps just
        the part of it along the node's three slide joints (world x, y, z): all of it.
        """
        F = np.asarray(force_vec, float)
        ids, w = self.pressure_weights(data, center, axis, radius)
        if ids is None:
            _, tri, bary = self._cast(data, np.asarray(center, float)[None], axis, both_sides=True)
            if tri[0] < 0:
                self.last_ids, self.last_weights = None, None
                return False
            ids, w = self.tris[tri[0]], bary[0]
        node_share = w @ np.take(self.W, ids, axis=0)       # (nnode,), sums to 1
        f_node = node_share[:, None] * F[None, :]           # (nnode, 3) N
        xfrc[self.node_body, :3] += f_node
        self.last_ids, self.last_weights = ids, w
        return True
