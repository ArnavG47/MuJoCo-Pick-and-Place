"""Generate the soft-object suite: 15 deformable objects as MuJoCo flexcomp models.

How each object is built
------------------------
1. The shape is written as an `inside(P)` test (True for points inside the solid, metres).
2. Rays are cast from one interior point (`origin`) through a fine lattice, which gives a closed,
   star-shaped surface mesh with every triangle facing outwards.
3. Surface detail (film wrinkles, creases, bottle ribs, sole tread, seams) is added by moving
   each vertex along its normal.
4. MuJoCo turns the surface mesh into a soft solid (`flexcomp type="mesh" dim="3"`): one
   tetrahedron per surface triangle, all meeting at `origin`.
   Deformation uses interpolated dofs ("trilinear" = 24 dofs, "quadratic" = 81 dofs), so the
   simulation cost does not grow with mesh detail. The fine mesh only sets the contact
   surface and what you see.

Output: assets/objects/soft/<name>/{mesh, object, view}[_coarse].{obj, xml}, plus showcase.xml.
Each object's entry (kind "soft") is written into assets/objects/catalog.json; other entries are kept.
    object.xml  only the flexcomp, no floor or options: the version to attach into the trial scene
    view.xml    floor + light + integrator="discrete", for the viewer
    *_coarse    same object with 2x longer mesh edges (~4x fewer vertices, ~2-3x faster); fine
                folds are averaged out, broad folds remain. Use it for batch trials.
Run from the project root:  python src/make_soft_objects.py

All masses, stiffnesses and frictions are rough estimates (not measured); see assets/objects/catalog.json.

Using these in the trial scene (checked with MuJoCo 3.16):
- The scene needs <option integrator="discrete"/>. implicit/implicitfast refuse flex elasticity,
  and Euler blows up for small, light or stiff soft objects.
- MjSpec.attach() drops flexes (the node bodies come across, the flex does not). Instead, paste the
  <flexcomp> from object.xml into the scene XML (with an absolute mesh path and the wanted pos)
  before MjSpec.from_string(). Attaching other parts (e.g. the gripper) afterwards keeps the flex.
- A soft object has no freejoint or single body: track it with data.flexvert_xpos, and its
  friction is model.flex_friction (not geom_friction).
"""
import json
import os

import numpy as np

OUT_DIR = "assets/objects/soft"
CATALOG_PATH = "assets/objects/catalog.json"   # one catalog for every object; keep in sync with src/objects.py
EDGE_DEFAULT = 0.004      # m, target lattice spacing (mesh edge length) unless an object sets its own


# --------------------------------------------------------------------------- mesh building
def box_lattice(n):
    """Closed triangulated surface of the cube [-1, 1]^3 with n = (nx, ny, nz) divisions.
    Returns (points (N, 3), triangles (M, 3)); triangles are ordered so their normals point out."""
    idx, pts, tris = {}, [], []

    def vid(key):
        if key not in idx:
            idx[key] = len(pts)
            pts.append(key)
        return idx[key]

    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3          # u x v = +ax, so (u, v) order faces outwards on the + side
        for side in (0, n[ax]):
            for a in range(n[u]):
                for b in range(n[v]):
                    quad = []
                    for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        key = [0, 0, 0]
                        key[ax], key[u], key[v] = side, a + da, b + db
                        quad.append(vid(tuple(key)))
                    if side == 0:
                        quad = quad[::-1]
                    # alternate the diagonal so the mesh has no directional bias
                    if (a + b) % 2:
                        tris += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
                    else:
                        tris += [(quad[0], quad[1], quad[3]), (quad[1], quad[2], quad[3])]
    P = np.array(pts, float) / np.asarray(n) * 2 - 1
    return P, np.array(tris)


def raycast(inside, O, D, tmax=2.5, steps=200, iters=30):
    """Surface points along rays O + t*D (t in [0, tmax]): the last t where inside() is still True.
    The shapes are star-shaped from O, so each ray leaves the solid exactly once."""
    ts = np.linspace(0, tmax, steps + 1)
    lo = np.zeros(len(D))
    hi = np.full(len(D), np.nan)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        todo = np.where(np.isnan(hi))[0]
        if len(todo) == 0:
            break
        out = ~inside(O + t1 * D[todo])
        hi[todo[out]] = t1
        lo[todo[out]] = t0
    assert not np.isnan(hi).any(), "shape is larger than the ray range: increase `half` or tmax"
    for _ in range(iters):
        mid = (lo + hi) / 2
        ins = inside(O + mid[:, None] * D)
        lo = np.where(ins, mid, lo)
        hi = np.where(ins, hi, mid)
    return O + lo[:, None] * D


def vertex_normals(V, T):
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])   # area-weighted face normals
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def filtered_detail(detail, V, N, edge):
    """detail() averaged over a disc of radius `edge` in each vertex's tangent plane.
    Features narrower than the mesh spacing fade out instead of turning into random spikes,
    so the coarse mesh keeps the broad folds and drops what it cannot resolve."""
    t1 = np.cross(N, [0.0, 0.0, 1.0])
    t1[np.linalg.norm(t1, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(N, t1)
    total = detail(V, N)
    k = 1
    for r in (0.25, 0.5):
        for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False) + r:
            off = r * edge * (np.cos(ang) * t1 + np.sin(ang) * t2)
            total = total + detail(V + off, N)
            k += 1
    return total / k


def build_mesh(spec, edge_scale=1.0):
    """spec: dict with inside, half (m, rough half-size of the shape), origin, optional detail and edge."""
    O = np.asarray(spec["origin"], float)
    half = np.asarray(spec["half"], float)
    edge = spec.get("edge", EDGE_DEFAULT) * edge_scale
    n = np.maximum(2, np.ceil(2 * half / edge).astype(int))
    Q, T = box_lattice(n)
    V = raycast(spec["inside"], O, Q * half)
    if "detail" in spec:
        # Move each vertex along its ray from the origin (not along the normal): seen from the
        # origin no triangle can flip, so every tetrahedron keeps a positive volume. Dividing by
        # cos(normal, ray) makes the height change measured along the normal equal to `detail`.
        N = vertex_normals(V, T)
        R = V - O
        u = R / np.linalg.norm(R, axis=1, keepdims=True)
        cos = np.clip(np.einsum("ij,ij->i", N, u), 0.3, 1.0)
        V = V + (filtered_detail(spec["detail"], V, N, edge) / cos)[:, None] * u
    return V, T, O


# --------------------------------------------------------------------------- shape helpers
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def se_r(x, y, a, b, n):
    """Superellipse 'radius': 1 on the outline |x/a|^n + |y/b|^n = 1, < 1 inside."""
    return (np.abs(x / a) ** n + np.abs(y / b) ** n) ** (1 / n)


def creases(x, y, seed, count, amp, width, length, region):
    """Sum of short straight folds (ridges or grooves) on a surface, as a height field in m.
    amp/width/length: (min, max) ranges; region: (half-x, half-y) where fold centres may land.
    The same seed always gives the same folds (detail() is evaluated several times per vertex)."""
    rng = np.random.default_rng(seed)
    h = np.zeros_like(x)
    for _ in range(count):
        cx, cy = rng.uniform(-region[0], region[0]), rng.uniform(-region[1], region[1])
        ang = rng.uniform(0, np.pi)
        ux, uy = np.cos(ang), np.sin(ang)
        s = (x - cx) * ux + (y - cy) * uy          # along the fold
        d = -(x - cx) * uy + (y - cy) * ux         # across the fold
        L, w = rng.uniform(*length), rng.uniform(*width)
        A = rng.uniform(*amp) * rng.choice([-1, 1])
        h += A * np.exp(-(d / w) ** 2) * (1 - smoothstep(0.6, 1.0, np.abs(s) / L))
    return h


def gathered_edges(x, y, a, b, seed, amp, wavelength, start=0.7):
    """Radial folds near the outline, where loose film bunches up around the contents.
    Fold spacing and height drift around the outline, and some stretches stay smooth."""
    rng = np.random.default_rng(seed)
    r = se_r(x, y, a, b, 4)
    theta = np.arctan2(y / b, x / a)
    m = max(4, int(round(np.pi * (a + b) / wavelength)))      # mean number of folds around the outline
    ph = rng.uniform(0, 2 * np.pi, 5)
    warp = 1.4 * np.sin(2 * theta + ph[0]) + 0.8 * np.sin(5 * theta + ph[1])        # uneven spacing
    height = np.clip(0.55 + 0.45 * np.sin(3 * theta + ph[2]) + 0.3 * np.sin(7 * theta + ph[3]), 0, 1)
    wave = np.sin(m * theta + warp + ph[4])
    return amp * height * smoothstep(start, 0.97, r) * np.sign(wave) * np.abs(wave) ** 0.7


def slack(x, y, seed, count, amp, sigma, region):
    """Broad, gentle bulges and dips: loose film resting unevenly on soft contents."""
    rng = np.random.default_rng(seed)
    h = np.zeros_like(x)
    for _ in range(count):
        cx, cy = rng.uniform(-region[0], region[0]), rng.uniform(-region[1], region[1])
        sx, sy = rng.uniform(*sigma), rng.uniform(*sigma)
        h += rng.uniform(-amp, amp) * np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 2)
    return h


# --------------------------------------------------------------------------- object families
def pillow_package(L, W, H, seed, rim=0.0015, n=5.0, p=3.0, q=0.45, lumps=(), crease_n=10,
                   crease_amp=(0.0015, 0.004), gather_amp=0.003, gather_wl=0.028, edge=0.005):
    """Polybag / sack: rounded-rectangle outline, thickness tapering to a thin sealed rim,
    gathered film at the edges, random folds on top and bottom, optional lumps of contents."""
    a, b, c = L / 2, W / 2, H / 2
    lumps = [(np.array(pos) * [a, b], amp, sig) for pos, amp, sig in lumps]

    # Not symmetric: the contents settle onto a flat-ish bottom and the film domes over the top,
    # so the sealed rim sits low (about a quarter of the height) instead of at mid-height.
    c_top, c_bot = 1.5 * c, 0.5 * c

    def thickness(x, y):
        r = se_r(x, y, a, b, n)
        s = np.clip(1 - r ** p, 0, 1)
        top = rim + (c_top - rim) * s ** q
        bot = rim + (c_bot - rim) * s ** (0.35 * q)
        for (lx, ly), amp, sig in lumps:
            top += amp * np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / sig ** 2) * smoothstep(1.0, 0.8, r)
        return r, top, bot

    def inside(P):
        x, y, z = P.T
        r, top, bot = thickness(x, y)
        return (r < 1) & (z < top) & (z > -bot)

    def detail(V, N):
        x, y = V[:, 0], V[:, 1]
        r, top, bot = thickness(x, y)
        region = (a * 0.8, b * 0.8)
        slack_sigma = (0.15 * min(a, b), 0.35 * min(a, b))
        f_top = (gathered_edges(x, y, a, b, seed + 3, gather_amp, gather_wl)
                 + creases(x, y, seed + 1, crease_n, crease_amp, (0.005, 0.011), (0.04, 0.12), region)
                 + slack(x, y, seed + 5, 8, 0.3 * c, slack_sigma, region))
        f_bot = 0.5 * (gathered_edges(x, y, a, b, seed + 4, gather_amp, gather_wl)
                       + creases(x, y, seed + 2, crease_n // 2, crease_amp, (0.005, 0.011), (0.04, 0.12), region))
        nz = N[:, 2]
        d = np.where(nz > 0, f_top, f_bot) * np.abs(nz) ** 1.5
        limit = 0.45 * np.minimum(top, bot)                 # never fold through the other face
        return np.clip(d, -limit, limit)

    return dict(inside=inside, detail=detail, origin=[0, 0, 0], half=[a, b, c_top + 0.03], edge=edge)


def bubble_mailer(seed, edge=0.004):
    """Padded envelope (240 x 330 mm) holding a paperback: thin padded rim, a plateau over the book,
    a flat sealed flap at one end, creases radiating from the book corners."""
    a, b = 0.120, 0.165
    pad = 0.003                       # half-thickness of the empty padded envelope
    book = (0.075, 0.105, 0.009)      # half-sizes of the paperback inside (m)

    def thickness(x, y):
        r = se_r(x, y, a, b, 10)
        env = pad * np.clip(1 - r ** 8, 0, 1) ** 0.3 + 0.0008
        flap = smoothstep(b - 0.035, b - 0.025, y)                   # sealed flap end: two padded layers, ~4 mm
        env = env * (1 - 0.4 * flap)
        bx = smoothstep(0, 0.012, book[0] - np.abs(x)) * smoothstep(0, 0.012, book[1] - np.abs(y + 0.01))
        return r, env + 2 * book[2] * bx, env          # top (envelope + book), bottom (flat back)

    def inside(P):
        x, y, z = P.T
        r, top, bot = thickness(x, y)
        return (r < 1) & (z < top) & (z > -bot)

    def detail(V, N):
        x, y = V[:, 0], V[:, 1]
        r, top, bot = thickness(x, y)
        h = np.where(N[:, 2] > 0, top, bot)
        f = creases(x, y, seed, 6, (0.0008, 0.0016), (0.006, 0.012), (0.05, 0.12), (a * 0.8, b * 0.8))
        # tension folds running diagonally out from each book corner
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * book[0], sy * book[1] - 0.01
                dx, dy = x - cx, y - cy
                along = (dx * sx + dy * sy) / np.sqrt(2)
                across = (dx * sy - dy * sx) / np.sqrt(2)
                f += 0.0012 * np.exp(-(across / 0.004) ** 2) * smoothstep(0, 0.01, along) * (1 - smoothstep(0.03, 0.05, along))
        d = f * np.abs(N[:, 2])
        return np.clip(d, -0.4 * h, 0.4 * h)

    return dict(inside=inside, detail=detail, origin=[0, 0, 0], half=[a, b, 0.025], edge=edge)


def poly_tube(seed, L=0.30, R=0.045, edge=0.004):
    """Rolled garment in a polybag, lying along x: round body, gathered and twisted bag ends."""
    a = L / 2

    def radius(x):
        return 0.004 + (R - 0.004) * np.clip(1 - (np.abs(x) / a) ** 5, 0, 1) ** 0.35

    def inside(P):
        x, y, z = P.T
        return (np.abs(x) < a) & (np.hypot(y, z) < radius(x))

    def detail(V, N):
        x, y, z = V.T
        phi = np.arctan2(z, y)
        ends = smoothstep(0.55 * a, 0.9 * a, np.abs(x))
        twist = 0.003 * ends * np.sin(9 * phi + 40 * np.abs(x))          # pleats where the film is twisted shut
        folds = creases(x, phi * R, seed, 8, (0.0008, 0.002), (0.004, 0.008), (0.04, 0.10), (a * 0.7, np.pi * R))
        d = twist + folds * (1 - ends)
        return np.clip(d, -0.3 * radius(x), 0.3 * radius(x))

    return dict(inside=inside, detail=detail, origin=[0, 0, 0], half=[a, R + 0.01, R + 0.01], edge=edge)


def bottle(H, R, neck_r, seed, shoulder=(0.70, 0.86), ribs=(0.25, 0.62), rib_amp=0.0012, rib_pitch=0.012,
           ellipse=1.0, edge=0.004):
    """Bottle standing on z = 0: rounded foot, ribbed grip band, cosine shoulder, neck/cap to H.
    ellipse < 1 squashes the cross-section along y (squeeze bottle)."""
    zs, zn = shoulder[0] * H, shoulder[1] * H
    fil = 0.006

    def profile(z):
        r = np.full_like(z, R)
        foot = z < fil
        r[foot] = R - fil + np.sqrt(np.clip(fil ** 2 - (fil - z[foot]) ** 2, 0, None))
        sh = (z >= zs) & (z < zn)
        r[sh] = neck_r + (R - neck_r) * 0.5 * (1 + np.cos(np.pi * (z[sh] - zs) / (zn - zs)))
        r[z >= zn] = neck_r
        top = z > H - 0.003                                     # rounded cap edge
        r[top] = neck_r - 0.003 + np.sqrt(np.clip(0.003 ** 2 - (z[top] - (H - 0.003)) ** 2, 0, None))
        return r

    def inside(P):
        x, y, z = P.T
        return (z > 0) & (z < H) & (np.hypot(x, y / ellipse) < profile(z))

    def detail(V, N):
        z = V[:, 2]
        band = smoothstep(ribs[0] * H, ribs[0] * H + 0.01, z) * (1 - smoothstep(ribs[1] * H - 0.01, ribs[1] * H, z))
        horiz = np.hypot(N[:, 0], N[:, 1])
        return -rib_amp * band * horiz * 0.5 * (1 + np.cos(2 * np.pi * z / rib_pitch))

    return dict(inside=inside, detail=detail, origin=[0, 0, 0.45 * H], half=[R + 0.01, R + 0.01, H], edge=edge)


def ball(R, seams=0.0, edge=0.004):
    """Sphere centred at z = R; optional shallow seam grooves along three great circles."""
    c = np.array([0, 0, R])

    def inside(P):
        return np.linalg.norm(P - c, axis=1) < R

    def detail(V, N):
        if not seams:
            return np.zeros(len(V))
        d = np.zeros(len(V))
        for k in range(3):
            d -= seams * np.exp(-((V - c)[:, k] / 0.004) ** 2)
        return d

    return dict(inside=inside, detail=detail, origin=c, half=[R * 1.1] * 3, edge=edge)


def slipper(seed, edge=0.0035):
    """Closed-toe foam slipper (270 mm), heel at -x: outline widening towards the toe, sole tapering
    22 -> 15 mm, a domed upper over the front with quilted grooves, tread grooves on the sole."""
    a = 0.135

    def half_width(x):
        return 0.040 + 0.010 * (x / a + 1) / 2

    def sole(x):
        return 0.022 - 0.007 * (x / a + 1) / 2

    def upper(x, y):
        bw = half_width(x)
        s = np.clip(1 - ((x - 0.045) / 0.100) ** 2, 0, 1) * np.clip(1 - (y / (0.95 * bw)) ** 2, 0, 1)
        return 0.045 * np.sqrt(s)

    def inside(P):
        x, y, z = P.T
        in2d = se_r(x, y, a, half_width(x), 2.4) < 1
        return in2d & (z > 0) & (z < sole(x) + upper(x, y))

    def detail(V, N):
        x, y, z = V.T
        nz = N[:, 2]
        # tread: transverse grooves on the bottom face
        tread = -0.0008 * (0.5 + 0.5 * np.cos(2 * np.pi * x / 0.012)) ** 3 * smoothstep(0.7, 0.9, -nz)
        # quilting on the upper: diamond grid of grooves
        on_upper = smoothstep(0.004, 0.012, upper(x, y)) * np.clip(nz, 0, 1)
        g1 = np.cos(2 * np.pi * (x + y) / 0.030)
        g2 = np.cos(2 * np.pi * (x - y) / 0.030)
        quilt = -0.0012 * on_upper * (np.clip(g1, 0.85, 1) - 0.85 + np.clip(g2, 0.85, 1) - 0.85) / 0.15
        return tread + quilt

    return dict(inside=inside, detail=detail, origin=[0.02, 0, 0.008], half=[0.16, 0.06, 0.07], edge=edge)


def sponge(seed, size=(0.110, 0.075, 0.035), edge=0.003):
    """Kitchen sponge: rounded block standing on z = 0, pitted surface."""
    a, b, c = np.array(size) / 2
    ctr = np.array([0, 0, c])
    rng = np.random.default_rng(seed)
    waves = [(rng.normal(size=3), rng.uniform(0, 2 * np.pi)) for _ in range(12)]

    def inside(P):
        x, y, z = (P - ctr).T
        return np.abs(x / a) ** 8 + np.abs(y / b) ** 8 + np.abs(z / c) ** 8 < 1

    def detail(V, N):
        f = sum(np.sin((V @ (k / np.linalg.norm(k))) * 2 * np.pi / 0.007 + ph) for k, ph in waves) / np.sqrt(len(waves))
        return -0.0006 * np.clip(f, 0, None)          # pits only

    return dict(inside=inside, detail=detail, origin=ctr, half=[a + 0.005, b + 0.005, c + 0.005], edge=edge)


# --------------------------------------------------------------------------- the suite
# key: (category, description, shape spec, mass kg, young Pa, poisson, damping s, friction, dof, rgba)
# Masses, stiffness and friction are estimates for a plausible real item, not measurements.
SUITE = {
    "polybag_small": ("package", "T-shirt in a polybag, 220 x 160 x 40 mm",
                      pillow_package(0.22, 0.16, 0.040, seed=10, edge=0.004),
                      0.20, 2.0e4, 0.25, 0.002, 0.4, "quadratic", "0.86 0.88 0.92 1"),
    "polybag_medium": ("package", "Hoodie in a polybag, 330 x 250 x 60 mm",
                       pillow_package(0.33, 0.25, 0.060, seed=20),
                       0.60, 2.0e4, 0.25, 0.002, 0.4, "quadratic", "0.80 0.84 0.90 1"),
    "polybag_large": ("package", "Jacket in a polybag, 450 x 350 x 90 mm",
                      pillow_package(0.45, 0.35, 0.090, seed=30, edge=0.006, gather_wl=0.035),
                      1.10, 1.5e4, 0.25, 0.002, 0.4, "quadratic", "0.75 0.80 0.88 1"),
    "polybag_lumpy": ("package", "Mixed small items in a polybag, 300 x 210 x 70 mm, uneven top",
                      pillow_package(0.30, 0.21, 0.050, seed=40, crease_n=14,
                                     lumps=[((-0.45, 0.2), 0.016, 0.045), ((0.35, -0.25), 0.012, 0.04),
                                            ((0.1, 0.45), 0.009, 0.03)]),
                      0.50, 4.0e4, 0.25, 0.002, 0.4, "quadratic", "0.70 0.75 0.70 1"),
    "bubble_mailer": ("package", "Padded envelope with a paperback inside, 240 x 330 x 24 mm",
                      bubble_mailer(seed=50),
                      0.35, 2.0e5, 0.30, 0.002, 0.5, "quadratic", "0.93 0.82 0.45 1"),
    "poly_tube": ("package", "Rolled garment in a twisted polybag, 300 mm long, 90 mm diameter",
                  poly_tube(seed=60),
                  0.30, 2.5e4, 0.25, 0.002, 0.4, "quadratic", "0.85 0.75 0.80 1"),
    "rice_bag": ("package", "1 kg bag of rice, 220 x 140 x 65 mm, crinkled film",
                 pillow_package(0.22, 0.14, 0.065, seed=70, n=6, p=2.5, q=0.35, crease_n=24,
                                crease_amp=(0.0008, 0.0016), gather_amp=0.0015, gather_wl=0.02, edge=0.004),
                 1.00, 8.0e3, 0.20, 0.004, 0.5, "quadratic", "0.95 0.93 0.85 1"),
    "water_bottle_500ml": ("bottle", "500 ml PET water bottle, 65 mm x 205 mm, ribbed grip",
                           bottle(0.205, 0.0325, 0.0135, seed=80),
                           0.52, 1.0e5, 0.40, 0.002, 0.3, "trilinear", "0.55 0.75 0.95 0.75"),
    "water_bottle_1l": ("bottle", "1 L PET water bottle, 80 mm x 270 mm, ribbed grip",
                        bottle(0.270, 0.040, 0.0140, seed=90, shoulder=(0.72, 0.88)),
                        1.03, 1.0e5, 0.40, 0.002, 0.3, "trilinear", "0.50 0.70 0.95 0.75"),
    "squeeze_bottle": ("bottle", "Shampoo bottle, oval 65 x 42 mm, 190 mm tall",
                       bottle(0.190, 0.0325, 0.012, seed=100, shoulder=(0.80, 0.90), ribs=(0, 0),
                              rib_amp=0.0, ellipse=0.65),
                       0.40, 5.0e4, 0.40, 0.002, 0.35, "trilinear", "0.95 0.60 0.70 1"),
    "foam_ball": ("ball", "Foam stress ball, 70 mm", ball(0.035),
                  0.025, 1.5e4, 0.15, 0.002, 0.8, "trilinear", "0.95 0.45 0.20 1"),
    "rubber_ball": ("ball", "Rubber play ball, 65 mm", ball(0.0325, seams=0.0006),
                    0.065, 5.0e5, 0.45, 0.002, 0.9, "trilinear", "0.85 0.15 0.15 1"),
    "soft_play_ball": ("ball", "Large soft play ball, 180 mm, panel seams", ball(0.090, seams=0.0015, edge=0.007),
                       0.12, 8.0e3, 0.20, 0.003, 0.7, "trilinear", "0.30 0.65 0.95 1"),
    "slipper": ("other", "Closed-toe foam slipper, 270 mm, quilted upper", slipper(seed=110),
                0.15, 5.0e4, 0.25, 0.002, 0.6, "quadratic", "0.55 0.45 0.65 1"),
    "sponge": ("other", "Kitchen sponge, 110 x 75 x 35 mm", sponge(seed=120),
               0.015, 1.2e4, 0.15, 0.002, 0.8, "trilinear", "0.98 0.85 0.25 1"),
}

FLEXCOMP = """<flexcomp name="{name}" type="mesh" file="{file}" dim="3" dof="{dof}" origin="{origin}"
              pos="{pos}" mass="{mass}" radius="0.001" rgba="{rgba}">
      <elasticity young="{young}" poisson="{poisson}" damping="{damping}"/>
      <contact selfcollide="none" friction="{friction}"/>
    </flexcomp>"""

GALLERY_ASSET = """<mesh name="{name}" file="{file}"/>"""
GALLERY = """<geom name="{name}" type="mesh" mesh="{name}" pos="{pos}" rgba="{rgba}" contype="0" conaffinity="0"/>"""

SCENE = """<mujoco model="{model}">
  <!-- integrator="discrete": MuJoCo 3.16 refuses flex elasticity under implicit/implicitfast,
       and Euler blows up for small, stiff or light soft objects. -->
  <option timestep="0.001" integrator="discrete"/>
  <visual>
    <global azimuth="{azimuth}" elevation="-30" offwidth="1920" offheight="1080"/>
    <headlight ambient="0.25 0.25 0.25" diffuse="0.3 0.3 0.3" specular="0.05 0.05 0.05"/>
    <quality shadowsize="8192"/>
    <rgba bv="0 0 0 0" bvactive="0 0 0 0"/>
  </visual>
  <statistic center="{center}" extent="{extent}"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".25 .26 .28" rgb2=".32 .33 .35" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="{texrep} {texrep}" reflectance="0.05"/>
    <texture type="skybox" builtin="gradient" rgb1="0.45 0.55 0.65" rgb2="0.1 0.1 0.12" width="512" height="512"/>
    {assets}
  </asset>
  <worldbody>
    <light pos="0.5 -0.8 2" dir="-0.25 0.4 -1" directional="true" diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15"/>
    <light pos="-1 1 2" dir="1 -1 -2" diffuse="0.2 0.2 0.2" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" size="{floor} {floor} 0.01" material="grid"/>
    {bodies}
  </worldbody>
</mujoco>
"""


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def write_obj(path, V, T):
    with open(path, "w") as f:
        f.write("# generated by src/make_soft_objects.py (units: m)\n")
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in T + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")


COARSE = 2.0     # the "_coarse" files use mesh edges this many times longer (about 4x fewer vertices)


def export(name, spec, params, suffix, edge_scale):
    """Build one resolution of one object and write mesh{suffix}.obj, object{suffix}.xml, view{suffix}.xml."""
    V, T, O = build_mesh(spec, edge_scale)

    # mesh frame: footprint centred on x = y = 0, lowest point on z = 0 (rests on a surface at pos z)
    shift = -np.array([(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].min()])
    V, O = V + shift, O + shift

    # every tetrahedron (origin + one surface triangle) must have positive volume
    vol = np.einsum("ij,ij->i", V[T[:, 0]] - O, np.cross(V[T[:, 1]] - O, V[T[:, 2]] - O)) / 6
    if vol.min() <= 0:
        raise RuntimeError(f"{name}{suffix}: {np.sum(vol <= 0)} inverted tetrahedra")

    folder = os.path.join(OUT_DIR, name)
    os.makedirs(folder, exist_ok=True)
    mesh = f"mesh{suffix}.obj"
    write_obj(os.path.join(folder, mesh), V, T)
    flex = dict(params, origin=fmt(O))
    size = V.max(0) - V.min(0)
    with open(os.path.join(folder, f"object{suffix}.xml"), "w") as f:
        f.write(f'<mujoco model="{name}{suffix}">\n  <worldbody>\n    '
                + FLEXCOMP.format(name=name, file=mesh, pos="0 0 0", **flex)
                + "\n  </worldbody>\n</mujoco>\n")
    with open(os.path.join(folder, f"view{suffix}.xml"), "w") as f:
        f.write(SCENE.format(model=f"{name}{suffix} (viewer)", azimuth=135, center=fmt([0, 0, size[2] / 2]),
                             extent=max(0.3, 1.5 * size.max()), texrep=10, floor=1, assets="",
                             bodies=FLEXCOMP.format(name=name, file=mesh, pos="0 0 0.03", **flex)))
    return dict(size=size, verts=len(V), tris=len(T), origin=O, flex=flex, mesh=mesh)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CATALOG_PATH) as f:
        catalog = json.load(f)
    old_poses = {k: v["start_pose"] for k, v in catalog.items() if "start_pose" in v}   # hand-chosen, keep them
    catalog = {k: v for k, v in catalog.items() if v["kind"] != "soft"}   # keep rigid; soft rewritten below
    show, show_assets = [], []
    cols = 5
    for i, (name, (cat, desc, spec, mass, young, nu, damp, mu, dof, rgba)) in enumerate(SUITE.items()):
        params = dict(mass=mass, young=f"{young:g}", poisson=nu, damping=damp, friction=mu, dof=dof, rgba=rgba)
        fine = export(name, spec, params, "", 1.0)
        coarse = export(name, spec, params, "_coarse", COARSE)

        # showcase = static gallery of the fine meshes as plain (non-colliding) mesh geoms.
        # Simulating all 15 soft bodies at once runs at < 0.1x real time; use each object's
        # view.xml to see it deform.
        gx, gy = i % cols, i // cols
        show_assets.append(GALLERY_ASSET.format(name=name, file=f"{name}/{fine['mesh']}"))
        show.append(GALLERY.format(name=name, rgba=rgba,
                                   pos=fmt([(gx - (cols - 1) / 2) * 0.6, (1 - gy) * 0.6, 0])))

        size = fine["size"]
        catalog[name] = dict(kind="soft", category=cat, description=desc, mass_kg=mass, young_pa=young, poisson=nu,
                             damping_s=damp, friction=mu, dof=dof,
                             size_mm=[round(v * 1000, 1) for v in size],
                             vertices=fine["verts"], vertices_coarse=coarse["verts"])
        if name in old_poses:
            catalog[name]["start_pose"] = old_poses[name]
        print(f"{name:20s} {cat:8s} {size[0]*1000:5.0f} x {size[1]*1000:4.0f} x {size[2]*1000:4.0f} mm  "
              f"{mass:5.3f} kg  E={young:7.1e} Pa  {dof:9s} {fine['verts']:6d} / {coarse['verts']:5d} verts")

    with open(os.path.join(OUT_DIR, "showcase.xml"), "w") as f:
        f.write(SCENE.format(model="soft object suite", azimuth=90, center="0 0 0.05", extent=2.2,
                             texrep=40, floor=3, assets="\n    ".join(show_assets),
                             bodies="\n    ".join(show)))
    with open(CATALOG_PATH, "w") as f:
        json.dump(catalog, f, indent=2)
        f.write("\n")
    print(f"\nwrote {len(SUITE)} objects to {OUT_DIR}/ (+ showcase.xml) and their entries to {CATALOG_PATH}")


if __name__ == "__main__":
    main()
