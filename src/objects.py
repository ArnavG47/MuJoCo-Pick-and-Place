"""Object library: one catalog, assets/objects/catalog.json, for every object.

Each entry has a "kind":
  "rigid"  a model.xml in assets/objects/<folder> (folder, mass_kg): one body named "model" with
           collision geoms and no joint or mass set; we add both here. Two sources:
           - the 50 mm test cube (folder "cube"), one box geom;
           - pre-converted Google Scanned Objects (folders "scanned/..."), from
             github.com/kevinzakka/mujoco_scanned_objects (see assets/licenses/PROVENANCE.md),
             each with a visual mesh (group 2, no collisions) and 32 V-HACD collision hulls (group 3).
  "soft"   a MuJoCo flexcomp in assets/objects/soft/<key>, made by src/make_soft_objects.py, which
           also writes these entries (size_mm, mass_kg, stiffness, friction, dof, ...).
Masses are rough estimates of the real products (not measured, not from the dataset).
"""
import json
import os
from functools import lru_cache

import mujoco
import numpy as np

CATALOG_PATH = "assets/objects/catalog.json"   # keep in sync with src/make_soft_objects.py
OBJ_DIR   = "assets/objects"   # rigid "folder" paths are relative to this
TABLE_TOP = 0.40     # m, top face of table_top in models/table.xml
DROP_GAP  = 0.001    # m, start 1 mm above the table; settles during SETTLE_OBJECT
OBJ_PREFIX = "obj_"
OBJ_BODY  = OBJ_PREFIX + "model"   # body name after attach

with open(CATALOG_PATH) as f:
    CATALOG = json.load(f)   # key -> dict(kind, mass_kg, ...), in file order (rigid, then soft)


def _load_spec(key: str) -> mujoco.MjSpec:
    """Object spec with absolute asset paths, a freejoint, and its nominal mass (rigid objects)."""
    folder, mass = CATALOG[key]["folder"], CATALOG[key]["mass_kg"]
    path = os.path.abspath(os.path.join(OBJ_DIR, folder))
    spec = mujoco.MjSpec.from_file(os.path.join(path, "model.xml"))

    # Absolute file paths, so the meshes still resolve after attach into the table scene.
    for mesh in spec.meshes:
        mesh.file = os.path.join(path, mesh.file)
    for tex in spec.textures:
        tex.file = os.path.join(path, tex.file)

    # Mass: only the collision hulls carry mass. Scale their density so the total = nominal mass.
    body = spec.body("model")
    visual = [g for g in body.geoms if g.contype == 0]
    hulls  = [g for g in body.geoms if g.contype != 0]
    for g in visual:
        g.density = 0
    m_default = spec.copy().compile().body("model").mass[0]   # mass at default density 1000 kg/m^3
    for g in hulls:
        g.density = 1000 * mass / m_default

    body.add_freejoint()
    return spec


def hull_box(key: str):
    """Axis-aligned box (lo, hi corners, m) around a rigid object's collision geoms, in its own frame."""
    model = _load_spec(key).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pts = []
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        else:   # a primitive (e.g. the cube's box): the 8 corners of its bounding box, geom frame
            centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            v = centre + signs * half
        pts.append(v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    pts = np.vstack(pts)
    return pts.min(0), pts.max(0)


@lru_cache(maxsize=None)
def object_info(key: str, long_axis_x: bool) -> dict:
    """Placement and size of any catalog object on the table, in world frame (m, kg).

    long_axis_x=False: rotate so the narrow side faces the fingers (they close along world x).
    long_axis_x=True:  rotate so the long side runs along x (the two cups are spaced along x).
    Size: rigid objects from their collision geoms, soft objects from size_mm.
    Extra fields: body (the body to track) + pos + quat (rigid), flex + pos + yaw (soft).
    A soft object has no single body: its mesh is centred on x = y = 0 with its lowest point at
    z = 0, and trial_runner applies yaw by moving the flex nodes (the flexcomp is pasted unrotated).
    """
    entry = CATALOG[key]
    if entry["kind"] == "rigid":
        lo, hi = hull_box(key)
        size = hi - lo
    else:
        size = [v / 1000 for v in entry["size_mm"]]   # mm -> m

    # Yaw 90 deg about z if the wanted axis is currently along y.
    turn = (size[0] > size[1]) != long_axis_x
    yaw = np.pi / 2 if turn else 0.0
    width_x, width_y = (size[1], size[0]) if turn else (size[0], size[1])

    info = dict(
        key=key,
        kind=entry["kind"],
        height=size[2],
        top_z=TABLE_TOP + size[2],     # world z of the object's highest point once resting
        width_x=width_x,               # along the finger closing / cup spacing axis
        width_y=width_y,
        mass=entry["mass_kg"],
    )
    if entry["kind"] == "soft":
        info.update(flex=key, pos=[0.0, 0.0, TABLE_TOP + DROP_GAP], yaw=yaw)   # flexcomp name = key
    else:
        c = (lo + hi) / 2
        c_rot = np.array([-c[1], c[0]]) if turn else c[:2]   # box centre after the yaw
        info.update(body=OBJ_BODY,
                    pos=[-c_rot[0], -c_rot[1], TABLE_TOP + DROP_GAP - lo[2]],   # box centre lands on x=y=0
                    quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    return info


def add_object(scene: mujoco.MjSpec, key: str, long_axis_x: bool) -> dict:
    """Put rigid object `key` on the table in `scene`. Returns object_info."""
    info = object_info(key, long_axis_x)
    frame = scene.worldbody.add_frame(pos=info["pos"], quat=info["quat"])
    scene.attach(_load_spec(key), prefix=OBJ_PREFIX, frame=frame)
    return info
