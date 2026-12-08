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

Optional, any kind: "start_pose" = how the object starts for one tool, e.g.
    "start_pose": {"suction": {"tilt_deg": [90, 0], "why": "lie on its side: ..."}}
tilt_deg turns the object about world x, then world y (degrees) before it is put on the table
(see tilt_matrix). A tool with no entry gets the object standing as built, as before.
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
SOFT_DIR  = "assets/objects/soft"   # soft object folders; mesh_coarse.obj is the simulated mesh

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


def tilt_matrix(tilt_deg) -> np.ndarray:
    """3x3 rotation of a start pose: tilt_deg[0] degrees about world x, then tilt_deg[1] degrees
    about world y. [90, 0] lays a standing object on its side (its height ends up along y)."""
    ax = np.radians(tilt_deg[0])
    ay = np.radians(tilt_deg[1])
    rot_x = np.array([[1, 0, 0],
                      [0, np.cos(ax), -np.sin(ax)],
                      [0, np.sin(ax), np.cos(ax)]])
    rot_y = np.array([[np.cos(ay), 0, np.sin(ay)],
                      [0, 1, 0],
                      [-np.sin(ay), 0, np.cos(ay)]])
    return rot_y @ rot_x


def start_pose(key: str, tool: str | None):
    """Object `key`'s start pose for `tool` ("finger" / "suction") from the catalog, or None."""
    if tool is None:
        return None
    return CATALOG[key].get("start_pose", {}).get(tool)


def soft_mesh_verts(key: str) -> np.ndarray:
    """(n, 3) vertices (m) of soft object `key`'s simulated mesh (mesh_coarse.obj), as built."""
    verts = []
    with open(os.path.join(SOFT_DIR, key, "mesh_coarse.obj")) as f:
        for line in f:
            if line.startswith("v "):                      # "v x y z" = one vertex
                verts.append([float(v) for v in line.split()[1:4]])
    return np.array(verts)


def hull_box(key: str, rot=None):
    """Axis-aligned box (lo, hi corners, m) around a rigid object's collision geoms, in its own frame.
    rot: optional 3x3 start-pose rotation (tilt_matrix); then the box is of the turned object."""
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
    if rot is not None:
        pts = pts @ rot.T                   # turn every point by the start pose
    return pts.min(0), pts.max(0)


@lru_cache(maxsize=None)
def object_info(key: str, long_axis_x: bool, tool: str | None = None) -> dict:
    """Placement and size of any catalog object on the table, in world frame (m, kg).

    long_axis_x=False: rotate so the narrow side faces the fingers (they close along world x).
    long_axis_x=True:  rotate so the long side runs along x (the two cups are spaced along x).
    Size: rigid objects from their collision geoms, soft objects from size_mm.
    Extra fields: body (the body to track) + pos + quat (rigid), flex + pos + yaw (soft).
    A soft object has no single body: its mesh is centred on x = y = 0 with its lowest point at
    z = 0, and trial_runner applies yaw by moving the flex nodes (the flexcomp is pasted unrotated).
    tool: "finger" / "suction", to look up the object's start pose for that tool (None = no pose).
    With a start pose the sizes are those of the turned object, and info gets "tilt_deg".
    """
    entry = CATALOG[key]
    pose = start_pose(key, tool)
    rot = None
    if pose is not None:
        rot = tilt_matrix(pose["tilt_deg"])
    if entry["kind"] == "rigid":
        lo, hi = hull_box(key, rot)
        size = hi - lo
    elif rot is None:
        size = [v / 1000 for v in entry["size_mm"]]   # mm -> m
    else:
        turned = soft_mesh_verts(key) @ rot.T          # m, mesh vertices in the start pose
        size = turned.max(0) - turned.min(0)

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
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if rot is not None:                                  # start pose first, then the yaw
            tilt_quat = np.zeros(4)
            mujoco.mju_mat2Quat(tilt_quat, rot.flatten())
            both = np.zeros(4)
            mujoco.mju_mulQuat(both, np.array(quat), tilt_quat)
            quat = list(both)
        info.update(body=OBJ_BODY,
                    pos=[-c_rot[0], -c_rot[1], TABLE_TOP + DROP_GAP - lo[2]],   # box centre lands on x=y=0
                    quat=quat)
    if pose is not None:
        info["tilt_deg"] = pose["tilt_deg"]      # trial_runner turns a soft object's nodes by this
    return info


def add_object(scene: mujoco.MjSpec, key: str, long_axis_x: bool, tool: str | None = None) -> dict:
    """Put rigid object `key` on the table in `scene`, in its start pose for `tool`. Returns object_info."""
    info = object_info(key, long_axis_x, tool)
    frame = scene.worldbody.add_frame(pos=info["pos"], quat=info["quat"])
    scene.attach(_load_spec(key), prefix=OBJ_PREFIX, frame=frame)
    return info
