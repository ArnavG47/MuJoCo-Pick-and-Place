import contextlib
import time
import mujoco
import mujoco.viewer
import numpy as np
import math
import imageio.v3 as iio
from numpy.typing import NDArray
from build_models import build_finger_scene, build_suction_scene, GRASP_Z, SUCTION_GRASP_Z, SUCTION_DEFAULTS, CLOSED_TIP_Z
from objects import object_info, tilt_matrix, TABLE_TOP, DROP_GAP
from suction import VacuumCups, RigidTarget
from flex_contact import FlexTarget
import sys

START = np.array([0.0, 0.0, 0.7])
START_CLEARANCE = 0.03         # m, gap between the object's top and the tool's lowest point when a tall
                               #    object forces the tool to start higher (see clear_start)

LIFT_HEIGHT = 0.135            # m, commanded lift
LIFT_FRAC   = 0.95             # clear by ≥ 95% of commanded lift
SLIP_MAX    = 0.010            # m, Guide 11.3
ROT_MAX     = np.radians(15)   # rad, Guide 11.3
PLACE_TOL   = 0.010            # m, tolerance for final object position
TRANSPORT   = {"LIFT", "TRANSLATE", "HOLD_AT_TARGET", "LOWER"}

def make_phases(grasp, start):
    """grasp: grasp-site position (m) when grasping. start: grasp-site position (m) to hold during
    SETTLE_OBJECT (START, or higher for tall objects, see clear_start)."""
    up_pre  = np.array([0, 0, 0.085])
    up_lift = np.array([0, 0, LIFT_HEIGHT])
    over    = np.array([0.3, 0, 0])
    PREGRASP     = grasp + up_pre # 85 mm above grasp
    LIFTED       = grasp + up_lift # lift 135 mm
    ABOVE_TARGET = LIFTED + over
    AT_TARGET    = grasp + over 
    RETRACTED    = grasp+up_pre + over 

    # (name, duration_s, end_position)
    return [ 
        ("SETTLE_OBJECT",    0.5,  start),
        ("MOVE_TO_PREGRASP", 0.5,  PREGRASP),
        ("APPROACH",         1.0,  grasp),         # 100 mm at 100 mm/s
        ("ENGAGE",           0.25, grasp),
        ("HOLD_CONTACT",     0.25, grasp),
        ("LIFT",             1.0,  LIFTED),
        ("TRANSLATE",        1.0,  ABOVE_TARGET),
        ("HOLD_AT_TARGET",   1.0,  ABOVE_TARGET),
        ("LOWER",            1.0,  AT_TARGET),
        ("RELEASE",          0.25, AT_TARGET),
        ("RETRACT",          0.5,  RETRACTED),
    ]   # same 11 rows as now

##HELPER FUNCTIONS
def step_to_time(step, dt): return step * dt

def rotation_angle(R0: np.array, R: np.array):
    """Angle (rad) of the rotation that takes R0 to R. Both 3x3 numpy arrays."""
    R_rel = np.transpose(R0) @ R
    cos_a = np.clip((np.trace(R_rel) - 1)/2, -1, 1)
    return np.arccos(cos_a)

def classify(lift, max_slip, max_rot, final_pos, target_pos, z0, drop_code):
    """Return None if the trial passed, else the first failure code (in time order)."""
    fails = []
    if lift == 0: fails.append("NO_LIFT")
    if lift < LIFT_HEIGHT*LIFT_FRAC: fails.append("INSUFFICIENT_LIFT")
    if max_slip > SLIP_MAX: fails.append(drop_code)
    if max_rot > ROT_MAX: fails.append("EXCESS_ROTATION")
    # xy on the target, and back down at pick height (not stuck to the tool)
    if np.linalg.norm(final_pos[:2] - target_pos[:2]) > PLACE_TOL or abs(final_pos[2] - z0) > PLACE_TOL:
        fails.append("FAILED_RELEASE")
    primary = fails[0] if fails else None
    return primary, fails


TOOLS = {
    "finger":  dict(build=build_finger_scene,
                    long_axis_x=False,   # objects.object_info: narrow side faces the fingers
                    grasp_z=GRASP_Z,
                    tip_z=CLOSED_TIP_Z,  # m, flange to the tool's lowest point (closed finger tips)
                    engage={"g_driving_actuator": 0.8}, #actuator name and ctrl value
                    release={"g_driving_actuator": 0.0},
                    drop_code="SLIP_OR_DROP"),
    "suction": dict(build=lambda obj: build_suction_scene(obj, **SUCTION_DEFAULTS),
                    long_axis_x=True,    # long side along the cup spacing
                    grasp_z= SUCTION_GRASP_Z,
                    tip_z=SUCTION_GRASP_Z,   # m, flange to the tool's lowest point (the cup lips)
                    engage={"s_left_vacuum": 1, "s_right_vacuum": 1},
                    release={"s_left_vacuum": 0, "s_right_vacuum": 0},
                    drop_code="CUP_LOSS_OR_DROP")
}

SUCTION_MODELS = ("adhesion", "vacuum")
# (cup body, lip site, valve actuator) for each EPick cup, names after the "s_" attach prefix
VACUUM_CUPS = [("s_left_cup", "s_left_cup_site", "s_left_vacuum"),
               ("s_right_cup", "s_right_cup_site", "s_right_vacuum")]

# --- Randomisation (NEXT_STEPS item 1) ---
PERTURB = dict(
    xy = 0.003,           # m, max offset in x and in y (uniform ±). Plan: 3 mm
    yaw= 25*math.pi/180,      # rad, max extra turn about z (uniform ±). Plan: 10 deg
    mass=(0.8, 1.2),  # multiplier range (low, high). Plan: 0.8–1.2
    fric=(0.5, 1.0),  # multiplier range. Plan: 0.7–1.0
)

def perturb(model: mujoco.MjModel, data: mujoco.MjData, info: dict,
            rng: np.random.Generator) -> dict:
    """Randomise one trial in place. Call after MjData(), before mj_forward().
    Returns the values used, so they can go in the CSV."""
    bid = model.body(info["body"]).id

    # TODO 1: start index of the object's freejoint in data.qpos
    qadr = model.jnt_qposadr[model.body_jntadr[bid]]  # index of the first of 7 qpos values for the freejoint

    # TODO 2: draw dx, dy, dyaw with rng.uniform(low, high)
    dx = rng.uniform(-PERTURB["xy"], PERTURB["xy"]) 
    dy = rng.uniform(-PERTURB["xy"], PERTURB["xy"])
    dyaw = rng.uniform(-PERTURB["yaw"], PERTURB["yaw"])

    # TODO 3: shift x and y (z stays: the object must still sit on the table)
    data.qpos[qadr + 0] += dx
    data.qpos[qadr + 1] += dy
    # TODO 4: turn about world z
    #   - build q_yaw as a numpy array of 4
    #   - copy the old quat out first (np.array(...) or .copy())
    qyaw = np.array([np.cos(dyaw/2), 0, 0, np.sin(dyaw/2)])   # (w, x, y, z)
    qold = data.qpos[qadr+3:qadr+7].copy()   # (w, x, y, z)
    #   - mujoco.mju_mulQuat(<where to write>, q_yaw, old)
    mujoco.mju_mulQuat(data.qpos[qadr+3:qadr+7], qyaw, qold)
    # Start pose (lying down): the body origin can sit far from the object's middle (candy box: 77 mm),
    # so the turn above would also swing the middle sideways. Turn about the middle instead, like
    # an upright object (whose origin is within 1.5 mm of its middle). The middle is at (dx, dy).
    if "tilt_deg" in info:
        rx = data.qpos[qadr + 0] - dx                      # m, origin relative to the middle
        ry = data.qpos[qadr + 1] - dy
        data.qpos[qadr + 0] = dx + np.cos(dyaw) * rx - np.sin(dyaw) * ry
        data.qpos[qadr + 1] = dy + np.sin(dyaw) * rx + np.cos(dyaw) * ry

    # TODO 5: draw k_mass; scale model.body_mass[bid] and model.body_inertia[bid]
    k_mass = rng.uniform(PERTURB["mass"][0], PERTURB["mass"][1])
    model.body_mass[bid] *= k_mass
    model.body_inertia[bid] *= k_mass

    # TODO 6: draw k_fric; scale the SLIDING friction (column 0) of EVERY geom
    k_fric = rng.uniform(PERTURB["fric"][0], PERTURB["fric"][1])
    model.geom_friction[:, 0] *= k_fric

    return dict(dx=dx, dy=dy, dyaw=dyaw, k_mass=k_mass, k_fric=k_fric)

# --- Soft objects (flexcomp) ---
# A soft object has no freejoint. It is moved by a small grid of node bodies (8 or 27), each with
# 3 slide joints along world x, y, z. The qpos of a slide joint = how far that node has slid (m)
# from where it was built. Shifting / turning every node moves the whole object; the elastic
# forces only care about the shape, so a rigid turn of all nodes adds no stress.

def soft_node_bodies(model: mujoco.MjModel, flex_id: int) -> NDArray:
    """Body ids of the flex's node bodies."""
    first = model.flex_nodeadr[flex_id]
    count = model.flex_nodenum[flex_id]
    return model.flex_nodebodyid[first:first + count]


def soft_verts(model: mujoco.MjModel, data: mujoco.MjData, flex_id: int) -> NDArray:
    """(n, 3) world positions (m) of the flex's mesh vertices. Updated by mj_step / mj_forward."""
    first = model.flex_vertadr[flex_id]
    count = model.flex_vertnum[flex_id]
    return data.flexvert_xpos[first:first + count]


def move_soft_object(model: mujoco.MjModel, data: mujoco.MjData, flex_id: int,
                     yaw: float, dx: float, dy: float):
    """Turn a soft object by yaw (rad) about the world z axis through x = y = 0, then shift it
    by dx, dy (m). Works by changing the nodes' slide-joint qpos. Call before mj_forward."""
    mujoco.mj_kinematics(model, data)      # node positions for the current qpos -> data.xpos
    c, s = np.cos(yaw), np.sin(yaw)
    for b in soft_node_bodies(model, flex_id):
        x, y = data.xpos[b][0], data.xpos[b][1]
        new_x = c * x - s * y + dx
        new_y = s * x + c * y + dy
        j = model.body_jntadr[b]           # first of the node's 3 slide joints (x, then y, then z)
        data.qpos[model.jnt_qposadr[j]] += new_x - x
        data.qpos[model.jnt_qposadr[j + 1]] += new_y - y


def tilt_soft_object(model: mujoco.MjModel, data: mujoco.MjData, flex_id: int, rot: NDArray):
    """Put a soft object in its start pose: turn it by the 3x3 rotation `rot` (objects.tilt_matrix)
    about the middle of its box, then move it so it sits like before: lowest vertex DROP_GAP above
    the table and box centred on x = y = 0. Works by changing the nodes' slide-joint qpos, like
    move_soft_object. The vertices follow the nodes exactly, because every vertex is a fixed
    weighted average of the nodes (weights add up to 1), so turning the nodes turns the mesh.
    Call before move_soft_object and before mj_forward."""
    mujoco.mj_forward(model, data)                         # node and vertex positions for the current qpos
    verts = soft_verts(model, data, flex_id)               # (n, 3) m, world
    middle = (verts.min(axis=0) + verts.max(axis=0)) / 2   # m, centre of the object's box
    turned = (verts - middle) @ rot.T                      # vertices turned about that centre
    shift = np.array([-(turned[:, 0].min() + turned[:, 0].max()) / 2,    # box centre to x = 0
                      -(turned[:, 1].min() + turned[:, 1].max()) / 2,    # box centre to y = 0
                      TABLE_TOP + DROP_GAP - turned[:, 2].min()])        # lowest vertex just above the table
    for b in soft_node_bodies(model, flex_id):
        old = data.xpos[b].copy()                          # m, node position now
        new = rot @ (old - middle) + shift                 # m, node position in the start pose
        j = model.body_jntadr[b]                           # first of the node's 3 slide joints (x, y, z)
        for k in range(3):
            data.qpos[model.jnt_qposadr[j + k]] += new[k] - old[k]


def perturb_soft(model: mujoco.MjModel, data: mujoco.MjData, flex_id: int,
                 rng: np.random.Generator) -> dict:
    """perturb() for a soft object: same PERTURB ranges, same draw order (so a seed gives both
    tools the same values), but moves the flex nodes instead of a freejoint."""
    dx = rng.uniform(-PERTURB["xy"], PERTURB["xy"])
    dy = rng.uniform(-PERTURB["xy"], PERTURB["xy"])
    dyaw = rng.uniform(-PERTURB["yaw"], PERTURB["yaw"])
    move_soft_object(model, data, flex_id, dyaw, dx, dy)

    # mass: scale every node body (the object's mass is spread over its nodes)
    k_mass = rng.uniform(PERTURB["mass"][0], PERTURB["mass"][1])
    nodes = soft_node_bodies(model, flex_id)
    model.body_mass[nodes] *= k_mass
    model.body_inertia[nodes] *= k_mass

    # friction: every geom (tool, table) and the flex itself (flex friction is stored separately)
    k_fric = rng.uniform(PERTURB["fric"][0], PERTURB["fric"][1])
    model.geom_friction[:, 0] *= k_fric
    model.flex_friction[flex_id, 0] *= k_fric

    return dict(dx=dx, dy=dy, dyaw=dyaw, k_mass=k_mass, k_fric=k_fric)


# --- Soft objects: pass/fail from sensors a real cell has ---
# Wrist F/T sensor -> payload; vacuum sensor (suction) or finger encoder (fingers) -> tool status;
# a camera tracking a sticker -> slip. Only placement uses the flex vertices directly.
CARRY = ("TRANSLATE", "HOLD_AT_TARGET")   # object hangs free here; payload min/max and sticker slip are measured over these
FT_TAU = 0.05            # s, low-pass time constant on the wrist force (a real F/T sensor filters its output too)
SOFT_LIFT_FRAC = 0.95    # LIFT: payload at the end of LIFT must be >= 95% of the randomised weight (user rule)
SOFT_DROP_FRAC = 0.7     # DROP: filtered payload must stay >= 70% of the weight in CARRY (good holds 0.97-0.98, drops <= 0.39; seeds 100-102)
VAC_MIN_KPA = 20.0       # kPa, DROP (suction): every cup keeps >= 20 kPa through transport (sealed cups sit at 60, lost seals fall to 0)
FINGER_CLOSED_GAP = 0.003  # m, DROP (fingers): pad gap below 3 mm = fingers closed on nothing (fully closed reads 0.2 mm)
CRUSH_FRAC = 0.45        # CRUSHED (fingers): pad gap at grasp < 45% of catalog width (good grasps 0.51-0.87, sponge pinch 0.38)
FINGER_OPEN_GAP = 0.084  # m, pad gap with the fingers fully open; wider objects cannot be squeezed across, only pinched
PAYLOAD_SKIP = 0.2       # s, payload min/max start this long after TRANSLATE begins: the stop at the end of LIFT
                         #    makes the held object's own inertia dip the reading (sponge: to 64-72% of weight)
SOFT_SLIP_MAX = 0.010    # m, SLIP: camera sees the sticker move > 10 mm vs the tool (good holds 3.3-6.9 mm incl. noise, slips >= 22)
CAM_HZ = 30              # Hz, camera frame rate
CAM_NOISE = 0.001        # m, std dev of the camera's 3D sticker position, per axis
CAM_POS = np.array([-0.25, -0.45, 0.75])   # m, fixed world camera, on the -x, -y side so it faces the stickers
CAM_GROUPS = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)   # geom groups the camera sees (the visible ones, 0-2)
STICKER_GAP = 0.010      # m, the sticker sits 10 mm outside the cup lip / pad edge (rule: 5-15 mm)
PAD_HALF_W = 0.0135      # m, half width (along y) of a 2F-85 finger tip pad, from its mesh bounding box
CUP_X = SUCTION_DEFAULTS["spacing"] / 2   # m, each cup's x offset from the grasp site
CUP_R = SUCTION_DEFAULTS["cup_r"]         # m, cup lip radius


def tool_body_ids(model: mujoco.MjModel) -> set:
    """Ids of the tool's bodies: the body holding the wrist F/T site "ft" and everything below it."""
    ft_body = model.site_bodyid[model.site("ft").id]
    ids = set()
    for b in range(model.nbody):
        a = b
        while a != 0:                       # walk up the tree until the world body
            if a == ft_body:
                ids.add(b)
                break
            a = model.body_parentid[a]
    return ids


def tracked_point(body, middle_local):
    """World position (m) the rigid checks (lift, slip, place) follow: the body origin, or, for an
    object with a start pose, its middle. middle_local: the middle in the body frame (m), or None.
    A lying object's origin can sit 50-80 mm from its middle, where the cups hold it, so a small
    turn of the object would show up as a big slip or placement error at the origin."""
    if middle_local is None:
        return body.xpos
    return body.xpos + body.xmat.reshape(3, 3) @ middle_local


def clear_start(model: mujoco.MjModel, data: mujoco.MjData, tool: dict, info: dict) -> NDArray:
    """Grasp-site position (m) to hold during SETTLE_OBJECT. Call right after the first mj_forward.

    The flange is built at z = 0.7 m (build_models.FLANGE_START), so at t = 0 the tool's lowest
    point is at 0.7 - tip_z: about 0.57 m for suction, 0.54 m for fingers. A tall object (water
    bottles, squeeze bottle, soft play ball) reaches into the tool there, gets wedged on it and
    never settles on the table.
    If any tool geom touches something at t = 0 (up in the air the only thing it can touch is the
    object), the flange is moved up so the tool's lowest point is START_CLEARANCE above the
    object's top, and the SETTLE position is raised to match so the tool doesn't come back down.
    Otherwise nothing changes and START is returned (every rigid object and the shorter soft ones).
    """
    tool_bodies = tool_body_ids(model)
    touching = False
    for i in range(data.ncon):
        con = data.contact[i]
        for g in con.geom:                      # the two geom ids of this contact (-1 = a flex side)
            if g >= 0 and model.geom_bodyid[g] in tool_bodies:
                touching = True
    if not touching:
        return START.copy()

    flange_z = info["top_z"] + tool["tip_z"] + START_CLEARANCE        # m, new flange height at t = 0
    flange_jnt = model.body_jntadr[model.body("flange").id]           # the flange's free joint
    data.qpos[model.jnt_qposadr[flange_jnt] + 2] = flange_z            # free joint qpos: x, y, z, quaternion
    mid = model.body("carrier").mocapid[0]
    data.mocap_pos[mid][2] = flange_z            # the carrier (weld target) starts at the same height
    mujoco.mj_forward(model, data)               # update the poses for the new flange height

    start = START.copy()
    start[2] = max(START[2], flange_z - tool["grasp_z"])    # grasp-site height that keeps that flange height
    return start


def wrist_load(model: mujoco.MjModel, data: mujoco.MjData, tool_mass: float, tool_geoms: NDArray,
               node_z_dofs: NDArray) -> float:
    """Downward force (N) the tool hangs on the wrist with, minus the tool's own weight and inertia.

    1. wrist_force sensor, turned into world axes. Its z is +m g for a tool hanging at rest.
    2. minus tool_mass (kg) times the accelerometer (m/s^2, reads +g at rest): takes out the tool's own
       weight and the push needed to accelerate it. A robot does the same with its payload settings.
    3. MuJoCo 3.16's force sensor leaves out contacts with a flex, so the tool-flex contact forces
       are added here by hand. A real sensor feels them.
       They are read on the OBJECT side: (contact Jacobian)^T x (contact force) on the soft object's
       node z dofs (each node has its own world-z slide joint, so this sum is the world z force on
       the object). Reading them on the tool side (mj_contactForce) is wrong for dof="quadratic"
       objects: there MuJoCo gives the object about 11% more force than the tool from the same
       contacts (polybag_small on suction: 52.4 N vs 47.0 N), so the tool side read 5 N too heavy.
       The object hangs according to the object-side force, so that is the reaction a real
       sensor would feel (Newton 3). For dof="trilinear" (sponge) both sides agree.
    tool_geoms: geom ids (numpy array) of the tool's geoms.
    node_z_dofs: dof index of each node's z slide joint.
    """
    R = data.site("ft").xmat.reshape(3, 3)                  # site frame -> world
    force = R @ data.sensor("wrist_force").data            # N, world
    accel = R @ data.sensor("wrist_accel").data            # m/s^2, world
    load = force[2] - tool_mass * accel[2]                 # N, down = positive

    # which contacts are tool-flex contacts (one True/False per contact).
    # data.contact.<field> gives that field for every contact at once as a numpy array, which is
    # much faster than looking at data.contact[i] one contact at a time (this runs every step).
    flex = data.contact.flex                               # (ncon, 2) flex id of each side, -1 = not a flex
    geom = data.contact.geom                               # (ncon, 2) geom id of each side, -1 = a flex
    is_flex = (flex[:, 0] >= 0) | (flex[:, 1] >= 0)        # not a flex contact: the sensor already sees it
    on_tool = np.isin(geom, tool_geoms).any(axis=1)        # either side is a tool geom (not the flex on the table)
    tool_flex = is_flex & on_tool
    if not tool_flex.any():
        return load                                        # nothing touches the object (most steps)

    # constraint rows (data.efc_*) that belong to those contacts. MuJoCo labels every row:
    # data.efc_type says what made it (contact, joint limit, ...) and, for a contact row,
    # data.efc_id is the index of its contact. A contact with no rows (excluded) never shows up.
    # (int(...): numpy is very slow comparing an array with the MuJoCo enum objects themselves)
    frictionless = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    pyramidal = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
    elliptic = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
    row_type = data.efc_type
    is_contact_row = (row_type == frictionless) | (row_type == pyramidal) | (row_type == elliptic)
    contact_rows = np.nonzero(is_contact_row)[0]
    rows = contact_rows[tool_flex[data.efc_id[contact_rows]]]
    if len(rows) == 0:
        return load                                        # tool-flex contacts, but all excluded (no rows)

    f = np.zeros(data.nefc)                                # constraint forces, only the tool-flex rows kept
    f[rows] = data.efc_force[rows]
    qfrc = np.zeros(model.nv)                              # generalized force these contacts put on every dof
    mujoco.mj_mulJacTVec(model, data, qfrc, f)             # qfrc = J^T f
    push_on_object = qfrc[node_z_dofs].sum()               # N, world z force the tool pushes on the object
    load = load + push_on_object                           # the object pushes the tool the other way (Newton 3)
    return load


def finger_gap(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Gap (m) between the two finger tip pads, worked out from the joint angles (what the gripper's
    encoder gives). The object is ignored. About 84 mm fully open, 0.2 mm fully closed."""
    left = model.body_geomadr[model.body("g_robotiq_85_left_finger_tip_link").id]
    right = model.body_geomadr[model.body("g_robotiq_85_right_finger_tip_link").id]
    fromto = np.zeros(6)
    return mujoco.mj_geomDistance(model, data, left, right, 0.2, fromto)


def to_grasp_frame(grasp_site, point: NDArray) -> NDArray:
    """World point (m) -> the grasp site's frame (m). The tool pose comes from the robot's joints."""
    R = grasp_site.xmat.reshape(3, 3)
    return R.T @ (point - grasp_site.xpos)


def pick_sticker(model, data, flex_id, tool_name, grasp_site) -> tuple[int, float]:
    """Choose the sticker: the flex surface vertex nearest a point STICKER_GAP outside the cup lip
    (suction) or the pad edge (fingers). Call once the grasp is made (start of LIFT).
    The grasp site frame is the world turned 180 deg about x, so its +y is world -y: the sticker
    ends up on the world -y side, the side CAM_POS looks from.
    Returns (vertex index in the flex, distance (m) from that vertex to the aim point)."""
    if tool_name == "suction":
        aim_local = np.array([CUP_X, CUP_R + STICKER_GAP, 0.0])            # beside the +x cup, on the lip plane
    else:
        half_gap = finger_gap(model, data) / 2
        aim_local = np.array([-half_gap, PAD_HALF_W + STICKER_GAP, 0.0])  # beside the -x pad, on the object's face
    R = grasp_site.xmat.reshape(3, 3)
    aim = grasp_site.xpos + R @ aim_local                                   # m, world
    verts = soft_verts(model, data, flex_id)
    dists = np.linalg.norm(verts - aim, axis=1)
    index = int(np.argmin(dists))
    return index, float(dists[index])


def camera_sees(model, data, point: NDArray, tool_bodies: set) -> bool:
    """False if a ray from CAM_POS to the point hits a tool geom first (the tool hides the sticker).
    mj_ray only tests geoms, not flexes, so the object hiding its own sticker is not modelled."""
    vec = point - CAM_POS                       # not normalised: a hit at x < 1 is before the point
    geom_id = np.zeros(1, dtype=np.int32)
    x = mujoco.mj_ray(model, data, CAM_POS, vec, CAM_GROUPS, 1, -1, geom_id)
    if x < 0 or x >= 1.0:
        return True                             # nothing between the camera and the sticker
    return model.geom_bodyid[geom_id[0]] not in tool_bodies


def classify_soft(tool_name, weight, payload_lift, payload_min, min_vac_kpa, min_gap, grip_gap,
                  width, cam_slip, place_err, place_dz, drop_code):
    """Pass/fail for a soft object. Returns (first failure code or None, list of all codes).
    Every check except placement uses a sensor reading. Units: N, kPa, m.
    weight:       N, randomised object weight (mass x g)
    payload_lift: N, wrist payload at the end of LIFT
    payload_min:  N, lowest filtered payload in CARRY, from PAYLOAD_SKIP after TRANSLATE starts
    min_vac_kpa:  kPa, lowest cup vacuum in transport (suction only)
    min_gap:      m, smallest pad gap in CARRY;  grip_gap: m, pad gap at the start of LIFT (fingers only)
    width:        m, the object's catalog width across the fingers
    cam_slip:     m, largest sticker movement seen by the camera in CARRY (NaN = never seen)
    place_err:    m, xy distance from the flex vertex centroid to the target after RETRACT
    place_dz:     m, centroid height change from pick to place (not left hanging on the tool)"""
    fails = []
    if tool_name == "finger" and width <= FINGER_OPEN_GAP and grip_gap < CRUSH_FRAC * width:
        fails.append("CRUSHED")
    if payload_lift < SOFT_LIFT_FRAC * weight:
        fails.append("INSUFFICIENT_LIFT")
    dropped = payload_min < SOFT_DROP_FRAC * weight
    if tool_name == "suction" and min_vac_kpa < VAC_MIN_KPA:
        dropped = True
    if tool_name == "finger" and min_gap < FINGER_CLOSED_GAP:
        dropped = True
    if dropped:
        fails.append(drop_code)
    if not cam_slip <= SOFT_SLIP_MAX:   # NaN (camera never saw the sticker) can't be verified: counts as SLIP
        fails.append("SLIP")
    if place_err > PLACE_TOL or abs(place_dz) > PLACE_TOL:
        fails.append("FAILED_RELEASE")
    primary = fails[0] if fails else None
    return primary, fails


def grasp_point(tool_name: str, info: dict) -> NDArray:
    """World position (m) of the tool's grasp site at the moment of grasping.

    info["top_z"] is the world z of the object's highest point (cube: 0.45).
    The object's box centre is at world x = y = 0.
    Your old values for the cube: finger 0.44, suction 0.448.
    """
    # TODO (you): suction -> cup lips just pressed into the top face (adhesion needs contact)
    if tool_name == "suction": return np.array([0, 0, info["top_z"]-0.002])
    # TODO (you): finger  -> pads below the top, deep enough to hold tall objects, but not so deep
    #             the pads hit the table on short ones (info["height"])
    depth = min(0.035, info["height"] - (CLOSED_TIP_Z - GRASP_Z) - 0.005)    # margin ≈ 0.005
    return np.array([0, 0, info["top_z"] - depth])   # default for the cube and most objects


def build_schedule(phases, start):
    """Turn durations into absolute times: list of (name, t0, t1, p0, p1)."""
    schedule = []
    t = 0.0
    p = start
    # schedule.append("start", t, t+2, p, p)
    # t += 2;
    for name, duration, end_pos in phases:
        schedule.append((name, t, t+duration, p, end_pos))
        t += duration
        p = end_pos
    return schedule



def phase_at(t, schedule):
    """Return (phase_name, carrier_position) at time t."""
    for name, t0, t1, p0, p1 in schedule:
        if t0 <= t < t1:
            s = (t - t0) / (t1 - t0)
            return (name, p0 + s * (p1 - p0))
    #if time is past the last scheduled action then remain at final position in schedule
    return ('DONE', schedule[-1][4])


VIDEO_FPS  = 30
VIDEO_SIZE = (360, 480)   # (height, width) px; must fit the default 640x480 offscreen buffer


def make_camera() -> mujoco.MjvCamera:
    """Fixed 3/4 view of the pick spot (x=0) and the target (x=0.3)."""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0.0, 0.56]
    cam.distance, cam.azimuth, cam.elevation = 1.05, 135, -18
    return cam


def run_trial(tool_name: str, obj: str, show: bool = False,
              record: str | None = None, verbose: bool = True, hold: bool = True, seed: int | None = None,
              suction_model: str = "adhesion") -> dict | None:
    """Run one pick-and-place trial. Returns a result row (dict), or None if the viewer was closed mid-trial.

    tool_name: key in TOOLS. obj: key in objects.CATALOG.
    show: open the passive viewer and run in real time. record: path to save a GIF, or None.
    hold: with show, keep the window open after the trial until you close it (False = close it automatically).
    suction_model: "adhesion" (MuJoCo adhesion actuators, the original behaviour) or "vacuum"
                   (src/suction.py: seal check, vacuum pressure, F = p·A with reaction on the cups).
                   Only used when tool_name is "suction". Soft objects always use "vacuum"
                   (MuJoCo's adhesion actuator puts no force on a flex).
    """
    if suction_model not in SUCTION_MODELS:
        raise ValueError(f"suction_model must be one of {SUCTION_MODELS}, got {suction_model!r}")
    tool = TOOLS[tool_name]
    info = object_info(obj, tool["long_axis_x"], tool_name)
    is_soft = info["kind"] == "soft"
    if is_soft and tool_name == "suction":
        suction_model = "vacuum"

    model: mujoco.MjModel = tool["build"](obj).compile()
    data = mujoco.MjData(model)
    if is_soft:
        flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, info["flex"])
        if "tilt_deg" in info:                                          # start pose from the catalog
            tilt_soft_object(model, data, flex_id, tilt_matrix(info["tilt_deg"]))
        move_soft_object(model, data, flex_id, info["yaw"], 0.0, 0.0)   # turn the wanted side to x
    middle_local = None                    # rigid start pose: the object's middle in its body frame (m)
    if not is_soft and "tilt_deg" in info:
        mujoco.mj_kinematics(model, data)  # body pose as placed by object_info (before perturb)
        b = data.body(info["body"])
        middle = np.array([0.0, 0.0, TABLE_TOP + DROP_GAP + info["height"] / 2])   # object_info centred it here
        middle_local = b.xmat.reshape(3, 3).T @ (middle - b.xpos)
    if seed is not None: 
        rng = np.random.default_rng(seed)
        if is_soft:
            pert_vals = perturb_soft(model, data, flex_id, rng)
        else:
            pert_vals = perturb(model, data, info, rng)

    mid = model.body("carrier").mocapid[0]
    prev_name = None
    mujoco.mj_forward(model, data) #needed to evaluate the current position and remove the 0's initialization

    # start the tool higher if a tall object would start inside it (START for everything else)
    start = clear_start(model, data, tool, info)
    SCHEDULE = build_schedule(make_phases(grasp_point(tool_name, info), start), start)
    T_END = SCHEDULE[-1][2] + 1.0   # end of RETRACT + 1 s
    n_steps = int(round(T_END/model.opt.timestep))

    if is_soft:
        body = None                    # no single body: soft objects are tracked by their vertices
    else:
        body = data.body(info["body"])     # the object being picked
    grasp_site = data.site("grasp")
    target_pos = data.site("target").xpos.copy()

    # physical vacuum model: replaces the adhesion actuators (their gain is set to 0) and reads
    # the same ctrl values as the valve command. Built after mj_forward so the first step sees real poses.
    cups = None
    if tool_name == "suction" and suction_model == "vacuum":
        if is_soft:
            target = FlexTarget(model, flex_id)   # spreads each cup's force over the vertices under its lip
        else:
            target = RigidTarget(model, model.body(info["body"]).id)
        cups = VacuumCups(model, data, VACUUM_CUPS, target)
    min_vac_kpa = np.inf      # lowest vacuum level of any cup during transport (what an EPick sensor reports)

    # soft objects: wrist F/T, finger encoder and sticker camera (see classify_soft)
    if is_soft:
        tool_bodies = tool_body_ids(model)
        tool_geoms = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in tool_bodies])
        tool_mass = model.body_subtreemass[model.site_bodyid[model.site("ft").id]]   # kg, known tool mass
        node_mass = model.body_mass[soft_node_bodies(model, flex_id)].sum()           # kg, after perturb_soft
        weight = node_mass * -model.opt.gravity[2]                                    # N, randomised weight
        node_z_dofs = np.array([model.jnt_dofadr[model.body_jntadr[b] + 2]           # z slide = 3rd joint
                                for b in soft_node_bodies(model, flex_id)])
        cam_rng = rng if seed is not None else np.random.default_rng(0)               # camera noise
        cam_every = int(round(1 / (CAM_HZ * model.opt.timestep)))                     # steps between frames
        load_filt = 0.0              # N, low-pass filtered wrist load (down = positive)
        tare = 0.0                   # N, load_filt when APPROACH starts (tool still clear of the object)
        payload_lift = np.nan        # N, payload at the end of LIFT
        payload_min, payload_max = np.inf, -np.inf   # N, over CARRY (after PAYLOAD_SKIP)
        translate_t0 = [row[1] for row in SCHEDULE if row[0] == "TRANSLATE"][0]   # s, TRANSLATE start
        grip_gap, min_gap = np.nan, np.inf           # m, finger pad gap at LIFT start and lowest in CARRY
        sticker, sticker_miss = None, np.nan         # flex vertex index; m from the aim point
        cam_first, cam_slip = None, np.nan           # first seen sticker position (grasp frame); m, NaN until seen
        true_first, true_slip = None, 0.0            # same without noise or hiding (ground truth, logged only)
        cam_seen, cam_hidden = 0, 0                  # camera frames used / skipped (tool in the way)

    rel0 = R0 = z0 = None
    lift, max_slip, max_rot = 0.0, 0.0, 0.0
    low_vert = np.nan          # m, soft objects: lowest vertex above the table at the end of LIFT

    renderer, cam, frames = None, None, []
    frame_every = int(round(1 / (VIDEO_FPS * model.opt.timestep)))   # steps between video frames
    if record:
        renderer = mujoco.Renderer(model, *VIDEO_SIZE)
        cam = make_camera()

    closed_early = False
    viewer_ctx = mujoco.viewer.launch_passive(model, data) if show else contextlib.nullcontext()
    with viewer_ctx as viewer:
        for step in range(0, n_steps):
            if show and not viewer.is_running():
                closed_early = True   # trial didn't finish, so there is no valid result
                break
            step_start = time.time()

            name, pos = phase_at(step_to_time(step, model.opt.timestep), SCHEDULE)
            data.mocap_pos[mid] = pos + np.array([0, 0, tool["grasp_z"]])
            if name != prev_name:
                if verbose:
                    print(f"{step_to_time(step, model.opt.timestep):.5f}s  enter {name}")
                # reference pose: tool has held the object for HOLD_CONTACT, object still on the table
                if name == "LIFT" and not is_soft:
                    rel0 = (tracked_point(body, middle_local) - grasp_site.xpos).copy()
                    R0 = body.xmat.reshape(3, 3).copy()
                    z0 = tracked_point(body, middle_local)[2]
                if name == "TRANSLATE" and not is_soft:
                    lift = tracked_point(body, middle_local)[2] - z0
                # soft objects, ground truth (logged only): centroid rise and lowest vertex over LIFT
                if name == "LIFT" and is_soft:
                    z0 = soft_verts(model, data, flex_id)[:, 2].mean()
                if name == "TRANSLATE" and is_soft:
                    lift = soft_verts(model, data, flex_id)[:, 2].mean() - z0
                    low_vert = soft_verts(model, data, flex_id)[:, 2].min() - TABLE_TOP
                # soft objects, sensors: tare the F/T clear of the object, then read it after LIFT
                if name == "APPROACH" and is_soft:
                    tare = load_filt
                if name == "LIFT" and is_soft:
                    sticker, sticker_miss = pick_sticker(model, data, flex_id, tool_name, grasp_site)
                    if tool_name == "finger":
                        grip_gap = finger_gap(model, data)
                if name == "TRANSLATE" and is_soft:
                    payload_lift = load_filt - tare
                # we want to actuators for each EOAT to close once at engage
                if name == "ENGAGE":
                    for act_name, u in tool["engage"].items(): data.ctrl[model.actuator(act_name).id] = u
                if name == "RELEASE":
                    for act_name, u in tool["release"].items(): data.ctrl[model.actuator(act_name).id] = u
                prev_name = name

            if cups is not None:
                cups.step()   # suction forces for this step go into data.xfrc_applied
                if name in TRANSPORT:
                    min_vac_kpa = min(min_vac_kpa, min(r["pressure_kpa"] for r in cups.readings()))

            #simulation step is incremented here
            mujoco.mj_step(model, data)

            # slip = change in the object's offset from the tool; rotation relative to the reference pose
            if name in TRANSPORT and not is_soft:
                slip = np.linalg.norm((tracked_point(body, middle_local) - grasp_site.xpos) - rel0)
                max_slip = max(max_slip, slip)
                max_rot = max(max_rot, rotation_angle(R0, body.xmat.reshape(3, 3)))

            if is_soft:
                load = wrist_load(model, data, tool_mass, tool_geoms, node_z_dofs)
                load_filt += (load - load_filt) * model.opt.timestep / FT_TAU   # first-order low-pass
            if is_soft and name in CARRY:
                if step_to_time(step, model.opt.timestep) >= translate_t0 + PAYLOAD_SKIP:
                    payload_min = min(payload_min, load_filt - tare)
                    payload_max = max(payload_max, load_filt - tare)
                if tool_name == "finger":
                    min_gap = min(min_gap, finger_gap(model, data))
                if step % cam_every == 0:
                    point = soft_verts(model, data, flex_id)[sticker].copy()    # m, world (true)
                    true_local = to_grasp_frame(grasp_site, point)
                    if true_first is None:
                        true_first = true_local
                    true_slip = max(true_slip, float(np.linalg.norm(true_local - true_first)))
                    if camera_sees(model, data, point, tool_bodies):
                        seen = point + cam_rng.normal(0.0, CAM_NOISE, 3)       # m, noisy camera estimate
                        local = to_grasp_frame(grasp_site, seen)
                        if cam_first is None:
                            cam_first = local
                            cam_slip = 0.0
                        cam_slip = max(cam_slip, float(np.linalg.norm(local - cam_first)))
                        cam_seen += 1
                    else:
                        cam_hidden += 1

            if renderer is not None and step % frame_every == 0:
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render())

            if show:
                viewer.sync()
                if cups is not None:
                    data.xfrc_applied += cups.xfrc_own   # sync() zeroes xfrc_applied; put the cup forces back
                remaining = model.opt.timestep - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)

        if not closed_early and is_soft:
            centroid = soft_verts(model, data, flex_id).mean(axis=0)
            place_err = float(np.linalg.norm(centroid[:2] - target_pos[:2]))
            place_dz = float(centroid[2] - z0)        # m, centroid height change from pick to place
            code, fails = classify_soft(tool_name, weight, payload_lift, payload_min, min_vac_kpa,
                                        min_gap, grip_gap, info["width_x"], cam_slip,
                                        place_err, place_dz, tool["drop_code"])
            soft = dict(lift=lift, low_vert=low_vert, place_err=place_err, place_dz=place_dz, weight=weight,
                        payload_lift=payload_lift, payload_min=payload_min, payload_max=payload_max,
                        cam_slip=cam_slip, true_slip=true_slip, cam_seen=cam_seen, cam_hidden=cam_hidden,
                        sticker_miss=sticker_miss, grip_gap=grip_gap, min_gap=min_gap)
            if verbose:
                print("PASS" if code is None else f"FAIL: {code} \nAll fails: {', '.join(fails)}",
                      f"\npayload end of LIFT={payload_lift:.3f} N, weight={weight:.3f} N, "
                      f"min in carry={payload_min:.3f} N, camera slip={cam_slip*1000:.1f} mm")
        elif not closed_early:
            code, fails = classify(lift, max_slip, max_rot, tracked_point(body, middle_local), target_pos, z0,
                                   tool["drop_code"])
            if verbose:
                print("PASS" if code is None else f"FAIL: {code} \nAll fails: {', '.join(fails)}",
                      f"\nlift={lift*1000:.0f}mm slip={max_slip*1000:.1f}mm rot={np.degrees(max_rot):.1f}deg")

        while show and hold and viewer.is_running():
            viewer.sync()
            time.sleep(0.01)

    if renderer is not None:
        renderer.close()
        if not closed_early:
            iio.imwrite(record, frames, duration=1000 / VIDEO_FPS, loop=0)   # GIF, duration in ms per frame
    if closed_early:
        return None

    if is_soft:
        row = soft_row(tool_name, info, code, fails, soft)
    else:
        row = dict(tool=tool_name, object=info["key"], passed=code is None,
                    primary=code or "", all_fails=";".join(fails),
                    lift_mm=round(lift * 1000, 1), slip_mm=round(max_slip * 1000, 1),
                    rot_deg=round(float(np.degrees(max_rot)), 1),
                    place_err_mm=round(float(np.linalg.norm(tracked_point(body, middle_local)[:2] - target_pos[:2])) * 1000, 1),
                    height_mm=round(info["height"] * 1000), width_x_mm=round(info["width_x"] * 1000),
                    mass_kg=info["mass"])
    if cups is not None:   # extra columns only in vacuum mode, so adhesion rows stay as before
        row.update(suction_model="vacuum", min_vac_kpa=round(float(min_vac_kpa), 1))
    if seed is not None:
        row.update(seed=seed, 
                   dx_mm = round(pert_vals["dx"]*1000, 2), 
                   dy_mm = round(pert_vals["dy"]*1000, 2), 
                   dyaw_deg = np.degrees(pert_vals["dyaw"]),
                   k_mass = pert_vals["k_mass"], 
                   k_fric = pert_vals["k_fric"])
    return row


def soft_row(tool_name, info, code, fails, soft) -> dict:
    """CSV row for a soft-object trial. Same first columns as a rigid row, so summarize.py works.
    soft: dict of measurements from run_trial (m, N).
    Sensor columns (used in pass/fail): payload_*_n (wrist F/T), slip_mm (camera), grip/min gap
    (finger encoder, finger rows only). min_vac_kpa is added by run_trial for suction.
    Ground truth from the flex vertices, logged only: lift_mm, low_vert_mm, true_slip_mm, and
    place_err_mm and place_dz_mm (placement is the one check allowed to use the vertices).
    rot_deg is left empty (rotation is not checked for soft objects)."""
    row = dict(tool=tool_name, object=info["key"], passed=code is None,
               primary=code or "", all_fails=";".join(fails),
               lift_mm=round(soft["lift"] * 1000, 1), slip_mm=round(soft["cam_slip"] * 1000, 1),
               rot_deg=np.nan,
               place_err_mm=round(soft["place_err"] * 1000, 1),
               place_dz_mm=round(soft["place_dz"] * 1000, 1),
               height_mm=round(info["height"] * 1000), width_x_mm=round(info["width_x"] * 1000),
               mass_kg=info["mass"], soft=True,
               low_vert_mm=round(soft["low_vert"] * 1000, 1),
               weight_n=round(soft["weight"], 3),
               payload_lift_n=round(soft["payload_lift"], 3),
               payload_min_n=round(soft["payload_min"], 3),
               payload_max_n=round(soft["payload_max"], 3),
               true_slip_mm=round(soft["true_slip"] * 1000, 1),
               cam_seen=soft["cam_seen"], cam_hidden=soft["cam_hidden"],
               sticker_miss_mm=round(soft["sticker_miss"] * 1000, 1))
    if tool_name == "finger":
        row.update(grip_gap_mm=round(soft["grip_gap"] * 1000, 1),
                   min_gap_mm=round(soft["min_gap"] * 1000, 1))
    return row


if __name__ == "__main__":
    # python src/trial_runner.py finger|suction [object_key]   (object_key defaults to "cube")
    tool_name = sys.argv[1] if len(sys.argv) > 1 else "finger"
    obj = sys.argv[2] if len(sys.argv) > 2 else "cube"
    run_trial(tool_name, obj, show=True)

