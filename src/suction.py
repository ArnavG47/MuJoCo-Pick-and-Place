"""Physically based vacuum (suction) cup model for MuJoCo.

Why this exists
---------------
MuJoCo's `adhesion` actuator is a shortcut: it pulls on whatever the cup touches with a fixed
force. It has no seal, no air, no pressure, it puts no reaction force on the tool, and it does
nothing at all to flex (soft) objects. This module replaces it with a small lumped-parameter
model of what a real vacuum gripper (e.g. a Robotiq EPick) does:

    1. Seal sensing   rays around the cup lip measure the gap between lip and surface.
                      Gaps bigger than the lip can bridge leak air into the cup.
    2. Pneumatics     one pressure state per cup: the pump sucks air out, leaks and the release
                      valve let air back in.
    3. Force          the pressure difference times the cup area pulls the object toward the cup,
                      and pushes the cup toward the object by exactly the same amount (Newton 3).
                      Holding against sideways loads (shear) comes from MuJoCo's own contact
                      friction between the lip and the object: the vacuum force presses them
                      together, so friction can be large. No fake shear force is added.

Units: SI everywhere (m, s, N, Pa, m^2, m^3/s) unless a name says otherwise
(`pressure_kpa`, `leak_area_mm2`).

Pressure convention: `p` is GAUGE VACUUM in Pa: 0 = atmospheric, positive = below atmosphere.
p = 60_000 means the cup is 60 kPa below the room pressure.

Usage (one call per physics step, BEFORE mj_step):

    model = build_suction_scene("cube", **SUCTION_DEFAULTS).compile()   # any catalog key
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cups = VacuumCups(model, data,
                      cups=[("s_left_cup",  "s_left_cup_site",  "s_left_vacuum"),
                            ("s_right_cup", "s_right_cup_site", "s_right_vacuum")],
                      target=RigidTarget(model, model.body("obj_model").id))
    for _ in range(n_steps):
        data.ctrl[...] = ...            # valve command: ctrl >= 0.5 means vacuum ON
        cups.step()
        mujoco.mj_step(model, data)
    print(cups.readings())

Timing note: step() reads the poses left by the previous mj_step (or mj_forward), i.e. they are
one physics step (1 ms) old. At gripper speeds of ~0.1 m/s that is a 0.1 mm error. Call
mj_forward once after creating MjData so the first step sees real poses, and call
`cups.reset()` after mj_resetData.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np

P_ATM = 101_325.0   # Pa, standard atmospheric pressure (absolute)


# --------------------------------------------------------------------------- parameters
@dataclass
class CupParams:
    """All model constants. Every value is an ESTIMATE (EPick-like), not a measurement. Tune freely.

    Seal sensing
        n_rim         number of rays (= lip segments) around the lip circle.
        ray_back      m, rays start this far BEHIND the lip plane (inside the cup), so a surface
                      pressed into the lip (soft-contact penetration, compressed bellows) is still
                      seen. Must be larger than the deepest the object ever sinks into the cup.
        seal_gap      m, largest lip-to-surface gap the flexible lip/bellows can still close.
                      Segments with gap <= seal_gap are sealed and leak nothing.
        max_leak_gap  m, cap on the leaking gap of one segment (also used when a ray finds no
                      surface at all, e.g. the lip hangs over an edge).
    Pneumatics
        p_max         Pa, pump's best (dead-head) vacuum. EPick: ~60 kPa below atmosphere.
        q_max         m^3/s, pump's free-air flow at zero vacuum. 10 L/min = 10e-3/60 m^3/s.
        volume        m^3, air volume between pump and lip (cup + hose). 5 mL = 5e-6 m^3.
        cd            -, discharge coefficient of a sharp-edged orifice (leaks and vent).
        a_vent        m^2, release-valve opening when the valve is OFF. 2 mm^2 = 2e-6 m^2.
        rho_air       kg/m^3, density of the room air flowing in.
        v_max         m/s, cap on inflow speed (roughly the speed of sound; flow chokes there).
        substeps      pressure-integration substeps per physics step (accuracy, not stability:
                      the integrator is implicit, so it is stable for any step size).
    Lip contact
        lip_stiffness N/m, contact stiffness of the cup geoms (MuJoCo negative solref). MuJoCo's
                      default contact stiffness scales with the object's mass, so ~54 N of vacuum on
                      a 15 g sponge pushed it ~10 mm INTO the cup and broke the seal sensing. A fixed
                      stiffness behaves like a real lip whatever the object weighs. None = leave
                      the model's contact settings alone.
        lip_damping   N·s/m, contact damping that goes with lip_stiffness.
    Control
        valve_on_at   actuator ctrl value at/above which the vacuum is ON (pump connected,
                      vent closed). Below it the pump is disconnected and the vent opens.
    """
    # seal sensing
    n_rim: int = 16
    ray_back: float = 0.010          # m
    seal_gap: float = 0.002          # m (2 mm)
    max_leak_gap: float = 0.005      # m (5 mm)
    # pneumatics
    p_max: float = 60e3              # Pa (60 kPa)
    q_max: float = 10e-3 / 60        # m^3/s (10 L/min)
    volume: float = 5e-6             # m^3 (5 mL)
    cd: float = 0.6                  # -
    a_vent: float = 2e-6             # m^2 (2 mm^2)
    rho_air: float = 1.2             # kg/m^3
    v_max: float = 343.0             # m/s
    substeps: int = 4
    # lip contact
    lip_stiffness: float | None = 2e4    # N/m
    lip_damping: float = 50.0            # N·s/m
    # control
    valve_on_at: float = 0.5


# --------------------------------------------------------------------------- helper
def add_point_force(data: mujoco.MjData, xfrc: np.ndarray, body_id: int,
                    force: np.ndarray, point: np.ndarray) -> None:
    """ADD a world force (N) acting at a world point (m) on a body into xfrc (nbody, 6).

    xfrc has the layout of data.xfrc_applied: per body [force (3), torque (3)], world frame,
    with the force acting at the body's centre of mass (data.xipos). A force at another point
    also turns the body, so the torque (N m) = (point - centre of mass) x force.
    Forces in data.xfrc_applied are seen by MuJoCo's force/torque sensors; forces in
    data.qfrc_applied are not.
    """
    force = np.asarray(force, float)
    lever = np.asarray(point, float) - data.xipos[body_id]     # m
    xfrc[body_id, :3] += force
    xfrc[body_id, 3:] += np.cross(lever, force)


# --------------------------------------------------------------------------- targets
class Target(Protocol):
    """What VacuumCups needs from the thing being picked. RigidTarget (here) and
    flex_contact.FlexTarget (soft objects) both provide these two methods.

    Optional: a target may also offer `rays(data, origins (n, 3), direction) -> list[float | None]`
    for many parallel rays in one call (RigidTarget does, for speed). VacuumCups uses it when
    present and falls back to calling `ray` once per ray otherwise."""

    def ray(self, data: mujoco.MjData, origin: np.ndarray, direction: np.ndarray) -> float | None:
        """Distance (m) along the UNIT vector `direction` from `origin` to the first hit on
        this target, or None if the ray misses it."""
        ...

    def apply_pressure(self, data: mujoco.MjData, center: np.ndarray, axis: np.ndarray,
                       radius: float, force_vec: np.ndarray, xfrc: np.ndarray) -> None:
        """Add `force_vec` (world frame, N, acting ON the target, patch centred at `center`, cup
        axis `axis`, cup radius `radius` in m) as body forces into `xfrc` (shape (nbody, 6), laid
        out like data.xfrc_applied)."""
        ...


class RigidTarget:
    """A rigid body being picked (any rigid catalog object, e.g. the cube or a scanned object).

    Only this body's COLLISION geoms are ray-cast (contype or conaffinity != 0): those are the
    surfaces the cup physically touches. Visual-only meshes, the cups themselves, the table and
    every other body are ignored, so a ray can never "seal" on the wrong thing.

    model:   compiled MjModel.
    body_id: integer id of the body (e.g. model.body("obj_model").id), not its name.
    """

    def __init__(self, model: mujoco.MjModel, body_id: int):
        self.model = model
        self.body_id = int(body_id)
        geoms = [g for g in range(model.ngeom)
                 if model.geom_bodyid[g] == self.body_id
                 and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)]
        if not geoms:
            raise ValueError(f"body {self.body_id} has no collision geoms to ray-cast")
        supported = {int(t) for t in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_SPHERE,
                                      mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                                      mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX,
                                      mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_HFIELD)}
        bad = [g for g in geoms if int(model.geom_type[g]) not in supported]
        if bad:
            raise ValueError(f"cannot ray-cast geom types {[int(model.geom_type[g]) for g in bad]}")
        self.geoms = np.array(geoms, dtype=int)
        self._geoms = [int(g) for g in geoms]                 # plain ints: faster in the loop below
        self._types = [int(model.geom_type[g]) for g in geoms]
        # Each geom's bounding box in its own frame (model.geom_aabb: centre xyz, half-size xyz, m).
        self._box_c = model.geom_aabb[self.geoms, :3].copy()
        self._box_h = model.geom_aabb[self.geoms, 3:].copy()
        self._zero3 = np.zeros(3)

    def ray(self, data, origin, direction):
        """Nearest hit (m) on this body's collision geoms along unit `direction`, or None."""
        return self.rays(data, np.asarray(origin, float)[None, :], direction)[0]

    def rays(self, data, origins, direction):
        """Same as ray() for many parallel rays at once (an optional speed-up VacuumCups uses
        when a target has it). origins: (n, 3) world points; direction: (3,) unit vector.
        Returns a list of n distances (m) or None.

        Step 1 (numpy, all rays x all geoms at once): keep only the (ray, geom) pairs whose ray
        passes through the geom's bounding box (the "slab" test in the geom's own frame).
        Step 2 (exact): MuJoCo's ray functions on the survivors, nearest box first:
        mj_rayMesh for meshes, mj_rayHfield for height fields, mju_rayGeom for primitives
        (box, cylinder, ...). Each returns -1 for "no hit".
        """
        m = self.model
        origins = np.asarray(origins, dtype=float)
        direction = np.asarray(direction, dtype=float)
        xpos = data.geom_xpos[self.geoms]                                  # (k, 3)
        xmat = data.geom_xmat[self.geoms].reshape(-1, 3, 3)                # (k, 3, 3) local->world
        # ray origins and direction in each geom's frame, relative to its box centre
        o_loc = np.einsum("kji,nkj->nki", xmat, origins[:, None, :] - xpos[None]) - self._box_c  # (n, k, 3)
        d_loc = np.einsum("kji,j->ki", xmat, direction)                    # (k, 3)
        # 1/d with d = 0 (ray parallel to a face) replaced by a huge number: no inf/nan warnings,
        # and the slab test still comes out right (+-huge distances).
        inv = 1.0 / np.where(d_loc == 0.0, 1e-300, d_loc)
        with np.errstate(over="ignore"):
            t1 = (-self._box_h - o_loc) * inv
            t2 = (self._box_h - o_loc) * inv
        t_in = np.minimum(t1, t2).max(axis=2)                              # (n, k) entry distance
        t_out = np.maximum(t1, t2).min(axis=2)                             # (n, k) exit distance
        cand = (t_out >= np.maximum(t_in, 0.0)).tolist()                  # plain lists: fast to loop
        t_in = t_in.tolist()

        out = []
        for i, pnt in enumerate(origins):
            order = sorted((t_in[i][j], j) for j, ok in enumerate(cand[i]) if ok)   # nearest box first
            best = None
            for t_box, j in order:
                if best is not None and t_box > best:
                    break                                                  # every other box is farther
                g, t = self._geoms[j], self._types[j]
                if t == mujoco.mjtGeom.mjGEOM_MESH:
                    dist = mujoco.mj_rayMesh(m, data, g, pnt, direction)
                elif t == mujoco.mjtGeom.mjGEOM_HFIELD:
                    dist = mujoco.mj_rayHfield(m, data, g, pnt, direction)
                else:
                    dist = mujoco.mju_rayGeom(xpos[j], data.geom_xmat[g], m.geom_size[g],
                                              pnt, direction, t)
                if dist >= 0 and (best is None or dist < best):
                    best = dist
            out.append(best)
        return out

    def apply_pressure(self, data, center, axis, radius, force_vec, xfrc):
        """Rigid body: the whole suction force acts as one point force at the patch centre,
        ADDED into xfrc (nbody, 6). `axis` and `radius` are not needed for a rigid body."""
        add_point_force(data, xfrc, self.body_id, force_vec, center)


# --------------------------------------------------------------------------- the cups
class VacuumCups:
    """Vacuum cups driven by a lumped pneumatic model. One pressure state per cup.

    model, data: the compiled scene.
    cups:   list of (cup body name, lip site name, actuator name), e.g.
            ("s_left_cup", "s_left_cup_site", "s_left_vacuum"). The lip site sits on the lip
            plane with its +z axis pointing out of the cup toward the object. The actuator's
            data.ctrl is the valve command (>= params.valve_on_at = vacuum on).
    target: object with .ray() and .apply_pressure() (RigidTarget or a FlexTarget).
    params: CupParams; default estimates if None.

    Cup radius is read from the cup body's first cylinder geom (geom_size[0], m).

    On construction the adhesion gain of every listed actuator is set to 0 in
    model.actuator_gainprm, so MuJoCo's adhesion no longer acts; the ctrl value still works as
    the valve command. (The original gains are kept in self.adhesion_gain_orig.)
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 cups: list[tuple[str, str, str]], target: Target,
                 params: CupParams | None = None):
        self.model, self.data, self.target = model, data, target
        self.params = params or CupParams()
        P = self.params

        self.names, self.body_ids, self.site_ids, self.act_ids, self.radii = [], [], [], [], []
        for body_name, site_name, act_name in cups:
            bid, sid, aid = model.body(body_name).id, model.site(site_name).id, model.actuator(act_name).id
            cyl = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid
                   and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER]
            if not cyl:
                raise ValueError(f"{body_name}: no cylinder geom to read the cup radius from")
            self.names.append(body_name)
            self.body_ids.append(bid)
            self.site_ids.append(sid)
            self.act_ids.append(aid)
            self.radii.append(float(model.geom_size[cyl[0], 0]))   # m

        # Turn MuJoCo adhesion off for these cups (gain = force per unit ctrl, N).
        self.adhesion_gain_orig = model.actuator_gainprm[self.act_ids, 0].copy()
        model.actuator_gainprm[self.act_ids, 0] = 0.0

        # Mass-independent lip contact (see CupParams.lip_stiffness). solref < 0 means
        # (-stiffness, -damping); priority 1 makes the cup's contact settings win over the object's.
        if P.lip_stiffness is not None:
            for bid in self.body_ids:
                for g in range(model.body_geomadr[bid], model.body_geomadr[bid] + model.body_geomnum[bid]):
                    model.geom_solref[g] = [-P.lip_stiffness, -P.lip_damping]
                    model.geom_priority[g] = 1

        # Lip ray pattern in the lip-site frame: n_rim points on the lip circle (unit radius here,
        # scaled per cup), each started ray_back behind the lip plane (site -z).
        ang = 2 * np.pi * np.arange(P.n_rim) / P.n_rim
        self._rim_unit = np.stack([np.cos(ang), np.sin(ang), np.zeros(P.n_rim)], axis=1)

        n = len(cups)
        self.p = np.zeros(n)                          # Pa, gauge vacuum per cup (the state)
        self._own = np.zeros((model.nbody, 6))        # this model's share of data.xfrc_applied
        self._read = [dict(name=nm, valve_on=False, pressure_kpa=0.0, sealed=False,
                           leak_area_mm2=0.0, force_n=0.0, gaps_mm=[None] * P.n_rim)
                      for nm in self.names]

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        """Forget all state (pressures and the force this model added). Call after mj_resetData,
        which already zeroes data.xfrc_applied."""
        self.p[:] = 0.0
        self._own[:] = 0.0

    def step(self) -> None:
        """Advance every cup by one physics step (model.opt.timestep, s). Call once per
        mj_step, before it. Order per cup: sense the seal -> update pressure -> apply forces."""
        m, d, P = self.model, self.data, self.params
        dt = m.opt.timestep

        # Take back what we added last step, rebuild our own contribution from scratch, add it
        # again. Anything else written into xfrc_applied by other code is left untouched.
        # (xfrc_applied, not qfrc_applied, so the wrist F/T sensor feels the cup forces.)
        d.xfrc_applied -= self._own
        self._own[:] = 0.0

        for i in range(len(self.names)):
            # Valve off and no vacuum left: the pressure stays exactly 0 whatever the seal is
            # (no pump, nothing to vent), so there is no force. Skip the seal rays, the slow part.
            # (Right after release p is still > 0, so the full check still runs while it vents.)
            valve_on = d.ctrl[self.act_ids[i]] >= P.valve_on_at
            if not valve_on and self.p[i] == 0.0:
                self._read[i] = dict(name=self.names[i], valve_on=False, pressure_kpa=0.0,
                                     sealed=None, leak_area_mm2=None, force_n=0.0,
                                     gaps_mm=[None] * P.n_rim)
                continue

            r = self.radii[i]
            origin = d.site_xpos[self.site_ids[i]]                  # lip centre, world
            R = d.site_xmat[self.site_ids[i]].reshape(3, 3)          # site frame -> world
            axis = R[:, 2].copy()                                    # unit, cup -> object

            # 1. seal sensing
            gaps, center = self._sense(origin, R, axis, r)
            seg_len = 2 * np.pi * r / P.n_rim                        # m, lip arc per ray
            leak_gap = np.array([P.max_leak_gap if g is None else
                                 min(max(0.0, g - P.seal_gap), P.max_leak_gap) for g in gaps])
            a_leak = min(float(leak_gap.sum() * seg_len), np.pi * r**2)   # m^2
            sealed = bool(np.all(leak_gap == 0.0))

            # 2. pneumatics
            self.p[i] = self._integrate_pressure(self.p[i], a_leak, valve_on, dt)

            # 3. force: F = p * A_cup, object pulled toward the cup (-axis), cup pulled toward the
            #    object (+axis), both at the same point -> equal and opposite (Newton 3).
            f_mag = self.p[i] * np.pi * r**2                         # N
            if center is not None and f_mag > 0.0:
                f_obj = -f_mag * axis
                self.target.apply_pressure(d, center, axis, r, f_obj, self._own)
                add_point_force(d, self._own, self.body_ids[i], -f_obj, center)
            else:
                f_mag = 0.0                                          # nothing under the cup to pull on

            self._read[i] = dict(name=self.names[i], valve_on=bool(valve_on),
                                 pressure_kpa=float(self.p[i]) / 1000.0, sealed=sealed,
                                 leak_area_mm2=a_leak * 1e6, force_n=float(f_mag),
                                 gaps_mm=[None if g is None else g * 1000 for g in gaps])

        d.xfrc_applied += self._own

    def readings(self) -> list[dict]:
        """Sensor readout per cup (like the EPick's vacuum sensor, plus some extras):
            name          cup body name
            valve_on      bool, valve command this step
            pressure_kpa  gauge vacuum, kPa below atmosphere (0 = no vacuum)
            sealed        bool, every lip segment within seal_gap of the surface
            leak_area_mm2 total open leak area, mm^2
            force_n       suction force applied this step, N (= p * pi r^2, 0 if no surface)
            gaps_mm       lip-to-surface gap per rim ray, mm (None = ray missed the target)
        While the valve is off and the cup holds no vacuum the seal is not checked (it cannot
        change anything): then sealed and leak_area_mm2 are None and every gap is None.
        """
        return [dict(r) for r in self._read]

    @property
    def xfrc_own(self) -> np.ndarray:
        """Body forces (nbody, 6) this model put into data.xfrc_applied on its last step."""
        return self._own.copy()

    # ------------------------------------------------------------------ internals
    def _sense(self, origin, R, axis, r):
        """Cast n_rim lip rays and one centre ray along `axis` at the target.

        Returns (gaps, center):
            gaps   list of n_rim floats (m) or None. gap = distance from the lip plane to the
                   surface; negative means the surface is pushed in past the lip.
            center world point (3,) of the patch centre (centre-ray hit), or the mean of the rim
                   hits if the centre ray misses, or None if nothing was hit.
        """
        P = self.params
        back = P.ray_back
        rim = origin + (r * self._rim_unit) @ R.T - back * axis       # (n_rim, 3) world
        starts = np.vstack([rim, origin - back * axis])                # last row: centre ray
        if hasattr(self.target, "rays"):                               # batched (faster) if offered
            dists = self.target.rays(self.data, starts, axis)
        else:
            dists = [self.target.ray(self.data, s, axis) for s in starts]
        # targets report a miss as None (RigidTarget) or np.inf (FlexTarget.rays): treat both as None
        dists = [None if d is None or not np.isfinite(d) else float(d) for d in dists]
        gaps, hits = [], []
        for s, dist in zip(rim, dists[:-1]):
            if dist is None:
                gaps.append(None)
            else:
                gaps.append(dist - back)
                hits.append(s + dist * axis)
        dist = dists[-1]
        if dist is not None:
            center = origin + (dist - back) * axis
        elif hits:
            center = np.mean(hits, axis=0)
        else:
            center = None
        return gaps, center

    def _integrate_pressure(self, p0: float, a_leak: float, valve_on: bool, dt: float) -> float:
        """One physics step of the cup pressure ODE (isothermal lumped volume):

            dp/dt = (P_ATM / V) * (Q_pump - Q_in)                       [Pa/s]
            Q_pump = q_max * (1 - p / p_max)      if the valve is on, else 0   [m^3/s free air]
            Q_in   = cd * A * min(sqrt(2 p / rho), v_max)                       [m^3/s]
            A      = a_leak (+ a_vent when the valve is off)                    [m^2]

        Why implicit: a wide-open leak refills the 5 mL volume in microseconds, far shorter than
        the 1 ms physics step, so explicit Euler would overshoot and oscillate. Backward
        (implicit) Euler, p1 = p0 + h * f(p1), is stable for any h. With u = sqrt(p1) it is a
        quadratic in u, solved exactly:

            (1 + h b) u^2 + h c u - (p0 + h a) = 0
            a = k q_max, b = k q_max / p_max, c = k cd A sqrt(2 / rho), k = P_ATM / V

        If the inflow would exceed v_max (choked), Q_in is constant and the equation is linear.
        """
        P = self.params
        k = P_ATM / P.volume                                  # Pa per m^3 of free air
        area = a_leak + (0.0 if valve_on else P.a_vent)       # m^2
        a = k * P.q_max if valve_on else 0.0                  # Pa/s, pump at zero vacuum
        b = k * P.q_max / P.p_max if valve_on else 0.0        # 1/s, pump falls off with vacuum
        c = k * P.cd * area * np.sqrt(2.0 / P.rho_air)        # Pa/s per sqrt(Pa)
        p_choke = 0.5 * P.rho_air * P.v_max**2                # Pa, above this inflow is choked
        h = dt / P.substeps
        p = p0
        for _ in range(P.substeps):
            A2, B2, C2 = 1.0 + h * b, h * c, p + h * a
            u = (-B2 + np.sqrt(B2 * B2 + 4.0 * A2 * C2)) / (2.0 * A2)
            p_new = u * u
            if p_new > p_choke:                                # choked branch: linear in p
                p_new = (p + h * (a - k * P.cd * area * P.v_max)) / A2
            p = min(max(p_new, 0.0), P.p_max)
        return p
