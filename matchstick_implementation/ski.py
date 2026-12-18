"""Slalom game driven by matchstick friction.

    ./play.sh live ski             play in Polyscope (left/right arrows turn the skis)

Each ski has grain along its length: low friction along it (mu_t), high across it (mu_b).
Turning the skis redirects that grip, which is what steers the skier. With isotropic
friction (mu_t = mu_b) turning has no effect, as the second autopilot run shows.

The slope's grain comes from a procedural texture whose texels hold
(grain u, grain v, material id), the same layout as the .bin texture files:

    groomed   on the piste; grain follows the piste
    powder    off the piste; no grain, slower
    ice       patches on the piste; very little lateral grip

The piste follows x = A sin(2 pi (y - y0) / L) with a gate at each bend. Skis aligned with
the piste's grain carve fast; skis across it get the isotropic mu and slow down
(paper Eq. 5: d = 0 when crossed).
"""

import math

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCoMatchstick, matchstick

import scene_utils as su

DT = 1.0 / 60.0  # time step [s], also read by live_scene.py; ~15 ms per step keeps up with real time

# Slope, in slope coordinates: x across, y down the fall line [m]
ANGLE_DEG = 15.0
SLOPE_WIDTH = 80.0  # texture extent [m]; piste in the middle, powder around it
SLOPE_LENGTH = 240.0
TEXELS_PER_M = 4

# Piste and gates
PISTE_A = 6.0  # lateral amplitude [m]
PISTE_L = 40.0  # wavelength [m]
PISTE_HALF_WIDTH = 5.0
START_Y = -110.0
FINISH_Y = 100.0
PISTE_Y0 = START_Y  # centred at the start, so a straight run misses every gate
GATE_HALF_WIDTH = 2.0  # max distance from the gate centre to count as passed [m]
ICE_RADIUS = 2.5

# Surfaces: material id -> (name, (mu, mu_t, mu_b), colour)
GROOMED, POWDER, ICE = 0, 1, 2
SURFACES = {
    GROOMED: ("groomed piste", (0.35, 0.04, 0.9), (0.96, 0.96, 0.98)),
    POWDER: ("powder", (0.5, 0.15, 1.2), (0.68, 0.78, 0.95)),
    ICE: ("ice", (0.05, 0.02, 0.12), (0.35, 0.72, 0.92)),
}

# Skier (single rigid body)
SKI_HALF = (0.85, 0.05, 0.015)  # half length, half width, half thickness [m]
STANCE = 0.15  # lateral offset of each ski [m]
MASS = 75.0  # [kg]
INERTIA = (8.0, 8.0, 4.0)  # roll, pitch, yaw [kg m^2]
DRAG = 0.7  # air drag F = -DRAG |v| v [kg/m]; ~15 m/s top speed on the piste
TURN_RATE = math.radians(120.0)  # target heading rate from the arrow keys [rad/s]
TWIST_P = 1500.0  # heading controller gain [N m/rad]
TWIST_D = 150.0  # heading controller damping [N m s/rad]
LOOK_AHEAD = 3.0  # autopilot aim distance [m]
MAX_HEADING = math.radians(90.0)  # never point uphill; also prevents wind-up
LEAN_TIME = 0.2  # smoothing of the shown lean into turns [s]
MAX_LEAN = math.radians(40.0)  # largest shown lean


def piste_centre(y):
    """Piste centre-line x at y, and its slope dx/dy."""
    w = 2.0 * math.pi / PISTE_L
    return PISTE_A * np.sin(w * (y - PISTE_Y0)), PISTE_A * w * np.cos(w * (y - PISTE_Y0))


def gates():
    """Gate centres (x, y), one at each bend between start and finish."""
    ys = np.arange(PISTE_Y0 + PISTE_L / 4, FINISH_Y - 5.0, PISTE_L / 2)
    return [(float(piste_centre(y)[0]), float(y)) for y in ys]


def ice_patches():
    """Ice patch centres (x, y): every other centre-line crossing, between gates."""
    ys = np.arange(PISTE_Y0 + PISTE_L, FINISH_Y - 5.0, PISTE_L)
    return [(0.0, float(y)) for y in ys]


def piste(u, v):
    """Procedural texture: (u, v) in [0, 1] -> (grain u, grain v, material id)."""
    x = (u - 0.5) * SLOPE_WIDTH  # texel position on the slope [m]
    y = (v - 0.5) * SLOPE_LENGTH
    centre, dx_dy = piste_centre(y)
    on_piste = np.abs(x - centre) < PISTE_HALF_WIDTH
    on_ice = np.zeros_like(on_piste)
    for ix, iy in ice_patches():
        on_ice |= on_piste & ((x - ix) ** 2 + (y - iy) ** 2 < ICE_RADIUS**2)
    material = np.where(on_ice, ICE, np.where(on_piste, GROOMED, POWDER))
    # Grain (dx/dy, 1) along the piste, converted from metres to texture units
    grain_u = np.where(on_piste, dx_dy / SLOPE_WIDTH, 0.0)
    grain_v = np.where(on_piste, 1.0 / SLOPE_LENGTH, 0.0)
    return grain_u, grain_v, material


def slope_drawing(step=0.5):
    """Grid over the textured area, coloured by surface, for the viewer."""
    xs = np.arange(-SLOPE_WIDTH / 2, SLOPE_WIDTH / 2 + step, step)
    ys = np.arange(-SLOPE_LENGTH / 2, SLOPE_LENGTH / 2 + step, step)
    x, y = (a.ravel() for a in np.meshgrid(xs, ys))
    verts = np.stack([x, y, np.zeros_like(x)], axis=1)
    nx = len(xs)
    i = np.arange(len(ys) - 1)[:, None] * nx + np.arange(nx - 1)[None, :]
    i = i.ravel()
    faces = np.concatenate([np.stack([i, i + 1, i + nx + 1], 1), np.stack([i, i + nx + 1, i + nx], 1)])
    material = piste(x / SLOPE_WIDTH + 0.5, y / SLOPE_LENGTH + 0.5)[2]
    colors = np.array([SURFACES[int(m)][2] for m in material])
    return verts, faces, colors


def add_stick(builder, body, start, end, radius, cfg, color):
    """Capsule from start to end in the body frame (an arm or a pole)."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    along = (end - start) / np.linalg.norm(end - start)
    up = np.array([0.0, 0.0, 1.0])  # capsule axis
    axis = np.cross(up, along)
    q = wp.quat_from_axis_angle(wp.vec3(*(axis / np.linalg.norm(axis))), float(np.arccos(np.dot(up, along))))
    builder.add_shape_capsule(body, xform=wp.transform(wp.vec3(*(0.5 * (start + end))), q), radius=radius,
                              half_height=0.5 * np.linalg.norm(end - start), cfg=cfg, color=color)


def add_skier(builder, ramp, x, y, heading):
    """Add the skier as one free body: two colliding skis plus a visual-only upper body (one tall
    capsule with a black box for an eye, capsule arms and poles). The upper body is fixed to the
    same body as the skis; the viewer only tilts it to show the lean (SkiRun.lean).
    Body frame: x along the skis (forward), y left, z up. Returns (body, skis, upper body)."""
    cfg_ski = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0)
    cfg_show = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    p = ramp.to_world(x, y, SKI_HALF[2] + 1.0e-3)
    q = ramp.yaw(math.pi / 2 - heading)  # skis along body x
    # Centre of mass at ski level so carving can't tip the skier over (a gameplay simplification)
    inertia = wp.mat33(*np.diag(INERTIA).ravel())
    body = builder.add_link(xform=wp.transform(wp.vec3(*p), q), mass=MASS, com=wp.vec3(0.0), inertia=inertia,
                            lock_inertia=True)
    skis = [
        builder.add_shape_box(body, xform=wp.transform(wp.vec3(0.0, side * STANCE, 0.0), wp.quat_identity()),
                              hx=SKI_HALF[0], hy=SKI_HALF[1], hz=SKI_HALF[2], cfg=cfg_ski, color=(0.15, 0.15, 0.2))
        for side in (-1.0, 1.0)
    ]
    first = builder.shape_count  # every shape from here on is the upper body
    # One tall capsule from 0.12 m to 1.36 m, with a black visor across the front as the eye
    builder.add_shape_capsule(body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.74), wp.quat_identity()),
                              radius=0.2, half_height=0.42, cfg=cfg_show, color=(0.85, 0.15, 0.15))
    builder.add_shape_box(body, xform=wp.transform(wp.vec3(0.19, 0.0, 1.08), wp.quat_identity()),
                          hx=0.03, hy=0.11, hz=0.045, cfg=cfg_show, color=(0.02, 0.02, 0.03))
    for side in (-1.0, 1.0):
        shoulder, hand, pole_tip = (0.0, side * 0.17, 0.9), (0.35, side * 0.32, 0.55), (-0.65, side * 0.4, 0.0)
        add_stick(builder, body, shoulder, hand, 0.05, cfg_show, (0.7, 0.1, 0.1))  # arm
        add_stick(builder, body, hand, pole_tip, 0.012, cfg_show, (0.75, 0.75, 0.8))  # pole
    upper = list(range(first, builder.shape_count))
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    return body, skis, upper


def add_gate(builder, ramp, x, y, color):
    """Add a gate: two visual-only poles."""
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    for side in (-1.0, 1.0):
        p = ramp.to_world(x + side * GATE_HALF_WIDTH, y, 0.9)
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(*p), ramp.q), hx=0.04, hy=0.04, hz=0.9, cfg=cfg,
                              color=color)


class SkiRun:
    """One run down the course: steers the skis toward a target heading, applies drag,
    and tracks time and gates."""

    def __init__(self, ramp, body):
        self.ramp = ramp
        self.body = body
        self.gates = gates()
        self.reset()

    def reset(self):
        self.target = math.atan(piste_centre(START_Y)[1])  # along the piste
        self.time = 0.0
        self.next_gate = 0
        self.passed = 0
        self.finish_time = None
        self.off_slope = False
        self.lean = 0.0  # shown tilt of the upper body about the skis [rad]; positive leans right

    def where(self, state):
        """Skier position (x, y) on the slope, ski heading from the fall line [rad], and velocity."""
        q = state.body_q.numpy()[self.body]
        qd = state.body_qd.numpy()[self.body]
        x, y, _ = self.ramp.to_ramp(q[:3])
        qx, qy, qz, qw = q[3:]
        ski = (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qz * qw), 2 * (qx * qz - qy * qw))  # body x in world
        ski_x, ski_y, _ = self.ramp.to_ramp(ski)
        return x, y, math.atan2(ski_x, ski_y), qd

    def autopilot(self, x, y):
        """Heading toward the piste centre LOOK_AHEAD metres downhill."""
        aim_x = float(piste_centre(y + LOOK_AHEAD)[0])
        return float(np.clip(math.atan2(aim_x - x, LOOK_AHEAD), -MAX_HEADING, MAX_HEADING))

    def control(self, state, dt, keys=None):
        """Per-step update: target heading (arrow keys, or autopilot if keys is None),
        heading torque, drag and gate scoring."""
        x, y, heading, qd = self.where(state)
        self.off_slope = abs(x) > SLOPE_WIDTH / 2 or abs(y) > SLOPE_LENGTH / 2  # live_scene.py restarts the run
        if keys is None:
            self.target = self.autopilot(x, y)
        else:
            left, right = keys
            self.target += TURN_RATE * dt * (right - left)  # right arrow turns toward +x
            self.target = float(np.clip(self.target, -MAX_HEADING, MAX_HEADING))
        error = (self.target - heading + math.pi) % (2.0 * math.pi) - math.pi
        normal = self.ramp.R[:, 2]
        heading_rate = -float(np.dot(qd[3:], normal))  # heading increases about -normal
        # Lean into the turn (display only): tilt the upper body until it balances the sideways pull
        speed_u, speed_v, _ = self.ramp.to_ramp(qd[:3])
        forward = speed_u * math.sin(heading) + speed_v * math.cos(heading)  # speed along the skis
        sideways = -forward * heading_rate  # turning acceleration toward the skier's left
        lean = -math.atan2(sideways, 9.81 * math.cos(math.radians(ANGLE_DEG)))
        lean = float(np.clip(lean, -MAX_LEAN, MAX_LEAN))
        self.lean += (lean - self.lean) * min(1.0, dt / LEAN_TIME)
        twist = -normal * (TWIST_P * error - TWIST_D * heading_rate)
        v = qd[:3]
        drag = -DRAG * np.linalg.norm(v) * v
        forces = np.zeros((len(state.body_q), 6), dtype=np.float32)
        forces[self.body] = np.concatenate([drag, twist])
        state.body_f.assign(forces)

        if self.finish_time is None:
            self.time += dt
            if self.next_gate < len(self.gates) and y >= self.gates[self.next_gate][1]:
                self.passed += abs(x - self.gates[self.next_gate][0]) <= GATE_HALF_WIDTH
                self.next_gate += 1
            if y >= FINISH_Y:
                self.finish_time = self.time

    def status(self, state):
        """Status lines for the viewer panel."""
        x, y, heading, qd = self.where(state)
        material = int(piste(x / SLOPE_WIDTH + 0.5, y / SLOPE_LENGTH + 0.5)[2])
        name, (mu, mu_t, mu_b), _ = SURFACES[material]
        lines = [
            f"time {self.time:5.1f} s   speed {np.linalg.norm(qd[:3]) * 3.6:4.0f} km/h",
            f"gates: {self.passed} passed, {self.next_gate - self.passed} missed, "
            f"{len(self.gates) - self.next_gate} to go",
            f"under the skis: {name} (mu {mu}, mu_t {mu_t}, mu_b {mu_b})",
            f"skis {math.degrees(heading):+4.0f} deg from the fall line",
        ]
        if self.finish_time is not None:
            lines.append(f"FINISHED in {self.finish_time:.1f} s, {self.passed} of {len(self.gates)} gates")
        return lines


def build(round_friction=False):
    """Course plus a skier at the start.

    round_friction=True gives every surface isotropic friction equal to its mu_t, for comparison.
    """
    builder = su.new_builder()
    ramp = su.Ramp(builder, ANGLE_DEG, width=0.0, length=0.0)
    for k, (x, y) in enumerate(gates()):
        add_gate(builder, ramp, x, y, (0.9, 0.1, 0.1) if k % 2 == 0 else (0.1, 0.25, 0.9))
    body, skis, upper = add_skier(builder, ramp, float(piste_centre(START_Y)[0]), START_Y,
                           math.atan(piste_centre(START_Y)[1]))
    model = builder.finalize(skip_validation_joints=True)

    ms = matchstick.Matchstick(model, mu=0.35, mu_t=0.04, mu_b=0.9)
    texture = matchstick.grain_texture_from_function(
        piste, int(SLOPE_WIDTH * TEXELS_PER_M), int(SLOPE_LENGTH * TEXELS_PER_M)
    )
    ms.set_texture_grain(ramp.shape, texture, size=(SLOPE_WIDTH, SLOPE_LENGTH))
    for material, (_, (mu, mu_t, mu_b), _) in SURFACES.items():
        if round_friction:
            mu, mu_b = mu_t, mu_t
        ms.set_material(material, mu, mu_t, mu_b)
    for ski in skis:
        ms.set_grain(ski, matchstick.GrainType.CONSTANT, direction=(1.0, 0.0, 0.0))  # along the ski

    # Display data for live_scene.py and live_view.py
    ramp.draw_mesh = slope_drawing()
    ramp.v_range = (START_Y - 5.0, FINISH_Y + 5.0)
    top = ramp.v_range[0]  # streamline seeds 1 m apart across the top of the piste
    ramp.grain_seeds = [(float(piste_centre(top)[0]) + dx, top) for dx in np.arange(-4.5, 5.0, 1.0)]
    ramp.follow_body = body
    ramp.lean_shapes = upper  # the viewer tilts these by SkiRun.lean
    ramp.stroke_scale = 8.0  # large enough to read from the chase camera

    # 16 contact slots is plenty: each ski touches the snow at about 4 corners
    solver = SolverMuJoCoMatchstick(model, ms, max_contacts=16, iterations=100, ls_iterations=50)
    return model, solver, ms, ramp, SkiRun(ramp, body)


def autopilot_run(round_friction, seconds=80.0):
    """Run the course on autopilot. Returns the SkiRun and the (x, y) path sampled every 0.5 s."""
    model, solver, _, _, run = build(round_friction)
    state, next_state, control = model.state(), model.state(), model.control()
    path = []
    for i in range(int(seconds / DT)):
        run.control(state, DT)
        solver.step(state, next_state, control, None, DT)
        state, next_state = next_state, state
        x, y, _, _ = run.where(state)
        if i % int(0.5 / DT) == 0:
            path.append((x, y))
        if run.finish_time is not None:
            break
    return run, np.array(path)


def main():
    print(f"{len(gates())} gates over {FINISH_Y - START_Y:.0f} m of a {ANGLE_DEG:.0f} deg slope; "
          "the autopilot follows the piste")
    print(f"{'friction':>22}{'gates':>8}{'time [s]':>10}{'sideways range [m]':>20}")
    for round_friction in (False, True):
        run, path = autopilot_run(round_friction)
        label = "round (mu = mu_t)" if round_friction else "matchstick"
        time = f"{run.finish_time:.1f}" if run.finish_time is not None else "-"
        print(f"{label:>22}{run.passed:>5}/{len(run.gates):<2}{time:>10}{np.ptp(path[:, 0]):20.1f}")
    print(f"the piste swings {PISTE_A:.0f} m to each side ({2 * PISTE_A:.0f} m range); "
          "round friction cannot follow it")


if __name__ == "__main__":
    main()
