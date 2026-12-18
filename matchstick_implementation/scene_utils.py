"""Shared helpers for matchstick scenes: slope, boxes, meshes, simulation and viewing.

Slope coordinates: u across, v down the fall line, w along the normal.
"""

import argparse
import math

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCoMatchstick, matchstick

# Grain-field scenes (paper Fig. 3)
ANGLE_DEG = 20.0  # slope angle [deg]
MU = 0.3  # isotropic friction (crossed grains or no grain)
MU_T = 0.1  # friction along the grain
MU_B = 1.0  # friction across the grain
HALF = 0.15  # cube half-size [m]
SECONDS = 3.5  # headless run time [s]
CUBE_COLOR = (0.22, 0.45, 0.92)
U_RANGE = (-4.0, 4.0)  # grain display extent across the slope [m]
V_RANGE = (-5.5, 9.0)  # and down the slope [m]

# Viewer camera: at the foot of the slope, looking uphill
CAMERA_TARGET_UV = (0.0, -2.0)  # look-at and orbit point on the slope
CAMERA_BACK = 7.0  # distance downhill of the target [m]
CAMERA_UP = 4.5  # height above the slope [m]
CAMERA_SIDE = 0.0  # sideways offset [m]; about 3 gives a three-quarter view


def new_builder():
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.default_shape_cfg.margin = 0.0
    b.default_shape_cfg.gap = 0.0
    return b


class Ramp:
    """Static plane tilted by angle_deg about world x, with +v downhill.
    Zero width and length make it infinite."""

    def __init__(self, builder, angle_deg, width=8.0, length=16.0, v_center=0.0):
        self.alpha = math.radians(angle_deg)
        self.q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -self.alpha)
        self.R = np.array(wp.quat_to_matrix(self.q), dtype=float).reshape(3, 3)  # columns: u, v, w
        self.v_center = v_center
        self.origin = self.R @ np.array([0.0, v_center, 0.0])
        cfg = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0)
        xform = wp.transform(wp.vec3(*self.origin), self.q)
        self.shape = builder.add_shape_plane(body=-1, xform=xform, width=width, length=length, cfg=cfg)

    def to_world(self, u, v, w=0.0):
        """Slope (u, v, w) to world."""
        return self.R @ np.array([u, v, w], dtype=float)

    def to_ramp(self, p_world):
        """World points (..., 3) to slope (u, v, w)."""
        return np.asarray(p_world, dtype=float) @ self.R

    def local_v(self, v):
        """Slope v to the plane's local y (the plane is centred at v_center)."""
        return v - self.v_center

    def yaw(self, angle_rad):
        """Orientation lying on the slope, rotated by angle_rad about its normal."""
        return wp.mul(self.q, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(angle_rad)))


def add_box(builder, ramp, u, v, hx, hy, hz, yaw=0.0, color=None):
    """Add a free box resting on the slope at (u, v); hx across, hy downhill. Returns (body, shape)."""
    p = ramp.to_world(u, v, hz + 1.0e-4)
    body = builder.add_link(xform=wp.transform(wp.vec3(*p), ramp.yaw(yaw)))
    shape = builder.add_shape_box(body, hx=hx, hy=hy, hz=hz, color=color)
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return body, shape


def _settle_turn(mesh, rot):
    """Rotation that sets the mesh on its most downward-facing convex-hull face.

    Starting on three or more contact points avoids rocking, which would kick it downhill.
    """
    import mesh_grain as mg

    whole = newton.Mesh(mesh.vertices, mesh.indices, compute_inertia=False, maxhullvert=len(mesh.vertices))
    _, hull_normals, _ = mg.face_geometry(whole.compute_convex_hull())
    n = hull_normals[np.argmin(hull_normals @ rot[2])] @ rot.T  # in slope coordinates
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(n, down)
    sin = np.linalg.norm(axis)
    cos = float(np.dot(n, down))
    if sin < 1.0e-9:
        return np.eye(3)
    k = axis / sin
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + sin * K + (1.0 - cos) * K @ K  # Rodrigues: rotate n onto down


def add_mesh(builder, ramp, mesh, u, v, rot=np.eye(3), settle=True, density=1000.0, color=None):
    """Add a free mesh body resting on the slope at (u, v). Returns (body, shape).

    rot: 3x3 whose columns are the mesh's x, y, z axes in slope (u, v, w).
    settle: tilt it slightly so it rests flat on its convex hull.
    """
    import mesh_grain as mg

    rot = np.asarray(rot, dtype=float)
    if settle:
        rot = _settle_turn(mesh, rot) @ rot
    lowest = np.min(np.asarray(mesh.vertices, dtype=float) @ rot.T, axis=0)[2]
    p = ramp.to_world(u, v, -lowest + 1.0e-4)
    q = wp.mul(ramp.q, wp.quat_from_matrix(wp.mat33(*rot.ravel())))
    return mg.add_mesh_body(builder, mesh, wp.transform(wp.vec3(*p), q), density=density, color=color)


def make_solver(model, ms):
    return SolverMuJoCoMatchstick(model, ms, iterations=100, ls_iterations=50)


def simulate(model, solver, seconds, dt=1.0 / 240.0, record_every=4, viewer=None, on_frame=None):
    """Step the model; return body positions (frames, bodies, 3) and their times.

    With a viewer, each recorded frame is drawn; on_frame(viewer, state) adds overlays.
    """
    state = model.state()
    next_state = model.state()
    control = model.control()
    frames = [state.body_q.numpy()[:, :3].copy()]
    times = [0.0]
    for i in range(int(round(seconds / dt))):
        solver.step(state, next_state, control, None, dt)
        state, next_state = next_state, state
        if (i + 1) % record_every != 0:
            continue
        frames.append(state.body_q.numpy()[:, :3].copy())
        times.append((i + 1) * dt)
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.begin_frame(times[-1])
            viewer.log_state(state)
            if on_frame is not None:
                on_frame(viewer, state)
            viewer.end_frame()
    return np.array(frames), np.array(times)


def field_lines_world(ms, ramp, u_range, v_range, n_u=17, n_v=24, seg=0.22):
    """Short grain strokes on an n_u x n_v grid, in world coordinates. Returns Warp (starts, ends)."""
    uu, vv = np.meshgrid(np.linspace(*u_range, n_u), np.linspace(*v_range, n_v))
    local = np.stack([uu.ravel(), ramp.local_v(vv.ravel()), np.zeros(uu.size)], axis=1)
    d = ms.grain_at(ramp.shape, local)[:, :2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    centres = np.stack([uu.ravel(), vv.ravel()], axis=1)
    a = centres - 0.5 * seg * d
    b = centres + 0.5 * seg * d
    lift = 0.003  # avoid z-fighting with the slope
    starts = np.array([ramp.to_world(p[0], p[1], lift) for p in a], dtype=np.float32)
    ends = np.array([ramp.to_world(p[0], p[1], lift) for p in b], dtype=np.float32)
    return wp.array(starts, dtype=wp.vec3), wp.array(ends, dtype=wp.vec3)


def grain_lines_world(ms, ramp, seeds, v_end, step=1.0):
    """Grain streamlines traced downhill from seed points (u, v), like groomer corduroy.

    Forward Euler with step length `step` [m]; a line stops where the grain vanishes or at
    v = v_end. Returns Warp (starts, ends) of the segments in world coordinates.
    """
    p = np.array(seeds, dtype=float)
    alive = np.ones(len(p), dtype=bool)
    starts, ends = [], []
    for _ in range(int(2.0 * (v_end - p[:, 1].min()) / step)):  # iteration cap for winding lines
        local = np.stack([p[:, 0], ramp.local_v(p[:, 1]), np.zeros(len(p))], axis=1)
        d = ms.grain_at(ramp.shape, local)[:, :2]
        length = np.linalg.norm(d, axis=1)
        alive &= length > 1e-9
        d = d / np.maximum(length, 1e-9)[:, None]
        d[d[:, 1] < 0.0] *= -1.0  # grain is unsigned; always head downhill
        q = p + step * d
        alive &= q[:, 1] <= v_end
        if not alive.any():
            break
        starts += [ramp.to_world(u, v, 0.003) for u, v in p[alive]]  # lifted to avoid z-fighting
        ends += [ramp.to_world(u, v, 0.003) for u, v in q[alive]]
        p = q
    starts, ends = (np.array(points, dtype=np.float32).reshape(-1, 3) for points in (starts, ends))
    return wp.array(starts, dtype=wp.vec3), wp.array(ends, dtype=wp.vec3)


def face_slope(viewer, ramp, target_uv=(0.0, 0.0), back=10.0, up=6.0, side=0.0):
    """Aim Newton's browser viewer up the slope. Uses private viewer fields."""
    target = ramp.to_world(target_uv[0], target_uv[1], 0.0)
    pos = ramp.to_world(target_uv[0] + side, target_uv[1] + back, up)
    d = target - pos
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    viewer.set_camera(wp.vec3(*pos), pitch, yaw)

    world_up = np.array([0.0, 0.0, 1.0])
    viewer._camera_request = (pos, target, world_up)  # for browsers that connect later
    start = viewer._server.initial_camera  # target of "Reset View"
    start.position = tuple(pos.tolist())
    start.look_at = tuple(target.tolist())
    if hasattr(start, "up"):
        start.up = tuple(world_up.tolist())
    elif hasattr(start, "up_direction"):
        start.up_direction = tuple(world_up.tolist())
    for client in viewer._server.get_clients().values():
        viewer._apply_camera_to_client(client)


def row(n, spacing, v):
    """Start points (u, v) for n cubes in a row across the slope at v."""
    return [((i - (n - 1) / 2) * spacing, v) for i in range(n)]


def cube_scene(starts):
    """20 deg slope with a cube at each (u, v). Returns (model, ramp)."""
    b = new_builder()
    b.begin_world()
    ramp = Ramp(b, ANGLE_DEG, width=16.0, length=24.0)
    for u, v in starts:
        add_box(b, ramp, u, v, HALF, HALF, HALF, color=CUBE_COLOR)
    b.end_world()
    return b.finalize(skip_validation_joints=True), ramp


def run_viewer(model, solver, ms, ramp, seconds, draw=None):
    """Run in Newton's browser viewer; draw(viewer, state) adds scene-specific overlays."""
    from newton.viewer import ViewerViser

    field = None
    if ms.grain_type(ramp.shape) != matchstick.GrainType.NONE:
        field = field_lines_world(ms, ramp, U_RANGE, V_RANGE)
    viewer = ViewerViser(port=8080)
    viewer.set_model(model)
    face_slope(viewer, ramp, target_uv=CAMERA_TARGET_UV, back=CAMERA_BACK, up=CAMERA_UP, side=CAMERA_SIDE)
    print("open http://localhost:8080  (Ctrl+C to stop)", flush=True)

    def on_frame(v, state):
        if field is not None:
            v.log_lines("structure_field", field[0], field[1], (0.85, 0.35, 0.35))
        if draw is not None:
            draw(v, state)

    simulate(model, solver, seconds, viewer=viewer, on_frame=on_frame)
    viewer.close()


def run_scene(build, report=None):
    """Command-line entry point for a scene: print results, or watch with --viewer.

    build() returns (model, solver, ms, ramp), optionally followed by draw(viewer, state).
    report(frames, times, ramp), if given, prints the results.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true", help="watch at http://localhost:8080")
    ap.add_argument("--seconds", type=float, default=60.0, help="viewer only")
    args = ap.parse_args()

    model, solver, ms, ramp, *extra = build()
    if args.viewer:
        draw = extra[0] if extra else None
        run_viewer(model, solver, ms, ramp, args.seconds, draw=draw)
        return
    frames, times = simulate(model, solver, SECONDS)
    if report is not None:
        report(frames, times, ramp)
        return
    start = ramp.to_ramp(frames[0])
    end = ramp.to_ramp(frames[-1])
    travel = np.mean(end[:, 1] - start[:, 1])
    print(f"mean travel {travel:.2f} m, row width {np.ptp(start[:, 0]):.2f} -> {np.ptp(end[:, 0]):.2f} m")
