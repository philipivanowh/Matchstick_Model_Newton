"""
Building blocks for matchstick scenes.
Ramp coordinates, used everywhere below: 
u = across the slope,
v = down the slope, w = out of the surface.
"""

import argparse
import math
import os

import numpy as np
import warp as wp

import newton
from matchstickMujoco import SolverMuJoCoMatchstick

OUT_DIR = os.path.join(os.path.dirname(__file__), "out")

# The slope and cubes shared by the structure field scenes (paper Fig. 3)
ANGLE_DEG = 20.0
MU, MU_T, MU_B = 0.3, 0.1, 1.0
HALF = 0.15  # cube half-size [m]
SECONDS = 3.5
CUBE_COLOR = (0.22, 0.45, 0.92)
U_RANGE, V_RANGE = (-4.0, 4.0), (-5.5, 9.0)

# Camera: stands at the foot of the slope and looks up it, so the cubes slide
# toward you. Distances are along the slope (v), across it (u) and off it (w).
CAMERA_TARGET_UV = (0.0, -2.0)  # the point on the slope you look at, and orbit around
CAMERA_BACK = 7.0  # how far further down the slope the camera stands [m]
CAMERA_UP = 4.5  # how high above the slope surface [m]
CAMERA_SIDE = 0.0  # sideways offset; try 3.0 for a slight three-quarter view [m]


def new_builder():
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.default_shape_cfg.margin = 0.0
    b.default_shape_cfg.gap = 0.0
    return b


class Ramp:
    #A static plane tilted by `angle_deg` about world x. Down-slope is +v.

    def __init__(self, builder, angle_deg, width=8.0, length=16.0, v_center=0.0):
        self.alpha = math.radians(angle_deg)
        self.q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -self.alpha)
        self.R = np.array(wp.quat_to_matrix(self.q), dtype=float).reshape(3, 3)  # columns: u, v, w
        self.origin = self.R @ np.array([0.0, v_center, 0.0])
        self.shape = builder.add_shape_plane(
            body=-1,
            xform=wp.transform(wp.vec3(*self.origin), self.q),
            width=width,
            length=length,
            cfg=newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0),
        )
        self.v_center = v_center

    def to_world(self, u, v, w=0.0):
        return self.R @ np.array([u, v, w], dtype=float)

    def to_ramp(self, p_world):
        """World points (..., 3) -> ramp (u, v, w). Ramp v is measured from the ramp origin."""
        p = np.asarray(p_world, dtype=float)
        return p @ self.R  # rows are R^T p

    def local_v(self, v):
        """Ramp v -> the plane shape's own local y (the plane is centred at v_center)."""
        return v - self.v_center

    def yaw(self, angle_rad):
        """Orientation of an object lying on the ramp, turned by `angle_rad` about the normal."""
        return wp.mul(self.q, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(angle_rad)))


def add_box(builder, ramp, u, v, hx, hy, hz, yaw=0.0, color=None):
    """A free box resting on the ramp at (u, v). hx is along u and hy along v at yaw = 0."""
    p = ramp.to_world(u, v, hz + 1.0e-4)
    body = builder.add_link(xform=wp.transform(wp.vec3(*p), ramp.yaw(yaw)))
    shape = builder.add_shape_box(body, hx=hx, hy=hy, hz=hz, color=color)
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return body, shape


def _settle_turn(mesh, rot):
    """The small extra turn that sets a mesh down flat on the convex-hull facet
    facing most nearly down, so it starts at rest on three or more points instead
    of landing on one or two and pivoting (which kicks it down the slope)."""
    import mesh_grain as mg

    v = np.asarray(mesh.vertices, dtype=float)
    full = newton.Mesh(mesh.vertices, mesh.indices, compute_inertia=False, maxhullvert=len(v))
    _, normals, _ = mg.face_geometry(full.compute_convex_hull())
    n = normals[np.argmin(normals @ rot[2])] @ rot.T  # in ramp coords
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(n, down)
    s, c = np.linalg.norm(axis), float(np.dot(n, down))
    if s < 1.0e-9:
        return np.eye(3)
    k = axis / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * K @ K  # Rodrigues: turns n onto down


def add_mesh(builder, ramp, mesh, u, v, rot=np.eye(3), settle=True, density=1000.0, color=None):
    """A free mesh body resting on the ramp at (u, v), turned by `rot`.

    `rot` is a 3x3 matrix whose columns say where the mesh's x, y, z axes point,
    in ramp (u, v, w) coordinates. With `settle`, the mesh is tipped slightly so
    it sits flat on its convex hull. Returns (body, shape).
    """
    import mesh_grain as mg

    rot = np.asarray(rot, dtype=float)
    if settle:
        rot = _settle_turn(mesh, rot) @ rot
    lowest = np.min(np.asarray(mesh.vertices, dtype=float) @ rot.T, axis=0)[2]
    p = ramp.to_world(u, v, -lowest + 1.0e-4)
    q = wp.mul(ramp.q, wp.quat_from_matrix(wp.mat33(*rot.ravel())))
    return mg.add_mesh_body(builder, mesh, wp.transform(wp.vec3(*p), q), density=density, color=color)


def add_static_box(builder, ramp, u, v, hx, hy, hz, color=None):
    p = ramp.to_world(u, v, hz)
    return builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(*p), ramp.q),
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0),
        color=color,
    )


def make_solver(model, matchstick):
    return SolverMuJoCoMatchstick(model, matchstick, iterations=100, ls_iterations=50)


 #Step the model; returns body positions, shape (frames, bodies), and times.
def simulate(model, solver, seconds, dt=1.0 / 240.0, record_every=4, viewer=None, on_frame=None, on_record=None):
   
    s0, s1, ctl = model.state(), model.state(), model.control()
    frames, times = [s0.body_q.numpy()[:, :3].copy()], [0.0]
    for i in range(int(round(seconds / dt))):
        solver.step(s0, s1, ctl, None, dt)
        s0, s1 = s1, s0
        if (i + 1) % record_every == 0:
            frames.append(s0.body_q.numpy()[:, :3].copy())
            times.append((i + 1) * dt)
            if on_record is not None:
                on_record()
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.begin_frame(times[-1])
                viewer.log_state(s0)
                if on_frame is not None:
                    on_frame(viewer, s0)
                viewer.end_frame()
    return np.array(frames), np.array(times)



    #Short line segments along the ramp's structure field, in world space (for the viewer)
def field_lines_world(ms, ramp, u_range, v_range, n_u=17, n_v=24, seg=0.22):
    uu, vv = np.meshgrid(np.linspace(*u_range, n_u), np.linspace(*v_range, n_v))
    pts = np.stack([uu.ravel(), ramp.local_v(vv.ravel()), np.zeros(uu.size)], axis=1)
    d = ms.field(ramp.shape, pts)[:, :2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    centres = np.stack([uu.ravel(), vv.ravel()], axis=1)
    a = centres - 0.5 * seg * d
    b = centres + 0.5 * seg * d
    lift = 0.003
    starts = np.array([ramp.to_world(p[0], p[1], lift) for p in a], dtype=np.float32)
    ends = np.array([ramp.to_world(p[0], p[1], lift) for p in b], dtype=np.float32)
    return wp.array(starts, dtype=wp.vec3), wp.array(ends, dtype=wp.vec3)



    #  Moves camera to see the slope better, didn't need a function but build it just in case we needed
def face_slope(viewer, ramp, target_uv=(0.0, 0.0), back=10.0, up=6.0, side=0.0):

    target = ramp.to_world(target_uv[0], target_uv[1], 0.0)
    pos = ramp.to_world(target_uv[0] + side, target_uv[1] + back, up)
    d = target - pos
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    viewer.set_camera(wp.vec3(*pos), pitch, yaw)  # keeps the viewer's own pitch/yaw in sync

    world_up = np.array([0.0, 0.0, 1.0])
    viewer._camera_request = (pos, target, world_up)  # for browsers that connect later
    ic = viewer._server.initial_camera  # what "Reset View" returns to
    ic.position = tuple(pos.tolist())
    ic.look_at = tuple(target.tolist())
    if hasattr(ic, "up"):
        ic.up = tuple(world_up.tolist())
    elif hasattr(ic, "up_direction"):
        ic.up_direction = tuple(world_up.tolist())
    for client in viewer._server.get_clients().values():
        viewer._apply_camera_to_client(client)


def row(n, spacing, v):
    """Start positions for `n` cubes in a line across the slope at height `v`."""
    return [((i - (n - 1) / 2) * spacing, v) for i in range(n)]


def cube_scene(starts):
    """The slope with one cube at each (u, v). Returns (model, ramp)."""
    b = new_builder()
    b.begin_world()
    ramp = Ramp(b, ANGLE_DEG, width=16.0, length=24.0)
    for u, v in starts:
        add_box(b, ramp, u, v, HALF, HALF, HALF, color=CUBE_COLOR)
    b.end_world()
    return b.finalize(skip_validation_joints=True), ramp


def run_viewer(model, solver, ms, ramp, seconds, draw=None):
    """`draw(viewer, state)`, if given, adds the scene's own lines every frame."""
    from newton.viewer import ViewerViser

    field = field_lines_world(ms, ramp, U_RANGE, V_RANGE) if ms.has_structure(ramp.shape) else None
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
    """Command line for a scene file. `build()` returns (model, solver, ms, ramp),
    optionally followed by a `draw(viewer, state)` for extra viewer lines.

    Without --viewer, `report(frames, times, ramp)` prints the results if given.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true", help="watch at http://localhost:8080")
    ap.add_argument("--seconds", type=float, default=60.0, help="viewer only")
    args = ap.parse_args()

    model, solver, ms, ramp, *extra = build()
    if args.viewer:
        run_viewer(model, solver, ms, ramp, args.seconds, draw=extra[0] if extra else None)
        return
    frames, times = simulate(model, solver, SECONDS)
    if report is not None:
        report(frames, times, ramp)
        return
    start, end = ramp.to_ramp(frames[0]), ramp.to_ramp(frames[-1])
    print(f"mean travel {np.mean(end[:, 1] - start[:, 1]):.2f} m, "
          f"row width {np.ptp(start[:, 0]):.2f} -> {np.ptp(end[:, 0]):.2f} m")
