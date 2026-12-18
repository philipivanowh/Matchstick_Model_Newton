"""
Building blocks for matchstick scenes.
Ramp coordinates, used everywhere below: 
u = across the slope,
v = down the slope, w = out of the surface.
"""

import math
import os

import numpy as np
import warp as wp

import newton
OUT_DIR = os.path.join(os.path.dirname(__file__), "out")


def new_builder():
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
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
                    on_frame(viewer)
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
