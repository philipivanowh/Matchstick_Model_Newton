"""Run a scene in Docker and stream it live to live_view.py (Polyscope) on the Mac.

    ./run.sh my_research/live_scene.py suzanne --viewer     (or ./suzanne.sh live suzanne)

The scene is any file in my_research/ with a build(). --viewer only makes run.sh
open port 8080. The shapes are sent once; then each frame sends only body poses
and contacts. The viewer can send back new friction values for a slope, or ask to
put the bodies back where they started. The simulation plays no faster than real time.
"""

import argparse
import importlib
import select
import time

import numpy as np

import newton
import polylink
import scene_utils as su

DT = 1.0 / 240.0  # solver time step [s], as in scene_utils.simulate
PLANE_SIZE = 40.0  # how big to draw a plane that is infinite in the simulation [m]


def shape_triangles(model, s):
    """(vertices, triangles) of shape s in its own frame, or None for shape types we skip."""
    kind = newton.GeoType(int(model.shape_type.numpy()[s]))
    sx, sy, sz = (float(x) for x in model.shape_scale.numpy()[s])
    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        mesh = model.shape_source[s]  # the newton.Mesh given to add_shape_mesh
        vertices = np.asarray(mesh.vertices) * (sx, sy, sz)
        return vertices, np.asarray(mesh.indices).reshape(-1, 3)
    if kind == newton.GeoType.PLANE:  # scale = (width, length, 0); 0 = infinite
        mesh = newton.Mesh.create_plane(sx or PLANE_SIZE, sy or PLANE_SIZE, compute_inertia=False)
    elif kind == newton.GeoType.BOX:  # scale = half sizes
        mesh = newton.Mesh.create_box(sx, sy, sz, duplicate_vertices=True, compute_inertia=False)
    elif kind == newton.GeoType.SPHERE:  # scale = (radius, -, -)
        mesh = newton.Mesh.create_sphere(sx, compute_inertia=False)
    elif kind == newton.GeoType.CAPSULE:  # scale = (radius, half height, -)
        mesh = newton.Mesh.create_capsule(sx, sy, up_axis=newton.Axis.Z, compute_inertia=False)
    else:
        print(f"  not drawing shape {s}: {kind.name}")
        return None
    return np.asarray(mesh.vertices), np.asarray(mesh.indices).reshape(-1, 3)


def shape_grain(ms, s, scale):
    """Unit grain per vertex of shape s, as the solver blends it, or None if it has none."""
    if s not in ms._mesh_grain:  # set with ms.set_mesh_grain
        return None
    grain = ms._mesh_grain[s] * scale  # directions stretch with the shape's scale, as in the solver
    length = np.linalg.norm(grain, axis=1, keepdims=True)
    return np.where(length > 1e-9, grain / np.maximum(length, 1e-9), 0.0)


def slope_strokes(ms, slopes):
    """The grain strokes Newton's browser viewer draws, for every slope that has grain.
    A slope may say where to draw them (u_range, v_range, field_grid)."""
    starts = []
    ends = []
    for slope in slopes:
        if slope is None or not ms.has_structure(slope.shape):
            continue
        u_range = getattr(slope, "u_range", su.U_RANGE)
        v_range = getattr(slope, "v_range", su.V_RANGE)
        n_u, n_v = getattr(slope, "field_grid", (17, 24))
        start, end = su.field_lines_world(ms, slope, u_range, v_range, n_u=n_u, n_v=n_v)
        starts.append(start.numpy())
        ends.append(end.numpy())
    return starts, ends


def scene_message(model, ms, slopes):
    """Sent once: each shape's triangles, colour and grain, where it sits, and the slope strokes."""
    msg = {
        "shape_body": model.shape_body.numpy(),  # body of each shape, -1 = static
        "shape_xform": model.shape_transform.numpy(),  # shape in its body's frame (static: in the world)
    }
    if model.shape_color is None:
        colors = np.full((model.shape_count, 3), 0.7)  # grey
    else:
        colors = model.shape_color.numpy()
    scales = model.shape_scale.numpy()
    for s in range(model.shape_count):
        triangles = shape_triangles(model, s)
        if triangles is None:
            continue
        msg[f"verts_{s}"], msg[f"faces_{s}"] = triangles
        msg[f"color_{s}"] = colors[s]
        grain = shape_grain(ms, s, scales[s])
        if grain is not None:
            msg[f"grain_{s}"] = grain  # one direction per vertex
    starts, ends = slope_strokes(ms, slopes)
    if starts:
        msg["field_start"] = np.concatenate(starts)
        msg["field_end"] = np.concatenate(ends)
    tunable = [slope for slope in slopes if slope is not None and hasattr(slope, "box_body")]
    if tunable:  # slopes whose friction the viewer may change (slide_angle.py)
        msg["slope_shape"] = np.array([slope.shape for slope in tunable])
        msg["slope_box"] = np.array([slope.box_body for slope in tunable])  # the body resting on it
        msg["slope_tilt"] = np.array([slope.angle_deg for slope in tunable])  # [deg]
        msg["slope_grain"] = np.array([np.nan if slope.phi is None else slope.phi for slope in tunable])  # [deg]
        msg["slope_friction"] = np.array([ms.friction(slope.shape) for slope in tunable])  # (mu, mu_t, mu_b)
    return msg


def frame_message(time, state, solver):
    """Sent every frame: body poses (x, y, z, qx, qy, qz, qw), and the contacts just used."""
    n = 0 if solver is None else int(solver.mjw_data.nacon.numpy()[0])  # rows past n are stale
    msg = {"time": np.array(time), "body_q": state.body_q.numpy()}
    if n == 0:
        msg["contact_pos"] = np.zeros((0, 3))
        msg["contact_grain"] = np.zeros((0, 3))
        msg["contact_mu"] = np.zeros((0, 2))
        return msg
    c = solver.mjw_data.contact
    msg["contact_pos"] = c.pos.numpy()[:n]  # world position
    msg["contact_grain"] = c.frame.numpy()[:n, 1]  # row 1 = easy direction t
    msg["contact_mu"] = c.friction.numpy()[:n, :2]  # (mu_t, mu_b)
    return msg


def read_viewer(sock, ms):
    """Apply what the viewer sent since the last step, without waiting.
    Returns True if it asked to put the bodies back where they started."""
    restart = False
    while select.select([sock], [], [], 0)[0]:
        msg = polylink.recv(sock)
        if "reset" in msg:
            restart = True
        if "shape" in msg:
            mu, mu_t, mu_b = (float(x) for x in msg["friction"])
            ms.set_friction(int(msg["shape"]), mu, mu_t, mu_b)
    return restart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", help="scene file in my_research/ without .py, e.g. suzanne")
    ap.add_argument("--seconds", type=float, default=600.0, help="simulated time to run")
    ap.add_argument("--fps", type=int, default=60, help="frames sent per simulated second")
    ap.add_argument("--port", type=int, default=polylink.PORT)
    ap.add_argument("--viewer", action="store_true", help="ignored; makes run.sh open the port")
    args = ap.parse_args()

    model, solver, ms, *rest = importlib.import_module(args.scene).build()
    slopes = rest[0] if rest else None  # build() returns its slope (or a list of slopes) 4th
    if not isinstance(slopes, (list, tuple)):
        slopes = [slopes]
    every = max(1, round(1.0 / (args.fps * DT)))  # solver steps between frames sent
    steps = int(round(args.seconds / DT))  # how many solver steps to run

    sock = polylink.wait_for_viewer(args.port)
    control = model.control()

    def start_over():
        """Every body back where it started, and the clock back to 0."""
        state = model.state()
        polylink.send(sock, **frame_message(0.0, state, None))  # before the first step: no contacts
        return state, model.state(), 0, time.time()

    try:
        polylink.send(sock, **scene_message(model, ms, slopes))
        state, next_state, step, started = start_over()
        while step < steps:
            solver.step(state, next_state, control, None, DT)
            state, next_state = next_state, state
            step += 1
            if step % every == 0:
                polylink.send(sock, **frame_message(step * DT, state, solver))
                ahead = step * DT - (time.time() - started)  # how far the simulation is ahead of the clock [s]
                if ahead > 0:
                    time.sleep(ahead)
            if read_viewer(sock, ms):  # the viewer pressed "reset"
                state, next_state, step, started = start_over()
        print("finished the requested time", flush=True)
    except ConnectionError:  # includes BrokenPipeError: the viewer window was closed
        print("the viewer closed; stopping", flush=True)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
