"""Stream a scene from Docker to live_view.py (Polyscope) on the host.

    ./run.sh matchstick_implementation/live_scene.py suzanne --viewer     (or ./play.sh live suzanne)

The scene is any module in matchstick_implementation/ with a build() function. Geometry is sent once,
then body poses and contacts every frame. The viewer can send back friction changes,
held arrow keys and reset requests. Playback is capped at real time.

A scene may define DT, and build() may return a fifth item (e.g. ski.py's SkiRun) with
control(state, dt, keys), status(state) and reset(); control() runs before every step.
If that item sets off_slope, the run starts over.
"""

import argparse
import importlib
import select
import time

import numpy as np

import newton
from newton.solvers import matchstick

import polylink
import scene_utils as su

DT = 1.0 / 240.0  # default time step [s]; scenes may override
PLANE_SIZE = 40.0  # display size for infinite planes [m]


def shape_triangles(model, s):
    """Return (vertices, triangles) of shape s in its local frame, or None if unsupported."""
    kind = newton.GeoType(int(model.shape_type.numpy()[s]))
    sx, sy, sz = (float(x) for x in model.shape_scale.numpy()[s])
    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        mesh = model.shape_source[s]
        vertices = np.asarray(mesh.vertices) * (sx, sy, sz)
        return vertices, np.asarray(mesh.indices).reshape(-1, 3)
    if kind == newton.GeoType.PLANE:  # scale: (width, length), 0 = infinite
        mesh = newton.Mesh.create_plane(sx or PLANE_SIZE, sy or PLANE_SIZE, compute_inertia=False)
    elif kind == newton.GeoType.BOX:  # scale: half extents
        mesh = newton.Mesh.create_box(sx, sy, sz, duplicate_vertices=True, compute_inertia=False)
    elif kind == newton.GeoType.SPHERE:  # scale[0]: radius
        return weld(newton.Mesh.create_sphere(sx, compute_inertia=False))
    elif kind == newton.GeoType.CAPSULE:  # scale: (radius, half height)
        return weld(newton.Mesh.create_capsule(sx, sy, up_axis=newton.Axis.Z, compute_inertia=False))
    else:
        print(f"  not drawing shape {s}: {kind.name}")
        return None
    return np.asarray(mesh.vertices), np.asarray(mesh.indices).reshape(-1, 3)


def weld(mesh):
    """Merge repeated vertices and drop zero-area triangles of a generated sphere or capsule.

    Newton repeats each pole vertex once per segment; the zero-area triangles there have no
    normal and draw as dark dots under smooth shading.
    """
    vertices, inverse = np.unique(np.round(np.asarray(mesh.vertices, dtype=float), 7), axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[np.asarray(mesh.indices).reshape(-1, 3)]
    a, b, c = triangles.T
    return vertices, triangles[(a != b) & (b != c) & (a != c)]


def shape_grain(ms, s, vertices):
    """Return the unit grain at each vertex of mesh shape s, or None."""
    if ms.grain_type(s) != matchstick.GrainType.MESH:
        return None
    grain = ms.grain_at(s, vertices)
    length = np.linalg.norm(grain, axis=1, keepdims=True)
    return np.where(length > 1e-9, grain / np.maximum(length, 1e-9), 0.0)


def slope_strokes(ms, slopes):
    """Return (starts, ends) of the grain lines drawn on each slope.

    Slopes with grain_seeds (ski.py) get streamlines; others get short strokes on a grid.
    Optional slope attributes u_range, v_range and field_grid control placement.
    """
    starts = []
    ends = []
    for slope in slopes:
        if slope is None or ms.grain_type(slope.shape) == matchstick.GrainType.NONE:
            continue
        u_range = getattr(slope, "u_range", su.U_RANGE)
        v_range = getattr(slope, "v_range", su.V_RANGE)
        if hasattr(slope, "grain_seeds"):
            lines = su.grain_lines_world(ms, slope, slope.grain_seeds, v_range[1])
        else:
            n_u, n_v = getattr(slope, "field_grid", (17, 24))
            lines = su.field_lines_world(ms, slope, u_range, v_range, n_u=n_u, n_v=n_v)
        start, end = (a.numpy() for a in lines)
        has_grain = np.linalg.norm(end - start, axis=1) > 1e-6  # skip grainless points
        starts.append(start[has_grain])
        ends.append(end[has_grain])
    return starts, ends


def scene_message(model, ms, slopes):
    """Build the one-time scene message: shape geometry, colours, grain and slope strokes."""
    msg = {
        "shape_body": model.shape_body.numpy(),  # -1 = static
        "shape_xform": model.shape_transform.numpy(),  # relative to the body, or world if static
    }
    if model.shape_color is None:
        colors = np.full((model.shape_count, 3), 0.7)  # grey
    else:
        colors = model.shape_color.numpy()
    for s in range(model.shape_count):
        triangles = shape_triangles(model, s)
        if triangles is None:
            continue
        msg[f"verts_{s}"], msg[f"faces_{s}"] = triangles
        msg[f"color_{s}"] = colors[s]
        grain = shape_grain(ms, s, triangles[0])
        if grain is not None:
            msg[f"grain_{s}"] = grain  # per vertex
    starts, ends = slope_strokes(ms, slopes)
    if starts:
        msg["field_start"] = np.concatenate(starts)
        msg["field_end"] = np.concatenate(ends)
    for slope in slopes:
        if slope is not None and hasattr(slope, "draw_mesh"):  # custom slope mesh (ski.py)
            s = slope.shape
            msg[f"verts_{s}"], msg[f"faces_{s}"], msg[f"vcolor_{s}"] = slope.draw_mesh
        if slope is not None and hasattr(slope, "stroke_scale"):  # larger strokes for large scenes
            msg["stroke_scale"] = np.array(slope.stroke_scale)
        if slope is not None and hasattr(slope, "follow_body"):  # chase camera target
            msg["follow_body"] = np.array(slope.follow_body)
            msg["slope_down"] = slope.R[:, 1]  # fall line, world frame
            msg["slope_normal"] = slope.R[:, 2]
        if slope is not None and hasattr(slope, "lean_shapes"):  # shapes the viewer tilts by the game's lean
            msg["lean_shapes"] = np.array(slope.lean_shapes)
    tunable = [slope for slope in slopes if slope is not None and hasattr(slope, "box_body")]
    if tunable:  # friction editable from the viewer (slide_angle.py)
        msg["slope_shape"] = np.array([slope.shape for slope in tunable])
        msg["slope_box"] = np.array([slope.box_body for slope in tunable])  # body resting on each slope
        msg["slope_tilt"] = np.array([slope.angle_deg for slope in tunable])  # [deg]
        msg["slope_grain"] = np.array([np.nan if slope.phi is None else slope.phi for slope in tunable])  # [deg]
        msg["slope_friction"] = np.array([ms.friction(slope.shape) for slope in tunable])  # (mu, mu_t, mu_b)
    return msg


def frame_message(time, state, solver, game=None):
    """Build a per-frame message: body poses (x, y, z, qx, qy, qz, qw), active contacts
    and, if present, the game status."""
    n = 0 if solver is None else int(solver.mjw_data.nacon.numpy()[0])  # rows past n are stale
    msg = {"time": np.array(time), "body_q": state.body_q.numpy()}
    if game is not None:
        msg["status"] = np.array(game.status(state))
        if hasattr(game, "lean"):
            msg["lean"] = np.array(game.lean)
    if n == 0:
        msg["contact_pos"] = np.zeros((0, 3))
        msg["contact_grain"] = np.zeros((0, 3))
        msg["contact_mu"] = np.zeros((0, 2))
        return msg
    c = solver.mjw_data.contact
    msg["contact_pos"] = c.pos.numpy()[:n]
    msg["contact_grain"] = c.frame.numpy()[:n, 1]  # row 1: grain direction t
    msg["contact_mu"] = c.friction.numpy()[:n, :2]  # (mu_t, mu_b)
    return msg


def read_viewer(sock, ms, keys):
    """Apply pending viewer messages without blocking. Updates `keys` in place;
    returns True if a reset was requested."""
    restart = False
    while select.select([sock], [], [], 0)[0]:
        msg = polylink.recv(sock)
        if "reset" in msg:
            restart = True
        if "keys" in msg:
            keys[:] = msg["keys"]  # (left, right), 1 = held
        if "shape" in msg:
            mu, mu_t, mu_b = (float(x) for x in msg["friction"])
            ms.set_friction(int(msg["shape"]), mu, mu_t, mu_b)
    return restart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", help="scene file in matchstick_implementation/ without .py, e.g. suzanne")
    ap.add_argument("--seconds", type=float, default=600.0, help="simulated time to run")
    ap.add_argument("--fps", type=int, default=60, help="frames sent per simulated second")
    ap.add_argument("--port", type=int, default=polylink.PORT)
    ap.add_argument("--viewer", action="store_true", help="ignored; makes run.sh open the port")
    args = ap.parse_args()

    scene = importlib.import_module(args.scene)
    model, solver, ms, *rest = scene.build()
    slopes = rest[0] if rest else None  # 4th item: a slope or a list of slopes
    if not isinstance(slopes, (list, tuple)):
        slopes = [slopes]
    game = rest[1] if len(rest) > 1 and hasattr(rest[1], "control") else None
    dt = getattr(scene, "DT", DT)
    every = max(1, round(1.0 / (args.fps * dt)))  # solver steps per sent frame
    steps = int(round(args.seconds / dt))
    keys = np.zeros(2)  # (left, right) arrow keys

    sock = polylink.wait_for_viewer(args.port)
    control = model.control()

    def start_over():
        """Reset all bodies and the clock."""
        state = model.state()
        if game is not None:
            game.reset()
        polylink.send(sock, **frame_message(0.0, state, None, game))  # no contacts before the first step
        return state, model.state(), 0, time.time()

    try:
        polylink.send(sock, **scene_message(model, ms, slopes))
        state, next_state, step, started = start_over()
        while step < steps:
            if game is not None:
                game.control(state, dt, keys)
                if getattr(game, "off_slope", False):  # left the slope: back to the start
                    state, next_state, step, started = start_over()
                    continue
            solver.step(state, next_state, control, None, dt)
            state, next_state = next_state, state
            step += 1
            if step % every == 0:
                polylink.send(sock, **frame_message(step * dt, state, solver, game))
                ahead = step * dt - (time.time() - started)  # lead over wall-clock time [s]
                if ahead > 0:
                    time.sleep(ahead)
            if read_viewer(sock, ms, keys):
                state, next_state, step, started = start_over()
        print("finished the requested time", flush=True)
    except ConnectionError:  # includes BrokenPipeError: viewer closed
        print("the viewer closed; stopping", flush=True)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
