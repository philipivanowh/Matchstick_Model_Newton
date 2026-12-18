"""Run a matchstick scene and stream it live to the Polyscope viewer on your Mac.

In Docker:   ./run.sh my_research/live_scene.py suzanne --viewer

"""

import argparse
import importlib

import numpy as np

import newton
import polylink
import scene_utils as su

DT = 1.0 / 240.0  # solver time step, as in scene_utils.simulate
PLANE_SIZE = 40.0  # [m] how big to draw a plane that is infinite in the simulation


def shape_triangles(model, s):
    """(vertices, triangles) of shape s in its own frame, or None if we don't draw it."""
    kind = newton.GeoType(int(model.shape_type.numpy()[s]))
    sx, sy, sz = (float(x) for x in model.shape_scale.numpy()[s])
    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        mesh = model.shape_source[s]  # the newton.Mesh you passed to add_shape_mesh
        return np.asarray(mesh.vertices) * (sx, sy, sz), np.asarray(mesh.indices).reshape(-1, 3)
    if kind == newton.GeoType.PLANE:  # scale = (width, length, 0); 0 means infinite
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
    """Unit grain per vertex of shape s, as the solver blends it, or None."""
    if s not in ms._mesh_grain:  # set with ms.set_mesh_grain
        return None
    g = ms._mesh_grain[s]
    g = g * scale  # directions along the surface stretch with the shape's scale, as in the solver
    length = np.linalg.norm(g, axis=1, keepdims=True)
    return np.where(length > 1e-9, g / np.maximum(length, 1e-9), 0.0)


def scene_message(model, ms, ramp=None):
    """Sent once: what every shape looks like in its own frame, and where it sits,
    plus the slope's own grain field as short line segments if it has one."""
    msg = {
        "shape_body": model.shape_body.numpy(),  # body of each shape, -1 = static
        "shape_xform": model.shape_transform.numpy(),  # shape in its body's frame (or world if static)
    }
    colors = model.shape_color.numpy() if model.shape_color is not None else np.full((model.shape_count, 3), 0.7)
    for s in range(model.shape_count):
        tris = shape_triangles(model, s)
        if tris is None:
            continue
        msg[f"verts_{s}"], msg[f"faces_{s}"] = tris
        msg[f"color_{s}"] = colors[s]
        grain = shape_grain(ms, s, model.shape_scale.numpy()[s])
        if grain is not None:
            msg[f"grain_{s}"] = grain
    # The same strokes Newton's browser viewer draws, in world coordinates (slopes never move).
    # `ramp` may be one slope or a list of them; a slope may say where to draw its strokes.
    starts, ends = [], []
    for r in ramp if isinstance(ramp, (list, tuple)) else [ramp]:
        if r is not None and ms.has_structure(r.shape):
            n_u, n_v = getattr(r, "field_grid", (17, 24))
            a, b = su.field_lines_world(ms, r, getattr(r, "u_range", su.U_RANGE), getattr(r, "v_range", su.V_RANGE),
                                        n_u=n_u, n_v=n_v)
            starts.append(a.numpy())
            ends.append(b.numpy())
    if starts:
        msg["field_start"], msg["field_end"] = np.concatenate(starts), np.concatenate(ends)
    return msg


def frame_message(time, state, solver):
    """Sent every frame: body poses, and the contacts the solver just used."""
    msg = {"time": np.array(time), "body_q": state.body_q.numpy()}  # (bodies, 7): x, y, z, qx, qy, qz, qw
    n = 0 if solver is None else int(solver.mjw_data.nacon.numpy()[0])  # rows past n are stale
    c = None if solver is None else solver.mjw_data.contact
    msg["contact_pos"] = c.pos.numpy()[:n] if n else np.zeros((0, 3))  # world position
    msg["contact_grain"] = c.frame.numpy()[:n, 1] if n else np.zeros((0, 3))  # row 1 = easy-sliding direction t
    msg["contact_mu"] = c.friction.numpy()[:n, :2] if n else np.zeros((0, 2))  # (mu_t, mu_b)
    return msg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", help="scene file in my_research/ without .py, e.g. suzanne")
    ap.add_argument("--seconds", type=float, default=60.0, help="simulated time to run")
    ap.add_argument("--fps", type=int, default=60, help="frames sent per simulated second")
    ap.add_argument("--port", type=int, default=polylink.PORT)
    ap.add_argument("--viewer", action="store_true", help="ignored; makes run.sh open the port")
    args = ap.parse_args(argv)

    model, solver, ms, *rest = importlib.import_module(args.scene).build()
    ramp = rest[0] if rest else None  # each scene's build() returns its slope (or a list of slopes) 4th
    every = max(1, round(1.0 / (args.fps * DT)))  # solver steps between frames sent

    sock = polylink.wait_for_viewer(args.port)
    state, next_state, control = model.state(), model.state(), model.control()
    try:
        polylink.send(sock, **scene_message(model, ms, ramp))
        polylink.send(sock, **frame_message(0.0, state, None))  # before the first step: no contacts yet
        for i in range(int(round(args.seconds / DT))):
            solver.step(state, next_state, control, None, DT)
            state, next_state = next_state, state
            if (i + 1) % every == 0:
                polylink.send(sock, **frame_message((i + 1) * DT, state, solver))
        print("finished the requested time", flush=True)
    except (BrokenPipeError, ConnectionError):
        print("the viewer closed; stopping", flush=True)
    finally:
        sock.close()


if __name__ == "__main__":
    main()