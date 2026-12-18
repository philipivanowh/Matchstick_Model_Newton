"""Live Polyscope view of the simulation live_scene.py streams. Runs on the Mac:

    python my_research/live_view.py        (or ./suzanne.sh live <scene>)

Needs only numpy and polyscope, never Newton or Warp. For slide_angle.py it also shows
one block per slope: sliders for that slope's mu_t and mu_b, which are sent to the
simulation as you drag them, and the critical angle they give.
"""

import argparse
import math
import select

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

import polylink

BODY_GRAIN_COLOR = (0.85, 0.2, 0.2)  # red: a body's own grain
CONTACT_COLOR = (0.1, 0.4, 0.95)  # blue: the grain the solver used at each contact
SLOPE_COLOR = (0.95, 0.55, 0.15)  # orange: the slope's grain
BODY_GRAIN_HALF = 0.012  # half length of a grain stroke on a body [m]
CONTACT_HALF = 0.04  # half length of a contact's grain stroke [m]
BODY_GRAIN_RADIUS = 0.0015  # line thickness, as a fraction of the scene's size
CONTACT_RADIUS = 0.003
SLOPE_RADIUS = 0.002
MU_MIN = 0.01  # slider range for friction values
MU_MAX = 1.5
EDGE = 0.01  # a tilt this close to the critical angle counts as on the edge [deg]


def rotation(q):
    """Rotation matrix of a quaternion stored (x, y, z, w), as Warp stores it."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def segments(name, centres, dirs, half, radius, color, enabled=True):
    """One short line through each centre along its direction (no arrowheads: grain has no sign)."""
    starts = centres - half * dirs
    ends = centres + half * dirs
    nodes = np.stack([starts, ends], axis=1).reshape(-1, 3)  # start, end, start, end, ...
    return ps.register_curve_network(name, nodes, "segments", radius=radius, color=color, enabled=enabled)


def critical_angle(mu, mu_t, mu_b, grain):
    """Slope angle [deg] at which a box with no grain starts to slide (derived in
    test_slide_angle.py). grain = the slope's grain angle from the fall line [deg], NaN = none."""
    if math.isnan(grain):
        return math.degrees(math.atan(mu))
    phi = math.radians(grain)
    mu_effective = 1.0 / math.hypot(math.cos(phi) / mu_t, math.sin(phi) / mu_b)
    return math.degrees(math.atan(mu_effective))


def verdict(tilt, alpha_c):
    """What a box should do on a slope tilted by `tilt` [deg] whose critical angle is alpha_c [deg]."""
    if tilt > alpha_c + EDGE:
        return "slide"
    if tilt < alpha_c - EDGE:
        return "stay put"
    return "be just on the edge"


def body_speed(old, new):
    """Speed of every body between two frames [m/s]; 0 when there is no earlier frame."""
    if old is None or new["time"] <= old["time"]:
        return np.zeros(len(new["body_q"]))
    moved = np.linalg.norm(new["body_q"][:, :3] - old["body_q"][:, :3], axis=1)
    return moved / (new["time"] - old["time"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=polylink.PORT)
    args = ap.parse_args()

    print(f"connecting to the simulation at {args.host}:{args.port} ...", flush=True)
    sock, scene = polylink.connect(args.host, args.port)
    shapes = [s for s in range(len(scene["shape_body"])) if f"verts_{s}" in scene]

    ps.init()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("shadow_only")  # the slope is the ground; keep only the shadows

    meshes = {}  # registered once; each frame only moves their vertices
    for s in shapes:
        meshes[s] = ps.register_surface_mesh(f"shape {s}", scene[f"verts_{s}"], scene[f"faces_{s}"], smooth_shade=True)
        meshes[s].set_color(tuple(scene[f"color_{s}"]))
    slope_lines = None  # slopes never move: draw their grain once, hidden until ticked
    if "field_start" in scene:
        nodes = np.stack([scene["field_start"], scene["field_end"]], axis=1).reshape(-1, 3)
        slope_lines = ps.register_curve_network("slope grain", nodes, "segments", radius=SLOPE_RADIUS,
                                                color=SLOPE_COLOR, enabled=False)

    ui = {
        "paused": False,
        "body grain": True,
        "contacts": True,
        "slope grain": False,
        "frame": None,  # the frame on screen
        "frames": 0,  # frames received so far
        "live": True,  # the simulation is still sending
        "contact lines": None,
        "speed": np.zeros(len(scene["shape_body"])),  # of every body [m/s]; only bodies are read
    }
    if "slope_friction" in scene:
        friction = scene["slope_friction"].copy()  # (mu, mu_t, mu_b) of each slope, as last sent

    def pose(s, body_q):
        """(R, p) taking shape s's own coordinates x to the world: R x + p."""
        R = rotation(scene["shape_xform"][s, 3:])
        p = scene["shape_xform"][s, :3]
        body = scene["shape_body"][s]
        if body >= 0:  # on a body: put the body's pose on top
            R_body = rotation(body_q[body, 3:])
            p_body = body_q[body, :3]
            R, p = R_body @ R, R_body @ p + p_body
        return R, p

    def draw(frame):
        for s, mesh in meshes.items():
            R, p = pose(s, frame["body_q"])
            world = scene[f"verts_{s}"] @ R.T + p
            mesh.update_vertex_positions(world)
            if f"grain_{s}" in scene:
                grain = scene[f"grain_{s}"] @ R.T
                segments(f"grain {s}", world, grain, BODY_GRAIN_HALF, BODY_GRAIN_RADIUS, BODY_GRAIN_COLOR,
                         ui["body grain"])
        if len(frame["contact_pos"]):
            lines = segments("contact grain", frame["contact_pos"], frame["contact_grain"], CONTACT_HALF,
                             CONTACT_RADIUS, CONTACT_COLOR, ui["contacts"])
            ui["contact lines"] = lines
        elif ui["contact lines"] is not None:
            ui["contact lines"].set_enabled(False)

    def newest_frame():
        """Read every frame waiting on the socket, without waiting for more. Returns the newest or None."""
        newest = None
        while ui["live"] and select.select([sock], [], [], 0)[0]:
            try:
                newest = polylink.recv(sock)
                ui["frames"] += 1
            except OSError:  # includes ConnectionError: the simulation finished or was stopped
                ui["live"] = False
        return newest

    def send_to_simulation(**msg):
        try:
            polylink.send(sock, **msg)
        except OSError:  # the simulation has finished: nothing to tell it any more
            ui["live"] = False

    def friction_panel():
        """One block per slope: its tilt, sliders for its own friction, and the critical angle they give."""
        psim.PushItemWidth(160)
        for k, shape in enumerate(scene["slope_shape"]):
            tilt = scene["slope_tilt"][k]
            grain = scene["slope_grain"][k]
            mu, mu_t, mu_b = friction[k]
            psim.Separator()
            if math.isnan(grain):
                psim.TextUnformatted(f"slope {k + 1}: no grain, tilted {tilt:.2f}°")
                changed, mu = psim.SliderFloat(f"mu##{k}", mu, MU_MIN, MU_MAX)
            else:
                psim.TextUnformatted(f"slope {k + 1}: grain {grain:.1f}° from the fall line, tilted {tilt:.2f}°")
                t_changed, mu_t = psim.SliderFloat(f"mu_t along the grain##{k}", mu_t, MU_MIN, MU_MAX)
                b_changed, mu_b = psim.SliderFloat(f"mu_b across##{k}", mu_b, MU_MIN, MU_MAX)
                if t_changed:
                    mu_b = max(mu_b, mu_t)  # the model needs mu_t <= mu_b
                if b_changed:
                    mu_t = min(mu_t, mu_b)
                changed = t_changed or b_changed
            if changed:
                friction[k] = (mu, mu_t, mu_b)
                send_to_simulation(shape=np.array(shape), friction=friction[k])
            alpha_c = critical_angle(mu, mu_t, mu_b, grain)
            speed = ui["speed"][scene["slope_box"][k]]
            psim.TextUnformatted(f"critical angle {alpha_c:.2f}°: the box should {verdict(tilt, alpha_c)}")
            psim.TextUnformatted(f"box speed {speed:.3f} m/s")
        psim.PopItemWidth()

    def callback():  # Polyscope calls this every time it draws
        frame = newest_frame()
        if frame is not None and not ui["paused"]:
            ui["speed"] = body_speed(ui["frame"], frame)
            ui["frame"] = frame
            draw(frame)

        if psim.Button("resume" if ui["paused"] else "pause"):
            ui["paused"] = not ui["paused"]
        psim.SameLine()
        if psim.Button("start over"):  # every body back where it started
            send_to_simulation(reset=np.array(1))
        body_changed, ui["body grain"] = psim.Checkbox("grain on bodies", ui["body grain"])
        contacts_changed, ui["contacts"] = psim.Checkbox("grain at contacts", ui["contacts"])
        if slope_lines is not None:
            slope_changed, ui["slope grain"] = psim.Checkbox("slope grain", ui["slope grain"])
            if slope_changed:
                slope_lines.set_enabled(ui["slope grain"])
        if (body_changed or contacts_changed) and ui["frame"] is not None:
            draw(ui["frame"])  # redraw with the new settings

        status = "live" if ui["live"] else "simulation finished or closed"
        psim.TextUnformatted(f"{status}: {ui['frames']} frames received")
        shown = ui["frame"]
        if shown is not None:
            mu = shown["contact_mu"]
            psim.TextUnformatted(f"t = {float(shown['time']):.2f} s, {len(mu)} contacts")
            if len(mu):
                psim.TextUnformatted(f"mu_t {mu[:, 0].min():.2f}-{mu[:, 0].max():.2f}, "
                                     f"mu_b {mu[:, 1].min():.2f}-{mu[:, 1].max():.2f}")
        if "slope_friction" in scene:
            friction_panel()

    ps.set_user_callback(callback)
    ps.show()  # returns when the window closes; the simulation then stops too


if __name__ == "__main__":
    main()
