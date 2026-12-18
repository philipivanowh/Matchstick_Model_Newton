"""Polyscope viewer for the stream from live_scene.py. Runs on the host:

    python matchstick_implementation/live_view.py        (or ./play.sh live <scene>)

Needs only numpy and polyscope. For slide_angle.py it adds per-slope friction sliders
and shows the resulting critical angle. For ski.py it forwards the arrow keys, shows the
run status and follows the skier with a chase camera.
"""

import argparse
import math
import select

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

import polylink

BODY_GRAIN_COLOR = (0.85, 0.2, 0.2)  # red: body grain
CONTACT_COLOR = (0.1, 0.4, 0.95)  # blue: grain used at each contact
SLOPE_COLOR = (0.95, 0.55, 0.15)  # orange: slope grain
BODY_GRAIN_HALF = 0.012  # stroke half-length on bodies [m]
CONTACT_HALF = 0.04  # stroke half-length at contacts [m]
THICKNESS = 0.12  # stroke radius as a fraction of its half-length
CHASE_BACK = 6.0  # chase camera distance behind the body [m]
CHASE_UP = 2.0  # height above the slope [m]
CHASE_AHEAD = 10.0  # look-at distance ahead of the body [m]
CHASE_TURN = 0.1  # per-frame smoothing of the travel direction; lower is steadier
MU_MIN = 0.01  # friction slider range
MU_MAX = 1.5
EDGE = 0.01  # tolerance around the critical angle [deg]


def rotation(q):
    """Rotation matrix of a quaternion in Warp's (x, y, z, w) order."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def segments(name, starts, ends, half, color, enabled=True):
    """Draw segments from starts to ends. No arrowheads, since grain has no sign."""
    nodes = np.stack([starts, ends], axis=1).reshape(-1, 3)  # start, end, start, end, ...
    lines = ps.register_curve_network(name, nodes, "segments", color=color, enabled=enabled)
    lines.set_radius(THICKNESS * half, relative=False)  # absolute [m]; relative would grow with the scene
    return lines


def strokes(name, centres, dirs, half, color, enabled=True):
    """Draw a short line through each centre along its direction."""
    return segments(name, centres - half * dirs, centres + half * dirs, half, color, enabled)


def critical_angle(mu, mu_t, mu_b, grain):
    """Critical slope angle [deg] for a grainless box (see test_slide_angle.py).

    grain is the slope's grain angle from the fall line [deg], NaN for none.
    """
    if math.isnan(grain):
        return math.degrees(math.atan(mu))
    phi = math.radians(grain)
    mu_effective = 1.0 / math.hypot(math.cos(phi) / mu_t, math.sin(phi) / mu_b)
    return math.degrees(math.atan(mu_effective))


def verdict(tilt, alpha_c):
    """Expected behaviour of a box on a slope tilted `tilt` [deg] with critical angle alpha_c [deg]."""
    if tilt > alpha_c + EDGE:
        return "slide"
    if tilt < alpha_c - EDGE:
        return "stay put"
    return "be just on the edge"


def body_speed(old, new):
    """Per-body speed between two frames [m/s]; zeros if there is no earlier frame."""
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
    drawn_slope = any(k.startswith("vcolor_") for k in scene)  # scene supplies its own slope mesh (ski.py)
    # A long slope would cut through the ground plane, so hide it; otherwise keep its shadows
    ps.set_ground_plane_mode("none" if drawn_slope else "shadow_only")
    scale = float(scene.get("stroke_scale", 1.0))  # larger strokes for large scenes
    game = "follow_body" in scene  # the ski game never draws the contact-grain overlay

    meshes = {}  # registered once; only vertices change per frame
    for s in shapes:
        meshes[s] = ps.register_surface_mesh(f"shape {s}", scene[f"verts_{s}"], scene[f"faces_{s}"], smooth_shade=True)
        meshes[s].set_color(tuple(scene[f"color_{s}"]))
        if f"vcolor_{s}" in scene:  # per-vertex colours (ski slope surfaces)
            meshes[s].add_color_quantity("surface", scene[f"vcolor_{s}"], enabled=True)
    slope_lines = None  # slopes are static, so their grain is drawn once
    if "field_start" in scene:
        half = 0.5 * np.linalg.norm(scene["field_end"] - scene["field_start"], axis=1).max()  # longest stroke
        slope_lines = segments("slope grain", scene["field_start"], scene["field_end"], half, SLOPE_COLOR, drawn_slope)

    ui = {
        "paused": False,
        "body grain": True,
        "contacts": not game,
        "slope grain": drawn_slope,
        "frame": None,  # frame on screen
        "frames": 0,  # frames received
        "live": True,  # simulation still connected
        "contact lines": None,
        "speed": np.zeros(len(scene["shape_body"])),  # per body [m/s]
        "follow": "follow_body" in scene,  # chase camera on
        "travel": scene.get("slope_down"),  # smoothed travel direction along the slope
        "keys": (False, False),  # (left, right) as last sent
    }
    if "slope_friction" in scene:
        friction = scene["slope_friction"].copy()  # per-slope (mu, mu_t, mu_b) as last sent

    lean_shapes = {int(s) for s in scene.get("lean_shapes", [])}

    def pose(s, body_q, lean=0.0):
        """World transform (R, p) of shape s, so that x_world = R x + p.

        Shapes in lean_shapes are first tilted by `lean` [rad] about the body x axis (along the skis).
        """
        R = rotation(scene["shape_xform"][s, 3:])
        p = scene["shape_xform"][s, :3]
        if lean and s in lean_shapes:
            c, si = math.cos(lean), math.sin(lean)
            tilt = np.array([[1.0, 0.0, 0.0], [0.0, c, -si], [0.0, si, c]])
            R, p = tilt @ R, tilt @ p
        body = scene["shape_body"][s]
        if body >= 0:  # compose with the body pose
            R_body = rotation(body_q[body, 3:])
            p_body = body_q[body, :3]
            R, p = R_body @ R, R_body @ p + p_body
        return R, p

    def travel_direction(old, new):
        """Smoothed travel direction of the followed body along the slope.

        Falls back to the fall line at the start, after a reset, and when the body is nearly still.
        """
        if old is None or new["time"] <= old["time"]:
            return scene["slope_down"]
        body = int(scene["follow_body"])
        moved = new["body_q"][body, :3] - old["body_q"][body, :3]
        moved -= scene["slope_normal"] * np.dot(moved, scene["slope_normal"])  # project onto the slope
        if np.linalg.norm(moved) < 1e-3:  # nearly still
            moved = scene["slope_down"]
        turned = (1.0 - CHASE_TURN) * ui["travel"] + CHASE_TURN * moved / np.linalg.norm(moved)
        return turned / np.linalg.norm(turned)

    def draw(frame):
        if ui["follow"]:  # behind and above, aimed between the fall line and the travel direction
            p = frame["body_q"][int(scene["follow_body"]), :3]
            ahead = scene["slope_down"] + ui["travel"]
            ahead /= np.linalg.norm(ahead)
            up = scene["slope_normal"]
            ps.look_at(p - CHASE_BACK * ahead + CHASE_UP * up, p + CHASE_AHEAD * ahead)
        lean = float(frame["lean"]) if "lean" in frame else 0.0
        for s, mesh in meshes.items():
            R, p = pose(s, frame["body_q"], lean)
            world = scene[f"verts_{s}"] @ R.T + p
            mesh.update_vertex_positions(world)
            if f"grain_{s}" in scene:
                grain = scene[f"grain_{s}"] @ R.T
                strokes(f"grain {s}", world, grain, BODY_GRAIN_HALF * scale, BODY_GRAIN_COLOR, ui["body grain"])
        if len(frame["contact_pos"]) and not game:
            lines = strokes("contact grain", frame["contact_pos"], frame["contact_grain"], CONTACT_HALF * scale,
                            CONTACT_COLOR, ui["contacts"])
            ui["contact lines"] = lines
        elif ui["contact lines"] is not None:
            ui["contact lines"].set_enabled(False)

    def newest_frame():
        """Drain the socket without blocking and return the newest frame, or None."""
        newest = None
        while ui["live"] and select.select([sock], [], [], 0)[0]:
            try:
                newest = polylink.recv(sock)
                ui["frames"] += 1
            except OSError:  # simulation finished or was stopped
                ui["live"] = False
        return newest

    def send_to_simulation(**msg):
        try:
            polylink.send(sock, **msg)
        except OSError:  # simulation already finished
            ui["live"] = False

    def friction_panel():
        """Per-slope tilt, friction sliders and the resulting critical angle."""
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
                    mu_b = max(mu_b, mu_t)  # keep mu_t <= mu_b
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

    def send_keys():
        """Send the arrow-key state when it changes."""
        keys = (psim.IsKeyDown(psim.ImGuiKey_LeftArrow), psim.IsKeyDown(psim.ImGuiKey_RightArrow))
        if keys != ui["keys"]:
            ui["keys"] = keys
            send_to_simulation(keys=np.array(keys, dtype=float))

    def callback():  # called by Polyscope every frame
        send_keys()
        frame = newest_frame()
        if frame is not None and not ui["paused"]:
            ui["speed"] = body_speed(ui["frame"], frame)
            if "follow_body" in scene:
                ui["travel"] = travel_direction(ui["frame"], frame)
            ui["frame"] = frame
            draw(frame)

        if psim.Button("resume" if ui["paused"] else "pause"):
            ui["paused"] = not ui["paused"]
        psim.SameLine()
        if psim.Button("start over"):
            send_to_simulation(reset=np.array(1))
        body_changed, ui["body grain"] = psim.Checkbox("grain on bodies", ui["body grain"])
        contacts_changed = False
        if not game:
            contacts_changed, ui["contacts"] = psim.Checkbox("grain at contacts", ui["contacts"])
        if slope_lines is not None:
            slope_changed, ui["slope grain"] = psim.Checkbox("slope grain", ui["slope grain"])
            if slope_changed:
                slope_lines.set_enabled(ui["slope grain"])
        if (body_changed or contacts_changed) and ui["frame"] is not None:
            draw(ui["frame"])  # apply the new visibility

        if "follow_body" in scene:
            _, ui["follow"] = psim.Checkbox("camera follows", ui["follow"])
        status = "live" if ui["live"] else "simulation finished or closed"
        psim.TextUnformatted(f"{status}: {ui['frames']} frames received")
        shown = ui["frame"]
        if shown is not None and "status" in shown:  # game status and controls
            psim.Separator()
            for line in shown["status"]:
                psim.TextUnformatted(str(line))
            psim.TextUnformatted("left/right arrows: turn the skis")
            psim.Separator()
        if shown is not None:
            mu = shown["contact_mu"]
            psim.TextUnformatted(f"t = {float(shown['time']):.2f} s, {len(mu)} contacts")
            if len(mu):
                psim.TextUnformatted(f"mu_t {mu[:, 0].min():.2f}-{mu[:, 0].max():.2f}, "
                                     f"mu_b {mu[:, 1].min():.2f}-{mu[:, 1].max():.2f}")
        if "slope_friction" in scene:
            friction_panel()

    ps.set_user_callback(callback)
    ps.show()  # blocks until the window closes, which also stops the simulation


if __name__ == "__main__":
    main()
