"""Live Polyscope viewer
    python my_research/live_view.py       
"""

import argparse
import threading

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

import polylink

GRAIN_COLOR = (0.85, 0.2, 0.2)
CONTACT_COLOR = (0.1, 0.4, 0.95)
SLOPE_COLOR = (0.95, 0.55, 0.15)  # orange: the slope's grain field
CONTACT_HALF_LENGTH = 0.04  # [m] half length of the line drawn along each contact's grain


def rotation(q):
    """3x3 rotation matrix unit quaternion(x, y, z, w)"""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def tangent_frame(verts, faces):
    """Two unit vectors per vertex lying in the surface (a line field is drawn in them)."""
    normals = np.zeros_like(verts)
    face_normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    # A vertex whose triangles cancel (two glued back to back, as at one place on Suzanne)
    # has no surface direction: its vectors come out zero and nothing is drawn there.
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])  # any non-parallel vector
    bx = np.cross(normals, helper)
    bx /= np.maximum(np.linalg.norm(bx, axis=1, keepdims=True), 1e-12)
    return bx, np.cross(normals, bx)


class LiveLink:
    """Gets the scene, then keeps the newest frame, received on a background thread."""

    def __init__(self, host, port):
        print(f"connecting to the simulation at {host}:{port} ...", flush=True)
        self.sock, self.scene = polylink.connect(host, port)
        self.lock = threading.Lock()
        self.latest, self.received, self.closed = None, 0, False
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self):
        try:
            while True:
                msg = polylink.recv(self.sock)  # blocks until the next frame arrives
                with self.lock:
                    self.latest = msg  # an older frame nobody drew yet is simply replaced
                    self.received += 1
        except (ConnectionError, OSError):
            self.closed = True

    def take(self):
        """The newest frame not yet taken, or None."""
        with self.lock:
            msg, self.latest = self.latest, None
            return msg


def shape_pose(scene, s, body_q):
    """(R, p) taking shape s's own coordinates to the world: x_world = R x + p."""
    R, p = rotation(scene["shape_xform"][s, 3:]), scene["shape_xform"][s, :3]
    b = scene["shape_body"][s]
    if b >= 0:  # attached to a body: apply the body's pose on top
        Rb, pb = rotation(body_q[b, 3:]), body_q[b, :3]
        R, p = Rb @ R, Rb @ p + pb
    return R, p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=polylink.PORT)
    args = ap.parse_args(argv)

    link = LiveLink(args.host, args.port)
    scene = link.scene
    shapes = [s for s in range(len(scene["shape_body"])) if f"verts_{s}" in scene]

    ps.init()
    ps.set_up_dir("z_up")  # Newton scenes here are Z-up
    ps.set_ground_plane_mode("shadow_only")  # the ramp is the ground; only keep the shadows

    # ---- register every shape once; each frame we only move its vertices
    meshes, grain_fields = {}, {}
    for s in shapes:
        m = ps.register_surface_mesh(f"shape {s}", scene[f"verts_{s}"], scene[f"faces_{s}"], smooth_shade=True)
        m.set_color(tuple(scene[f"color_{s}"]))
        meshes[s] = m
        if f"grain_{s}" in scene:
            bx, by = tangent_frame(scene[f"verts_{s}"], scene[f"faces_{s}"])
            g = scene[f"grain_{s}"]
            coords = np.stack([(g * bx).sum(1), (g * by).sum(1)], axis=1)  # grain written in (bx, by)
            grain_fields[s] = (bx, by, coords)

    ui = {"paused": False, "grain": True, "contacts": True, "slope": False, "frame": None}

    slope_lines = None  # the slope's own grain field: built once (the slope never moves), hidden until ticked
    if "field_start" in scene:
        nodes = np.stack([scene["field_start"], scene["field_end"]], axis=1).reshape(-1, 3)  # start, end, start, ...
        slope_lines = ps.register_curve_network("slope grain", nodes, "segments", radius=0.002,
                                                color=SLOPE_COLOR, enabled=ui["slope"])
    contact_lines = {"handle": None}

    def show(frame):
        for s, m in meshes.items():
            R, p = shape_pose(scene, s, frame["body_q"])
            m.update_vertex_positions(scene[f"verts_{s}"] @ R.T + p)  # every vertex to its world position
            if s in grain_fields:
                bx, by, coords = grain_fields[s]
                # same coordinates, rotated basis: the grain turns with the body
                m.add_tangent_vector_quantity("grain", coords, bx @ R.T, by @ R.T, n_sym=2,
                                              enabled=ui["grain"], color=GRAIN_COLOR)
        pos, t = frame["contact_pos"], frame["contact_grain"]
        if len(pos):
            nodes = np.empty((2 * len(pos), 3))
            nodes[0::2] = pos - CONTACT_HALF_LENGTH * t  # one short segment per contact, along its grain
            nodes[1::2] = pos + CONTACT_HALF_LENGTH * t
            contact_lines["handle"] = ps.register_curve_network(
                "contact grain", nodes, "segments", radius=0.003, color=CONTACT_COLOR, enabled=ui["contacts"])
        elif contact_lines["handle"] is not None:
            contact_lines["handle"].set_enabled(False)

    def callback():  # Polyscope calls this once per drawn frame
        frame = link.take()
        if frame is not None and not ui["paused"]:
            ui["frame"] = frame
            show(frame)
        if psim.Button("resume" if ui["paused"] else "pause"):
            ui["paused"] = not ui["paused"]
        grain_flip, ui["grain"] = psim.Checkbox("grain on bodies", ui["grain"])
        contact_flip, ui["contacts"] = psim.Checkbox("grain at contacts", ui["contacts"])
        if slope_lines is not None:
            slope_flip, ui["slope"] = psim.Checkbox("slope grain", ui["slope"])
            if slope_flip:
                slope_lines.set_enabled(ui["slope"])
        if (grain_flip or contact_flip) and ui["frame"] is not None:
            show(ui["frame"])  # redraw the current frame with the new settings
        status = "simulation finished or closed" if link.closed else "live"
        psim.TextUnformatted(f"{status}: {link.received} frames received")
        if ui["frame"] is not None:
            mu = ui["frame"]["contact_mu"]
            psim.TextUnformatted(f"t = {float(ui['frame']['time']):.2f} s, {len(mu)} contacts")
            if len(mu):
                psim.TextUnformatted(f"mu_t {mu[:, 0].min():.2f}-{mu[:, 0].max():.2f}, "
                                     f"mu_b {mu[:, 1].min():.2f}-{mu[:, 1].max():.2f}")

    ps.set_user_callback(callback)
    ps.show()  # returns when you close the window; the simulation then stops too


if __name__ == "__main__":
    main()