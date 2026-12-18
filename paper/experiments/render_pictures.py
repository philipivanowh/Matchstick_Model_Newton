"""Render the scene snapshots from exp_snapshots.py with Polyscope, on the host.

    ~/.venvs/polyscope/bin/python paper/experiments/render_pictures.py

Writes paper/figures/render_<scene>.png. Needs only numpy and polyscope.
"""

import os

import numpy as np
import polyscope as ps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "paper", "data", "render")
FIG = os.path.join(ROOT, "paper", "figures")

SLOPE = (0.90, 0.89, 0.86)  # slope surface
SLOPE_GRAIN = (0.93, 0.52, 0.16)  # orange: slope grain
BODY_GRAIN = (0.80, 0.12, 0.12)  # red: body grain
PATH = (0.16, 0.47, 0.84)  # blue: travelled path
MESH = (0.30, 0.42, 0.68)  # Suzanne meshes
SKIER_DOT = (0.10, 0.10, 0.12)  # skier markers in the whole-slope view
ROUND_PATH = (0.38, 0.31, 0.84)  # violet: the path with round friction
SIZE = (1500, 1100)  # pixels


def rotation(q):
    """Rotation matrix of a quaternion in Warp's (x, y, z, w) order."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Scene:
    def __init__(self, name):
        self.z = np.load(os.path.join(DATA, f"{name}.npz"))
        self.R = self.z["slope_R"]  # slope (u, v, w) to world
        body = self.z["shape_body"]
        self.shapes = [s for s in range(len(body)) if f"verts_{s}" in self.z.files]
        self.static = [s for s in self.shapes if body[s] < 0]
        self.dynamic = [s for s in self.shapes if body[s] >= 0]
        self.n = 0

    def world(self, u, v, w=0.0):
        return self.R @ np.array([u, v, w], dtype=float)

    def pose(self, s, body_q):
        R = rotation(self.z["shape_xform"][s, 3:])
        p = self.z["shape_xform"][s, :3]
        b = self.z["shape_body"][s]
        if b >= 0:
            Rb = rotation(body_q[b, 3:])
            R, p = Rb @ R, Rb @ p + body_q[b, :3]
        return R, p

    def name(self, tag):
        self.n += 1
        return f"{tag} {self.n}"

    def draw_static(self, stroke_radius):
        for s in self.static:
            R, p = self.pose(s, None)
            verts = self.z[f"verts_{s}"] @ R.T + p
            mesh = ps.register_surface_mesh(self.name("static"), verts, self.z[f"faces_{s}"], smooth_shade=False)
            if f"vcolor_{s}" in self.z.files:
                mesh.add_color_quantity("surface", self.z[f"vcolor_{s}"], enabled=True)
            elif s == 0:  # the slope
                mesh.set_color(SLOPE)
            else:
                mesh.set_color(tuple(self.z[f"color_{s}"]))
            mesh.set_material("flat" if s == 0 else "clay")
        if "field_start" in self.z.files:
            lift = 0.004 * self.R[:, 2]
            nodes = np.stack([self.z["field_start"] + lift, self.z["field_end"] + lift], axis=1).reshape(-1, 3)
            lines = ps.register_curve_network(self.name("slope grain"), nodes, "segments", color=SLOPE_GRAIN)
            lines.set_radius(stroke_radius, relative=False)
            lines.set_material("flat")

    def draw_bodies(self, frame, alpha=1.0, grain_half=None, grain_radius=None, grain_every=1, color=None):
        body_q = self.z["frames"][frame]
        for s in self.dynamic:
            R, p = self.pose(s, body_q)
            verts = self.z[f"verts_{s}"] @ R.T + p
            mesh = ps.register_surface_mesh(self.name("body"), verts, self.z[f"faces_{s}"], smooth_shade=True)
            mesh.set_color(color or tuple(self.z[f"color_{s}"]))
            if alpha < 1.0:
                mesh.set_transparency(alpha)
            if grain_half and f"grain_{s}" in self.z.files:
                g = self.z[f"grain_{s}"] @ R.T
                keep = np.linalg.norm(g, axis=1) > 0.5
                keep[np.arange(len(keep)) % grain_every != 0] = False  # thin out for print
                c, g = verts[keep], g[keep]
                nodes = np.stack([c - grain_half * g, c + grain_half * g], axis=1).reshape(-1, 3)
                lines = ps.register_curve_network(self.name("body grain"), nodes, "segments", color=BODY_GRAIN)
                lines.set_radius(grain_radius, relative=False)


def shoot(path, camera, target, fit=False):
    ps.look_at(camera, target)
    image = np.asarray(ps.screenshot_to_buffer(transparent_bg=False))[..., :3]
    if abs(EXPOSURE - 1.0) > 0.02:  # undo a driver that dims every colour by the same factor
        image = np.minimum(255.0, image / EXPOSURE + 0.5).astype(np.uint8)
    write_png(path, crop_to_content(image) if fit else crop(image))
    print("wrote", path, flush=True)
    ps.remove_all_structures()


EXPOSURE = 1.0  # set by calibrate()


def calibrate(grey=0.6):
    """Measure how much the GPU driver dims an unlit colour.

    The AMD and Intel GPUs of the same laptop disagree: on the Intel one every colour comes
    out about 0.85 times darker. A flat quad of known grey measures the factor.
    """
    global EXPOSURE
    quad = np.array([[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, 50.0, 0.0], [-50.0, 50.0, 0.0]])
    mesh = ps.register_surface_mesh("calibration", quad, np.array([[0, 1, 2], [0, 2, 3]]))
    mesh.set_color((grey, grey, grey))
    mesh.set_material("flat")
    ps.look_at((0.0, 0.0, 10.0), (0.0, 0.01, 0.0))
    image = np.asarray(ps.screenshot_to_buffer(transparent_bg=False))
    h, w = image.shape[:2]
    measured = image[h // 2, w // 2, :3].mean() / 255.0
    EXPOSURE = float(measured / grey)
    print(f"calibration: grey {grey} rendered as {measured:.3f}, factor {EXPOSURE:.3f}", flush=True)
    ps.remove_all_structures()


def crop(image, aspect=4 / 3):
    """Drop the empty sky rows at the top, then cut a centred `aspect` frame from what is left."""
    background = np.all(image > 250, axis=2)
    filled = np.where(background.mean(axis=1) < 0.5)[0]
    top = int(filled[0]) if len(filled) else 0
    image = image[top:]
    h, w = image.shape[:2]
    if w / h > aspect:  # too wide: trim the sides
        cut = int(round((w - aspect * h) / 2))
        return image[:, cut:w - cut]
    keep = int(round(w / aspect))  # too tall: keep the top part
    return image[:keep]


def crop_to_content(image, aspect=4 / 3, pad=0.03):
    """Frame everything that is not background in an `aspect` image, padded with white."""
    rows, cols = np.where(~np.all(image > 250, axis=2))
    image = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = image.shape[:2]
    H = int(round(max(h, w / aspect) * (1.0 + 2.0 * pad)))
    W = int(round(H * aspect))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    y, x = (H - h) // 2, (W - w) // 2
    canvas[y:y + h, x:x + w] = image
    return canvas


def write_png(path, rgb):
    """Write an (h, w, 3) uint8 image as PNG with numpy and zlib only."""
    import struct
    import zlib

    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def channel():
    sc = Scene("channel")
    sc.draw_static(stroke_radius=0.016)
    times = list(sc.z["times"])
    shown = [times.index(t) for t in (0.0, 1.0, 2.0, 3.5)]
    for k, f in enumerate(shown):
        sc.draw_bodies(f, alpha=1.0 if k == len(shown) - 1 else 0.55)
    shoot(os.path.join(FIG, "render_channel.png"), sc.world(1.2, -8.6, 10.0), sc.world(0.0, 2.0))


def suzanne():
    sc = Scene("suzanne")
    sc.draw_static(stroke_radius=0.012)
    times = list(sc.z["times"])
    sc.draw_bodies(times.index(0.0), alpha=0.35, color=MESH)
    sc.draw_bodies(times.index(2.0), grain_half=0.028, grain_radius=0.0045, grain_every=3, color=MESH)
    shoot(os.path.join(FIG, "render_suzanne.png"), sc.world(0.0, 3.4, 5.9), sc.world(0.0, -1.2))


def ski():
    """The whole slope in an isometric (orthographic) view from the downhill end, facing the skier."""
    sc = Scene("ski")
    sc.draw_static(stroke_radius=0.15)
    q = sc.z["frames"][:, 0, :3]
    lift = 0.05 * sc.R[:, 2]
    path = ps.register_curve_network("path", q + lift, "line", color=PATH)
    path.set_radius(0.3, relative=False)
    path.set_material("flat")
    # The same autopilot with round friction (from exp_behaviour.py): it cannot turn
    xy = np.load(os.path.join(os.path.dirname(DATA), "fields.npz"))["ski_round_path"]
    straight = np.array([sc.world(x, y) for x, y in xy]) + lift
    round_path = ps.register_curve_network("round path", straight, "line", color=ROUND_PATH)
    round_path.set_radius(0.3, relative=False)
    round_path.set_material("flat")
    times = list(np.round(sc.z["times"], 2))
    shown = [times.index(round(float(t), 2)) for t in np.arange(0.0, 40.1, 4.0)]
    for f in shown:
        sc.draw_bodies(f)
    # At this scale the skier and the gate poles are a few pixels, so mark them with dots
    up = sc.R[:, 2]
    skier = ps.register_point_cloud("skier", q[shown] + 1.0 * up, color=SKIER_DOT)
    skier.set_radius(1.1, relative=False)
    poles = [s for s in sc.static if s != 0]
    gates = ps.register_point_cloud("gates", np.array([sc.pose(s, None)[1] for s in poles]))
    gates.add_color_quantity("colour", np.array([sc.z[f"color_{s}"] for s in poles]), enabled=True)
    gates.set_radius(0.8, relative=False)
    target = sc.world(0.0, -5.0)
    view = sc.R @ np.array([ISO_ACROSS, 1.0, ISO_UP])  # downhill and above, looking back up the slope
    ps.set_view_projection_mode("orthographic")
    ps.set_automatically_compute_scene_extents(False)
    ps.set_length_scale(ISO_SCALE)  # Polyscope sizes the orthographic view from the length scale
    shoot(os.path.join(FIG, "render_ski.png"), target + ISO_DISTANCE * view / np.linalg.norm(view), target, fit=True)
    ps.set_automatically_compute_scene_extents(True)
    ps.set_view_projection_mode("perspective")


ISO_ACROSS = 0.8  # isometric view direction for the ski slope, in slope (across, down, up) coordinates
ISO_UP = 1.0
ISO_DISTANCE = 300.0  # camera distance [m]
ISO_SCALE = 105.0  # orthographic zoom: smaller is closer


def main():
    ps.set_program_name("matchstick figures")
    ps.set_use_prefs_file(False)
    ps.init()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("none")
    ps.set_background_color((1.0, 1.0, 1.0))
    ps.set_SSAA_factor(3)
    ps.set_transparency_mode("pretty")
    ps.set_window_size(*SIZE)
    if hasattr(ps, "set_build_gui"):
        ps.set_build_gui(False)
    calibrate()
    channel()
    suzanne()
    ski()


if __name__ == "__main__":
    main()
