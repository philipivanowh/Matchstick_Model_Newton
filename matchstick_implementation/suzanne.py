"""Four Suzanne meshes sledging face-down on a 20 deg slope, each with a different grain.

    ./run.sh matchstick_implementation/suzanne.py              print the results
    ./run.sh matchstick_implementation/suzanne.py --viewer     watch in the browser (red strokes show each mesh's grain)

The slope's grain runs straight downhill and blends with each mesh's grain at contact
(paper Eqs. 5-11; mu = 0.3, mu_t = 0.1, mu_b = 1.0):

    none:        slope grain only; slides fast
    crown-chin:  parallel to the slope's grain; slides fast
    rings:       perpendicular to it; isotropic mu = 0.3, slides slowly
    diagonal:    45 deg off; intermediate speed, drifts sideways

Set MESH_FILE to use another model, or edit GRAINS to try other grains.
"""

import math
import os

import numpy as np

from newton.solvers import matchstick as msk

import mesh_grain as mg
import scene_utils as su

MESH_FILE = os.path.join(os.path.dirname(__file__), "assets", "suzanne.obj")
MESH_SCALE = 0.25  # ~2.7 m ear to ear in the file, ~0.7 m after scaling
SPACING = 1.6  # spacing across the slope [m]
START_V = -4.0  # start position down the slope [m]
COLOR = (0.82, 0.62, 0.42)
SLOPE_GRAIN = (0.0, 1.0, 0.0)  # straight downhill

# Face down, crown downhill. Columns: mesh x (ear to ear), y (face to back of head)
# and z (chin to crown), expressed in slope (u, v, w).
FACE_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def diagonal(points, normals):
    """Example custom grain: 45 deg between crown-chin and ear-to-ear.
    Receives per-vertex points and normals; may return one direction for all."""
    return np.array([1.0, 0.0, 1.0])


# Grain per mesh, in Blender's mesh frame: x ear to ear, -y out of the face, z chin to crown
GRAINS = {
    "none": None,
    "crown-chin": lambda mesh: mg.grain_direction(mesh, (0.0, 0.0, 1.0)),
    "rings": lambda mesh: mg.grain_rings(mesh, axis=(0.0, 0.0, 1.0)),
    "diagonal": lambda mesh: mg.grain_from_function(mesh, diagonal),
}


def build():
    mesh = mg.load_mesh(MESH_FILE, scale=MESH_SCALE)
    b = su.new_builder()
    b.begin_world()
    # Infinite plane: a finite plane produces spurious contacts with open meshes like Suzanne
    ramp = su.Ramp(b, su.ANGLE_DEG, width=0.0, length=0.0)
    monkeys = []
    for u, v in su.row(len(GRAINS), SPACING, START_V):
        monkeys.append(su.add_mesh(b, ramp, mesh, u, v, rot=FACE_DOWN, color=COLOR))
    b.end_world()
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_grain(ramp.shape, msk.GrainType.CONSTANT, direction=SLOPE_GRAIN)
    lines = []
    for (body, shape), (name, make_grain) in zip(monkeys, GRAINS.items()):
        if make_grain is None:
            continue
        grain = make_grain(mesh)
        ms.set_mesh_grain(shape, grain)
        lines.append(mg.GrainLines(mesh, grain, body, f"grain_{name}"))

    def draw(viewer, state):
        for grain_lines in lines:
            grain_lines.log(viewer, state)

    return model, su.make_solver(model, ms), ms, ramp, draw


def report(frames, times, ramp):
    half = len(times) // 2
    print(f"{'grain':>12}{'accel':>8}{'down':>8}{'across':>8}{'path angle':>12}")
    for i, name in enumerate(GRAINS):
        uv = ramp.to_ramp(frames[:, i])[:, :2]  # (u, v) on the slope over time
        distance = np.linalg.norm(uv[half:] - uv[half], axis=1)
        accel = 2.0 * np.polyfit(times[half:], distance, 2)[0]  # fitted over the second half
        across, down = uv[-1] - uv[0]
        moved = math.hypot(across, down) > 0.01
        angle = math.degrees(math.atan2(across, down)) if moved else float("nan")
        print(f"{name:>12}{accel:8.3f}{down:8.2f}{across:8.2f}{angle:12.1f}")
    print(f"after {times[-1]:.1f} s: accel [m/s^2], down/across the slope [m], path angle from the fall line [deg]")


if __name__ == "__main__":
    su.run_scene(build, report)
