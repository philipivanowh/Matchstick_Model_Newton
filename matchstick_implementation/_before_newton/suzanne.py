"""Four Blender monkeys (Suzanne) sledge face-down down a 20 deg slope, each with her own grain.

    ./run.sh my_research/suzanne.py              print the results
    ./run.sh my_research/suzanne.py --viewer     watch in the browser (red strokes = each monkey's grain)

The slope's own grain runs straight down it, and blends with each monkey's grain
where they touch (paper Eqs. 5-11; mu = 0.3, mu_t = 0.1, mu_b = 1.0):

    none:        the slope's grain alone decides: slides fast, like a box with grain along
    crown-chin:  her grain is parallel to the slope's: slides fast
    rings:       her grain crosses the slope's at right angles: plain mu = 0.3, slides slowly
    diagonal:    her grain is 45 deg off the slope's: in between, and she veers sideways

Use your own model by changing MESH_FILE; paint your own grain by editing GRAINS.
"""

import math
import os

import numpy as np

import matchstick as msk
import mesh_grain as mg
import scene_utils as su

MESH_FILE = os.path.join(os.path.dirname(__file__), "assets", "suzanne.obj")
MESH_SCALE = 0.25  # Suzanne is ~2.7 m ear to ear in the file; this makes her ~0.7 m
SPACING = 1.6  # distance between monkeys across the slope [m]
START_V = -4.0  # where they start, measured down the slope [m]
COLOR = (0.82, 0.62, 0.42)
SLOPE_GRAIN = (0.0, 1.0, 0.0)  # the slope's grain: straight down it

# Face down, crown pointing down the slope. Columns: where the mesh's x (ear to ear),
# y (face to back of head) and z (chin to crown) point, in slope (u, v, w).
FACE_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def diagonal(points, normals):
    """Example of your own grain: 45 deg between crown-chin and ear-to-ear.
    Gets each vertex and its normal; returns a direction (here one for all)."""
    return np.array([1.0, 0.0, 1.0])


# Each monkey's grain. Mesh frame (Blender's): x ear to ear, -y out of the face, z chin to crown.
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
    # Infinite slope: Newton makes bogus contacts between a FINITE plane and an open mesh like Suzanne.
    ramp = su.Ramp(b, su.ANGLE_DEG, width=0.0, length=0.0)
    monkeys = []
    for u, v in su.row(len(GRAINS), SPACING, START_V):
        monkeys.append(su.add_mesh(b, ramp, mesh, u, v, rot=FACE_DOWN, color=COLOR))
    b.end_world()
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_structure(ramp.shape, msk.CONSTANT, direction=SLOPE_GRAIN)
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
