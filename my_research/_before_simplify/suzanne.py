"""Suzanne with her own grain: four Blender monkeys sledge face-down down the slope.

    ./run.sh my_research/suzanne.py
    ./run.sh my_research/suzanne.py --viewer

Each monkey is the same mesh with a different grain painted on it. The slope has
no grain, so where a monkey touches, her grain alone sets the friction (the
zero-structure rule in MATCHSTICK.md). In the viewer the red strokes on each
monkey are her grain. On the 20 deg slope (mu = 0.3, mu_t = 0.1, mu_b = 1.0):

    none:        isotropic mu = 0.3, slides slowly (accel 0.59)
    crown-chin:  grain runs down the slope where she touches, mu_t = 0.1 (accel 2.43)
    rings:       grain runs across the slope, mu_b = 1.0 > tan 20 deg, she sticks
    diagonal:    slides along her grain at 45 deg, yaws, then trips over

Swap MESH_FILE for any OBJ/STL/PLY to use your own model, and edit GRAINS to
paint your own grain (see mesh_grain.py for the building blocks).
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
START_V = -4.0
COLOR = (0.82, 0.62, 0.42)

# Face down, crown pointing down the slope. Columns: where the mesh's x (ear to
# ear), y (face to back of head) and z (chin to crown) point in ramp (u, v, w).
FACE_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def diagonal(points, normals):
    """An example of your own grain: combed at 45 deg between crown-chin and ear-ear.
    Gets every vertex and its normal; returns a direction per vertex (or one for all).
    Directions are in the mesh's frame and get projected onto the surface for you."""
    return np.array([1.0, 0.0, 1.0])


# name -> function(mesh) returning one grain row per vertex, or None for no grain.
# Mesh frame (Blender's): x ear to ear, -y out of the face, z chin to crown.
GRAINS = {
    "none": None,
    "crown-chin": lambda m: mg.grain_direction(m, (0.0, 0.0, 1.0)),
    "rings": lambda m: mg.grain_rings(m, axis=(0.0, 0.0, 1.0)),
    "diagonal": lambda m: mg.grain_from_function(m, diagonal),
}


def build():
    mesh = mg.load_mesh(MESH_FILE, scale=MESH_SCALE)
    b = su.new_builder()
    b.begin_world()
    # Infinite slope: Newton gives bogus contacts, metres away at the plane's
    # edge, between a FINITE plane and an open mesh like Suzanne.
    ramp = su.Ramp(b, su.ANGLE_DEG, width=0.0, length=0.0)
    monkeys = []
    for (u, v) in su.row(len(GRAINS), SPACING, START_V):
        monkeys.append(su.add_mesh(b, ramp, mesh, u, v, rot=FACE_DOWN, color=COLOR))
    b.end_world()
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)  # the slope keeps zero structure


    SLOPE_GRAIN = (0.0, 1.0, 0.0)
    ms.set_structure(ramp.shape, msk.CONSTANT, direction=SLOPE_GRAIN)

    lines = []
    for (body, shape), (name, make) in zip(monkeys, GRAINS.items()):
        if make is None:
            continue
        grain = make(mesh)
        ms.set_mesh_grain(shape, grain)
        lines.append(mg.GrainLines(mesh, grain, body, f"grain_{name}"))

    def draw(viewer, state):
        for g in lines:
            g.log(viewer, state)

    return model, su.make_solver(model, ms), ms, ramp, draw


def report(frames, times, ramp):
    k = len(times) // 2
    print(f"{'grain':>12}{'accel':>8}{'down':>8}{'across':>8}{'path angle':>12}")
    for i, name in enumerate(GRAINS):
        uv = ramp.to_ramp(frames[:, i])[:, :2]
        accel = np.polyfit(times[k:], np.linalg.norm(uv[k:] - uv[k], axis=1), 2)[0] * 2.0  # second half, as box_grain
        du, dv = uv[-1] - uv[0]
        angle = math.degrees(math.atan2(du, dv)) if math.hypot(du, dv) > 0.01 else float("nan")
        print(f"{name:>12}{accel:8.3f}{dv:8.2f}{du:8.2f}{angle:12.1f}")
    print(f"after {times[-1]:.1f} s: accel [m/s^2], down/across the slope [m], path angle from the fall line [deg]")


if __name__ == "__main__":
    su.run_scene(build, report)
