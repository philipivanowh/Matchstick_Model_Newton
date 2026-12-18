"""The slide-angle check (test_slide_angle.py) laid out to watch: one slope per case.

    ./suzanne.sh live slide_angle          watch it live in Polyscope
    ./run.sh my_research/slide_angle.py    print how far each box moved

Rows, front to back: no grain, grain along the fall line, grain at 45 deg, grain
across. Columns, left to right: the slope tilted 2, 1 and 0.5 deg BELOW the angle
where the box should start to slide, then 0.5, 1 and 2 deg ABOVE it. So in every
row the three boxes on the left must stay put and the three on the right slide.
Each slope is its own world, set apart from the others, so nothing touches.
"""

import math

import numpy as np
import warp as wp

import matchstick as msk
import newton
import scene_utils as su
from test_slide_angle import CASES, MU, MU_B, MU_T, OFFSETS, critical_angle

SLOPE_W, SLOPE_L = 2.0, 10.0  # [m] each slope's width and length
COL, ROW = 3.0, 12.0  # [m] distance between slopes side by side (x) and row to row (y)
START_V = -4.0  # [m] where each box starts, down its slope from the slope's centre


class PlacedRamp(su.Ramp):
    """A scene_utils.Ramp centred at `at` instead of the origin, with the same
    (u, v, w) coordinates: u across, v down the slope, w out of it."""

    def __init__(self, builder, angle_deg, at, width, length):
        self.at = np.asarray(at, dtype=float)
        self.alpha = math.radians(angle_deg)
        self.q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -self.alpha)
        self.R = np.array(wp.quat_to_matrix(self.q), dtype=float).reshape(3, 3)  # columns: u, v, w
        self.origin, self.v_center = self.at, 0.0
        self.shape = builder.add_shape_plane(
            body=-1, xform=wp.transform(wp.vec3(*self.at), self.q), width=width, length=length,
            cfg=newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0))
        # where live_scene.py draws this slope's grain strokes
        self.u_range, self.v_range, self.field_grid = (-0.6, 0.6), (-4.5, 4.5), (3, 10)

    def to_world(self, u, v, w=0.0):
        return self.at + self.R @ np.array([u, v, w], dtype=float)

    def to_ramp(self, p_world):
        return (np.asarray(p_world, dtype=float) - self.at) @ self.R


def build():
    b = su.new_builder()
    ramps = []
    for row, (name, phi) in enumerate(CASES):
        for col, off in enumerate(OFFSETS):
            b.begin_world()
            ramp = PlacedRamp(b, critical_angle(phi) + off, (col * COL, row * ROW, 0.0), SLOPE_W, SLOPE_L)
            su.add_box(b, ramp, 0.0, START_V, 0.15, 0.15, 0.05, color=su.CUBE_COLOR)  # flat box: no tipping
            b.end_world()
            ramp.case, ramp.phi, ramp.offset = name, phi, off
            ramps.append(ramp)
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=MU, mu_t=MU_T, mu_b=MU_B)
    for r in ramps:
        if r.phi is not None:  # the slope's grain; the boxes have none
            p = math.radians(r.phi)
            ms.set_structure(r.shape, msk.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))  # local y = down-slope
    return model, su.make_solver(model, ms), ms, ramps


if __name__ == "__main__":
    model, solver, ms, ramps = build()
    frames, _ = su.simulate(model, solver, 2.0)
    moved = np.linalg.norm(frames[-1] - frames[0], axis=1)  # one box per slope, in slope order
    print(f"{'metres moved in 2 s':<16}" + "".join(f"{o:+8.1f}" for o in OFFSETS) + "   (deg from the slide angle)")
    for row, (name, _) in enumerate(CASES):
        print(f"{name:<16}" + "".join(f"{moved[row * len(OFFSETS) + c]:8.3f}" for c in range(len(OFFSETS))))
