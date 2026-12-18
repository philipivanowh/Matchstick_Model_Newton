"""Five boxes, each on a slope tilted to exactly its critical angle.

    ./play.sh live slide_angle                           watch in Polyscope and tune each slope's friction
    ./run.sh matchstick_implementation/slide_angle.py    print how far each box moves in 2 s

Each slope's grain makes a different angle phi with the fall line (GRAIN_ANGLES), and the
slope is tilted to alpha_c = atan(1 / hypot(cos(phi) / mu_t, sin(phi) / mu_b)); see
test_slide_angle.py. The viewer has mu_t and mu_b sliders per slope. Tilts stay fixed, so
raising friction should hold the box and lowering it should let it slide. Each slope is
its own world.
"""

import math

import numpy as np
import warp as wp

import newton
from newton.solvers import matchstick as msk

import scene_utils as su
from test_slide_angle import MU, MU_B, MU_T, critical_angle

GRAIN_ANGLES = (0.0, 22.5, 45.0, 67.5, 90.0)  # slope grain from the fall line [deg]; None = no grain
SLOPE_WIDTH = 4.0  # [m]; wide enough for boxes drifting along the grain
SLOPE_LENGTH = 10.0  # [m]
SLOPE_GAP = 5.0  # spacing between slopes along x [m]
START_V = -4.0  # box start, downhill from the slope centre [m]


class PlacedRamp(su.Ramp):
    """Ramp centred at `at` instead of the origin; same (u, v, w) coordinates."""

    def __init__(self, builder, angle_deg, at, width, length):
        self.at = np.asarray(at, dtype=float)
        self.alpha = math.radians(angle_deg)
        self.q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -self.alpha)
        self.R = np.array(wp.quat_to_matrix(self.q), dtype=float).reshape(3, 3)  # columns: u, v, w
        self.origin = self.at
        self.v_center = 0.0
        cfg = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0)
        xform = wp.transform(wp.vec3(*self.at), self.q)
        self.shape = builder.add_shape_plane(body=-1, xform=xform, width=width, length=length, cfg=cfg)
        # Grain stroke layout for live_scene.py
        self.u_range = (-1.6, 1.6)
        self.v_range = (-4.5, 4.5)
        self.field_grid = (5, 10)

    def to_world(self, u, v, w=0.0):
        return self.at + self.R @ np.array([u, v, w], dtype=float)

    def to_ramp(self, p_world):
        return (np.asarray(p_world, dtype=float) - self.at) @ self.R


def build():
    b = su.new_builder()
    ramps = []
    for column, phi in enumerate(GRAIN_ANGLES):
        tilt = critical_angle(phi)
        b.begin_world()
        ramp = PlacedRamp(b, tilt, (column * SLOPE_GAP, 0.0, 0.0), SLOPE_WIDTH, SLOPE_LENGTH)
        box, _ = su.add_box(b, ramp, 0.0, START_V, 0.15, 0.15, 0.05, color=su.CUBE_COLOR)  # flat box: no tipping
        b.end_world()
        # Read by live_scene.py to show this slope's friction controls
        ramp.angle_deg = tilt
        ramp.phi = phi
        ramp.box_body = box
        ramps.append(ramp)
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=MU, mu_t=MU_T, mu_b=MU_B)
    for ramp in ramps:
        if ramp.phi is not None:  # only slopes have grain; local y is downhill
            p = math.radians(ramp.phi)
            ms.set_grain(ramp.shape, msk.GrainType.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))
        ms.set_friction(ramp.shape, MU, MU_T, MU_B)  # per slope, so the viewer can tune it
    return model, su.make_solver(model, ms), ms, ramps


if __name__ == "__main__":
    model, solver, ms, ramps = build()
    frames, _ = su.simulate(model, solver, 2.0)
    moved = np.linalg.norm(frames[-1] - frames[0], axis=1)  # one box per slope
    print(f"{'grain':>8}{'tilt = alpha_c':>16}{'moved in 2 s':>14}")
    for ramp in ramps:
        grain = "none" if ramp.phi is None else f"{ramp.phi:.1f}°"
        print(f"{grain:>8}{ramp.angle_deg:15.2f}°{moved[ramp.box_body]:12.3f} m")
