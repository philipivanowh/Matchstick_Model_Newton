"""Slope grain and box grain: three boxes whose grain is at 0, 45 and 90 deg to the slope's.

    ./run.sh my_research/box_grain.py
    ./run.sh my_research/box_grain.py --viewer

The two grains blend (paper Eqs. 5, 7, 10, 11; mu = 0.3, mu_t = 0.1, mu_b = 1.0):

    box grain 0 deg:   d = 1,   mu_t = 0.1, mu_b = 1.0
    box grain 45 deg:  d = 0.5, mu_t = 0.2, mu_b = 0.65, easy direction at 22.5 deg
    box grain 90 deg:  d = 0,   mu_t = mu_b = 0.3
"""

import math

import numpy as np

import matchstick as msk
import scene_utils as su

SLOPE_GRAIN = (0.0, 1.0, 0.0)  # straight down the slope
BOX_GRAIN_ANGLES = (0.0, 45.0, 90.0)  # each box's grain, measured from the slope's [deg]
SPACING = 1.5  # distance between boxes across the slope [m]
START_V = -4.0  # where they start, measured down the slope [m]


def build():
    b = su.new_builder()
    b.begin_world()
    ramp = su.Ramp(b, su.ANGLE_DEG, width=16.0, length=24.0)
    boxes = []
    for u, v in su.row(len(BOX_GRAIN_ANGLES), SPACING, START_V):
        _, shape = su.add_box(b, ramp, u, v, su.HALF, su.HALF, su.HALF, color=su.CUBE_COLOR)
        boxes.append(shape)
    b.end_world()
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_structure(ramp.shape, msk.CONSTANT, direction=SLOPE_GRAIN)
    for shape, angle in zip(boxes, BOX_GRAIN_ANGLES):
        a = math.radians(angle)
        ms.set_structure(shape, msk.CONSTANT, direction=(math.sin(a), math.cos(a), 0.0))
    return model, su.make_solver(model, ms), ms, ramp


def report(frames, times, ramp):
    half = len(times) // 2
    print(f"{'box grain':>10}{'accel':>8}{'path angle':>12}{'travel':>8}")
    for i, angle in enumerate(BOX_GRAIN_ANGLES):
        uv = ramp.to_ramp(frames[:, i])[:, :2]  # (u, v) on the slope over time
        distance = np.linalg.norm(uv[half:] - uv[half], axis=1)
        accel = 2.0 * np.polyfit(times[half:], distance, 2)[0]  # fitted over the second half
        across, down = uv[-1] - uv[half]
        path_angle = math.degrees(math.atan2(across, down))
        travel = np.linalg.norm(uv[-1] - uv[0])
        print(f"{angle:10.0f}{accel:8.3f}{path_angle:12.2f}{travel:8.2f}")


if __name__ == "__main__":
    su.run_scene(build, report)
