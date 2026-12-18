"""Uniform grain: the slope's grain runs straight downhill (paper Fig. 3).

    ./run.sh matchstick_implementation/uniform.py
    ./run.sh matchstick_implementation/uniform.py --viewer
"""

from newton.solvers import matchstick as msk

import scene_utils as su

DIRECTION = (0.0, 1.0, 0.0)  # straight downhill
CUBE_STARTS = su.row(7, 0.8, -4.0)  # 7 cubes, 0.8 m apart, 4 m up the slope


def build():
    model, ramp = su.cube_scene(CUBE_STARTS)
    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_grain(ramp.shape, msk.GrainType.CONSTANT, direction=DIRECTION)
    return model, su.make_solver(model, ms), ms, ramp


if __name__ == "__main__":
    su.run_scene(build)
