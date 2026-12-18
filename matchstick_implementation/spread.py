"""Spreading: diverging slope grain pushes a row of cubes apart (paper Fig. 3).

    ./run.sh matchstick_implementation/spread.py
    ./run.sh matchstick_implementation/spread.py --viewer
"""

from newton.solvers import matchstick as msk

import scene_utils as su

K = 0.25  # divergence rate
X0 = 0.0  # line the grain diverges from [m]
CUBE_STARTS = su.row(7, 0.4, -4.0)  # 7 cubes, 0.4 m apart, 4 m up the slope


def build():
    model, ramp = su.cube_scene(CUBE_STARTS)
    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_grain(ramp.shape, msk.GrainType.SPREAD, params=(K, X0))
    return model, su.make_solver(model, ms), ms, ramp


if __name__ == "__main__":
    su.run_scene(build)
