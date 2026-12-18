"""Channelling: the slope's grain converges, pulling a row of cubes together (paper Fig. 3).

    ./run.sh my_research/channel.py
    ./run.sh my_research/channel.py --viewer
"""

import matchstick as msk
import scene_utils as su

K = 0.45  # how quickly the grain converges
X0 = 0.0  # the line it converges onto [m]
CUBE_STARTS = su.row(7, 0.8, -4.0)  # 7 cubes, 0.8 m apart, 4 m up the slope


def build():
    model, ramp = su.cube_scene(CUBE_STARTS)
    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_structure(ramp.shape, msk.CHANNEL, params=(K, X0))
    return model, su.make_solver(model, ms), ms, ramp


if __name__ == "__main__":
    su.run_scene(build)
