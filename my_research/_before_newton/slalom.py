"""Slaloming: the slope's grain weaves, steering a column of cubes along one path (paper Fig. 3).

    ./run.sh my_research/slalom.py
    ./run.sh my_research/slalom.py --viewer
"""

import math

import matchstick as msk
import scene_utils as su

A = 0.6  # how far the path swings to each side [m]
L = 4.5  # length of one full swing [m]
V0 = -1.0  # where the path crosses the centre line [m]
CUBE_GAP = 1.0  # distance between cubes in the column [m]


def start(i):
    """Where cube i starts: on the weaving path, i gaps further up the slope."""
    v = V0 - i * CUBE_GAP
    u = A * math.sin(2 * math.pi * (-i * CUBE_GAP) / L)
    return u, v


CUBE_STARTS = [start(i) for i in range(5)]


def build():
    model, ramp = su.cube_scene(CUBE_STARTS)
    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_structure(ramp.shape, msk.SLALOM, params=(A, L, V0))
    return model, su.make_solver(model, ms), ms, ramp


if __name__ == "__main__":
    su.run_scene(build)
