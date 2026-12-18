"""Slaloming: weaving slope grain steers a column of cubes along one path (paper Fig. 3).

    ./run.sh matchstick_implementation/slalom.py
    ./run.sh matchstick_implementation/slalom.py --viewer
"""

import math

from newton.solvers import matchstick as msk

import scene_utils as su

A = 0.6  # lateral amplitude [m]
L = 4.5  # wavelength [m]
V0 = -1.0  # where the path crosses the centre line [m]
CUBE_GAP = 1.0  # spacing along the column [m]


def start(i):
    """Start position of cube i: on the path, i gaps further uphill."""
    v = V0 - i * CUBE_GAP
    u = A * math.sin(2 * math.pi * (-i * CUBE_GAP) / L)
    return u, v


CUBE_STARTS = [start(i) for i in range(5)]


def build():
    model, ramp = su.cube_scene(CUBE_STARTS)
    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    ms.set_grain(ramp.shape, msk.GrainType.SLALOM, params=(A, L, V0))
    return model, su.make_solver(model, ms), ms, ramp


if __name__ == "__main__":
    su.run_scene(build)
