"""Checks on MuJoCo's cone: coefficient order, time step and impratio.

    ./run.sh paper/experiments/exp_checks.py

1. Order: the same cone written as (mu_b, mu_t) with frame (n, b, t) instead of (mu_t, mu_b)
   with (n, t, b). A box that should stick shows how far it creeps.
2. Slide direction against dt = 1/960 s and impratio = 10.

Writes paper/data/checks.json.
"""

import math

import numpy as np
import warp as wp

import common as c
from newton.solvers import SolverMuJoCo, SolverMuJoCoMatchstick
from newton.solvers import matchstick as msk
from newton._src.core.types import vec5
from newton._src.solvers.matchstick.matchstick import (
    MatchstickData,
    contact_friction,
    contact_side,
    matchstick_cone,
)

import scene_utils as su


@wp.kernel
def swapped_kernel(
    nacon: wp.array[int],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction_out: wp.array[vec5],
    contact_geom: wp.array[wp.vec2i],
    contact_world: wp.array[int],
    geom_to_shape: wp.array2d[wp.int32],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    data: MatchstickData,
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    frame = contact_frame[i]
    n = frame[0]
    p = contact_pos[i]
    world = contact_world[i]
    shape_a = geom_to_shape[world, contact_geom[i][0]]
    shape_b = geom_to_shape[world, contact_geom[i][1]]
    sA, fa, oa = contact_side(data, shape_a, p, n, shape_body, shape_transform, body_q, shape_scale)
    sB, fb, ob = contact_side(data, shape_b, p, n, shape_body, shape_transform, body_q, shape_scale)
    friction = contact_friction(data, fa, oa, fb, ob)
    t, mu_t, mu_b = matchstick_cone(sA, sB, frame[1], friction)
    b = wp.cross(n, t)
    # Same ellipse, axes listed the other way round
    contact_frame[i] = wp.mat33(n[0], n[1], n[2], b[0], b[1], b[2], t[0], t[1], t[2])
    f = contact_friction_out[i]
    contact_friction_out[i] = vec5(mu_b, mu_t, f[2], f[3], f[4])


class SwappedMatchstick(SolverMuJoCoMatchstick):
    def _convert_contacts_to_mjwarp(self, model, state_in, contacts):
        SolverMuJoCo._convert_contacts_to_mjwarp(self, model, state_in, contacts)
        d = self.mjw_data.contact
        wp.launch(swapped_kernel, dim=self.mjw_data.naconmax,
                  inputs=[self.mjw_data.nacon, d.pos, d.frame, d.friction, d.geom, d.worldid,
                          self.mjc_geom_to_newton_shape, model.shape_body, model.shape_transform,
                          state_in.body_q, model.shape_scale, self.matchstick.data()],
                  device=model.device)


def slopes(alpha, phis):
    b = su.new_builder()
    ramps = []
    for _ in phis:
        b.begin_world()
        ramp = su.Ramp(b, alpha, width=0.0, length=0.0)
        su.add_box(b, ramp, 0.0, -4.0, 0.15, 0.15, 0.05)
        b.end_world()
        ramps.append(ramp)
    model = b.finalize(skip_validation_joints=True)
    ms = msk.Matchstick(model, mu=c.MU, mu_t=c.MU_T, mu_b=c.MU_B)
    for ramp, phi in zip(ramps, phis):
        p = math.radians(phi)
        ms.set_grain(ramp.shape, msk.GrainType.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))
    return model, ms, ramps


def order_check():
    """25 deg slope: grain 85 deg sticks in theory; grain 0 and 40 deg slide."""
    phis = [85.0, 0.0, 40.0]
    out = {}
    for name, cls in (("mu_t first", SolverMuJoCoMatchstick), ("mu_b first", SwappedMatchstick)):
        model, ms, ramps = slopes(25.0, phis)
        solver = cls(model, ms, iterations=100, ls_iterations=50)
        q, times = c.run(model, solver, 3.0)
        rows = []
        for i, phi in enumerate(phis):
            moved = float(np.linalg.norm(q[-1, i, :3] - q[0, i, :3]))
            accel, beta, _ = c.slide_stats(ramps[i], q[:, i], times)
            rows.append({"phi": phi, "moved": moved, "accel": accel, "psi": phi - beta})
        out[name] = rows
        print(name, rows, flush=True)
    return out


def direction_check():
    """Slide direction on a 25 deg slope under a smaller step and a larger impratio."""
    phis = [40.0, 60.0, 75.0]
    out = {"theory": [{"phi": p, "psi": c.steady_slide(25.0, p, c.MU_T, c.MU_B)[0],
                       "accel": c.steady_slide(25.0, p, c.MU_T, c.MU_B)[1]} for p in phis]}
    for name, dt, kwargs in (("dt 1/240", 1 / 240, {}), ("dt 1/960", 1 / 960, {}),
                             ("impratio 10", 1 / 240, {"impratio": 10.0})):
        model, ms, ramps = slopes(25.0, phis)
        solver = SolverMuJoCoMatchstick(model, ms, iterations=100, ls_iterations=50, **kwargs)
        q, times = c.run(model, solver, 3.0, dt=dt, record_every=int(round(4 * (1 / 240) / dt)))
        rows = []
        for i, phi in enumerate(phis):
            accel, beta, _ = c.slide_stats(ramps[i], q[:, i], times)
            rows.append({"phi": phi, "accel": accel, "psi": phi - beta})
        out[name] = rows
        print(name, rows, flush=True)
    print("theory", out["theory"], flush=True)
    return out


def main():
    c.save_json("checks.json", {"order": order_check(), "direction": direction_check()})


if __name__ == "__main__":
    main()
