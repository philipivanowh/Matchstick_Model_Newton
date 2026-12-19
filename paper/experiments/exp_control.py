"""Controls for the paper: cone shape alone, and the friction ratio.

    ./run.sh paper/experiments/exp_control.py      (run alone: it times steps)

1. Cone shape and cost. With the grain along the fall line a box slides the same way for any
   mu_b >= mu_t (Eq. 9 then depends on mu_t only), so sweeping mu_b changes the cone's shape
   and nothing else. The same sweep with grain 45 deg off the fall line adds sliding at an
   angle to the grain. 64 boxes, one per world, 20 deg slope, mu_t = 0.1.
2. Friction ratio and slide direction. Grain 40 deg off the fall line on a 25 deg slope, the
   same mu_t and the same sweep of mu_b, against Eqs. 8-9.

Writes paper/data/control.json.
"""

import math
import time

import numpy as np
import warp as wp

import common as c
from newton.solvers import SolverMuJoCoMatchstick
from newton.solvers import matchstick as msk

import scene_utils as su

MU_T = 0.1
MU_BS = [0.1, 0.2, 0.5, 1.0, 2.0]  # 0.1 is a round cone


def slopes(n, alpha, phi):
    """n worlds, each a slope with grain phi [deg] off the fall line and one flat box."""
    b = su.new_builder()
    ramps = []
    for _ in range(n):
        b.begin_world()
        ramp = su.Ramp(b, alpha, width=0.0, length=0.0)
        su.add_box(b, ramp, 0.0, -4.0, 0.15, 0.15, 0.05)
        b.end_world()
        ramps.append(ramp)
    return b.finalize(skip_validation_joints=True), ramps


def set_grain(ms, ramps, phi):
    p = math.radians(phi)
    for r in ramps:
        ms.set_grain(r.shape, msk.GrainType.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))


def cone_shape(phi, n_worlds=64, steps=200, warm=40):
    out = []
    for mu_b in MU_BS:
        model, ramps = slopes(n_worlds, 20.0, phi)
        ms = msk.Matchstick(model, mu=0.3, mu_t=MU_T, mu_b=mu_b)
        set_grain(ms, ramps, phi)
        solver = SolverMuJoCoMatchstick(model, ms, iterations=100, ls_iterations=50)
        s0, s1, ctrl = model.state(), model.state(), model.control()
        start = s0.body_q.numpy()[:, :3].copy()
        for _ in range(warm):
            solver.step(s0, s1, ctrl, None, c.DT)
            s0, s1 = s1, s0
        times, iters = [], []
        for _ in range(steps):
            wp.synchronize()
            t0 = time.perf_counter()
            solver.step(s0, s1, ctrl, None, c.DT)
            wp.synchronize()
            times.append(time.perf_counter() - t0)
            s0, s1 = s1, s0
            iters.append(float(np.mean(solver.mjw_data.solver_niter.numpy())))
        moved = float(np.mean(np.linalg.norm(s0.body_q.numpy()[:, :3] - start, axis=1)))
        row = {"phi": phi, "mu_b": mu_b, "ratio": mu_b / MU_T, "iterations": float(np.mean(iters)),
               "median_ms": 1e3 * float(np.median(times)), "moved": moved}
        out.append(row)
        print(f"grain {phi:2.0f} deg, mu_b/mu_t {row['ratio']:4.0f}: iterations {row['iterations']:.2f}, "
              f"{row['median_ms']:.2f} ms/step, boxes moved {moved:.4f} m", flush=True)
    return out


def ratio_direction(alpha=25.0, phi=40.0):
    model, ramps = slopes(len(MU_BS), alpha, phi)
    ms = msk.Matchstick(model, mu=0.3, mu_t=MU_T, mu_b=1.0)
    set_grain(ms, ramps, phi)
    for r, mu_b in zip(ramps, MU_BS):
        ms.set_friction(r.shape, 0.3, MU_T, mu_b)  # this slope's own (mu, mu_t, mu_b)
    q, times = c.run(model, SolverMuJoCoMatchstick(model, ms, iterations=100, ls_iterations=50), 3.0)
    out = []
    for i, mu_b in enumerate(MU_BS):
        accel, beta, _ = c.slide_stats(ramps[i], q[:, i], times)
        psi_th, a_th = c.steady_slide(alpha, phi, MU_T, mu_b)
        row = {"mu_b": mu_b, "ratio": mu_b / MU_T, "accel": accel, "accel_theory": a_th,
               "psi": phi - beta, "psi_theory": psi_th}
        out.append(row)
        print(f"ratio {row['ratio']:4.0f}: accel {accel:.3f} (theory {a_th:.3f}), "
              f"psi {row['psi']:.2f} (theory {psi_th:.2f}) deg", flush=True)
    return out


if __name__ == "__main__":
    c.save_json("control.json", {"cone_shape": cone_shape(0.0), "cone_shape_oblique": cone_shape(45.0),
                                 "ratio_direction": ratio_direction()})
