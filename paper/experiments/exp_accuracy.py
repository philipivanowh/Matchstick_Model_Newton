"""Accuracy experiments: critical angles, oblique sliding and the two-grain blend.

    ./run.sh paper/experiments/exp_accuracy.py

Writes paper/data/accuracy.json.
"""

import math
import time

import numpy as np

import common as c
from newton.solvers import matchstick as msk

import scene_utils as su

BOX = (0.15, 0.15, 0.05)  # flat box half-sizes [m]: tips only past ~72 deg


def build_slopes(cases, mu=c.MU, mu_t=c.MU_T, mu_b=c.MU_B):
    """One world per case. cases: list of (slope angle [deg], slope grain [deg] or None, box grain [deg] or None)."""
    b = su.new_builder()
    ramps = []
    for alpha, _, _ in cases:
        b.begin_world()
        ramp = su.Ramp(b, alpha, width=0.0, length=0.0)  # infinite: fast boxes travel ~15 m
        _, box = su.add_box(b, ramp, 0.0, -4.0, *BOX)
        b.end_world()
        ramps.append((ramp, box))
    model = b.finalize(skip_validation_joints=True)
    ms = msk.Matchstick(model, mu=mu, mu_t=mu_t, mu_b=mu_b)
    for (ramp, box), (_, slope_grain, box_grain) in zip(ramps, cases):
        if slope_grain is not None:
            p = math.radians(slope_grain)
            ms.set_grain(ramp.shape, msk.GrainType.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))
        if box_grain is not None:
            p = math.radians(box_grain)
            ms.set_grain(box, msk.GrainType.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))
    return model, su.make_solver(model, ms), [r for r, _ in ramps]


def critical_angles():
    """Stick/slide bracket and fitted onset angle for grain directions 0..90 deg and no grain."""
    phis = [None, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    offsets = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0]
    cases = []
    for phi in phis:
        ac = c.critical_angle(phi)
        cases += [(ac + o, phi, None) for o in offsets]
    model, solver, ramps = build_slopes(cases)
    t0 = time.perf_counter()
    q, times = c.run(model, solver, 3.0)
    wall = time.perf_counter() - t0
    out = []
    for k, phi in enumerate(phis):
        ac = c.critical_angle(phi)
        rows = []
        for j, o in enumerate(offsets):
            i = k * len(offsets) + j
            moved = float(np.linalg.norm(q[-1, i, :3] - q[0, i, :3]))
            accel, beta, _ = c.slide_stats(ramps[i], q[:, i], times)
            theory = c.steady_slide(ac + o, phi if phi is not None else 0.0,
                                    c.MU_T if phi is not None else c.MU, c.MU_B if phi is not None else c.MU)
            rows.append({"offset": o, "alpha": ac + o, "moved": moved, "accel": accel,
                         "accel_theory": None if theory is None else theory[1]})
        # Onset from the boxes that slid: zero of a line through (alpha, accel)
        slid = [r for r in rows if r["offset"] > 0]
        A = np.array([r["alpha"] for r in slid])
        fit = np.polyfit(A, [r["accel"] for r in slid], 1)
        fit_th = np.polyfit(A, [r["accel_theory"] for r in slid], 1)
        out.append({"phi": phi, "theory": ac, "fit": float(-fit[1] / fit[0]),
                    "fit_of_theory": float(-fit_th[1] / fit_th[0]), "rows": rows})
        print(f"phi {str(phi):>5}: theory {ac:6.2f}  fit {out[-1]['fit']:6.2f}  "
              f"(fit of exact accel {out[-1]['fit_of_theory']:6.2f})  moved "
              + " ".join(f"{r['moved']:.3f}" for r in rows), flush=True)
    return {"cases": out, "worlds": len(cases), "steps": len(times) * 4 - 4, "wall_s": wall}


def oblique(alpha=25.0):
    """A grainless box on a slope with grain at phi: acceleration and slide direction."""
    phis = [None, 0, 10, 20, 30, 40, 50, 60, 70, 75, 80, 85, 90]
    cases = [(alpha, phi, None) for phi in phis]
    model, solver, ramps = build_slopes(cases)
    q, times = c.run(model, solver, 3.0)
    out = []
    for i, phi in enumerate(phis):
        accel, beta, travel = c.slide_stats(ramps[i], q[:, i], times)
        yaw = c.yaw_on_slope(ramps[i], q[-1, i, 3:7])
        if phi is None:
            th = c.steady_slide(alpha, 0.0, c.MU, c.MU)
            psi_sim = None
        else:
            th = c.steady_slide(alpha, phi, c.MU_T, c.MU_B)
            psi_sim = phi - beta
        row = {"phi": phi, "accel": accel, "beta": beta, "psi": psi_sim, "travel": travel, "yaw": yaw,
               "accel_theory": None if th is None else th[1],
               "psi_theory": None if th is None else th[0],
               "beta_theory": None if th is None else (phi or 0.0) - th[0]}
        out.append(row)
        print(f"phi {str(phi):>5}: accel {accel:6.3f} (theory {row['accel_theory']})  "
              f"psi {psi_sim} (theory {row['psi_theory']})  travel {travel:.3f}  yaw {yaw:.2f}", flush=True)
    return {"alpha": alpha, "rows": out}


def blend(alpha=20.0):
    """Slope grain downhill, box grain at theta to it: the cone of Eqs. 5-11 against a straight slide."""
    thetas = [0, 15, 30, 45, 60, 75, 90]
    cases = [(alpha, 0.0, th) for th in thetas]
    model, solver, ramps = build_slopes(cases)
    q, times = c.run(model, solver, 3.0)
    out = []
    for i, th in enumerate(thetas):
        accel, beta, travel = c.slide_stats(ramps[i], q[:, i], times)
        yaw = c.yaw_on_slope(ramps[i], q[-1, i, 3:7])
        d = 1.0 - 2.0 * math.radians(th) / math.pi
        mu_t = d * c.MU_T + (1 - d) * c.MU
        mu_b = d * c.MU_B + (1 - d) * c.MU
        cone_angle = th / 2.0  # bisector of the two grains, from the fall line
        res = c.steady_slide(alpha, cone_angle, mu_t, mu_b)
        row = {"theta": th, "d": d, "mu_t": mu_t, "mu_b": mu_b, "accel": accel, "beta": beta,
               "travel": travel, "yaw": yaw,
               "accel_theory": None if res is None else res[1],
               "beta_theory": None if res is None else cone_angle - res[0]}
        out.append(row)
        print(f"theta {th:3d}: d {d:.3f} mu_t {mu_t:.3f} mu_b {mu_b:.3f}  accel {accel:.3f} "
              f"(theory {row['accel_theory']})  beta {beta:.2f} (theory {row['beta_theory']})  yaw {yaw:.2f}",
              flush=True)
    return {"alpha": alpha, "rows": out}


def main():
    result = {}
    print("== critical angles", flush=True)
    result["critical"] = critical_angles()
    print("== oblique sliding", flush=True)
    result["oblique"] = oblique()
    print("== two-grain blend", flush=True)
    result["blend"] = blend()
    c.save_json("accuracy.json", result)


if __name__ == "__main__":
    main()
