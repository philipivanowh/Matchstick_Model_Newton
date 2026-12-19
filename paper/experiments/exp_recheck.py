"""Re-checks behind two statements in Section 4.

    ./run.sh paper/experiments/exp_recheck.py

1. The unit tests with the matchstick kernel switched off: which ones fail.
2. The Suzanne meshes: how far each one tilts away from lying flat on the slope.

Writes paper/data/recheck.json.
"""

import math
import unittest

import numpy as np

import common as c
from newton._src.solvers.matchstick import solver_matchstick as sm
from newton.solvers import SolverMuJoCo

import scene_utils as su


def tests_without_kernel():
    original = sm.SolverMuJoCoMatchstick._convert_contacts_to_mjwarp
    sm.SolverMuJoCoMatchstick._convert_contacts_to_mjwarp = SolverMuJoCo._convert_contacts_to_mjwarp
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName("newton.tests.test_matchstick")
        result = unittest.TextTestRunner(verbosity=0).run(suite)
    finally:
        sm.SolverMuJoCoMatchstick._convert_contacts_to_mjwarp = original
    failed = sorted(t.id().split(".")[-1] for t, _ in result.failures + result.errors)
    print(f"kernel off: {result.testsRun} tests, {len(failed)} failed: {failed}", flush=True)
    return {"tests": result.testsRun, "failed": failed}


def quat_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def suzanne_tilt():
    import suzanne

    model, solver, _, ramp, _ = suzanne.build()
    q, times = c.run(model, solver, su.SECONDS)
    normal = ramp.R[:, 2]
    out = {}
    for i, name in enumerate(suzanne.GRAINS):
        up0 = quat_matrix(q[0, i, 3:7]).T @ normal  # body-frame direction that starts along the slope normal
        tilt = np.array([math.degrees(math.acos(np.clip(quat_matrix(f[3:7]) @ up0 @ normal, -1.0, 1.0)))
                         for f in q[:, i]])
        over = np.where(tilt > 45.0)[0]
        out[name] = {"max_tilt": float(tilt.max()), "tips_at": float(times[over[0]]) if len(over) else None}
        if name == "diagonal":  # angle between its grain and the slope's (downhill) grain, over time
            g = np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0)  # suzanne.diagonal, in the mesh frame
            down = ramp.R[:, 1]
            angle = []
            for f in q[:, i]:
                w = quat_matrix(f[3:7]) @ g
                w -= normal * np.dot(w, normal)
                angle.append(math.degrees(math.acos(abs(np.dot(w, down)) / np.linalg.norm(w))))
            out[name]["grain_angle"] = {"start": angle[0], "end": angle[-1], "max": max(angle),
                                        "times": [float(t) for t in times[::40]], "values": angle[::40]}
            print(f"    diagonal grain vs slope grain: {angle[0]:.1f} deg at start, {angle[-1]:.1f} deg at "
                  f"{times[-1]:.1f} s, samples {[round(a) for a in angle[::40]]}", flush=True)
        print(f"{name:>12}: max tilt {tilt.max():6.1f} deg, past 45 deg at "
              f"{out[name]['tips_at'] if len(over) else 'never'}", flush=True)
    return out


if __name__ == "__main__":
    c.save_json("recheck.json", {"tests_without_kernel": tests_without_kernel(), "suzanne_tilt": suzanne_tilt()})
