"""Behaviour experiments: grain fields steering cubes (paper Fig. 3), mesh grain and the ski course.

    ./run.sh paper/experiments/exp_behaviour.py

Writes paper/data/behaviour.json and paper/data/fields.npz.
"""

import math
import os
import time

import numpy as np

import common as c

import scene_utils as su

import channel
import slalom
import spread
import uniform


def field_scene(name, module):
    model, solver, ms, ramp = module.build()
    t0 = time.perf_counter()
    frames, times = su.simulate(model, solver, su.SECONDS)
    wall = time.perf_counter() - t0
    uv = np.stack([ramp.to_ramp(f)[:, :2] for f in frames])  # (frames, cubes, 2)

    # Grain on a grid, for streamlines in the figure
    us = np.linspace(-3.0, 3.0, 61)
    vs = np.linspace(-6.0, 4.0, 101)
    U, V = np.meshgrid(us, vs)
    local = np.stack([U.ravel(), ramp.local_v(V.ravel()), np.zeros(U.size)], axis=1)
    g = ms.grain_at(ramp.shape, local)[:, :2].reshape(len(vs), len(us), 2)

    start, end = uv[0], uv[-1]
    metrics = {"width_start": float(np.ptp(start[:, 0])), "width_end": float(np.ptp(end[:, 0])),
               "travel": float(np.mean(end[:, 1] - start[:, 1])), "wall_s": wall,
               "steps": int(round(su.SECONDS / c.DT))}
    if name == "slalom":
        path = slalom.A * np.sin(2 * math.pi * (uv[..., 1] - slalom.V0) / slalom.L)
        metrics["max_off_path"] = float(np.max(np.abs(uv[..., 0] - path)))
    print(name, metrics, flush=True)
    return metrics, {f"{name}_uv": uv, f"{name}_times": times, f"{name}_grain": g, f"{name}_us": us, f"{name}_vs": vs}


def mesh_scene():
    import suzanne

    model, solver, ms, ramp, _ = suzanne.build()
    t0 = time.perf_counter()
    frames, times = su.simulate(model, solver, su.SECONDS)
    wall = time.perf_counter() - t0
    rows = []
    for i, name in enumerate(suzanne.GRAINS):
        uv = ramp.to_ramp(frames[:, i])[:, :2]
        half = len(times) // 2
        distance = np.linalg.norm(uv[half:] - uv[half], axis=1)
        accel = 2.0 * np.polyfit(times[half:], distance, 2)[0]
        across, down = uv[-1] - uv[0]
        rows.append({"grain": name, "accel": float(accel), "down": float(down), "across": float(across)})
    a = math.radians(su.ANGLE_DEG)
    # Slope grain runs downhill. Mesh without grain: the slope decides (d = 1, mu_t along the fall line).
    # Crown-chin grain parallel to it: d = 1. Rings perpendicular: d = 0, isotropic mu.
    analytic = {
        "none": c.G * (math.sin(a) - c.MU_T * math.cos(a)),
        "crown-chin": c.G * (math.sin(a) - c.MU_T * math.cos(a)),
        "rings": max(0.0, c.G * (math.sin(a) - c.MU * math.cos(a))),
    }
    for r in rows:
        r["analytic"] = analytic.get(r["grain"])
    print("suzanne", rows, flush=True)
    return {"rows": rows, "wall_s": wall, "steps": int(round(su.SECONDS / c.DT)),
            "triangles": int(len(model.shape_source[1].indices) // 3) if model.shape_source[1] is not None else None}


def ski_scene():
    import ski

    out = {}
    arrays = {}
    for round_friction in (False, True):
        t0 = time.perf_counter()
        run, path = ski.autopilot_run(round_friction)
        wall = time.perf_counter() - t0
        key = "round" if round_friction else "matchstick"
        steps = int(round(run.time / ski.DT))
        out[key] = {"gates": int(run.passed), "of": len(run.gates),
                    "finish": None if run.finish_time is None else float(run.finish_time),
                    "sim_time": float(run.time), "steps": steps, "wall_s": wall,
                    "range": float(np.ptp(path[:, 0]))}
        arrays[f"ski_{key}_path"] = path
        print("ski", key, out[key], flush=True)
    ys = np.linspace(ski.START_Y, ski.FINISH_Y, 400)
    arrays["ski_centre"] = np.array([[float(ski.piste_centre(y)[0]), y] for y in ys])
    arrays["ski_gates"] = np.array(ski.gates())
    out["dt"] = ski.DT
    out["angle"] = ski.ANGLE_DEG
    return out, arrays


def main():
    result, arrays = {}, {}
    for name, module in (("uniform", uniform), ("channel", channel), ("spread", spread), ("slalom", slalom)):
        m, a = field_scene(name, module)
        result[name] = m
        arrays.update(a)
    result["suzanne"] = mesh_scene()
    result["ski"], a = ski_scene()
    arrays.update(a)
    c.save_json("behaviour.json", result)
    np.savez(os.path.join(c.DATA, "fields.npz"), **arrays)


if __name__ == "__main__":
    main()
