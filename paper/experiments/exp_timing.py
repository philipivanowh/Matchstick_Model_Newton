"""Cost of a step: plain MuJoCo cones against the matchstick cone, with a per-stage breakdown.

    ./run.sh paper/experiments/exp_timing.py

Configurations, all with Newton's collision pipeline and the same contact budget:
    pyramidal   SolverMuJoCo, MuJoCo's default pyramidal cone, isotropic mu
    elliptic    the same with an elliptic cone (the matchstick solver with its kernel skipped)
    no grain    the matchstick solver with no grain anywhere: isotropic cone, kernel runs
    matchstick  the matchstick solver with grain

Writes paper/data/timing.json.
"""

import math
import platform
import sys
import time

import numpy as np
import warp as wp

import common as c
import newton
from newton.solvers import SolverMuJoCo, SolverMuJoCoMatchstick
from newton.solvers import matchstick as msk
from newton._src.solvers.matchstick.solver_matchstick import CONTACTS_PER_BODY, apply_matchstick_kernel

import scene_utils as su


class Timers(dict):
    def add(self, key, dt):
        self[key] = self.get(key, 0.0) + dt


def timed(fn, timers, key):
    def wrapper(*args, **kwargs):
        wp.synchronize()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        wp.synchronize()
        timers.add(key, time.perf_counter() - t0)
        return out

    return wrapper


class TimedMatchstick(SolverMuJoCoMatchstick):
    """The matchstick solver with the contact conversion and the grain kernel timed apart.

    apply=False skips the kernel, which leaves MuJoCo's own isotropic elliptic cone.
    """

    def __init__(self, model, matchstick, apply=True, **kwargs):
        super().__init__(model, matchstick, **kwargs)
        self.apply = apply
        self.timers = Timers()

    def _convert_contacts_to_mjwarp(self, model, state_in, contacts):
        wp.synchronize()
        t0 = time.perf_counter()
        SolverMuJoCo._convert_contacts_to_mjwarp(self, model, state_in, contacts)
        wp.synchronize()
        t1 = time.perf_counter()
        if self.apply:
            c_ = self.mjw_data.contact
            wp.launch(
                apply_matchstick_kernel,
                dim=self.mjw_data.naconmax,
                inputs=[self.mjw_data.nacon, c_.pos, c_.frame, c_.friction, c_.geom, c_.worldid,
                        self.mjc_geom_to_newton_shape, model.shape_body, model.shape_transform,
                        state_in.body_q, model.shape_scale, self.matchstick.data()],
                device=model.device,
            )
            wp.synchronize()
        t2 = time.perf_counter()
        self.timers.add("convert", t1 - t0)
        self.timers.add("kernel", t2 - t1)


class Plain:
    """SolverMuJoCo fed by Newton's collision pipeline, with the matchstick solver's contact budget."""

    def __init__(self, model, cone, max_contacts):
        per_world = -(-max_contacts // max(1, model.world_count))
        rows = 4 if cone == "pyramidal" else 3  # constraint rows per contact with condim 3
        self.solver = SolverMuJoCo(model, cone=cone, use_mujoco_contacts=False, nconmax=per_world,
                                   njmax=rows * per_world, iterations=100, ls_iterations=50)
        self._pipeline = newton.CollisionPipeline(model, rigid_contact_max=max_contacts)
        self._contacts = self._pipeline.contacts()
        self.timers = Timers()
        self.mjw_data = self.solver.mjw_data

    def step(self, s0, s1, ctrl, contacts, dt):
        self._pipeline.collide(s0, self._contacts)
        self.solver.step(s0, s1, ctrl, self._contacts, dt)


def instrument(solver):
    inner = solver.solver if isinstance(solver, Plain) else solver
    solver._pipeline.collide = timed(solver._pipeline.collide, solver.timers, "collide")
    inner._mujoco_warp_step = timed(inner._mujoco_warp_step, solver.timers, "solve")
    if isinstance(solver, Plain):
        inner._convert_contacts_to_mjwarp = timed(inner._convert_contacts_to_mjwarp, solver.timers, "convert")


def measure(model, solver, steps, warm=20, probe=20):
    instrument(solver)
    s0, s1, ctrl = model.state(), model.state(), model.control()
    for _ in range(warm):
        solver.step(s0, s1, ctrl, None, c.DT)
        s0, s1 = s1, s0
    wp.synchronize()
    solver.timers.clear()
    per_step = []
    for _ in range(steps):
        t0 = time.perf_counter()
        solver.step(s0, s1, ctrl, None, c.DT)
        wp.synchronize()
        per_step.append(time.perf_counter() - t0)
        s0, s1 = s1, s0
    stages = {k: 1e3 * v / steps for k, v in solver.timers.items()}
    niter, nacon = [], []
    for _ in range(probe):
        solver.step(s0, s1, ctrl, None, c.DT)
        s0, s1 = s1, s0
        niter.append(float(np.mean(solver.mjw_data.solver_niter.numpy())))
        nacon.append(int(solver.mjw_data.nacon.numpy()[0]))
    ms = 1e3 * np.array(per_step)
    return {"mean_ms": float(ms.mean()), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "stages_ms": stages, "iterations": float(np.mean(niter)), "contacts": float(np.mean(nacon))}


def boxes(n_worlds):
    """n worlds, each a 20 deg slope with grain 45 deg off the fall line and one flat box."""
    b = su.new_builder()
    ramps = []
    for _ in range(n_worlds):
        b.begin_world()
        ramp = su.Ramp(b, 20.0, width=6.0, length=12.0)
        su.add_box(b, ramp, 0.0, -4.0, 0.15, 0.15, 0.05)
        b.end_world()
        ramps.append(ramp)
    model = b.finalize(skip_validation_joints=True)

    def grain(ms):
        p = math.radians(45.0)
        for r in ramps:
            ms.set_grain(r.shape, msk.GrainType.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))

    return model, grain


def channel_scene():
    import channel

    model, _, _, ramp = channel.build()

    def grain(ms):
        ms.set_grain(ramp.shape, msk.GrainType.CHANNEL, params=(channel.K, channel.X0))

    return model, grain


def suzanne_scene():
    import suzanne

    model, _, ms_ref, _, _ = suzanne.build()

    def grain(ms):
        for shape in range(model.shape_count):
            t = ms_ref.grain_type(shape)
            if t == msk.GrainType.MESH:
                ms.set_mesh_grain(shape, ms_ref._vertex_grain[shape])
            elif t != msk.GrainType.NONE:
                ms.set_grain(shape, t, direction=tuple(ms_ref._dir[shape]), params=tuple(ms_ref._params[shape]))

    return model, grain


def run_scene(name, model, grain, steps):
    model.shape_material_mu.assign(np.full(model.shape_count, c.MU, dtype=np.float32))
    budget = max(64, CONTACTS_PER_BODY * model.body_count)
    out = {"bodies": model.body_count, "worlds": model.world_count, "contact_slots": budget}
    configs = {}

    configs["pyramidal"] = lambda: Plain(model, "pyramidal", budget)

    def elliptic():
        return TimedMatchstick(model, msk.Matchstick(model, mu=c.MU, mu_t=c.MU_T, mu_b=c.MU_B), apply=False,
                               iterations=100, ls_iterations=50)

    def no_grain():
        return TimedMatchstick(model, msk.Matchstick(model, mu=c.MU, mu_t=c.MU_T, mu_b=c.MU_B),
                               iterations=100, ls_iterations=50)

    def with_grain():
        ms = msk.Matchstick(model, mu=c.MU, mu_t=c.MU_T, mu_b=c.MU_B)
        grain(ms)
        return TimedMatchstick(model, ms, iterations=100, ls_iterations=50)

    configs["elliptic"] = elliptic
    configs["no grain"] = no_grain
    configs["matchstick"] = with_grain
    for key, make in configs.items():
        solver = make()
        out[key] = measure(model, solver, steps)
        r = out[key]
        stages = "  ".join(f"{k} {v:.2f}" for k, v in r["stages_ms"].items())
        print(f"{name:>10} {key:>10}: {r['mean_ms']:8.2f} ms/step (median {r['median_ms']:.2f})  "
              f"iters {r['iterations']:.1f}  contacts {r['contacts']:.0f}  [{stages}]", flush=True)
    return out


def main():
    worlds = [int(x) for x in sys.argv[1:]] or [1, 16, 64, 256]
    result = {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
              "warp": wp.__version__, "device": str(wp.get_device()), "scenes": {}}
    for n in worlds:
        model, grain = boxes(n)
        result["scenes"][f"boxes-{n}"] = run_scene(f"boxes-{n}", model, grain, steps=200 if n <= 64 else 100)
    model, grain = channel_scene()
    result["scenes"]["channel"] = run_scene("channel", model, grain, steps=200)
    model, grain = suzanne_scene()
    result["scenes"]["suzanne"] = run_scene("suzanne", model, grain, steps=200)
    c.save_json("timing.json", result)


if __name__ == "__main__":
    main()
