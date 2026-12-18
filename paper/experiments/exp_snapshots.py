"""Scene snapshots for the rendered figure: geometry once, body poses at chosen times.

    ./run.sh paper/experiments/exp_snapshots.py

Writes paper/data/render/<scene>.npz, which render_pictures.py draws on the host.
The geometry comes from live_scene.scene_message, the same data the live viewer uses.
"""

import os

import numpy as np

import common as c

import live_scene as ls

OUT = os.path.join(c.DATA, "render")
os.makedirs(OUT, exist_ok=True)


def record(model, solver, times, dt=c.DT, control=None):
    """Body poses (len(times), bodies, 7) at the given times [s]."""
    state, next_state, ctrl = model.state(), model.state(), model.control()
    frames = []
    k = 0
    if times[0] <= 0.0:
        frames.append(state.body_q.numpy().copy())
        k = 1
    steps = int(round(times[-1] / dt))
    for i in range(1, steps + 1):
        if control is not None:
            control(state, dt)
        solver.step(state, next_state, ctrl, None, dt)
        state, next_state = next_state, state
        while k < len(times) and i * dt >= times[k] - 1e-9:
            frames.append(state.body_q.numpy().copy())
            k += 1
    return np.array(frames)


def save(name, model, ms, slope, frames, times):
    msg = ls.scene_message(model, ms, [slope])
    msg["slope_R"] = slope.R  # columns: across, down the fall line, normal
    msg["frames"] = frames
    msg["times"] = np.array(times)
    path = os.path.join(OUT, f"{name}.npz")
    np.savez_compressed(path, **msg)
    print("wrote", path, frames.shape, flush=True)


def field(name):
    module = __import__(name)
    model, solver, ms, ramp = module.build()
    times = [0.0, 1.0, 2.0, 3.0, 3.5]
    save(name, model, ms, ramp, record(model, solver, times), times)


def mesh():
    import suzanne

    model, solver, ms, ramp, _ = suzanne.build()
    times = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]
    save("suzanne", model, ms, ramp, record(model, solver, times), times)


def ski():
    import ski as game

    model, solver, ms, ramp, run = game.build()
    times = list(np.arange(0.0, 41.0, 0.25))
    frames = record(model, solver, times, dt=game.DT, control=run.control)
    save("ski", model, ms, ramp, frames, times)
    np.savez(os.path.join(OUT, "ski_course.npz"), gates=np.array(game.gates()),
             body=np.array(ramp.follow_body))


if __name__ == "__main__":
    for name in ("channel", "spread", "slalom"):
        field(name)
    mesh()
    ski()
