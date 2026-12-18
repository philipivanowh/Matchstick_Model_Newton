"""Shared setup for the paper's experiments: paths, the analytic slide model and a step loop."""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "paper", "data")
sys.path.insert(0, os.path.join(ROOT, "matchstick_implementation"))
os.makedirs(DATA, exist_ok=True)

G = 9.81
MU, MU_T, MU_B = 0.3, 0.1, 1.0
DT = 1.0 / 240.0


def save_json(name, obj):
    path = os.path.join(DATA, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", path, flush=True)


def mu_eff(phi, mu_t, mu_b):
    """Static friction along the fall line for grain at phi [rad] from it."""
    return 1.0 / math.hypot(math.cos(phi) / mu_t, math.sin(phi) / mu_b)


def critical_angle(phi_deg, mu=MU, mu_t=MU_T, mu_b=MU_B):
    """Slope angle [deg] at which a box starts to slide; phi_deg None means no grain."""
    if phi_deg is None:
        return math.degrees(math.atan(mu))
    return math.degrees(math.atan(mu_eff(math.radians(phi_deg), mu_t, mu_b)))


def steady_slide(alpha_deg, phi_deg, mu_t, mu_b):
    """Straight-line slide on an elliptic cone under maximal dissipation.

    Grain at phi from the fall line. Returns (psi, accel): psi [deg] is the slide direction
    measured from the grain toward the fall line, accel [m/s^2]. Returns None if the box sticks.
    """
    a, p = math.radians(alpha_deg), math.radians(phi_deg)
    if math.tan(a) <= mu_eff(p, mu_t, mu_b) * (1.0 + 1e-12):
        return None

    def m(psi):
        return math.sqrt((mu_t * math.cos(psi)) ** 2 + (mu_b * math.sin(psi)) ** 2)

    def f(psi):  # zero where the net force is parallel to the velocity
        cross = (mu_b**2 - mu_t**2) * math.sin(psi) * math.cos(psi) / m(psi)
        return math.sin(a) * math.sin(p - psi) - math.cos(a) * cross

    if p < 1e-9 or abs(p - math.pi / 2) < 1e-9 or abs(mu_b - mu_t) < 1e-12:
        psi = p
        if p < 1e-9:
            psi = 0.0
    else:
        grid = np.linspace(0.0, p, 2001)
        vals = np.array([f(x) for x in grid])
        roots = []
        for i in range(len(grid) - 1):
            if vals[i] == 0.0:
                roots.append(grid[i])
            elif vals[i] * vals[i + 1] < 0.0:
                lo, hi = grid[i], grid[i + 1]
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    if f(lo) * f(mid) <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                roots.append(0.5 * (lo + hi))
        if len(roots) != 1:
            print(f"warning: {len(roots)} slide directions for alpha={alpha_deg}, phi={phi_deg}", flush=True)
        psi = roots[0]
    accel = G * (math.sin(a) * math.cos(p - psi) - math.cos(a) * m(psi))
    return math.degrees(psi), accel


def run(model, solver, seconds, dt=DT, record_every=4):
    """Step the model; return body_q (frames, bodies, 7) and times."""
    state, next_state, control = model.state(), model.state(), model.control()
    frames = [state.body_q.numpy().copy()]
    times = [0.0]
    for i in range(int(round(seconds / dt))):
        solver.step(state, next_state, control, None, dt)
        state, next_state = next_state, state
        if (i + 1) % record_every == 0:
            frames.append(state.body_q.numpy().copy())
            times.append((i + 1) * dt)
    return np.array(frames), np.array(times)


def slide_stats(ramp, q, times):
    """Accel along the path, path angle from the fall line [deg] and travel for one body's track.

    Fitted over the second half of the run, as in the scene scripts.
    """
    uv = ramp.to_ramp(q[:, :3])[:, :2]
    half = len(times) // 2
    distance = np.linalg.norm(uv[half:] - uv[half], axis=1)
    accel = 2.0 * np.polyfit(times[half:], distance, 2)[0]
    across, down = uv[-1] - uv[half]
    beta = math.degrees(math.atan2(across, down))
    travel = float(np.linalg.norm(uv[-1] - uv[0]))
    return float(accel), beta, travel


def yaw_on_slope(ramp, quat_xyzw):
    """Rotation about the slope normal [deg] of a body orientation relative to the slope frame."""
    import warp as wp

    q = wp.quat(*[float(x) for x in quat_xyzw])
    rel = wp.mul(wp.quat_inverse(ramp.q), q)
    return math.degrees(2.0 * math.atan2(rel[2], rel[3]))
