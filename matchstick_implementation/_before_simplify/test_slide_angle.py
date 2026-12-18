"""Sanity check: a box slides exactly when friction says it should.

    ./run.sh my_research/test_slide_angle.py

A box resting on a slope tilted by alpha slides once gravity's pull along the
slope beats the friction available. 

    tan(alpha) * hypot(cos(phi) / mu_t, sin(phi) / mu_b) <= 1

so it starts to slide at  alpha_c = atan(1 / hypot(cos(phi) / mu_t, sin(phi) / mu_b)).
With no grain this is the textbook  alpha_c = atan(mu).

Every case is tried a little below alpha_c (the box must stay put) and a little
above (it must slide). Each slope is its own world, so all of them run at once.
"""

import math
import sys

import numpy as np

import matchstick as msk
import scene_utils as su

MU, MU_T, MU_B = su.MU, su.MU_T, su.MU_B  # 0.3 without grain; 0.1 along, 1.0 across the grain
CASES = [("no grain", None), ("grain along", 0.0), ("grain 45 deg", 45.0), ("grain across", 90.0)]
OFFSETS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)  # slope angles tried, in degrees from the critical angle
SECONDS = 2.0
SLID, STUCK = 0.05, 0.01  # [m] moved more than SLID in SECONDS = slid; less than STUCK = stayed put
G = 9.81


def critical_angle(phi):
    """Slope angle [deg] at which a box starts to slide."""
    if phi is None:
        return math.degrees(math.atan(MU))
    p = math.radians(phi)
    return math.degrees(math.atan(1.0 / math.hypot(math.cos(p) / MU_T, math.sin(p) / MU_B)))


def main():
    b = su.new_builder()
    runs = []
    for name, phi in CASES:
        for off in OFFSETS:
            alpha = critical_angle(phi) + off
            b.begin_world()
            ramp = su.Ramp(b, alpha, width=4.0, length=8.0)
            su.add_box(b, ramp, 0.0, -1.0, 0.15, 0.15, 0.05)  # flat box: it would only tip past ~72 deg
            b.end_world()
            runs.append((name, phi, alpha, ramp))
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=MU, mu_t=MU_T, mu_b=MU_B)
    for _, phi, _, ramp in runs:
        if phi is not None:  # the slope's grain; the box itself has none
            p = math.radians(phi)
            ms.set_structure(ramp.shape, msk.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))  # local y = down-slope

    frames, times = su.simulate(model, su.make_solver(model, ms), SECONDS)  # (frames, boxes, 3)

    moved = np.linalg.norm(frames[-1] - frames[0], axis=1)  # [m] in SECONDS
    half = len(times) // 2
    accel = np.array([2.0 * np.polyfit(times[half:], np.linalg.norm(frames[half:, i] - frames[0, i], axis=1), 2)[0]
                      for i in range(len(runs))])

    print(f"{'case':<14}{'theory':>8}{'from sim':>10}   metres moved in {SECONDS:.0f} s at alpha_c + "
          + "  ".join(f"{o:+.1f}" for o in OFFSETS))
    ok = True
    for c, (name, phi) in enumerate(CASES):
        rows = range(c * len(OFFSETS), (c + 1) * len(OFFSETS))
        cells = []
        for i in rows:
            off = OFFSETS[i - c * len(OFFSETS)]
            right = moved[i] < STUCK if off < 0 else moved[i] > SLID
            ok &= right
            cells.append(f"{moved[i]:5.3f}{' ' if right else '!'}")
        # slide angle seen in the simulation: where a / (g cos alpha) = tan(alpha) - mu_eff reaches zero,
        # from a straight-line fit over the cases that slid
        slid = [i for i in rows if moved[i] > SLID]
        x = np.tan(np.radians([runs[i][2] for i in slid]))
        y = accel[slid] / (G * np.cos(np.radians([runs[i][2] for i in slid])))
        m, k = np.polyfit(x, y, 1)
        sim = math.degrees(math.atan(-k / m))
        print(f"{name:<14}{critical_angle(phi):7.2f}°{sim:9.2f}°   " + "  ".join(cells))
    print(f"\n{'PASS' if ok else 'FAIL'}: every box below its critical angle stayed put (< {STUCK * 100:.0f} cm) and "
          f"every box above it slid (> {SLID * 100:.0f} cm)" if ok else
          f"\nFAIL: a box marked ! did the wrong thing")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
