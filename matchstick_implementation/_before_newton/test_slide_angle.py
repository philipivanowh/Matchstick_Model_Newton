"""Sanity check: a box slides exactly when friction says it should.

    ./run.sh my_research/test_slide_angle.py

A box resting on a slope tilted by alpha slides once gravity's pull along the
slope beats the friction available.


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

MU = su.MU  # 0.3: friction without grain
MU_T = su.MU_T  # 0.1: friction along the grain
MU_B = su.MU_B  # 1.0: friction across the grain
G = 9.81  # gravity [m/s^2]

# (name, the slope's grain angle from the fall line [deg]); None = no grain
CASES = [("no grain", None), ("grain along", 0.0), ("grain 45 deg", 45.0), ("grain across", 90.0)]
OFFSETS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)  # slope angles tried, relative to the slide angle [deg]
SECONDS = 2.0  # how long each box gets [s]
SLID = 0.05  # a box that moved more than this slid [m]
STUCK = 0.01  # a box that moved less than this stayed put [m]


def critical_angle(phi):
    """Slope angle [deg] at which a box starts to slide, with the grain at phi [deg] (None = no grain)."""
    if phi is None:
        return math.degrees(math.atan(MU))
    p = math.radians(phi)
    mu_effective = 1.0 / math.hypot(math.cos(p) / MU_T, math.sin(p) / MU_B)
    return math.degrees(math.atan(mu_effective))


def run_boxes():
    """One slope per (case, offset), each in its own world with a box on it. Simulate them.
    Returns (slope angles [deg], distance moved [m], fitted acceleration [m/s^2]), one per slope."""
    b = su.new_builder()
    angles = []
    ramps = []
    for _, phi in CASES:
        for offset in OFFSETS:
            angle = critical_angle(phi) + offset
            b.begin_world()
            ramp = su.Ramp(b, angle, width=4.0, length=8.0)
            su.add_box(b, ramp, 0.0, -1.0, 0.15, 0.15, 0.05)  # flat box: it would only tip past ~72 deg
            b.end_world()
            angles.append(angle)
            ramps.append((ramp, phi))
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=MU, mu_t=MU_T, mu_b=MU_B)
    for ramp, phi in ramps:
        if phi is not None:  # the slope's grain; the box has none. Local y is down the slope.
            p = math.radians(phi)
            ms.set_structure(ramp.shape, msk.CONSTANT, direction=(math.sin(p), math.cos(p), 0.0))

    frames, times = su.simulate(model, su.make_solver(model, ms), SECONDS)  # (frames, boxes, 3)
    moved = np.linalg.norm(frames[-1] - frames[0], axis=1)
    half = len(times) // 2
    accel = []
    for box in range(len(angles)):
        distance = np.linalg.norm(frames[half:, box] - frames[0, box], axis=1)
        accel.append(2.0 * np.polyfit(times[half:], distance, 2)[0])  # fitted over the second half
    return np.array(angles), moved, np.array(accel)


def measured_slide_angle(angles, accel):
    """The slide angle seen in the simulation, from boxes that slid: a / (g cos alpha) is
    tan(alpha) - mu_effective, a straight line in tan(alpha) that crosses zero at the slide angle."""
    x = np.tan(np.radians(angles))
    y = accel / (G * np.cos(np.radians(angles)))
    slope, intercept = np.polyfit(x, y, 1)
    return math.degrees(math.atan(-intercept / slope))


def main():
    angles, moved, accel = run_boxes()

    offsets = "  ".join(f"{o:+.1f}" for o in OFFSETS)
    print(f"{'case':<14}{'theory':>8}{'from sim':>10}   metres moved in {SECONDS:.0f} s at alpha_c + {offsets}")
    ok = True
    for c, (name, phi) in enumerate(CASES):
        boxes = range(c * len(OFFSETS), (c + 1) * len(OFFSETS))
        cells = []
        for box, offset in zip(boxes, OFFSETS):
            right = moved[box] < STUCK if offset < 0 else moved[box] > SLID
            ok &= right
            cells.append(f"{moved[box]:5.3f}{' ' if right else '!'}")
        slid = [box for box in boxes if moved[box] > SLID]
        sim = measured_slide_angle(angles[slid], accel[slid])
        print(f"{name:<14}{critical_angle(phi):7.2f}°{sim:9.2f}°   " + "  ".join(cells))

    if ok:
        print(f"\nPASS: every box below its critical angle stayed put (< {STUCK * 100:.0f} cm) "
              f"and every box above it slid (> {SLID * 100:.0f} cm)")
    else:
        print("\nFAIL: a box marked ! did the wrong thing")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
