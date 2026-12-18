"""Figures for the paper from paper/data/*.json and fields.npz.

    ./run.sh paper/experiments/plot_figures.py
"""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as c

FIG = os.path.join(c.ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
VIOLET = "#6250d6"  # round friction; matches the violet path in the rendered ski view
STREAM = "#cfcdc5"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def grid(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load(name):
    with open(os.path.join(c.DATA, name)) as f:
        return json.load(f)


def accuracy_figure():
    acc = load("accuracy.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.72), constrained_layout=True)

    # (a) critical angle against grain direction
    ax = axes[0]
    phi = np.linspace(0.0, 90.0, 181)
    ax.plot(phi, [c.critical_angle(p) for p in phi], color=INK2, linewidth=1.2, label="theory")
    pts = [r for r in acc["critical"]["cases"] if r["phi"] is not None]
    ax.plot([r["phi"] for r in pts], [r["fit"] for r in pts], "o", color=BLUE, markersize=4.2,
            markeredgecolor="white", markeredgewidth=0.5, label="simulated")
    iso = c.critical_angle(None)
    ax.axhline(iso, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(2, iso + 1.2, "no grain", color=MUTED, fontsize=6.5)
    ax.set_xlabel(r"grain angle from fall line $\varphi$ [deg]")
    ax.set_ylabel(r"critical slope $\alpha_c$ [deg]")
    ax.set_xticks([0, 30, 60, 90])
    ax.set_title("(a) onset of sliding", loc="left")
    ax.legend(loc="upper left", handlelength=1.4)
    grid(ax)

    # (b) and (c): steady sliding on a 25 deg slope
    rows = [r for r in acc["oblique"]["rows"] if r["phi"] is not None]
    phis = np.linspace(0.0, 90.0, 361)
    th = [c.steady_slide(acc["oblique"]["alpha"], p, c.MU_T, c.MU_B) for p in phis]
    slides = np.array([t is not None for t in th])
    stick_from = phis[~slides][0]
    a_th = np.array([t[1] if t else np.nan for t in th])
    psi_th = np.array([t[0] if t else np.nan for t in th])
    moving = [r for r in rows if r["accel_theory"] is not None]

    ax = axes[1]
    ax.axvspan(stick_from, 90, color="#f1f0ec", linewidth=0)
    ax.text(stick_from + 1.2, 1.5, "sticks", color=MUTED, fontsize=6.5, rotation=90, va="center")
    ax.plot(phis, a_th, color=INK2, linewidth=1.2)
    ax.plot([r["phi"] for r in moving], [r["accel"] for r in moving], "o", color=BLUE, markersize=4.2,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xlabel(r"grain angle $\varphi$ [deg]")
    ax.set_ylabel(r"acceleration [m/s$^2$]")
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlim(0, 90)
    ax.set_title("(b) sliding on a 25° slope", loc="left")
    grid(ax)

    ax = axes[2]
    ax.axvspan(stick_from, 90, color="#f1f0ec", linewidth=0)
    ax.plot(phis, psi_th, color=INK2, linewidth=1.2)
    ax.plot([r["phi"] for r in moving], [r["psi"] for r in moving], "o", color=BLUE, markersize=4.2,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xlabel(r"grain angle $\varphi$ [deg]")
    ax.set_ylabel(r"slide direction off grain $\psi$ [deg]")
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlim(0, 90)
    ax.set_title("(c) direction on a 25° slope", loc="left")
    grid(ax)

    fig.savefig(os.path.join(FIG, "accuracy.pdf"))
    plt.close(fig)


def fields_figure():
    import channel
    import slalom
    import spread

    z = np.load(os.path.join(c.DATA, "fields.npz"))
    w = 2 * math.pi / slalom.L
    # (title, u range, grain (gu, gv) at slope coordinates); the fields of matchstick.GrainType
    scenes = [
        ("uniform", (-3.0, 3.0), lambda u, v: (0 * u, 1 + 0 * u)),
        ("channel", (-3.0, 3.0), lambda u, v: (-channel.K * (u - channel.X0), 1 + 0 * u)),
        ("spread", (-9.5, 9.5), lambda u, v: (spread.K * (u - spread.X0), 1 + 0 * u)),
        ("slalom", (-2.0, 2.0), lambda u, v: (slalom.A * w * np.cos(w * (v - slalom.V0)), 1 + 0 * u)),
    ]
    vmin = min(z[f"{k}_uv"][..., 1].min() for k, _, _ in scenes) - 0.6
    vmax = max(z[f"{k}_uv"][..., 1].max() for k, _, _ in scenes) + 0.6
    widths = [r[1] - r[0] for _, r, _ in scenes]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25), constrained_layout=True, sharey=True,
                             gridspec_kw={"width_ratios": widths})
    for ax, (key, (u0, u1), field) in zip(axes, scenes):
        us = np.linspace(u0, u1, 81)
        vs = np.linspace(vmin, vmax, 161)
        U, V = np.meshgrid(us, vs)
        gu, gv = field(U, V)
        n = np.hypot(gu, gv)
        ax.streamplot(us, vs, gu / n, gv / n, color=STREAM, linewidth=0.5, density=(0.42 * (u1 - u0) / 6.0, 0.55),
                      arrowsize=0.01, broken_streamlines=False, minlength=0.4)
        uv = z[f"{key}_uv"]
        title = key
        for k in range(uv.shape[1]):
            ax.plot(uv[:, k, 0], uv[:, k, 1], color=BLUE, linewidth=1.2, solid_capstyle="round")
        ax.plot(uv[0, :, 0], uv[0, :, 1], "o", color="white", markeredgecolor=BLUE, markersize=3.2,
                markeredgewidth=0.9)
        ax.plot(uv[-1, :, 0], uv[-1, :, 1], "o", color=BLUE, markersize=3.2)
        ax.set_xlim(u0, u1)
        ax.set_ylim(vmax, vmin)  # downhill is down the page
        ax.set_aspect("equal")
        ax.set_title(title, loc="left")
        ax.set_xlabel("across [m]")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("down the slope [m]")
    fig.savefig(os.path.join(FIG, "fields.pdf"))
    plt.close(fig)


def ski_figure():
    z = np.load(os.path.join(c.DATA, "fields.npz"))
    beh = load("behaviour.json")["ski"]
    centre = z["ski_centre"]
    fig, ax = plt.subplots(figsize=(7.0, 1.2), constrained_layout=True)
    half = 5.0  # piste half-width [m]
    ax.fill_between(centre[:, 1], centre[:, 0] - half, centre[:, 0] + half, color="#f1f0ec", linewidth=0)
    ax.plot(centre[:, 1], centre[:, 0], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    gates = z["ski_gates"]
    ax.plot(gates[:, 1], gates[:, 0], "|", color=INK2, markersize=7, markeredgewidth=1.2)
    m, r = z["ski_matchstick_path"], z["ski_round_path"]
    ax.plot(m[:, 1], m[:, 0], color=BLUE, linewidth=1.3)
    ax.plot(r[:, 1], r[:, 0], color=VIOLET, linewidth=1.3)
    mm, rr = beh["matchstick"], beh["round"]
    ax.text(m[-1, 1] + 2, m[-1, 0], f"matchstick: {mm['gates']}/{mm['of']} gates", color=INK, fontsize=7,
            va="center")
    ax.text(r[-1, 1] + 2, r[-1, 0] - 1.5, f"round: {rr['gates']}/{rr['of']} gates", color=INK, fontsize=7, va="center")
    ax.set_xlabel("down the slope [m]")
    ax.set_ylabel("across [m]")
    ax.set_xlim(centre[0, 1] - 2, centre[-1, 1] + 42)
    ax.set_aspect("equal")
    grid(ax)
    fig.savefig(os.path.join(FIG, "ski.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    accuracy_figure()
    print("accuracy.pdf")
    if os.path.exists(os.path.join(c.DATA, "behaviour.json")):
        fields_figure()
        print("fields.pdf")
        ski_figure()
        print("ski.pdf")
