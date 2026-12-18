"""Make a UV-mapped, two-material Suzanne to test texture grain with.

    ./run.sh my_research/tools/make_uv_suzanne.py

Reads assets/suzanne.obj (which has no UVs) and writes assets/suzanne_uv.obj and
assets/suzanne_uv.mtl. Each triangle is flattened along the axis its normal points
along most (a box projection) and then packed into its own cell of a 32 x 32
grid. Own cells mean nothing overlaps: a plain six-cell box projection stacks the
sides of the nose on the cheeks and ears, and the overwritten texels made the
grain lopsided. It also puts a UV seam on every edge, which the solver must cope
with. Triangles in the front 40% of the head (+z in the file, which is Y-up) get
the material "face", all others "head". The region is set by position, not by
which way triangles face, so the nose, brow and chin a face-down monkey rests on
sit well inside it rather than on its border.

On triangles facing forward, u runs ear to ear (+x) and v runs chin to crown
(+y), so a texture grain of (0, 1) there means crown-chin.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")
SRC = os.path.join(ASSETS, "suzanne.obj")
OUT = os.path.join(ASSETS, "suzanne_uv")
GRID = 32  # cells per side; 32 x 32 >= 968 triangles, 8 x 8 texels each at 256^2
PAD = 0.12  # margin inside each cell, so islands stay apart after dilation
FACE_DEPTH = 0.4  # front fraction of the head that is "face"

# the two axes (u, v) each of the six projections uses, keyed by (normal axis, sign)
CHARTS = {
    (0, +1): (2, 1),  # +x: u = z, v = y
    (0, -1): (2, 1),  # -x
    (1, +1): (0, 2),  # +y: u = x, v = z
    (1, -1): (0, 2),  # -y
    (2, +1): (0, 1),  # +z (the face): u = x, v = y
    (2, -1): (0, 1),  # -z
}


def main():
    pos, faces = [], []
    with open(SRC) as f:
        for line in f:
            if line.startswith("v "):
                pos.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(c.split("/")[0]) - 1 for c in line.split()[1:]]
                faces += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]  # same fans as the texture writer
    pos, faces = np.array(pos), np.array(faces)
    if len(faces) > GRID * GRID:
        raise ValueError(f"{len(faces)} triangles do not fit a {GRID} x {GRID} grid")

    P = pos[faces]
    front = pos[:, 2].max() - FACE_DEPTH * np.ptp(pos[:, 2])
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    axis = np.argmax(np.abs(n), axis=1)
    sign = np.where(n[np.arange(len(n)), axis] >= 0.0, 1, -1)

    uv = np.zeros((len(faces), 3, 2))
    names = []
    for t in range(len(faces)):
        iu, iv = CHARTS[(int(axis[t]), int(sign[t]))]
        flat = P[t][:, [iu, iv]]
        flat = (flat - flat.min(0)) / (flat.max(0) - flat.min(0)).max()  # fits 0..1, shape and direction kept
        cell = np.array([t % GRID, t // GRID])
        uv[t] = (cell + PAD + flat * (1 - 2 * PAD)) / GRID
        names.append("face" if P[t][:, 2].mean() > front else "head")

    with open(OUT + ".mtl", "w") as f:
        f.write("newmtl face\nKd 0.85 0.65 0.45\n\nnewmtl head\nKd 0.55 0.40 0.30\n")
    with open(OUT + ".obj", "w") as f:
        f.write("# Suzanne with box-projected UVs, made by tools/make_uv_suzanne.py\n")
        f.write(f"mtllib {os.path.basename(OUT)}.mtl\n")
        for p in pos:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for t in range(len(faces)):
            for k in range(3):
                f.write(f"vt {uv[t, k, 0]:.6f} {uv[t, k, 1]:.6f}\n")
        current = None
        for t, tri in enumerate(faces):
            if names[t] != current:
                current = names[t]
                f.write(f"usemtl {current}\n")
            f.write("f " + " ".join(f"{tri[k] + 1}/{3 * t + k + 1}" for k in range(3)) + "\n")
    print(f"wrote {OUT}.obj: {len(pos)} vertices, {len(faces)} triangles, "
          f"{names.count('face')} face / {names.count('head')} head")


if __name__ == "__main__":
    main()
