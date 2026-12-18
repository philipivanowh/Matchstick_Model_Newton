"""Suzanne with grain and materials read from a UV texture at every contact.

    ./run.sh my_research/suzanne_texture.py
    ./run.sh my_research/suzanne_texture.py --viewer

The textures use the layout written by tools/obj_grain_texture.py: (comp0, comp1,
material id) per texel. Four monkeys sledge face-down on an ungrained slope:

    researcher .bin   the file that script wrote, as is. Its grain is a placeholder
                      (0.5, 0) everywhere: read as a UV vector that is +u, ear to
                      ear on the face, i.e. across the slope, so she sticks.
    crown-chin        crown-chin grain baked into the same layout: accel 2.40
                      (analytic 2.43; per-vertex grain in suzanne.py gives 2.42)
    rings             grain around the head baked in: across the slope, she sticks
    slick face        crown-chin again, but the face region uses material
                      "slick" (mu_t = 0.05): accel 2.83 (analytic 2.89)

The two sliders drift about 4 deg sideways; the per-vertex monkey in suzanne.py
drifts 0.1 deg. That is the ~2 deg left/right error left in the texture's grain
at the vertices she rests on.

Make the test files with:
    ./run.sh my_research/tools/make_uv_suzanne.py
    cd my_research/assets && docker run --rm -v "$PWD/../..":/workspace \\
        -w /workspace/my_research/assets newton-dev python ../tools/obj_grain_texture.py suzanne_uv.obj

For your own model, point OBJ_FILE / TEX_FILE at it and set MATERIALS for the
names in its .mtl.
"""

import math
import os

import numpy as np

import matchstick as msk
import mesh_grain as mg
import scene_utils as su
import suzanne as sz

ASSETS = os.path.join(os.path.dirname(__file__), "assets")
OBJ_FILE = os.path.join(ASSETS, "suzanne_uv.obj")
TEX_FILE = os.path.join(ASSETS, "suzanne_uv.bin")
DECODE = "vector"  # how (comp0, comp1) become a direction: "vector", "signed" or "angle"

# friction (mu, mu_t, mu_b) per material. Names from the .mtl get the writer's ids
# (sorted order); extra names here get the next free ids.
MATERIALS = {
    "face": (su.MU, su.MU_T, su.MU_B),
    "head": (su.MU, su.MU_T, su.MU_B),
    "slick": (su.MU, 0.05, su.MU_B),
}
NAMES = ("researcher .bin", "crown-chin", "rings", "slick face")


def textures(mesh, uv, tri_names, ids):
    """One texture per monkey, in NAMES order."""
    tri_mat = np.array([ids[n] for n in tri_names])
    slick = np.where(tri_mat == ids["face"], ids["slick"], tri_mat)
    crown = mg.grain_direction(mesh, (0.0, 0.0, 1.0))
    return [
        mg.load_grain_texture(TEX_FILE),
        mg.bake_grain_texture(mesh, uv, crown, tri_material=tri_mat, decode=DECODE),
        mg.bake_grain_texture(mesh, uv, mg.grain_rings(mesh), tri_material=tri_mat, decode=DECODE),
        mg.bake_grain_texture(mesh, uv, crown, tri_material=slick, decode=DECODE),
    ]


def build():
    mesh, uv, tri_names = mg.load_textured_obj(OBJ_FILE, scale=sz.MESH_SCALE)
    ids = mg.obj_material_ids(OBJ_FILE)
    for name in MATERIALS:
        ids.setdefault(name, max(ids.values(), default=-1) + 1)

    b = su.new_builder()
    b.begin_world()
    ramp = su.Ramp(b, su.ANGLE_DEG, width=0.0, length=0.0)  # infinite: see suzanne.py
    monkeys = [su.add_mesh(b, ramp, mesh, u, v, rot=sz.FACE_DOWN, color=sz.COLOR)
               for (u, v) in su.row(len(NAMES), sz.SPACING, sz.START_V)]
    b.end_world()
    model = b.finalize(skip_validation_joints=True)

    ms = msk.Matchstick(model, mu=su.MU, mu_t=su.MU_T, mu_b=su.MU_B)
    for name, coeff in MATERIALS.items():
        ms.set_material(ids[name], *coeff)
    lines = []
    for (body, shape), name, tex in zip(monkeys, NAMES, textures(mesh, uv, tri_names, ids)):
        ms.set_texture_grain(shape, uv, tex, decode=DECODE)
        lines.append(mg.GrainLines.from_texture(mesh, uv, tex, body, f"grain_{name.replace(' ', '_')}", decode=DECODE))

    def draw(viewer, state):
        for g in lines:
            g.log(viewer, state)

    return model, su.make_solver(model, ms), ms, ramp, draw


def report(frames, times, ramp):
    k = len(times) // 2
    print(f"{'monkey':>16}{'accel':>8}{'down':>8}{'across':>8}{'path angle':>12}")
    for i, name in enumerate(NAMES):
        uv = ramp.to_ramp(frames[:, i])[:, :2]
        accel = np.polyfit(times[k:], np.linalg.norm(uv[k:] - uv[k], axis=1), 2)[0] * 2.0
        du, dv = uv[-1] - uv[0]
        angle = math.degrees(math.atan2(du, dv)) if math.hypot(du, dv) > 0.01 else float("nan")
        print(f"{name:>16}{accel:8.3f}{dv:8.2f}{du:8.2f}{angle:12.1f}")
    print(f"after {times[-1]:.1f} s: accel [m/s^2], down/across the slope [m], path angle from the fall line [deg]")


if __name__ == "__main__":
    su.run_scene(build, report)
