"""Checks for texture grain (matchstick.TEXTURE). No simulation; takes ~20 s.

    ./run.sh my_research/test_texture_grain.py

1. Reading the researcher's .bin: every triangle's centre must read back the
   material its usemtl gave it (so our UV and row conventions match the writer's).
2. Baking: a grain baked into a texture and read back must behave like the same
   grain given per vertex (MESH).
3. The Warp lookup the solver uses must agree with the Python twin in mesh_grain.
4. Our hand-written nearest-triangle search must find the same nearest points as
   Warp's built-in BVH query.
"""

import os
import sys

import numpy as np
import warp as wp

import newton
import matchstick as msk
import mesh_grain as mg
import scene_utils as su

ASSETS = os.path.join(os.path.dirname(__file__), "assets")
OBJ = os.path.join(ASSETS, "suzanne_uv.obj")
BIN = os.path.join(ASSETS, "suzanne_uv.bin")

failures = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        failures.append(name)


def angle_deg(a, b):
    """Angle between two grain lines (sign-free), in degrees."""
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(1)), 0.0, 1.0)))


mesh, uv, names = mg.load_textured_obj(OBJ, scale=0.25)
ids = mg.obj_material_ids(OBJ)
tri_mat = np.array([ids[n] for n in names])
tex = mg.load_grain_texture(BIN)
T = len(uv)
centre = np.full((T, 3), 1.0 / 3.0)

# 1. researcher's file ----------------------------------------------------------
_, mat = mg.sample_texture(mesh, uv, tex, np.arange(T), centre)
check("material read back at triangle centres", np.array_equal(mat, tri_mat),
      f"{np.sum(mat == tri_mat)}/{T} match, ids {ids}")
_, mat_flipped = mg.sample_texture(mesh, uv, mg.load_grain_texture(BIN, flip_v=True), np.arange(T), centre)
check("...and a flipped read does not (the check can fail)", not np.array_equal(mat_flipped, tri_mat),
      f"{np.sum(mat_flipped == tri_mat)}/{T} match when flipped")

# 2. bake round trip ------------------------------------------------------------
# A grain baked into the texture and read back must behave like the same grain given
# per vertex (MESH): compared at the vertices, and at random points on the surface,
# in the smooth tangent plane there (the plane of the blended vertex normals).
f = np.asarray(mesh.indices).reshape(-1, 3)
_, vn, _ = mg.vertex_geometry(mesh)
rng = np.random.default_rng(1)
k = 3000
tri_r, bary_r = rng.integers(0, T, k), rng.dirichlet((1.0, 1.0, 1.0), k)
n_r = np.einsum("kc,kcd->kd", bary_r, vn[f[tri_r]])


def blend(gc, b):
    """Corner grains blended the way the solver does: signs lined up first."""
    gc = gc.copy()
    gc[:, 1] *= np.where((gc[:, 1] * gc[:, 0]).sum(1) < 0.0, -1.0, 1.0)[:, None]
    gc[:, 2] *= np.where((gc[:, 2] * (gc[:, 0] + gc[:, 1])).sum(1) < 0.0, -1.0, 1.0)[:, None]
    return (b[:, :, None] * gc).sum(1)


for label, grain in [("crown-chin", mg.grain_direction(mesh, (0, 0, 1))), ("rings", mg.grain_rings(mesh)),
                     ("isolines", mg.grain_isolines(mesh, lambda v: v[:, 2]))]:
    for decode in ("vector", "signed", "angle"):
        baked = mg.bake_grain_texture(mesh, uv, grain, tri_material=tri_mat, decode=decode)
        tg = msk.TextureGrain(mesh, uv, baked, decode)
        has = np.linalg.norm(grain, axis=1) > 0.5
        at_v = angle_deg(mg._onto_surface(tg.vertex_grain[has], vn[has]), mg._onto_surface(grain[has], vn[has]))
        got, mat = tg.lookup(tri_r, bary_r)
        want = blend(grain[f[tri_r]], bary_r)
        ok = (np.linalg.norm(mg._onto_surface(want, n_r), axis=1) > 0.5)
        anywhere = angle_deg(mg._onto_surface(got, n_r)[ok], mg._onto_surface(want, n_r)[ok])
        check(f"bake {label} ({decode})",
              np.median(at_v) < 2.0 and np.percentile(at_v, 95) < 10.0
              and np.median(anywhere) < 3.0 and np.percentile(anywhere, 95) < 15.0
              and np.array_equal(mat, tri_mat[tri_r]),
              f"at vertices median {np.median(at_v):.2f}, 95% {np.percentile(at_v, 95):.1f} deg; "
              f"anywhere median {np.median(anywhere):.2f}, 95% {np.percentile(anywhere, 95):.1f} deg")

# 3. Warp lookup == Python twin -------------------------------------------------
b = su.new_builder()
shape = b.add_shape_mesh(-1, mesh=mesh)  # static, identity transform: local = world
model = b.finalize()
ms = msk.Matchstick(model)
baked = mg.bake_grain_texture(mesh, uv, mg.grain_rings(mesh), tri_material=tri_mat)
ms.set_texture_grain(shape, uv, baked)
ms._upload()


@wp.kernel
def probe(shape: int, pts: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3),
          shape_body: wp.array(dtype=int), shape_transform: wp.array(dtype=wp.transform),
          body_q: wp.array(dtype=wp.transformf), shape_scale: wp.array(dtype=wp.vec3),
          F: msk.Fields,
          out_s: wp.array(dtype=wp.vec3), out_m: wp.array(dtype=int)):
    i = wp.tid()
    s, m = msk.structure_world(shape, shape_body[shape], pts[i], nrm[i], shape_transform, body_q,
                               shape_scale, F)
    out_s[i] = s
    out_m[i] = m


rng = np.random.default_rng(0)
k = 2000
tri = rng.integers(0, T, k)
bary = rng.dirichlet((2.0, 2.0, 2.0), k)
P = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.indices).reshape(-1, 3)]
pts = np.einsum("kc,kcd->kd", bary, P[tri])
_, fn, _ = mg.face_geometry(mesh)
out_s, out_m = wp.zeros(k, dtype=wp.vec3), wp.zeros(k, dtype=int)
state = model.state()
wp.launch(probe, dim=k, inputs=[shape, wp.array(pts.astype(np.float32), dtype=wp.vec3),
                               wp.array(fn[tri].astype(np.float32), dtype=wp.vec3),
                               model.shape_body, model.shape_transform, state.body_q,
                               model.shape_scale, ms.fields, out_s, out_m])
want, want_m = mg.sample_texture(mesh, uv, baked, tri, bary)
want = mg._onto_surface(want, fn[tri])
err = angle_deg(out_s.numpy(), want)
# overlapping layers (the eyes over their sockets share UVs) and points right on an
# edge can pick a different triangle than we sampled, so allow a few outliers
check("Warp lookup matches Python", np.percentile(err, 98) < 1.0 and np.mean(out_m.numpy() == want_m) > 0.98,
      f"angle 98% {np.percentile(err, 98):.3f} deg, max {err.max():.1f} deg; "
      f"material agrees {np.mean(out_m.numpy() == want_m) * 100:.1f}%")

# 4. our nearest-triangle search == Warp's BVH query -------------------------------
# matchstick.nearest_triangle checks every triangle by hand (so it can be written
# down on paper); Warp's mesh_query_point uses a BVH. Ties at shared vertices and
# edges may pick different triangles, so compare the nearest POINTS, not the ids.


@wp.kernel
def nearest_both(q: wp.array(dtype=wp.vec3), F: msk.Fields, info: wp.vec4i, mesh: wp.uint64,
                 ours: wp.array(dtype=wp.vec3), warps: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    face, lam = msk.nearest_triangle(q[i], F, info)
    tri = F.mesh_tri[info[1] + face]
    ours[i] = (lam[0] * F.mesh_vert[info[0] + tri[0]] + lam[1] * F.mesh_vert[info[0] + tri[1]]
               + lam[2] * F.mesh_vert[info[0] + tri[2]])
    hit = wp.mesh_query_point_no_sign(mesh, q[i], 1.0e6)
    warps[i] = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)


k = 5000
V = np.asarray(mesh.vertices, dtype=float)
lo, hi = V.min(0), V.max(0)
on_surface = pts[:2000] + 0.01 * rng.standard_normal((2000, 3))  # near the surface, either side
anywhere = lo - 0.2 * (hi - lo) + rng.random((k - 2000, 3)) * 1.4 * (hi - lo)  # around the whole head
q = np.concatenate([on_surface, anywhere]).astype(np.float32)
ours, warps = wp.zeros(k, dtype=wp.vec3), wp.zeros(k, dtype=wp.vec3)
wp.launch(nearest_both, dim=k, inputs=[wp.array(q, dtype=wp.vec3), ms.fields,
                                       wp.vec4i(*ms.fields.mesh_info.numpy()[shape]),
                                       model.shape_source_ptr.numpy()[shape].item(), ours, warps])
d_ours = np.linalg.norm(ours.numpy() - q, axis=1)
d_warp = np.linalg.norm(warps.numpy() - q, axis=1)
gap = np.abs(d_ours - d_warp)
apart = np.linalg.norm(ours.numpy() - warps.numpy(), axis=1)
size = np.linalg.norm(hi - lo)
check("our nearest-triangle search matches Warp's BVH", gap.max() < 1e-5 * size and np.mean(apart < 1e-4 * size) > 0.999,
      f"{k} points: distance differs by max {gap.max():.1e} m; nearest points coincide for "
      f"{np.mean(apart < 1e-4 * size) * 100:.2f}% (mesh is {size:.2f} m across)")

print("\nall checks passed" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
