"""Check: our hand-written nearest-triangle search finds the same points as Warp's.

    ./run.sh my_research/test_mesh_grain.py

matchstick.nearest_triangle checks every triangle by hand (so it can be written
down on paper); Warp's mesh_query_point uses a BVH. On a tie (a point nearest a
vertex or edge shared by several triangles) they may pick different triangles,
so the nearest POINTS are compared, not the triangle numbers.
"""

import os
import sys

import numpy as np
import warp as wp

import matchstick as msk
import mesh_grain as mg
import scene_utils as su

mesh = mg.load_mesh(os.path.join(os.path.dirname(__file__), "assets", "suzanne.obj"), scale=0.25)
b = su.new_builder()
shape = b.add_shape_mesh(-1, mesh=mesh)  # static, identity transform: mesh frame = world
model = b.finalize()
ms = msk.Matchstick(model)
ms.set_mesh_grain(shape, mg.grain_rings(mesh))  # any grain: it makes _upload build the mesh tables
ms._upload()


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


rng = np.random.default_rng(0)
V = np.asarray(mesh.vertices, dtype=float)
F = np.asarray(mesh.indices).reshape(-1, 3)
lo, hi = V.min(0), V.max(0)
on = rng.dirichlet((2.0, 2.0, 2.0), 2000)  # points on the surface, nudged off it either way
near = np.einsum("kc,kcd->kd", on, V[F[rng.integers(0, len(F), 2000)]]) + 0.01 * rng.standard_normal((2000, 3))
around = lo - 0.2 * (hi - lo) + rng.random((3000, 3)) * 1.4 * (hi - lo)  # anywhere around the head
q = np.concatenate([near, around]).astype(np.float32)

ours, warps = wp.zeros(len(q), dtype=wp.vec3), wp.zeros(len(q), dtype=wp.vec3)
wp.launch(nearest_both, dim=len(q), inputs=[wp.array(q, dtype=wp.vec3), ms.fields,
                                            wp.vec4i(*ms.fields.mesh_info.numpy()[shape]),
                                            model.shape_source_ptr.numpy()[shape].item(), ours, warps])
gap = np.abs(np.linalg.norm(ours.numpy() - q, axis=1) - np.linalg.norm(warps.numpy() - q, axis=1))
same = np.mean(np.linalg.norm(ours.numpy() - warps.numpy(), axis=1) < 1e-4 * np.linalg.norm(hi - lo))
ok = gap.max() < 1e-5 * np.linalg.norm(hi - lo) and same > 0.999
print(f"{'PASS' if ok else 'FAIL'}  {len(q)} points: distances differ by at most {gap.max():.1e} m; "
      f"nearest points coincide for {same * 100:.2f}%")
sys.exit(0 if ok else 1)
