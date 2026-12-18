"""Check: our hand-written nearest-triangle loop finds the same points as Warp's BVH search.

    ./run.sh my_research/test_mesh_grain.py

On a tie (a point nearest a vertex or edge shared by several triangles) the two
may pick different triangles, so the nearest POINTS are compared, not the triangles.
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
shape = b.add_shape_mesh(-1, mesh=mesh)  # static, at the origin: mesh frame = world frame
model = b.finalize()
ms = msk.Matchstick(model)
ms.set_mesh_grain(shape, mg.grain_rings(mesh))  # any grain, so the mesh tables get built
ms._upload()


@wp.kernel
def nearest_both(q: wp.array(dtype=wp.vec3), F: msk.Fields, info: wp.vec4i, mesh: wp.uint64,
                 ours: wp.array(dtype=wp.vec3), warps: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    face, w = msk.nearest_triangle(q[i], F, info)
    tri = F.mesh_tri[info[1] + face]
    x0 = F.mesh_vert[info[0] + tri[0]]
    x1 = F.mesh_vert[info[0] + tri[1]]
    x2 = F.mesh_vert[info[0] + tri[2]]
    ours[i] = w[0] * x0 + w[1] * x1 + w[2] * x2
    hit = wp.mesh_query_point_no_sign(mesh, q[i], 1.0e6)
    warps[i] = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)


rng = np.random.default_rng(0)
verts = np.asarray(mesh.vertices, dtype=float)
tris = np.asarray(mesh.indices).reshape(-1, 3)
low = verts.min(0)
high = verts.max(0)
size = np.linalg.norm(high - low)

# 2000 points on the surface, nudged off it either way, and 3000 anywhere around the head
weights = rng.dirichlet((2.0, 2.0, 2.0), 2000)
on_surface = np.einsum("kc,kcd->kd", weights, verts[tris[rng.integers(0, len(tris), 2000)]])
near = on_surface + 0.01 * rng.standard_normal((2000, 3))
around = low - 0.2 * (high - low) + rng.random((3000, 3)) * 1.4 * (high - low)
q = np.concatenate([near, around]).astype(np.float32)

ours = wp.zeros(len(q), dtype=wp.vec3)
warps = wp.zeros(len(q), dtype=wp.vec3)
info = wp.vec4i(*ms.fields.mesh_info.numpy()[shape])
warp_mesh = model.shape_source_ptr.numpy()[shape].item()
wp.launch(nearest_both, dim=len(q), inputs=[wp.array(q, dtype=wp.vec3), ms.fields, info, warp_mesh, ours, warps])

distance_gap = np.abs(np.linalg.norm(ours.numpy() - q, axis=1) - np.linalg.norm(warps.numpy() - q, axis=1))
same_point = np.mean(np.linalg.norm(ours.numpy() - warps.numpy(), axis=1) < 1e-4 * size)
ok = distance_gap.max() < 1e-5 * size and same_point > 0.999
print(f"{'PASS' if ok else 'FAIL'}  {len(q)} points: distances differ by at most {distance_gap.max():.1e} m; "
      f"nearest points coincide for {same_point * 100:.2f}%")
sys.exit(0 if ok else 1)
