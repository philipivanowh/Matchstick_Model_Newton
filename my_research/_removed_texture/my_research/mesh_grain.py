"""
Custom meshes (OBJ, STL, PLY, ...) as matchstick bodies, with their own grain.

A mesh's grain is one direction per vertex, stored in the mesh's own frame.
At each contact the solver finds the triangle nearest the contact point and
blends its three vertex grains (matchstick.MESH). Build a grain with any of the grain_* functions
below, or with your own function, then hand it to the material:

    mesh = mg.load_mesh("my_research/assets/suzanne.obj", scale=0.25)
    body, shape = mg.add_mesh_body(builder, mesh, xform)
    ...
    ms.set_mesh_grain(shape, mg.grain_rings(mesh, axis=(0, 0, 1)))

Every grain_* function returns (vertices, 3) unit vectors lying in the surface;
a zero row means "no grain here". Grain painted per triangle converts with
grain_from_faces(). Save one with np.save and
load it back with np.load to reuse a grain you computed elsewhere.

Grain and materials can instead come from a UV texture (matchstick.TEXTURE),
read at every contact. See the "UV textures" section below:

    mesh, uv, _ = mg.load_textured_obj("model.obj", scale=0.25)
    tex = mg.load_grain_texture("model.bin")  # from tools/obj_grain_texture.py
    ms.set_texture_grain(shape, uv, tex)
"""

import json
import os

import numpy as np
import warp as wp

import newton

# OBJ / glTF files are usually Y-up; Newton scenes here are Z-up.
# This is the same turn Blender makes on import: (x, y, z) -> (x, -z, y).
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

_EPS = 1.0e-9


def load_mesh(path, scale=1.0, y_up=True):
    """Load a triangle mesh, make it Z-up, scale it, and centre it on its mass centre.

    The centre comes from mass_properties(), so the body origin is the centre of mass
    and grain helpers that take a `center` can use (0, 0, 0).
    """
    raw = newton.Mesh.create_from_file(path, compute_inertia=False)
    return _place(raw.vertices, raw.indices, scale, y_up)


def _place(vertices, indices, scale, y_up):
    v = np.asarray(vertices, dtype=float) * scale
    if y_up:
        v = v @ Y_UP_TO_Z_UP.T
    indices = np.asarray(indices, dtype=np.int32).ravel()
    _, com, _ = mass_properties(newton.Mesh(v.astype(np.float32), indices, compute_inertia=False), 1.0)
    return newton.Mesh((v - np.asarray(com)).astype(np.float32), indices, compute_inertia=False)


def mass_properties(mesh, density):
    """(mass, centre of mass, inertia about it) for a uniform solid.

    Mass integration needs a closed surface. Many models are not closed (Suzanne's
    eyes are open shells), so those use their convex hull instead.
    """
    src = mesh if mesh.is_watertight else mesh.compute_convex_hull()
    solid = newton.Mesh(src.vertices, src.indices, compute_inertia=True)
    inertia = np.asarray(solid.inertia, dtype=float).reshape(3, 3) * density
    return float(solid.mass) * density, wp.vec3(*solid.com), wp.mat33(*inertia.ravel())


def add_mesh_body(builder, mesh, xform, density=1000.0, color=None, label=None):
    """A free body whose collision shape is `mesh`. Returns (body, shape).

    For a static grained surface instead, call builder.add_shape_mesh(-1, ...)
    yourself; set_mesh_grain works on it the same way.
    """
    mass, com, inertia = mass_properties(mesh, density)
    body = builder.add_link(xform=xform, mass=mass, com=com, inertia=inertia, lock_inertia=True, label=label)
    shape = builder.add_shape_mesh(body, mesh=mesh, color=color)
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return body, shape


# ---------------------------------------------------------------- grain fields


def face_geometry(mesh):
    """Per triangle: centre, unit outward normal, area. All in the mesh's frame."""
    v = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.indices).reshape(-1, 3)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(n, axis=1)
    return (a + b + c) / 3.0, n / np.maximum(twice_area, _EPS)[:, None], 0.5 * twice_area


def vertex_geometry(mesh):
    """Per vertex: position, unit normal (area-weighted), and a third of the surrounding area."""
    v = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.indices).reshape(-1, 3)
    _, fn, fa = face_geometry(mesh)
    n = np.zeros_like(v)
    area = np.zeros(len(v))
    for k in range(3):
        np.add.at(n, f[:, k], fn * fa[:, None])
        np.add.at(area, f[:, k], fa / 3.0)
    return v, n / np.maximum(np.linalg.norm(n, axis=1), _EPS)[:, None], area


def _onto_surface(dirs, normals):
    """Project directions into the tangent planes and normalise; parallel-to-normal -> zero."""
    d = dirs - normals * np.einsum("ij,ij->i", dirs, normals)[:, None]
    length = np.linalg.norm(d, axis=1, keepdims=True)
    return np.where(length > 1.0e-6, d / np.maximum(length, _EPS), 0.0)


def grain_from_function(mesh, fn):
    """Your own grain: `fn(points, normals)` returns one direction per vertex.

    Both inputs are (vertices, 3) in the mesh's frame. The directions do not need
    to be unit length or to lie in the surface; they are projected onto it.
    """
    points, normals, _ = vertex_geometry(mesh)
    dirs = np.broadcast_to(np.asarray(fn(points, normals), dtype=float), points.shape)
    return _onto_surface(dirs, normals)


def grain_direction(mesh, direction):
    """Grain combed in one direction, like planks cut from one log."""
    return grain_from_function(mesh, lambda p, n: np.asarray(direction, dtype=float))


def grain_rings(mesh, axis=(0.0, 0.0, 1.0), center=(0.0, 0.0, 0.0)):
    """Grain wrapping around an axis, like a turned bowl."""
    axis = np.asarray(axis, dtype=float)
    return grain_from_function(mesh, lambda p, n: np.cross(axis, p - np.asarray(center, dtype=float)))


def grain_from_faces(mesh, face_grain):
    """Per-triangle grain (triangles, 3) -> per-vertex grain, averaging the
    triangles around each vertex. Sign-free: opposite arrows count as the same line."""
    v = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.indices).reshape(-1, 3)
    _, _, fa = face_geometry(mesh)
    g = np.asarray(face_grain, dtype=float)
    tensor = np.zeros((len(v), 3, 3))  # sum of area * g g^T; its main axis is the average line
    for k in range(3):
        np.add.at(tensor, f[:, k], fa[:, None, None] * g[:, :, None] * g[:, None, :])
    w, vecs = np.linalg.eigh(tensor)
    _, normals, _ = vertex_geometry(mesh)
    main = vecs[:, :, -1] * (w[:, -1] > 1.0e-12)[:, None]
    return _onto_surface(main, normals)


def _vertex_values(mesh, f):
    v = np.asarray(mesh.vertices, dtype=float)
    return np.asarray(f(v) if callable(f) else f, dtype=float).reshape(len(v))


def _face_gradient(mesh, f):
    v = np.asarray(mesh.vertices, dtype=float)
    tri = np.asarray(mesh.indices).reshape(-1, 3)
    fv = _vertex_values(mesh, f)
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    _, n, area = face_geometry(mesh)
    # gradient of the linear interpolant: sum_i f_i (n x opposite edge_i) / (2 area)
    grad = (fv[tri[:, 0], None] * np.cross(n, c - b)
            + fv[tri[:, 1], None] * np.cross(n, a - c)
            + fv[tri[:, 2], None] * np.cross(n, b - a)) / np.maximum(2.0 * area, _EPS)[:, None]
    return grad, n


def grain_gradient(mesh, f):
    """Grain along the steepest rise of a scalar painted on the vertices.

    `f` is an array with one value per vertex, or a function of the (N, 3) vertices.
    """
    grad, n = _face_gradient(mesh, f)
    return grain_from_faces(mesh, _onto_surface(grad, n))


def grain_isolines(mesh, f):
    """Grain along the level lines of a scalar painted on the vertices (contour lines)."""
    grad, n = _face_gradient(mesh, f)
    return grain_from_faces(mesh, _onto_surface(np.cross(n, grad), n))


# ---------------------------------------------------------------- UV textures
#
# Layout written by tools/obj_grain_texture.py: a .bin file holding int32
# (width, height, 3), then float32 texels (height, width, 3) of (comp0, comp1,
# material id). Texel (x, y) covers u in [x, x+1) / width and v in [y, y+1) / height:
# v = 0 is row 0, with no flip. Materials are numbered in sorted order of the
# names in the OBJ's .mtl files, unless a JSON mapping says otherwise.


def load_textured_obj(path, scale=1.0, y_up=True):
    """Load an OBJ keeping its UVs and materials. Returns (mesh, uv, materials).

    uv is (triangles, 3, 2), one UV per triangle corner; materials is the usemtl
    name of each triangle (None before any usemtl). Polygons are split into fans
    exactly as obj_grain_texture.py splits them. Positions are not duplicated at
    UV seams (trimesh, which Newton's own loader uses, would split them), so the
    collision surface stays as closed as the file's.
    """
    pos, uvs, tris, tri_uv, mats = [], [], [], [], []
    current = None
    missing = 0
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                pos.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("usemtl "):
                current = line.split()[1]  # first word, as the texture writer reads it
            elif line.startswith("f "):
                corners = []
                for c in line.split()[1:]:
                    parts = c.split("/")
                    vi = int(parts[0])
                    ti = int(parts[1]) if len(parts) > 1 and parts[1] else None
                    corners.append((vi - 1 if vi > 0 else len(pos) + vi,
                                    None if ti is None else (ti - 1 if ti > 0 else len(uvs) + ti)))
                for i in range(1, len(corners) - 1):
                    tri = (corners[0], corners[i], corners[i + 1])
                    if any(c[1] is None for c in tri):
                        missing += 1
                        continue
                    tris.append([c[0] for c in tri])
                    tri_uv.append([uvs[c[1]] for c in tri])
                    mats.append(current)
    if missing:
        raise ValueError(f"{path}: {missing} triangles have no UVs; texture grain needs UVs everywhere")
    mesh = _place(pos, np.asarray(tris, dtype=np.int32), scale, y_up)
    return mesh, np.asarray(tri_uv, dtype=np.float32), mats


def obj_material_ids(path, mapping=None):
    """{material name: id} as obj_grain_texture.py numbers them: the names declared
    in the OBJ's .mtl files in sorted order, or the JSON `mapping` file if given."""
    if mapping is not None:
        with open(mapping) as f:
            return {k: int(v) for k, v in json.load(f).items()}
    names = set()
    folder = os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        mtls = [os.path.join(folder, n) for line in f if line.startswith("mtllib ") for n in line.split()[1:]]
    for mtl in mtls:
        if os.path.isfile(mtl):
            with open(mtl) as f:
                names.update(line.split(None, 1)[1].strip() for line in f if line.startswith("newmtl "))
    return {name: i for i, name in enumerate(sorted(names))}


def load_grain_texture(path, flip_v=False):
    """(height, width, 3) float32 texels from a .bin texture. flip_v=True reads a
    texture whose row 0 is v = 1 instead (the image convention)."""
    with open(path, "rb") as f:
        w, h, dim = (int(x) for x in np.fromfile(f, dtype=np.int32, count=3))
        data = np.fromfile(f, dtype=np.float32, count=w * h * dim)
    if data.size != w * h * dim:
        raise ValueError(f"{path}: header says {w}x{h}x{dim}, file holds {data.size} floats")
    data = data.reshape(h, w, dim)
    return np.ascontiguousarray(data[::-1] if flip_v else data)


def save_grain_texture(path, texture):
    """Write (height, width, dim) texels in the same .bin layout."""
    t = np.ascontiguousarray(texture, dtype=np.float32)
    with open(path, "wb") as f:
        np.array([t.shape[1], t.shape[0], t.shape[2]], dtype=np.int32).tofile(f)
        t.tofile(f)


def _encode(a, b, decode):
    if decode == "signed":
        return 0.5 + 0.5 * a, 0.5 + 0.5 * b
    if decode == "angle":
        return np.arctan2(b, a), np.zeros_like(a)
    return a, b


def bake_grain_texture(mesh, uv, grain, width=256, height=256, tri_material=None, decode="vector", dilate=8):
    """Paint a per-vertex grain (any grain_* result) into a UV texture in the layout above.

    Each texel centre inside a triangle gets the blended grain there, laid into the
    triangle's plane and written as a unit direction in UV space; channel 2 gets `tri_material[triangle]` (or -1, no
    material). Like obj_grain_texture.py, painted islands then grow by `dilate`
    texels so lookups next to seams stay inside the right island.
    """
    import matchstick as msk

    tu, tv = msk.uv_jacobians(mesh.vertices, mesh.indices, uv)
    f = np.asarray(mesh.indices).reshape(-1, 3)
    uv = np.asarray(uv, dtype=float).reshape(-1, 3, 2)
    g = np.asarray(grain, dtype=float)[f]
    tex = np.zeros((height, width, 3), dtype=np.float32)
    painted = np.zeros((height, width), dtype=bool)
    for t in range(len(f)):
        (u0, v0), (u1, v1), (u2, v2) = uv[t]
        denom = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        if abs(denom) < 1.0e-12:
            continue
        x0, x1 = np.clip(np.floor(np.array([uv[t, :, 0].min(), uv[t, :, 0].max()]) * width), 0, width - 1).astype(int)
        y0, y1 = np.clip(np.floor(np.array([uv[t, :, 1].min(), uv[t, :, 1].max()]) * height), 0, height - 1).astype(int)
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        cu, cv = (X + 0.5) / width, (Y + 0.5) / height
        b1 = ((cu - u0) * (v2 - v0) - (u2 - u0) * (cv - v0)) / denom
        b2 = ((u1 - u0) * (cv - v0) - (cu - u0) * (v1 - v0)) / denom
        b0 = 1.0 - b1 - b2
        inside = (b0 >= -1.0e-9) & (b1 >= -1.0e-9) & (b2 >= -1.0e-9)
        if not inside.any():
            continue
        B = np.stack([b0[inside], b1[inside], b2[inside]], axis=1)
        gt = g[t].copy()  # line the corners up the way the solver does
        gt[1] *= -1.0 if gt[1] @ gt[0] < 0.0 else 1.0
        gt[2] *= -1.0 if gt[2] @ (gt[0] + gt[1]) < 0.0 else 1.0
        G = B @ gt
        Tu, Tv = np.broadcast_to(tu[t], G.shape), np.broadcast_to(tv[t], G.shape)
        # least squares for (a, b) with a Tu + b Tv = G
        uu, uvv, vv = (Tu * Tu).sum(1), (Tu * Tv).sum(1), (Tv * Tv).sum(1)
        ru, rv = (Tu * G).sum(1), (Tv * G).sum(1)
        det = uu * vv - uvv * uvv
        safe = np.where(np.abs(det) > 1.0e-20, det, 1.0)
        a = np.where(np.abs(det) > 1.0e-20, (vv * ru - uvv * rv) / safe, 0.0)
        b = np.where(np.abs(det) > 1.0e-20, (uu * rv - uvv * ru) / safe, 0.0)
        length = np.hypot(a, b)
        a, b = np.where(length > 1.0e-9, a / np.maximum(length, 1.0e-9), 0.0), np.where(length > 1.0e-9, b / np.maximum(length, 1.0e-9), 0.0)
        c0, c1 = _encode(a, b, decode)
        mat = -1.0 if tri_material is None else float(tri_material[t])
        tex[Y[inside], X[inside]] = np.stack([c0, c1, np.full_like(a, mat)], axis=1)
        painted[Y[inside], X[inside]] = True
    _dilate(tex, painted, dilate)
    return tex


def _dilate(tex, painted, passes):
    """Grow painted texels into unpainted neighbours, one texel per pass, no wrap-around."""
    h, w = painted.shape
    for _ in range(passes):
        grew = False
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src = (slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0)))
            dst = (slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0)))
            mask = painted[src] & ~painted[dst]
            if mask.any():
                tex[dst][mask] = tex[src][mask]
                painted[dst] |= mask
                grew = True
        if not grew:
            break


def sample_texture(mesh, uv, texture, tri, bary, decode="vector"):
    """Python twin of the solver's texture lookup (matchstick.texture_local).

    tri: (k,) triangle indices; bary: (k, 3) weights of its three corners.
    Returns (grain (k, 3) in the mesh frame, not normalised; material ids (k,)).
    """
    import matchstick as msk

    return msk.TextureGrain(mesh, uv, texture, decode).lookup(tri, bary)


# ---------------------------------------------------------------- viewer


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class GrainLines:
    """Short strokes along a body's grain, one per vertex, drawn on its surface.

    Call log(viewer, state) every frame; the strokes follow the body.
    """

    def __init__(self, mesh, grain, body, name, color=(0.85, 0.35, 0.35), length=1.2, lift=0.002):
        points, normals, area = vertex_geometry(mesh)
        self._set(points, normals, np.asarray(grain, dtype=float), np.sqrt(area), body, name, color, length, lift)

    @classmethod
    def from_texture(cls, mesh, uv, texture, body, name, decode="vector", color=(0.85, 0.35, 0.35), length=0.9, lift=0.002):
        """One stroke per triangle centre, read from a UV texture the way the solver reads it."""
        centres, normals, area = face_geometry(mesh)
        k = len(centres)
        grain, _ = sample_texture(mesh, uv, texture, np.arange(k), np.full((k, 3), 1.0 / 3.0), decode)
        self = cls.__new__(cls)
        self._set(centres, normals, _onto_surface(grain, normals), np.sqrt(area), body, name, color, length, lift)
        return self

    def _set(self, points, normals, dirs, size, body, name, color, length, lift):
        keep = np.linalg.norm(dirs, axis=1) > 0.5
        half = 0.5 * length * size[keep][:, None] * dirs[keep]  # stroke scales with the local mesh size
        mid = points[keep] + lift * normals[keep]
        self.a, self.b = mid - half, mid + half
        self.body, self.name, self.color = body, name, color

    def log(self, viewer, state):
        q = state.body_q.numpy()[self.body]
        R, p = _quat_matrix(q[3:]), q[:3]
        starts = wp.array((self.a @ R.T + p).astype(np.float32), dtype=wp.vec3)
        ends = wp.array((self.b @ R.T + p).astype(np.float32), dtype=wp.vec3)
        viewer.log_lines(self.name, starts, ends, self.color)
