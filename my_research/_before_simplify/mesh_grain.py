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
"""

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
