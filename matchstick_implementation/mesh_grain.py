"""Arbitrary meshes (OBJ, STL, PLY, ...) as matchstick bodies with per-vertex grain.

    mesh = mg.load_mesh("matchstick_implementation/assets/suzanne.obj", scale=0.25)
    body, shape = mg.add_mesh_body(builder, mesh, xform)
    ms.set_mesh_grain(shape, mg.grain_rings(mesh, axis=(0, 0, 1)))

The grain_* functions return (vertices, 3) unit tangent vectors; a zero row means no grain.
"""

import numpy as np
import warp as wp

import newton

# Y-up (typical for OBJ) to Z-up, matching Blender's import: (x, y, z) -> (x, -z, y)
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
TINY = 1.0e-9


# ---------------------------------------------------------------- loading and mass


def load_mesh(path, scale=1.0, y_up=True):
    """Load a mesh, scale it, convert to Z-up and centre it on its centre of mass."""
    raw = newton.Mesh.create_from_file(path, compute_inertia=False)
    verts = np.asarray(raw.vertices, dtype=float) * scale
    if y_up:
        verts = verts @ Y_UP_TO_Z_UP.T
    indices = np.asarray(raw.indices, dtype=np.int32).ravel()
    _, centre, _ = mass_properties(newton.Mesh(verts.astype(np.float32), indices, compute_inertia=False), 1.0)
    return newton.Mesh((verts - np.asarray(centre)).astype(np.float32), indices, compute_inertia=False)


def mass_properties(mesh, density):
    """Mass, centre of mass and inertia of the mesh as a uniform solid.
    Open meshes (e.g. Suzanne's eyes) use their convex hull."""
    closed = mesh if mesh.is_watertight else mesh.compute_convex_hull()
    solid = newton.Mesh(closed.vertices, closed.indices, compute_inertia=True)
    inertia = np.asarray(solid.inertia, dtype=float).reshape(3, 3) * density
    return float(solid.mass) * density, wp.vec3(*solid.com), wp.mat33(*inertia.ravel())


def add_mesh_body(builder, mesh, xform, density=1000.0, color=None):
    """Add a free body with `mesh` as its collision shape. Returns (body, shape)."""
    mass, centre, inertia = mass_properties(mesh, density)
    body = builder.add_link(xform=xform, mass=mass, com=centre, inertia=inertia, lock_inertia=True)
    shape = builder.add_shape_mesh(body, mesh=mesh, color=color)
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return body, shape


# ---------------------------------------------------------------- geometry


def face_geometry(mesh):
    """Per-triangle centre, unit outward normal and area, in the mesh frame."""
    verts = np.asarray(mesh.vertices, dtype=float)
    tris = np.asarray(mesh.indices).reshape(-1, 3)
    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    normal = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(normal, axis=1)
    return (a + b + c) / 3.0, normal / np.maximum(twice_area, TINY)[:, None], 0.5 * twice_area


def vertex_geometry(mesh):
    """Per-vertex position, area-weighted unit normal, and a third of the adjacent area."""
    verts = np.asarray(mesh.vertices, dtype=float)
    tris = np.asarray(mesh.indices).reshape(-1, 3)
    _, face_normal, face_area = face_geometry(mesh)
    normal = np.zeros_like(verts)
    area = np.zeros(len(verts))
    for corner in range(3):
        np.add.at(normal, tris[:, corner], face_normal * face_area[:, None])
        np.add.at(area, tris[:, corner], face_area / 3.0)
    return verts, normal / np.maximum(np.linalg.norm(normal, axis=1), TINY)[:, None], area


def _onto_surface(dirs, normals):
    """Project directions onto the tangent plane and normalise; zero where they are parallel to the normal."""
    along_normal = np.einsum("ij,ij->i", dirs, normals)[:, None]
    d = dirs - normals * along_normal
    length = np.linalg.norm(d, axis=1, keepdims=True)
    return np.where(length > 1.0e-6, d / np.maximum(length, TINY), 0.0)


# ---------------------------------------------------------------- grain builders


def grain_from_function(mesh, fn):
    """Custom grain: fn(points, normals) returns one direction per vertex, or one for all.
    Directions are projected onto the surface and normalised."""
    points, normals, _ = vertex_geometry(mesh)
    dirs = np.broadcast_to(np.asarray(fn(points, normals), dtype=float), points.shape)
    return _onto_surface(dirs, normals)


def grain_direction(mesh, direction):
    """Uniform grain in one direction, like planks cut from one log."""
    return grain_from_function(mesh, lambda points, normals: np.asarray(direction, dtype=float))


def grain_rings(mesh, axis=(0.0, 0.0, 1.0), center=(0.0, 0.0, 0.0)):
    """Grain circling an axis, like a turned bowl."""
    axis = np.asarray(axis, dtype=float)
    center = np.asarray(center, dtype=float)
    return grain_from_function(mesh, lambda points, normals: np.cross(axis, points - center))


# ---------------------------------------------------------------- drawing in Newton's viewer


def _quat_matrix(q):
    """Rotation matrix of a quaternion in Warp's (x, y, z, w) order."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class GrainLines:
    """One short stroke per vertex along a body's grain. Call log(viewer, state) each frame."""

    def __init__(self, mesh, grain, body, name, color=(0.85, 0.35, 0.35), length=1.2, lift=0.002):
        points, normals, area = vertex_geometry(mesh)
        grain = np.asarray(grain, dtype=float)
        keep = np.linalg.norm(grain, axis=1) > 0.5
        half = 0.5 * length * np.sqrt(area[keep])[:, None] * grain[keep]  # scales with local mesh resolution
        middle = points[keep] + lift * normals[keep]  # offset to avoid z-fighting
        self.start = middle - half
        self.end = middle + half
        self.body = body
        self.name = name
        self.color = color

    def log(self, viewer, state):
        pose = state.body_q.numpy()[self.body]
        R = _quat_matrix(pose[3:])
        p = pose[:3]
        starts = wp.array((self.start @ R.T + p).astype(np.float32), dtype=wp.vec3)
        ends = wp.array((self.end @ R.T + p).astype(np.float32), dtype=wp.vec3)
        viewer.log_lines(self.name, starts, ends, self.color)
