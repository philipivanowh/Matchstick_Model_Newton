"""Matchstick anisotropic friction (Erleben, Macklin, Andrews & Kry, CGF 39(1), 2020).

A surface can carry a "grain": the direction it slides along most easily.
This file has the grain fields, the friction-cone blend (paper Eqs. 5-11) and
the Matchstick class that holds them. matchstickMujoco.py applies them per contact.
"""

import numpy as np
import warp as wp

# Grain types. Analytic fields are evaluated at a point (x, y) in the shape's own frame.
NONE = 0  # no grain
CONSTANT = 1  # one fixed direction
CHANNEL = 2  # converges onto x = x0             params: (k, x0)
SPREAD = 3  # diverges away from x = x0          params: (k, x0)
SLALOM = 4  # weaves x = A sin(2 pi (y - y0) / L) params: (A, L, y0)
MESH = 7  # one direction per mesh vertex        set with Matchstick.set_mesh_grain

TINY = 1.0e-6  # lengths below this count as zero


@wp.struct
class Fields:
    """Everything the solver reads per contact, copied to the device by Matchstick."""

    mode: wp.array(dtype=wp.int32)  # grain type of each shape
    dir: wp.array(dtype=wp.vec3)  # CONSTANT direction of each shape
    prm: wp.array(dtype=wp.vec4)  # field parameters of each shape
    mesh_info: wp.array(dtype=wp.vec4i)  # MESH shapes: (first vertex row, first triangle row, triangle count, unused)
    mesh_vert: wp.array(dtype=wp.vec3)  # vertices of every grained mesh, in the mesh's own frame
    mesh_tri: wp.array(dtype=wp.vec3i)  # their triangles, as vertex numbers within each mesh
    vert_grain: wp.array(dtype=wp.vec3)  # grain of each vertex, same rows as mesh_vert
    mesh_id: wp.array(dtype=wp.uint64)  # Warp's own mesh of each shape, for its built-in search
    use_warp: int  # 1 = Warp's search, 0 = our nearest_triangle loop
    mu: float  # friction when the grains cross at right angles, or there is none
    mu_t: float  # friction along the grain
    mu_b: float  # friction across the grain
    friction: wp.array(dtype=wp.vec3)  # each shape's own (mu, mu_t, mu_b), see Matchstick.set_friction
    own_friction: wp.array(dtype=wp.int32)  # 1 = the shape has its own, 0 = it uses mu, mu_t, mu_b above


# ---------------------------------------------------------------- analytic fields


@wp.func
def structure_local(mode: int, p: wp.vec3, d: wp.vec3, prm: wp.vec4) -> wp.vec3:
    """Grain direction of an analytic field at local point p (not normalised)."""
    x = p[0]
    y = p[1]
    if mode == CONSTANT:
        return d
    if mode == CHANNEL:
        return wp.vec3(-prm[0] * (x - prm[1]), 1.0, 0.0)
    if mode == SPREAD:
        return wp.vec3(prm[0] * (x - prm[1]), 1.0, 0.0)
    if mode == SLALOM:
        w = 2.0 * wp.pi / prm[1]
        return wp.vec3(prm[0] * w * wp.cos(w * (y - prm[2])), 1.0, 0.0)
    return wp.vec3(0.0, 0.0, 0.0)


# ---------------------------------------------------------------- mesh grain


@wp.func
def closest_on_segment(q: wp.vec3, a: wp.vec3, b: wp.vec3):
    """(t, squared distance) of the point a + t (b - a), 0 <= t <= 1, nearest q."""
    ab = b - a
    length2 = wp.dot(ab, ab)
    t = float(0.0)
    if length2 > 0.0:
        t = wp.clamp(wp.dot(q - a, ab) / length2, 0.0, 1.0)
    d = q - (a + t * ab)
    return t, wp.dot(d, d)


@wp.func
def closest_on_triangle(q: wp.vec3, x0: wp.vec3, x1: wp.vec3, x2: wp.vec3):
    """(barycentric weights, squared distance) of the point of triangle x0 x1 x2 nearest q.

    1. Project q onto the triangle's plane: with e1 = x1 - x0, e2 = x2 - x0, d = q - x0,
       solve  [e1.e1 e1.e2; e1.e2 e2.e2] [l1; l2] = [e1.d; e2.d],  l0 = 1 - l1 - l2.
    2. All weights >= 0: the projection is inside, and is the answer.
       Otherwise the answer is the nearest of the three edges' nearest points.
    """
    e1 = x1 - x0
    e2 = x2 - x0
    d = q - x0
    a11 = wp.dot(e1, e1)
    a12 = wp.dot(e1, e2)
    a22 = wp.dot(e2, e2)
    det = a11 * a22 - a12 * a12
    if det > 1.0e-12 * a11 * a22:  # skip step 1 for a flat (degenerate) triangle
        r1 = wp.dot(e1, d)
        r2 = wp.dot(e2, d)
        l1 = (a22 * r1 - a12 * r2) / det
        l2 = (a11 * r2 - a12 * r1) / det
        l0 = 1.0 - l1 - l2
        if l0 >= 0.0 and l1 >= 0.0 and l2 >= 0.0:
            gap = q - (l0 * x0 + l1 * x1 + l2 * x2)
            return wp.vec3(l0, l1, l2), wp.dot(gap, gap)
    t01, d01 = closest_on_segment(q, x0, x1)
    t12, d12 = closest_on_segment(q, x1, x2)
    t20, d20 = closest_on_segment(q, x2, x0)
    w = wp.vec3(1.0 - t01, t01, 0.0)
    best = d01
    if d12 < best:
        w = wp.vec3(0.0, 1.0 - t12, t12)
        best = d12
    if d20 < best:
        w = wp.vec3(t20, 0.0, 1.0 - t20)
        best = d20
    return w, best


@wp.func
def nearest_triangle(q: wp.vec3, F: Fields, info: wp.vec4i):
    """(triangle, barycentric weights) of the mesh point nearest q: check every triangle."""
    first_vert = info[0]
    first_tri = info[1]
    best_f = int(-1)
    best_w = wp.vec3(0.0, 0.0, 0.0)
    best_d = float(1.0e30)
    for f in range(info[2]):
        tri = F.mesh_tri[first_tri + f]
        x0 = F.mesh_vert[first_vert + tri[0]]
        x1 = F.mesh_vert[first_vert + tri[1]]
        x2 = F.mesh_vert[first_vert + tri[2]]
        w, dist = closest_on_triangle(q, x0, x1, x2)
        if dist < best_d:
            best_d = dist
            best_f = f
            best_w = w
    return best_f, best_w


@wp.func
def find_triangle(q: wp.vec3, F: Fields, shape: int, info: wp.vec4i):
    """(triangle, barycentric weights) of the point of the shape's mesh nearest q."""
    if F.use_warp == 1:
        # Warp's BVH search; its weights (u, v) give u * corner0 + v * corner1 + (1 - u - v) * corner2
        hit = wp.mesh_query_point_no_sign(F.mesh_id[shape], q, 1.0e6)
        if not hit.result:
            return int(-1), wp.vec3(0.0, 0.0, 0.0)
        return hit.face, wp.vec3(hit.u, hit.v, 1.0 - hit.u - hit.v)
    return nearest_triangle(q, F, info)


@wp.func
def blend_vertex_grain(F: Fields, info: wp.vec4i, face: int, w: wp.vec3) -> wp.vec3:
    """Blend a triangle's three vertex grains with barycentric weights w."""
    tri = F.mesh_tri[info[1] + face]
    g0 = F.vert_grain[info[0] + tri[0]]
    g1 = F.vert_grain[info[0] + tri[1]]
    g2 = F.vert_grain[info[0] + tri[2]]
    # a grain is a line, not an arrow: point the corners the same way before blending
    if wp.dot(g1, g0) < 0.0:
        g1 = -g1
    if wp.dot(g2, g0 + g1) < 0.0:
        g2 = -g2
    return w[0] * g0 + w[1] * g1 + w[2] * g2


@wp.func
def mesh_grain_local(scale: wp.vec3, shape: int, F: Fields, p: wp.vec3) -> wp.vec3:
    """Grain at local point p of a mesh shape: its nearest triangle's vertex grains, blended.

    Blending matters: contacts mostly land on vertices, where one triangle's own
    grain would depend on which of the surrounding triangles the search picked.
    """
    info = F.mesh_info[shape]
    face, w = find_triangle(wp.cw_div(p, scale), F, shape, info)  # the mesh is stored unscaled
    if face < 0:
        return wp.vec3(0.0, 0.0, 0.0)
    return wp.cw_mul(blend_vertex_grain(F, info, face, w), scale)  # directions stretch with the scale


# ---------------------------------------------------------------- per contact


@wp.func
def shape_world_matrix(shape: int, body: int, shape_transform: wp.array[wp.transform], body_q: wp.array[wp.transformf]) -> wp.mat44:
    """4x4 matrix taking the shape's own coordinates to world coordinates."""
    M = wp.transform_to_matrix(shape_transform[shape])
    if body >= 0:
        M = wp.transform_to_matrix(body_q[body]) * M
    return M


@wp.func
def structure_world(
    shape: int,
    body: int,
    p_world: wp.vec3,
    n: wp.vec3,
    shape_transform: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transformf),
    shape_scale: wp.array(dtype=wp.vec3),
    F: Fields,
) -> wp.vec3:
    """Unit grain of a shape at a contact point, laid onto the contact plane (normal n).
    Zero where the shape has no grain."""
    mode = F.mode[shape]
    if mode == NONE:
        return wp.vec3(0.0, 0.0, 0.0)
    M = shape_world_matrix(shape, body, shape_transform, body_q)
    # w = 1 for a point (moves with the translation); w = 0 for a direction (does not)
    p_h = wp.inverse(M) * wp.vec4(p_world[0], p_world[1], p_world[2], 1.0)
    p_local = wp.vec3(p_h[0], p_h[1], p_h[2])
    d = wp.vec3(0.0, 0.0, 0.0)
    if mode == MESH:
        d = mesh_grain_local(shape_scale[shape], shape, F, p_local)
    else:
        d = structure_local(mode, p_local, F.dir[shape], F.prm[shape])
    s_h = M * wp.vec4(d[0], d[1], d[2], 0.0)
    s = wp.vec3(s_h[0], s_h[1], s_h[2])
    s = s - n * wp.dot(s, n)
    if wp.length(s) < TINY:
        return wp.vec3(0.0, 0.0, 0.0)
    return wp.normalize(s)


@wp.func
def matchstick_cone(sA: wp.vec3, sB: wp.vec3, fallback: wp.vec3, mu: float, mu_tA: float, mu_bA: float):
    """Blend two surfaces' grains into one friction cone. Returns (t, mu_t, mu_b, d).

    d = 1 - 2 theta / pi, where theta is the angle between the grains (Eq. 5): 1 when
    parallel, 0 when crossed. t = their bisector (Eq. 7). mu_t, mu_b by Eqs. 10-11.
    If only one surface has grain we use it with d = 1 (the paper says that surface
    then decides; taken literally Eq. 5 would give d = 0).
    """
    la = wp.length(sA)
    lb = wp.length(sB)
    d = float(0.0)
    t = fallback
    if la > TINY and lb > TINY:
        a = sA / la
        b = sB / lb
        c = wp.dot(a, b)
        if c < 0.0:  # grains are lines: flip one so they point the same way
            b = -b
            c = -c
        theta = wp.acos(wp.clamp(c, 0.0, 1.0))
        d = 1.0 - 2.0 * theta / wp.pi
        t = wp.normalize(a + b)
    elif la > TINY:
        t = sA / la
        d = 1.0
    elif lb > TINY:
        t = sB / lb
        d = 1.0
    mu_t = d * mu_tA + (1.0 - d) * mu
    mu_b = d * mu_bA + (1.0 - d) * mu
    return t, mu_t, mu_b, d


@wp.func
def contact_friction(shape_a: int, shape_b: int, F: Fields) -> wp.vec3:
    """(mu, mu_t, mu_b) for a contact between two shapes. A shape given its own values
    with Matchstick.set_friction decides; if both have their own, their average."""
    own_a = int(0)
    own_b = int(0)
    if shape_a >= 0:
        own_a = int(F.own_friction[shape_a])
    if shape_b >= 0:
        own_b = int(F.own_friction[shape_b])
    if own_a != 0 and own_b != 0:
        return 0.5 * (F.friction[shape_a] + F.friction[shape_b])
    if own_a != 0:
        return F.friction[shape_a]
    if own_b != 0:
        return F.friction[shape_b]
    return wp.vec3(F.mu, F.mu_t, F.mu_b)  # neither has its own: the Matchstick's values


@wp.kernel
def _eval_field(mode: int, d: wp.vec3, prm: wp.vec4, pts: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    out[i] = structure_local(mode, pts[i], d, prm)


# ---------------------------------------------------------------- the material


class Matchstick:
    """Matchstick friction for one Newton model. It replaces Newton's own friction.

    mu:     friction where two grains cross at right angles, or where there is no grain
    mu_t:   friction along the grain (must be <= mu_b)
    mu_b:   friction across the grain
    search: how a mesh finds the triangle under a contact:
            "warp" (Warp's BVH, fast) or "loop" (nearest_triangle; same answer)
    """

    def __init__(self, model, mu=0.6, mu_t=0.1, mu_b=1.0, search="warp"):
        if mu_t > mu_b:
            raise ValueError("the paper requires mu_t <= mu_b")
        if search not in ("warp", "loop"):
            raise ValueError('search must be "warp" or "loop"')
        self.model = model
        self.mu = float(mu)
        self.mu_t = float(mu_t)
        self.mu_b = float(mu_b)
        self.search = search
        shapes = model.shape_count
        self._mode = np.zeros(shapes, dtype=np.int32)  # grain type of each shape
        self._dir = np.zeros((shapes, 3), dtype=np.float32)  # CONSTANT direction of each shape
        self._prm = np.zeros((shapes, 4), dtype=np.float32)  # field parameters of each shape
        self._mesh_grain = {}  # mesh shape -> (vertices, 3) grain
        self._friction = np.tile([self.mu, self.mu_t, self.mu_b], (shapes, 1)).astype(np.float32)  # per shape
        self._own_friction = np.zeros(shapes, dtype=np.int32)  # 1 = given its own with set_friction
        self._dirty = True  # something changed since the last copy to the device

    def set_structure(self, shape, mode, direction=(0.0, 0.0, 0.0), params=(0.0, 0.0, 0.0, 0.0)):
        """Give a shape an analytic grain field (one of the types at the top)."""
        if mode == MESH:
            raise ValueError("use set_mesh_grain() for MESH")
        self._mode[shape] = mode
        self._dir[shape] = direction
        self._prm[shape] = list(params) + [0.0] * (4 - len(params))
        self._mesh_grain.pop(shape, None)
        self._dirty = True

    def set_mesh_grain(self, shape, grain):
        """Give a mesh shape one grain direction per vertex: (vertices, 3) in the mesh's
        own frame (mesh_grain.py builds these). A zero row means no grain there."""
        mesh = self.model.shape_source[shape]
        if mesh is None or not hasattr(mesh, "indices"):
            raise ValueError(f"shape {shape} is not a mesh")
        grain = np.asarray(grain, dtype=np.float32).reshape(-1, 3)
        if len(grain) != len(mesh.vertices):
            raise ValueError(f"need {len(mesh.vertices)} grain rows, one per vertex, got {len(grain)}")
        self._mode[shape] = MESH
        self._mesh_grain[shape] = grain
        self._dirty = True

    def has_structure(self, shape):
        return self._mode[shape] != NONE

    def set_friction(self, shape, mu, mu_t, mu_b):
        """Give one shape its own friction values. A contact touching it then uses these
        instead of the ones given to Matchstick (if both shapes have their own: the average).
        Can be called while the simulation runs; the next step uses the new values."""
        if mu_t > mu_b:
            raise ValueError("the paper requires mu_t <= mu_b")
        self._friction[shape] = (mu, mu_t, mu_b)
        self._own_friction[shape] = 1
        self._dirty = True

    def friction(self, shape):
        """(mu, mu_t, mu_b) of a shape: its own if set_friction gave it some, else Matchstick's."""
        mu, mu_t, mu_b = self._friction[shape]
        return float(mu), float(mu_t), float(mu_b)

    def _upload(self):
        """Copy everything to the device as one Fields struct (self.fields) for the solver."""
        device = self.model.device
        F = Fields()
        F.mode = wp.array(self._mode, dtype=wp.int32, device=device)
        F.dir = wp.array(self._dir, dtype=wp.vec3, device=device)
        F.prm = wp.array(self._prm, dtype=wp.vec4, device=device)
        F.mu = self.mu
        F.mu_t = self.mu_t
        F.mu_b = self.mu_b
        F.friction = wp.array(self._friction, dtype=wp.vec3, device=device)
        F.own_friction = wp.array(self._own_friction, dtype=wp.int32, device=device)

        # Every grained mesh goes into one flat table. Row 0 is padding, so no array is empty.
        info = np.zeros((len(self._mode), 4), dtype=np.int32)
        verts = [np.zeros((1, 3), dtype=np.float32)]
        tris = [np.zeros((1, 3), dtype=np.int32)]
        grains = [np.zeros((1, 3), dtype=np.float32)]
        for shape in sorted(self._mesh_grain):
            mesh = self.model.shape_source[shape]
            first_vert = sum(len(v) for v in verts)
            first_tri = sum(len(t) for t in tris)
            mesh_tris = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
            info[shape] = (first_vert, first_tri, len(mesh_tris), 0)
            verts.append(np.asarray(mesh.vertices, dtype=np.float32))
            tris.append(mesh_tris)
            grains.append(self._mesh_grain[shape])
        F.mesh_info = wp.array(info, dtype=wp.vec4i, device=device)
        F.mesh_vert = wp.array(np.concatenate(verts), dtype=wp.vec3, device=device)
        F.mesh_tri = wp.array(np.concatenate(tris), dtype=wp.vec3i, device=device)
        F.vert_grain = wp.array(np.concatenate(grains), dtype=wp.vec3, device=device)
        F.mesh_id = self.model.shape_source_ptr
        F.use_warp = 1 if self.search == "warp" else 0

        self.fields = F
        self._dirty = False

    def field(self, shape, points_local):
        """A shape's analytic grain field at local points, for drawing."""
        if self._dirty:
            self._upload()
        device = self.model.device
        pts = wp.array(np.asarray(points_local, dtype=np.float32), dtype=wp.vec3, device=device)
        out = wp.zeros(len(pts), dtype=wp.vec3, device=device)
        inputs = [int(self._mode[shape]), wp.vec3(*self._dir[shape]), wp.vec4(*self._prm[shape]), pts, out]
        wp.launch(_eval_field, dim=len(pts), inputs=inputs, device=device)
        return out.numpy()
