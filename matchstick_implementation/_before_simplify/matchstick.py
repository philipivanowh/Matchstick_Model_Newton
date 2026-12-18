"""
Matchstick anisotropic friction: structure fields, cone blending and material.

Implements Erleben, Macklin, Andrews & Kry, "The Matchstick Model for
Anisotropic Friction Cones", Computer Graphics Forum 39(1), 2020.

The solver side is in matchstickMujoco.py.
"""

import numpy as np
import warp as wp

# Structure field modes. Fields are evaluated in the shape's LOCAL frame and
# return a local direction
NONE = 0  # zero structure:
CONSTANT = 1  # a fixed local direction,
CHANNEL = 2  # lines converge onto x = x0          params: (k, x0)
SPREAD = 3  # lines diverge away from x = x0       params: (k, x0)
SLALOM = 4  # lines weave x = A sin(2 pi y / L)    params: (A, L, y0)
TOWARD = 5  # steer onto x = x0, saturating        params: (A, x0, width)
AROUND = 6  # steer away from x = x0, saturating   params: (A, x0, width)
MESH = 7  # one grain per vertex of a mesh shape    set with Matchstick.set_mesh_grain

_EPS = 1.0e-6


@wp.struct
class Fields:
    """Everything the solver kernels read to find a contact's structure and friction."""

    mode: wp.array(dtype=wp.int32)  # per shape
    dir: wp.array(dtype=wp.vec3)  # per shape: CONSTANT direction
    prm: wp.array(dtype=wp.vec4)  # per shape: field parameters
    material: wp.array(dtype=wp.int32)  # per shape: material id, -1 = none
    # MESH shapes: our own copy of each mesh (find_triangle uses either Warp's
    # built-in query or the hand-written nearest_triangle below)
    mesh_info: wp.array(dtype=wp.vec4i)  # per shape: (first vertex row, first triangle row, triangle count, 0)
    mesh_vert: wp.array(dtype=wp.vec3)  # vertex positions in the mesh's own (unscaled) frame
    mesh_tri: wp.array(dtype=wp.vec3i)  # triangle corners, as vertex numbers within that mesh
    mesh_id: wp.array(dtype=wp.uint64)  # per shape: Warp's wp.Mesh id (model.shape_source_ptr)
    use_warp: int  # 1: find the nearest triangle with Warp's built-in query; 0: our own loop
    vert_grain: wp.array(dtype=wp.vec3)  # per vertex, same rows as mesh_vert
    coeff: wp.array(dtype=wp.vec3)  # (n_mat + 1)^2 table of (mu, mu_t, mu_b); index 0 = no material
    n_mat: int


@wp.func
def structure_local(mode: int, p: wp.vec3, d: wp.vec3, prm: wp.vec4) -> wp.vec3:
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
    if mode == TOWARD:
        return wp.vec3(-prm[0] * wp.tanh((x - prm[1]) / prm[2]), 1.0, 0.0)
    if mode == AROUND:
        return wp.vec3(prm[0] * wp.tanh((x - prm[1]) / prm[2]), 1.0, 0.0)
    return wp.vec3(0.0, 0.0, 0.0)


@wp.func
def closest_on_segment(q: wp.vec3, a: wp.vec3, b: wp.vec3):
    """(t, squared distance) for the point a + t (b - a), 0 <= t <= 1, nearest q."""
    ab = b - a
    length2 = wp.dot(ab, ab)
    t = float(0.0)
    if length2 > 0.0:
        t = wp.clamp(wp.dot(q - a, ab) / length2, 0.0, 1.0)
    d = q - (a + t * ab)
    return t, wp.dot(d, d)


@wp.func
def closest_on_triangle(q: wp.vec3, x0: wp.vec3, x1: wp.vec3, x2: wp.vec3):
    """Barycentric weights (l0, l1, l2) of the point of triangle x0 x1 x2 nearest q,
    and its squared distance to q.

    1. Project q onto the triangle's plane: with e1 = x1 - x0, e2 = x2 - x0 and
       d = q - x0, solve
           [e1.e1  e1.e2] [l1]   [e1.d]
           [e1.e2  e2.e2] [l2] = [e2.d],   l0 = 1 - l1 - l2.
    2. If l0, l1, l2 >= 0 the projection is inside the triangle: that is the answer.
       Otherwise the nearest point is on the boundary: the nearest of the three
       edges' nearest points (closest_on_segment).
    """
    e1 = x1 - x0
    e2 = x2 - x0
    d = q - x0
    a11 = wp.dot(e1, e1)
    a12 = wp.dot(e1, e2)
    a22 = wp.dot(e2, e2)
    det = a11 * a22 - a12 * a12
    if det > 1.0e-12 * a11 * a22:  # skip step 1 for a degenerate (flat) triangle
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
    """(triangle, barycentric weights) of the point of a shape's mesh nearest q
    (mesh frame): check every triangle and keep the closest. On a tie (q nearest a
    shared vertex or edge) the first triangle wins; the blended grain is the same
    for all of them, because the weights then sit only on the shared corners."""
    best_f = int(-1)
    best_w = wp.vec3(0.0, 0.0, 0.0)
    best_d = float(1.0e30)
    for f in range(info[2]):
        tri = F.mesh_tri[info[1] + f]
        w, dist = closest_on_triangle(
            q, F.mesh_vert[info[0] + tri[0]], F.mesh_vert[info[0] + tri[1]], F.mesh_vert[info[0] + tri[2]]
        )
        if dist < best_d:
            best_d = dist
            best_f = f
            best_w = w
    return best_f, best_w


@wp.func
def find_triangle(q: wp.vec3, F: Fields, gid: int, info: wp.vec4i):
    """(triangle, barycentric weights (l0, l1, l2)) of the point of shape gid's mesh
    nearest q (mesh frame). Both ways give the same point (test_mesh_grain.py)."""
    if F.use_warp == 1:
        # Warp's built-in: a BVH search. Its weights are (u, v) with
        # point = u * corner0 + v * corner1 + (1 - u - v) * corner2
        hit = wp.mesh_query_point_no_sign(F.mesh_id[gid], q, 1.0e6)
        if not hit.result:
            return int(-1), wp.vec3(0.0, 0.0, 0.0)
        return hit.face, wp.vec3(hit.u, hit.v, 1.0 - hit.u - hit.v)
    return nearest_triangle(q, F, info)


@wp.func
def blend_vertex_grain(F: Fields, info: wp.vec4i, face: int, w: wp.vec3) -> wp.vec3:
    """Blend triangle `face`'s three vertex grains with barycentric weights w."""
    tri = F.mesh_tri[info[1] + face]
    g0 = F.vert_grain[info[0] + tri[0]]
    g1 = F.vert_grain[info[0] + tri[1]]
    g2 = F.vert_grain[info[0] + tri[2]]
    # grain has no sign, so line the corners up before blending them
    if wp.dot(g1, g0) < 0.0:
        g1 = -g1
    if wp.dot(g2, g0 + g1) < 0.0:
        g2 = -g2
    return w[0] * g0 + w[1] * g1 + w[2] * g2


@wp.func
def mesh_grain_local(scale: wp.vec3, gid: int, F: Fields, p: wp.vec3) -> wp.vec3:
    """Grain at local point `p`: the nearest triangle's three vertex grains,
    blended by where `p` falls in it. `p` and the result are in the shape's
    frame; the mesh and its grain are stored unscaled.

    Blending matters: contacts mostly land on vertices, where one triangle's own
    grain would depend on which of the surrounding triangles the search picked.
    """
    info = F.mesh_info[gid]
    face, w = find_triangle(wp.cw_div(p, scale), F, gid, info)
    if face < 0:
        return wp.vec3(0.0, 0.0, 0.0)
    # tangent directions stretch with the scale
    return wp.cw_mul(blend_vertex_grain(F, info, face, w), scale)


@wp.func
def material_coeff(F: Fields, a: int, b: int) -> wp.vec3:
    """(mu, mu_t, mu_b) for a contact between materials a and b (-1 = none)."""
    ia = int(0)
    ib = int(0)
    if a >= 0 and a < F.n_mat:
        ia = a + 1
    if b >= 0 and b < F.n_mat:
        ib = b + 1
    return F.coeff[ia * (F.n_mat + 1) + ib]


@wp.func
def shape_world_matrix(gid: int, bid: int, shape_transform: wp.array[wp.transform], body_q: wp.array[wp.transformf]) -> wp.mat44:
    """4x4 homogeneous matrix taking shape-local coordinates to world."""
    M = wp.transform_to_matrix(shape_transform[gid])
    if bid >= 0:
        M = wp.transform_to_matrix(body_q[bid]) * M
    return M


@wp.func
def structure_world(
    gid: int,
    bid: int,
    p_world: wp.vec3,
    n: wp.vec3,
    shape_transform: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transformf),
    shape_scale: wp.array(dtype=wp.vec3),
    F: Fields,
):
    """(structure direction, material id) of shape `gid` at a contact point. The
    direction is projected onto the tangent plane, and is zero where the shape has
    no structure. The material is -1 when the shape has none."""
    mode = F.mode[gid]
    mat = F.material[gid]
    if mode == NONE:
        return wp.vec3(0.0, 0.0, 0.0), mat
    M = shape_world_matrix(gid, bid, shape_transform, body_q)
    # A point has w = 1, so translation applies; a direction has w = 0, so it does not
    p_h = wp.inverse(M) * wp.vec4(p_world[0], p_world[1], p_world[2], 1.0)
    p_local = wp.vec3(p_h[0], p_h[1], p_h[2])
    d = wp.vec3(0.0, 0.0, 0.0)
    if mode == MESH:
        d = mesh_grain_local(shape_scale[gid], gid, F, p_local)
    else:
        d = structure_local(mode, p_local, F.dir[gid], F.prm[gid])
    s_h = M * wp.vec4(d[0], d[1], d[2], 0.0)
    s = wp.vec3(s_h[0], s_h[1], s_h[2])
    s = s - n * wp.dot(s, n)
    if wp.length(s) < _EPS:
        return wp.vec3(0.0, 0.0, 0.0), mat
    return wp.normalize(s), mat


@wp.func
def matchstick_cone(sA: wp.vec3, sB: wp.vec3, x_fallback: wp.vec3, mu: float, mu_tA: float, mu_bA: float):
    """
    Returns (t, mu_t, mu_b, d).

    Zero structure: the paper says only the surface with non-zero structure
    then determines the anisotropy. We read that as t = the non-zero direction
    and d = 1; taken literally Eq. 5 would give d = 0 (isotropic) instead.
    """
    la = wp.length(sA)
    lb = wp.length(sB)
    d = float(0.0)
    t = x_fallback
    if la > _EPS and lb > _EPS:
        a = sA / la
        b = sB / lb
        c = wp.dot(a, b)
        if c < 0.0:  # flip one for a positive dot
            b = -b
            c = -c
        theta = wp.acos(wp.clamp(c, 0.0, 1.0))
        d = 1.0 - 2.0 * theta / wp.pi
        t = wp.normalize(a + b)
    elif la > _EPS:
        t = sA / la
        d = 1.0
    elif lb > _EPS:
        t = sB / lb
        d = 1.0
    mu_t = d * mu_tA + (1.0 - d) * mu
    mu_b = d * mu_bA + (1.0 - d) * mu
    return t, mu_t, mu_b, d


@wp.kernel
def _eval_field(
    mode: int,
    d: wp.vec3,
    prm: wp.vec4,
    pts: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    out[i] = structure_local(mode, pts[i], d, prm)

class Matchstick:
    """Matchstick friction for one Newton model.

    Friction coefficients belong to material pairs, as in the paper's G_{A<->B}.
    By default every contact uses the scene's (mu, mu_t, mu_b); give surfaces
    material ids to vary them (set_material, set_shape_material). It owns
    friction for the whole scene: Newton's
    ShapeConfig.mu is ignored. Shapes default to zero structure and no material.

    Args:
        mu: isotropic coefficient, used when the structures are orthogonal.
        mu_t: anisotropic coefficient ALONG the structure (least resistance).
        mu_b: anisotropic coefficient ACROSS the structure. Needs mu_t <= mu_b.
        search: how MESH shapes find the triangle nearest a contact:
            "warp" (Warp's built-in BVH query, fast) or "loop" (check every
            triangle by hand, nearest_triangle; same answer, slower on big meshes).
    """

    def __init__(self, model, mu=0.6, mu_t=0.1, mu_b=1.0, search="warp"):
        _check(mu, mu_t, mu_b)
        if search not in ("warp", "loop"):
            raise ValueError('search must be "warp" or "loop"')
        self.search = search
        self.model = model
        self.mu, self.mu_t, self.mu_b = float(mu), float(mu_t), float(mu_b)
        n = model.shape_count
        self._mode = np.zeros(n, dtype=np.int32)
        self._dir = np.zeros((n, 3), dtype=np.float32)
        self._prm = np.zeros((n, 4), dtype=np.float32)
        self._material = np.full(n, -1, dtype=np.int32)
        self._mesh_grain = {}  # shape -> (vertices, 3) grain in the mesh's own frame
        self._materials = {}  # material id -> (mu, mu_t, mu_b)
        self._pairs = {}  # (id, id) sorted -> (mu, mu_t, mu_b)
        self._dirty = True

    # ---------------------------------------------------------- structure

    def set_structure(self, shape, mode, direction=(0.0, 0.0, 0.0), params=(0.0, 0.0, 0.0, 0.0)):
        """Give `shape` a structure field (see the mode constants above)."""
        if mode == MESH:
            raise ValueError("use set_mesh_grain() for MESH")
        self._mode[shape] = mode
        self._dir[shape] = direction
        p = list(params) + [0.0] * (4 - len(params))
        self._prm[shape] = p
        self._mesh_grain.pop(shape, None)
        self._dirty = True

    def set_mesh_grain(self, shape, grain):
        """Give a mesh shape one grain direction per vertex.

        `grain` is (vertices, 3) in the mesh's own vertex frame, in the order of
        its Mesh.vertices (mesh_grain.py builds these). It is blended across each
        triangle. A zero row means no structure at that vertex. Sign does not matter.
        """
        mesh = self._mesh(shape)
        g = np.asarray(grain, dtype=np.float32).reshape(-1, 3)
        if len(g) != len(mesh.vertices):
            raise ValueError(f"need {len(mesh.vertices)} grain rows, one per vertex, got {len(g)}")
        self._mode[shape] = MESH
        self._mesh_grain[shape] = g
        self._dirty = True

    def has_structure(self, shape):
        return self._mode[shape] != NONE

    # ---------------------------------------------------------- materials

    def set_material(self, material, mu, mu_t, mu_b):
        """Friction for contacts where one side is `material`: against a surface with
        no material, or with the same material. Two different materials use
        set_material_pair if given, else the average of their two coefficient sets
        (our choice; the paper only defines G per pair)."""
        _check(mu, mu_t, mu_b)
        self._materials[int(material)] = (float(mu), float(mu_t), float(mu_b))
        self._dirty = True

    def set_material_pair(self, a, b, mu, mu_t, mu_b):
        """Friction for contacts between materials a and b (either may be -1, none)."""
        _check(mu, mu_t, mu_b)
        self._pairs[tuple(sorted((int(a), int(b))))] = (float(mu), float(mu_t), float(mu_b))
        self._dirty = True

    def set_shape_material(self, shape, material):
        """Material id for a whole shape."""
        self._material[shape] = material
        self._dirty = True

    def coefficients(self, a, b):
        """(mu, mu_t, mu_b) used between materials a and b (-1 = none)."""
        pair = self._pairs.get(tuple(sorted((a, b))))
        if pair is not None:
            return pair
        ca, cb = self._materials.get(a), self._materials.get(b)
        if ca is not None and cb is not None:
            return tuple(0.5 * (x + y) for x, y in zip(ca, cb))
        if ca is not None or cb is not None:
            return ca if ca is not None else cb
        return (self.mu, self.mu_t, self.mu_b)

    # ---------------------------------------------------------- upload

    def _mesh(self, shape):
        mesh = self.model.shape_source[shape]
        if mesh is None or not hasattr(mesh, "indices"):
            raise ValueError(f"shape {shape} is not a mesh")
        return mesh

    def _upload(self):
        dev = self.model.device
        n = len(self._mode)
        F = Fields()
        F.mode = wp.array(self._mode, dtype=wp.int32, device=dev)
        F.dir = wp.array(self._dir, dtype=wp.vec3, device=dev)
        F.prm = wp.array(self._prm, dtype=wp.vec4, device=dev)
        F.material = wp.array(self._material, dtype=wp.int32, device=dev)

        # meshes with grain: our own vertex / triangle tables, with the per-vertex grain
        # on the same rows. Row 0 of every table is padding, so no array is ever empty.
        info = np.zeros((n, 4), dtype=np.int32)
        verts, tris, grains = [np.zeros((1, 3))], [np.zeros((1, 3), dtype=np.int32)], [np.zeros((1, 3))]
        n_vert, n_tri = 1, 1
        for shape in sorted(self._mesh_grain):
            mesh = self._mesh(shape)
            v = np.asarray(mesh.vertices, dtype=np.float32)
            f = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
            info[shape] = (n_vert, n_tri, len(f), 0)
            verts.append(v)
            tris.append(f)
            grains.append(self._mesh_grain[shape])
            n_vert += len(v)
            n_tri += len(f)
        F.mesh_info = wp.array(info, dtype=wp.vec4i, device=dev)
        F.mesh_vert = wp.array(np.concatenate(verts).astype(np.float32), dtype=wp.vec3, device=dev)
        F.mesh_tri = wp.array(np.concatenate(tris).astype(np.int32), dtype=wp.vec3i, device=dev)
        F.mesh_id = self.model.shape_source_ptr  # Warp's wp.Mesh of each mesh shape
        F.use_warp = 1 if self.search == "warp" else 0
        F.vert_grain = wp.array(np.concatenate(grains).astype(np.float32), dtype=wp.vec3, device=dev)

        # dense pair table; id k sits at index k + 1, index 0 = no material
        ids = set(self._materials) | {i for pair in self._pairs for i in pair}
        n_mat = max([i for i in ids if i >= 0], default=-1) + 1
        table = np.zeros((n_mat + 1, n_mat + 1, 3), dtype=np.float32)
        for ia in range(n_mat + 1):
            for ib in range(n_mat + 1):
                table[ia, ib] = self.coefficients(ia - 1, ib - 1)
        F.coeff = wp.array(table.reshape(-1, 3), dtype=wp.vec3, device=dev)
        F.n_mat = n_mat

        self.fields = F
        self._dirty = False

    def field(self, shape, points_local):
        """Evaluate a shape's structure field at local points, for plotting."""
        if self._dirty:
            self._upload()
        dev = self.model.device
        pts = wp.array(np.asarray(points_local, dtype=np.float32), dtype=wp.vec3, device=dev)
        out = wp.zeros(len(pts), dtype=wp.vec3, device=dev)
        wp.launch(
            _eval_field,
            dim=len(pts),
            inputs=[int(self._mode[shape]), wp.vec3(*self._dir[shape]), wp.vec4(*self._prm[shape]), pts, out],
            device=dev,
        )
        return out.numpy()


def _check(mu, mu_t, mu_b):
    if not mu_t <= mu_b:
        raise ValueError("the paper requires mu_t <= mu_b")
