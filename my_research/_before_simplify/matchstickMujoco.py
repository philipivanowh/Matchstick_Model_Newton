"""
Matchstick anisotropic friction for Newton's MuJoCo solver.

Implements Erleben, Macklin, Andrews & Kry, "The Matchstick Model for
Anisotropic Friction Cones", Computer Graphics Forum 39(1), 2020.

MuJoCo's elliptic cone already has one friction coefficient per tangent axis,
so nothing needs rescaling. Between Newton's contact
conversion and the MuJoCo step, I overwrite each contact's

    frame    <- rows (n, t, b)
    friction <- (mu_t, mu_b, ...)

where t, b, mu_t and mu_b are the paper's Eqs. 7, 8, 10 and 11. On the sliding
part of the cone MuJoCo's forces satisfy (f_t/mu_t)^2 + (f_b/mu_b)^2 = N^2,
the paper's Eq. 13.

Keep friction[0] = mu_t: MuJoCo also uses friction[0] for its cone
regularization, and with mu_b first a box that should stick creeps about 50
times further.

This overrides private SolverMuJoCo methods, so rerun validate_mujoco.py after
updating the Newton clone.
"""

import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton._src.core.types import vec5

from matchstick import Fields, material_coeff, matchstick_cone, structure_world


@wp.func
def _structure(
    shape: int,
    p: wp.vec3,
    n: wp.vec3,
    shape_body: wp.array(dtype=int),
    shape_transform: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transformf),
    shape_scale: wp.array(dtype=wp.vec3),
    F: Fields,
):
    # A MuJoCo geom with no Newton shape has zero structure and no material
    if shape < 0:
        return wp.vec3(0.0, 0.0, 0.0), int(-1)
    return structure_world(shape, shape_body[shape], p, n, shape_transform, body_q, shape_scale, F)


@wp.kernel
def _apply_matchstick(
    # MuJoCo Warp contacts
    nacon: wp.array(dtype=int),
    c_pos: wp.array(dtype=wp.vec3),
    c_frame: wp.array(dtype=wp.mat33),
    c_friction: wp.array(dtype=vec5),
    c_geom: wp.array(dtype=wp.vec2i),
    c_world: wp.array(dtype=int),
    geom_to_shape: wp.array2d(dtype=wp.int32),
    # Newton shapes + matchstick fields and materials
    shape_body: wp.array(dtype=int),
    shape_transform: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transformf),
    shape_scale: wp.array(dtype=wp.vec3),
    F: Fields,
):
    i = wp.tid()
    if i >= nacon[0]:
        return

    C = c_frame[i]  # rows: normal, tangent x, tangent y
    n = wp.vec3(C[0, 0], C[0, 1], C[0, 2])
    x = wp.vec3(C[1, 0], C[1, 1], C[1, 2])
    p = c_pos[i]

    w = c_world[i]
    geom = c_geom[i]
    shape_a = geom_to_shape[w, geom[0]]
    shape_b = geom_to_shape[w, geom[1]]
    sA, matA = _structure(shape_a, p, n, shape_body, shape_transform, body_q, shape_scale, F)
    sB, matB = _structure(shape_b, p, n, shape_body, shape_transform, body_q, shape_scale, F)
    k = material_coeff(F, matA, matB)  # (mu, mu_t, mu_b) of this material pair
    t, mu_t, mu_b, _ = matchstick_cone(sA, sB, x, k[0], k[1], k[2])
    b = wp.cross(n, t)

    c_frame[i] = wp.mat33(n[0], n[1], n[2], t[0], t[1], t[2], b[0], b[1], b[2])
    f = c_friction[i]
    c_friction[i] = vec5(mu_t, mu_b, f[2], f[3], f[4])


class SolverMuJoCoMatchstick(SolverMuJoCo):
    """SolverMuJoCo with matchstick friction on every contact.

    Newton's collision pipeline replaces MuJoCo's, because the override below
    only runs on that path. step() collides by itself when contacts is None.

    Args:
        model: the Newton model.
        matchstick: a matchstick.Matchstick holding the material and structure
            fields.
        **kwargs: passed on to SolverMuJoCo.
    """

    def __init__(self, model, matchstick, **kwargs):
        super().__init__(model, cone="elliptic", use_mujoco_contacts=False, **kwargs)
        self._matchstick = matchstick
        self._pipeline = newton.CollisionPipeline(model)
        self._contacts = self._pipeline.contacts()

    def step(self, state_in, state_out, control, contacts, dt):
        if contacts is None:
            self._pipeline.collide(state_in, self._contacts)
            contacts = self._contacts
        super().step(state_in, state_out, control, contacts, dt)

    def _convert_contacts_to_mjwarp(self, model, state_in, contacts):
        super()._convert_contacts_to_mjwarp(model, state_in, contacts)
        ms = self._matchstick
        if ms._dirty:
            ms._upload()
        data = self.mjw_data
        wp.launch(
            _apply_matchstick,
            dim=data.naconmax,
            inputs=[
                data.nacon,
                data.contact.pos,
                data.contact.frame,
                data.contact.friction,
                data.contact.geom,
                data.contact.worldid,
                self.mjc_geom_to_newton_shape,
                model.shape_body,
                model.shape_transform,
                state_in.body_q,
                model.shape_scale,
                ms.fields,
            ],
            device=model.device,
        )

    def active_contacts(self):
        """Per-contact cone of the last step as numpy: world id, t, [mu_t, mu_b]."""
        c = self.mjw_data.contact
        k = int(self.mjw_data.nacon.numpy()[0])
        return c.worldid.numpy()[:k], c.frame.numpy()[:k, 1], c.friction.numpy()[:k, :2]
