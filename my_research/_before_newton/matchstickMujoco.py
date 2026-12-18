"""Matchstick friction inside Newton's MuJoCo solver.

MuJoCo's elliptic friction cone has its own coefficient for each of a contact's
two friction directions. So after Newton turns its contacts into MuJoCo contacts,
one kernel rewrites every contact's

    frame    rows (n, t, b): normal, easy direction t, hard direction b = n x t
    friction (mu_t, mu_b, ...)

with the paper's Eqs. 7, 8, 10, 11. MuJoCo then keeps
(f_t / mu_t)^2 + (f_b / mu_b)^2 <= N^2, the paper's Eq. 13.

friction[0] must be mu_t: MuJoCo also uses friction[0] to soften the cone, and
with mu_b there a box that should stick crept ~50x further.
This overrides private SolverMuJoCo methods: recheck after updating Newton.
"""

import warp as wp

import newton
from newton._src.core.types import vec5
from newton.solvers import SolverMuJoCo

from matchstick import Fields, contact_friction, matchstick_cone, structure_world


@wp.func
def _grain(
    shape: int,
    p: wp.vec3,
    n: wp.vec3,
    shape_body: wp.array(dtype=int),
    shape_transform: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transformf),
    shape_scale: wp.array(dtype=wp.vec3),
    F: Fields,
) -> wp.vec3:
    if shape < 0:  # a MuJoCo geom with no Newton shape has no grain
        return wp.vec3(0.0, 0.0, 0.0)
    return structure_world(shape, shape_body[shape], p, n, shape_transform, body_q, shape_scale, F)


@wp.kernel
def _apply_matchstick(
    # MuJoCo's contacts
    nacon: wp.array(dtype=int),
    c_pos: wp.array(dtype=wp.vec3),
    c_frame: wp.array(dtype=wp.mat33),
    c_friction: wp.array(dtype=vec5),
    c_geom: wp.array(dtype=wp.vec2i),
    c_world: wp.array(dtype=int),
    geom_to_shape: wp.array2d(dtype=wp.int32),
    # Newton's shapes, and the grain
    shape_body: wp.array(dtype=int),
    shape_transform: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transformf),
    shape_scale: wp.array(dtype=wp.vec3),
    F: Fields,
):
    i = wp.tid()
    if i >= nacon[0]:
        return

    C = c_frame[i]  # rows: normal, friction direction 1, friction direction 2
    n = wp.vec3(C[0, 0], C[0, 1], C[0, 2])
    fallback = wp.vec3(C[1, 0], C[1, 1], C[1, 2])  # MuJoCo's own direction, used if neither side has grain
    p = c_pos[i]

    world = c_world[i]
    shape_a = geom_to_shape[world, c_geom[i][0]]
    shape_b = geom_to_shape[world, c_geom[i][1]]
    grain_a = _grain(shape_a, p, n, shape_body, shape_transform, body_q, shape_scale, F)
    grain_b = _grain(shape_b, p, n, shape_body, shape_transform, body_q, shape_scale, F)
    friction = contact_friction(shape_a, shape_b, F)  # (mu, mu_t, mu_b)
    t, mu_t, mu_b, _ = matchstick_cone(grain_a, grain_b, fallback, friction[0], friction[1], friction[2])
    b = wp.cross(n, t)

    c_frame[i] = wp.mat33(n[0], n[1], n[2], t[0], t[1], t[2], b[0], b[1], b[2])
    f = c_friction[i]
    c_friction[i] = vec5(mu_t, mu_b, f[2], f[3], f[4])


CONTACTS_PER_BODY = 16  # contact slots per body; one resting on a plane uses about 4


class SolverMuJoCoMatchstick(SolverMuJoCo):
    """SolverMuJoCo with matchstick friction on every contact.

    Newton's collision pipeline finds the contacts (the override below only runs
    on that path); step() runs it itself when `contacts` is None.

    max_contacts: contact slots for the whole model, all worlds together. None gives
        CONTACTS_PER_BODY per body, at least 64. MuJoCo Warp runs its kernels over every
        slot, used or not, so Newton's default of ~1000 made a 4-body scene's steps
        3x slower on a CPU. If Newton prints "Contact buffer overflowed", pass more.
    """

    def __init__(self, model, matchstick, max_contacts=None, **kwargs):
        if max_contacts is None:
            max_contacts = max(64, CONTACTS_PER_BODY * model.body_count)
        per_world = -(-max_contacts // max(1, model.world_count))  # rounded up
        kwargs.setdefault("nconmax", per_world)
        kwargs.setdefault("njmax", 3 * per_world)  # elliptic cone: 3 constraint rows per contact
        super().__init__(model, cone="elliptic", use_mujoco_contacts=False, **kwargs)
        self._matchstick = matchstick
        self._pipeline = newton.CollisionPipeline(model, rigid_contact_max=max_contacts)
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
        c = data.contact
        inputs = [
            data.nacon, c.pos, c.frame, c.friction, c.geom, c.worldid, self.mjc_geom_to_newton_shape,
            model.shape_body, model.shape_transform, state_in.body_q, model.shape_scale, ms.fields,
        ]
        wp.launch(_apply_matchstick, dim=data.naconmax, inputs=inputs, device=model.device)

    def active_contacts(self):
        """The last step's contacts as numpy: (world ids, easy directions t, (mu_t, mu_b))."""
        c = self.mjw_data.contact
        n = int(self.mjw_data.nacon.numpy()[0])
        return c.worldid.numpy()[:n], c.frame.numpy()[:n, 1], c.friction.numpy()[:n, :2]
