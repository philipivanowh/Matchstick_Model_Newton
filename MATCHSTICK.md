# Matchstick anisotropic friction on Newton / MuJoCo — implementation notes

These notes record what was built, why it works, and the traps that cost time.

Paper: K. Erleben, M. Macklin, S. Andrews, P. G. Kry, **"The Matchstick Model
for Anisotropic Friction Cones"**, Computer Graphics Forum 39(1), 450–461, 2020.
DOI 10.1111/cgf.13885. PDF: https://www.cs.mcgill.ca/~kry/pubs/cgf2019/matchstick.pdf

---

## 1. What exists

A working implementation of the paper's anisotropic friction, running on
Newton's **MuJoCo** solver. Since 2026-12-01 it is part of the Newton clone itself,
on the local branch `matchstick` (based on `49634863`, nothing committed yet): see
section 13. `matchstick_implementation/` holds the scenes, tests and the skiing game that use it.

Surfaces get a "grain" direction. Objects slide easily along the grain and
resist sliding across it. A grain field painted on a slope steers sliding
objects, reproducing the paper's Figure 3 (channelling, spreading, slaloming).

---

## 2. Machine and environment (do not re-derive this)

- Host is an **Intel Mac (x86_64), CPU only, no CUDA**.
- Newton's current source needs `warp-lang >= 1.17`, which has **no Intel-macOS
  build and no sdist**. So Newton **cannot run natively on this machine**. It
  must run in a `linux/amd64` container. Do not attempt a native install.
- Docker runs via **Colima**. If Docker is down: `colima start`.
- The image is `newton-dev` (~4 GB), built from `docker/Dockerfile`.
  `run.sh` builds it automatically if missing.
- The image contains Newton's **dependencies** only. The Newton **source** is
  the git clone at `newton/`, mounted at run time, with
  `PYTHONPATH=/workspace/newton` so Python imports the clone. Editing
  `newton/` takes effect on the next run with **no rebuild**.

Run anything:

```bash
./run.sh matchstick_implementation/channel.py --viewer
```

Raw form (what run.sh does):

```bash
docker run --rm -v "$PWD":/workspace -v newton-warp-cache:/warp-cache \
  -e PYTHONPATH=/workspace/newton -p 8080:8080 newton-dev python -u SCRIPT
```

### Environment traps

- **Check which Newton is loaded with `newton.__file__`, never
  `newton.__version__`.** The version string comes from the installed PyPI
  package (1.6.0), not the clone (1.7.0.dev0), so it is actively misleading.
- **Colima does not mount `/private/tmp`.** Scripts must live under the project
  directory, or be piped in with `docker run -i ... python - < script.py`.
- MuJoCo on this CPU took ~20 ms/step for 7 worlds of one box each. The browser
  viewer can play in **slow motion**. A multi-world batch takes minutes.
- First run after editing `newton/` recompiles Warp kernels (~30 s instead of
  ~10 s). Not a hang.
- The viewer is `ViewerViser` at http://localhost:8080 (WebGL in the browser).
  `ViewerGL` cannot work — there is no X11 in the container.
- The viewer page shows `Inactive` with only `WorldAxes` for a few seconds
  before geometry arrives. Wait for `/model` in the scene tree.

---

## 3. The physics

### Ordinary Coulomb friction

`|f_t| <= mu * N`. The allowed friction forces form a **disc of radius mu*N**,
so a friction "cone" over all N. A disc means friction always points exactly
opposite the sliding direction.

### The matchstick model

Each surface carries a **structure direction `s`**: the direction of least
resistance (wood grain). The disc becomes an **ellipse**:

```
(f_t / mu_t)^2 + (f_b / mu_b)^2 <= N^2          Eq. 13
```

with `mu_t` along the grain (small) and `mu_b` across it (large).

Two surfaces combine by how aligned their grains are:

```
theta = acos(|s_A . s_B|)          0..90 deg; sign of s is irrelevant
d     = 1 - (2/pi) * theta         1 parallel, 0 perpendicular       Eq. 5
t     = (s_A + s_B) / |s_A + s_B|  easy axis (flip one s if dot < 0) Eq. 7
b     = n x t                      hard axis                         Eq. 8
mu_t  = d*mu_t^A + (1-d)*mu                                          Eq. 10
mu_b  = d*mu_b^A + (1-d)*mu                                          Eq. 11
```

Worked example with the parameters used here (`mu=0.3, mu_t^A=0.1, mu_b^A=1.0`)
and grains 45 deg apart: `d = 0.5`, `mu_t = 0.2`, `mu_b = 0.65`, `t` on the
bisector.

### Why an ellipse matters

Friction obeys **maximal dissipation**: of the allowed forces, physics picks the
one draining energy fastest. On an ellipse that force is **not** anti-parallel
to the velocity:

```
f = -N * M^2 u / |M u|,     M = diag(mu_t, mu_b),  u = sliding direction
```

Sideways motion is killed hard, so objects get channelled along the grain,
almost like rails. That is what steers everything in the figures.

### Zero structure — an interpretation, not a formula

The paper says a surface with no structure lets "the object with the non-zero
structure determine the anisotropy", but gives no equation. Eq. 5 taken
literally would give `d = 0` (isotropic), which contradicts that sentence.
**This implementation uses `t = the non-zero grain, d = 1`.** Flag this if
results are ever compared against the authors'.

---

## 4. The implementation

MuJoCo's **elliptic cone** already has one friction coefficient per tangent
axis, so no Jacobian rescaling is needed. Per contact:

```
frame    <- rows (n, t, b)
friction <- (mu_t, mu_b, ...)
```

In MuJoCo Warp 3.12 (`solver.py`, `_eval_elliptic_middle` and its caller), the
sliding zone gives `(f_t/mu_t)^2 + (f_b/mu_b)^2 = N^2`, the paper's Eq. 13, and
`impratio` cancels out of it.

**Keep `friction[0] = mu_t`.** MuJoCo also uses `friction[0]` for its cone
regularization. With `mu_b` first, the 85 deg box crept 196 mm instead of 3.5 mm.

---

## 5. Where it hooks in

`SolverMuJoCo.step()` runs, in order:

```
_convert_contacts_to_mjwarp()   Newton contacts -> mjw_data.contact
  <-- OUR CODE                  SolverMuJoCoMatchstick overrides this method
_mujoco_warp_step()             builds the constraints and solves
```

The override only runs with `use_mujoco_contacts=False`, so Newton's collision
pipeline finds the contacts. `SolverMuJoCoMatchstick.step()` runs it when
`contacts` is `None`. The patch must run every step, because Newton's fast path
reuses frame and friction across substeps.

`_convert_contacts_to_mjwarp` and `mjc_geom_to_newton_shape` are **private**. A
`git pull` in `newton/` could rename them; rerun `newton.tests.test_matchstick` afterwards.

---

## 6. Files

The model and solver are in Newton (section 13). The rest lives in `matchstick_implementation/`:

| file | role |
| --- | --- |
| `scene_utils.py` | `Ramp` (tilted plane + u/v/w coords), `add_box`, `make_solver`, `simulate`, viewer field lines, `face_slope` camera |
| `uniform.py`, `channel.py`, `spread.py`, `slalom.py` | paper Fig. 3, one scene per file: cubes steered by a field. `--viewer` to watch |
| `box_grain.py` | slope grain and box grain together: three boxes at 0, 45 and 90 deg to the slope, showing the `d` blend |
| `test_slide_angle.py` | stick/slide check: each box must stay put just below its critical angle and slide just above it (section 7) |
| `slide_angle.py` | five slopes (grain 0, 22.5, 45, 67.5, 90 deg) each tilted to exactly its critical angle; live in Polyscope each slope has `mu_t`/`mu_b` sliders and shows the critical angle they give |
| `suzanne.py`, `mesh_grain.py` | custom meshes with their own grain, section 11 |
| `ski.py` | the skiing game, section 15 |
| `live_scene.py`, `live_view.py`, `polylink.py` | live Polyscope view: the simulation in Docker streams to a viewer on the Mac (`./play.sh live <scene>`); arrow keys, status lines and a follow camera for games |
| `_before_newton/` | the files as they were before the move into Newton |
| `scene.py`, `utils.py` | user's own separate scene — **not** part of the matchstick work |

Usage:

```python
from newton.solvers import SolverMuJoCoMatchstick, matchstick as msk
ms = msk.Matchstick(model, mu=0.3, mu_t=0.1, mu_b=1.0)   # mu_t along grain, mu_b across
ms.set_grain(ramp.shape, msk.GrainType.CONSTANT, direction=(0.0, 1.0, 0.0))
ms.set_friction(ramp.shape, 0.3, 0.05, 1.0)   # optional: this slope's own (mu, mu_t, mu_b)
solver = SolverMuJoCoMatchstick(model, ms)     # or su.make_solver(model, ms)
```

`set_friction` gives one shape its own friction values; a contact touching it uses those
instead of the `Matchstick`'s (if both shapes have their own, their average). It can be
called while the simulation runs: the next step uses the new values.

Grain types (`msk.GrainType`), evaluated in the **shape's local frame** (for a `Ramp`,
local +y is down-slope, x is across):

| mode | params | field | streamlines |
| --- | --- | --- | --- |
| `NONE` | – | zero structure | – |
| `CONSTANT` | direction | fixed local direction | straight |
| `CHANNEL` | `(k, x0)` | `(-k(x-x0), 1)` | `x-x0 = C e^(-k y)` converge |
| `SPREAD` | `(k, x0)` | `(+k(x-x0), 1)` | diverge |
| `SLALOM` | `(A, L, y0)` | `(A w cos(w(y-y0)), 1)`, `w=2pi/L` | `x = A sin(w(y-y0))` |
| `MESH` | per-vertex grain | set with `set_mesh_grain`, see section 11 | – |
| `TEXTURE` | texture + size | set with `set_texture_grain`, see section 14 | – |

Scenes use one build pattern (see `scene_utils.add_box`):
`begin_world()` … `add_link` + `add_shape_*` + `add_joint_free` +
`add_articulation([joint])` … `end_world()`, then
`finalize(skip_validation_joints=True)`.
Multiple independent experiments = multiple worlds in one model. MuJoCo needs
every world to have the same number of bodies.

---

## 7. Validation

`test_slide_angle.py` checks the stick condition below: every case is tried a little
below its critical angle `atan(1 / hypot(cos(phi)/mu_t, sin(phi)/mu_b))`, where the
box must stay put, and a little above, where it must slide.

The accelerations and slide angles in the table below came from an older script,
`validate_mujoco.py`, which is no longer in the repo.

Setup: a box on a 25 deg ramp, grain at angle `phi` from the fall line, box has
zero structure, `mu=0.3, mu_t=0.1, mu_b=1.0`. The box slides in a straight line
at angle `psi` from the grain, where the net force is parallel to the velocity:

```
tan(alpha) * sin(phi - psi) = (mu_b^2 - mu_t^2) sin(psi) cos(psi)
                              / sqrt(mu_t^2 cos^2(psi) + mu_b^2 sin^2(psi))

accel = g [ sin(alpha) cos(phi - psi) - cos(alpha) sqrt(mu_t^2 cos^2 psi + mu_b^2 sin^2 psi) ]

sticks when: tan(alpha) * hypot(cos(phi)/mu_t, sin(phi)/mu_b) <= 1
```

Results (accel; slide angle from the grain). The Kamino column is history: an
earlier Kamino backend matched the analytic values and was removed on 2026-10-31,
so MuJoCo no longer has an exact solver to compare with in this repo.

| case | predicted | Kamino (removed) | MuJoCo |
| --- | --- | --- | --- |
| isotropic | 1.479 | 1.479 | 1.479 |
| grain 0 deg | 3.257 | 3.257 | 3.257 |
| grain 40 deg | 2.327; 1.75 deg | 2.327; 1.75 deg | 2.362; 2.58 deg |
| grain 75 deg | 0.279; 2.88 deg | 0.279; 2.88 deg | 0.294; 3.91 deg |
| grain 85 deg, moved | sticks | 0.000 m | 0.004 m |
| box grain parallel | 3.257 | 3.257 | 3.266 |
| box grain orthogonal | 1.479 | 1.479 | 1.479 |

The oblique error is not removed by `dt=1/960` or `impratio=10`. Soft contact
is the suspect, but the cause is unconfirmed (`solref`/`solimp` not tried).

Fig. 3 after 3.5 s (Kamino / MuJoCo): channel width 0.30 / 0.29 m, spread width
17.98 / 17.43 m, slalom max distance from path 0.383 / 0.426 m.

---

## 8. What is ours, not the paper's

- **The field formulas** in the table above. The paper shows the behaviours
  (channelling, spreading, slaloming, ravine steering) but never publishes the
  fields that produced them.
- **Parameter values** (`mu`, `mu_t`, `mu_b`, slope angles). Not found in the paper's text.
- **The zero-structure rule** (section 3).
- Camera framing helpers.

## 9. Limitations and fragilities

- **Not implemented:** the paper's optional drilling/twisting torque about the
  contact normal (`mu_tau`). Contacts use `condim=3`, with no twist row.
- **Private API use**, see section 5.
- **Soft contact.** Oblique grain results are slightly off and a box that should
  stick creeps a few millimetres, see section 7.

## 10. Useful Newton facts learned along the way

- Friction combining differs per solver, and they disagree. MuJoCo: higher
  `priority` wins, else element-wise **max**. XPBD: **arithmetic mean**. VBD:
  **geometric mean** `sqrt(mu0*mu1)`. SemiImplicit: arithmetic mean. Same two
  materials give a 2x spread in effective friction across solvers.
- Mesh triangles must wind counter-clockwise seen from outside, or objects
  tunnel through with no error.
- `newton 1.6`'s `add_body()` already creates a free joint; calling
  `add_joint_free()` afterwards warns and produces an inconsistent model.
  `add_link()` does not.

---

## 11. Custom meshes with their own grain (added 2026-11-10)

Any triangle mesh can be a sliding body with its own grain. The demo is `suzanne.py`,
which uses Blender's Suzanne (`matchstick_implementation/assets/suzanne.obj`, from
alecjacobson/common-3d-test-models).

| file | role |
| --- | --- |
| Newton's `matchstick.py` | `GrainType.MESH`, `Matchstick.set_mesh_grain(shape, grain)`, Warp func `mesh_grain` |
| `mesh_grain.py` | `load_mesh` (Y-up -> Z-up, scale, centre on mass), `mass_properties`, `add_mesh_body`, grain builders, `GrainLines` viewer strokes |
| `scene_utils.py` | `add_mesh(builder, ramp, mesh, u, v, rot)`; scenes' `build()` may return a 5th item `draw(viewer, state)` |
| `suzanne.py` | four Suzannes face-down on an ungrained slope: none / crown-chin / rings / diagonal |

**How it works.** The grain is stored **per vertex**, in the mesh's own frame, in one flat
array `vertex_grain` with `vertex_start[shape]` = the shape's first row. At a contact the point
is moved into the shape frame and divided by `shape_scale`. Warp's `wp.mesh_query_point_no_sign`
(a BVH search on the shape's own Warp mesh, `Model.shape_source_ptr`) then gives the nearest
triangle and its barycentric weights, and `wp.mesh_get` gives that triangle's three vertex
numbers. Their grains are sign-aligned and blended with those weights; the result then goes
through the usual tangent projection.

**The hand-written search was dropped (2026-12-01).** Until the move into Newton a loop over
every triangle (`closest_on_triangle`, Ericson 5.1.5) could replace Warp's search, to state the
search on paper. It agreed with Warp's search to 4.5e-8 m on 5000 points but took 17-25 s for
one monkey's 3.5 s run. It is kept in `_before_newton/matchstick.py` and `test_mesh_grain.py`.

**Why per vertex, not per triangle.** A first version stored one grain per triangle. Contacts
against a plane land on vertices, and the nearest-triangle query picks an arbitrary triangle
around that vertex, often a steep one. Its grain projected onto the contact plane came out
12-35 deg off the fall line, so a grain combed straight downhill gave accel 0.65 instead of 2.43.
With blended vertex grain the error is under 2 deg.

**Grain builders** return (vertices, 3) unit tangents; zero rows mean no grain:
`grain_direction(mesh, d)`, `grain_rings(mesh, axis, center)` and
`grain_from_function(mesh, fn(points, normals))`.

**Mass.** Mass integration needs a closed mesh. Suzanne is open (her eyes are separate open
shells), so `mass_properties` uses the convex hull when `mesh.is_watertight` is false.
`add_mesh_body` sets that mass on the link with `lock_inertia=True`.

**Placement.** `add_mesh(..., settle=True)` tips the mesh onto the convex-hull facet facing
most nearly down. Without that, Suzanne landed on two nose points and pivoted, which kicked
her about 0.2 m/s down the slope.

**Newton bug found (unreported).** A finite plane (`add_shape_plane` with width/length > 0)
against an open mesh gives bogus contacts. With Suzanne they sat at the plane's far edge, 8 m
away, with -8 m depth, and the body flew off at ~75 m/s on its first contact. This was plain
`SolverMuJoCo` with `use_mujoco_contacts=False`, without matchstick. An infinite plane or a closed
(hull) mesh gives clean contacts. The 100x100 plane failed the same way. `suzanne.py` therefore
uses an infinite slope.

**Results** (20 deg slope, `mu=0.3, mu_t=0.1, mu_b=1.0`, slope ungrained, accel fitted over the second half):

| Suzanne grain | accel | analytic | notes |
| --- | --- | --- | --- |
| none | 0.590 | 0.590 | travels 3.83 m vs 3.61; start-up transient (a box shows +0.07 m) |
| crown-chin | 2.415 | 2.433 | box with the same grain: 2.433 |
| rings | 0 | sticks | `mu_b = 1.0 > tan 20` |
| diagonal 45 deg | - | - | slides along the grain, yaws, trips over at ~2.5 s and tumbles |

The fourth Suzanne turning while she slides is a real effect, not a bug. Once she slides
partly sideways, the high cross-grain friction at off-centre contacts trips her.

**Texture grain removed (2026-11-16).** A UV-texture grain mode (`TEXTURE`: grain and material
read per contact from a researcher's `.bin` texture) was built and then removed at the user's
request. Everything it used, plus the files as they were before the removal, is in
`matchstick_implementation/_removed_texture/` (see its README.txt).

**Rewritten for readability (2026-11-16).** Every file was rewritten to be shorter and easier to
read, with the same results (all scenes and tests print the same numbers as before). Unused parts
were removed: the `TOWARD` and `AROUND` field modes, the `grain_gradient`, `grain_isolines` and
`grain_from_faces` builders, and `scene_utils.add_static_box`. The files as they were before are in
`matchstick_implementation/_before_simplify/`.

---

## 12. Speed: where a step's time goes (2026-11-27)

Measured on `suzanne.py` (4 meshes of 968 triangles, 11-16 contacts per step), CPU, before
the buffer fix below:

| part of one step | ms |
| --- | --- |
| Newton collision | 4.8 |
| Newton -> MuJoCo contact conversion | 0.6 |
| matchstick grain kernel, including the triangle search (Warp BVH) | 0.18 |
| the same with the hand-written loop (since removed) | 0.73 |
| MuJoCo solve | 73 |

**The triangle search is not the bottleneck**: 0.2% of a step.

**Why marking a rigid body "soft" would not help.** In Newton, soft or rigid is not a flag on
a shape. A soft body is particles plus triangles (`particle_q`, `tri_indices`). Soft contacts do
carry the triangle and its barycentric weights (`Contacts.soft_contact_indices`,
`soft_contact_barycentric`), but:
- `SolverMuJoCo` ignores particles and soft contacts entirely.
- `TriMeshCollisionDetector` is self-collision of one particle mesh (cloth against itself),
  not a mesh against the slope.
- The soft path would need a duplicate particle mesh dragged along with each body every step.
  It gives a second contact set that would then have to be matched to MuJoCo's contacts,
  which is another search.

Newton's rigid narrow phase does know the feature: mesh-plane contacts carry the vertex index,
mesh-triangle contacts the triangle index, in `ContactData.sort_sub_key` (`narrow_phase.py`,
`contact_reduction_global.py`). It is not stored in `Contacts`, though. Exposing it would mean
changing Newton, for at most a 0.2% gain.

**What did cost time: buffer sizes.** `CollisionPipeline` defaults to 1000 contact slots, and
`SolverMuJoCo` sizes `naconmax`/`njmax` from that (Suzanne: 1000 / 1200). MuJoCo Warp launches
its kernels over every slot, used or not, and on a CPU every empty slot costs time.
`SolverMuJoCoMatchstick` now gives Newton and MuJoCo `CONTACTS_PER_BODY = 16` slots per body
(at least 64); `max_contacts=` overrides it. All 8 scripts print exactly the same numbers as
before. Wall time of each whole script (about 10 s of it is start-up):

| script | before | after |
| --- | --- | --- |
| `slalom.py` | 126 s | 36 s |
| `suzanne.py` | 69 s | 24 s (73 -> 23 ms per step) |
| `box_grain.py` | 47 s | 25 s |
| `test_slide_angle.py` | 18.5 s | 14 s |
| `uniform.py`, `channel.py`, `spread.py`, `slide_angle.py` | 14-24 s | unchanged |

The scenes that gained most are the ones where the solver iterates more, because every
iteration sweeps all the slots. If Newton prints `Contact buffer overflowed N > M`, contacts
were dropped: pass a larger `max_contacts`.

**Matchstick itself doubles the solve.** With the grain kernel skipped, MuJoCo's solver converges
in 1 iteration per step. With it, it takes about 4, because the ellipse with `mu_t=0.1, mu_b=1.0`
is harder than MuJoCo's default cone. That doubled Suzanne's step (38 -> 78 ms before the buffer
fix). Lowering `iterations` does not help: with 10 the time stays the same, since the solver
already stops after about 4. With `ls_iterations=5` mujoco_warp starts printing
`linesearch iterations limit reached`.

---

## 13. Matchstick inside Newton (2026-12-01)

The model now lives in the Newton clone, on the local branch `matchstick` (nothing
committed). It follows `style3d`'s pattern: the solver class in `newton.solvers`, its
helpers in a submodule.

```python
from newton.solvers import SolverMuJoCoMatchstick, matchstick
```

| file (in `newton/`) | role |
| --- | --- |
| `newton/_src/solvers/matchstick/matchstick.py` | the model: `GrainType`, the `MatchstickData` struct, grain lookups, the cone blend (Eqs. 5-11), `Matchstick` |
| `newton/_src/solvers/matchstick/texture.py` | grain textures: `.bin` files, procedural textures, texture to vertex grain |
| `newton/_src/solvers/matchstick/solver_matchstick.py` | `SolverMuJoCoMatchstick` and its per-contact kernel |
| `newton/_src/solvers/__init__.py` | exports both |
| `newton/tests/test_matchstick.py` | 15 unit tests |
| `docs/api/newton_solvers_matchstick.rst`, `docs/api/newton_solvers.rst` | API pages, written by `docs/generate_api.py` |
| `changelog/+matchstick-friction-ced7d491.added.md` | changelog entry |

Changes from the `matchstick_implementation` version: `set_structure` is now `set_grain`, `has_structure`
is `grain_type`, `field` is `grain_at`, and the mode constants are the `GrainType` enum.
Meshes are read from Warp's own mesh instead of a copy. Points are moved with
`wp.transform_*` instead of 4x4 matrices. The device data is rebuilt by `data()` after any change.

All 8 scripts print the same numbers as before, to the last digit or within 0.01, except
Suzanne's tumbling monkeys (diagonal accel 0.595 -> 0.568): rounding from the new transforms,
which section 11's 1 um sensitivity amplifies.

Tests (~22 s; with the matchstick kernel switched off the three physics tests fail):

```bash
docker run --rm -v "$PWD":/workspace -v newton-warp-cache:/warp-cache -e PYTHONPATH=/workspace/newton \
  -w /workspace/newton newton-dev python -m unittest -v newton.tests.test_matchstick
```

---

## 14. Grain textures, the simple way (2026-12-01)

A grain texture is an image whose texels hold `(grain u, grain v, material id)`. The file
layout is the texture-authoring script's (`_removed_texture/matchstick_implementation/tools/obj_grain_texture.py`):
int32 `(width, height, 3)`, then float32 texels `(height, width, 3)`, row 0 at `v = 0`.
`load_grain_texture` and `save_grain_texture` read and write it;
`grain_texture_from_function(fn, width, height)` makes one from a formula.

- **On a flat shape**, `set_texture_grain(shape, texture, size=(x, y))` lays the texture over
  the shape's xy plane, centred. A contact reads the texel it lands on (nearest texel, no
  blending). `(grain u, grain v)` becomes the local direction `(u * size x, v * size y, 0)`.
  A material id given friction with `set_material(id, mu, mu_t, mu_b)` sets that side's friction.
- **On a UV-mapped mesh**, `vertex_grain_from_texture(vertices, indices, uvs, texture)` turns the
  texture into one grain per vertex, once: each triangle maps its corners' texel grain into 3D
  with its own UV axes (dP/du, dP/dv), and each vertex takes the area-weighted average. The
  result goes to `set_mesh_grain`. Materials are not read on meshes.

This is much simpler than the removed texture mode, which rebuilt vertex grain by least squares.
Back then that brought Suzanne's contact-vertex error from ~15 deg (plain averaging, as now) to
2-4 deg. The simple way suits flat shapes and smooth meshes.

---

## 15. The skiing game (2026-12-01)

```bash
./play.sh live ski                           # play in Polyscope: left/right arrows turn the skis
./run.sh matchstick_implementation/ski.py    # autopilot, with matchstick and with round friction
```

Each ski has a `CONSTANT` grain along its length. The arrow keys only twist the skis toward a
target heading (a torque about the slope normal); the grip across the skis (`mu_b`) bends the
path. The slope is a procedural texture (`piste(u, v)`), 80 x 240 m at 4 texels/m:

| surface | where | grain | mu | mu_t | mu_b |
| --- | --- | --- | --- | --- | --- |
| groomed | piste weaving along `x = 6 sin(2 pi y / 40)`, 10 m wide | along the piste | 0.35 | 0.04 | 0.9 |
| powder | everywhere else | none: the skis decide | 0.5 | 0.15 | 1.2 |
| ice | patches on the piste | along the piste | 0.05 | 0.02 | 0.12 |

Autopilot on a 15 deg slope, 10 gates over 210 m, aiming 3 m down the piste's middle line:

| friction | gates | time | sideways range of the path |
| --- | --- | --- | --- |
| matchstick | 10/10 | 41.6 s | 12.4 m (the piste swings 12 m) |
| round: every surface glides with its `mu_t` in all directions | 0/10 | 20.2 s | 0.6 m |

Game shortcuts, not physics: the centre of mass sits at the skis so carving cannot tip the
skier, the upper body (one tall capsule with a black visor for an eye, capsule arms, poles) only shows and
never touches the snow, and air drag (`F = -0.7 |v| v`) caps speed near 15 m/s. The upper body leans into
turns, display only: `SkiRun.lean` balances the sideways pull of the turn, atan(v * yaw rate / g cos alpha),
smoothed over 0.2 s and capped at 40 deg, and `live_view.py` tilts those shapes about the skis' long axis.

`DT = 1/60` s. A step costs ~15 ms on this CPU, almost all of it MuJoCo Warp's ~100 kernel
launches from Python (fewer contact slots barely help), so 1/60 is what keeps up with real
time: the live run measured 94% of real time.

Viewer additions, usable by any scene: `live_scene.py` reads an optional `DT`, a fifth
`build()` item with `control(state, dt, keys)`, `status(state)` and `reset()`, and slope
attributes `draw_mesh`, `grain_seeds`, `follow_body` and `stroke_scale`. `live_view.py` sends
the arrow keys, shows the status lines and colours the slope per vertex. Stroke thickness is
now in metres: Polyscope's scene-relative radius had made contact strokes 17 cm thick in
Suzanne's scene.

- **Grain lines.** A slope with `grain_seeds` gets continuous lines along its grain instead of
  short strokes on a grid: `scene_utils.grain_lines_world` starts at each seed and steps 1 m at
  a time along the grain the solver reads (Euler's method), stopping where there is none. On the
  piste they look like a groomer's corduroy; powder gets none. The game draws no contact strokes,
  and leaving the slope starts the run over.
- **Chase camera.** 6 m behind and 2 m above the skier, looking 10 m ahead, along the fall line
  turned halfway toward the skier's direction of travel. That direction is smoothed (10% of the
  new one per frame) and drifts back to the fall line when the skier stands still, so the view
  always looks downhill.
