# Newton research setup

A ready-to-use workspace for experimenting with the Newton physics engine.
Your code and Newton's code run inside Docker, so you do not have to install
Python packages on your Mac.

You need Docker running. If it is not, see the bottom of this page.

## Run something

```bash
./run.sh
```

That runs `matchstick_implementation/scene.py`. To run a different file:

```bash
./run.sh matchstick_implementation/my_experiment.py
```

To make the scene shorter or longer:

```bash
./run.sh --seconds 0.5
```


## Matchstick friction (Erleben, Macklin, Andrews & Kry, 2020)

The paper's anisotropic friction is part of the Newton clone in `newton/` (branch
`matchstick`): `newton.solvers.SolverMuJoCoMatchstick` and `newton.solvers.matchstick`.
Each surface can have a "grain" direction, and things slide easily along the grain and
resist sliding across it.

```bash
./run.sh matchstick_implementation/channel.py   # Fig. 3: cubes channelled (also spread.py, slalom.py, uniform.py)
```

To watch one in the browser, add `--viewer`:

```bash
./run.sh matchstick_implementation/spread.py --viewer
```

Usage:

```python
from newton.solvers import matchstick as msk
import scene_utils as su

# 1. Build the scene: the slope, plus one cube at each (u, v)
model, ramp = su.cube_scene([(0.0, -4.0), (1.0, -4.0)])

# 2. Create the friction material
ms = msk.Matchstick(model, mu=0.3, mu_t=0.1, mu_b=1.0)

# 3. Give the slope a grain
ms.set_grain(ramp.shape, msk.GrainType.CHANNEL, params=(0.45, 0.0))

# 4. Create the solver with the material
solver = su.make_solver(model, ms)

# 5. Run it
frames, times = su.simulate(model, solver, seconds=3.5)
```

Two things are our own choices, not the paper's:

- The field shapes for Figs. 3-5. The paper shows the behaviours but not the
  formulas behind them.
- When one surface has no grain, we let the other surface decide the friction
  on its own. The paper says this is what should happen but gives no formula.

## Your own models with their own grain

`matchstick_implementation/mesh_grain.py` loads any OBJ/STL/PLY as a sliding body and
lets you paint a grain on it, one direction per vertex. `suzanne.py` shows
four Blender monkeys with different grains:

```bash
./run.sh matchstick_implementation/suzanne.py --viewer
```

The red strokes on each monkey are her grain.

```python
import mesh_grain as mg

mesh = mg.load_mesh("matchstick_implementation/assets/suzanne.obj", scale=0.25)  # Y-up file -> Z-up
body, shape = su.add_mesh(builder, ramp, mesh, u=0.0, v=-4.0)
...
ms.set_mesh_grain(shape, mg.grain_rings(mesh, axis=(0, 0, 1)))
```

Ready-made grains: `grain_direction` (one direction everywhere) and
`grain_rings` (around an axis). For your own, write `fn(points, normals)` that
returns a direction per vertex and call `mg.grain_from_function(mesh, fn)`.

Use an infinite slope (`width=0.0, length=0.0`) under meshes that are not
closed, like Suzanne. Newton creates bad contacts between such a mesh and a
finite plane.

## Skiing game

```bash
./play.sh live ski
```

A slalom down a slope whose grain comes from a procedural texture: a groomed piste
with grain along it, powder beside it and ice patches. The left/right arrows turn the
skis; the skis' own grain (they glide along, grip across) is what steers the skier.
`./run.sh matchstick_implementation/ski.py` lets an autopilot ski it twice: with matchstick friction it
passes all 10 gates, with ordinary round friction none.

The model's tests:

```bash
docker run --rm -v "$PWD":/workspace -v newton-warp-cache:/warp-cache -e PYTHONPATH=/workspace/newton \
  -w /workspace/newton newton-dev python -m unittest -v newton.tests.test_matchstick
```

## Watching the simulation

```bash
./run.sh --viewer
```

Then open <http://localhost:8080> in your browser. Press Ctrl+C in the
terminal to stop it.

To watch a scene live in Polyscope on your Mac instead (the simulation runs in
Docker and streams to `matchstick_implementation/live_view.py`):

```bash
./play.sh live slide_angle
```

Any scene file with a `build()` works in place of `slide_angle`. Closing the
Polyscope window stops the simulation; "start over" puts every body back.

In `slide_angle` each of the five slopes is tilted to exactly its critical angle,
and the panel has sliders for that slope's `mu_t` and `mu_b`. It shows the critical
angle they give and whether the box should slide or stay put.

## If Docker is not running
```bash
colima start
```