# Newton research setup

A ready-to-use workspace for experimenting with the Newton physics engine.
Your code and Newton's code run inside Docker, so you do not have to install
Python packages on your Mac.

You need Docker running. If it is not, see the bottom of this page.

## Run something

```bash
./run.sh
```

That runs `my_research/scene.py`. To run a different file:

```bash
./run.sh my_research/my_experiment.py
```

To make the scene shorter or longer:

```bash
./run.sh --seconds 0.5
```


## Matchstick friction (Erleben, Macklin, Andrews & Kry, 2020)

`my_research/matchstick.py` and `my_research/matchstickMujoco.py` add the
paper's anisotropic friction to Newton's MuJoCo solver. They do not change any Newton code. Each surface can have a
"grain" direction, and things slide easily along the grain and resist sliding
across it.

```bash
./run.sh my_research/channel.py   # Fig. 3: cubes channelled (also spread.py, slalom.py, uniform.py)
```

To watch one in the browser, add `--viewer`:

```bash
./run.sh my_research/spread.py --viewer
```

Usage:

```python
import matchstick as msk
import scene_utils as su

# 1. Build the scene: the slope, plus one cube at each (u, v)
model, ramp = su.cube_scene([(0.0, -4.0), (1.0, -4.0)])

# 2. Create the friction material
ms = msk.Matchstick(model, mu=0.3, mu_t=0.1, mu_b=1.0)

# 3. Give the slope a grain
ms.set_structure(ramp.shape, msk.CHANNEL, params=(0.45, 0.0))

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

`my_research/mesh_grain.py` loads any OBJ/STL/PLY as a sliding body and
lets you paint a grain on it, one direction per vertex. `suzanne.py` shows
four Blender monkeys with different grains:

```bash
./run.sh my_research/suzanne.py --viewer
```

The red strokes on each monkey are her grain.

```python
import mesh_grain as mg

mesh = mg.load_mesh("my_research/assets/suzanne.obj", scale=0.25)  # Y-up file -> Z-up
body, shape = su.add_mesh(builder, ramp, mesh, u=0.0, v=-4.0)
...
ms.set_mesh_grain(shape, mg.grain_rings(mesh, axis=(0, 0, 1)))
```

Ready-made grains: `grain_direction`, `grain_rings`, `grain_gradient` and
`grain_isolines` (both from a value painted on each vertex). For your own, write
`fn(points, normals)` that returns a direction per vertex and call
`mg.grain_from_function(mesh, fn)`.

Use an infinite slope (`width=0.0, length=0.0`) under meshes that are not
closed, like Suzanne. Newton creates bad contacts between such a mesh and a
finite plane.

### Grain and materials from a UV texture

Grain and friction materials can also come from a texture painted over the
model's UVs, read at every contact. The format is the one
`my_research/tools/obj_grain_texture.py` writes: a `.bin` with
`(comp0, comp1, material id)` per texel.

```python
mesh, uv, _ = mg.load_textured_obj("model.obj", scale=0.25)  # keeps UVs, no seam splitting
body, shape = su.add_mesh(builder, ramp, mesh, u=0.0, v=-4.0)
...
ids = mg.obj_material_ids("model.obj")        # same numbering as the texture script
ms.set_material(ids["rubber"], mu=0.8, mu_t=0.5, mu_b=1.2)
ms.set_texture_grain(shape, uv, mg.load_grain_texture("model.bin"), decode="vector")
```

```bash
./run.sh my_research/suzanne_texture.py --viewer
./run.sh my_research/test_texture_grain.py     # format and lookup checks, ~20 s
```

`decode` says how `comp0, comp1` become a direction. The format doesn't say,
so `"vector"` (they are the direction along u and v) is a guess until the
researcher confirms it. `"signed"` (flow-map style) and `"angle"` are the other
options. `mg.bake_grain_texture` writes any of our grain fields into this format.

## Watching the simulation

```bash
./run.sh --viewer
```

Then open <http://localhost:8080> in your browser. Press Ctrl+C in the
terminal to stop it.

## If Docker is not running
```bash
colima start
```