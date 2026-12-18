"""Show an OBJ mesh in Polyscope: python view_obj.py mesh.obj"""

import sys
import numpy as np
import polyscope as ps

def load_obj(path):
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(c.split("/")[0]) - 1 for c in line.split()[1:]]
                faces += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]  # fan-triangulate polygons
    return np.array(verts), np.array(faces)

V, F = load_obj(sys.argv[1])
ps.init()
ps.set_up_dir("y_up")                      # OBJ files are usually Y-up
mesh = ps.register_surface_mesh("suzanne", V, F, smooth_shade=True)
mesh.set_color((0.82, 0.62, 0.42))
ps.show()                                   # blocks until the window closes
