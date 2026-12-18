import numpy as np
import sys
import os
from collections import defaultdict
import json
import argparse

TEX_WIDTH = 256
TEX_HEIGHT = 256
DIM = 3  # (comp0, comp1, material_id)

try:
    import imageio
except ImportError:
    print("imageio not installed; preview TIFF will not be saved.")
    imageio = None


def parse_mtl(filepath):
    """Return the list of material names defined in a .mtl file."""
    materials = []
    if not os.path.isfile(filepath):
        print(f"Warning: MTL file not found: {filepath}")
        return materials
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('newmtl '):
                materials.append(line.split(None, 1)[1].strip())
    return materials

def parse_mtllib(obj_filepath):
    """Return the list of MTL files referenced by mtllib in the OBJ."""
    mtl_files = []
    obj_dir = os.path.dirname(os.path.abspath(obj_filepath))
    with open(obj_filepath, 'r') as f:
        for line in f:
            if line.startswith('mtllib '):
                # mtllib can list several files on one line
                for name in line.split()[1:]:
                    mtl_files.append(os.path.join(obj_dir, name))
    return mtl_files

def parse_obj(filepath):
    vertices = []
    uvs = []
    normals = []
    faces = []               # list of face vertex tuples
    face_materials = []      # list of material names (or None) for each face
    current_material = None

    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('usemtl '):
                current_material = line.split()[1]
            elif line.startswith('v '):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('vt '):
                parts = line.split()
                uvs.append([float(parts[1]), float(parts[2])])
            elif line.startswith('vn '):
                parts = line.split()
                normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('f '):
                parts = line.split()[1:]
                face_verts = []
                for p in parts:
                    indices = p.split('/')
                    v_idx = int(indices[0]) - 1
                    vt_idx = int(indices[1]) - 1 if len(indices) > 1 and indices[1] != '' else None
                    vn_idx = int(indices[2]) - 1 if len(indices) > 2 and indices[2] != '' else None
                    face_verts.append((v_idx, vt_idx, vn_idx))
                faces.append(face_verts)
                face_materials.append(current_material)

    return vertices, uvs, normals, faces, face_materials


def triangulate_face(face):
    if len(face) == 3:
        return [face]
    triangles = []
    for i in range(1, len(face)-1):
        triangles.append([face[0], face[i], face[i+1]])
    return triangles


def is_point_in_triangle(px, py, tri_uv):
    (u0, v0), (u1, v1), (u2, v2) = tri_uv
    denom = (u1 - u0)*(v2 - v0) - (u2 - u0)*(v1 - v0)
    if abs(denom) < 1e-12:
        return False
    a = ((u1 - u0)*(py - v0) - (v1 - v0)*(px - u0)) / denom
    b = ((px - u0)*(v2 - v0) - (py - v0)*(u2 - u0)) / denom
    c = 1.0 - a - b
    return (a >= 0) and (b >= 0) and (c >= 0)


def generate_texture_data(vertices, uvs, normals, faces, face_materials,
                          material_to_id, default_id):
    tex_data = np.zeros((TEX_HEIGHT, TEX_WIDTH, DIM), dtype=np.float32)
    painted  = np.zeros((TEX_HEIGHT, TEX_WIDTH), dtype=bool)

    # 3x3 sub-sample offsets (in pixels), used to close sub-pixel triangles.
    sub_offsets = (-1.0 / 3.0, 0.0, 1.0 / 3.0)

    for face, mat_name in zip(faces, face_materials):
        # Determine material ID
        if mat_name is not None and mat_name in material_to_id:
            mat_id = material_to_id[mat_name]
        else:
            mat_id = default_id

        # (comp0, comp1, material_id)
        vec = np.array([0.5, 0.0, float(mat_id)], dtype=np.float32)

        triangles = triangulate_face(face)
        for tri in triangles:
            tri_uv = []
            for v_idx, vt_idx, vn_idx in tri:
                if vt_idx is None:
                    continue
                tri_uv.append(tuple(uvs[vt_idx]))
            if len(tri_uv) != 3:
                continue

            u_min = min(tri_uv[0][0], tri_uv[1][0], tri_uv[2][0])
            u_max = max(tri_uv[0][0], tri_uv[1][0], tri_uv[2][0])
            v_min = min(tri_uv[0][1], tri_uv[1][1], tri_uv[2][1])
            v_max = max(tri_uv[0][1], tri_uv[1][1], tri_uv[2][1])

            x_min = int(np.clip(u_min * TEX_WIDTH,  0, TEX_WIDTH  - 1))
            x_max = int(np.clip(u_max * TEX_WIDTH,  0, TEX_WIDTH  - 1))
            y_min = int(np.clip(v_min * TEX_HEIGHT, 0, TEX_HEIGHT - 1))
            y_max = int(np.clip(v_max * TEX_HEIGHT, 0, TEX_HEIGHT - 1))

            for y in range(y_min, y_max + 1):
                for x in range(x_min, x_max + 1):
                    u_c = (x + 0.5) / TEX_WIDTH
                    v_c = (y + 0.5) / TEX_HEIGHT
                    hit = False
                    for dv in sub_offsets:
                        for du in sub_offsets:
                            u = u_c + du / TEX_WIDTH
                            v = v_c + dv / TEX_HEIGHT
                            if is_point_in_triangle(u, v, tri_uv):
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        tex_data[y, x] = vec
                        painted[y, x] = True

    # ---- Fill unpainted pixels from nearest painted neighbour ----
    # Iterative dilation: each pass grows the painted region by 1 pixel.
    # 8 passes is more than enough for any interior hole in a 256x256 texture.
    # Uses explicit slicing (not np.roll) so we don't wrap around the edges.
    for _ in range(8):
        if painted.all():
            break
        grew = False

        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            # Source (neighbour) and destination slices, no wrap-around
            if dy == -1:
                src_y, dst_y = slice(0, -1), slice(1, None)
            elif dy == 1:
                src_y, dst_y = slice(1, None), slice(0, -1)
            else:
                src_y, dst_y = slice(None), slice(None)

            if dx == -1:
                src_x, dst_x = slice(0, -1), slice(1, None)
            elif dx == 1:
                src_x, dst_x = slice(1, None), slice(0, -1)
            else:
                src_x, dst_x = slice(None), slice(None)

            src_painted   = painted[src_y, src_x]
            dst_unpainted = ~painted[dst_y, dst_x]
            mask = src_painted & dst_unpainted

            if not mask.any():
                continue

            # Basic slicing returns views, so the assignment propagates back.
            dst_data = tex_data[dst_y, dst_x]
            src_data = tex_data[src_y, src_x]
            dst_data[mask] = src_data[mask]

            painted[dst_y, dst_x] |= mask
            grew = True

        if not grew:
            break

    return tex_data

def load_material_mapping(path):
    """Load a JSON file mapping material name -> integer index."""
    with open(path, 'r') as f:
        raw = json.load(f)
    # Validate: all values must be ints
    mapping = {}
    for name, idx in raw.items():
        if not isinstance(idx, int):
            raise ValueError(f"Mapping value for '{name}' is not an integer: {idx}")
        mapping[name] = idx
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Generate extra textures from an OBJ.")
    parser.add_argument("obj_file", help="Path to the .obj file")
    parser.add_argument("--mapping", "-m", default=None,
                        help="Optional JSON file mapping material name -> integer index")
    parser.add_argument("--default-id", "-d", type=int, default=None,
                        help="Fallback ID for materials not in the mapping.")
    args = parser.parse_args()

    obj_file = args.obj_file
    if not os.path.isfile(obj_file):
        print(f"Error: File {obj_file} not found.")
        sys.exit(1)

    base_name = os.path.splitext(os.path.basename(obj_file))[0]

    # Faces and their usemtl values are still needed to assign the texture
    vertices, uvs, normals, faces, face_materials = parse_obj(obj_file)

    # Material universe = names declared in the linked MTL file(s)
    mtl_files = parse_mtllib(obj_file)
    mtl_materials = set()
    for mtl in mtl_files:
        mtl_materials.update(parse_mtl(mtl))

    if not mtl_files:
        print("Error: no mtllib declared in the OBJ. Cannot determine materials.")
        sys.exit(1)

    unique_materials = mtl_materials

    # Sanity check: any usemtl name not present in the MTL
    obj_used = set(m for m in face_materials if m is not None)
    undeclared = obj_used - mtl_materials
    if undeclared:
        print(f"Note: {len(undeclared)} usemtl name(s) in the OBJ are not declared "
              f"in the MTL; those faces will use the default ID:")
        for name in sorted(undeclared):
            print(f"  {name}")

    # ---- Build material_to_id -------------------------------------------
    if args.mapping is not None:
        material_to_id = load_material_mapping(args.mapping)

        # Warn if any MTL-declared material is missing from the mapping
        missing = unique_materials - material_to_id.keys()
        if missing:
            print(f"Warning: the following MTL-declared materials are not in the "
                  f"mapping and will use the default ID:")
            for name in sorted(missing):
                print(f"  {name}")

        if args.default_id is not None:
            default_id = args.default_id
        else:
            default_id = max(material_to_id.values()) + 1 if material_to_id else 0
    else:
        # Assign IDs in sorted order of MTL-declared names
        material_to_id = {name: idx for idx, name in enumerate(sorted(unique_materials))}
        default_id = (args.default_id if args.default_id is not None
                      else len(unique_materials))
    # ---------------------------------------------------------------------

    print(f"Found {len(unique_materials)} materials declared in the MTL.")
    for name in sorted(unique_materials):
        if name in material_to_id:
            print(f"  {name} -> {material_to_id[name]}")
        else:
            print(f"  {name} -> {default_id} (default)")

    # Faces referencing a material not in material_to_id fall through to default_id
    # inside generate_texture_data (it does `mat_name in material_to_id`).

    tex_data = generate_texture_data(vertices, uvs, normals, faces, face_materials,
                                     material_to_id, default_id)
    print(f"Texture shape: {tex_data.shape}")
    print(f"Texture min: {tex_data.min()}, max: {tex_data.max()}, mean: {tex_data.mean()}")

    output_bin = base_name + '.bin'
    with open(output_bin, 'wb') as f:
        header = np.array([TEX_WIDTH, TEX_HEIGHT, DIM], dtype=np.int32)
        header.tofile(f)
        tex_data.tofile(f)
    print(f"Saved binary: {output_bin}")

    if DIM >= 3 and imageio is not None:
        preview = np.clip(tex_data[:, :, :3], 0, 1)
        output_preview = base_name + '.tif'
        imageio.imwrite(output_preview, preview)
        print(f"Saved preview TIFF: {output_preview}")


if __name__ == '__main__':
    main()
