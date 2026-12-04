import bpy
import bmesh
import math
import os
import random
import numpy as np
from mathutils import Vector, Matrix


def generate_grass_textures(tex_dir, fbm_2d, height_to_normal, save_np_image, _write_png_rgba, _load_packed_image):
    os.makedirs(tex_dir, exist_ok=True)
    S = 512

    # 1. Botanical Wild Meadow Grass Clump (512x512 RGBA + Roughness + Normal)
    rgba = np.zeros((S, S, 4), dtype=np.float32)
    h_map = np.zeros((S, S), dtype=np.float32)
    r_map = np.full((S, S), 0.42, dtype=np.float32)

    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rng = random.Random(809)

    for b_idx in range(36):
        root_x = rng.uniform(55, S - 55)
        blade_h = rng.uniform(240, 470)
        base_w = rng.uniform(11.0, 20.0)
        lean = rng.uniform(-110.0, 110.0)
        curve = rng.uniform(-45.0, 45.0)
        hue_shift = rng.uniform(0.84, 1.18)

        # Sample blade centerline from bottom (y=0 in bottom-up PNG coords -> y_idx=0)
        # Note: _write_png_rgba flips vertically, so row 0 in numpy is bottom (v=0)!
        steps = 40
        for s_i in range(steps):
            t0 = s_i / steps
            t1 = (s_i + 1) / steps
            tm = 0.5 * (t0 + t1)

            cy0 = t0 * blade_h
            cy1 = t1 * blade_h
            cx0 = root_x + lean * (t0 ** 1.35) + curve * math.sin(t0 * math.pi)
            cx1 = root_x + lean * (t1 ** 1.35) + curve * math.sin(t1 * math.pi)

            w_here = base_w * max(0.06, 1.0 - (tm ** 1.15))
            pad = int(w_here + 4)
            xmin = max(0, int(min(cx0, cx1) - pad))
            xmax = min(S, int(max(cx0, cx1) + pad))
            ymin = max(0, int(min(cy0, cy1) - pad))
            ymax = min(S, int(max(cy0, cy1) + pad))
            if xmax <= xmin or ymax <= ymin:
                continue

            px = xx[ymin:ymax, xmin:xmax]
            py = yy[ymin:ymax, xmin:xmax]
            vx, vy = cx1 - cx0, cy1 - cy0
            len2 = vx * vx + vy * vy + 1e-6
            proj = np.clip(((px - cx0) * vx + (py - cy0) * vy) / len2, 0.0, 1.0)
            dx = px - (cx0 + proj * vx)
            dy = py - (cy0 + proj * vy)
            dist = np.sqrt(dx * dx + dy * dy)
            mask = dist <= w_here
            if not np.any(mask):
                continue

            # Midrib ridge & color gradient (dark root -> rich emerald mid -> warm dewy tip)
            ridge = 1.0 - np.clip(dist / (w_here + 1e-4), 0.0, 1.0) ** 2
            c_root = np.array([0.045, 0.095, 0.035], dtype=np.float32)
            c_mid = np.array([0.115, 0.235, 0.082], dtype=np.float32) * hue_shift
            c_tip = np.array([0.235, 0.330, 0.125], dtype=np.float32) * hue_shift
            if tm < 0.45:
                f = tm / 0.45
                col = c_root * (1.0 - f) + c_mid * f
            else:
                f = (tm - 0.45) / 0.55
                col = c_mid * (1.0 - f) + c_tip * f
            col = col * (0.85 + 0.26 * ridge[..., None])

            sub = rgba[ymin:ymax, xmin:xmax]
            sub[mask, :3] = col[mask]
            sub[mask, 3] = 1.0
            h_map[ymin:ymax, xmin:xmax][mask] = 0.25 + ridge[mask] * 0.75
            r_map[ymin:ymax, xmin:xmax][mask] = 0.26 + (1.0 - tm) * 0.18

    clump_alb_path = os.path.join(tex_dir, "grass_clump_albedo.png")
    _write_png_rgba(clump_alb_path, rgba)
    img_clump_alb = _load_packed_image("grass_clump_albedo", clump_alb_path, "sRGB")

    tex_clump = {
        "albedo": img_clump_alb,
        "roughness": save_np_image("grass_clump_roughness", r_map, "Non-Color"),
        "normal": save_np_image("grass_clump_normal", height_to_normal(h_map, 3.2), "Non-Color"),
    }

    # 2. Dark Mossy Meadow Turf & Soil Ground Texture (512x512)
    soil_n = fbm_2d(S, octaves=4, base_scale=48, seed=823)
    turf_n = fbm_2d(S, octaves=4, base_scale=14, seed=839)
    g_h = np.clip(soil_n * 0.55 + turf_n * 0.45, 0.0, 1.0)
    c_soil = np.array([0.045, 0.042, 0.032], dtype=np.float32)
    c_moss = np.array([0.068, 0.115, 0.048], dtype=np.float32)
    g_alb = c_soil * (1.0 - g_h[..., None]) + c_moss * g_h[..., None]
    g_rough = np.clip(0.76 + (1.0 - g_h) * 0.18, 0.65, 0.96)
    tex_ground = {
        "albedo": save_np_image("meadow_soil_grass_albedo", g_alb, "sRGB"),
        "roughness": save_np_image("meadow_soil_grass_roughness", g_rough, "Non-Color"),
        "normal": save_np_image("meadow_soil_grass_normal", height_to_normal(g_h, 3.8), "Non-Color"),
    }

    return {"clump": tex_clump, "ground": tex_ground}


def create_grass_materials(grass_tex, make_textured_material):
    mat_ground = make_textured_material("Mat_Meadow_Ground", grass_tex["ground"], normal_strength=0.85)

    mat_tuft = bpy.data.materials.get("Mat_Grass_Tuft") or bpy.data.materials.new("Mat_Grass_Tuft")
    mat_tuft.use_nodes = True
    mat_tuft.use_backface_culling = False
    nt = mat_tuft.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Coat Weight"].default_value = 0.22
    bsdf.inputs["Coat Roughness"].default_value = 0.22
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_alb = nodes.new("ShaderNodeTexImage")
    t_alb.image = grass_tex["clump"]["albedo"]
    links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(t_alb.outputs["Alpha"], bsdf.inputs["Alpha"])

    t_rgh = nodes.new("ShaderNodeTexImage")
    t_rgh.image = grass_tex["clump"]["roughness"]
    links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nodes.new("ShaderNodeTexImage")
    t_nrm.image = grass_tex["clump"]["normal"]
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.72
    links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return {"tuft": mat_tuft, "ground": mat_ground}


def build_grass_template(ext_parent, grass_mats):
    """Builds a 3-plane star rosette grass tuft anchored at Z=0 for GPU InstancedMesh in Three.js."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    width = 0.72
    height = 0.58
    for k in range(3):
        ang = k * (math.pi / 3.0)
        rot = Matrix.Rotation(ang, 4, 'Z')
        grid = []
        for iz in range(3):
            v = iz / 2.0
            z_loc = v * height
            # Gentle outward bow at top
            y_bow = 0.08 * (v ** 1.6)
            row = []
            for ix in range(3):
                u = ix / 2.0
                x_loc = (u - 0.5) * width
                co = rot @ Vector((x_loc, y_bow, z_loc))
                row.append((bm.verts.new(co), u, v))
            grid.append(row)

        for iz in range(2):
            for ix in range(2):
                v00, u00, vv00 = grid[iz][ix]
                v10, u10, vv10 = grid[iz][ix + 1]
                v11, u11, vv11 = grid[iz + 1][ix + 1]
                v01, u01, vv01 = grid[iz + 1][ix]
                face = bm.faces.new((v00, v10, v11, v01))
                face.smooth = True
                face.loops[0][uv_layer].uv = (u00, vv00)
                face.loops[1][uv_layer].uv = (u10, vv10)
                face.loops[2][uv_layer].uv = (u11, vv11)
                face.loops[3][uv_layer].uv = (u01, vv01)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Mesh_Grass_Tuft")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(grass_mats["tuft"])

    obj = bpy.data.objects.new("Grass_Tuft_Template", mesh)
    obj.location = (0.0, 9.5, -0.98)
    bpy.context.collection.objects.link(obj)
    obj.parent = ext_parent
    return obj
