import bpy
import bmesh
import math
import os
import sys
import struct
import zlib
import numpy as np
from mathutils import Vector, Matrix, Euler

PROJECT_ROOT = "/Users/kent/Projects/creative-apps/typewriter"
if os.path.join(PROJECT_ROOT, "blender") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "blender"))

from build_trees import generate_tree_textures, create_tree_materials, build_realistic_trees, _write_png_rgba, _load_packed_image
from build_houses import generate_house_textures, create_house_materials, build_realistic_houses
from build_streetlamps import generate_streetlamp_textures, create_streetlamp_materials, build_realistic_streetlamps
from build_grass import generate_grass_textures, create_grass_materials, build_grass_template
from build_plants import generate_plant_textures, create_plant_materials, build_sill_plants
from build_cup_candle import generate_cup_candle_textures, create_cup_candle_materials, build_realistic_mug, build_realistic_candle
TYPEWRITER_BLEND = os.path.join(PROJECT_ROOT, "blender", "typewriter.blend")
COTTAGE_BLEND = os.path.join(PROJECT_ROOT, "blender", "cottage_scene.blend")
COTTAGE_GLB = os.path.join(PROJECT_ROOT, "public", "models", "cottage_scene.glb")
TEX_DIR = os.path.join(PROJECT_ROOT, "blender", "textures")


# ---------------------------------------------------------------------------
# Photorealistic Procedural PBR Texture Generation (1024 hero / 512 props)
# ---------------------------------------------------------------------------
def _smooth_noise_2d(h, w, scale_x, scale_y, seed=0):
    rng = np.random.default_rng(seed)
    gh = max(2, int(round(h / scale_y)))
    gw = max(2, int(round(w / scale_x)))
    grid = rng.random((gh, gw), dtype=np.float32)

    ys = (np.arange(h, dtype=np.float32) / h) * gh
    xs = (np.arange(w, dtype=np.float32) / w) * gw
    y0 = np.floor(ys).astype(np.int32) % gh
    x0 = np.floor(xs).astype(np.int32) % gw
    y1 = (y0 + 1) % gh
    x1 = (x0 + 1) % gw
    fy = (ys - np.floor(ys))[:, None]
    fx = (xs - np.floor(xs))[None, :]
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)

    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    top = v00 * (1.0 - fx) + v10 * fx
    bot = v01 * (1.0 - fx) + v11 * fx
    return top * (1.0 - fy) + bot * fy


def fbm_2d(size=512, octaves=5, base_scale=96, seed=1, stretch_x=1.0, stretch_y=1.0):
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for i in range(octaves):
        sx = max(2.0, (base_scale / (2.0 ** i)) * stretch_x)
        sy = max(2.0, (base_scale / (2.0 ** i)) * stretch_y)
        acc += amp * _smooth_noise_2d(size, size, sx, sy, seed + i * 41)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def height_to_normal(height, strength=3.0):
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -dx
    ny = dy
    nz = np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    r = (nx / length) * 0.5 + 0.5
    g = (ny / length) * 0.5 + 0.5
    b = (nz / length) * 0.5 + 0.5
    return np.stack([r, g, b], axis=-1)


def _write_png_rgb(path, rgb_float):
    h, w, _ = rgb_float.shape
    u8 = np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8)
    u8 = np.flipud(u8)
    raw_rows = b"".join(b"\x00" + u8[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png_bytes)


def save_np_image(name, arr, colorspace="sRGB"):
    os.makedirs(TEX_DIR, exist_ok=True)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    else:
        rgb = arr[:, :, :3]

    out_path = os.path.join(TEX_DIR, f"{name}.png")
    _write_png_rgb(out_path, rgb)

    img = bpy.data.images.get(name)
    if img is not None:
        bpy.data.images.remove(img)
    img = bpy.data.images.load(out_path)
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def generate_all_textures():
    textures = {}

    # 1. Oak Wood (1024x1024): domain-warped grain, elliptical knots, fine pores, plank variation
    S_HERO = 1024
    y_g, x_g = np.mgrid[0:S_HERO, 0:S_HERO].astype(np.float32) / S_HERO

    warp = fbm_2d(S_HERO, octaves=5, base_scale=180, seed=11, stretch_x=2.8, stretch_y=0.55)
    pores = fbm_2d(S_HERO, octaves=4, base_scale=22, seed=29, stretch_x=4.5, stretch_y=0.14)
    plank_idx = np.floor(x_g * 4.0)
    plank_shift = (plank_idx * 0.37) % 1.0

    # Elliptical wood knots deflecting the grain
    knot_field = np.zeros_like(x_g)
    for kx, ky, kr in ((0.13, 0.28, 0.055), (0.64, 0.72, 0.048), (0.87, 0.36, 0.052)):
        dx = (x_g - kx) * 1.9
        dy = (y_g - ky) * 0.65
        d = np.sqrt(dx * dx + dy * dy) + 1e-4
        knot_field += np.exp(-(d / kr) ** 2) * 1.4

    rings = 0.5 + 0.5 * np.sin((x_g * 24.0 + warp * 5.2 + plank_shift * 3.1 + knot_field * 2.2) * math.pi * 2.0)
    rings = np.power(rings, 0.75)
    pore_pits = np.clip((pores - 0.62) * 3.2, 0.0, 1.0)
    wood_h = np.clip(rings * 0.58 + pores * 0.42 - pore_pits * 0.25, 0.0, 1.0)

    # Plank groove seams & subtle per-plank tone shift
    seam_dist = np.abs((x_g * 4.0) % 1.0 - 0.5)
    plank_seam = np.exp(-((0.5 - seam_dist) ** 2) * 4200.0)
    wood_h = np.clip(wood_h - plank_seam * 0.65, 0.0, 1.0)
    plank_tone = 0.90 + 0.18 * np.sin(plank_idx * 2.3 + 0.7)

    c_dark = np.array([0.085, 0.046, 0.024], dtype=np.float32)
    c_mid = np.array([0.23, 0.132, 0.068], dtype=np.float32)
    c_hi = np.array([0.36, 0.22, 0.118], dtype=np.float32)
    t_w = wood_h[..., None]
    wood_alb = (c_dark * (1.0 - t_w) + c_mid * t_w) * plank_tone[..., None]
    wood_alb += c_hi * (np.clip(rings - 0.55, 0.0, 1.0)[..., None] * 0.35)
    wood_alb *= (1.0 - pore_pits[..., None] * 0.42) * (1.0 - plank_seam[..., None] * 0.72)
    wood_alb *= (1.0 - np.clip(knot_field * 0.32, 0.0, 0.45)[..., None])
    wood_rough = np.clip(0.32 + (1.0 - wood_h) * 0.36 + pore_pits * 0.22 + plank_seam * 0.25, 0.24, 0.94)

    textures["oak_wood"] = {
        "albedo": save_np_image("oak_wood_albedo", wood_alb, "sRGB"),
        "roughness": save_np_image("oak_wood_roughness", wood_rough, "Non-Color"),
        "normal": save_np_image("oak_wood_normal", height_to_normal(wood_h, 3.8), "Non-Color"),
    }

    # 2. Antique Lime Plaster Wall (1024x1024): trowel arcs, mottling, aggregate sand, hairline cracks
    p_broad = fbm_2d(S_HERO, octaves=5, base_scale=180, seed=41)
    p_trowel = fbm_2d(S_HERO, octaves=4, base_scale=64, seed=53, stretch_x=1.8, stretch_y=0.7)
    p_sand = fbm_2d(S_HERO, octaves=3, base_scale=10, seed=67)
    crack_n = fbm_2d(S_HERO, octaves=4, base_scale=140, seed=79)
    cracks = np.exp(-((np.abs(crack_n - 0.50)) * 95.0) ** 2) * (p_broad > 0.46)
    plaster_h = np.clip(p_broad * 0.50 + p_trowel * 0.32 + p_sand * 0.18 - cracks * 0.28, 0.0, 1.0)

    p_lo = np.array([0.36, 0.30, 0.21], dtype=np.float32)
    p_hi = np.array([0.65, 0.57, 0.44], dtype=np.float32)
    plaster_alb = p_lo * (1.0 - plaster_h[..., None]) + p_hi * plaster_h[..., None]
    plaster_alb *= (1.0 - cracks[..., None] * 0.35)
    plaster_rough = np.clip(0.74 + (1.0 - plaster_h) * 0.20 + cracks * 0.12, 0.65, 0.98)

    textures["plaster_wall"] = {
        "albedo": save_np_image("plaster_wall_albedo", plaster_alb, "sRGB"),
        "roughness": save_np_image("plaster_wall_roughness", plaster_rough, "Non-Color"),
        "normal": save_np_image("plaster_wall_normal", height_to_normal(plaster_h, 3.2), "Non-Color"),
    }

    # 3. Hand-Dressed Medieval Stone (1024x1024): irregular ashlar blocks, chipped edges, moss crevices
    stone_coarse = fbm_2d(S_HERO, octaves=5, base_scale=96, seed=71)
    stone_pitting = fbm_2d(S_HERO, octaves=4, base_scale=14, seed=83)
    rows = 4.0
    cols = 2.0
    row_id = np.floor(y_g * rows)
    jitter_u = (stone_coarse - 0.5) * 0.025
    jitter_v = (stone_coarse - 0.5) * 0.020
    u_shift = (x_g * cols + 0.5 * (row_id % 2) + jitter_u) % 1.0
    v_shift = (y_g * rows + jitter_v) % 1.0
    edge_dist = np.minimum(np.minimum(u_shift, 1.0 - u_shift) * 2.0, np.minimum(v_shift, 1.0 - v_shift))
    mortar_mask = np.clip(edge_dist / 0.052, 0.0, 1.0)
    block_id = np.floor((x_g * cols + 0.5 * (row_id % 2)) % cols) + row_id * 3.0
    block_tint = 0.86 + 0.24 * np.sin(block_id * 1.9 + 0.4)

    pits = np.clip((stone_pitting - 0.65) * 3.0, 0.0, 1.0)
    stone_h = np.clip(mortar_mask * (0.55 + 0.45 * stone_coarse - pits * 0.22), 0.0, 1.0)

    s_mortar = np.array([0.13, 0.125, 0.115], dtype=np.float32)
    s_a = np.array([0.28, 0.26, 0.23], dtype=np.float32)
    s_b = np.array([0.42, 0.39, 0.34], dtype=np.float32)
    block_col = (s_a * (1.0 - stone_coarse[..., None]) + s_b * stone_coarse[..., None]) * block_tint[..., None]
    moss = np.clip((1.0 - mortar_mask) * stone_coarse * 1.3, 0.0, 1.0)[..., None] * np.array([0.07, 0.15, 0.05], dtype=np.float32)
    stone_alb = s_mortar * (1.0 - mortar_mask[..., None]) + block_col * mortar_mask[..., None] + moss
    stone_alb *= (1.0 - pits[..., None] * 0.30)
    stone_rough = np.clip(0.68 + (1.0 - stone_h) * 0.26 + pits * 0.12, 0.56, 0.98)

    textures["medieval_stone"] = {
        "albedo": save_np_image("medieval_stone_albedo", stone_alb, "sRGB"),
        "roughness": save_np_image("medieval_stone_roughness", stone_rough, "Non-Color"),
        "normal": save_np_image("medieval_stone_normal", height_to_normal(stone_h, 5.2), "Non-Color"),
    }

    # 4-6. Prop Textures (512x512)
    S_PROP = 512
    leath_coarse = fbm_2d(S_PROP, octaves=4, base_scale=44, seed=91)
    leath_pebble = fbm_2d(S_PROP, octaves=4, base_scale=9, seed=103)
    leath_h = leath_coarse * 0.35 + leath_pebble * 0.65
    l_lo = np.array([0.075, 0.036, 0.020], dtype=np.float32)
    l_hi = np.array([0.165, 0.078, 0.044], dtype=np.float32)
    leath_alb = l_lo * (1.0 - leath_h[..., None]) + l_hi * leath_h[..., None]
    leath_rough = np.clip(0.38 + (1.0 - leath_h) * 0.28, 0.28, 0.78)
    textures["leather_desk"] = {
        "albedo": save_np_image("leather_desk_albedo", leath_alb, "sRGB"),
        "roughness": save_np_image("leather_desk_roughness", leath_rough, "Non-Color"),
        "normal": save_np_image("leather_desk_normal", height_to_normal(leath_h, 2.8), "Non-Color"),
    }

    iron_n = fbm_2d(S_PROP, octaves=4, base_scale=24, seed=121)
    i_lo = np.array([0.05, 0.052, 0.056], dtype=np.float32)
    i_hi = np.array([0.14, 0.145, 0.155], dtype=np.float32)
    iron_alb = i_lo * (1.0 - iron_n[..., None]) + i_hi * iron_n[..., None]
    iron_rough = np.clip(0.28 + (1.0 - iron_n) * 0.34, 0.22, 0.70)
    textures["wrought_iron"] = {
        "albedo": save_np_image("wrought_iron_albedo", iron_alb, "sRGB"),
        "roughness": save_np_image("wrought_iron_roughness", iron_rough, "Non-Color"),
        "normal": save_np_image("wrought_iron_normal", height_to_normal(iron_n, 3.2), "Non-Color"),
    }

    parch_n = fbm_2d(S_PROP, octaves=4, base_scale=64, seed=149)
    foxing = np.clip((fbm_2d(S_PROP, octaves=3, base_scale=32, seed=161) - 0.68) * 3.0, 0.0, 1.0)
    pa_lo = np.array([0.62, 0.52, 0.35], dtype=np.float32)
    pa_hi = np.array([0.85, 0.76, 0.58], dtype=np.float32)
    parch_alb = pa_lo * (1.0 - parch_n[..., None]) + pa_hi * parch_n[..., None]
    parch_alb *= (1.0 - foxing[..., None] * 0.24)
    parch_rough = np.clip(0.76 + (1.0 - parch_n) * 0.16, 0.68, 0.96)
    textures["parchment_aged"] = {
        "albedo": save_np_image("parchment_aged_albedo", parch_alb, "sRGB"),
        "roughness": save_np_image("parchment_aged_roughness", parch_rough, "Non-Color"),
        "normal": save_np_image("parchment_aged_normal", height_to_normal(parch_n, 1.5), "Non-Color"),
    }

    return textures


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_textured_material(name, tex_set, metallic=0.0, normal_strength=0.75, coat=0.0, tint=None):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_alb = nodes.new("ShaderNodeTexImage")
    t_alb.image = tex_set["albedo"]
    if tint is not None:
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs["Factor"].default_value = 0.85
        mix.inputs[7].default_value = (*tint, 1.0)
        links.new(t_alb.outputs["Color"], mix.inputs[6])
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nodes.new("ShaderNodeTexImage")
    t_rgh.image = tex_set["roughness"]
    links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nodes.new("ShaderNodeTexImage")
    t_nrm.image = tex_set["normal"]
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = normal_strength
    links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_solid_material(name, base_color, metallic=0.0, roughness=0.5, coat=0.0, emission=None, emission_strength=0.0, alpha=1.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Alpha"].default_value = alpha
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def create_cottage_materials(textures):
    return {
        "oak": make_textured_material("Mat_Cottage_Oak", textures["oak_wood"], normal_strength=0.82, coat=0.14),
        "plaster": make_textured_material("Mat_Cottage_Plaster", textures["plaster_wall"], normal_strength=0.72),
        "stone": make_textured_material("Mat_Cottage_Stone", textures["medieval_stone"], normal_strength=0.92),
        "leather": make_textured_material("Mat_Desk_Leather", textures["leather_desk"], normal_strength=0.68, coat=0.14),
        "iron": make_textured_material("Mat_Wrought_Iron", textures["wrought_iron"], metallic=0.88, normal_strength=0.75),
        "parchment": make_textured_material("Mat_Parchment_Aged", textures["parchment_aged"], normal_strength=0.40),
        "book_crimson": make_textured_material("Mat_Book_Crimson", textures["leather_desk"], normal_strength=0.60, tint=(0.48, 0.08, 0.07)),
        "book_forest": make_textured_material("Mat_Book_Forest", textures["leather_desk"], normal_strength=0.60, tint=(0.09, 0.28, 0.14)),
        "book_navy": make_textured_material("Mat_Book_Navy", textures["leather_desk"], normal_strength=0.60, tint=(0.09, 0.16, 0.34)),
        "brass": make_solid_material("Mat_Brass_Antique", (0.74, 0.55, 0.22), metallic=0.92, roughness=0.26),
        "wax_seal": make_solid_material("Mat_Wax_Seal", (0.50, 0.07, 0.06), roughness=0.30, coat=0.35),
        "feather": make_solid_material("Mat_Quill_Feather", (0.90, 0.87, 0.80), roughness=0.62),
        "foliage": make_solid_material("Mat_Foliage_Dark", (0.07, 0.14, 0.09), roughness=0.72),
        "terracotta": make_solid_material("Mat_Terracotta", (0.48, 0.23, 0.14), roughness=0.72),
        "window_glass": make_solid_material("Mat_Window_Glass", (0.28, 0.38, 0.52), roughness=0.06, alpha=0.14),
        "distant_cottage": make_solid_material("Mat_Distant_Cottage", (0.06, 0.065, 0.08), roughness=0.85),
        "distant_glow": make_solid_material("Mat_Distant_Glow", (1.0, 0.68, 0.24), roughness=0.2, emission=(1.0, 0.66, 0.22), emission_strength=4.5),
        "night_ground": make_solid_material("Mat_Night_Ground", (0.04, 0.05, 0.045), roughness=0.92),
    }


# ---------------------------------------------------------------------------
# Geometry & UV Helpers
# ---------------------------------------------------------------------------
def set_smooth(mesh):
    for p in mesh.polygons:
        p.use_smooth = True


def apply_box_uvs(bm, scale=0.45):
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x * scale, co.y * scale)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y * scale, co.z * scale)
            else:
                loop[uv_layer].uv = (co.x * scale, co.z * scale)


def add_beveled_box(bm, center, size, bevel=0.02, segments=2):
    sx, sy, sz = size
    cx, cy, cz = center
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    if bevel > 0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=segments, affect='EDGES', clamp_overlap=True)
    return verts


def make_empty(name, location=(0, 0, 0), rotation=(0, 0, 0), parent=None):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = 'PLAIN_AXES'
    obj.empty_display_size = 0.1
    obj.location = location
    obj.rotation_euler = rotation
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def make_mesh_obj(name, bm, parent=None, material=None, location=(0, 0, 0), rotation=(0, 0, 0), uv_scale=0.45, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if uv_scale is not None:
        apply_box_uvs(bm, scale=uv_scale)
    mesh = bpy.data.meshes.new(f"Mesh_{name}")
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        obj.data.materials.append(material)
    return obj


# ---------------------------------------------------------------------------
# 1. Writing Desk
# ---------------------------------------------------------------------------
def build_desk(root, mats):
    desk_group = make_empty("Desk_Group", parent=root)

    bm_top = bmesh.new()
    plank_depth = 5.80 / 4.0
    for i in range(4):
        py = -2.55 + plank_depth * (i + 0.5)
        add_beveled_box(bm_top, (0.0, py, -0.18), (11.4, plank_depth - 0.02, 0.36), bevel=0.025, segments=2)
    add_beveled_box(bm_top, (0.0, -2.20, -0.60), (10.4, 0.24, 0.48), bevel=0.018, segments=1)
    add_beveled_box(bm_top, (0.0, 2.85, -0.60), (10.4, 0.24, 0.48), bevel=0.018, segments=1)
    for sx in (-4.9, 4.9):
        add_beveled_box(bm_top, (sx, 0.32, -0.60), (0.24, 5.0, 0.48), bevel=0.018, segments=1)
        for sy in (-2.15, 2.80):
            add_beveled_box(bm_top, (sx, sy, -2.25), (0.44, 0.44, 3.90), bevel=0.025, segments=1)
    make_mesh_obj("Desk_Oak", bm_top, parent=desk_group, material=mats["oak"], uv_scale=0.28, smooth=False)

    bm_pad = bmesh.new()
    add_beveled_box(bm_pad, (0.0, -0.18, 0.002), (4.60, 3.10, 0.012), bevel=0.004, segments=2)
    make_mesh_obj("Desk_Blotter", bm_pad, parent=desk_group, material=mats["leather"], uv_scale=0.65, smooth=False)


# ---------------------------------------------------------------------------
# 2. Medieval Cottage Walls, Timbering, Stone Arch & Wide Arched Window
# ---------------------------------------------------------------------------
def build_cottage_walls(root, mats):
    walls = make_empty("Cottage_Wall_Group", parent=root)

    # Wider arched window: X ∈ [-3.05, +3.05], sill Z = 0.48, spring Z = 2.70, arch_rz = 1.60 -> apex Z = 4.30
    win_half_w = 3.05
    sill_z = 0.48
    spring_z = 2.70
    arch_rz = 1.60
    wall_y_front = 3.30
    wall_y_back = 4.45
    wall_thick = wall_y_back - wall_y_front
    wall_yc = 0.5 * (wall_y_front + wall_y_back)

    bm_plaster = bmesh.new()
    add_beveled_box(bm_plaster, (-4.825, wall_yc, 1.25), (3.55, wall_thick, 10.90), bevel=0.02, segments=1)
    add_beveled_box(bm_plaster, (4.825, wall_yc, 1.25), (3.55, wall_thick, 10.90), bevel=0.02, segments=1)
    add_beveled_box(bm_plaster, (0.0, wall_yc, -1.86), (6.10, wall_thick, 4.68), bevel=0.02, segments=1)

    arch_segs = 18
    top_z = 6.70
    for i in range(arch_segs):
        a0 = math.pi * (i / arch_segs)
        a1 = math.pi * ((i + 1) / arch_segs)
        x0 = -win_half_w * math.cos(a0)
        z0 = spring_z + arch_rz * math.sin(a0)
        x1 = -win_half_w * math.cos(a1)
        z1 = spring_z + arch_rz * math.sin(a1)
        f0 = bm_plaster.verts.new((x0, wall_y_front, z0))
        f1 = bm_plaster.verts.new((x1, wall_y_front, z1))
        f2 = bm_plaster.verts.new((x1, wall_y_front, top_z))
        f3 = bm_plaster.verts.new((x0, wall_y_front, top_z))
        b0 = bm_plaster.verts.new((x0, wall_y_back, z0))
        b1 = bm_plaster.verts.new((x1, wall_y_back, z1))
        b2 = bm_plaster.verts.new((x1, wall_y_back, top_z))
        b3 = bm_plaster.verts.new((x0, wall_y_back, top_z))
        bm_plaster.faces.new((f0, f1, f2, f3))
        bm_plaster.faces.new((b1, b0, b3, b2))
        bm_plaster.faces.new((f0, b0, b1, f1))
        bm_plaster.faces.new((f3, f2, b2, b3))

    for sx in (-6.6, 6.6):
        add_beveled_box(bm_plaster, (sx, -0.3, 1.25), (0.45, 9.6, 10.90), bevel=0.02, segments=1)
    add_beveled_box(bm_plaster, (0.0, -0.3, 6.75), (13.6, 9.6, 0.40), bevel=0.02, segments=1)
    make_mesh_obj("Cottage_Plaster_Walls", bm_plaster, parent=walls, material=mats["plaster"], uv_scale=0.22, smooth=False)

    # Medieval Stone Arch Voussoirs & Jamb Quoins
    bm_stone = bmesh.new()
    for i in range(arch_segs):
        a = math.pi * ((i + 0.5) / arch_segs)
        cx = -win_half_w * math.cos(a) * 1.042
        cz = spring_z + arch_rz * math.sin(a) * 1.045
        ang = math.atan2(arch_rz * math.cos(a), win_half_w * math.sin(a))
        mat_s = (
            Matrix.Translation((cx, wall_y_front + 0.28, cz))
            @ Matrix.Rotation(-ang, 4, 'Y')
            @ Matrix.Diagonal((0.46, 0.72, 0.48, 1.0))
        )
        ret = bmesh.ops.create_cube(bm_stone, size=1.0, matrix=mat_s)
        edges = list({e for v in ret["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm_stone, geom=edges, offset=0.025, segments=1, affect='EDGES', clamp_overlap=True)

    for sx in (-1, 1):
        for k in range(4):
            qz = sill_z + 0.28 + k * 0.54
            qw = 0.52 if k % 2 == 0 else 0.38
            add_beveled_box(bm_stone, (sx * (win_half_w + qw * 0.42), wall_y_front + 0.25, qz), (qw, 0.75, 0.48), bevel=0.025, segments=1)

    for sx in (-6.38, 6.38):
        add_beveled_box(bm_stone, (sx, -0.3, -1.6), (0.18, 9.2, 5.2), bevel=0.02, segments=1)
    make_mesh_obj("Cottage_Stonework", bm_stone, parent=walls, material=mats["stone"], uv_scale=0.35, smooth=False)

    # Exposed Dark Oak Half-Timbering & Thick Window Sill
    bm_timber = bmesh.new()
    add_beveled_box(bm_timber, (0.0, 3.60, sill_z - 0.04), (6.65, 1.56, 0.20), bevel=0.03, segments=2)
    for tx in (-3.68, 3.68, -6.15, 6.15):
        add_beveled_box(bm_timber, (tx, wall_y_front - 0.08, 1.4), (0.38, 0.32, 10.6), bevel=0.025, segments=1)
    add_beveled_box(bm_timber, (0.0, wall_y_front - 0.10, 5.45), (13.2, 0.36, 0.42), bevel=0.025, segments=1)
    for ry in (-2.5, 0.2, 2.9):
        add_beveled_box(bm_timber, (0.0, ry, 6.38), (13.0, 0.34, 0.44), bevel=0.025, segments=1)
    for sx in (-1, 1):
        mat_br = Matrix.Translation((sx * 4.85, wall_y_front - 0.08, 4.75)) @ Matrix.Rotation(sx * math.radians(42), 4, 'Y')
        ret = bmesh.ops.create_cube(bm_timber, size=1.0, matrix=mat_br @ Matrix.Diagonal((0.26, 0.24, 1.9, 1.0)))
        edges = list({e for v in ret["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm_timber, geom=edges, offset=0.02, segments=1, affect='EDGES', clamp_overlap=True)
    make_mesh_obj("Cottage_Timbering", bm_timber, parent=walls, material=mats["oak"], uv_scale=0.28, smooth=False)

    # Leaded Wrought-Iron Window Mullions (Y = 3.92) - open upper panes for Moon & stars
    bm_mull = bmesh.new()
    wy = 3.92
    for mx in (-2.05, -1.02, 0.0, 1.02, 2.05):
        h_top = spring_z + arch_rz * math.sqrt(max(0.0, 1.0 - (mx / win_half_w) ** 2))
        mh = h_top - sill_z
        add_beveled_box(bm_mull, (mx, wy, sill_z + mh * 0.5), (0.042, 0.055, mh), bevel=0.005, segments=1)
    for mz in (1.32, 2.12, 2.92):
        if mz <= spring_z:
            mw = win_half_w * 2.0
        else:
            mw = win_half_w * 2.0 * math.sqrt(max(0.0, 1.0 - ((mz - spring_z) / arch_rz) ** 2))
        add_beveled_box(bm_mull, (0.0, wy, mz), (mw, 0.055, 0.042), bevel=0.005, segments=1)
    for i in range(arch_segs):
        a0 = math.pi * (i / arch_segs)
        a1 = math.pi * ((i + 1) / arch_segs)
        p0 = Vector((-win_half_w * math.cos(a0), wy, spring_z + arch_rz * math.sin(a0)))
        p1 = Vector((-win_half_w * math.cos(a1), wy, spring_z + arch_rz * math.sin(a1)))
        mid = 0.5 * (p0 + p1)
        seg_len = (p1 - p0).length
        ang = math.atan2(p1.z - p0.z, p1.x - p0.x)
        m_rim = Matrix.Translation(mid) @ Matrix.Rotation(-ang, 4, 'Y') @ Matrix.Diagonal((seg_len + 0.02, 0.075, 0.065, 1.0))
        bmesh.ops.create_cube(bm_mull, size=1.0, matrix=m_rim)
    add_beveled_box(bm_mull, (0.04, wy - 0.06, 2.12), (0.04, 0.10, 0.22), bevel=0.006, segments=1)
    make_mesh_obj("Window_Mullions", bm_mull, parent=walls, material=mats["iron"], uv_scale=0.8, smooth=False)

    # Window Glass (clean arched plane at Y = 3.96 with normalized [0..1] UVs)
    bm_glass = bmesh.new()
    uv_layer = bm_glass.loops.layers.uv.new("UVMap")
    gy = 3.96
    cols_g = 14
    total_h = (spring_z + arch_rz) - sill_z
    for c in range(cols_g):
        x0 = -win_half_w + (2.0 * win_half_w) * (c / cols_g)
        x1 = -win_half_w + (2.0 * win_half_w) * ((c + 1) / cols_g)
        zt0 = spring_z + arch_rz * math.sqrt(max(0.0, 1.0 - (x0 / win_half_w) ** 2))
        zt1 = spring_z + arch_rz * math.sqrt(max(0.0, 1.0 - (x1 / win_half_w) ** 2))
        v0 = bm_glass.verts.new((x0, gy, sill_z))
        v1 = bm_glass.verts.new((x1, gy, sill_z))
        v2 = bm_glass.verts.new((x1, gy, zt1))
        v3 = bm_glass.verts.new((x0, gy, zt0))
        face = bm_glass.faces.new((v0, v1, v2, v3))
        for loop in face.loops:
            co = loop.vert.co
            u = (co.x + win_half_w) / (2.0 * win_half_w)
            v_bl = (co.z - sill_z) / total_h
            loop[uv_layer].uv = (u, v_bl)
    make_mesh_obj("Window_Glass", bm_glass, parent=walls, material=mats["window_glass"], uv_scale=None, smooth=False)


# ---------------------------------------------------------------------------
# 3. Cozy Medieval Desk & Window Sill Props
# ---------------------------------------------------------------------------
def build_props(root, mats, plant_mats, cc_mats):
    props = make_empty("Props_Group", parent=root)

    build_realistic_candle(props, cc_mats, "Main", (-3.55, 0.95, 0.0), height=0.86, radius=0.22, dish_mat_key="iron", has_handle=True, make_empty=make_empty, make_mesh_obj=make_mesh_obj)
    build_realistic_candle(props, cc_mats, "Sill", (2.42, 3.25, 0.54), height=0.38, radius=0.17, dish_mat_key="brass", has_handle=False, make_empty=make_empty, make_mesh_obj=make_mesh_obj)

    # Medieval Leather Book Stack (|X| >= 3.2)
    books_grp = make_empty("Books_Stack", location=(-4.05, -0.50, 0.0), parent=props)
    book_specs = [
        ("Book_Bottom", (0.0, 0.0, 0.14), (1.35, 1.85, 0.28), 0.12, "book_navy"),
        ("Book_Mid", (0.06, -0.04, 0.40), (1.24, 1.72, 0.24), -0.18, "book_forest"),
        ("Book_Top", (-0.04, 0.03, 0.62), (1.15, 1.60, 0.20), 0.26, "book_crimson"),
    ]
    for bname, bloc, bsize, rot_z, bmat in book_specs:
        sx, sy, sz = bsize
        bm_cov = bmesh.new()
        add_beveled_box(bm_cov, (0, 0, -sz * 0.42), (sx, sy, sz * 0.16), bevel=0.012, segments=1)
        add_beveled_box(bm_cov, (0, 0, sz * 0.42), (sx, sy, sz * 0.16), bevel=0.012, segments=1)
        add_beveled_box(bm_cov, (-sx * 0.46, 0, 0), (sx * 0.10, sy, sz), bevel=0.015, segments=2)
        make_mesh_obj(f"{bname}_Cover", bm_cov, parent=books_grp, material=mats[bmat], location=bloc, rotation=(0, 0, rot_z), uv_scale=0.6, smooth=False)

        bm_pg = bmesh.new()
        add_beveled_box(bm_pg, (0.03, 0, 0), (sx * 0.90, sy * 0.93, sz * 0.74), bevel=0.005, segments=1)
        make_mesh_obj(f"{bname}_Pages", bm_pg, parent=books_grp, material=mats["parchment"], location=bloc, rotation=(0, 0, rot_z), uv_scale=0.8, smooth=False)

    # Hand-thrown Stoneware Coffee/Tea Mug
    build_realistic_mug(props, cc_mats, make_empty, make_mesh_obj)

    # Right Side Props
    right_grp = make_empty("Right_Props_Group", parent=props)
    bm_scr = bmesh.new()
    mat_sc = Matrix.Translation((3.65, 0.65, 0.12)) @ Matrix.Rotation(math.radians(22), 4, 'Z') @ Matrix.Rotation(math.pi / 2.0, 4, 'X')
    bmesh.ops.create_cone(bm_scr, cap_ends=True, cap_tris=False, segments=18, radius1=0.12, radius2=0.12, depth=1.35, matrix=mat_sc)
    make_mesh_obj("Parchment_Scroll", bm_scr, parent=right_grp, material=mats["parchment"], uv_scale=0.8)

    bm_seal = bmesh.new()
    bmesh.ops.create_cone(bm_seal, cap_ends=True, cap_tris=False, segments=14, radius1=0.14, radius2=0.135, depth=0.06, matrix=Matrix.Translation((3.65, 0.65, 0.23)))
    make_mesh_obj("Scroll_Wax_Seal", bm_seal, parent=right_grp, material=mats["wax_seal"], uv_scale=None)

    bm_ink = bmesh.new()
    bmesh.ops.create_cone(bm_ink, cap_ends=True, cap_tris=False, segments=8, radius1=0.20, radius2=0.16, depth=0.22, matrix=Matrix.Translation((3.30, -0.45, 0.11)))
    bmesh.ops.create_cone(bm_ink, cap_ends=True, cap_tris=False, segments=12, radius1=0.09, radius2=0.09, depth=0.10, matrix=Matrix.Translation((3.30, -0.45, 0.26)))
    make_mesh_obj("Brass_Inkwell", bm_ink, parent=right_grp, material=cc_mats["brass"], uv_scale=0.6)

    bm_quill = bmesh.new()
    mat_q = Matrix.Translation((3.30, -0.45, 0.26)) @ Matrix.Rotation(math.radians(26), 4, 'Y') @ Matrix.Rotation(math.radians(-14), 4, 'X')
    bmesh.ops.create_cone(bm_quill, cap_ends=True, cap_tris=False, segments=6, radius1=0.012, radius2=0.005, depth=1.05, matrix=mat_q @ Matrix.Translation((0, 0, 0.45)))
    mat_vane = mat_q @ Matrix.Translation((0.03, 0, 0.65)) @ Matrix.Diagonal((0.12, 0.014, 0.56, 1.0))
    bmesh.ops.create_cube(bm_quill, size=1.0, matrix=mat_vane)
    make_mesh_obj("Quill_Feather", bm_quill, parent=right_grp, material=mats["feather"], uv_scale=None)

    bm_sp = bmesh.new()
    add_beveled_box(bm_sp, (4.10, -1.25, 0.045), (1.75, 2.25, 0.09), bevel=0.008, segments=1)
    make_mesh_obj("Spare_Paper_Stack", bm_sp, parent=right_grp, material=mats["parchment"], rotation=(0, 0, -0.09), uv_scale=0.6, smooth=False)

    # 11 lush realistic potted botanical plants filling the oak window sill
    build_sill_plants(props, mats, plant_mats)


# ---------------------------------------------------------------------------
# 4. Exterior Village & Pine Framing (Center-Upper Sky Open for Moon & Stars)
# ---------------------------------------------------------------------------
def build_exterior(root, mats, tree_mats, house_mats, lamp_mats, grass_mats):
    ext = make_empty("Exterior_Group", parent=root)

    bm_gnd = bmesh.new()
    add_beveled_box(bm_gnd, (0.0, 16.5, -1.2), (42.0, 28.0, 0.5), bevel=0.0, segments=1)
    # Gentle rising hillside terrace in the back village
    add_beveled_box(bm_gnd, (0.0, 23.0, -0.65), (40.0, 12.0, 0.8), bevel=0.0, segments=1)
    make_mesh_obj("Exterior_Ground", bm_gnd, parent=ext, material=grass_mats["ground"], uv_scale=0.35, smooth=False)

    # Rain-slicked cobblestone village lane along Y ∈ [8.0, 12.6]
    bm_cob = bmesh.new()
    add_beveled_box(bm_cob, (0.0, 10.3, -0.98), (28.0, 4.6, 0.08), bevel=0.01, segments=1)
    make_mesh_obj("Exterior_Cobble_Lane", bm_cob, parent=ext, material=lamp_mats["cobble"], uv_scale=0.45, smooth=False)

    bm_wall = bmesh.new()
    add_beveled_box(bm_wall, (0.0, 7.6, -0.35), (14.0, 0.65, 1.1), bevel=0.04, segments=1)
    make_mesh_obj("Exterior_Stone_Wall", bm_wall, parent=ext, material=mats["stone"], uv_scale=0.35, smooth=False)

    # 10 distinct medieval village houses (Cottage, Tower, Townhouse, Gable Farmhouse)
    build_realistic_houses(ext, house_mats, apply_box_uvs, make_empty)

    # 20 realistic 3-variety deciduous woodland trees (Oak, Birch, Tall Woodland)
    build_realistic_trees(ext, mats, tree_mats)

    # 5 ornate wrought-iron medieval streetlamps with glowing seeded glass
    build_realistic_streetlamps(ext, lamp_mats, apply_box_uvs, make_empty)

    # GTA 6 meadow grass clump template (instanced 420x in Three.js)
    build_grass_template(ext, grass_mats)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if bpy.data.objects.get("Typewriter_Root") is None and os.path.exists(TYPEWRITER_BLEND):
        bpy.ops.wm.open_mainfile(filepath=TYPEWRITER_BLEND)

    old_cottage = bpy.data.objects.get("Cottage_Scene_Root")
    if old_cottage is not None:
        to_del = []
        def collect_tree(o):
            to_del.append(o)
            for c in o.children:
                collect_tree(c)
        collect_tree(old_cottage)
        for o in to_del:
            bpy.data.objects.remove(o, do_unlink=True)

    textures = generate_all_textures()
    mats = create_cottage_materials(textures)
    tree_textures = generate_tree_textures(TEX_DIR, fbm_2d, height_to_normal, save_np_image)
    tree_mats = create_tree_materials(tree_textures, make_textured_material)
    house_textures = generate_house_textures(fbm_2d, height_to_normal, save_np_image)
    house_mats = create_house_materials(house_textures, mats, make_textured_material, make_solid_material)
    lamp_textures = generate_streetlamp_textures(fbm_2d, height_to_normal, save_np_image)
    lamp_mats = create_streetlamp_materials(lamp_textures, mats, make_textured_material)
    grass_textures = generate_grass_textures(TEX_DIR, fbm_2d, height_to_normal, save_np_image, _write_png_rgba, _load_packed_image)
    grass_mats = create_grass_materials(grass_textures, make_textured_material)
    plant_textures = generate_plant_textures(TEX_DIR, fbm_2d, height_to_normal, save_np_image, _write_png_rgba, _load_packed_image)
    plant_mats = create_plant_materials(plant_textures, mats, make_textured_material)
    cc_textures = generate_cup_candle_textures(fbm_2d, height_to_normal, save_np_image)
    cc_mats = create_cup_candle_materials(cc_textures, mats, make_textured_material, make_solid_material)

    cottage_root = make_empty("Cottage_Scene_Root", location=(0.0, 0.0, 0.0))
    build_desk(cottage_root, mats)
    build_cottage_walls(cottage_root, mats)
    build_props(cottage_root, mats, plant_mats, cc_mats)
    build_exterior(cottage_root, mats, tree_mats, house_mats, lamp_mats, grass_mats)

    cottage_objs = []
    def gather(o):
        if o.type == 'MESH':
            cottage_objs.append(o)
        for c in o.children:
            gather(c)
    gather(cottage_root)
    cottage_tris = sum(sum(max(1, len(p.vertices) - 2) for p in o.data.polygons) for o in cottage_objs)

    cam = bpy.context.scene.camera
    if cam is not None:
        cam.data.lens = 24.0
        cam.location = (0.0, -4.25, 2.15)
        direction = Vector((0.0, 0.45, 1.24)) - cam.location
        cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    bpy.ops.wm.save_as_mainfile(filepath=COTTAGE_BLEND)

    bpy.ops.object.select_all(action='DESELECT')
    def select_tree(o):
        o.select_set(True)
        for c in o.children:
            select_tree(c)
    select_tree(cottage_root)
    bpy.context.view_layer.objects.active = cottage_root

    os.makedirs(os.path.dirname(COTTAGE_GLB), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=COTTAGE_GLB,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials='EXPORT',
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_image_format='WEBP',
        export_image_quality=80,
    )
    glb_size = os.path.getsize(COTTAGE_GLB)
    print(f"COTTAGE_REALISM_BUILT | objects={len(cottage_objs)} | tris={cottage_tris} | glb_bytes={glb_size}")


if __name__ == "__main__":
    main()
