import bpy
import bmesh
import json
import math
import os
import struct
import zlib
import numpy as np
from mathutils import Vector, Euler, Matrix

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/Users/kent/Projects/creative-apps/typewriter"
BLEND_PATH = os.path.join(PROJECT_ROOT, "blender", "typewriter.blend")
GLB_PATH = os.path.join(PROJECT_ROOT, "public", "models", "typewriter.glb")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "src", "data", "typewriterConfig.json")
TEX_DIR = os.path.join(PROJECT_ROOT, "blender", "textures")

# ---------------------------------------------------------------------------
# Shared Geometry & Kinematic Constants (1.0 Blender unit = 10 cm)
# ---------------------------------------------------------------------------
PLATEN_Y = 1.04
PLATEN_Z = 1.02
PLATEN_R = 0.21
PAPER_R = 0.218

STRIKE_THETA = math.radians(12.0)
LEAVE_THETA = math.radians(30.0)
REAR_THETA = math.radians(-150.0)

STRIKE_Y = PLATEN_Y - PAPER_R * math.cos(STRIKE_THETA)
STRIKE_Z = PLATEN_Z + PAPER_R * math.sin(STRIKE_THETA)

ARC_Z = 0.68
ARC_R = 0.34
H_STRIKE = STRIKE_Z - ARC_Z
L_BAR = math.sqrt(ARC_R ** 2 + H_STRIKE ** 2)

TYPEBAR_REST_ROT_X = +(math.pi / 2.0 - math.radians(26.0))
TYPEBAR_STRIKE_ROT_X = -(math.pi / 2.0 - math.atan2(H_STRIKE, ARC_R))

PAPER_WIDTH = 2.16
PAPER_LENGTH = 2.80
MARGIN_X = 0.20
MAX_COLS = 38
CHAR_PITCH = (PAPER_WIDTH - 2.0 * MARGIN_X) / MAX_COLS
LINE_PITCH = 0.095
TOP_MARGIN = 0.36
INITIAL_FEED = TOP_MARGIN

# ---------------------------------------------------------------------------
# Keyboard Layout (52 keys: 51 round keys + Spacebar, zero overlap clearance)
# ---------------------------------------------------------------------------
ROW_SPECS = [
    # Row 0: 13 keys
    {
        "y": -0.34, "z": 0.68, "pitch": 0.174, "offset_x": 0.0,
        "keys": [
            ("Digit1", "1", "!", True),
            ("Digit2", "2", "@", True),
            ("Digit3", "3", "#", True),
            ("Digit4", "4", "$", True),
            ("Digit5", "5", "%", True),
            ("Digit6", "6", "^", True),
            ("Digit7", "7", "&", True),
            ("Digit8", "8", "*", True),
            ("Digit9", "9", "(", True),
            ("Digit0", "0", ")", True),
            ("Minus", "-", "_", True),
            ("Equal", "=", "+", True),
            ("Backspace", "←", "", False),
        ],
    },
    # Row 1: 13 keys
    {
        "y": -0.55, "z": 0.59, "pitch": 0.174, "offset_x": 0.025,
        "keys": [
            ("Tab", "TAB", "", False),
            ("KeyQ", "q", "Q", True),
            ("KeyW", "w", "W", True),
            ("KeyE", "e", "E", True),
            ("KeyR", "r", "R", True),
            ("KeyT", "t", "T", True),
            ("KeyY", "y", "Y", True),
            ("KeyU", "u", "U", True),
            ("KeyI", "i", "I", True),
            ("KeyO", "o", "O", True),
            ("KeyP", "p", "P", True),
            ("BracketLeft", "[", "{", True),
            ("BracketRight", "]", "}", True),
        ],
    },
    # Row 2: 13 keys
    {
        "y": -0.76, "z": 0.50, "pitch": 0.174, "offset_x": 0.045,
        "keys": [
            ("CapsLock", "LOCK", "", False),
            ("KeyA", "a", "A", True),
            ("KeyS", "s", "S", True),
            ("KeyD", "d", "D", True),
            ("KeyF", "f", "F", True),
            ("KeyG", "g", "G", True),
            ("KeyH", "h", "H", True),
            ("KeyJ", "j", "J", True),
            ("KeyK", "k", "K", True),
            ("KeyL", "l", "L", True),
            ("Semicolon", ";", ":", True),
            ("Quote", "'", '"', True),
            ("Enter", "↵", "", False),
        ],
    },
    # Row 3: 12 keys
    {
        "y": -0.97, "z": 0.41, "pitch": 0.174, "offset_x": 0.015,
        "keys": [
            ("ShiftLeft", "SHIFT", "", False),
            ("KeyZ", "z", "Z", True),
            ("KeyX", "x", "X", True),
            ("KeyC", "c", "C", True),
            ("KeyV", "v", "V", True),
            ("KeyB", "b", "B", True),
            ("KeyN", "n", "N", True),
            ("KeyM", "m", "M", True),
            ("Comma", ",", "<", True),
            ("Period", ".", ">", True),
            ("Slash", "/", "?", True),
            ("ShiftRight", "SHIFT", "", False),
        ],
    },
]


# ---------------------------------------------------------------------------
# Procedural PBR Texture Generation (NumPy -> PNG -> Packed)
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


def fbm_2d(size=512, octaves=4, base_scale=64, seed=1, stretch_x=1.0, stretch_y=1.0):
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for i in range(octaves):
        sx = max(2.0, (base_scale / (2.0 ** i)) * stretch_x)
        sy = max(2.0, (base_scale / (2.0 ** i)) * stretch_y)
        acc += amp * _smooth_noise_2d(size, size, sx, sy, seed + i * 37)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def height_to_normal(height, strength=2.5):
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -dx
    ny = dy
    nz = np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    return np.stack([(nx / length) * 0.5 + 0.5, (ny / length) * 0.5 + 0.5, (nz / length) * 0.5 + 0.5], axis=-1)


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
    rgb = np.stack([arr, arr, arr], axis=-1) if arr.ndim == 2 else arr[:, :, :3]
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


def generate_typewriter_textures():
    texs = {}

    # 1. Vintage Sage-Teal Crinkle/Hammered Lacquer Enamel (1024x1024)
    S_EN = 1024
    pebble = fbm_2d(S_EN, octaves=4, base_scale=18, seed=501)
    hammer = fbm_2d(S_EN, octaves=3, base_scale=88, seed=509)
    en_h = np.clip(pebble * 0.65 + hammer * 0.35, 0.0, 1.0)
    e_lo = np.array([0.125, 0.200, 0.185], dtype=np.float32)
    e_hi = np.array([0.195, 0.285, 0.265], dtype=np.float32)
    en_alb = e_lo * (1.0 - en_h[..., None]) + e_hi * en_h[..., None]
    en_rough = np.clip(0.26 + (1.0 - en_h) * 0.22, 0.24, 0.52)
    texs["enamel"] = {
        "albedo": save_np_image("tw_crinkle_enamel_albedo", en_alb, "sRGB"),
        "roughness": save_np_image("tw_crinkle_enamel_roughness", en_rough, "Non-Color"),
        "normal": save_np_image("tw_crinkle_enamel_normal", height_to_normal(en_h, 2.8), "Non-Color"),
    }

    S = 512
    y_g, x_g = np.mgrid[0:S, 0:S].astype(np.float32) / S

    # 2. Sand-Cast Matte Charcoal Iron (512x512)
    ci_n = fbm_2d(S, octaves=4, base_scale=20, seed=521)
    ci_alb = np.array([0.036, 0.038, 0.042], dtype=np.float32) + ci_n[..., None] * np.array([0.028, 0.029, 0.031], dtype=np.float32)
    ci_rough = np.clip(0.48 + (1.0 - ci_n) * 0.28, 0.44, 0.80)
    texs["cast_iron"] = {
        "albedo": save_np_image("tw_cast_iron_albedo", ci_alb, "sRGB"),
        "roughness": save_np_image("tw_cast_iron_roughness", ci_rough, "Non-Color"),
        "normal": save_np_image("tw_cast_iron_normal", height_to_normal(ci_n, 2.4), "Non-Color"),
    }

    # 3. Directional Brushed Metal (Chrome & Steel)
    bm_n = fbm_2d(S, octaves=3, base_scale=16, seed=541, stretch_x=5.0, stretch_y=0.22)
    bm_alb = np.array([0.74, 0.76, 0.78], dtype=np.float32) + bm_n[..., None] * np.array([0.16, 0.16, 0.16], dtype=np.float32)
    bm_rough = np.clip(0.14 + (1.0 - bm_n) * 0.18, 0.10, 0.36)
    texs["brushed_metal"] = {
        "albedo": save_np_image("tw_brushed_metal_albedo", bm_alb, "sRGB"),
        "roughness": save_np_image("tw_brushed_metal_roughness", bm_rough, "Non-Color"),
        "normal": save_np_image("tw_brushed_metal_normal", height_to_normal(bm_n, 1.4), "Non-Color"),
    }

    # 4. Antique Burnished Brass
    br_n = fbm_2d(S, octaves=4, base_scale=32, seed=557)
    br_lo = np.array([0.58, 0.42, 0.15], dtype=np.float32)
    br_hi = np.array([0.84, 0.64, 0.26], dtype=np.float32)
    br_alb = br_lo * (1.0 - br_n[..., None]) + br_hi * br_n[..., None]
    br_rough = np.clip(0.18 + (1.0 - br_n) * 0.24, 0.15, 0.46)
    texs["brass"] = {
        "albedo": save_np_image("tw_aged_brass_albedo", br_alb, "sRGB"),
        "roughness": save_np_image("tw_aged_brass_roughness", br_rough, "Non-Color"),
        "normal": save_np_image("tw_aged_brass_normal", height_to_normal(br_n, 1.8), "Non-Color"),
    }

    # 5. Vulcanized Platen Rubber
    rb_n = fbm_2d(S, octaves=4, base_scale=12, seed=571)
    rb_grip = 0.5 + 0.5 * np.sin(x_g * 64.0 * math.pi)
    rb_h = np.clip(rb_n * 0.72 + rb_grip * 0.28, 0.0, 1.0)
    rb_alb = np.array([0.025, 0.025, 0.028], dtype=np.float32) + rb_h[..., None] * np.array([0.022, 0.022, 0.024], dtype=np.float32)
    rb_rough = np.clip(0.72 + (1.0 - rb_h) * 0.18, 0.68, 0.94)
    texs["rubber"] = {
        "albedo": save_np_image("tw_platen_rubber_albedo", rb_alb, "sRGB"),
        "roughness": save_np_image("tw_platen_rubber_roughness", rb_rough, "Non-Color"),
        "normal": save_np_image("tw_platen_rubber_normal", height_to_normal(rb_h, 2.0), "Non-Color"),
    }

    # 6. Dark Phenolic Bakelite
    bk_n = fbm_2d(S, octaves=4, base_scale=54, seed=587, stretch_x=1.8, stretch_y=0.6)
    bk_alb = np.array([0.026, 0.024, 0.026], dtype=np.float32) + bk_n[..., None] * np.array([0.030, 0.024, 0.022], dtype=np.float32)
    bk_rough = np.clip(0.18 + (1.0 - bk_n) * 0.16, 0.14, 0.38)
    texs["bakelite"] = {
        "albedo": save_np_image("tw_bakelite_albedo", bk_alb, "sRGB"),
        "roughness": save_np_image("tw_bakelite_roughness", bk_rough, "Non-Color"),
        "normal": save_np_image("tw_bakelite_normal", height_to_normal(bk_n, 1.2), "Non-Color"),
    }

    # 7. Crosshatch Woven Two-Tone Typewriter Ink Ribbon (Black top / Crimson bottom)
    weave_x = 0.5 + 0.5 * np.sin(x_g * 120.0 * math.pi)
    weave_y = 0.5 + 0.5 * np.sin(y_g * 120.0 * math.pi)
    weave = np.clip(weave_x * 0.5 + weave_y * 0.5, 0.0, 1.0)
    is_red = np.clip((0.48 - y_g) * 40.0, 0.0, 1.0)[..., None]
    c_black = np.array([0.032, 0.030, 0.030], dtype=np.float32)
    c_red = np.array([0.38, 0.055, 0.045], dtype=np.float32)
    rib_alb = (c_black * (1.0 - is_red) + c_red * is_red) * (0.78 + 0.28 * weave[..., None])
    rib_rough = np.clip(0.76 + (1.0 - weave) * 0.18, 0.70, 0.96)
    texs["ribbon"] = {
        "albedo": save_np_image("tw_ribbon_fabric_albedo", rib_alb, "sRGB"),
        "roughness": save_np_image("tw_ribbon_fabric_roughness", rib_rough, "Non-Color"),
        "normal": save_np_image("tw_ribbon_fabric_normal", height_to_normal(weave, 2.8), "Non-Color"),
    }

    return texs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras, bpy.data.lights):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def make_empty(name, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), parent=None):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = 'PLAIN_AXES'
    obj.empty_display_size = 0.06
    obj.location = location
    obj.rotation_euler = rotation
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def apply_box_uvs(bm, scale=0.8):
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


def link_mesh_obj(name, mesh, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), parent=None, material=None):
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(material)
        else:
            obj.data.materials[0] = material
    return obj


def set_smooth(mesh):
    for poly in mesh.polygons:
        poly.use_smooth = True


def make_textured_material(name, tex_set, metallic=0.0, normal_strength=0.65, coat=0.0, coat_roughness=0.14, tint=None):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = coat_roughness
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


def make_pbr_material(name, base_color, metallic=0.0, roughness=0.5, coat=0.0, coat_roughness=0.1, spec=0.5):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    bsdf.inputs["Specular IOR Level"].default_value = spec
    return mat


def create_materials(texs):
    return {
        "enamel_body": make_textured_material("Mat_Enamel_Body", texs["enamel"], metallic=0.06, normal_strength=0.72, coat=0.50, coat_roughness=0.14),
        "enamel_dark": make_textured_material("Mat_Enamel_Dark", texs["cast_iron"], metallic=0.18, normal_strength=0.65, coat=0.10, coat_roughness=0.35),
        "chrome": make_textured_material("Mat_Chrome", texs["brushed_metal"], metallic=0.98, normal_strength=0.18, tint=(0.95, 0.96, 0.98)),
        "steel": make_textured_material("Mat_Steel_Brushed", texs["brushed_metal"], metallic=0.92, normal_strength=0.32, tint=(0.74, 0.76, 0.79)),
        "brass": make_textured_material("Mat_Brass", texs["brass"], metallic=0.94, normal_strength=0.35),
        "rubber": make_textured_material("Mat_Rubber_Black", texs["rubber"], metallic=0.0, normal_strength=0.55),
        "bakelite": make_textured_material("Mat_Bakelite_Black", texs["bakelite"], metallic=0.02, normal_strength=0.25, coat=0.48, coat_roughness=0.10),
        "keycap_face": make_pbr_material("Mat_Keycap_Face", (0.94, 0.91, 0.84), metallic=0.0, roughness=0.28, coat=0.28, coat_roughness=0.20),
        "ribbon": make_textured_material("Mat_Ribbon_TwoTone", texs["ribbon"], metallic=0.0, normal_strength=0.65),
        "paper": make_pbr_material("Mat_Paper", (0.95, 0.93, 0.88), metallic=0.0, roughness=0.88, spec=0.12),
    }


def add_beveled_box(bm, center, size, bevel_width=0.015, segments=2):
    sx, sy, sz = size
    cx, cy, cz = center
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    if bevel_width > 0:
        bmesh.ops.bevel(bm, geom=edges, offset=bevel_width, segments=segments, affect='EDGES', clamp_overlap=True)
    return verts


def create_box_mesh(name, center, size, bevel=0.012, segments=2, uv_scale=0.8):
    bm = bmesh.new()
    add_beveled_box(bm, center, size, bevel_width=bevel, segments=segments)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    apply_box_uvs(bm, scale=uv_scale)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def create_cylinder_mesh(name, radius, depth, segments=24, axis='Z', center=(0, 0, 0), bevel=0.004, uv_scale=0.8):
    bm = bmesh.new()
    rot = Matrix.Identity(4)
    if axis == 'X':
        rot = Matrix.Rotation(math.pi / 2.0, 4, 'Y')
    elif axis == 'Y':
        rot = Matrix.Rotation(math.pi / 2.0, 4, 'X')
    mat = Matrix.Translation(center) @ rot
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=depth, matrix=mat
    )
    if bevel > 0:
        rim_edges = []
        for e in bm.edges:
            faces = e.link_faces
            if len(faces) == 2 and faces[0].normal.dot(faces[1].normal) < 0.35:
                rim_edges.append(e)
        if rim_edges:
            bmesh.ops.bevel(bm, geom=rim_edges, offset=bevel, segments=2, affect='EDGES', clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    apply_box_uvs(bm, scale=uv_scale)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


# ---------------------------------------------------------------------------
# 1. Body & Chassis (Widened Keyboard Well for Zero Overlap)
# ---------------------------------------------------------------------------
def build_body(root, mats):
    bm_base = bmesh.new()
    add_beveled_box(bm_base, (0.0, -0.15, 0.14), (2.96, 2.28, 0.22), bevel_width=0.03, segments=2)
    add_beveled_box(bm_base, (0.0, -0.72, 0.25), (2.74, 1.08, 0.12), bevel_width=0.015, segments=2)
    add_beveled_box(bm_base, (0.0, 0.88, 0.44), (2.82, 0.72, 0.46), bevel_width=0.025, segments=2)
    add_beveled_box(bm_base, (0.0, 0.96, 0.70), (3.24, 0.14, 0.08), bevel_width=0.01, segments=2)
    bmesh.ops.recalc_face_normals(bm_base, faces=bm_base.faces)
    apply_box_uvs(bm_base, scale=0.65)
    mesh_base = bpy.data.meshes.new("Mesh_Body_Base")
    bm_base.to_mesh(mesh_base)
    bm_base.free()
    set_smooth(mesh_base)
    link_mesh_obj("Body_Base", mesh_base, parent=root, material=mats["enamel_dark"])

    bm_feet = bmesh.new()
    for fx in (-1.30, 1.30):
        for fy in (-1.12, 0.82):
            mat = Matrix.Translation((fx, fy, 0.025))
            bmesh.ops.create_cone(bm_feet, cap_ends=True, cap_tris=False, segments=16, radius1=0.10, radius2=0.085, depth=0.05, matrix=mat)
    bmesh.ops.recalc_face_normals(bm_feet, faces=bm_feet.faces)
    apply_box_uvs(bm_feet, scale=1.2)
    mesh_feet = bpy.data.meshes.new("Mesh_Rubber_Feet")
    bm_feet.to_mesh(mesh_feet)
    bm_feet.free()
    set_smooth(mesh_feet)
    link_mesh_obj("Body_Feet", mesh_feet, parent=root, material=mats["rubber"])

    # Sculpted sage-teal enamel body shell with widened keyboard well (inner walls at ±1.25)
    bm_shell = bmesh.new()
    for sx in (-1, 1):
        add_beveled_box(bm_shell, (sx * 1.38, -0.10, 0.54), (0.24, 2.12, 0.62), bevel_width=0.042, segments=3)
        add_beveled_box(bm_shell, (sx * 0.98, 0.28, 0.78), (0.64, 0.78, 0.26), bevel_width=0.04, segments=3)
        add_beveled_box(bm_shell, (sx * 1.36, -0.78, 0.36), (0.22, 0.86, 0.32), bevel_width=0.032, segments=3)
    add_beveled_box(bm_shell, (0.0, -0.12, 0.74), (2.64, 0.28, 0.22), bevel_width=0.04, segments=3)
    add_beveled_box(bm_shell, (0.0, -1.29, 0.24), (2.92, 0.10, 0.22), bevel_width=0.03, segments=3)
    add_beveled_box(bm_shell, (0.0, 0.76, 0.74), (2.72, 0.32, 0.24), bevel_width=0.035, segments=3)

    bmesh.ops.recalc_face_normals(bm_shell, faces=bm_shell.faces)
    apply_box_uvs(bm_shell, scale=0.65)
    mesh_shell = bpy.data.meshes.new("Mesh_Body_Shell")
    bm_shell.to_mesh(mesh_shell)
    bm_shell.free()
    set_smooth(mesh_shell)
    link_mesh_obj("Body_Shell", mesh_shell, parent=root, material=mats["enamel_body"])

    bm_trim = bmesh.new()
    add_beveled_box(bm_trim, (0.0, -0.265, 0.76), (2.52, 0.03, 0.032), bevel_width=0.008, segments=2)
    add_beveled_box(bm_trim, (0.0, -0.272, 0.76), (0.48, 0.035, 0.075), bevel_width=0.008, segments=2)
    for sx in (-1, 1):
        add_beveled_box(bm_trim, (sx * 0.48, 0.62, 0.94), (0.03, 0.03, 0.16), bevel_width=0.005, segments=2)
    bmesh.ops.recalc_face_normals(bm_trim, faces=bm_trim.faces)
    apply_box_uvs(bm_trim, scale=1.0)
    mesh_trim = bpy.data.meshes.new("Mesh_Body_Chrome_Trim")
    bm_trim.to_mesh(mesh_trim)
    bm_trim.free()
    set_smooth(mesh_trim)
    link_mesh_obj("Body_Chrome_Trim", mesh_trim, parent=root, material=mats["chrome"])

    bm_basket = bmesh.new()
    segs = 28
    r_in = ARC_R - 0.07
    r_out = ARC_R + 0.06
    z_bot = ARC_Z - 0.07
    z_top = ARC_Z + 0.04
    a_start = -math.radians(64.0)
    a_end = math.radians(64.0)
    ring_verts = []
    for i in range(segs + 1):
        a = a_start + (a_end - a_start) * (i / segs)
        sa, ca = math.sin(a), math.cos(a)
        v_ib = bm_basket.verts.new((r_in * sa, STRIKE_Y - r_in * ca, z_bot))
        v_it = bm_basket.verts.new((r_in * sa, STRIKE_Y - r_in * ca, z_top))
        v_ot = bm_basket.verts.new((r_out * sa, STRIKE_Y - r_out * ca, z_top))
        v_ob = bm_basket.verts.new((r_out * sa, STRIKE_Y - r_out * ca, z_bot))
        ring_verts.append((v_ib, v_it, v_ot, v_ob))
    for i in range(segs):
        a0, a1, a2, a3 = ring_verts[i]
        b0, b1, b2, b3 = ring_verts[i + 1]
        bm_basket.faces.new((a0, a1, b1, b0))
        bm_basket.faces.new((a1, a2, b2, b1))
        bm_basket.faces.new((a2, a3, b3, b2))
        bm_basket.faces.new((a3, a0, b0, b3))
    bm_basket.faces.new(ring_verts[0][::-1])
    bm_basket.faces.new(ring_verts[-1])
    bmesh.ops.recalc_face_normals(bm_basket, faces=bm_basket.faces)
    apply_box_uvs(bm_basket, scale=1.2)
    mesh_basket = bpy.data.meshes.new("Mesh_Type_Basket")
    bm_basket.to_mesh(mesh_basket)
    bm_basket.free()
    set_smooth(mesh_basket)
    link_mesh_obj("Type_Basket_Segment", mesh_basket, parent=root, material=mats["steel"])

    bm_pad = bmesh.new()
    r_pad = ARC_R + 0.25
    pad_verts = []
    for i in range(25):
        a = a_start + (a_end - a_start) * (i / 24)
        sa, ca = math.sin(a), math.cos(a)
        v0 = bm_pad.verts.new(((r_pad - 0.03) * sa, STRIKE_Y - (r_pad - 0.03) * ca, 0.72))
        v1 = bm_pad.verts.new(((r_pad - 0.03) * sa, STRIKE_Y - (r_pad - 0.03) * ca, 0.77))
        v2 = bm_pad.verts.new(((r_pad + 0.03) * sa, STRIKE_Y - (r_pad + 0.03) * ca, 0.77))
        v3 = bm_pad.verts.new(((r_pad + 0.03) * sa, STRIKE_Y - (r_pad + 0.03) * ca, 0.72))
        pad_verts.append((v0, v1, v2, v3))
    for i in range(24):
        a0, a1, a2, a3 = pad_verts[i]
        b0, b1, b2, b3 = pad_verts[i + 1]
        bm_pad.faces.new((a0, a1, b1, b0))
        bm_pad.faces.new((a1, a2, b2, b1))
        bm_pad.faces.new((a2, a3, b3, b2))
        bm_pad.faces.new((a3, a0, b0, b3))
    bm_pad.faces.new(pad_verts[0][::-1])
    bm_pad.faces.new(pad_verts[-1])
    bmesh.ops.recalc_face_normals(bm_pad, faces=bm_pad.faces)
    apply_box_uvs(bm_pad, scale=1.2)
    mesh_pad = bpy.data.meshes.new("Mesh_Typebar_Pad")
    bm_pad.to_mesh(mesh_pad)
    bm_pad.free()
    set_smooth(mesh_pad)
    link_mesh_obj("Typebar_Rest_Pad", mesh_pad, parent=root, material=mats["rubber"])

    bm_bell = bmesh.new()
    bmesh.ops.create_uvsphere(bm_bell, u_segments=20, v_segments=10, radius=0.11)
    for v in bm_bell.verts:
        if v.co.z < 0:
            v.co.z = 0
        else:
            v.co.z *= 0.65
    bmesh.ops.recalc_face_normals(bm_bell, faces=bm_bell.faces)
    apply_box_uvs(bm_bell, scale=1.5)
    mesh_bell = bpy.data.meshes.new("Mesh_Margin_Bell")
    bm_bell.to_mesh(mesh_bell)
    bm_bell.free()
    set_smooth(mesh_bell)
    link_mesh_obj("Margin_Bell", mesh_bell, location=(1.18, 0.76, 0.86), parent=root, material=mats["brass"])

    ink_pivot = make_empty("Ink_Selector_Lever", location=(1.36, -0.04, 0.87), parent=root)
    mesh_lever_base = create_cylinder_mesh("Mesh_Ink_Base", 0.055, 0.025, segments=16, bevel=0.003)
    link_mesh_obj("Ink_Selector_Base", mesh_lever_base, location=(1.36, -0.04, 0.855), parent=root, material=mats["enamel_dark"])
    bm_ink = bmesh.new()
    add_beveled_box(bm_ink, (0.0, 0.0, 0.04), (0.022, 0.08, 0.02), bevel_width=0.004, segments=2)
    bmesh.ops.create_uvsphere(bm_ink, u_segments=10, v_segments=6, radius=0.024, matrix=Matrix.Translation((0.0, -0.045, 0.05)))
    bmesh.ops.recalc_face_normals(bm_ink, faces=bm_ink.faces)
    apply_box_uvs(bm_ink, scale=2.0)
    mesh_ink = bpy.data.meshes.new("Mesh_Ink_Lever")
    bm_ink.to_mesh(mesh_ink)
    bm_ink.free()
    set_smooth(mesh_ink)
    link_mesh_obj("Ink_Selector_Handle", mesh_ink, parent=ink_pivot, material=mats["chrome"])

    for name, sx in (("Spool_Left", -0.96), ("Spool_Right", 0.96)):
        spool_empty = make_empty(name, location=(sx, 0.30, 0.92), parent=root)
        bm_sp = bmesh.new()
        for fz in (-0.055, 0.055):
            bmesh.ops.create_cone(bm_sp, cap_ends=True, cap_tris=False, segments=28, radius1=0.24, radius2=0.24, depth=0.014, matrix=Matrix.Translation((0, 0, fz)))
        bmesh.ops.create_cone(bm_sp, cap_ends=True, cap_tris=False, segments=16, radius1=0.05, radius2=0.05, depth=0.14, matrix=Matrix.Translation((0, 0, 0)))
        for k in range(4):
            ang = k * (math.pi / 2.0)
            rot_m = Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((0.12, 0.0, 0.064))
            bmesh.ops.create_cube(bm_sp, size=1.0, matrix=rot_m @ Matrix.Diagonal((0.18, 0.024, 0.008, 1.0)))
        bmesh.ops.recalc_face_normals(bm_sp, faces=bm_sp.faces)
        apply_box_uvs(bm_sp, scale=1.2)
        mesh_sp = bpy.data.meshes.new(f"Mesh_{name}")
        bm_sp.to_mesh(mesh_sp)
        bm_sp.free()
        set_smooth(mesh_sp)
        link_mesh_obj(f"{name}_Metal", mesh_sp, parent=spool_empty, material=mats["chrome"])

        mesh_coil = create_cylinder_mesh(f"Mesh_{name}_Coil", 0.20, 0.092, segments=24, bevel=0.002, uv_scale=1.5)
        link_mesh_obj(f"{name}_Coil", mesh_coil, parent=spool_empty, material=mats["ribbon"])

        mesh_nut = create_cylinder_mesh(f"Mesh_{name}_Nut", 0.034, 0.035, segments=6, center=(0, 0, 0.075), bevel=0.003)
        link_mesh_obj(f"{name}_Nut", mesh_nut, parent=spool_empty, material=mats["brass"])

    for side, sx in (("Left", -1), ("Right", 1)):
        bm_band = bmesh.new()
        uv_layer = bm_band.loops.layers.uv.new("UVMap")
        p0 = Vector((sx * 0.78, 0.36, 0.92))
        p1 = Vector((sx * 0.48, 0.62, 0.94))
        p2 = Vector((sx * 0.14, STRIKE_Y - 0.035, STRIKE_Z - 0.09))
        pts = [p0, p1, p2]
        for idx in range(len(pts) - 1):
            a, b = pts[idx], pts[idx + 1]
            v_a_b = bm_band.verts.new(a + Vector((0, 0, -0.028)))
            v_a_t = bm_band.verts.new(a + Vector((0, 0, 0.028)))
            v_b_t = bm_band.verts.new(b + Vector((0, 0, 0.028)))
            v_b_b = bm_band.verts.new(b + Vector((0, 0, -0.028)))
            face = bm_band.faces.new((v_a_b, v_a_t, v_b_t, v_b_b))
            face.loops[0][uv_layer].uv = (0.0, 0.0)
            face.loops[1][uv_layer].uv = (0.0, 1.0)
            face.loops[2][uv_layer].uv = (1.0, 1.0)
            face.loops[3][uv_layer].uv = (1.0, 0.0)
        bmesh.ops.solidify(bm_band, geom=bm_band.faces[:], thickness=0.004)
        mesh_band = bpy.data.meshes.new(f"Mesh_Ribbon_Band_{side}")
        bm_band.to_mesh(mesh_band)
        bm_band.free()
        link_mesh_obj(f"Ribbon_Band_{side}", mesh_band, parent=root, material=mats["ribbon"])

    vibrator = make_empty("Ribbon_Vibrator", location=(0.0, STRIKE_Y - 0.028, STRIKE_Z - 0.10), parent=root)
    bm_vib = bmesh.new()
    for sx in (-1, 1):
        add_beveled_box(bm_vib, (sx * 0.11, 0.0, 0.0), (0.025, 0.015, 0.12), bevel_width=0.003, segments=1)
    add_beveled_box(bm_vib, (0.0, 0.0, -0.05), (0.24, 0.015, 0.022), bevel_width=0.003, segments=1)
    bmesh.ops.recalc_face_normals(bm_vib, faces=bm_vib.faces)
    apply_box_uvs(bm_vib, scale=2.0)
    mesh_vib = bpy.data.meshes.new("Mesh_Ribbon_Vibrator")
    bm_vib.to_mesh(mesh_vib)
    bm_vib.free()
    set_smooth(mesh_vib)
    link_mesh_obj("Ribbon_Vibrator_Fork", mesh_vib, parent=vibrator, material=mats["chrome"])

    bm_vr = bmesh.new()
    uv_vr = bm_vr.loops.layers.uv.new("UVMap")
    add_beveled_box(bm_vr, (0.0, 0.006, 0.028), (0.28, 0.004, 0.056), bevel_width=0.0, segments=1)
    for f in bm_vr.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_vr].uv = ((co.x + 0.14) / 0.28, co.z / 0.056)
    mesh_vib_rib = bpy.data.meshes.new("Mesh_Vibrator_Ribbon")
    bm_vr.to_mesh(mesh_vib_rib)
    bm_vr.free()
    link_mesh_obj("Ribbon_Vibrator_Strip", mesh_vib_rib, parent=vibrator, material=mats["ribbon"])


# ---------------------------------------------------------------------------
# 2. Keyboard (52 interactive keys, zero-overlap radius 0.068)
# ---------------------------------------------------------------------------
def build_keycap_mesh(tile_col, tile_row, radius=0.068):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=10,
        radius1=0.013, radius2=0.013, depth=0.22,
        matrix=Matrix.Translation((0.0, 0.0, -0.11))
    )
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=24,
        radius1=radius * 0.90, radius2=radius, depth=0.036,
        matrix=Matrix.Translation((0.0, 0.0, -0.016))
    )
    for f in bm.faces:
        f.material_index = 0
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * 3.0, co.z * 3.0)

    segs = 24
    r_face = radius * 0.87
    z_face = 0.004
    center_v = bm.verts.new((0.0, 0.0, z_face))
    ring = []
    for i in range(segs):
        ang = 2.0 * math.pi * (i / segs)
        ring.append(bm.verts.new((r_face * math.cos(ang), r_face * math.sin(ang), z_face)))

    u0 = tile_col / 8.0
    u1 = (tile_col + 1) / 8.0
    v0 = 1.0 - (tile_row + 1) / 8.0
    v1 = 1.0 - tile_row / 8.0
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    du = 0.5 * (u1 - u0) * 0.96
    dv = 0.5 * (v1 - v0) * 0.96

    for i in range(segs):
        v_a = ring[i]
        v_b = ring[(i + 1) % segs]
        face = bm.faces.new((center_v, v_a, v_b))
        face.material_index = 1
        for loop in face.loops:
            co = loop.vert.co
            u = uc + (co.x / r_face) * du
            v = vc + (co.y / r_face) * dv
            loop[uv_layer].uv = (u, v)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"Mesh_Key_{tile_row}_{tile_col}")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def build_keyboard(root, mats):
    kb_group = make_empty("Keyboard_Group", parent=root)
    keys_config = []
    tile_idx = 0

    for row_idx, spec in enumerate(ROW_SPECS):
        count = len(spec["keys"])
        pitch = spec["pitch"]
        start_x = -0.5 * (count - 1) * pitch + spec["offset_x"]
        for col_idx, (code, primary, shifted, is_printable) in enumerate(spec["keys"]):
            kx = start_x + col_idx * pitch
            ky = spec["y"]
            kz = spec["z"]
            t_col = tile_idx % 8
            t_row = tile_idx // 8
            tile_idx += 1

            mesh = build_keycap_mesh(t_col, t_row)
            obj = link_mesh_obj(f"Key_{code}", mesh, location=(kx, ky, kz), parent=kb_group)
            obj.data.materials.append(mats["chrome"])
            obj.data.materials.append(mats["keycap_face"])

            keys_config.append({
                "code": code,
                "primary": primary,
                "shifted": shifted,
                "isPrintable": is_printable,
                "row": row_idx,
                "x": round(kx, 5),
                "tileCol": t_col,
                "tileRow": t_row,
                "typebarIndex": -1,
            })

    bm_sp = bmesh.new()
    add_beveled_box(bm_sp, (0.0, 0.0, 0.0), (1.40, 0.155, 0.065), bevel_width=0.018, segments=3)
    for sx in (-0.52, 0.52):
        add_beveled_box(bm_sp, (sx, 0.10, -0.05), (0.032, 0.22, 0.032), bevel_width=0.005, segments=1)
    bmesh.ops.recalc_face_normals(bm_sp, faces=bm_sp.faces)
    apply_box_uvs(bm_sp, scale=0.8)
    mesh_sp = bpy.data.meshes.new("Mesh_Key_Space")
    bm_sp.to_mesh(mesh_sp)
    bm_sp.free()
    set_smooth(mesh_sp)
    link_mesh_obj("Key_Space", mesh_sp, location=(0.0, -1.20, 0.34), parent=kb_group, material=mats["bakelite"])

    keys_config.append({
        "code": "Space",
        "primary": " ",
        "shifted": " ",
        "isPrintable": False,
        "row": 4,
        "x": 0.0,
        "tileCol": -1,
        "tileRow": -1,
        "typebarIndex": -1,
    })

    return keys_config


# ---------------------------------------------------------------------------
# 3. Typebar Fan (45 linked-mesh typebars)
# ---------------------------------------------------------------------------
def build_shared_typebar_mesh(mats):
    bm = bmesh.new()
    add_beveled_box(bm, (0.0, 0.0, L_BAR * 0.48), (0.012, 0.018, L_BAR * 0.94), bevel_width=0.002, segments=1)
    add_beveled_box(bm, (0.0, 0.004, L_BAR - 0.015), (0.024, 0.026, 0.046), bevel_width=0.003, segments=1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    apply_box_uvs(bm, scale=2.0)
    mesh = bpy.data.meshes.new("Mesh_Typebar")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    mesh.materials.append(mats["steel"])
    return mesh


def build_typebars(root, mats, keys_config):
    tb_group = make_empty("Typebars_Group", parent=root)
    shared_mesh = build_shared_typebar_mesh(mats)

    printable_keys = [k for k in keys_config if k["isPrintable"]]
    printable_keys.sort(key=lambda k: k["x"])
    n_bars = len(printable_keys)

    phi_min = -math.radians(58.0)
    phi_max = math.radians(58.0)

    for idx, k in enumerate(printable_keys):
        k["typebarIndex"] = idx
        t = idx / (n_bars - 1)
        phi = phi_min + (phi_max - phi_min) * t
        px = ARC_R * math.sin(phi)
        py = STRIKE_Y - ARC_R * math.cos(phi)
        pz = ARC_Z
        pivot = make_empty(f"Typebar_Pivot_{idx:02d}", location=(px, py, pz), rotation=(0.0, 0.0, phi), parent=tb_group)
        link_mesh_obj(f"Typebar_{idx:02d}", shared_mesh, location=(0.0, 0.0, 0.0), rotation=(TYPEBAR_REST_ROT_X, 0.0, 0.0), parent=pivot)


# ---------------------------------------------------------------------------
# 4. Carriage, Platen, Return Lever & Analytical Paper Sheet
# ---------------------------------------------------------------------------
def paper_point_local(s):
    arc_above = (LEAVE_THETA - STRIKE_THETA) * PAPER_R
    arc_below = (STRIKE_THETA - REAR_THETA) * PAPER_R
    if s >= 0.0:
        if s <= arc_above:
            theta = STRIKE_THETA + s / PAPER_R
            return -PAPER_R * math.cos(theta), PAPER_R * math.sin(theta)
        else:
            d = s - arc_above
            y0 = -PAPER_R * math.cos(LEAVE_THETA)
            z0 = PAPER_R * math.sin(LEAVE_THETA)
            dy = math.sin(LEAVE_THETA) * d + 0.032 * (d ** 2)
            dz = math.cos(LEAVE_THETA) * d - 0.015 * (d ** 2)
            return y0 + dy, z0 + dz
    else:
        s_neg = -s
        if s_neg <= arc_below:
            theta = STRIKE_THETA - s_neg / PAPER_R
            return -PAPER_R * math.cos(theta), PAPER_R * math.sin(theta)
        else:
            d = s_neg - arc_below
            y0 = -PAPER_R * math.cos(REAR_THETA)
            z0 = PAPER_R * math.sin(REAR_THETA)
            dy = -math.sin(REAR_THETA) * d
            dz = -math.cos(REAR_THETA) * d
            return y0 + dy, z0 + dz


def build_carriage(root, mats):
    carriage = make_empty("Carriage_Group", location=(0.0, PLATEN_Y, PLATEN_Z), parent=root)

    bm_cf = bmesh.new()
    for sx in (-1, 1):
        add_beveled_box(bm_cf, (sx * 1.32, 0.04, -0.02), (0.06, 0.54, 0.44), bevel_width=0.01, segments=2)
    add_beveled_box(bm_cf, (0.0, -0.04, -0.26), (2.68, 0.34, 0.07), bevel_width=0.01, segments=2)
    theta_table = LEAVE_THETA
    y_rear0 = -PAPER_R * math.cos(REAR_THETA)
    z_rear0 = PAPER_R * math.sin(REAR_THETA)
    table_len = 1.45
    mid_d = 0.74
    ty = y_rear0 + math.sin(theta_table) * mid_d + 0.035 * math.cos(theta_table)
    tz = z_rear0 + math.cos(theta_table) * mid_d - 0.035 * math.sin(theta_table)
    table_mat = Matrix.Translation((0.0, ty, tz)) @ Matrix.Rotation(-theta_table, 4, 'X') @ Matrix.Diagonal((2.28, 0.025, table_len, 1.0))
    bmesh.ops.create_cube(bm_cf, size=1.0, matrix=table_mat)

    bmesh.ops.recalc_face_normals(bm_cf, faces=bm_cf.faces)
    apply_box_uvs(bm_cf, scale=0.8)
    mesh_cf = bpy.data.meshes.new("Mesh_Carriage_Frame")
    bm_cf.to_mesh(mesh_cf)
    bm_cf.free()
    set_smooth(mesh_cf)
    link_mesh_obj("Carriage_Frame", mesh_cf, parent=carriage, material=mats["enamel_dark"])

    bm_cchrome = bmesh.new()
    add_beveled_box(bm_cchrome, (0.0, -PAPER_R - 0.018, -0.015), (2.28, 0.014, 0.045), bevel_width=0.003, segments=1)
    bail_y = -0.252 * math.cos(math.radians(44.0))
    bail_z = 0.252 * math.sin(math.radians(44.0))
    bmesh.ops.create_cone(
        bm_cchrome, cap_ends=True, cap_tris=False, segments=12,
        radius1=0.014, radius2=0.014, depth=2.56,
        matrix=Matrix.Translation((0.0, bail_y, bail_z)) @ Matrix.Rotation(math.pi / 2.0, 4, 'Y')
    )
    bmesh.ops.recalc_face_normals(bm_cchrome, faces=bm_cchrome.faces)
    apply_box_uvs(bm_cchrome, scale=1.2)
    mesh_cchrome = bpy.data.meshes.new("Mesh_Carriage_Chrome")
    bm_cchrome.to_mesh(mesh_cchrome)
    bm_cchrome.free()
    set_smooth(mesh_cchrome)
    link_mesh_obj("Carriage_Chrome_Parts", mesh_cchrome, parent=carriage, material=mats["chrome"])

    bm_pinch = bmesh.new()
    for px in (-0.65, 0.65):
        bmesh.ops.create_cone(
            bm_pinch, cap_ends=True, cap_tris=False, segments=16,
            radius1=0.028, radius2=0.028, depth=0.11,
            matrix=Matrix.Translation((px, bail_y, bail_z)) @ Matrix.Rotation(math.pi / 2.0, 4, 'Y')
        )
    bmesh.ops.recalc_face_normals(bm_pinch, faces=bm_pinch.faces)
    apply_box_uvs(bm_pinch, scale=1.5)
    mesh_pinch = bpy.data.meshes.new("Mesh_Bail_Rollers")
    bm_pinch.to_mesh(mesh_pinch)
    bm_pinch.free()
    set_smooth(mesh_pinch)
    link_mesh_obj("Paper_Bail_Rollers", mesh_pinch, parent=carriage, material=mats["rubber"])

    platen = make_empty("Platen_Assembly", location=(0.0, 0.0, 0.0), parent=carriage)
    mesh_roller = create_cylinder_mesh("Mesh_Platen_Roller", PLATEN_R, 2.55, segments=32, axis='X', bevel=0.008, uv_scale=1.2)
    link_mesh_obj("Platen_Roller", mesh_roller, parent=platen, material=mats["rubber"])

    mesh_rod = create_cylinder_mesh("Mesh_Platen_Axle", 0.032, 3.04, segments=12, axis='X', bevel=0.002)
    link_mesh_obj("Platen_Axle", mesh_rod, parent=platen, material=mats["chrome"])

    for side, kx in (("Left", -1.50), ("Right", 1.50)):
        mesh_knob = create_cylinder_mesh(f"Mesh_Platen_Knob_{side}", 0.13, 0.14, segments=20, axis='X', center=(kx, 0.0, 0.0), bevel=0.015, uv_scale=1.5)
        link_mesh_obj(f"Platen_Knob_{side}", mesh_knob, parent=platen, material=mats["bakelite"])

    ret_pivot = make_empty("Return_Lever_Pivot", location=(-1.32, -0.06, 0.22), parent=carriage)
    bm_ret = bmesh.new()
    add_beveled_box(bm_ret, (0.0, -0.14, 0.02), (0.036, 0.34, 0.036), bevel_width=0.006, segments=2)
    add_beveled_box(bm_ret, (-0.11, -0.32, 0.02), (0.24, 0.06, 0.038), bevel_width=0.008, segments=2)
    bmesh.ops.recalc_face_normals(bm_ret, faces=bm_ret.faces)
    apply_box_uvs(bm_ret, scale=1.5)
    mesh_ret = bpy.data.meshes.new("Mesh_Return_Lever")
    bm_ret.to_mesh(mesh_ret)
    bm_ret.free()
    set_smooth(mesh_ret)
    link_mesh_obj("Return_Lever", mesh_ret, parent=ret_pivot, material=mats["chrome"])

    cols_grid = 18
    rows_grid = 56
    bm_paper = bmesh.new()
    uv_layer = bm_paper.loops.layers.uv.new("UVMap")

    grid_verts = []
    for r in range(rows_grid + 1):
        v_bl = r / rows_grid
        s = INITIAL_FEED - (1.0 - v_bl) * PAPER_LENGTH
        py, pz = paper_point_local(s)
        row_verts = []
        for c in range(cols_grid + 1):
            u = c / cols_grid
            px = (u - 0.5) * PAPER_WIDTH
            row_verts.append((bm_paper.verts.new((px, py, pz)), u, v_bl))
        grid_verts.append(row_verts)

    for r in range(rows_grid):
        for c in range(cols_grid):
            v00, u00, vb00 = grid_verts[r][c]
            v10, u10, vb10 = grid_verts[r][c + 1]
            v11, u11, vb11 = grid_verts[r + 1][c + 1]
            v01, u01, vb01 = grid_verts[r + 1][c]
            face = bm_paper.faces.new((v00, v10, v11, v01))
            face.loops[0][uv_layer].uv = (u00, vb00)
            face.loops[1][uv_layer].uv = (u10, vb10)
            face.loops[2][uv_layer].uv = (u11, vb11)
            face.loops[3][uv_layer].uv = (u01, vb01)

    bmesh.ops.recalc_face_normals(bm_paper, faces=bm_paper.faces)
    mesh_paper = bpy.data.meshes.new("Mesh_Paper_Sheet")
    bm_paper.to_mesh(mesh_paper)
    bm_paper.free()
    set_smooth(mesh_paper)
    link_mesh_obj("Paper_Sheet", mesh_paper, parent=carriage, material=mats["paper"])


# ---------------------------------------------------------------------------
# Main Build & Export
# ---------------------------------------------------------------------------
def main():
    clear_scene()
    texs = generate_typewriter_textures()
    mats = create_materials(texs)
    root = make_empty("Typewriter_Root")

    build_body(root, mats)
    keys_config = build_keyboard(root, mats)
    build_typebars(root, mats, keys_config)
    build_carriage(root, mats)

    bpy.ops.object.light_add(type='AREA', location=(2.2, -3.5, 4.2))
    key_light = bpy.context.active_object
    key_light.data.energy = 320
    key_light.data.size = 3.0
    key_light.rotation_euler = (math.radians(52), 0, math.radians(28))

    bpy.ops.object.light_add(type='AREA', location=(-2.5, -2.5, 2.8))
    fill_light = bpy.context.active_object
    fill_light.data.energy = 110
    fill_light.data.size = 3.5
    fill_light.rotation_euler = (math.radians(60), 0, math.radians(-38))

    bpy.ops.object.camera_add(location=(0.0, -3.7, 2.8), rotation=(math.radians(52), 0, 0))
    cam = bpy.context.active_object
    bpy.context.scene.camera = cam

    total_tris = 0
    mesh_objs = [o for o in bpy.data.objects if o.type == 'MESH']
    for o in mesh_objs:
        total_tris += sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)

    os.makedirs(os.path.dirname(BLEND_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(GLB_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)

    config_data = {
        "constants": {
            "platenY": PLATEN_Y,
            "platenZ": PLATEN_Z,
            "platenR": PLATEN_R,
            "paperR": PAPER_R,
            "strikeTheta": STRIKE_THETA,
            "leaveTheta": LEAVE_THETA,
            "rearTheta": REAR_THETA,
            "strikeY": STRIKE_Y,
            "strikeZ": STRIKE_Z,
            "arcZ": ARC_Z,
            "arcR": ARC_R,
            "lBar": L_BAR,
            "typebarRestRotX": TYPEBAR_REST_ROT_X,
            "typebarStrikeRotX": TYPEBAR_STRIKE_ROT_X,
            "paperWidth": PAPER_WIDTH,
            "paperLength": PAPER_LENGTH,
            "marginX": MARGIN_X,
            "maxCols": MAX_COLS,
            "charPitch": CHAR_PITCH,
            "linePitch": LINE_PITCH,
            "topMargin": TOP_MARGIN,
            "initialFeed": INITIAL_FEED,
            "maxLines": 26,
        },
        "keys": keys_config,
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    bpy.ops.object.select_all(action='DESELECT')
    def select_tree(obj):
        obj.select_set(True)
        for ch in obj.children:
            select_tree(ch)
    select_tree(root)

    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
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

    glb_size = os.path.getsize(GLB_PATH)
    print(f"TYPEWRITER_FIXED_BUILT | objects={len(mesh_objs)} | tris={total_tris} | glb_bytes={glb_size}")


if __name__ == "__main__":
    main()
