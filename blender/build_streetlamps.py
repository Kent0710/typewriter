import bpy
import bmesh
import math
import numpy as np
from mathutils import Vector, Matrix


def generate_streetlamp_textures(fbm_2d, height_to_normal, save_np_image):
    S = 512
    y_g, x_g = np.mgrid[0:S, 0:S].astype(np.float32) / S

    # 1. Hand-Forged Aged Cast Iron with faint verdigris/rust patina
    iron_n = fbm_2d(S, octaves=4, base_scale=28, seed=401)
    patina = np.clip((fbm_2d(S, octaves=3, base_scale=44, seed=419) - 0.62) * 3.0, 0.0, 1.0)
    i_lo = np.array([0.04, 0.042, 0.046], dtype=np.float32)
    i_hi = np.array([0.115, 0.118, 0.128], dtype=np.float32)
    iron_alb = i_lo * (1.0 - iron_n[..., None]) + i_hi * iron_n[..., None]
    iron_alb += patina[..., None] * np.array([0.06, 0.035, 0.02], dtype=np.float32)
    iron_rough = np.clip(0.26 + (1.0 - iron_n) * 0.36 + patina * 0.14, 0.22, 0.72)
    tex_iron = {
        "albedo": save_np_image("lamp_aged_iron_albedo", iron_alb, "sRGB"),
        "roughness": save_np_image("lamp_aged_iron_roughness", iron_rough, "Non-Color"),
        "normal": save_np_image("lamp_aged_iron_normal", height_to_normal(iron_n, 3.4), "Non-Color"),
    }

    # 2. Seeded Amber Lantern Glass (bright golden core + wavy bubble texture + soot top)
    glass_wavy = fbm_2d(S, octaves=4, base_scale=36, seed=433)
    bubbles = np.clip((fbm_2d(S, octaves=3, base_scale=12, seed=449) - 0.68) * 3.5, 0.0, 1.0)
    dist_c = np.sqrt(((x_g - 0.5) * 1.4) ** 2 + ((y_g - 0.45) * 1.1) ** 2)
    flame_glow = np.exp(-(dist_c ** 2) * 3.8)
    soot_top = np.clip((y_g - 0.72) * 3.2, 0.0, 0.75)

    c_core = np.array([1.0, 0.84, 0.48], dtype=np.float32)
    c_edge = np.array([0.82, 0.38, 0.08], dtype=np.float32)
    glass_alb = c_edge * (1.0 - flame_glow[..., None]) + c_core * flame_glow[..., None]
    glass_alb *= (0.86 + 0.22 * glass_wavy[..., None]) * (1.0 - soot_top[..., None] * 0.65)
    glass_h = np.clip(glass_wavy * 0.65 + bubbles * 0.35, 0.0, 1.0)
    glass_rough = np.clip(0.14 + bubbles * 0.24 + soot_top * 0.35, 0.12, 0.68)
    tex_glass = {
        "albedo": save_np_image("lantern_seeded_glass_albedo", glass_alb, "sRGB"),
        "roughness": save_np_image("lantern_seeded_glass_roughness", glass_rough, "Non-Color"),
        "normal": save_np_image("lantern_seeded_glass_normal", height_to_normal(glass_h, 2.8), "Non-Color"),
    }

    # 3. Rain-Slicked Medieval Cobblestones (glossy wet stone crowns vs rough damp mortar)
    cob_n = fbm_2d(S, octaves=4, base_scale=36, seed=461)
    rows = 8.0
    cols = 6.0
    rid = np.floor(y_g * rows)
    cu = (x_g * cols + 0.5 * (rid % 2) + (cob_n - 0.5) * 0.12) % 1.0
    cv = (y_g * rows + (cob_n - 0.5) * 0.10) % 1.0
    dx = np.abs(cu - 0.5) * 2.0
    dy = np.abs(cv - 0.5) * 2.0
    stone_dome = np.clip(1.0 - np.sqrt(dx * dx + dy * dy) * 0.92, 0.0, 1.0)
    stone_mask = np.clip(stone_dome / 0.22, 0.0, 1.0)
    cid = np.floor((x_g * cols + 0.5 * (rid % 2)) % cols) + rid * 7.0
    ctone = 0.80 + 0.34 * np.sin(cid * 2.3 + 0.4)
    cob_h = np.clip(stone_mask * (0.45 + 0.40 * stone_dome + 0.15 * cob_n), 0.0, 1.0)

    cm_mortar = np.array([0.07, 0.075, 0.08], dtype=np.float32)
    cm_a = np.array([0.14, 0.15, 0.17], dtype=np.float32)
    cm_b = np.array([0.24, 0.23, 0.22], dtype=np.float32)
    c_blk = (cm_a * (1.0 - cob_n[..., None]) + cm_b * cob_n[..., None]) * ctone[..., None]
    cob_alb = cm_mortar * (1.0 - stone_mask[..., None]) + c_blk * stone_mask[..., None]
    # Wet rain puddles & slick stone crowns
    cob_rough = np.clip(0.76 * (1.0 - stone_mask) + (0.14 + 0.18 * (1.0 - stone_dome)) * stone_mask, 0.12, 0.85)
    tex_cobble = {
        "albedo": save_np_image("village_cobble_wet_albedo", cob_alb, "sRGB"),
        "roughness": save_np_image("village_cobble_wet_roughness", cob_rough, "Non-Color"),
        "normal": save_np_image("village_cobble_wet_normal", height_to_normal(cob_h, 5.0), "Non-Color"),
    }

    return {"iron": tex_iron, "glass": tex_glass, "cobble": tex_cobble}


def create_streetlamp_materials(lamp_tex, mats, make_textured_material):
    mat_iron = make_textured_material("Mat_Lamp_Iron", lamp_tex["iron"], metallic=0.88, normal_strength=0.85, coat=0.20)

    # Seeded glowing lantern glass
    mat_glass = bpy.data.materials.get("Mat_Lantern_Glass_Glow") or bpy.data.materials.new("Mat_Lantern_Glass_Glow")
    mat_glass.use_nodes = True
    nt = mat_glass.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Emission Strength"].default_value = 5.4
    bsdf.inputs["Coat Weight"].default_value = 0.45
    bsdf.inputs["Coat Roughness"].default_value = 0.10
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_alb = nodes.new("ShaderNodeTexImage")
    t_alb.image = lamp_tex["glass"]["albedo"]
    links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(t_alb.outputs["Color"], bsdf.inputs["Emission Color"])

    t_rgh = nodes.new("ShaderNodeTexImage")
    t_rgh.image = lamp_tex["glass"]["roughness"]
    links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nodes.new("ShaderNodeTexImage")
    t_nrm.image = lamp_tex["glass"]["normal"]
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.65
    links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    mat_cobble = make_textured_material(
        "Mat_Village_Cobble_Wet",
        lamp_tex["cobble"],
        normal_strength=0.95,
        coat=0.38,
    )
    bsdf_cob = next(n for n in mat_cobble.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_cob.inputs["Coat Roughness"].default_value = 0.14

    return {
        "iron": mat_iron,
        "brass": mats["brass"],
        "glass": mat_glass,
        "cobble": mat_cobble,
    }


def _build_streetlamp_mesh(lamp_mats, apply_box_uvs):
    bm = bmesh.new()

    def add_cyl(z0, z1, r0, r1, segs, mat_idx):
        h = z1 - z0
        ret = bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=segs,
            radius1=r0, radius2=r1, depth=h,
            matrix=Matrix.Translation((0, 0, z0 + h * 0.5))
        )
        for v in ret["verts"]:
            for f in v.link_faces:
                f.material_index = mat_idx

    # Stepped octagonal plinth base & molding collar (slot 0 = iron)
    add_cyl(0.0, 0.24, 0.22, 0.19, 8, 0)
    add_cyl(0.24, 0.44, 0.17, 0.12, 8, 0)
    add_cyl(0.44, 0.52, 0.135, 0.11, 10, 0)

    # Tapered fluted cast-iron post + decorative mid-ring
    add_cyl(0.52, 1.45, 0.085, 0.068, 10, 0)
    add_cyl(1.45, 1.54, 0.095, 0.095, 10, 1)  # brass accent collar
    add_cyl(1.54, 2.52, 0.068, 0.052, 10, 0)

    # Horizontal lamplighter crossbar at Z = 2.18
    ret_bar = bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0, 0, 2.18)) @ Matrix.Diagonal((0.46, 0.036, 0.036, 1.0))
    )
    for v in ret_bar["verts"]:
        for f in v.link_faces:
            f.material_index = 0

    # Brass lower lantern cradle & collar (slot 1 = brass)
    add_cyl(2.50, 2.60, 0.09, 0.15, 6, 1)

    # Tapered hexagonal glowing seeded glass lantern core (slot 2 = glass_glow)
    add_cyl(2.60, 3.06, 0.145, 0.215, 6, 2)

    # 6 slender wrought-iron corner cage ribs (slot 0 = iron)
    for k in range(6):
        ang = (k / 6.0) * math.pi * 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = Vector((ca * 0.155, sa * 0.155, 2.58))
        p1 = Vector((ca * 0.228, sa * 0.228, 3.08))
        mid = 0.5 * (p0 + p1)
        vec = p1 - p0
        rot = vec.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        ret_rib = bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation(mid) @ rot @ Matrix.Diagonal((0.022, 0.022, vec.length + 0.02, 1.0))
        )
        for v in ret_rib["verts"]:
            for f in v.link_faces:
                f.material_index = 0

    # Stepped hexagonal iron cap hood, vented crown & spire finial
    add_cyl(3.06, 3.24, 0.25, 0.10, 6, 0)
    add_cyl(3.24, 3.34, 0.07, 0.05, 6, 1)
    add_cyl(3.34, 3.48, 0.035, 0.006, 6, 0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    apply_box_uvs(bm, scale=0.85)

    mesh = bpy.data.meshes.new("Mesh_Medieval_Streetlamp")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.materials.append(lamp_mats["iron"])
    mesh.materials.append(lamp_mats["brass"])
    mesh.materials.append(lamp_mats["glass"])
    return mesh


def build_realistic_streetlamps(ext_parent, lamp_mats, apply_box_uvs, make_empty):
    lamp_mesh = _build_streetlamp_mesh(lamp_mats, apply_box_uvs)

    placements = [
        ("Outside_Lamp_0", (-2.15, 9.4, -0.82), 0.96, 0.25),
        ("Outside_Lamp_1", (2.10, 9.8, -0.82), 0.96, -0.25),
        ("Outside_Lamp_2", (-5.40, 11.4, -0.85), 0.94, 0.35),
        ("Outside_Lamp_3", (5.50, 11.8, -0.85), 0.94, -0.35),
        ("Outside_Lamp_4", (-0.85, 15.6, -0.65), 0.90, 0.08),
    ]

    for idx, (name, loc, sc, rot_z) in enumerate(placements):
        obj = bpy.data.objects.new(name, lamp_mesh)
        obj.location = loc
        obj.scale = (sc, sc, sc)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        bpy.context.collection.objects.link(obj)
        obj.parent = ext_parent

        # Lantern center marker for Three.js atmospheric mist halos
        make_empty(f"Lamp_Glow_{idx}", location=(0.0, 0.0, 2.86), parent=obj)
