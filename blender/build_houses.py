import bpy
import bmesh
import math
import numpy as np
from mathutils import Vector, Matrix, Euler


def generate_house_textures(fbm_2d, height_to_normal, save_np_image):
    S = 512
    y_g, x_g = np.mgrid[0:S, 0:S].astype(np.float32) / S

    # 1. Weathered Blue-Charcoal Slate Roof Tiles
    slate_n = fbm_2d(S, octaves=4, base_scale=48, seed=311)
    rows = 8.0
    cols = 6.0
    r_id = np.floor(y_g * rows)
    u_sh = (x_g * cols + 0.5 * (r_id % 2)) % 1.0
    v_sh = (y_g * rows) % 1.0
    # Slight chipped bottom edge
    chip = (slate_n - 0.5) * 0.08
    lap_shadow = np.clip((v_sh + chip) / 0.14, 0.0, 1.0)
    side_gap = np.clip(np.minimum(u_sh, 1.0 - u_sh) / 0.04, 0.0, 1.0)
    tile_id = np.floor((x_g * cols + 0.5 * (r_id % 2)) % cols) + r_id * 7.0
    tile_var = 0.84 + 0.28 * np.sin(tile_id * 2.1 + 0.5)
    slate_h = np.clip(lap_shadow * side_gap * (0.5 + 0.5 * slate_n) + (1.0 - v_sh) * 0.25, 0.0, 1.0)
    c_sl_a = np.array([0.11, 0.13, 0.17], dtype=np.float32)
    c_sl_b = np.array([0.21, 0.24, 0.29], dtype=np.float32)
    slate_alb = (c_sl_a * (1.0 - slate_n[..., None]) + c_sl_b * slate_n[..., None]) * tile_var[..., None]
    slate_alb *= (0.45 + 0.55 * (lap_shadow * side_gap)[..., None])
    moss = np.clip((0.35 - lap_shadow) * slate_n * 2.0, 0.0, 0.45)[..., None] * np.array([0.07, 0.15, 0.05], dtype=np.float32)
    slate_alb += moss
    slate_rough = np.clip(0.24 + (1.0 - slate_h) * 0.34, 0.22, 0.65)
    tex_slate = {
        "albedo": save_np_image("roof_slate_albedo", slate_alb, "sRGB"),
        "roughness": save_np_image("roof_slate_roughness", slate_rough, "Non-Color"),
        "normal": save_np_image("roof_slate_normal", height_to_normal(slate_h, 4.2), "Non-Color"),
    }

    # 2. Hand-Split Cedar / Umber Wood Shingles
    shing_grain = fbm_2d(S, octaves=4, base_scale=24, seed=331, stretch_x=0.35, stretch_y=2.4)
    sh_rows = 7.0
    sh_cols = 5.0
    sr_id = np.floor(y_g * sh_rows)
    su = (x_g * sh_cols + 0.5 * (sr_id % 2)) % 1.0
    sv = (y_g * sh_rows) % 1.0
    s_lap = np.clip((sv + (shing_grain - 0.5) * 0.10) / 0.15, 0.0, 1.0)
    s_gap = np.clip(np.minimum(su, 1.0 - su) / 0.045, 0.0, 1.0)
    s_var = 0.82 + 0.30 * np.sin((np.floor((x_g * sh_cols + 0.5 * (sr_id % 2)) % sh_cols) + sr_id * 5.0) * 1.7)
    shing_h = np.clip(s_lap * s_gap * (0.45 + 0.55 * shing_grain) + (1.0 - sv) * 0.22, 0.0, 1.0)
    c_sh_a = np.array([0.16, 0.095, 0.058], dtype=np.float32)
    c_sh_b = np.array([0.30, 0.185, 0.115], dtype=np.float32)
    shing_alb = (c_sh_a * (1.0 - shing_grain[..., None]) + c_sh_b * shing_grain[..., None]) * s_var[..., None]
    shing_alb *= (0.45 + 0.55 * (s_lap * s_gap)[..., None])
    shing_rough = np.clip(0.30 + (1.0 - shing_h) * 0.36, 0.26, 0.72)
    tex_shingle = {
        "albedo": save_np_image("roof_shingle_albedo", shing_alb, "sRGB"),
        "roughness": save_np_image("roof_shingle_roughness", shing_rough, "Non-Color"),
        "normal": save_np_image("roof_shingle_normal", height_to_normal(shing_h, 4.0), "Non-Color"),
    }

    # 3. Exterior Wattle-and-Daub Weathered Lime Plaster
    hp_broad = fbm_2d(S, octaves=4, base_scale=88, seed=347)
    hp_streak = fbm_2d(S, octaves=4, base_scale=28, seed=359, stretch_x=0.4, stretch_y=2.6)
    hp_h = np.clip(hp_broad * 0.65 + hp_streak * 0.35, 0.0, 1.0)
    hp_lo = np.array([0.38, 0.32, 0.23], dtype=np.float32)
    hp_hi = np.array([0.66, 0.58, 0.45], dtype=np.float32)
    hp_alb = hp_lo * (1.0 - hp_h[..., None]) + hp_hi * hp_h[..., None]
    hp_alb *= (0.85 + 0.18 * hp_streak[..., None])
    hp_rough = np.clip(0.72 + (1.0 - hp_h) * 0.22, 0.64, 0.96)
    tex_plaster = {
        "albedo": save_np_image("house_plaster_albedo", hp_alb, "sRGB"),
        "roughness": save_np_image("house_plaster_roughness", hp_rough, "Non-Color"),
        "normal": save_np_image("house_plaster_normal", height_to_normal(hp_h, 3.0), "Non-Color"),
    }

    # 4. Rough-Hewn Medieval Fieldstone / Rubble Masonry
    st_n = fbm_2d(S, octaves=4, base_scale=44, seed=373)
    st_fine = fbm_2d(S, octaves=3, base_scale=10, seed=389)
    cr = 6.0
    cc = 4.0
    cid = np.floor(y_g * cr)
    cu = (x_g * cc + 0.45 * (cid % 2) + (st_n - 0.5) * 0.14) % 1.0
    cv = (y_g * cr + (st_n - 0.5) * 0.12) % 1.0
    c_edge = np.minimum(np.minimum(cu, 1.0 - cu) * 1.6, np.minimum(cv, 1.0 - cv))
    c_mask = np.clip(c_edge / 0.08, 0.0, 1.0)
    c_id = np.floor((x_g * cc + 0.45 * (cid % 2)) % cc) + cid * 5.0
    c_tone = 0.80 + 0.34 * np.sin(c_id * 2.4 + 0.8)
    cob_h = np.clip(c_mask * (0.50 + 0.50 * st_fine), 0.0, 1.0)
    c_m = np.array([0.12, 0.115, 0.105], dtype=np.float32)
    c_sa = np.array([0.25, 0.24, 0.22], dtype=np.float32)
    c_sb = np.array([0.39, 0.36, 0.31], dtype=np.float32)
    c_blk = (c_sa * (1.0 - st_n[..., None]) + c_sb * st_n[..., None]) * c_tone[..., None]
    cob_alb = c_m * (1.0 - c_mask[..., None]) + c_blk * c_mask[..., None]
    cob_rough = np.clip(0.42 + (1.0 - cob_h) * 0.42, 0.36, 0.90)
    tex_stone = {
        "albedo": save_np_image("house_cobble_stone_albedo", cob_alb, "sRGB"),
        "roughness": save_np_image("house_cobble_stone_roughness", cob_rough, "Non-Color"),
        "normal": save_np_image("house_cobble_stone_normal", height_to_normal(cob_h, 4.8), "Non-Color"),
    }

    return {
        "slate": tex_slate,
        "shingle": tex_shingle,
        "plaster": tex_plaster,
        "stone": tex_stone,
    }


def create_house_materials(house_tex, mats, make_textured_material, make_solid_material):
    return {
        "stone": make_textured_material("Mat_House_Stone", house_tex["stone"], normal_strength=0.90),
        "plaster": make_textured_material("Mat_House_Plaster", house_tex["plaster"], normal_strength=0.68),
        "oak": mats["oak"],
        "slate": make_textured_material("Mat_Roof_Slate", house_tex["slate"], normal_strength=0.88, coat=0.20),
        "shingle": make_textured_material("Mat_Roof_Shingle", house_tex["shingle"], normal_strength=0.85, coat=0.16),
        "glow": make_solid_material(
            "Mat_Village_Window_Glow",
            (1.0, 0.72, 0.28),
            roughness=0.18,
            emission=(1.0, 0.68, 0.22),
            emission_strength=3.8,
        ),
    }


# ---------------------------------------------------------------------------
# Multi-Material BMesh Building Helpers (slots: 0=stone,1=plaster,2=oak,3=slate,4=shingle,5=glow)
# ---------------------------------------------------------------------------
def _box(bm, center, size, mat_idx, rot_euler=(0, 0, 0), bevel=0.0):
    sx, sy, sz = size
    cx, cy, cz = center
    rot = Euler(rot_euler, 'XYZ').to_matrix().to_4x4()
    mat = Matrix.Translation((cx, cy, cz)) @ rot @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    faces = list({f for v in verts for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    if bevel > 0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1, affect='EDGES', clamp_overlap=True)
    return verts


def _gable_prism(bm, center_xy, z_base, width, depth, ridge_h, mat_wall, mat_roof, eave=0.22, roof_thick=0.12, gable_axis='X'):
    """Adds triangular gable infill walls + overhanging pitched roof slabs + bargeboards."""
    cx, cy = center_xy
    if gable_axis == 'X':
        # Gable faces -Y / +Y, slope runs along X
        hw = width * 0.5
        hd = depth * 0.5
        for side_y in (-hd, hd):
            v0 = bm.verts.new((cx - hw, cy + side_y, z_base))
            v1 = bm.verts.new((cx + hw, cy + side_y, z_base))
            v2 = bm.verts.new((cx, cy + side_y, z_base + ridge_h))
            f = bm.faces.new((v0, v1, v2) if side_y < 0 else (v1, v0, v2))
            f.material_index = mat_wall
        # Two pitched roof slopes
        slope_len = math.sqrt(hw ** 2 + ridge_h ** 2) + eave
        ang = math.atan2(ridge_h, hw)
        for sx in (-1, 1):
            mx = cx + sx * (hw * 0.5 + eave * 0.25 * math.cos(ang))
            mz = z_base + ridge_h * 0.5 - eave * 0.25 * math.sin(ang) + roof_thick * 0.45
            _box(bm, (mx, cy, mz), (slope_len, depth + eave * 2.0, roof_thick), mat_roof, rot_euler=(0, sx * ang, 0), bevel=0.015)
        # Ridge beam cap & front/back dark oak bargeboards
        _box(bm, (cx, cy, z_base + ridge_h + roof_thick * 0.5), (0.14, depth + eave * 2.05, 0.14), mat_roof, bevel=0.01)
        for sy in (-hd - eave + 0.04, hd + eave - 0.04):
            for sx in (-1, 1):
                mx = cx + sx * (hw * 0.5 + eave * 0.25 * math.cos(ang))
                mz = z_base + ridge_h * 0.5 - eave * 0.25 * math.sin(ang)
                _box(bm, (mx, cy + sy, mz), (slope_len, 0.08, 0.14), 2, rot_euler=(0, sx * ang, 0))
    else:
        # Gable faces -X / +X, slope runs along Y
        hw = width * 0.5
        hd = depth * 0.5
        for side_x in (-hw, hw):
            v0 = bm.verts.new((cx + side_x, cy - hd, z_base))
            v1 = bm.verts.new((cx + side_x, cy + hd, z_base))
            v2 = bm.verts.new((cx + side_x, cy, z_base + ridge_h))
            f = bm.faces.new((v1, v0, v2) if side_x < 0 else (v0, v1, v2))
            f.material_index = mat_wall
        slope_len = math.sqrt(hd ** 2 + ridge_h ** 2) + eave
        ang = math.atan2(ridge_h, hd)
        for sy in (-1, 1):
            my = cy + sy * (hd * 0.5 + eave * 0.25 * math.cos(ang))
            mz = z_base + ridge_h * 0.5 - eave * 0.25 * math.sin(ang) + roof_thick * 0.45
            _box(bm, (cx, my, mz), (width + eave * 2.0, slope_len, roof_thick), mat_roof, rot_euler=(-sy * ang, 0, 0), bevel=0.015)
        _box(bm, (cx, cy, z_base + ridge_h + roof_thick * 0.5), (width + eave * 2.05, 0.14, 0.14), mat_roof, bevel=0.01)


def _add_mullioned_window(bm, center, width, height, facing='-Y'):
    cx, cy, cz = center
    if facing == '-Y':
        _box(bm, (cx, cy - 0.02, cz), (width, 0.05, height), 5)
        _box(bm, (cx, cy - 0.04, cz - height * 0.5 - 0.04), (width + 0.16, 0.12, 0.07), 2)
        for sx in (-1, 0, 1):
            _box(bm, (cx + sx * width * 0.48, cy - 0.045, cz), (0.045, 0.05, height + 0.04), 2)
        for sz in (-1, 0, 1):
            _box(bm, (cx, cy - 0.045, cz + sz * height * 0.48), (width + 0.04, 0.05, 0.045), 2)
    elif facing == '+X':
        _box(bm, (cx + 0.02, cy, cz), (0.05, width, height), 5)
        _box(bm, (cx + 0.04, cy, cz - height * 0.5 - 0.04), (0.12, width + 0.16, 0.07), 2)
        for sy in (-1, 0, 1):
            _box(bm, (cx + 0.045, cy + sy * width * 0.48, cz), (0.05, 0.045, height + 0.04), 2)
        for sz in (-1, 0, 1):
            _box(bm, (cx + 0.045, cy, cz + sz * height * 0.48), (0.05, width + 0.04, 0.045), 2)
    else:  # '-X'
        _box(bm, (cx - 0.02, cy, cz), (0.05, width, height), 5)
        _box(bm, (cx - 0.04, cy, cz - height * 0.5 - 0.04), (0.12, width + 0.16, 0.07), 2)
        for sy in (-1, 0, 1):
            _box(bm, (cx - 0.045, cy + sy * width * 0.48, cz), (0.05, 0.045, height + 0.04), 2)
        for sz in (-1, 0, 1):
            _box(bm, (cx - 0.045, cy, cz + sz * height * 0.48), (0.05, width + 0.04, 0.045), 2)


def _add_chimney(bm, x, y, z0, z_top):
    h = z_top - z0
    _box(bm, (x, y, z0 + h * 0.5), (0.44, 0.44, h), 0, bevel=0.02)
    _box(bm, (x, y, z_top + 0.05), (0.54, 0.54, 0.10), 0, bevel=0.015)
    _box(bm, (x, y, z_top + 0.18), (0.20, 0.20, 0.18), 1)


def _finalize_house_mesh(name, bm, house_mats, apply_box_uvs):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    apply_box_uvs(bm, scale=0.42)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for m_key in ("stone", "plaster", "oak", "slate", "shingle", "glow"):
        mesh.materials.append(house_mats[m_key])
    return mesh


def _build_cottage(house_mats, apply_box_uvs):
    bm = bmesh.new()
    # Stone plinth + plaster body
    _box(bm, (0, 0, 0.25), (2.75, 2.35, 0.50), 0, bevel=0.02)
    _box(bm, (0, 0, 1.20), (2.60, 2.20, 1.40), 1, bevel=0.015)
    # Tudor corner posts, horizontal rails & diagonal braces
    for sx in (-1.28, 1.28):
        for sy in (-1.08, 1.08):
            _box(bm, (sx, sy, 1.20), (0.14, 0.14, 1.44), 2)
    _box(bm, (0, -1.10, 1.88), (2.70, 0.12, 0.12), 2)
    _box(bm, (0, -1.10, 0.52), (2.70, 0.12, 0.12), 2)
    for sx in (-0.85, 0.85):
        _box(bm, (sx, -1.09, 1.20), (0.10, 0.08, 1.32), 2, rot_euler=(0, sx * 0.42, 0))
    # Steep slate roof + gable
    _gable_prism(bm, (0, 0), 1.90, 2.60, 2.20, 1.35, 1, 3, eave=0.24, gable_axis='X')
    # Glowing windows + timber front door
    _add_mullioned_window(bm, (-0.65, -1.10, 1.22), 0.52, 0.58, '-Y')
    _add_mullioned_window(bm, (0.68, -1.10, 1.22), 0.52, 0.58, '-Y')
    _add_mullioned_window(bm, (0.0, -1.10, 2.32), 0.36, 0.38, '-Y')
    _box(bm, (0.02, -1.12, 0.90), (0.44, 0.08, 0.80), 2, bevel=0.01)
    # Side stone chimney (top at (1.35, 0.25, 3.65))
    _add_chimney(bm, 1.32, 0.25, 0.0, 3.45)
    return _finalize_house_mesh("Mesh_House_Cottage", bm, house_mats, apply_box_uvs)


def _build_townhouse(house_mats, apply_box_uvs):
    bm = bmesh.new()
    # Stone ground floor
    _box(bm, (0, 0, 0.65), (2.65, 2.30, 1.30), 0, bevel=0.02)
    # Jettied overhanging Tudor upper story
    _box(bm, (0, -0.10, 1.95), (2.88, 2.55, 1.30), 1, bevel=0.015)
    # Angled oak jetty corbels
    for cx in (-1.15, -0.38, 0.38, 1.15):
        _box(bm, (cx, -1.24, 1.22), (0.12, 0.24, 0.28), 2, rot_euler=(0.45, 0, 0))
    # Tudor framing on upper story
    for sx in (-1.42, 0.0, 1.42):
        _box(bm, (sx, -1.36, 1.95), (0.13, 0.12, 1.34), 2)
    _box(bm, (0, -1.36, 1.32), (2.94, 0.12, 0.12), 2)
    _box(bm, (0, -1.36, 2.58), (2.94, 0.12, 0.12), 2)
    # Shingle gable roof + front dormer
    _gable_prism(bm, (0, -0.10), 2.60, 2.88, 2.55, 1.25, 1, 4, eave=0.22, gable_axis='Y')
    _gable_prism(bm, (0, -0.95), 2.55, 1.10, 0.90, 0.65, 1, 4, eave=0.14, gable_axis='X')
    # Glowing windows (ground + upper + dormer)
    _add_mullioned_window(bm, (-0.55, -1.15, 0.72), 0.72, 0.56, '-Y')
    _box(bm, (0.68, -1.17, 0.55), (0.48, 0.08, 1.05), 2, bevel=0.01)
    _add_mullioned_window(bm, (-0.72, -1.37, 1.98), 0.56, 0.62, '-Y')
    _add_mullioned_window(bm, (0.72, -1.37, 1.98), 0.56, 0.62, '-Y')
    _add_mullioned_window(bm, (0.0, -1.40, 2.82), 0.36, 0.38, '-Y')
    # Rear chimney (top at (-1.05, 0.65, 3.95))
    _add_chimney(bm, -1.05, 0.65, 1.5, 3.75)
    return _finalize_house_mesh("Mesh_House_Townhouse", bm, house_mats, apply_box_uvs)


def _build_tower(house_mats, apply_box_uvs):
    bm = bmesh.new()
    # Tapered stone shaft + corner buttresses
    _box(bm, (0, 0, 1.75), (2.10, 2.10, 3.50), 0, bevel=0.03)
    for sx in (-1.02, 1.02):
        for sy in (-1.02, 1.02):
            _box(bm, (sx, sy, 0.85), (0.34, 0.34, 1.70), 0, bevel=0.02)
    # Stone string course
    _box(bm, (0, 0, 2.25), (2.26, 2.26, 0.14), 0, bevel=0.015)
    # Overhanging timber lookout gallery
    _box(bm, (0, 0, 3.85), (2.36, 2.36, 0.85), 1, bevel=0.015)
    for sx in (-1.16, 1.16):
        for sy in (-1.16, 1.16):
            _box(bm, (sx, sy, 3.85), (0.14, 0.14, 0.90), 2)
    # Pyramidal slate spire
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=4,
        radius1=1.95, radius2=0.06, depth=1.85,
        matrix=Matrix.Translation((0, 0, 5.18)) @ Matrix.Rotation(math.pi / 4.0, 4, 'Z')
    )
    for f in bm.faces:
        if f.calc_center_median().z > 4.25:
            f.material_index = 3
    # Glowing tower windows
    _add_mullioned_window(bm, (0.0, -1.05, 1.45), 0.36, 0.68, '-Y')
    _add_mullioned_window(bm, (0.0, -1.05, 2.85), 0.40, 0.62, '-Y')
    _add_mullioned_window(bm, (0.0, -1.18, 3.88), 0.72, 0.44, '-Y')
    return _finalize_house_mesh("Mesh_House_Tower", bm, house_mats, apply_box_uvs)


def _build_gable(house_mats, apply_box_uvs):
    bm = bmesh.new()
    # Stone lower story + side wing
    _box(bm, (0, 0, 0.65), (2.60, 2.20, 1.30), 0, bevel=0.02)
    _box(bm, (-1.65, 0.15, 0.55), (1.20, 1.75, 1.10), 0, bevel=0.02)
    _gable_prism(bm, (-1.65, 0.15), 1.10, 1.20, 1.75, 0.75, 1, 4, eave=0.18, gable_axis='Y')
    # Main upper timber/plaster gable
    _box(bm, (0, 0, 1.65), (2.62, 2.22, 0.72), 1, bevel=0.015)
    for sx in (-1.29, 0.0, 1.29):
        _box(bm, (sx, -1.10, 1.65), (0.12, 0.10, 0.74), 2)
    _gable_prism(bm, (0, 0), 2.01, 2.62, 2.22, 1.40, 1, 4, eave=0.22, gable_axis='X')
    # Windows & porch door
    _add_mullioned_window(bm, (-0.65, -1.10, 0.75), 0.48, 0.52, '-Y')
    _add_mullioned_window(bm, (0.65, -1.10, 0.75), 0.48, 0.52, '-Y')
    _add_mullioned_window(bm, (0.0, -1.10, 2.45), 0.42, 0.48, '-Y')
    _add_mullioned_window(bm, (-1.65, -0.72, 0.62), 0.42, 0.44, '-Y')
    _box(bm, (0.0, -1.12, 0.52), (0.44, 0.08, 0.96), 2, bevel=0.01)
    _add_chimney(bm, 1.15, 0.35, 0.5, 3.40)
    return _finalize_house_mesh("Mesh_House_Gable", bm, house_mats, apply_box_uvs)


def build_realistic_houses(ext_parent, house_mats, apply_box_uvs, make_empty):
    m_cottage = _build_cottage(house_mats, apply_box_uvs)
    m_townhouse = _build_townhouse(house_mats, apply_box_uvs)
    m_tower = _build_tower(house_mats, apply_box_uvs)
    m_gable = _build_gable(house_mats, apply_box_uvs)

    # Expanded 10-house medieval village terraced along the courtyard & hillside (Moon disc unobstructed)
    placements = [
        ("Outside_House_0", m_cottage, (-5.10, 13.4, -1.10), 0.95, 0.28, (1.32, 0.25, 3.65)),
        ("Outside_House_1", m_tower, (-2.55, 18.2, -0.75), 0.92, 0.12, None),
        ("Outside_House_2", m_townhouse, (4.35, 15.0, -1.15), 0.90, -0.32, (-1.05, 0.65, 3.95)),
        ("Outside_House_3", m_gable, (1.55, 20.4, -0.75), 0.95, -0.18, None),
        ("Outside_House_4", m_townhouse, (-8.35, 15.2, -0.95), 0.96, 0.42, (-1.05, 0.65, 3.95)),
        ("Outside_House_5", m_gable, (-6.80, 20.6, -0.35), 1.04, 0.18, None),
        ("Outside_House_6", m_cottage, (-0.25, 22.8, -0.30), 0.92, -0.08, None),
        ("Outside_House_7", m_cottage, (7.85, 13.8, -1.10), 0.96, -0.44, (1.32, 0.25, 3.65)),
        ("Outside_House_8", m_gable, (7.60, 19.6, -0.55), 1.02, -0.26, None),
        ("Outside_House_9", m_tower, (10.40, 17.8, -0.60), 0.94, -0.35, None),
    ]

    smoke_idx = 0
    for name, mesh, loc, sc, rot_z, chimney_local in placements:
        obj = bpy.data.objects.new(name, mesh)
        obj.location = loc
        obj.scale = (sc, sc, sc)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        bpy.context.collection.objects.link(obj)
        obj.parent = ext_parent

        if chimney_local is not None:
            marker = make_empty(f"Chimney_Smoke_{smoke_idx}", location=chimney_local, parent=obj)
            smoke_idx += 1
