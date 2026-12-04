import bpy
import bmesh
import math
import os
import random
import numpy as np
from mathutils import Vector, Matrix


def _paint_segment(rgba, h_map, r_map, xx, yy, x0, y0, x1, y1, w0, w1, c_base, c_tip, r0, r1, h_scale=0.75):
    S = rgba.shape[0]
    pad = int(max(w0, w1) + 4)
    xmin = max(0, int(min(x0, x1) - pad))
    xmax = min(S, int(max(x0, x1) + pad))
    ymin = max(0, int(min(y0, y1) - pad))
    ymax = min(S, int(max(y0, y1) + pad))
    if xmax <= xmin or ymax <= ymin:
        return

    px = xx[ymin:ymax, xmin:xmax]
    py = yy[ymin:ymax, xmin:xmax]
    vx, vy = x1 - x0, y1 - y0
    len2 = vx * vx + vy * vy + 1e-6
    proj = np.clip(((px - x0) * vx + (py - y0) * vy) / len2, 0.0, 1.0)
    dx = px - (x0 + proj * vx)
    dy = py - (y0 + proj * vy)
    dist = np.sqrt(dx * dx + dy * dy)
    w_here = w0 * (1.0 - proj) + w1 * proj
    mask = dist <= w_here
    if not np.any(mask):
        return

    ridge = 1.0 - np.clip(dist / (w_here + 1e-4), 0.0, 1.0) ** 2
    col = c_base * (1.0 - proj[..., None]) + c_tip * proj[..., None]
    col = col * (0.84 + 0.28 * ridge[..., None])

    sub = rgba[ymin:ymax, xmin:xmax]
    sub[mask, :3] = col[mask]
    sub[mask, 3] = 1.0
    h_map[ymin:ymax, xmin:xmax][mask] = 0.22 + ridge[mask] * h_scale
    r_here = r0 * (1.0 - proj) + r1 * proj
    r_map[ymin:ymax, xmin:xmax][mask] = r_here[mask]


def _paint_broad_leaf(rgba, h_map, r_map, xx, yy, bx, by, ang, length, width, c_base, c_tip):
    """Paints a plump oval-heart broadleaf with a midrib vein from (bx, by) outward."""
    S = rgba.shape[0]
    ux, uy = math.cos(ang), math.sin(ang)
    tx, ty = -uy, ux
    pad = int(length + width + 6)
    xmin = max(0, int(bx - pad))
    xmax = min(S, int(bx + length * max(0.0, ux) + width + 10))
    ymin = max(0, int(by - pad))
    ymax = min(S, int(by + length * max(0.0, uy) + width + 10))
    xmin = max(0, min(xmin, int(bx + length * min(0.0, ux) - width - 8)))
    ymin = max(0, min(ymin, int(by + length * min(0.0, uy) - width - 8)))
    if xmax <= xmin or ymax <= ymin:
        return

    dx = xx[ymin:ymax, xmin:xmax] - bx
    dy = yy[ymin:ymax, xmin:xmax] - by
    u_along = (dx * ux + dy * uy) / max(1e-4, length)
    v_lat = dx * tx + dy * ty
    half_w = width * np.sin(np.clip(u_along, 0.0, 1.0) * math.pi) ** 0.72
    mask = (u_along >= 0.0) & (u_along <= 1.0) & (np.abs(v_lat) <= half_w)
    if not np.any(mask):
        return

    norm_u = np.clip(u_along, 0.0, 1.0)
    vein = np.exp(-((v_lat / (width * 0.10 + 1e-4)) ** 2)) * (1.0 - norm_u * 0.45)
    body = 1.0 - np.clip(np.abs(v_lat) / (half_w + 1e-4), 0.0, 1.0) ** 2
    col = c_base * (1.0 - norm_u[..., None]) + c_tip * norm_u[..., None]
    col = col * (0.82 + 0.24 * body[..., None] + 0.14 * vein[..., None])

    sub = rgba[ymin:ymax, xmin:xmax]
    sub[mask, :3] = col[mask]
    sub[mask, 3] = 1.0
    h_map[ymin:ymax, xmin:xmax][mask] = 0.25 + body[mask] * 0.45 + vein[mask] * 0.30
    r_map[ymin:ymax, xmin:xmax][mask] = 0.30 - norm_u[mask] * 0.08


def generate_plant_textures(tex_dir, fbm_2d, height_to_normal, save_np_image, _write_png_rgba, _load_packed_image):
    os.makedirs(tex_dir, exist_ok=True)
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

    # 1. Weathered Charcoal-Slate Stone Planter Bowl (512x512)
    slate_n1 = fbm_2d(S, octaves=5, base_scale=42, seed=901)
    slate_n2 = fbm_2d(S, octaves=4, base_scale=12, seed=917)
    pores = np.clip((fbm_2d(S, octaves=3, base_scale=6, seed=929) - 0.62) * 3.2, 0.0, 1.0)
    h_slate = np.clip(slate_n1 * 0.62 + slate_n2 * 0.38 - pores * 0.28, 0.0, 1.0)
    c_sl_lo = np.array([0.085, 0.090, 0.098], dtype=np.float32)
    c_sl_hi = np.array([0.235, 0.242, 0.252], dtype=np.float32)
    sl_alb = c_sl_lo * (1.0 - h_slate[..., None]) + c_sl_hi * h_slate[..., None]
    sl_alb *= (1.0 - pores[..., None] * 0.32)
    sl_rough = np.clip(0.58 + (1.0 - h_slate) * 0.24 + pores * 0.10, 0.52, 0.92)
    tex_pot = {
        "albedo": save_np_image("plant_pot_slate_albedo", sl_alb, "sRGB"),
        "roughness": save_np_image("plant_pot_slate_roughness", sl_rough, "Non-Color"),
        "normal": save_np_image("plant_pot_slate_normal", height_to_normal(h_slate, 3.6), "Non-Color"),
    }

    # 2. Moist Peat Potting Soil (256x256)
    SS = 256
    soil_n = fbm_2d(SS, octaves=5, base_scale=18, seed=941)
    c_s_lo = np.array([0.032, 0.024, 0.018], dtype=np.float32)
    c_s_hi = np.array([0.095, 0.070, 0.048], dtype=np.float32)
    soil_alb = c_s_lo * (1.0 - soil_n[..., None]) + c_s_hi * soil_n[..., None]
    soil_rough = np.clip(0.72 + (1.0 - soil_n) * 0.22, 0.65, 0.96)
    tex_soil = {
        "albedo": save_np_image("plant_soil_albedo", soil_alb, "sRGB"),
        "roughness": save_np_image("plant_soil_roughness", soil_rough, "Non-Color"),
        "normal": save_np_image("plant_soil_normal", height_to_normal(soil_n, 4.2), "Non-Color"),
    }

    # 3. Botanical Compound Fern Frond (solid stem down to y=0 + 14 serrated pinnae pairs)
    f_rgba = np.zeros((S, S, 4), dtype=np.float32)
    f_h = np.zeros((S, S), dtype=np.float32)
    f_r = np.full((S, S), 0.36, dtype=np.float32)
    c_stem = np.array([0.065, 0.150, 0.045], dtype=np.float32)

    steps_r = 26
    for s_i in range(steps_r):
        t0, t1 = s_i / steps_r, (s_i + 1) / steps_r
        rx0 = S * 0.5 + math.sin(t0 * 1.9) * 10.0
        ry0 = t0 * (S - 16.0)
        rx1 = S * 0.5 + math.sin(t1 * 1.9) * 10.0
        ry1 = t1 * (S - 16.0)
        w0 = 9.5 * (1.0 - 0.68 * t0)
        w1 = 9.5 * (1.0 - 0.68 * t1)
        _paint_segment(f_rgba, f_h, f_r, xx, yy, rx0, ry0, rx1, ry1, w0, w1, c_stem, c_stem * 1.15, 0.36, 0.32, h_scale=0.85)

    rng_f = random.Random(953)
    for p_i in range(14):
        tp = 0.14 + (p_i / 13.0) * 0.80
        env = math.sin((tp ** 0.72) * math.pi)
        pinna_len = 46.0 + env * 155.0
        rx = S * 0.5 + math.sin(tp * 1.9) * 10.0
        ry = tp * (S - 16.0)
        for side in (-1.0, 1.0):
            ry_s = ry + (5.0 if side > 0 else -5.0)
            ang = (0.28 + (1.0 - tp) * 0.20) * side
            dx_p = side * math.cos(abs(ang)) * pinna_len
            dy_p = math.sin(abs(ang)) * pinna_len * 0.78
            tint = rng_f.uniform(0.88, 1.16)
            c_in = np.array([0.080, 0.215, 0.058], dtype=np.float32) * tint
            c_out = np.array([0.210, 0.390, 0.095], dtype=np.float32) * tint
            _paint_segment(f_rgba, f_h, f_r, xx, yy, rx, ry_s, rx + dx_p, ry_s + dy_p, 11.0 * (0.55 + 0.45 * env), 2.8, c_in, c_out, 0.34, 0.26, h_scale=0.72)
            sub_cnt = max(4, int(pinna_len / 22))
            for k in range(1, sub_cnt):
                tk = k / sub_cnt
                sx = rx + dx_p * tk
                sy = ry_s + dy_p * tk
                lobe_len = (1.0 - tk * 0.65) * 16.0
                for sub_s in (-1.0, 1.0):
                    ls_x = sx + sub_s * 5.5 * (dx_p / (abs(dx_p) + 1e-4))
                    ls_y = sy + sub_s * lobe_len * 0.80
                    _paint_segment(f_rgba, f_h, f_r, xx, yy, sx, sy, ls_x, ls_y, 7.0, 2.2, c_in * 1.05, c_out, 0.32, 0.26, h_scale=0.58)

    fern_path = os.path.join(tex_dir, "plant_fern_albedo.png")
    _write_png_rgba(fern_path, f_rgba)
    tex_fern = {
        "albedo": _load_packed_image("plant_fern_albedo", fern_path, "sRGB"),
        "roughness": save_np_image("plant_fern_roughness", f_r, "Non-Color"),
        "normal": save_np_image("plant_fern_normal", height_to_normal(f_h, 3.0), "Non-Color"),
    }

    # 4. Upright Lush Broadleaf Cottage Plant (512x512 RGBA - sturdy branching stems + plump leaves)
    b_rgba = np.zeros((S, S, 4), dtype=np.float32)
    b_h = np.zeros((S, S), dtype=np.float32)
    b_r = np.full((S, S), 0.34, dtype=np.float32)
    rng_b = random.Random(977)

    # Central + 2 flanking upward stems rooted solidly from y=0
    main_stems = [
        (S * 0.50, 0.0, S * 0.49, S * 0.84, 9.0, 4.0),
        (S * 0.47, 0.0, S * 0.28, S * 0.66, 7.5, 3.2),
        (S * 0.53, 0.0, S * 0.72, S * 0.68, 7.5, 3.2),
    ]
    for sx0, sy0, sx1, sy1, sw0, sw1 in main_stems:
        _paint_segment(b_rgba, b_h, b_r, xx, yy, sx0, sy0, sx1, sy1, sw0, sw1, c_stem, c_stem * 1.2, 0.36, 0.32, h_scale=0.80)

    # 16 lush veined oval-heart leaves attached via petioles to the upright stems
    for i in range(16):
        s_idx = i % 3
        sx0, sy0, sx1, sy1, _, _ = main_stems[s_idx]
        t = 0.26 + (i / 15.0) * 0.70
        px = sx0 + (sx1 - sx0) * t
        py = sy0 + (sy1 - sy0) * t
        side = -1.0 if i % 2 == 0 else 1.0
        ang = math.pi * 0.5 + side * rng_b.uniform(0.28, 0.98)
        pet_len = rng_b.uniform(18.0, 34.0)
        bx = px + math.cos(ang) * pet_len
        by = py + math.sin(ang) * pet_len
        _paint_segment(b_rgba, b_h, b_r, xx, yy, px, py, bx, by, 3.6, 2.4, c_stem, c_stem * 1.2, 0.34, 0.30)

        tint = rng_b.uniform(0.86, 1.18)
        cb0 = np.array([0.085, 0.220, 0.062], dtype=np.float32) * tint
        cb1 = np.array([0.235, 0.405, 0.105], dtype=np.float32) * tint
        _paint_broad_leaf(b_rgba, b_h, b_r, xx, yy, bx, by, ang, rng_b.uniform(86.0, 122.0), rng_b.uniform(36.0, 50.0), cb0, cb1)

    bush_path = os.path.join(tex_dir, "plant_bush_albedo.png")
    _write_png_rgba(bush_path, b_rgba)
    tex_bush = {
        "albedo": _load_packed_image("plant_bush_albedo", bush_path, "sRGB"),
        "roughness": save_np_image("plant_bush_roughness", b_r, "Non-Color"),
        "normal": save_np_image("plant_bush_normal", height_to_normal(b_h, 3.0), "Non-Color"),
    }

    # 5. Ornamental Fountain Grass Fan (44 upright blades springing tightly from y=0 root clump)
    g_rgba = np.zeros((S, S, 4), dtype=np.float32)
    g_h = np.zeros((S, S), dtype=np.float32)
    g_r = np.full((S, S), 0.30, dtype=np.float32)
    rng_g = random.Random(991)
    for _ in range(44):
        rx = S * 0.5 + rng_g.uniform(-22.0, 22.0)
        bh = rng_g.uniform(320.0, 492.0)
        lean = rng_g.uniform(-130.0, 130.0)
        bw = rng_g.uniform(8.5, 14.0)
        tint = rng_g.uniform(0.86, 1.18)
        cg0 = np.array([0.065, 0.175, 0.045], dtype=np.float32) * tint
        cg1 = np.array([0.320, 0.450, 0.120], dtype=np.float32) * tint
        sub_s = 12
        for k in range(sub_s):
            t0, t1 = k / sub_s, (k + 1) / sub_s
            x0 = rx + lean * (t0 ** 1.65)
            y0 = math.sin(t0 * 1.28) * bh
            x1 = rx + lean * (t1 ** 1.65)
            y1 = math.sin(t1 * 1.28) * bh
            w0 = bw * (1.0 - 0.84 * t0)
            w1 = bw * (1.0 - 0.84 * t1)
            cm0 = cg0 * (1.0 - t0) + cg1 * t0
            cm1 = cg0 * (1.0 - t1) + cg1 * t1
            _paint_segment(g_rgba, g_h, g_r, xx, yy, x0, y0, x1, y1, w0, w1, cm0, cm1, 0.34 - 0.08 * t0, 0.34 - 0.08 * t1, h_scale=0.65)

    grass_path = os.path.join(tex_dir, "plant_orn_grass_albedo.png")
    _write_png_rgba(grass_path, g_rgba)
    tex_orn = {
        "albedo": _load_packed_image("plant_orn_grass_albedo", grass_path, "sRGB"),
        "roughness": save_np_image("plant_orn_grass_roughness", g_r, "Non-Color"),
        "normal": save_np_image("plant_orn_grass_normal", height_to_normal(g_h, 3.0), "Non-Color"),
    }

    return {
        "pot_slate": tex_pot,
        "soil": tex_soil,
        "fern": tex_fern,
        "bush": tex_bush,
        "orn_grass": tex_orn,
    }


def _make_cutout_foliage_mat(name, tex_set):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = False
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Coat Weight"].default_value = 0.22
    bsdf.inputs["Coat Roughness"].default_value = 0.24
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_alb = nodes.new("ShaderNodeTexImage")
    t_alb.image = tex_set["albedo"]
    links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(t_alb.outputs["Alpha"], bsdf.inputs["Alpha"])

    t_rgh = nodes.new("ShaderNodeTexImage")
    t_rgh.image = tex_set["roughness"]
    links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nodes.new("ShaderNodeTexImage")
    t_nrm.image = tex_set["normal"]
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.72
    links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def create_plant_materials(plant_tex, mats, make_textured_material):
    mat_pot = make_textured_material("Mat_Plant_Pot_Slate", plant_tex["pot_slate"], normal_strength=0.88, coat=0.08)
    mat_soil = make_textured_material("Mat_Plant_Soil", plant_tex["soil"], normal_strength=0.92)

    mat_stem = bpy.data.materials.get("Mat_Plant_Stem") or bpy.data.materials.new("Mat_Plant_Stem")
    mat_stem.use_nodes = True
    bsdf_s = next(n for n in mat_stem.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_s.inputs["Base Color"].default_value = (0.065, 0.165, 0.048, 1.0)
    bsdf_s.inputs["Roughness"].default_value = 0.44
    bsdf_s.inputs["Coat Weight"].default_value = 0.14

    return {
        "pot": mat_pot,
        "brass": mats["brass"],
        "soil": mat_soil,
        "fern": _make_cutout_foliage_mat("Mat_Plant_Fern_Foliage", plant_tex["fern"]),
        "bush": _make_cutout_foliage_mat("Mat_Plant_Bush_Foliage", plant_tex["bush"]),
        "grass": _make_cutout_foliage_mat("Mat_Plant_Grass_Foliage", plant_tex["orn_grass"]),
        "stem": mat_stem,
    }


def _assign_box_uvs_faces(faces, uv_layer, scale=1.8):
    for f in faces:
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


def _add_lathe_ring_shell(bm, profile, segs, mat_idx, uv_layer, smooth=True):
    rings = []
    for r, z in profile:
        if r <= 1e-4:
            v_ctr = bm.verts.new((0.0, 0.0, z))
            rings.append([v_ctr])
        else:
            ring = []
            for s in range(segs):
                a = (s / segs) * math.pi * 2.0
                ring.append(bm.verts.new((math.cos(a) * r, math.sin(a) * r, z)))
            rings.append(ring)

    new_faces = []
    for k in range(len(rings) - 1):
        r0 = rings[k]
        r1 = rings[k + 1]
        if len(r0) == 1:
            vc = r0[0]
            for s in range(segs):
                f = bm.faces.new((vc, r1[(s + 1) % segs], r1[s]))
                f.material_index = mat_idx
                f.smooth = smooth
                new_faces.append(f)
        elif len(r1) == 1:
            vc = r1[0]
            for s in range(segs):
                f = bm.faces.new((r0[s], r0[(s + 1) % segs], vc))
                f.material_index = mat_idx
                f.smooth = smooth
                new_faces.append(f)
        else:
            for s in range(segs):
                sn = (s + 1) % segs
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.material_index = mat_idx
                f.smooth = smooth
                new_faces.append(f)

    _assign_box_uvs_faces(new_faces, uv_layer, scale=1.9)


def _add_stone_planter(bm, uv_layer, radius=0.215, height=0.295):
    pot_profile = [
        (0.0, 0.008),
        (radius * 0.42, 0.008),
        (radius * 0.68, height * 0.16),
        (radius * 0.94, height * 0.44),
        (radius * 1.00, height * 0.68),
        (radius * 0.96, height * 0.94),
        (radius * 0.89, height * 1.00),
        (radius * 0.82, height * 0.84),
    ]
    _add_lathe_ring_shell(bm, pot_profile, segs=18, mat_idx=0, uv_layer=uv_layer, smooth=True)

    ring_z = height * 0.56
    r_in = radius * 1.01
    r_out = radius * 1.08
    rz = 0.015
    brass_profile = [
        (r_in, ring_z - rz),
        (r_out, ring_z - rz),
        (r_out, ring_z + rz),
        (r_in, ring_z + rz),
        (r_in, ring_z - rz),
    ]
    _add_lathe_ring_shell(bm, brass_profile, segs=18, mat_idx=1, uv_layer=uv_layer, smooth=True)

    for f_i in range(3):
        a = f_i * (math.pi * 2.0 / 3.0) + 0.4
        fx = math.cos(a) * radius * 0.58
        fy = math.sin(a) * radius * 0.58
        mat_f = Matrix.Translation((fx, fy, 0.024)) @ Matrix.Diagonal((0.032, 0.032, 0.048, 1.0))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat_f)
        for v in ret["verts"]:
            for f in v.link_faces:
                f.material_index = 1
                f.smooth = True

    soil_profile = [
        (0.0, height * 0.88),
        (radius * 0.48, height * 0.86),
        (radius * 0.84, height * 0.82),
    ]
    _add_lathe_ring_shell(bm, soil_profile, segs=14, mat_idx=2, uv_layer=uv_layer, smooth=True)


def _add_rooted_stems(bm, mat_idx, count, z_base=0.18, height_range=(0.24, 0.40), spread=0.11, radius=0.009, seed=7):
    """Builds solid curved 3D stems rooted deep inside the soil mound rising into the leaf crown."""
    rng = random.Random(seed)
    segs = 5
    steps = 4
    for i in range(count):
        az = (i / count) * math.pi * 2.0 + rng.uniform(-0.22, 0.22)
        r0 = rng.uniform(0.01, 0.065)
        h = rng.uniform(*height_range)
        dir_r = Vector((math.cos(az), math.sin(az), 0.0))
        tilt = rng.uniform(0.04, spread)

        rings = []
        for s_i in range(steps + 1):
            t = s_i / steps
            rad_tube = radius * (1.0 - 0.55 * t)
            center = dir_r * (r0 + tilt * (t ** 1.35)) + Vector((0.0, 0.0, z_base + h * t))
            ring = []
            for k in range(segs):
                a = (k / segs) * math.pi * 2.0
                off = Vector((math.cos(a) * rad_tube, math.sin(a) * rad_tube, 0.0))
                ring.append(bm.verts.new(center + off))
            rings.append(ring)

        for s_i in range(steps):
            c0, c1 = rings[s_i], rings[s_i + 1]
            for k in range(segs):
                kn = (k + 1) % segs
                f = bm.faces.new((c0[k], c0[kn], c1[kn], c1[k]))
                f.material_index = mat_idx
                f.smooth = True


def _add_arched_strip(bm, uv_layer, mat_idx, az, rad_start, z_start, length, width, arch_drop, tilt_out, segs_v=5, u_range=(0.0, 1.0), v_range=(0.0, 1.0), roll=0.0):
    dir_r = Vector((math.cos(az), math.sin(az), 0.0))
    dir_t = Vector((-math.sin(az), math.cos(az), 0.0))
    up_v = Vector((0.0, 0.0, 1.0))

    grid = []
    for iv in range(segs_v + 1):
        t = iv / segs_v
        v_uv = v_range[0] + (v_range[1] - v_range[0]) * t
        r_dist = rad_start + math.sin(t * tilt_out) * length
        z_cur = z_start + math.cos(t * tilt_out * 0.72) * length * 0.78 - (t ** 2.0) * arch_drop
        center = dir_r * r_dist + up_v * z_cur

        row = []
        for iu in range(3):
            u_norm = iu / 2.0
            u_uv = u_range[0] + (u_range[1] - u_range[0]) * u_norm
            off_lat = (u_norm - 0.5) * width
            cup = abs(u_norm - 0.5) * 0.018
            pos = center + dir_t * off_lat + up_v * (cup + (u_norm - 0.5) * roll)
            row.append((bm.verts.new(pos), u_uv, v_uv))
        grid.append(row)

    for iv in range(segs_v):
        for iu in range(2):
            v00, u00, vv00 = grid[iv][iu]
            v10, u10, vv10 = grid[iv][iu + 1]
            v11, u11, vv11 = grid[iv + 1][iu + 1]
            v01, u01, vv01 = grid[iv + 1][iu]
            f = bm.faces.new((v00, v10, v11, v01))
            f.material_index = mat_idx
            f.smooth = True
            f.loops[0][uv_layer].uv = (u00, vv00)
            f.loops[1][uv_layer].uv = (u10, vv10)
            f.loops[2][uv_layer].uv = (u11, vv11)
            f.loops[3][uv_layer].uv = (u01, vv01)


def _finalize_plant_mesh(name, bm, mats_list):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    for m in mats_list:
        mesh.materials.append(m)
    return mesh


def _build_fern_mesh(plant_mats):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    _add_stone_planter(bm, uv_layer, radius=0.22, height=0.29)
    _add_rooted_stems(bm, mat_idx=4, count=14, z_base=0.18, height_range=(0.16, 0.23), spread=0.09, radius=0.0085, seed=105)

    rng = random.Random(101)
    # 3 lush upright tiers anchored deep in soil mound (z_start = 0.19)
    tiers = [
        (10, 0.02, 0.19, 0.44, 0.25, 0.13, 0.96),
        (8, 0.01, 0.20, 0.42, 0.23, 0.08, 0.74),
        (6, 0.00, 0.21, 0.38, 0.20, 0.04, 0.48),
    ]
    for cnt, r0, z0, length, width, drop, tilt in tiers:
        for i in range(cnt):
            az = (i / cnt) * math.pi * 2.0 + rng.uniform(-0.18, 0.18) + cnt * 0.2
            _add_arched_strip(
                bm, uv_layer, 3, az,
                rad_start=r0, z_start=z0,
                length=length * rng.uniform(0.92, 1.12),
                width=width * rng.uniform(0.92, 1.10),
                arch_drop=drop, tilt_out=tilt, segs_v=5,
                roll=rng.uniform(-0.022, 0.022),
            )
    return _finalize_plant_mesh("Mesh_Plant_Fern", bm, [plant_mats["pot"], plant_mats["brass"], plant_mats["soil"], plant_mats["fern"], plant_mats["stem"]])


def _build_bush_mesh(plant_mats):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    _add_stone_planter(bm, uv_layer, radius=0.215, height=0.285)
    _add_rooted_stems(bm, mat_idx=4, count=12, z_base=0.18, height_range=(0.18, 0.25), spread=0.10, radius=0.011, seed=205)

    rng = random.Random(202)
    # Upright regular bushy foliage clusters springing cleanly out of rooted stems
    tiers = [
        (9, 0.02, 0.19, 0.42, 0.32, 0.11, 0.92),
        (7, 0.01, 0.20, 0.44, 0.30, 0.07, 0.65),
        (5, 0.00, 0.21, 0.42, 0.28, 0.04, 0.38),
    ]
    for cnt, r0, z0, length, width, drop, tilt in tiers:
        for i in range(cnt):
            az = (i / cnt) * math.pi * 2.0 + rng.uniform(-0.20, 0.20) + cnt * 0.35
            _add_arched_strip(
                bm, uv_layer, 3, az,
                rad_start=r0, z_start=z0,
                length=length * rng.uniform(0.92, 1.12),
                width=width * rng.uniform(0.92, 1.10),
                arch_drop=drop, tilt_out=tilt, segs_v=4,
                roll=rng.uniform(-0.024, 0.024),
            )
    return _finalize_plant_mesh("Mesh_Plant_Bush", bm, [plant_mats["pot"], plant_mats["brass"], plant_mats["soil"], plant_mats["bush"], plant_mats["stem"]])


def _build_orn_grass_mesh(plant_mats):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    _add_stone_planter(bm, uv_layer, radius=0.22, height=0.29)
    _add_rooted_stems(bm, mat_idx=4, count=16, z_base=0.18, height_range=(0.15, 0.22), spread=0.075, radius=0.0075, seed=305)

    rng = random.Random(303)
    # Tightly rooted upright grass crown springing straight out of soil mound (zero umbrella float)
    rings = [
        (10, 0.015, 0.19, 0.48, 0.28, 0.12, 0.88),
        (7, 0.008, 0.20, 0.50, 0.25, 0.08, 0.64),
        (5, 0.000, 0.20, 0.48, 0.22, 0.04, 0.38),
    ]
    for cnt, r0, z0, length, width, drop, tilt in rings:
        for i in range(cnt):
            az = (i / cnt) * math.pi * 2.0 + rng.uniform(-0.16, 0.16) + cnt * 0.3
            _add_arched_strip(
                bm, uv_layer, 3, az,
                rad_start=r0, z_start=z0,
                length=length * rng.uniform(0.92, 1.12),
                width=width * rng.uniform(0.92, 1.10),
                arch_drop=drop, tilt_out=tilt, segs_v=4,
                roll=rng.uniform(-0.02, 0.02),
            )
    return _finalize_plant_mesh("Mesh_Plant_Grass", bm, [plant_mats["pot"], plant_mats["brass"], plant_mats["soil"], plant_mats["grass"], plant_mats["stem"]])


def build_sill_plants(props_parent, mats, plant_mats):
    m_fern = _build_fern_mesh(plant_mats)
    m_bush = _build_bush_mesh(plant_mats)
    m_grass = _build_orn_grass_mesh(plant_mats)

    # 11 upright, stemmed regular cottage plants filling the entire oak window sill (Z=0.54)
    placements = [
        ("Sill_Plant_0", m_fern, (-2.72, 3.36, 0.54), 1.08, 0.35),
        ("Sill_Plant_1", m_bush, (-2.15, 3.24, 0.54), 1.08, -0.20),
        ("Sill_Plant_2", m_grass, (-1.62, 3.44, 0.54), 1.04, 1.10),
        ("Sill_Plant_3", m_fern, (-1.08, 3.24, 0.54), 1.00, -0.85),
        ("Sill_Plant_4", m_bush, (-0.56, 3.36, 0.54), 0.98, 0.30),
        ("Sill_Plant_5", m_grass, (0.02, 3.46, 0.54), 1.06, 0.75),
        ("Sill_Plant_6", m_fern, (0.58, 3.26, 0.54), 1.02, -1.25),
        ("Sill_Plant_7", m_bush, (1.12, 3.34, 0.54), 1.00, 0.45),
        ("Sill_Plant_8", m_grass, (1.66, 3.28, 0.54), 1.06, -0.50),
        ("Sill_Plant_9", m_fern, (2.04, 3.52, 0.54), 0.94, 1.40),
        ("Sill_Plant_10", m_bush, (2.84, 3.32, 0.54), 1.04, -0.35),
    ]

    for obj_name, mesh, loc, sc, rot_z in placements:
        obj = bpy.data.objects.new(obj_name, mesh)
        obj.location = loc
        obj.scale = (sc, sc, sc)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        bpy.context.collection.objects.link(obj)
        obj.parent = props_parent
