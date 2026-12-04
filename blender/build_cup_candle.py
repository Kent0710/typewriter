import bmesh
import bpy
import math
import numpy as np
from mathutils import Matrix, Vector


def _set_uv_grid(bm, vert_rings, u_vals, v_vals, close_u=True):
    """Creates quad faces across stacked rings and assigns smooth cylinder UVs."""
    uv_layer = bm.loops.layers.uv.verify()
    n_rings = len(vert_rings)
    n_seg = len(vert_rings[0])
    for r in range(n_rings - 1):
        v0 = v_vals[r]
        v1 = v_vals[r + 1]
        ring_a = vert_rings[r]
        ring_b = vert_rings[r + 1]
        n_quads = n_seg if close_u else n_seg - 1
        for i in range(n_quads):
            ni = (i + 1) % n_seg
            u0 = u_vals[i]
            u1 = u_vals[i + 1] if i + 1 < len(u_vals) else 1.0
            try:
                f = bm.faces.new((ring_a[i], ring_a[ni], ring_b[ni], ring_b[i]))
            except ValueError:
                continue
            uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv


def _sweep_tube(bm, points, radii_xy, segs=10, cap_start=True, cap_end=True, v_range=(0.35, 0.65)):
    """Sweeps an oval/circular tube along 3D polyline points with smooth UVs."""
    uv_layer = bm.loops.layers.uv.verify()
    n_pts = len(points)
    rings = []
    up_ref = Vector((0.0, 0.0, 1.0))

    prev_n = None
    for idx, pt in enumerate(points):
        if idx == 0:
            tangent = (points[1] - points[0]).normalized()
        elif idx == n_pts - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[idx + 1] - points[idx - 1]).normalized()

        if prev_n is None:
            ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.dot(up_ref)) > 0.92 else up_ref
            nrm = tangent.cross(ref).normalized()
        else:
            nrm = (prev_n - tangent * prev_n.dot(tangent))
            if nrm.length < 1e-5:
                nrm = tangent.cross(Vector((0.0, 1.0, 0.0))).normalized()
            else:
                nrm.normalize()
        prev_n = nrm
        binrm = tangent.cross(nrm).normalized()

        rx, ry = radii_xy[idx]
        ring = []
        for s in range(segs):
            ang = (2.0 * math.pi * s) / segs
            offset = nrm * (math.cos(ang) * rx) + binrm * (math.sin(ang) * ry)
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    u_vals = [s / segs for s in range(segs + 1)]
    v0_tot, v1_tot = v_range
    v_vals = [v0_tot + (v1_tot - v0_tot) * (idx / max(1, n_pts - 1)) for idx in range(n_pts)]
    _set_uv_grid(bm, rings, u_vals, v_vals, close_u=True)

    if cap_start:
        try:
            f = bm.faces.new(list(reversed(rings[0])))
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, v0_tot)
        except ValueError:
            pass
    if cap_end:
        try:
            f = bm.faces.new(rings[-1])
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, v1_tot)
        except ValueError:
            pass


def generate_cup_candle_textures(fbm_2d, height_to_normal, save_np_image):
    textures = {}

    # 1. Two-Tone Artisan Kiln-Glazed Stoneware Ceramic (512x512)
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / (S - 1)
    n_macro = fbm_2d(S, octaves=5, base_scale=44, seed=401)
    n_fine = fbm_2d(S, octaves=4, base_scale=10, seed=409)
    speck_raw = fbm_2d(S, octaves=3, base_scale=5, seed=419)
    specks = np.clip((speck_raw - 0.69) * 5.2, 0.0, 1.0)
    craze = np.abs(fbm_2d(S, octaves=4, base_scale=18, seed=431) - 0.5) * 2.0
    craze_lines = np.clip((0.065 - craze) * 14.0, 0.0, 1.0)

    # Organic glaze drip line around y_norm ~ 0.21 with pooled tear beads
    drip_wave = (
        0.215
        + 0.032 * np.sin(xx * math.pi * 2.0 * 3.0 + 0.6)
        + 0.022 * np.sin(xx * math.pi * 2.0 * 7.0 - 1.1)
        + 0.026 * (n_macro - 0.5)
    )
    drip_beads = (
        np.exp(-(((xx - 0.18) / 0.028) ** 2)) * 0.068
        + np.exp(-(((xx - 0.52) / 0.024) ** 2)) * 0.055
        + np.exp(-(((xx - 0.81) / 0.032) ** 2)) * 0.075
    )
    drip_line = drip_wave - drip_beads
    glaze_mask = np.clip((yy - drip_line) / 0.022, 0.0, 1.0)
    glaze_mask = glaze_mask * glaze_mask * (3.0 - 2.0 * glaze_mask)

    # Raw terracotta-buff clay base
    clay_lo = np.array([0.36, 0.25, 0.17], dtype=np.float32)
    clay_hi = np.array([0.48, 0.34, 0.24], dtype=np.float32)
    clay_col = clay_lo * (1.0 - n_fine[..., None]) + clay_hi * n_fine[..., None]
    clay_col *= 1.0 - specks[..., None] * 0.45

    # Espresso-umber glaze warming to toasted caramel near lip rim (y ~ 0.62..0.75)
    glaze_dark = np.array([0.11, 0.075, 0.056], dtype=np.float32)
    glaze_mid = np.array([0.23, 0.155, 0.108], dtype=np.float32)
    glaze_rim = np.array([0.39, 0.255, 0.155], dtype=np.float32)
    mottle = np.clip(n_macro * 0.68 + n_fine * 0.32, 0.0, 1.0)
    glaze_col = glaze_dark * (1.0 - mottle[..., None]) + glaze_mid * mottle[..., None]
    rim_band = np.exp(-(((yy - 0.71) / 0.085) ** 2)) * (0.65 + 0.35 * n_macro)
    glaze_col = glaze_col * (1.0 - rim_band[..., None] * 0.72) + glaze_rim * (rim_band[..., None] * 0.72)
    drip_bead_edge = np.exp(-(((yy - drip_line) / 0.016) ** 2)) * 0.28
    glaze_col = glaze_col * (1.0 + drip_bead_edge[..., None])
    glaze_col *= 1.0 - specks[..., None] * 0.28 - craze_lines[..., None] * 0.12

    mug_alb = np.clip(clay_col * (1.0 - glaze_mask[..., None]) + glaze_col * glaze_mask[..., None], 0.0, 1.0)
    mug_rough = np.clip(
        (0.84 - n_fine * 0.08 + specks * 0.06) * (1.0 - glaze_mask)
        + (0.14 + mottle * 0.09 + craze_lines * 0.14) * glaze_mask,
        0.10,
        0.95,
    )
    wheel_ribs = np.sin(yy * 175.0) * 0.09
    mug_h = np.clip(
        0.35
        + n_fine * 0.18 * (1.0 - glaze_mask)
        + (glaze_mask * 0.16 + wheel_ribs * (0.45 + 0.55 * glaze_mask) - craze_lines * 0.10),
        0.0,
        1.0,
    )
    textures["mug_ceramic"] = {
        "albedo": save_np_image("mug_ceramic_albedo", mug_alb, "sRGB"),
        "roughness": save_np_image("mug_ceramic_roughness", mug_rough, "Non-Color"),
        "normal": save_np_image("mug_ceramic_normal", height_to_normal(mug_h, 3.0), "Non-Color"),
    }

    # 2. Hot Coffee / Black Tea with Crema Ring (256x256, radial UVs)
    SL = 256
    yl, xl = np.mgrid[0:SL, 0:SL].astype(np.float32) / (SL - 1)
    rad = np.sqrt((xl - 0.5) ** 2 + (yl - 0.5) ** 2) * 2.0
    ang = np.arctan2(yl - 0.5, xl - 0.5)
    swirl = fbm_2d(SL, octaves=4, base_scale=20, seed=443)
    bubbles = fbm_2d(SL, octaves=3, base_scale=5, seed=457)
    r_warped = rad + (swirl - 0.5) * 0.10 + 0.03 * np.sin(ang * 3.0)

    crema_ring = np.clip((r_warped - 0.66) / 0.24, 0.0, 1.0)
    crema_ring = crema_ring * crema_ring * (3.0 - 2.0 * crema_ring)
    wisp = np.clip((swirl - 0.58) * 2.2 * np.clip(1.0 - rad, 0.0, 1.0), 0.0, 0.45)
    foam_mask = np.clip(crema_ring + wisp, 0.0, 1.0)

    liq_dark = np.array([0.042, 0.018, 0.008], dtype=np.float32)
    crema_lo = np.array([0.36, 0.20, 0.085], dtype=np.float32)
    crema_hi = np.array([0.55, 0.34, 0.165], dtype=np.float32)
    crema_col = crema_lo * (1.0 - bubbles[..., None]) + crema_hi * bubbles[..., None]
    liq_alb = np.clip(liq_dark * (1.0 - foam_mask[..., None]) + crema_col * foam_mask[..., None], 0.0, 1.0)
    liq_rough = np.clip(0.045 * (1.0 - foam_mask) + (0.20 + bubbles * 0.18) * foam_mask, 0.04, 0.42)
    liq_h = np.clip(0.35 + foam_mask * 0.35 + bubbles * foam_mask * 0.25 + np.sin(rad * 42.0) * 0.04, 0.0, 1.0)
    textures["mug_liquid"] = {
        "albedo": save_np_image("mug_liquid_albedo", liq_alb, "sRGB"),
        "roughness": save_np_image("mug_liquid_roughness", liq_rough, "Non-Color"),
        "normal": save_np_image("mug_liquid_normal", height_to_normal(liq_h, 1.8), "Non-Color"),
    }

    # 3. Hand-Poured Ivory-Honey Beeswax (512x512, v=1 at melted top)
    w_macro = fbm_2d(S, octaves=5, base_scale=48, seed=463, stretch_x=0.65, stretch_y=1.9)
    w_streaks = fbm_2d(S, octaves=4, base_scale=22, seed=479, stretch_x=0.25, stretch_y=3.4)
    w_fine = fbm_2d(S, octaves=3, base_scale=8, seed=491)

    wax_lo = np.array([0.74, 0.61, 0.42], dtype=np.float32)
    wax_hi = np.array([0.87, 0.77, 0.58], dtype=np.float32)
    wax_honey = np.array([0.93, 0.77, 0.47], dtype=np.float32)
    wax_mix = np.clip(w_macro * 0.6 + w_streaks * 0.4, 0.0, 1.0)
    wax_alb = wax_lo * (1.0 - wax_mix[..., None]) + wax_hi * wax_mix[..., None]

    top_melt = np.clip((yy - 0.74) / 0.24, 0.0, 1.0)
    top_melt = top_melt * top_melt * (3.0 - 2.0 * top_melt)
    wax_alb = np.clip(wax_alb * (1.0 - top_melt[..., None] * 0.48) + wax_honey * (top_melt[..., None] * 0.48), 0.0, 1.0)

    drip_veins = np.clip((w_streaks - 0.56) * 2.6, 0.0, 1.0)
    wax_rough = np.clip(
        0.46 + (w_fine - 0.5) * 0.14 - drip_veins * 0.16 - top_melt * 0.30,
        0.10,
        0.62,
    )
    wax_h = np.clip(
        0.42 + w_macro * 0.20 + drip_veins * 0.28 + np.sin(yy * 90.0) * 0.05 + w_fine * 0.06,
        0.0,
        1.0,
    )
    textures["candle_wax"] = {
        "albedo": save_np_image("candle_wax_albedo", wax_alb, "sRGB"),
        "roughness": save_np_image("candle_wax_roughness", wax_rough, "Non-Color"),
        "normal": save_np_image("candle_wax_normal", height_to_normal(wax_h, 2.5), "Non-Color"),
    }

    # 4. Burnished & Tarnished Antique Brass (512x512)
    b_patina = fbm_2d(S, octaves=5, base_scale=40, seed=503)
    b_scuff = fbm_2d(S, octaves=4, base_scale=10, seed=509, stretch_x=2.6, stretch_y=0.45)
    tarnish = np.clip((b_patina - 0.44) * 2.1, 0.0, 1.0)
    br_bright = np.array([0.74, 0.56, 0.24], dtype=np.float32)
    br_dark = np.array([0.30, 0.21, 0.09], dtype=np.float32)
    br_alb = br_bright * (1.0 - tarnish[..., None] * 0.72) + br_dark * (tarnish[..., None] * 0.72)
    br_alb *= 0.90 + 0.18 * b_scuff[..., None]
    br_rough = np.clip(0.20 + tarnish * 0.22 + (1.0 - b_scuff) * 0.08, 0.16, 0.52)
    br_h = np.clip(0.5 + np.sin(yy * 220.0) * 0.14 + (b_scuff - 0.5) * 0.28 - tarnish * 0.15, 0.0, 1.0)
    textures["antique_brass"] = {
        "albedo": save_np_image("antique_brass_albedo", np.clip(br_alb, 0.0, 1.0), "sRGB"),
        "roughness": save_np_image("antique_brass_roughness", br_rough, "Non-Color"),
        "normal": save_np_image("antique_brass_normal", height_to_normal(br_h, 2.2), "Non-Color"),
    }

    return textures


def create_cup_candle_materials(cc_textures, base_mats, make_textured_material, make_solid_material):
    return {
        "mug_ceramic": make_textured_material("Mat_Mug_Ceramic", cc_textures["mug_ceramic"], normal_strength=0.72, coat=0.45),
        "mug_liquid": make_textured_material("Mat_Mug_Liquid", cc_textures["mug_liquid"], normal_strength=0.35, coat=0.80),
        "beeswax": make_textured_material("Mat_Beeswax_Real", cc_textures["candle_wax"], normal_strength=0.52, coat=0.22),
        "wick": make_solid_material("Mat_Wick_Charred", (0.04, 0.032, 0.028), metallic=0.0, roughness=0.92),
        "brass": make_textured_material("Mat_Brass_Antique_Real", cc_textures["antique_brass"], metallic=0.90, normal_strength=0.55, coat=0.10),
        "iron": base_mats["iron"],
    }


def build_realistic_mug(props_parent, cc_mats, make_empty, make_mesh_obj):
    mug_grp = make_empty("Stoneware_Mug", location=(-3.20, -1.38, 0.0), rotation=(0.0, 0.0, -0.42), parent=props_parent)

    bm_mug = bmesh.new()
    segs = 40
    u_vals = [i / segs for i in range(segs + 1)]

    # Hollow lathe profile: (radius, z, v_uv) from foot ring -> belly -> rolled lip -> inner wall -> inner floor
    profile = [
        (0.000, 0.000, 0.00),
        (0.205, 0.000, 0.02),
        (0.214, 0.028, 0.05),
        (0.202, 0.036, 0.07),
        (0.226, 0.050, 0.10),
        (0.264, 0.115, 0.18),
        (0.292, 0.210, 0.30),
        (0.296, 0.320, 0.42),
        (0.282, 0.435, 0.54),
        (0.278, 0.518, 0.62),
        (0.289, 0.562, 0.68),
        (0.286, 0.583, 0.70),
        (0.272, 0.590, 0.72),
        (0.258, 0.580, 0.74),
        (0.253, 0.535, 0.78),
        (0.256, 0.430, 0.84),
        (0.254, 0.240, 0.91),
        (0.232, 0.072, 0.97),
        (0.000, 0.062, 1.00),
    ]

    def wall_r_at_z(z_q):
        for k in range(len(profile) - 1):
            r0, z0, _ = profile[k]
            r1, z1, _ = profile[k + 1]
            if z0 <= z_q <= z1 and z1 > z0 and r0 > 0.18:
                t = (z_q - z0) / (z1 - z0)
                return r0 + (r1 - r0) * t
        return 0.284

    vert_rings = []
    v_vals = []
    for rad, z, vv in profile:
        v_vals.append(vv)
        ring = []
        rib = math.sin(z * 58.0) * 0.0020 if 0.08 < z < 0.54 and vv < 0.69 else 0.0
        for i in range(segs):
            ang = (2.0 * math.pi * i) / segs
            hand_var = (0.0028 * math.sin(ang * 2.0 + z * 5.0)) if rad > 0.15 else 0.0
            rr = rad + rib + hand_var
            ring.append(bm_mug.verts.new((rr * math.cos(ang), rr * math.sin(ang), z)))
        vert_rings.append(ring)

    _set_uv_grid(bm_mug, vert_rings, u_vals, v_vals, close_u=True)

    # Ergonomic swept C-curve strap handle welded cleanly onto +X/-X mug wall
    z_top = 0.475
    z_bot = 0.145
    r_top = wall_r_at_z(z_top)
    r_bot = wall_r_at_z(z_bot)
    p0 = Vector((r_top - 0.014, 0.0, z_top))
    p1 = Vector((r_top + 0.195, 0.0, z_top + 0.035))
    p2 = Vector((r_bot + 0.185, 0.0, z_bot - 0.025))
    p3 = Vector((r_bot - 0.014, 0.0, z_bot))

    handle_pts = []
    handle_radii = []
    n_h = 18
    for idx in range(n_h):
        t = idx / (n_h - 1)
        u = 1.0 - t
        pt = (u**3) * p0 + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * p3
        handle_pts.append(pt)
        end_flare = 1.0 + 0.38 * (math.exp(-((t / 0.14) ** 2)) + math.exp(-(((1.0 - t) / 0.14) ** 2)))
        thumb_press = 1.0 - 0.12 * math.exp(-(((t - 0.22) / 0.12) ** 2))
        handle_radii.append((0.040 * end_flare, 0.020 * thumb_press * end_flare))

    _sweep_tube(bm_mug, handle_pts, handle_radii, segs=12, cap_start=True, cap_end=True, v_range=(0.35, 0.62))
    make_mesh_obj("Stoneware_Mug_Body", bm_mug, parent=mug_grp, material=cc_mats["mug_ceramic"], uv_scale=None)

    # Liquid Meniscus with surface-tension climb against inner mug wall
    bm_tea = bmesh.new()
    uv_layer_t = bm_tea.loops.layers.uv.verify()
    t_segs = 36
    r_max = 0.256
    r_fracs = [0.0, 0.24, 0.48, 0.72, 0.90, 1.00]
    liq_rings = []
    for rf in r_fracs:
        ring = []
        meniscus = 0.013 * (rf**4)
        for i in range(t_segs):
            ang = (2.0 * math.pi * i) / t_segs
            rr = r_max * rf
            ripple = 0.0012 * math.sin(rf * 14.0 + ang * 2.0) * (1.0 - rf)
            ring.append(bm_tea.verts.new((rr * math.cos(ang), rr * math.sin(ang), 0.502 + meniscus + ripple)))
        liq_rings.append(ring)

    for k in range(len(liq_rings) - 1):
        ra = liq_rings[k]
        rb = liq_rings[k + 1]
        for i in range(t_segs):
            ni = (i + 1) % t_segs
            quad = (ra[i], rb[i], rb[ni], ra[ni])
            try:
                f = bm_tea.faces.new(quad)
            except ValueError:
                continue
            for loop in f.loops:
                co = loop.vert.co
                loop[uv_layer_t].uv = (0.5 + co.x / (2.0 * r_max), 0.5 + co.y / (2.0 * r_max))

    make_mesh_obj("Stoneware_Mug_Tea", bm_tea, parent=mug_grp, material=cc_mats["mug_liquid"], uv_scale=None)


def build_realistic_candle(props_parent, cc_mats, name_suffix, pos, height=0.85, radius=0.22, dish_mat_key="iron", has_handle=False, make_empty=None, make_mesh_obj=None):
    grp = make_empty(f"Candle_{name_suffix}_Group", location=pos, parent=props_parent)

    # 1. Turned Chamberstick Holder & Forged Finger-Ring Handle
    bm_hold = bmesh.new()
    h_segs = 36
    u_h = [i / h_segs for i in range(h_segs + 1)]
    r_dish = radius * 2.04
    hold_profile = [
        (0.000, 0.000, 0.00),
        (radius * 1.48, 0.000, 0.14),
        (radius * 1.56, 0.016, 0.22),
        (radius * 1.46, 0.026, 0.28),
        (radius * 1.88, 0.044, 0.42),
        (r_dish, 0.068, 0.52),
        (r_dish + 0.016, 0.078, 0.56),
        (r_dish - 0.008, 0.084, 0.60),
        (r_dish - 0.036, 0.060, 0.66),
        (radius * 1.30, 0.036, 0.74),
        (radius * 1.16, 0.042, 0.80),
        (radius * 1.18, 0.098, 0.90),
        (radius * 1.28, 0.114, 0.95),
        (radius * 1.06, 0.116, 0.98),
        (radius * 0.96, 0.095, 1.00),
    ]
    h_rings = []
    h_v = []
    for rr, zz, vv in hold_profile:
        h_v.append(vv)
        ring = []
        for i in range(h_segs):
            ang = (2.0 * math.pi * i) / h_segs
            ring.append(bm_hold.verts.new((rr * math.cos(ang), rr * math.sin(ang), zz)))
        h_rings.append(ring)
    _set_uv_grid(bm_hold, h_rings, u_h, h_v, close_u=True)

    if has_handle:
        hp0 = Vector((-r_dish + 0.01, 0.0, 0.066))
        hp1 = Vector((-r_dish - 0.18, 0.0, 0.042))
        hp2 = Vector((-r_dish - 0.28, 0.0, 0.185))
        hp3 = Vector((-r_dish - 0.12, 0.0, 0.235))
        hp4 = Vector((-r_dish - 0.03, 0.0, 0.135))
        loop_pts = []
        loop_rad = []
        n_loop = 20
        ctrl = [hp0, hp1, hp2, hp3, hp4]
        for idx in range(n_loop):
            t = idx / (n_loop - 1)
            # Smooth Catmull/Bernstein blend through control points
            n_c = len(ctrl) - 1
            pt = Vector((0.0, 0.0, 0.0))
            for k, c in enumerate(ctrl):
                b = math.comb(n_c, k) * (t**k) * ((1.0 - t) ** (n_c - k))
                pt += c * b
            loop_pts.append(pt)
            flare = 1.35 if (t < 0.12 or t > 0.88) else 1.0
            loop_rad.append((0.024 * flare, 0.015 * flare))
        _sweep_tube(bm_hold, loop_pts, loop_rad, segs=10, cap_start=True, cap_end=True, v_range=(0.25, 0.75))

    make_mesh_obj(f"Candle_Holder_{name_suffix}", bm_hold, parent=grp, material=cc_mats[dish_mat_key], uv_scale=None)

    # 2. Sculpted Melted Beeswax Pillar + Concave Wax Pool + Organic Teardrop Drips
    bm_wax = bmesh.new()
    w_segs = 36
    u_w = [i / w_segs for i in range(w_segs + 1)]
    z_base = 0.095
    z_top_nom = z_base + height

    # Spillways where wax melts lower and runs down the side
    spill_angles = [0.42, 1.85, 3.05, 4.45, 5.55]

    def rim_z_at(ang):
        rim = z_top_nom + 0.018 * math.sin(ang + 1.4) + 0.008 * math.cos(ang * 2.0 - 0.5)
        for sa in spill_angles:
            da = math.atan2(math.sin(ang - sa), math.cos(ang - sa))
            rim -= 0.044 * math.exp(-((da / 0.34) ** 2))
        return rim

    # Build side wall + rounded crater + central melt pool (v = z_norm in [0, 1])
    n_side = 12
    crater_steps = [
        (1.00, 0.000),
        (0.96, 0.012),
        (0.84, 0.002),
        (0.68, -0.036),
        (0.46, -0.068),
        (0.22, -0.082),
        (0.00, -0.084),
    ]
    w_rings = []
    w_v = []

    for s_idx in range(n_side):
        f_h = s_idx / (n_side - 1)
        ring = []
        for i in range(w_segs):
            ang = (2.0 * math.pi * i) / w_segs
            rz = rim_z_at(ang)
            zz = z_base + (rz - z_base) * f_h
            taper = 1.0 - 0.075 * f_h
            lumpy = 0.005 * math.sin(ang * 3.0 + f_h * 7.0) + 0.003 * math.cos(ang * 5.0 - f_h * 11.0)
            rr = radius * taper + lumpy * (1.0 - 0.4 * (1.0 - f_h))
            ring.append(bm_wax.verts.new((rr * math.cos(ang), rr * math.sin(ang), zz)))
        w_rings.append(ring)
        w_v.append(0.08 + 0.88 * f_h)

    for r_frac, dz_pool in crater_steps[1:]:
        ring = []
        for i in range(w_segs):
            ang = (2.0 * math.pi * i) / w_segs
            rz = rim_z_at(ang)
            edge_r = radius * 0.925
            rr = edge_r * r_frac
            zz = rz * (0.25 + 0.75 * r_frac) + (z_top_nom - 0.010) * (0.75 * (1.0 - r_frac)) + dz_pool
            ring.append(bm_wax.verts.new((rr * math.cos(ang), rr * math.sin(ang), zz)))
        w_rings.append(ring)
        w_v.append(0.97 + 0.03 * (1.0 - r_frac))

    _set_uv_grid(bm_wax, w_rings, u_w, w_v, close_u=True)

    # Multi-tier melted teardrop drips flowing down from rim spillways
    drip_specs = [
        (0.42, 0.48, 0.025, 0.036),
        (0.68, 0.24, 0.019, 0.028),
        (1.85, 0.38, 0.023, 0.033),
        (2.12, 0.18, 0.016, 0.024),
        (3.05, 0.56, 0.027, 0.039),
        (3.40, 0.26, 0.018, 0.026),
        (4.45, 0.42, 0.024, 0.035),
        (5.55, 0.30, 0.020, 0.030),
        (5.82, 0.50, 0.022, 0.034),
    ]
    for d_idx, (ang_d, len_frac, r_stem, r_tip) in enumerate(drip_specs):
        d_len = min(height * 0.84, height * len_frac)
        rz = rim_z_at(ang_d)
        pts = []
        rads = []
        n_d = 12
        for k in range(n_d):
            t = k / (n_d - 1)
            ang_wiggle = ang_d + 0.055 * math.sin(t * 7.0 + d_idx * 1.9)
            z_cur = rz - 0.010 - t * d_len
            f_cur = max(0.0, (z_cur - z_base) / max(0.05, rz - z_base))
            r_surf = radius * (1.0 - 0.075 * f_cur) + 0.005 * (1.0 - math.exp(-t * 8.0))
            pts.append(Vector((r_surf * math.cos(ang_wiggle), r_surf * math.sin(ang_wiggle), z_cur)))

            # Narrow neck that swells into a glossy teardrop bulb before rounding off
            bulb = math.exp(-(((t - 0.84) / 0.14) ** 2))
            tip_taper = math.sqrt(max(0.05, 1.0 - max(0.0, (t - 0.86) / 0.14) ** 2))
            rad_here = (r_stem * (0.85 - 0.18 * math.sin(t * math.pi)) + r_tip * 0.55 * bulb) * tip_taper
            rads.append((rad_here * 0.82, rad_here * 1.05))
        _sweep_tube(bm_wax, pts, rads, segs=8, cap_start=True, cap_end=True, v_range=(0.88 - 0.68 * len_frac, 0.94))

    # Hardened wax droplets pooled on the dish saucer
    for p_ang, p_dist, p_rad in ((0.46, radius * 1.48, 0.068), (3.12, radius * 1.54, 0.082), (5.72, radius * 1.42, 0.056)):
        px = math.cos(p_ang) * p_dist
        py = math.sin(p_ang) * p_dist
        bm_puddle = bmesh.new()
        bmesh.ops.create_cone(
            bm_puddle,
            cap_ends=True,
            cap_tris=False,
            segments=12,
            radius1=p_rad,
            radius2=p_rad * 0.72,
            depth=0.016,
            matrix=Matrix.Translation((px, py, 0.045)),
        )
        uv_p = bm_puddle.loops.layers.uv.verify()
        for v in bm_puddle.verts:
            if (v.co.x - px) ** 2 + (v.co.y - py) ** 2 > 1e-6:
                a_v = math.atan2(v.co.y - py, v.co.x - px)
                v.co.x += 0.012 * math.sin(a_v * 3.0 + p_ang)
                v.co.y += 0.012 * math.cos(a_v * 2.0 - p_ang)
        # Merge puddle geometry into bm_wax with low-v UV (cold dish wax)
        v_map = {}
        for v in bm_puddle.verts:
            v_map[v.index] = bm_wax.verts.new(v.co)
        uv_w = bm_wax.loops.layers.uv.verify()
        for f in bm_puddle.faces:
            try:
                nf = bm_wax.faces.new([v_map[v.index] for v in f.verts])
                for loop in nf.loops:
                    loop[uv_w].uv = (0.5, 0.08)
            except ValueError:
                pass
        bm_puddle.free()

    make_mesh_obj(f"Candle_Wax_{name_suffix}", bm_wax, parent=grp, material=cc_mats["beeswax"], uv_scale=None)

    # 3. Curved Charred Braided Wick
    pool_center_z = z_top_nom - 0.094
    wick_pts = []
    wick_rads = []
    n_wick = 10
    wick_h = 0.088
    for k in range(n_wick):
        t = k / (n_wick - 1)
        wx = 0.016 * (t**1.8)
        wy = 0.005 * math.sin(t * math.pi)
        wz = pool_center_z - 0.008 + t * wick_h
        wick_pts.append(Vector((wx, wy, wz)))
        tip_bulb = 1.0 + 0.35 * math.exp(-(((t - 0.94) / 0.09) ** 2))
        rr = (0.0115 - 0.0038 * t) * tip_bulb
        wick_rads.append((rr, rr))
    bm_wick = bmesh.new()
    _sweep_tube(bm_wick, wick_pts, wick_rads, segs=6, cap_start=True, cap_end=True, v_range=(0.0, 1.0))
    make_mesh_obj(f"Candle_Wick_{name_suffix}", bm_wick, parent=grp, material=cc_mats["wick"], uv_scale=None)

    # 4. Anchor Empty at Exact Bent Wick Tip for Three.js Procedural Flame
    tip = wick_pts[-1]
    make_empty(f"Candle_Flame_{name_suffix}", location=(tip.x, tip.y, tip.z - 0.006), parent=grp)
