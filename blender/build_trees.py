import bpy
import bmesh
import math
import os
import random
import struct
import zlib
import numpy as np
from mathutils import Vector, Matrix


def _write_png_rgba(path, rgba_float):
    h, w, _ = rgba_float.shape
    u8 = np.clip(np.round(rgba_float * 255.0), 0, 255).astype(np.uint8)
    u8 = np.flipud(u8)
    raw_rows = b"".join(b"\x00" + u8[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png_bytes)


def _load_packed_image(name, path, colorspace="sRGB"):
    img = bpy.data.images.get(name)
    if img is not None:
        bpy.data.images.remove(img)
    img = bpy.data.images.load(path)
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def generate_tree_textures(tex_dir, fbm_2d, height_to_normal, save_np_image):
    os.makedirs(tex_dir, exist_ok=True)
    S_BARK = 512
    y_b, x_b = np.mgrid[0:S_BARK, 0:S_BARK].astype(np.float32) / S_BARK

    # 1. Oak Bark (deep vertical fissures + moss hints)
    bark_warp = fbm_2d(S_BARK, octaves=4, base_scale=64, seed=211, stretch_x=0.35, stretch_y=2.2)
    bark_fine = fbm_2d(S_BARK, octaves=4, base_scale=16, seed=223, stretch_x=0.45, stretch_y=1.6)
    ridge = np.abs(np.sin((x_b * 11.0 + bark_warp * 1.8) * math.pi * 2.0))
    oak_h = np.clip(ridge * 0.62 + bark_fine * 0.38, 0.0, 1.0)
    b_lo = np.array([0.075, 0.055, 0.042], dtype=np.float32)
    b_hi = np.array([0.23, 0.18, 0.135], dtype=np.float32)
    oak_alb = b_lo * (1.0 - oak_h[..., None]) + b_hi * oak_h[..., None]
    moss_m = np.clip((0.36 - oak_h) * 2.5 * bark_fine, 0.0, 0.45)[..., None]
    oak_alb += moss_m * np.array([0.06, 0.14, 0.04], dtype=np.float32)
    oak_rough = np.clip(0.70 + (1.0 - oak_h) * 0.24, 0.60, 0.96)
    tex_oak = {
        "albedo": save_np_image("tree_bark_oak_albedo", oak_alb, "sRGB"),
        "roughness": save_np_image("tree_bark_oak_roughness", oak_rough, "Non-Color"),
        "normal": save_np_image("tree_bark_oak_normal", height_to_normal(oak_h, 4.2), "Non-Color"),
    }

    # 2. Pale Woodland / Birch Bark (silver-tan with dark horizontal lenticels)
    birch_n = fbm_2d(S_BARK, octaves=4, base_scale=48, seed=241, stretch_x=2.4, stretch_y=0.4)
    lenticel = np.clip((fbm_2d(S_BARK, octaves=3, base_scale=18, seed=257, stretch_x=4.5, stretch_y=0.18) - 0.64) * 3.8, 0.0, 1.0)
    birch_h = np.clip(birch_n * 0.72 - lenticel * 0.35 + 0.18, 0.0, 1.0)
    w_lo = np.array([0.34, 0.31, 0.27], dtype=np.float32)
    w_hi = np.array([0.62, 0.58, 0.52], dtype=np.float32)
    birch_alb = w_lo * (1.0 - birch_n[..., None]) + w_hi * birch_n[..., None]
    birch_alb = birch_alb * (1.0 - lenticel[..., None] * 0.72) + np.array([0.09, 0.08, 0.07], dtype=np.float32) * (lenticel[..., None] * 0.65)
    birch_rough = np.clip(0.58 + lenticel * 0.28 + (1.0 - birch_n) * 0.14, 0.45, 0.94)
    tex_birch = {
        "albedo": save_np_image("tree_bark_birch_albedo", birch_alb, "sRGB"),
        "roughness": save_np_image("tree_bark_birch_roughness", birch_rough, "Non-Color"),
        "normal": save_np_image("tree_bark_birch_normal", height_to_normal(birch_h, 3.4), "Non-Color"),
    }

    # 3. Botanical Foliage Sprig Card (1024x1024 RGBA + 512x512 Roughness/Normal)
    S_FOL = 1024
    rgba = np.zeros((S_FOL, S_FOL, 4), dtype=np.float32)
    fol_height = np.zeros((S_FOL, S_FOL), dtype=np.float32)
    fol_rough = np.full((S_FOL, S_FOL), 0.5, dtype=np.float32)

    yy, xx = np.mgrid[0:S_FOL, 0:S_FOL].astype(np.float32)

    def paint_segment(p0, p1, r0, r1, col):
        x0, y0 = p0
        x1, y1 = p1
        pad = int(max(r0, r1) + 4)
        xmin = max(0, int(min(x0, x1) - pad))
        xmax = min(S_FOL, int(max(x0, x1) + pad))
        ymin = max(0, int(min(y0, y1) - pad))
        ymax = min(S_FOL, int(max(y0, y1) + pad))
        if xmax <= xmin or ymax <= ymin:
            return
        px = xx[ymin:ymax, xmin:xmax]
        py = yy[ymin:ymax, xmin:xmax]
        vx, vy = x1 - x0, y1 - y0
        len2 = vx * vx + vy * vy + 1e-6
        t = np.clip(((px - x0) * vx + (py - y0) * vy) / len2, 0.0, 1.0)
        dx = px - (x0 + t * vx)
        dy = py - (y0 + t * vy)
        dist = np.sqrt(dx * dx + dy * dy)
        rad = r0 + (r1 - r0) * t
        mask = dist <= rad
        sub = rgba[ymin:ymax, xmin:xmax]
        sub[mask, :3] = col
        sub[mask, 3] = 1.0
        fol_height[ymin:ymax, xmin:xmax][mask] = 0.45
        fol_rough[ymin:ymax, xmin:xmax][mask] = 0.78

    def paint_leaf(cx, cy, angle, length, width, col_base, col_tip):
        pad = int(length * 1.15 + 6)
        xmin = max(0, int(cx - pad))
        xmax = min(S_FOL, int(cx + pad))
        ymin = max(0, int(cy - pad))
        ymax = min(S_FOL, int(cy + pad))
        if xmax <= xmin or ymax <= ymin:
            return
        px = xx[ymin:ymax, xmin:xmax] - cx
        py = yy[ymin:ymax, xmin:xmax] - cy
        ca, sa = math.cos(angle), math.sin(angle)
        # Local leaf coordinates: u along length [0..length], v across width
        u = (px * ca + py * sa) / length
        v = (-px * sa + py * ca) / width
        # Pointed lanceolate leaf shape: widest around u=0.38
        in_u = (u >= 0.0) & (u <= 1.0)
        u_c = np.clip(u, 0.0, 1.0)
        profile = np.sin(np.power(u_c, 0.68) * math.pi)
        abs_v = np.abs(v)
        mask = in_u & (abs_v <= profile * 0.5)
        if not np.any(mask):
            return

        # Midrib + cupped leaf normal relief
        vein = np.exp(-((abs_v / (profile * 0.5 + 1e-4)) ** 2) * 38.0)
        cup = (1.0 - np.clip(abs_v / (profile * 0.5 + 1e-4), 0.0, 1.0) ** 2) * 0.45 + vein * 0.25

        t_col = np.clip(u_c * 0.85 + 0.15 * (abs_v / (profile * 0.5 + 1e-4)), 0.0, 1.0)[..., None]
        leaf_col = col_base * (1.0 - t_col) + col_tip * t_col
        leaf_col *= (0.86 + 0.24 * cup[..., None])

        sub = rgba[ymin:ymax, xmin:xmax]
        sub[mask, :3] = leaf_col[mask]
        sub[mask, 3] = 1.0
        fol_height[ymin:ymax, xmin:xmax][mask] = 0.35 + cup[mask] * 0.65
        fol_rough[ymin:ymax, xmin:xmax][mask] = 0.28 + 0.16 * (1.0 - cup[mask])

    rng = random.Random(77)
    twig_col = np.array([0.16, 0.12, 0.08], dtype=np.float32)

    # Central stem + 5 radiating lateral twigs
    stems = [
        ((512, 60), (512, 870), 8.0, 2.5),
        ((512, 220), (240, 440), 5.0, 1.8),
        ((512, 280), (790, 490), 5.0, 1.8),
        ((512, 460), (210, 710), 4.2, 1.5),
        ((512, 520), (810, 740), 4.2, 1.5),
        ((512, 690), (350, 900), 3.4, 1.3),
        ((512, 710), (680, 910), 3.4, 1.3),
    ]
    for p0, p1, r0, r1 in stems:
        paint_segment(p0, p1, r0, r1, twig_col)

    # Paint 58 lush overlapping leaves along all stems
    for p0, p1, _, _ in stems:
        n_leaves = 10 if p0 == (512, 60) else 8
        ang_stem = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        for k in range(n_leaves):
            t = 0.18 + 0.80 * (k / max(1, n_leaves - 1))
            bx = p0[0] + (p1[0] - p0[0]) * t
            by = p0[1] + (p1[1] - p0[1]) * t
            side = -1.0 if k % 2 == 0 else 1.0
            a_leaf = ang_stem + side * rng.uniform(0.45, 1.05) + rng.uniform(-0.12, 0.12)
            l_len = rng.uniform(95, 148)
            l_wid = l_len * rng.uniform(0.36, 0.48)
            g_var = rng.uniform(0.85, 1.18)
            russet = rng.random() < 0.22
            col_b = np.array([0.075, 0.175, 0.065], dtype=np.float32) * g_var
            col_t = (
                np.array([0.28, 0.22, 0.08], dtype=np.float32)
                if russet
                else np.array([0.16, 0.30, 0.10], dtype=np.float32) * g_var
            )
            paint_leaf(bx, by, a_leaf, l_len, l_wid, col_b, col_t)

    # Terminal tip leaves
    for p0, p1, _, _ in stems:
        ang_stem = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        paint_leaf(p1[0], p1[1], ang_stem, 118, 46, np.array([0.09, 0.21, 0.075], dtype=np.float32), np.array([0.21, 0.34, 0.12], dtype=np.float32))

    fol_alb_path = os.path.join(tex_dir, "tree_foliage_sprig_albedo.png")
    _write_png_rgba(fol_alb_path, rgba)
    img_fol_alb = _load_packed_image("tree_foliage_sprig_albedo", fol_alb_path, "sRGB")

    # Downsample height & roughness to 512x512 for fast compact GLB
    h_512 = fol_height[::2, ::2]
    r_512 = fol_rough[::2, ::2]
    tex_foliage = {
        "albedo": img_fol_alb,
        "roughness": save_np_image("tree_foliage_sprig_roughness", r_512, "Non-Color"),
        "normal": save_np_image("tree_foliage_sprig_normal", height_to_normal(h_512, 3.5), "Non-Color"),
    }

    return {"oak": tex_oak, "birch": tex_birch, "foliage": tex_foliage}


def create_tree_materials(tree_textures, make_textured_material):
    mat_bark_oak = make_textured_material("Mat_Tree_Bark_Oak", tree_textures["oak"], normal_strength=0.95)
    mat_bark_birch = make_textured_material("Mat_Tree_Bark_Birch", tree_textures["birch"], normal_strength=0.85)

    mat_fol = bpy.data.materials.get("Mat_Tree_Foliage") or bpy.data.materials.new("Mat_Tree_Foliage")
    mat_fol.use_nodes = True
    mat_fol.use_backface_culling = False
    nt = mat_fol.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Coat Weight"].default_value = 0.28
    bsdf.inputs["Coat Roughness"].default_value = 0.20
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_alb = nodes.new("ShaderNodeTexImage")
    t_alb.image = tree_textures["foliage"]["albedo"]
    links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(t_alb.outputs["Alpha"], bsdf.inputs["Alpha"])

    t_rgh = nodes.new("ShaderNodeTexImage")
    t_rgh.image = tree_textures["foliage"]["roughness"]
    links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nodes.new("ShaderNodeTexImage")
    t_nrm.image = tree_textures["foliage"]["normal"]
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.78
    links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return {"bark_oak": mat_bark_oak, "bark_birch": mat_bark_birch, "foliage": mat_fol}


# ---------------------------------------------------------------------------
# Procedural 3D Tree Geometry (Smooth Tubular Limbs + Bent Foliage Sprig Cards)
# ---------------------------------------------------------------------------
def _add_branch_tube(bm, uv_layer, points, radii, segs=7):
    rings = []
    v_acc = 0.0
    prev_p = points[0]
    for idx, (pt, rad) in enumerate(zip(points, radii)):
        if idx > 0:
            v_acc += (pt - prev_p).length
        prev_p = pt

        if idx < len(points) - 1:
            tangent = (points[idx + 1] - pt).normalized()
        else:
            tangent = (pt - points[idx - 1]).normalized()
        up = Vector((0, 0, 1)) if abs(tangent.z) < 0.9 else Vector((1, 0, 0))
        side = tangent.cross(up).normalized()
        binorm = side.cross(tangent).normalized()

        ring = []
        for s in range(segs):
            ang = (s / segs) * math.pi * 2.0
            offset = (side * math.cos(ang) + binorm * math.sin(ang)) * rad
            ring.append((bm.verts.new(pt + offset), s / segs, v_acc * 0.6))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            v00, u00, v0 = r0[s]
            v10, u10, _ = r0[sn]
            v11, u11, v1 = r1[sn]
            v01, u01, _ = r1[s]
            face = bm.faces.new((v00, v10, v11, v01))
            face.material_index = 0
            face.smooth = True
            u10_w = 1.0 if sn == 0 else u10
            face.loops[0][uv_layer].uv = (u00, v0)
            face.loops[1][uv_layer].uv = (u10_w, v0)
            face.loops[2][uv_layer].uv = (u10_w, v1)
            face.loops[3][uv_layer].uv = (u01, v1)


def _add_arched_foliage_card(bm, uv_layer, center, rot_euler, width, height):
    """Adds a gently arched 2x2 quad sprig card (8 tris) mapped to UV [0..1]."""
    mat = Matrix.Translation(center) @ rot_euler.to_matrix().to_4x4()
    grid = []
    for iy in range(3):
        v = iy / 2.0
        y_loc = (v - 0.5) * height
        row = []
        for ix in range(3):
            u = ix / 2.0
            x_loc = (u - 0.5) * width
            # Gentle cup arch for volumetric shading
            z_arch = -0.14 * width * ((u - 0.5) ** 2 + (v - 0.5) ** 2)
            co = mat @ Vector((x_loc, z_arch, y_loc))
            row.append((bm.verts.new(co), u, v))
        grid.append(row)

    for iy in range(2):
        for ix in range(2):
            v00, u00, vv00 = grid[iy][ix]
            v10, u10, vv10 = grid[iy][ix + 1]
            v11, u11, vv11 = grid[iy + 1][ix + 1]
            v01, u01, vv01 = grid[iy + 1][ix]
            face = bm.faces.new((v00, v10, v11, v01))
            face.material_index = 1
            face.smooth = True
            face.loops[0][uv_layer].uv = (u00, vv00)
            face.loops[1][uv_layer].uv = (u10, vv10)
            face.loops[2][uv_layer].uv = (u11, vv11)
            face.loops[3][uv_layer].uv = (u01, vv01)


def _build_tree_mesh(name, variety, bark_mat, foliage_mat, seed):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    leaf_anchors = []

    if variety == "tall":
        # Tall upright woodland tree (Ref Left)
        trunk_pts = [
            Vector((0, 0, 0)),
            Vector((0.03, -0.02, 1.3)),
            Vector((-0.02, 0.03, 2.7)),
            Vector((0.02, 0.01, 4.1)),
            Vector((0.0, 0.0, 5.15)),
        ]
        trunk_rads = [0.16, 0.11, 0.085, 0.052, 0.022]
        _add_branch_tube(bm, uv_layer, trunk_pts, trunk_rads, segs=8)

        n_branches = 16
        for i in range(n_branches):
            t = 0.30 + 0.65 * (i / (n_branches - 1))
            base = Vector((0, 0, t * 5.0))
            az = i * 2.399 + rng.uniform(-0.2, 0.2)
            spread = (1.15 - 0.62 * t) * rng.uniform(0.85, 1.15)
            dir_v = Vector((math.cos(az), math.sin(az), 0.72)).normalized()
            p1 = base + dir_v * (spread * 0.55)
            p2 = p1 + (dir_v + Vector((0, 0, 0.25))).normalized() * (spread * 0.65)
            _add_branch_tube(bm, uv_layer, [base, p1, p2], [0.042 * (1.2 - t * 0.6), 0.025, 0.010], segs=5)
            leaf_anchors.append((p1, 0.95))
            leaf_anchors.append((p2, 1.05))
            leaf_anchors.append((0.5 * (p1 + p2) + Vector((0, 0, 0.22)), 0.92))
        leaf_anchors.append((Vector((0, 0, 5.20)), 0.95))

    elif variety == "oak":
        # Broad-canopy mature oak (Ref Center)
        trunk_pts = [
            Vector((0, 0, 0)),
            Vector((0.05, -0.04, 0.95)),
            Vector((-0.04, 0.02, 1.95)),
            Vector((0.02, 0.04, 2.85)),
        ]
        trunk_rads = [0.26, 0.18, 0.14, 0.10]
        _add_branch_tube(bm, uv_layer, trunk_pts, trunk_rads, segs=8)

        n_boughs = 7
        for i in range(n_boughs):
            z0 = 1.65 + (i % 3) * 0.42
            base = Vector((0, 0, z0))
            az = (i / n_boughs) * math.pi * 2.0 + rng.uniform(-0.25, 0.25)
            elev = 0.35 + (i % 2) * 0.25
            b_dir = Vector((math.cos(az), math.sin(az), elev)).normalized()
            b_len = rng.uniform(1.55, 2.15)
            p1 = base + b_dir * (b_len * 0.52) + Vector((0, 0, 0.12))
            p2 = base + b_dir * b_len + Vector((0, 0, 0.28))
            _add_branch_tube(bm, uv_layer, [base, p1, p2], [0.085, 0.052, 0.022], segs=6)

            # Secondary twigs
            for s_side in (-1, 1):
                sub_az = az + s_side * rng.uniform(0.45, 0.85)
                s_dir = Vector((math.cos(sub_az), math.sin(sub_az), 0.48)).normalized()
                sp_end = p1 + s_dir * rng.uniform(0.75, 1.15)
                _add_branch_tube(bm, uv_layer, [p1, sp_end], [0.036, 0.014], segs=5)
                leaf_anchors.append((sp_end, 1.15))
                leaf_anchors.append((0.5 * (p1 + sp_end), 1.05))
            leaf_anchors.append((p2, 1.25))
            leaf_anchors.append((p2 + Vector((0, 0, 0.42)), 1.15))

        # Upper dome crown branches
        for i in range(5):
            az = (i / 5.0) * math.pi * 2.0 + 0.4
            base = Vector((0, 0, 2.75))
            p_top = base + Vector((math.cos(az) * 1.1, math.sin(az) * 1.1, 1.65))
            _add_branch_tube(bm, uv_layer, [base, 0.5 * (base + p_top), p_top], [0.07, 0.045, 0.018], segs=5)
            leaf_anchors.append((p_top, 1.25))
            leaf_anchors.append((0.5 * (base + p_top), 1.12))
        leaf_anchors.append((Vector((0, 0, 4.75)), 1.25))

    else:
        # Graceful forked spreading woodland tree (Ref Right)
        trunk_pts = [
            Vector((0, 0, 0)),
            Vector((-0.06, 0.03, 0.9)),
            Vector((-0.02, -0.02, 1.75)),
        ]
        _add_branch_tube(bm, uv_layer, trunk_pts, [0.18, 0.13, 0.105], segs=8)

        forks = [
            (0.2, 0.68, 2.2),
            (2.25, 0.58, 2.0),
            (4.25, 0.64, 2.1),
        ]
        for az, elev, flen in forks:
            base = trunk_pts[-1]
            fdir = Vector((math.cos(az), math.sin(az), elev)).normalized()
            p1 = base + fdir * (flen * 0.52)
            p2 = base + fdir * flen + Vector((0, 0, 0.25))
            _add_branch_tube(bm, uv_layer, [base, p1, p2], [0.085, 0.052, 0.020], segs=6)

            for k in range(3):
                s_az = az + (k - 1) * 0.65 + rng.uniform(-0.15, 0.15)
                s_dir = Vector((math.cos(s_az), math.sin(s_az), 0.42 + k * 0.12)).normalized()
                sp_start = p1 if k < 2 else p2
                sp_end = sp_start + s_dir * rng.uniform(0.75, 1.10)
                _add_branch_tube(bm, uv_layer, [sp_start, sp_end], [0.036, 0.014], segs=5)
                leaf_anchors.append((sp_end, 1.05))
            leaf_anchors.append((p2, 1.12))

    # Populate arched crossed foliage sprig cards around branch anchors
    for anchor, sc in leaf_anchors:
        for c_idx in range(3):
            off = Vector((rng.uniform(-0.26, 0.26), rng.uniform(-0.26, 0.26), rng.uniform(-0.16, 0.24))) * sc
            rot = Matrix.Rotation(rng.uniform(0, math.pi * 2.0), 3, 'Z') @ Matrix.Rotation(rng.uniform(-0.6, 0.6) + c_idx * 0.55, 3, 'X')
            w = rng.uniform(0.95, 1.35) * sc
            h = rng.uniform(0.95, 1.35) * sc
            _add_arched_foliage_card(bm, uv_layer, anchor + off, rot.to_euler(), w, h)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.materials.append(bark_mat)
    mesh.materials.append(foliage_mat)
    return mesh


def build_realistic_trees(ext_parent, mats, tree_mats):
    mesh_tall = _build_tree_mesh("Mesh_Tree_Tall", "tall", tree_mats["bark_birch"], tree_mats["foliage"], seed=101)
    mesh_oak = _build_tree_mesh("Mesh_Tree_Oak", "oak", tree_mats["bark_oak"], tree_mats["foliage"], seed=202)
    mesh_birch = _build_tree_mesh("Mesh_Tree_Birch", "birch", tree_mats["bark_birch"], tree_mats["foliage"], seed=303)

    # 20 instanced trees creating dense woodland depth while keeping Moon sightline clear
    placements = [
        ("Outside_Tree_0", mesh_oak, (-3.75, 9.0, -1.0), 1.05, 0.30),
        ("Outside_Tree_1", mesh_birch, (4.15, 9.4, -1.1), 1.00, -0.60),
        ("Outside_Tree_2", mesh_tall, (-5.85, 12.2, -0.8), 1.24, 1.10),
        ("Outside_Tree_3", mesh_tall, (6.05, 13.0, -0.8), 1.20, -1.40),
        ("Outside_Tree_4", mesh_birch, (-2.05, 14.2, -1.45), 0.92, 2.10),
        ("Outside_Tree_5", mesh_oak, (-8.90, 11.4, -1.0), 1.12, -0.80),
        ("Outside_Tree_6", mesh_birch, (8.80, 11.6, -1.0), 1.08, 0.90),
        ("Outside_Tree_7", mesh_tall, (-4.20, 22.4, -0.3), 1.32, 1.60),
        ("Outside_Tree_8", mesh_oak, (-10.50, 18.8, -0.5), 1.28, -1.20),
        ("Outside_Tree_9", mesh_tall, (3.40, 23.6, -0.4), 1.22, 0.50),
        ("Outside_Tree_10", mesh_birch, (9.80, 15.8, -0.8), 1.15, -2.10),
        ("Outside_Tree_11", mesh_tall, (-1.20, 25.2, -0.2), 1.30, 2.40),
        ("Outside_Tree_12", mesh_oak, (-7.20, 17.5, -0.6), 1.22, 0.70),
        ("Outside_Tree_13", mesh_birch, (-12.20, 14.5, -0.7), 1.18, -1.50),
        ("Outside_Tree_14", mesh_tall, (-9.60, 23.2, -0.2), 1.38, 2.00),
        ("Outside_Tree_15", mesh_oak, (11.80, 13.4, -0.8), 1.24, 1.30),
        ("Outside_Tree_16", mesh_birch, (6.40, 22.8, -0.3), 1.20, -0.40),
        ("Outside_Tree_17", mesh_tall, (12.60, 20.8, -0.4), 1.34, 0.90),
        ("Outside_Tree_18", mesh_oak, (-3.80, 26.0, -0.1), 1.36, -2.20),
        ("Outside_Tree_19", mesh_birch, (0.40, 26.2, -0.1), 1.22, 1.70),
    ]

    for obj_name, mesh, loc, sc, rot_z in placements:
        obj = bpy.data.objects.new(obj_name, mesh)
        obj.location = loc
        obj.scale = (sc, sc, sc)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        bpy.context.collection.objects.link(obj)
        obj.parent = ext_parent
