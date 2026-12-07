"""Pipeline completo en Blender 5.3 para mejorar NYRA.vrm fiel a las hojas de referencia (R2).

Mejoras incluidas (preservando esqueleto VRM 1.0, los 58 shape keys faciales y las animaciones .vrma):
  1) Pelo anime rediseñado:
     - 4 materiales MToon1 con texturas 2K (Lit + Shade), brillo "angel ring" escalonado y outlines:
       * MatHairCrown (100% lavanda puro para mechones altos, sienes y ahoge superior)
       * MatHairOuter (lavanda luminoso + puntas verde lima para media melena)
       * MatHairStreak (mechón frontal derecho icónico verde lima + mechones bajos de cuello/oreja)
       * MatHairInner (capa interna con Depth AO violeta + lima para multiplicar densidad visual)
     - Volumen esponjoso en las 300 islas VRoid + duplicado en capas de cintas reales VRoid exteriores
       con ondas suaves en S y puntas abiertas en C (sin tubos cilíndricos artificiales), más ahoge
       plano arqueado sobre la coronilla con su propia cadena SpringBone.
     - Despeje automático sobre la capucha trasera, normales híbridas (esferoide + mechón) y física
       SpringBone escalonada por capas (inner/mid/outer/ahoge).
  2) Auriculares over-ear negros + topes de cordón en malla separada `Accessories` bajo `Armature`
     (preserva intactas las normales split originales de `Body` y el cuello).
  3) Rostro y vestuario:
     - Piel unificada cara+cuello, rubor diagonal, lunar nítido, delineado cat-eye e iris salvia.
     - Buzo oversized violeta ciruela + pantalón cargo baggy debajo de la cintura del buzo (`z < 0.735`)
       con caída apilada sobre zapatillas de lona violeta y suela/puntera/cordones blancos.
"""
import hashlib
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Vector
from mathutils.kdtree import KDTree


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.actions):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(os.path.abspath(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


def set_mtoon_textures_and_style(mat, lit_img=None, shade_img=None, shade_factor=None,
                                 toony=None, shift=None, outline_width=None, outline_color=None, rim=None,
                                 clear_matcap=False):
    ext = getattr(mat, "vrm_addon_extension", None)
    mt = getattr(ext, "mtoon1", None) if ext else None
    if not mt:
        return
    pbr = mt.pbr_metallic_roughness
    mtoon = mt.extensions.vrmc_materials_mtoon
    if lit_img is not None:
        pbr.base_color_texture.index.source = lit_img
    if shade_img is not None:
        mtoon.shade_multiply_texture.index.source = shade_img
    if shade_factor is not None:
        mtoon.shade_color_factor = shade_factor
    if toony is not None:
        mtoon.shading_toony_factor = toony
    if shift is not None:
        mtoon.shading_shift_factor = shift
    if outline_width is not None:
        if outline_width > 0:
            mtoon.outline_width_mode = "worldCoordinates"
            mtoon.outline_width_factor = outline_width
        else:
            mtoon.outline_width_mode = "none"
            mtoon.outline_width_factor = 0.0
    if outline_color is not None:
        mtoon.outline_color_factor = outline_color
    if rim is not None:
        mtoon.parametric_rim_color_factor = rim
    if clear_matcap:
        mtoon.matcap_factor = (0.0, 0.0, 0.0)
        mtoon.matcap_texture.index.source = None
        mtoon.parametric_rim_lift_factor = 0.0


def catmull_rom_chain(pts, samples_per_seg=8):
    pts = [Vector(p) for p in pts]
    ext = [pts[0] + (pts[0] - pts[1])] + pts + [pts[-1] + (pts[-1] - pts[-2])]
    out = []
    n_seg = len(pts) - 1
    for i in range(n_seg):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        end_r = samples_per_seg if i < n_seg - 1 else samples_per_seg + 1
        for s in range(end_r):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pos)
    return out


def append_flat_ribbon_to_bmesh(bm, uv_layer, curve_pts, width_base, thick_base, normal_hint, mat_index):
    """Construye una cinta plana/lenticular ancha de pelo anime (para el ahoge superior)."""
    n = len(curve_pts)
    rings = []
    prev_side = None
    for i, p in enumerate(curve_pts):
        t = i / max(1, n - 1)
        if i == 0:
            tang = (curve_pts[1] - curve_pts[0]).normalized()
        elif i == n - 1:
            tang = (curve_pts[-1] - curve_pts[-2]).normalized()
        else:
            tang = (curve_pts[i + 1] - curve_pts[i - 1]).normalized()

        nh = normal_hint - tang * normal_hint.dot(tang)
        if nh.length < 1e-4:
            nh = Vector((0.0, 0.0, 1.0)) - tang * tang.z
        nh.normalize()
        side = tang.cross(nh).normalized()
        if prev_side is not None and side.dot(prev_side) < 0:
            side = -side
            nh = -nh
        prev_side = side

        profile_scale = math.sin(min(1.0, t * 0.85 + 0.15) * math.pi * 0.88) * ((1.0 - t) ** 0.65)
        w = width_base * profile_scale
        th = thick_base * profile_scale

        sec = [
            (-1.00 * w,  0.00 * th, 0.06),
            (-0.45 * w,  1.00 * th, 0.32),
            ( 0.45 * w,  1.00 * th, 0.68),
            ( 1.00 * w,  0.00 * th, 0.94),
            ( 0.45 * w, -0.75 * th, 0.68),
            (-0.45 * w, -0.75 * th, 0.32),
        ]
        v_coord = 0.96 - t * 0.55  # rango lavanda puro
        ring_v = []
        for sx, sy, u_coord in sec:
            v = bm.verts.new(p + side * sx + nh * sy)
            ring_v.append((v, u_coord, v_coord))
        rings.append(ring_v)

    new_verts = [rv[0] for r in rings for rv in r]
    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(6):
            jn = (j + 1) % 6
            v00, u00, vv00 = r0[j]
            v01, u01, vv01 = r0[jn]
            v11, u11, vv11 = r1[jn]
            v10, u10, vv10 = r1[j]
            try:
                fc = bm.faces.new((v00, v01, v11, v10))
                fc.material_index = mat_index
                fc.smooth = True
                for loop, uv in zip(fc.loops, [(u00, vv00), (u01, vv01), (u11, vv11), (u10, vv10)]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass
    return new_verts


def upgrade_materials(tex_dir):
    imgs = {
        "hair_crown_lit": load_img(os.path.join(tex_dir, "hair_crown_lit.png")),
        "hair_crown_sh": load_img(os.path.join(tex_dir, "hair_crown_shade.png")),
        "hair_outer_lit": load_img(os.path.join(tex_dir, "hair_outer_lit.png")),
        "hair_outer_sh": load_img(os.path.join(tex_dir, "hair_outer_shade.png")),
        "hair_streak_lit": load_img(os.path.join(tex_dir, "hair_streak_lit.png")),
        "hair_streak_sh": load_img(os.path.join(tex_dir, "hair_streak_shade.png")),
        "hair_inner_lit": load_img(os.path.join(tex_dir, "hair_inner_lit.png")),
        "hair_inner_sh": load_img(os.path.join(tex_dir, "hair_inner_shade.png")),
        "hair_back": load_img(os.path.join(tex_dir, "hair_back.png")),
        "face_skin": load_img(os.path.join(tex_dir, "face_skin.png")),
        "body_skin": load_img(os.path.join(tex_dir, "body_skin.png")),
        "face_eyeline": load_img(os.path.join(tex_dir, "face_eyeline.png")),
        "face_eyelash": load_img(os.path.join(tex_dir, "face_eyelash.png")),
        "face_brow": load_img(os.path.join(tex_dir, "face_brow.png")),
        "eye_white": load_img(os.path.join(tex_dir, "eye_white.png")),
        "eye_iris": load_img(os.path.join(tex_dir, "eye_iris.png")),
        "tops_lit": load_img(os.path.join(tex_dir, "tops_lit.png")),
        "tops_sh": load_img(os.path.join(tex_dir, "tops_shade.png")),
        "bot_lit": load_img(os.path.join(tex_dir, "bottoms_lit.png")),
        "bot_sh": load_img(os.path.join(tex_dir, "bottoms_shade.png")),
        "shoes_lit": load_img(os.path.join(tex_dir, "shoes_lit.png")),
        "hp_lit": load_img(os.path.join(tex_dir, "headphones_lit.png")),
    }

    mats = bpy.data.materials
    # Unificar piel de rostro y cuerpo/cuello (mismo tono cálido, shade_factor y shading_shift)
    set_mtoon_textures_and_style(
        mats["N00_000_00_Face_00_SKIN (Instance)"],
        lit_img=imgs["face_skin"], shade_img=imgs["face_skin"],
        shade_factor=(0.90, 0.72, 0.77), toony=0.92, shift=0.32,
        outline_width=0.00085, outline_color=(0.10, 0.04, 0.12),
    )
    set_mtoon_textures_and_style(
        mats["N00_000_00_Body_00_SKIN (Instance)"],
        lit_img=imgs["body_skin"], shade_img=imgs["body_skin"],
        shade_factor=(0.90, 0.72, 0.77), toony=0.92, shift=0.32,
        outline_width=0.00080, outline_color=(0.10, 0.04, 0.12),
    )
    set_mtoon_textures_and_style(mats["N00_000_00_FaceEyeline_00_FACE (Instance)"], lit_img=imgs["face_eyeline"], shade_img=imgs["face_eyeline"])
    set_mtoon_textures_and_style(mats["N00_000_00_FaceEyelash_00_FACE (Instance)"], lit_img=imgs["face_eyelash"], shade_img=imgs["face_eyelash"])
    set_mtoon_textures_and_style(mats["N00_000_00_FaceBrow_00_FACE (Instance)"], lit_img=imgs["face_brow"], shade_img=imgs["face_brow"])
    set_mtoon_textures_and_style(mats["N00_000_00_EyeWhite_00_EYE (Instance)"], lit_img=imgs["eye_white"], shade_img=imgs["eye_white"])
    set_mtoon_textures_and_style(mats["N00_000_00_EyeIris_00_EYE (Instance)"], lit_img=imgs["eye_iris"], shade_img=imgs["eye_iris"])

    set_mtoon_textures_and_style(
        mats["N00_000_00_HairBack_00_HAIR (Instance)"],
        lit_img=imgs["hair_back"], shade_img=imgs["hair_back"],
        shade_factor=(0.74, 0.66, 0.80), toony=0.84, shift=-0.10,
        outline_width=0.0, clear_matcap=True,
    )

    set_mtoon_textures_and_style(
        mats["N00_005_01_Tops_01_CLOTH (Instance)"],
        lit_img=imgs["tops_lit"], shade_img=imgs["tops_sh"],
        shade_factor=(1.0, 1.0, 1.0), toony=0.90, shift=-0.06,
        outline_width=0.00095, outline_color=(0.03, 0.015, 0.045),
        rim=(0.025, 0.018, 0.035), clear_matcap=True,
    )
    set_mtoon_textures_and_style(
        mats["N00_001_01_Bottoms_01_CLOTH (Instance)"],
        lit_img=imgs["bot_lit"], shade_img=imgs["bot_sh"],
        shade_factor=(1.0, 1.0, 1.0), toony=0.90, shift=-0.06,
        outline_width=0.00095, outline_color=(0.03, 0.015, 0.045),
        rim=(0.025, 0.018, 0.035), clear_matcap=True,
    )
    set_mtoon_textures_and_style(
        mats["N00_004_01_Shoes_01_CLOTH (Instance)"],
        lit_img=imgs["shoes_lit"], shade_img=imgs["shoes_lit"],
        shade_factor=(0.70, 0.65, 0.76), toony=0.90, shift=-0.05,
        outline_width=0.00090, outline_color=(0.03, 0.015, 0.045),
        rim=(0.02, 0.015, 0.03), clear_matcap=True,
    )

    # 4 materiales coordinados de pelo: tono lila pálido y material mate-satinado del v3 sobre la geometría/verde de la v2
    mat_h_outer = mats["N00_000_Hair_00_HAIR_01 (Instance)"]
    set_mtoon_textures_and_style(
        mat_h_outer,
        lit_img=imgs["hair_outer_lit"], shade_img=imgs["hair_outer_sh"],
        shade_factor=(1.0, 1.0, 1.0), toony=0.84, shift=-0.10,
        outline_width=0.00058, outline_color=(0.10, 0.07, 0.14),
        rim=(0.02, 0.015, 0.03), clear_matcap=True,
    )

    mat_h_inner = mats["N00_000_Hair_00_HAIR_04 (Instance)"]
    set_mtoon_textures_and_style(
        mat_h_inner,
        lit_img=imgs["hair_inner_lit"], shade_img=imgs["hair_inner_sh"],
        shade_factor=(1.0, 1.0, 1.0), toony=0.84, shift=-0.14,
        outline_width=0.00042, outline_color=(0.09, 0.06, 0.13),
        rim=(0.015, 0.01, 0.02), clear_matcap=True,
    )

    mat_h_streak = mat_h_outer.copy()
    mat_h_streak.name = "N00_000_Hair_00_HAIR_STREAK"
    set_mtoon_textures_and_style(
        mat_h_streak,
        lit_img=imgs["hair_streak_lit"], shade_img=imgs["hair_streak_sh"],
        shade_factor=(1.0, 1.0, 1.0), toony=0.84, shift=-0.08,
        outline_width=0.00058, outline_color=(0.10, 0.11, 0.07),
        rim=(0.02, 0.03, 0.015), clear_matcap=True,
    )

    mat_h_crown = mat_h_outer.copy()
    mat_h_crown.name = "N00_000_Hair_00_HAIR_CROWN"
    set_mtoon_textures_and_style(
        mat_h_crown,
        lit_img=imgs["hair_crown_lit"], shade_img=imgs["hair_crown_sh"],
        shade_factor=(1.0, 1.0, 1.0), toony=0.84, shift=-0.10,
        outline_width=0.00058, outline_color=(0.10, 0.07, 0.14),
        rim=(0.02, 0.015, 0.03), clear_matcap=True,
    )

    mat_hp = mats["N00_005_01_Tops_01_CLOTH (Instance)"].copy()
    mat_hp.name = "N00_006_01_Headphones_01_ACC"
    set_mtoon_textures_and_style(
        mat_hp,
        lit_img=imgs["hp_lit"], shade_img=imgs["hp_lit"],
        shade_factor=(0.50, 0.46, 0.56), toony=0.90, shift=-0.08,
        outline_width=0.00085, outline_color=(0.03, 0.02, 0.05),
        rim=(0.15, 0.14, 0.20),
    )

    mat_cord = mats["N00_005_01_Tops_01_CLOTH (Instance)"].copy()
    mat_cord.name = "N00_007_01_CordLocks_01_ACC"
    set_mtoon_textures_and_style(mat_cord, clear_matcap=True)

    return {
        "hair_outer": mat_h_outer,
        "hair_inner": mat_h_inner,
        "hair_streak": mat_h_streak,
        "hair_crown": mat_h_crown,
        "headphones": mat_hp,
        "cordlocks": mat_cord,
    }


def add_ahoge_bones_and_spring(arm):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    head_eb = eb["J_Bip_C_Head"]

    b1 = eb.new("J_Sec_Hair_Ahoge_01")
    b1.head = Vector((0.004, 0.012, 1.592))
    b1.tail = Vector((-0.020, 0.006, 1.624))
    b1.parent = head_eb

    b2 = eb.new("J_Sec_Hair_Ahoge_02")
    b2.head = b1.tail.copy()
    b2.tail = Vector((0.028, -0.008, 1.618))
    b2.parent = b1
    b2.use_connect = True

    b3 = eb.new("J_Sec_Hair_Ahoge_end")
    b3.head = b2.tail.copy()
    b3.tail = Vector((0.052, -0.016, 1.598))
    b3.parent = b2
    b3.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    sb = arm.data.vrm_addon_extension.spring_bone1
    sp = sb.add_spring()
    sp.vrm_name = "HairAhoge"
    for bname, stiff, drag, grav in (
        ("J_Sec_Hair_Ahoge_01", 0.42, 0.22, 0.0),
        ("J_Sec_Hair_Ahoge_02", 0.34, 0.20, 0.0),
        ("J_Sec_Hair_Ahoge_end", 0.30, 0.20, 0.0),
    ):
        j = sp.add_joint()
        j.node.bone_name = bname
        j.stiffness = stiff
        j.drag_force = drag
        j.gravity_power = grav
        j.hit_radius = 0.012


def sculpt_and_layer_hair(arm, hair_obj, mat_dict):
    """Esculpe volumen esponjoso sobre cintas VRoid reales + duplica mechones exteriores reales en onda + ahoge plano."""
    me = hair_obj.data
    # Slots: 0=outer (lav+punta lima), 1=inner (profundidad), 2=streak (lima intenso), 3=crown (100% lavanda)
    me.materials.clear()
    me.materials.append(mat_dict["hair_outer"])
    me.materials.append(mat_dict["hair_inner"])
    me.materials.append(mat_dict["hair_streak"])
    me.materials.append(mat_dict["hair_crown"])

    orig_co = [v.co.copy() for v in me.vertices]
    orig_weights = [[(g.group, g.weight) for g in v.groups] for v in me.vertices]
    kd = KDTree(len(orig_co))
    for idx, co in enumerate(orig_co):
        kd.insert(co, idx)
    kd.balance()

    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.active
    bm.verts.ensure_lookup_table()

    visited = set()
    islands = []
    for v in bm.verts:
        if v.index in visited:
            continue
        stack = [v]
        comp = []
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in visited:
                    visited.add(nb.index)
                    stack.append(nb)
        islands.append(comp)

    head_center = Vector((0.0, 0.025, 1.480))
    isl_meta = []
    for idx, comp in enumerate(islands):
        pts = [v.co for v in comp]
        c = sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)
        min_z = min(p.z for p in pts)
        max_z = max(p.z for p in pts)
        r_h = math.hypot(c.x - head_center.x, c.y - head_center.y)
        theta = math.atan2(c.x - head_center.x, -(c.y - head_center.y))
        isl_meta.append({
            "idx": idx, "comp": comp, "c": c, "min_z": min_z, "max_z": max_z,
            "r_h": r_h, "theta": theta, "n_verts": len(comp),
        })

    sector_bins = {k: [] for k in range(8)}
    for m in isl_meta:
        sec = int(((m["theta"] + math.pi) / (2.0 * math.pi)) * 8.0) % 8
        sector_bins[sec].append(m)
    for sec, items in sector_bins.items():
        items.sort(key=lambda x: x["r_h"])
        n_it = max(1, len(items))
        for rank, m in enumerate(items):
            m["layer_q"] = rank / max(1, n_it - 1) if n_it > 1 else 0.5

    # Elegir los mechones frontales lado visor izquierdo para reflejo difuso verde lima (descarta tapas minúsculas)
    front_right_candidates = [
        m for m in isl_meta
        if (-0.066 <= m["c"].x <= -0.042) and (m["c"].y < -0.046) and (1.390 <= m["min_z"] <= 1.436) and (m["n_verts"] >= 50)
    ]
    front_right_candidates.sort(key=lambda m: (abs(m["c"].x + 0.053), m["c"].y))
    streak_ids = {m["idx"] for m in front_right_candidates[:4]}

    # Seleccionar ~24 mechones exteriores reales de sienes, coronilla alta y mejillas para clonar una capa aérea esponjosa
    clone_sources = []
    for sec in (1, 2, 5, 6, 3, 4):
        cands = [m for m in sector_bins[sec] if m["layer_q"] > 0.66 and m["n_verts"] >= 140 and m["min_z"] > 1.35]
        clone_sources.extend(cands[:4])

    cloned_vert_list = []
    for c_i, m in enumerate(clone_sources[:24]):
        comp_faces = list({f for v in m["comp"] for f in v.link_faces})
        res = bmesh.ops.duplicate(bm, geom=list(m["comp"]) + list({e for v in m["comp"] for e in v.link_edges}) + comp_faces)
        dup_verts = [ele for ele in res["geom"] if isinstance(ele, bmesh.types.BMVert)]
        dup_faces = [ele for ele in res["geom"] if isinstance(ele, bmesh.types.BMFace)]
        theta = m["theta"]
        sign_side = 1.0 if theta >= 0 else -1.0
        for v in dup_verts:
            uv_v = sum(lp[uv_layer].uv.y for lp in v.link_loops) / max(1, len(v.link_loops))
            s = max(0.0, min(1.0, 1.0 - uv_v))
            p = v.co.copy()
            rad_xy = Vector((p.x - head_center.x, p.y - head_center.y, 0.0))
            rad_dir = rad_xy.normalized() if rad_xy.length > 1e-4 else Vector((sign_side, 0.0, 0.0))
            tang_xy = Vector((-rad_dir.y, rad_dir.x, 0.0))
            flare = math.sin(min(1.0, s * 0.88) * math.pi) * 0.022 + (s ** 1.6) * 0.024
            swirl = (0.012 if (c_i % 2 == 0) else -0.011) * (s ** 1.25)
            lift = (s ** 1.65) * 0.018 + 0.008 * math.sin(s * math.pi)
            v.co = p + rad_dir * flare + tang_xy * swirl + Vector((0.0, 0.0, lift))
            cloned_vert_list.append(v)
        for f in dup_faces:
            f.material_index = 3  # MatHairCrown (100% lavanda en la capa aérea superior/lateral)

    # Deformar las 300 islas originales
    for m in isl_meta:
        comp = m["comp"]
        c = m["c"]
        theta = m["theta"]
        abs_th = abs(theta)
        q = m["layer_q"]

        h_val = int(hashlib.md5(f"isl_{m['idx']}".encode()).hexdigest()[:8], 16)
        rnd_a = ((h_val & 0xFF) / 255.0) * 2.0 - 1.0
        rnd_b = (((h_val >> 8) & 0xFF) / 255.0) * 2.0 - 1.0

        is_streak = m["idx"] in streak_ids
        is_lower_lime = (m["min_z"] <= 1.398) and (q < 0.52) and (abs_th > 0.38)
        is_high_crown = (m["min_z"] > 1.398)

        if is_streak:
            mat_idx = 2  # MatHairStreak (reflejo difuso verde lima sobre lavanda)
        elif is_high_crown:
            mat_idx = 3  # MatHairCrown (100% lavanda para todo el flequillo frontal y coronilla)
        elif is_lower_lime or (q < 0.36 and abs_th > 0.28):
            mat_idx = 1  # MatHairInner (lavanda profundo arriba + degradado verde suave en puntas bajas)
        else:
            mat_idx = 0  # MatHairOuter (lavanda + degradado suave verde en puntas bajas)

        island_faces = set()
        for v in comp:
            for f in v.link_faces:
                island_faces.add(f)
            uv_v = sum(lp[uv_layer].uv.y for lp in v.link_loops) / max(1, len(v.link_loops))
            s = max(0.0, min(1.0, 1.0 - uv_v))
            p = v.co.copy()

            rad_xy = Vector((p.x - head_center.x, p.y - head_center.y, 0.0))
            rad_dir = rad_xy.normalized() if rad_xy.length > 1e-4 else Vector((math.sin(theta), -math.cos(theta), 0.0))
            tang_xy = Vector((-rad_dir.y, rad_dir.x, 0.0))

            side_back_mask = max(0.0, min(1.0, (abs_th - 0.58) / 0.38))

            # Doble arco esponjoso en coronilla con raya central
            crown_k = max(0.0, min(1.0, (p.z - 1.485) / 0.095)) * math.sin(min(1.0, s * 2.2) * math.pi * 0.5)
            part_notch = 1.0 - math.exp(-((abs(p.x) / 0.020) ** 2))
            dz_crown = 0.016 * crown_k * part_notch * (0.55 + 0.45 * q)

            # Volumen esponjoso lateral y trasero
            belly = math.sin(min(1.0, s * 0.88) * math.pi)
            puff_amp = (0.008 + 0.025 * q) * side_back_mask + (0.003 * q) * (1.0 - side_back_mask)
            d_rad = puff_amp * belly

            if side_back_mask > 0.05:
                s_wave = math.sin(s * math.pi * 2.0 + rnd_a * 1.5) * (s ** 1.15)
                flick = (max(0.0, s - 0.55) / 0.45) ** 1.85
                d_rad += side_back_mask * (0.006 * s_wave * (0.4 + 0.6 * q) + (0.010 + 0.018 * q + 0.006 * rnd_b) * flick)
                d_tang = side_back_mask * (0.007 * rnd_a * (s ** 1.4) + 0.005 * math.sin(s * 4.2 + rnd_b) * s)
                dz_flick = side_back_mask * (0.005 + 0.010 * q) * flick
            else:
                d_tang = 0.0
                dz_flick = 0.0

            # Peinado de flequillo anime continuo en espacio (p, s) para no separar tapas de mechón
            v_theta = math.atan2(p.x - head_center.x, -(p.y - head_center.y))
            front_w = (
                max(0.0, min(1.0, (0.72 - abs(v_theta)) / 0.26))
                * max(0.0, min(1.0, (p.z - 1.385) / 0.045))
                * max(0.0, min(1.0, (-0.025 - p.y) / 0.035))
            )
            dy_bang = (-0.012 * math.sin(min(1.0, s * 0.90) * math.pi) - 0.005 * (s ** 1.4)) * front_w
            w_c = math.exp(-((p.x + 0.002) / 0.017) ** 2)
            dx_center = (0.014 * (s ** 1.35) + (0.003 - p.x) * 0.30 * (s ** 1.1)) * w_c * front_w
            dz_center = (0.017 * (s ** 1.20) + 0.004 * math.sin(s * math.pi)) * w_c * front_w

            w_gl = math.exp(-((p.x + 0.026) / 0.016) ** 2)
            dx_gap_l = -0.013 * (s ** 1.25) * w_gl * front_w
            dz_gap_l = 0.022 * (s ** 1.15) * w_gl * front_w

            w_gr = math.exp(-((p.x - 0.026) / 0.016) ** 2)
            dx_gap_r = 0.014 * (s ** 1.25) * w_gr * front_w
            dz_gap_r = 0.022 * (s ** 1.15) * w_gr * front_w

            w_fr = math.exp(-((abs(p.x) - 0.054) / 0.016) ** 2)
            frame_s = max(0.0, (s - 0.42) / 0.58) ** 1.5
            dx_frame = -math.copysign(0.006, p.x if abs(p.x) > 1e-4 else 1.0) * frame_s * w_fr * max(0.0, min(1.0, (-0.025 - p.y) / 0.04))

            d_bang = Vector((
                dx_center + dx_gap_l + dx_gap_r + dx_frame,
                dy_bang,
                dz_center + dz_gap_l + dz_gap_r,
            ))

            new_p = p + rad_dir * d_rad + tang_xy * d_tang + Vector((0.0, 0.0, dz_crown + dz_flick)) + d_bang

            # Despeje limpio respecto a la capucha trasera y al borde del cuello de la capucha
            if new_p.y > 0.075 and new_p.z < 1.425:
                hood_push = max(0.0, (1.425 - new_p.z) / 0.095) * max(0.0, (new_p.y - 0.075) / 0.065)
                new_p.z += 0.026 * min(1.2, hood_push)
                new_p.y -= 0.012 * min(1.2, hood_push)
            if new_p.z < 1.368 and 0.064 < abs(new_p.x) < 0.148 and -0.065 < new_p.y < 0.095:
                hood_rim_k = max(0.0, min(1.0, (1.368 - new_p.z) / 0.055))
                side_in = (abs(new_p.x) - 0.064) * 0.42 * hood_rim_k
                new_p.x -= math.copysign(side_in, new_p.x)
                new_p.z += 0.024 * hood_rim_k
                new_p.y -= 0.008 * hood_rim_k

            v.co = new_p

        for f in island_faces:
            f.material_index = mat_idx

    # Ahoge superior arqueado limpio y afilado en 100% lavanda (slot 3 = MatHairCrown)
    ahoge_pts = catmull_rom_chain([
        ( 0.002,  0.010, 1.588),
        (-0.022,  0.004, 1.624),
        ( 0.012, -0.006, 1.634),
        ( 0.048, -0.014, 1.616),
        ( 0.072, -0.018, 1.592),
    ], samples_per_seg=7)
    ahoge_verts = append_flat_ribbon_to_bmesh(
        bm, uv_layer, ahoge_pts, width_base=0.014, thick_base=0.0056,
        normal_hint=Vector((0.0, -0.82, 0.57)).normalized(), mat_index=3,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.index_update()
    ahoge_indices = [v.index for v in ahoge_verts]
    cloned_indices = [v.index for v in cloned_vert_list]
    bm.to_mesh(me)
    bm.free()

    # Pesos para ahoge y para las cintas aéreas clonadas
    vg_ah1 = hair_obj.vertex_groups.get("J_Sec_Hair_Ahoge_01") or hair_obj.vertex_groups.new(name="J_Sec_Hair_Ahoge_01")
    vg_ah2 = hair_obj.vertex_groups.get("J_Sec_Hair_Ahoge_02") or hair_obj.vertex_groups.new(name="J_Sec_Hair_Ahoge_02")
    vg_head = hair_obj.vertex_groups.get("J_Bip_C_Head") or hair_obj.vertex_groups.new(name="J_Bip_C_Head")

    n_ah = len(ahoge_indices)
    for k_i, vi in enumerate(ahoge_indices):
        t_ring = (k_i // 6) / max(1, (n_ah // 6) - 1)
        if t_ring < 0.25:
            w_h = 1.0 - t_ring / 0.25
            vg_head.add([vi], w_h, "REPLACE")
            vg_ah1.add([vi], 1.0 - w_h, "REPLACE")
        elif t_ring < 0.62:
            w2 = (t_ring - 0.25) / 0.37
            vg_ah1.add([vi], 1.0 - w2, "REPLACE")
            vg_ah2.add([vi], w2, "REPLACE")
        else:
            vg_ah2.add([vi], 1.0, "REPLACE")

    for vi in cloned_indices:
        co = me.vertices[vi].co
        _, near_idx, _ = kd.find(co)
        for grp_idx, w in orig_weights[near_idx]:
            hair_obj.vertex_groups[grp_idx].add([vi], w, "REPLACE")

    # Hybrid Sphere-Proxy Normal Transfer (preservando normales geométricas puras en el ahoge para evitar z-fighting del outline)
    ahoge_set = set(ahoge_indices)
    proxy_center = Vector((0.0, 0.020, 1.465))
    loop_normals = []
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            raw_n = me.vertices[vi].normal
            if vi in ahoge_set:
                loop_normals.append(raw_n)
                continue
            p = me.vertices[vi].co
            sph = Vector(((p.x - proxy_center.x), (p.y - proxy_center.y), (p.z - proxy_center.z) * 0.82))
            sph = sph.normalized() if sph.length > 1e-5 else Vector((0.0, 0.0, 1.0))
            loop_normals.append(raw_n.lerp(sph, 0.55).normalized())
    me.normals_split_custom_set(loop_normals)

    # Escalonar física SpringBone por capas
    sb = arm.data.vrm_addon_extension.spring_bone1
    hair_springs = [sp for sp in sb.springs if sp.vrm_name == "Hair"]
    tiers = [
        (0.50, 0.40, 0.015),
        (0.31, 0.25, 0.028),
        (0.19, 0.18, 0.038),
    ]
    for idx, sp in enumerate(hair_springs):
        stiff, drag, grav = tiers[idx % 3]
        n_j = max(1, len(sp.joints))
        for j_i, j in enumerate(sp.joints):
            tip_k = j_i / max(1, n_j - 1)
            j.stiffness = max(0.14, stiff * (1.0 - 0.22 * tip_k))
            j.drag_force = drag
            j.gravity_power = grav


# El usuario eligió los auriculares del v3 pero más chicos: copas, horquilla y vincha escaladas.
HP_SCALE = 0.78


def create_accessories_mesh(arm, body_obj, mat_hp, mat_cord):
    """Crea malla separada `Accessories` con los auriculares acolchados del v3 achicados a HP_SCALE y los topes de cordón."""
    me_body = body_obj.data
    vg_map = {g.name: g.index for g in body_obj.vertex_groups}
    cord_tips = {}
    for side in ("L", "R"):
        g_idx = vg_map.get(f"J_Sec_{side}_HoodString2_end_01")
        pts = []
        if g_idx is not None:
            for v in me_body.vertices:
                if any(g.group == g_idx and g.weight > 0.25 for g in v.groups):
                    pts.append(body_obj.matrix_world @ v.co)
        if pts:
            min_z = min(p.z for p in pts)
            low_pts = [p for p in pts if p.z <= min_z + 0.008]
            cord_tips[side] = sum(low_pts, Vector((0, 0, 0))) / len(low_pts)

    acc_me = bpy.data.meshes.new("Accessories")
    acc_obj = bpy.data.objects.new("Accessories", acc_me)
    bpy.context.scene.collection.objects.link(acc_obj)
    acc_obj.parent = arm
    mod = acc_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm

    acc_me.materials.append(mat_hp)    # slot 0
    acc_me.materials.append(mat_cord)  # slot 1

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    hp_verts = []
    # 1) Copas over-ear grandes y acolchadas apoyadas arriba sobre el cuello de la capucha
    for sign_x in (1.0, -1.0):
        center = Vector((sign_x * 0.056, -0.044, 1.334))
        inward = Vector((-sign_x * 0.86, 0.44, 0.24)).normalized()
        up_hint = Vector((-sign_x * 0.14, -0.18, 0.97)).normalized()
        up_axis = (up_hint - inward * up_hint.dot(inward)).normalized()
        fwd_axis = inward.cross(up_axis).normalized()

        profile = [
            ( 0.008, 0.02, 0.02, 0.86),  # centro malla acústica interior
            ( 0.009, 0.58, 0.62, 0.86),  # borde malla interior
            ( 0.016, 0.64, 0.68, 0.54),  # cara interna almohadilla
            ( 0.026, 0.86, 0.90, 0.54),  # corona esponjosa almohadilla
            ( 0.022, 1.03, 1.05, 0.54),  # abombado lateral almohadilla
            ( 0.008, 1.04, 1.06, 0.54),  # costado almohadilla
            ( 0.002, 0.97, 0.99, 0.18),  # costura hacia carcasa
            ( 0.000, 0.99, 1.00, 0.18),  # labio carcasa exterior
            (-0.013, 0.96, 0.97, 0.18),  # cuerpo carcasa
            (-0.018, 0.86, 0.88, 0.22),  # aro biselado sutil
            (-0.023, 0.76, 0.78, 0.14),  # tapa escalonada
            (-0.027, 0.56, 0.58, 0.14),  # domo exterior
            (-0.029, 0.04, 0.04, 0.14),  # centro tapa externa
        ]
        rx_f, rz_u = 0.044 * HP_SCALE, 0.051 * HP_SCALE
        n_seg = 28
        cup_rings = []
        for ax_off, sf, su, u_uv in profile:
            ring = []
            for k in range(n_seg):
                ang = (k / n_seg) * 2.0 * math.pi
                p = (center
                     + inward * (ax_off * HP_SCALE)
                     + fwd_axis * (math.cos(ang) * rx_f * sf)
                     + up_axis * (math.sin(ang) * rz_u * su))
                v = bm.verts.new(p)
                hp_verts.append(v)
                ring.append((v, u_uv, k / n_seg))
            cup_rings.append(ring)

        for r_i in range(len(cup_rings) - 1):
            r0, r1 = cup_rings[r_i], cup_rings[r_i + 1]
            u_use = r0[0][1]
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                fc = bm.faces.new((r0[k][0], r0[kn][0], r1[kn][0], r1[k][0]))
                fc.material_index = 0
                fc.smooth = True
                for lp, (_, _, vv) in zip(fc.loops, (r0[k], r0[kn], r1[kn], r1[k])):
                    lp[uv_layer].uv = (u_use, vv)

        # Horquilla / brazo conector desde la carcasa hacia la vincha trasera
        yoke_pts = catmull_rom_chain([
            (sign_x * 0.072, -0.048, 1.338),
            (sign_x * 0.078, -0.042, 1.352),
            (sign_x * 0.074, -0.026, 1.356),
        ], samples_per_seg=4)
        y_rings = []
        for yi, yp in enumerate(yoke_pts):
            t_v = Vector((-sign_x * 0.2, 0.8, 0.5)).normalized()
            s1 = Vector((sign_x * 0.9, 0.2, 0.0)).normalized()
            s2 = t_v.cross(s1).normalized()
            ring = []
            for ang in (0.0, 1.57, 3.14, 4.71):
                v = bm.verts.new(Vector(yp) + s1 * (math.cos(ang) * 0.008 * HP_SCALE) + s2 * (math.sin(ang) * 0.011 * HP_SCALE))
                hp_verts.append(v)
                ring.append(v)
            y_rings.append(ring)
        for ri in range(len(y_rings) - 1):
            r0, r1 = y_rings[ri], y_rings[ri + 1]
            for k in range(4):
                kn = (k + 1) % 4
                fc = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
                fc.material_index = 0
                fc.smooth = True
                for lp in fc.loops:
                    lp[uv_layer].uv = (0.18, 0.5)

    # 2) Vincha trasera gruesa acolchada descansando encima del borde superior de la capucha en la nuca
    band_ctrl = [
        ( 0.072, -0.028, 1.338),
        ( 0.094,  0.004, 1.348),
        ( 0.098,  0.046, 1.356),
        ( 0.062,  0.090, 1.362),
        ( 0.000,  0.108, 1.366),
        (-0.062,  0.090, 1.362),
        (-0.098,  0.046, 1.356),
        (-0.094,  0.004, 1.348),
        (-0.072, -0.028, 1.338),
    ]
    band_pts = catmull_rom_chain(band_ctrl, samples_per_seg=6)
    band_rings = []
    for i, p in enumerate(band_pts):
        if i == 0:
            tang = (band_pts[1] - band_pts[0]).normalized()
        elif i == len(band_pts) - 1:
            tang = (band_pts[-1] - band_pts[-2]).normalized()
        else:
            tang = (band_pts[i + 1] - band_pts[i - 1]).normalized()
        rad_out = Vector((p.x, p.y - 0.02, 0.0))
        rad_out = rad_out.normalized() if rad_out.length > 1e-4 else Vector((0.0, 1.0, 0.0))
        rad_out = (rad_out - tang * rad_out.dot(tang)).normalized()
        binorm = tang.cross(rad_out).normalized()

        w_h, th_r = 0.0150 * HP_SCALE, 0.0075 * HP_SCALE
        sec = [
            (-w_h, -th_r * 0.6), (-w_h * 0.85, th_r), (0.0, th_r * 1.15), (w_h * 0.85, th_r),
            (w_h, -th_r * 0.6), (w_h * 0.75, -th_r * 1.15), (0.0, -th_r * 1.2), (-w_h * 0.75, -th_r * 1.15),
        ]
        ring = []
        for sb_y, sr_x in sec:
            v = bm.verts.new(p + binorm * sb_y + rad_out * sr_x)
            hp_verts.append(v)
            ring.append(v)
        band_rings.append(ring)

    for i in range(len(band_rings) - 1):
        r0, r1 = band_rings[i], band_rings[i + 1]
        for k in range(8):
            kn = (k + 1) % 8
            fc = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            fc.material_index = 0
            fc.smooth = True
            for lp in fc.loops:
                lp[uv_layer].uv = (0.18 if k in (1, 2, 3) else 0.54, 0.5)

    # 3) Topes rectangulares ciruela oscuro en las puntas de los cordones
    cord_new_verts = {"L": [], "R": []}
    for side, tip_co in cord_tips.items():
        for box_cz, wx, wy, wz in (
            (tip_co.z + 0.004, 0.0058, 0.0038, 0.0070),
            (tip_co.z - 0.008, 0.0032, 0.0020, 0.0068),
        ):
            b_res = bmesh.ops.create_cube(bm, size=1.0)
            b_vs = b_res["verts"]
            for v in b_vs:
                v.co.x = tip_co.x + v.co.x * (2.0 * wx)
                v.co.y = tip_co.y - 0.002 + v.co.y * (2.0 * wy)
                v.co.z = box_cz + v.co.z * (2.0 * wz)
                cord_new_verts[side].append(v)
            for f in set(fc for v in b_vs for fc in v.link_faces):
                f.material_index = 1
                f.smooth = False
                for lp in f.loops:
                    lp[uv_layer].uv = (0.50, 0.25)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.index_update()
    hp_indices = [v.index for v in hp_verts]
    cord_indices = {s: [v.index for v in vs] for s, vs in cord_new_verts.items()}
    bm.to_mesh(acc_me)
    bm.free()

    vg_uch = acc_obj.vertex_groups.new(name="J_Bip_C_UpperChest")
    vg_neck = acc_obj.vertex_groups.new(name="J_Bip_C_Neck")
    vg_uch.add(hp_indices, 0.85, "REPLACE")
    vg_neck.add(hp_indices, 0.15, "REPLACE")

    for side, idxs in cord_indices.items():
        if idxs:
            vg_cs = acc_obj.vertex_groups.new(name=f"J_Sec_{side}_HoodString2_end_01")
            vg_cs.add(idxs, 1.0, "REPLACE")


def sculpt_hoodie_and_baggy_cargo(body_obj):
    """Buzo y pantalón cargo mucho más oversize (mangas largas, capucha arrugada atrás, cargo amontonado en tobillos)."""
    me = body_obj.data
    top_slots = {i for i, m in enumerate(me.materials) if m and "Tops_01_CLOTH" in m.name}
    bot_slots = {i for i, m in enumerate(me.materials) if m and "Bottoms_01_CLOTH" in m.name}

    top_verts = set()
    bot_verts = set()
    for p in me.polygons:
        if p.material_index in top_slots:
            top_verts.update(p.vertices)
        elif p.material_index in bot_slots:
            bot_verts.update(p.vertices)

    vg_ll = body_obj.vertex_groups.get("J_Bip_L_LowerArm") or body_obj.vertex_groups.new(name="J_Bip_L_LowerArm")
    vg_lh = body_obj.vertex_groups.get("J_Bip_L_Hand") or body_obj.vertex_groups.new(name="J_Bip_L_Hand")
    vg_rl = body_obj.vertex_groups.get("J_Bip_R_LowerArm") or body_obj.vertex_groups.new(name="J_Bip_R_LowerArm")
    vg_rh = body_obj.vertex_groups.get("J_Bip_R_Hand") or body_obj.vertex_groups.new(name="J_Bip_R_Hand")

    cuff_reweight = []

    for vi in top_verts:
        co = me.vertices[vi].co.copy()
        orig_ax = abs(co.x)

        # 1) Mangas largas oversize + hombro caído + puño extendido (+3.2 cm, cubriendo mitad del dorso sin tapar dedos!)
        if orig_ax > 0.14 and co.z > 1.08:
            t_arm = max(0.0, min(1.0, (orig_ax - 0.14) / (0.544 - 0.14)))
            # Volumen generoso colgante hasta antes del puño (se ciñe limpio al entrar al puño acanalado >0.51)
            cuff_taper = max(0.0, min(1.0, (0.535 - orig_ax) / 0.040)) if orig_ax > 0.495 else 1.0
            puff = math.sin(min(1.0, t_arm * 0.95) * math.pi) * (0.55 + 0.85 * (t_arm ** 1.15)) * (0.28 + 0.72 * cuff_taper)
            # Pliegues suaves de tela acumulada antes del puño
            pleat = 1.0 + 0.18 * math.sin(t_arm * math.pi * 4.5) * (t_arm ** 1.2)
            rad = Vector((0.0, co.y - 0.0255, co.z - 1.2742))
            if rad.length > 1e-4:
                rad_n = rad.normalized()
                # Más abultamiento lateral/inferior que frontal para no rozar pecho al cruzar brazos
                dr = 0.024 * puff * pleat
                dz_drop = -0.024 * puff * max(0.0, -rad_n.z + 0.42)
                co = co + rad_n * dr + Vector((0.0, 0.0, dz_drop))

            # Extender puño acanalado +3.2 cm hacia la mano (termina en |x|=0.576, antes de Thumb2=0.582 y nudillos=0.609)
            if orig_ax > 0.495:
                u_ext = max(0.0, min(1.0, (orig_ax - 0.495) / (0.544 - 0.495)))
                co.x += math.copysign(0.032 * u_ext, co.x)
                # Suave ajuste radial en la boca extendida del puño
                dy_c = co.y - 0.0255
                dz_c = co.z - 1.2742
                rc = math.hypot(dy_c, dz_c)
                if rc > 0.042:
                    squeeze = 0.22 * (u_ext ** 1.2)
                    co.y = 0.0255 + dy_c * (1.0 - squeeze)
                    co.z = 1.2742 + dz_c * (1.0 - squeeze)
                if orig_ax > 0.515:
                    w_hand = 0.65 * max(0.0, min(1.0, (orig_ax - 0.515) / (0.544 - 0.515)))
                    cuff_reweight.append((vi, co.x > 0.0, w_hand))

        # 2) Capucha trasera grande y arrugada, dejando borde superior acolchado por debajo de la vincha (z ~ 1.365)
        elif co.z > 1.20 and orig_ax < 0.23 and co.y > 0.005:
            back_k = max(0.0, min(1.0, (co.y - 0.02) / 0.11))
            rim_cap = max(0.0, min(1.0, (1.365 - co.z) / 0.055))
            # Bolsa trasera cae y se abomba hacia atrás/afuera con arrugas asimétricas
            pouch_y = (0.048 + 0.020 * math.sin(max(0.0, min(1.0, (1.36 - co.z) / 0.15)) * math.pi)) * back_k * (0.25 + 0.75 * rim_cap)
            wrinkle = 0.009 * math.sin(co.x * 46.0 + co.z * 32.0) * back_k * rim_cap
            co.y += pouch_y + wrinkle
            co.x += math.copysign(0.026 * back_k * (0.35 + 0.65 * rim_cap), co.x if abs(co.x) > 1e-4 else 1.0)
            if co.z < 1.355:
                co.z -= 0.022 * back_k * max(0.0, min(1.0, (1.355 - co.z) / 0.11))
            else:
                # Mantener borde superior justo debajo de la vincha de los auriculares (z ~ 1.365)
                co.z = min(co.z, 1.365)

        # 3) Costados de cuello y hombros caídos oversize + abombado suave encima del elástico (sin inflar frente pecho)
        elif orig_ax <= 0.19:
            if co.z >= 1.28 and -0.07 < co.y < 0.06 and 0.055 < orig_ax < 0.14:
                co.x += math.copysign(0.011, co.x)
            elif 0.79 <= co.z <= 1.24:
                t_waist = math.sin(max(0.0, min(1.0, (co.z - 0.785) / (0.94 - 0.785))) * math.pi) if co.z < 0.94 else 0.0
                if co.y >= -0.07:
                    co.x += math.copysign(0.012, co.x if abs(co.x) > 1e-4 else 1.0) * (0.35 + 0.65 * (1.0 - max(0.0, min(1.0, (1.24 - co.z) / 0.30))))
                    co.y += 0.010 * (1.0 if co.y > 0.0 else 0.4)
                else:
                    # Frente del torso muy contenido (<= +5 mm) para no atravesar brazos en cruzar_brazos/tomar_te
                    co.y -= 0.005 * t_waist
                    co.x += math.copysign(0.008 * max(0.0, (orig_ax - 0.04) / 0.12), co.x if abs(co.x) > 1e-4 else 1.0)

        me.vertices[vi].co = co

    for vi, is_left, w_hand in cuff_reweight:
        vg_la, vg_hd = (vg_ll, vg_lh) if is_left else (vg_rl, vg_rh)
        vg_la.add([vi], 1.0 - w_hand, "REPLACE")
        vg_hd.add([vi], w_hand, "REPLACE")

    # 4) Cargo muy ancho y amontonado sobre las zapatillas en los tobillos (z < 0.755, caída continua desde bajo el buzo)
    for vi in bot_verts:
        co = me.vertices[vi].co
        if co.z >= 0.755:
            continue
        leg_cx = 0.0772 if co.x >= 0.0 else -0.0772
        t_down = max(0.0, min(1.0, (0.755 - co.z) / (0.755 - 0.088)))
        leg_cy = 0.005 + 0.027 * t_down

        rx = co.x - leg_cx
        ry = co.y - leg_cy
        r_len = math.hypot(rx, ry)
        if r_len < 1e-5:
            continue
        nx, ny = rx / r_len, ry / r_len

        crotch_guard = 1.0
        if co.z > 0.64 and abs(co.x) < 0.052:
            crotch_guard = max(0.56, (abs(co.x) - 0.012) / 0.040)
        inner_seam = (0.72 if co.z < 0.62 else 0.68) if (co.x * rx <= 0) else 1.0

        ramp_top = min(1.0, t_down / 0.30) ** 1.05
        # Caída ancha y recta desde abajo del elástico (sin escalón triangular en cadera)
        baggy_env = (0.28 + 0.72 * ramp_top) * (0.76 + 0.24 * t_down) * crotch_guard
        fold_wave = 1.0 + 0.10 * math.sin(t_down * math.pi * 4.2 + ny * 0.8)

        stack_bump = 0.0
        if co.z < 0.30:
            stack_t = max(0.0, min(1.0, (0.30 - co.z) / (0.30 - 0.088)))
            stack_bump = 0.014 * math.sin(stack_t * math.pi * 5.0 + nx * 1.4) * (stack_t ** 0.7)
            if 0.11 <= co.z <= 0.28:
                stack_bump += 0.010 * math.sin(((0.28 - co.z) / 0.17) * math.pi)

        expand = 0.054 * baggy_env * fold_wave + stack_bump

        pocket_bump = 0.0
        if 0.42 <= co.z <= 0.65 and (co.x * rx > 0) and abs(rx) > 0.052:
            pz_k = math.sin(((co.z - 0.42) / 0.23) * math.pi)
            pocket_bump = 0.015 * pz_k

        hem_cinch = 1.0
        if co.z < 0.13:
            hem_cinch = max(0.74, 1.0 - 0.22 * ((0.13 - co.z) / 0.088))

        dx_out = nx * (expand * inner_seam + pocket_bump)
        dy_out = ny * (expand * 1.02)
        if hem_cinch < 1.0:
            new_x = leg_cx + (rx + dx_out) * hem_cinch
            new_y = leg_cy + (ry + dy_out) * hem_cinch
        else:
            new_x = co.x + dx_out
            new_y = co.y + dy_out

        if co.x >= 0.0:
            new_x = max(0.008, new_x)
        else:
            new_x = min(-0.008, new_x)

        dz = 0.0
        if co.z < 0.32:
            hem_k = ((0.32 - co.z) / (0.32 - 0.088)) ** 1.20
            dz = -0.044 * min(1.08, hem_k)
            if co.y < -0.035 and (co.z + dz) < 0.042:
                dz = max(dz, 0.042 - co.z)

        me.vertices[vi].co = Vector((new_x, new_y, co.z + dz))

    me.update()


def render_comparison(scene, arm, render_dir):
    os.makedirs(render_dir, exist_ok=True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm.pose.bones["J_Bip_L_UpperArm"].rotation_quaternion = Euler((0, 0, -1.25), "XYZ").to_quaternion()
    arm.pose.bones["J_Bip_R_UpperArm"].rotation_quaternion = Euler((0, 0, 1.25), "XYZ").to_quaternion()
    arm.pose.bones["J_Bip_L_LowerArm"].rotation_quaternion = Euler((0, 0, -0.15), "XYZ").to_quaternion()
    arm.pose.bones["J_Bip_R_LowerArm"].rotation_quaternion = Euler((0, 0, 0.15), "XYZ").to_quaternion()
    bpy.ops.object.mode_set(mode="OBJECT")

    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("StudioAfterR2")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.72, 0.71, 0.75, 1.0)
        bg.inputs[1].default_value = 0.75

    # Desactivar sombras duras de raytrace del Sol en EEVEE (igual que Three.js MToon donde no hay auto-sombra dura en cuello)
    for nm, rot, en in (("KeySun", (55, 0, -20), 2.4), ("FillSun", (75, 0, 155), 0.9)):
        ld = bpy.data.lights.new(nm, "SUN")
        ld.energy = en
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)

    def snap(name, loc, tgt, scale):
        cd = bpy.data.cameras.new(name)
        cd.type = "ORTHO"
        cd.ortho_scale = scale
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(tgt) - Vector(loc)).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(co)
        scene.camera = co
        scene.render.filepath = os.path.join(render_dir, f"{name}.png")
        bpy.ops.render.render(write_still=True)

    snap("busto_frente", (0.0, -2.5, 1.35), (0.0, 0.0, 1.35), 0.58)
    snap("busto_34", (-1.35, -2.15, 1.38), (0.0, 0.0, 1.35), 0.60)
    snap("cuerpo_frente", (0.0, -3.0, 0.82), (0.0, 0.0, 0.82), 1.74)
    snap("cuerpo_perfil", (-3.0, 0.0, 0.82), (0.0, 0.0, 0.82), 1.74)
    snap("cuerpo_espalda", (0.0, 3.0, 0.82), (0.0, 0.0, 0.82), 1.74)
    snap("cuerpo_alto", (0.0, -2.2, 2.35), (0.0, 0.0, 0.90), 1.52)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0]
    tex_dir = argv[1]
    vrm_out = argv[2]
    render_dir = argv[3] if len(argv) > 3 else None

    clear_scene()
    bpy.ops.import_scene.vrm(filepath=vrm_in)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    hair_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.name == "Hair")
    body_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.name == "Body")
    face_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.name == "Face")

    mat_dict = upgrade_materials(tex_dir)
    add_ahoge_bones_and_spring(arm)
    sculpt_and_layer_hair(arm, hair_obj, mat_dict)
    create_accessories_mesh(arm, body_obj, mat_dict["headphones"], mat_dict["cordlocks"])
    sculpt_hoodie_and_baggy_cargo(body_obj)

    sk_count = len(face_obj.data.shape_keys.key_blocks) if face_obj.data.shape_keys else 0
    print(f"[UPGRADE_R2_CHECK] Face shape_keys={sk_count} Hair verts={len(hair_obj.data.vertices)} Body verts={len(body_obj.data.vertices)}")

    os.makedirs(os.path.dirname(os.path.abspath(vrm_out)), exist_ok=True)
    bpy.ops.export_scene.vrm(filepath=vrm_out, armature_object_name=arm.name)
    print(f"Exportado VRM R2: {vrm_out} ({os.path.getsize(vrm_out) / (1024*1024):.2f} MB)")

    if render_dir:
        render_comparison(bpy.context.scene, arm, render_dir)


if __name__ == "__main__":
    main()
