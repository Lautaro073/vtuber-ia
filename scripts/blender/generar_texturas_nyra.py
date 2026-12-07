"""Genera el set mejorado de texturas anime de alta definición para NYRA.vrm.

Toma las texturas base extraídas de NYRA.vrm (respetando máscaras alfa y UVs exactos)
y sintetiza versiones 2K/HD estilo ilustración anime fieles a la hoja de referencia:
  - Pelo en 3 variantes coordinadas (1024x2048 Lit + Shade):
      1) hair_outer: lavanda luminoso con trazos curvos orgánicos de mechón, sombra de partidura,
         brillo anime escalonado nítido ("angel ring") y puntas verde lima vibrantes en pincelada.
      2) hair_streak: mechón frontal derecho / capa inferior-cuello con verde lima intenso hasta arriba.
      3) hair_inner: capa profunda con oclusión violeta para simular el triple de densidad de pelo.
  - Rostro y mirada: piel cálida limpia (alfa intacto), rubor anime con rayitas diagonales, lunar nítido,
    esclerótica con sombra superior, iris verde-salvia/gris contrastado y delineado cat-eye dentro de UV.
  - Vestuario: buzo oversized y cargo baggy en violeta ciruela profundo con pliegues/costuras
    acentuados y zapatillas violetas con puntera, cordones y suela blanca.
"""
import math
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def alpha_composite_keep_mask(base_rgba, overlay_rgba):
    """Compone overlay_rgba sobre base_rgba pero conserva exactamente el canal alfa original de base_rgba."""
    orig_a = base_rgba.getchannel("A")
    comp = Image.alpha_composite(base_rgba.convert("RGBA"), overlay_rgba.convert("RGBA"))
    comp.putalpha(orig_a)
    return comp


def make_hair_texture(width=1024, height=2048, lime_start=0.74, inner_darken=0.0, seed=42, sheen_reflection=False):
    """Sintetiza textura de pelo anime 2D (Lit y Shade) en espacio UV de mechón VRoid (u=ancho, y=0 raíz -> y=1 punta)."""
    rng = np.random.default_rng(seed)
    u0 = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]      # (1, W)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]      # (H, 1): 0 = raíz arriba, 1 = punta abajo

    # 1) Leve flujo orgánico en S y convergencia hacia la punta para que las fibras no sean barras verticales rígidas
    u_center_pull = (u0 - 0.5) * (1.0 + 0.10 * (y ** 1.4)) + 0.5
    u_wave = 0.012 * np.sin(y * math.pi * 1.65 + u0 * 5.2) * np.sin(y * math.pi)
    u = np.clip(u_center_pull + u_wave, 0.0, 1.0)

    edge_dist = np.minimum(u0, 1.0 - u0) * 2.0
    ridge = np.clip(edge_dist ** 0.35, 0.0, 1.0)

    # 2) División discreta en cintas/sub-mechones estilo anime (para escalonar brillo y puntas con bordes limpios)
    n_bands = 11
    band_edges = np.linspace(0.0, 1.0, n_bands + 1)
    band_edges[1:-1] += rng.uniform(-0.022, 0.022, n_bands - 1)
    band_edges = np.sort(np.clip(band_edges, 0.0, 1.0))
    band_hl_off = rng.uniform(-0.032, 0.032, n_bands).astype(np.float32)
    band_tip_off = rng.uniform(-0.035, 0.035, n_bands).astype(np.float32)
    band_tone_off = rng.uniform(-7.0, 7.0, n_bands).astype(np.float32)

    hl_step = np.zeros_like(u)
    tip_step = np.zeros_like(u)
    tone_step = np.zeros_like(u)
    groove = np.zeros_like(u)

    for b_idx in range(n_bands):
        lo, hi = band_edges[b_idx], band_edges[b_idx + 1]
        mid = 0.5 * (lo + hi)
        half_w = max(0.012, 0.5 * (hi - lo))
        # Máscara suave pero definida por sub-mechón
        w_band = np.clip(1.0 - np.abs(u - mid) / (half_w * 1.08), 0.0, 1.0)
        hl_step += w_band * band_hl_off[b_idx]
        # Ligera variación orgánica sin picos duros (degradado airbrush como referencia)
        v_flame = ((u - mid) / half_w) ** 2 * 0.018
        tip_step += w_band * (band_tip_off[b_idx] + v_flame)
        tone_step += w_band * band_tone_off[b_idx]
        if b_idx > 0:
            # Línea de tinta anime en la frontera entre sub-mechones
            w_ink = rng.uniform(0.0032, 0.0068)
            g = np.exp(-0.5 * ((u - lo) / w_ink) ** 2) * rng.uniform(0.60, 0.92)
            groove = np.maximum(groove, g)

    # Fibras secundarias finas ahusadas
    for _ in range(32):
        c = rng.uniform(0.04, 0.96)
        w_ink = rng.uniform(0.0014, 0.0030)
        y_start = rng.uniform(0.0, 0.35)
        y_mask = np.clip((y - y_start) / 0.20, 0.0, 1.0)
        g = np.exp(-0.5 * ((u - c) / w_ink) ** 2) * rng.uniform(0.14, 0.32) * y_mask
        groove = np.maximum(groove, g)

    edge_ink = np.clip((0.088 - edge_dist) / 0.088, 0.0, 1.0) ** 1.40

    # 3) Paleta lila pálido polvoriento del v3 (conservando intacto el verde lima de la v2 en la sección 4)
    c_root = np.array([132, 114, 144], dtype=np.float32)      # sombra suave de raya/coronilla
    c_mid_hi = np.array([224, 212, 228], dtype=np.float32)    # lila pálido luminoso
    c_mid_lo = np.array([194, 180, 204], dtype=np.float32)    # lila grisáceo medio
    c_ink = np.array([88, 74, 102], dtype=np.float32)         # trazo tinta malva oscuro

    base = c_mid_lo[None, None, :] * (1.0 - ridge[:, :, None]) + c_mid_hi[None, None, :] * ridge[:, :, None]
    base = base + tone_step[:, :, None] * np.array([0.60, 0.55, 0.70], dtype=np.float32)

    root_k = np.clip(1.0 - y / 0.21, 0.0, 1.0) ** 1.55
    base = base * (1.0 - 0.68 * root_k[:, :, None]) + c_root[None, None, :] * (0.68 * root_k[:, :, None])

    # 4) Transición gradual estilo aerógrafo hacia verde lima en puntas o reflejo difuso de luz lateral (100% v2)
    if sheen_reflection:
        y_root_fade = np.clip((y - 0.28) / 0.22, 0.0, 1.0)
        y_root_fade = y_root_fade * y_root_fade * (3.0 - 2.0 * y_root_fade)
        y_gauss = np.exp(-0.5 * ((y - (0.61 + tip_step * 0.45)) / 0.21) ** 2)
        u_env = np.maximum(0.0, np.sin(np.clip(u0, 0.0, 1.0) * math.pi)) ** 0.72
        lime_k = np.clip(y_root_fade * y_gauss * u_env * 0.82, 0.0, 0.85)
    else:
        y_lime_edge = lime_start + tip_step
        lime_k = np.clip((y - y_lime_edge) / 0.18, 0.0, 1.0)
        lime_k = lime_k * lime_k * (3.0 - 2.0 * lime_k)

    c_lime_hi = np.array([218, 246, 128] if sheen_reflection else [206, 238, 108], dtype=np.float32)
    c_lime_lo = np.array([184, 228, 92] if sheen_reflection else [168, 212, 74], dtype=np.float32)
    c_lime_ink = np.array([94, 128, 48] if sheen_reflection else [88, 124, 38], dtype=np.float32)
    lime_body = c_lime_lo[None, None, :] * (1.0 - ridge[:, :, None]) + c_lime_hi[None, None, :] * ridge[:, :, None] + tone_step[:, :, None] * 0.45

    col = base * (1.0 - lime_k[:, :, None]) + lime_body * lime_k[:, :, None]
    ink_col = c_ink[None, None, :] * (1.0 - lime_k[:, :, None]) + c_lime_ink[None, None, :] * lime_k[:, :, None]

    ink_amt = np.clip(groove * 0.56 + edge_ink * 0.65, 0.0, 0.82)
    col = col * (1.0 - ink_amt[:, :, None]) + ink_col * ink_amt[:, :, None]

    # 5) Reflejo suave anime mate-satinado del v3 (sin franjas blancas plásticas)
    hl_y = 0.295 + hl_step
    dy = y - hl_y
    hl_band = np.clip(1.0 - np.abs(dy) / 0.072, 0.0, 1.0) ** 1.65
    hl_cut = np.clip(1.0 - groove * 0.90, 0.0, 1.0) * np.clip((edge_dist - 0.12) / 0.28, 0.0, 1.0)

    col_lit = col
    c_hl = (np.array([240, 234, 244], dtype=np.float32)[None, None, :] * (1.0 - lime_k[:, :, None])
            + np.array([245, 255, 184], dtype=np.float32)[None, None, :] * lime_k[:, :, None])
    hl_final = hl_band * hl_cut * 0.22
    col_lit = col_lit * (1.0 - hl_final[:, :, None]) + c_hl * hl_final[:, :, None]
    if sheen_reflection:
        # Halo suave luminoso en el centro del reflejo sin tapar fibras ni tinta (v2)
        spec_core = np.clip(lime_k * ridge * np.clip(1.0 - ink_amt, 0.0, 1.0), 0.0, 1.0) ** 1.35 * 0.28
        c_sheen_spec = np.array([238, 255, 182], dtype=np.float32)[None, None, :]
        col_lit = col_lit * (1.0 - spec_core[:, :, None]) + c_sheen_spec * spec_core[:, :, None]

    if inner_darken > 0.0:
        deep_tint = np.array([112, 94, 128], dtype=np.float32)
        amt = inner_darken * (1.0 - 0.42 * lime_k[:, :, None])
        col_lit = col_lit * (1.0 - amt) + deep_tint[None, None, :] * amt

    # 6) Textura Shade dedicada para MToon (lila pálido del v3 + sombra lima de la v2)
    shade_lav = col * np.array([0.72, 0.64, 0.78], dtype=np.float32)[None, None, :]
    lime_sh_mul = [0.64, 0.77, 0.50] if sheen_reflection else [0.62, 0.75, 0.46]
    shade_lime = col * np.array(lime_sh_mul, dtype=np.float32)[None, None, :]
    col_shade = shade_lav * (1.0 - lime_k[:, :, None]) + shade_lime * lime_k[:, :, None]
    col_shade = col_shade * (1.0 - hl_final[:, :, None] * 0.15) + c_hl * (hl_final[:, :, None] * 0.15)
    if inner_darken > 0.0:
        col_shade *= 0.85

    lit_img = Image.fromarray(np.clip(col_lit, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    shade_img = Image.fromarray(np.clip(col_shade, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    return lit_img, shade_img


def make_hair_sheen_texture(width=1024, height=2048, seed=77):
    """Variante con reflejo difuso verde lima sobre mechón lavanda (raíz y bordes lavanda)."""
    return make_hair_texture(width=width, height=height, lime_start=1.35, inner_darken=0.0, seed=seed, sheen_reflection=True)


def upgrade_hairback_texture(src_path):
    im = Image.open(src_path).convert("RGBA")
    arr = np.array(im, dtype=np.float32)
    rgb, a = arr[:, :, :3], arr[:, :, 3:4]
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    greenness = np.clip((rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])) / 35.0, 0.0, 1.0)
    blur = np.array(im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32)
    detail_lav = (rgb - blur) * 1.4
    detail_lime = (rgb - blur) * 1.9 * 0.8
    lav = np.stack([146.0 + lum * 72.0, 130.0 + lum * 68.0, 160.0 + lum * 62.0], axis=-1) + detail_lav
    lime = (np.stack([135.0 + lum * 68.0, 184.0 + lum * 58.0, 52.0 + lum * 42.0], axis=-1) + detail_lime) * 0.86
    out_rgb = lav * (1.0 - greenness[:, :, None]) + lime * greenness[:, :, None]
    return Image.fromarray(np.concatenate([np.clip(out_rgb, 0, 255), a], axis=-1).astype(np.uint8), mode="RGBA")


def upgrade_face_skin(src_path):
    """Piel anime cálida limpia preservando alfa 100% intacto (evita huecos en alpha_mode MASK)."""
    im = Image.open(src_path).convert("RGBA").resize((2048, 2048), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32)
    rgb, a = arr[:, :, :3], arr[:, :, 3:4]

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    out_rgb = np.stack([
        np.clip(r * 1.03 + 5.0, 0, 255),
        np.clip(g * 0.995 + 1.0, 0, 255),
        np.clip(b * 0.94 - 4.0, 0, 255),
    ], axis=-1)

    H, W = out_rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yn, xn = yy / H, xx / W

    # Rubor coral-rosado suave en mejillas y puente de nariz
    blush_l = np.exp(-(((xn - 0.295) / 0.082) ** 2 + ((yn - 0.636) / 0.040) ** 2))
    blush_r = np.exp(-(((xn - 0.705) / 0.082) ** 2 + ((yn - 0.636) / 0.040) ** 2))
    blush_nose = np.exp(-(((xn - 0.500) / 0.052) ** 2 + ((yn - 0.606) / 0.022) ** 2)) * 0.42
    blush = np.clip(blush_l + blush_r + blush_nose, 0.0, 1.0) * 0.30
    out_rgb = out_rgb * (1.0 - blush[:, :, None]) + np.array([238.0, 146.0, 152.0], dtype=np.float32) * blush[:, :, None]

    base_img = Image.fromarray(np.concatenate([np.clip(out_rgb, 0, 255), a], axis=-1).astype(np.uint8), mode="RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Rayitas diagonales de rubor anime compuestas con alpha_composite real
    for cx in (0.295, 0.705):
        for k in range(-3, 4):
            x0 = int((cx + k * 0.016 - 0.007) * W)
            y0 = int((0.648 + abs(k) * 0.002) * H)
            x1 = int(x0 + 0.013 * W)
            y1 = int(y0 - 0.019 * H)
            alpha_line = int(105 * (1.0 - abs(k) / 4.2))
            draw.line([(x0, y0), (x1, y1)], fill=(204, 102, 118, alpha_line), width=3)

    # Rabillo cat-eye agudo en las comisuras exteriores exactas de los huecos de ojos en _04.png
    eye_hole = a[:, :, 0] < 128
    # Ojo izquierdo en UV (xn ~ 0.25..0.42, yn ~ 0.48..0.59): buscar el píxel más externo (mínimo x)
    ey_l, ex_l = np.where(eye_hole & (xn < 0.45) & (xn > 0.22) & (yn > 0.46) & (yn < 0.62))
    if len(ex_l) > 0:
        idx_min = np.argmin(ex_l)
        ox, oy = int(ex_l[idx_min]), int(ey_l[idx_min])
        draw.polygon([(ox + 26, oy - 16), (ox + 6, oy + 6), (ox - 34, oy - 22)], fill=(20, 14, 28, 250))
        # Pliegue fino de párpado superior sobre el hueco real
        top_y = int(np.min(ey_l))
        mid_x = int(0.5 * (np.min(ex_l) + np.max(ex_l)))
        draw.arc([mid_x - 95, top_y - 26, mid_x + 95, top_y + 34], start=200, end=338, fill=(88, 60, 78, 175), width=4)

    # Ojo derecho en UV (xn ~ 0.58..0.78, yn ~ 0.48..0.59): buscar el píxel más externo (máximo x)
    ey_r, ex_r = np.where(eye_hole & (xn > 0.55) & (xn < 0.78) & (yn > 0.46) & (yn < 0.62))
    if len(ex_r) > 0:
        idx_max = np.argmax(ex_r)
        ox, oy = int(ex_r[idx_max]), int(ey_r[idx_max])
        draw.polygon([(ox - 26, oy - 16), (ox - 6, oy + 6), (ox + 34, oy - 22)], fill=(20, 14, 28, 250))
        top_y = int(np.min(ey_r))
        mid_x = int(0.5 * (np.min(ex_r) + np.max(ex_r)))
        draw.arc([mid_x - 95, top_y - 26, mid_x + 95, top_y + 34], start=202, end=340, fill=(88, 60, 78, 175), width=4)

    # Lunar característico nítido en la posición exacta original
    orig_gray = np.mean(rgb[int(0.76 * H):int(0.81 * H), int(0.53 * W):int(0.59 * W)], axis=-1)
    min_idx = np.unravel_index(np.argmin(orig_gray), orig_gray.shape)
    mx = int(0.53 * W) + int(min_idx[1])
    my = int(0.76 * H) + int(min_idx[0])
    r_mole = 6
    draw.ellipse([mx - r_mole - 1, my - r_mole - 1, mx + r_mole + 1, my + r_mole + 1], fill=(54, 34, 44, 110))
    draw.ellipse([mx - r_mole, my - r_mole, mx + r_mole, my + r_mole], fill=(28, 18, 24, 248))

    return alpha_composite_keep_mask(base_img, overlay)


def upgrade_body_skin(src_path):
    """Iguala exactamente el tono cálido marfil de piel del cuello/manos (_10.png) con Face_00_SKIN."""
    im = Image.open(src_path).convert("RGBA")
    arr = np.array(im, dtype=np.float32)
    rgb, a = arr[:, :, :3], arr[:, :, 3:4]
    out_rgb = np.stack([
        np.clip(rgb[:, :, 0] * 1.03 + 5.0, 0, 255),
        np.clip(rgb[:, :, 1] * 0.995 + 1.0, 0, 255),
        np.clip(rgb[:, :, 2] * 0.94 - 4.0, 0, 255),
    ], axis=-1)
    return Image.fromarray(np.concatenate([out_rgb, a], axis=-1).astype(np.uint8), mode="RGBA")


def upgrade_eyeline_and_lash(eyeline_path, eyelash_path, brow_path):
    """Delineado cat-eye grueso y mirada cool semi-entrecerrada (baja el borde inferior del delineado superior)."""
    el = Image.open(eyeline_path).convert("RGBA")
    arr = np.array(el, dtype=np.float32)
    H, W = arr.shape[:2]  # 256 x 1024
    alpha = arr[:, :, 3].copy()

    yy, xx = np.mgrid[0:H, 0:W]
    droop = ((xx < 146) | (xx > 878)) & (yy > 125)
    alpha[droop] = 0.0

    # Engrosar hacia abajo (~9 px) la barra negra del párpado superior para lograr la mirada cool/tsurime de la referencia
    shifted_down = np.zeros_like(alpha)
    shifted_down[8:, :] = alpha[:-8, :]
    shifted_mid = np.zeros_like(alpha)
    shifted_mid[4:, :] = alpha[:-4, :]
    thick_a = np.maximum(alpha, np.maximum(shifted_mid * 0.96, shifted_down * 0.85))
    dilated = np.array(Image.fromarray(thick_a.astype(np.uint8)).filter(ImageFilter.MaxFilter(5)), dtype=np.float32)
    new_a = np.clip(np.maximum(thick_a, dilated * 0.92) * 1.25, 0, 255)

    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[:, :, 0], out[:, :, 1], out[:, :, 2] = 14, 10, 20
    out[:, :, 3] = new_a.astype(np.uint8)
    el_img = Image.fromarray(out, mode="RGBA")

    wing = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(wing, "RGBA")
    draw.polygon([(225, 98), (144, 134), (109, 92)], fill=(14, 10, 20, 255))
    draw.polygon([(799, 98), (880, 134), (915, 92)], fill=(14, 10, 20, 255))
    el_img = Image.alpha_composite(el_img, wing)

    lash = Image.open(eyelash_path).convert("RGBA")
    la = np.array(lash, dtype=np.float32)
    la[:, :, :3] *= 0.32
    la_dil = np.array(Image.fromarray(la[:, :, 3].astype(np.uint8)).filter(ImageFilter.MaxFilter(3)), dtype=np.float32)
    la[:, :, 3] = np.clip(np.maximum(la[:, :, 3], la_dil * 0.85) * 1.30, 0, 255)

    brow = Image.open(brow_path).convert("RGBA")
    ba = np.array(brow, dtype=np.float32)
    ba[:, :, 0] = np.clip(ba[:, :, 0] * 0.68, 0, 255)
    ba[:, :, 1] = np.clip(ba[:, :, 1] * 0.60, 0, 255)
    ba[:, :, 2] = np.clip(ba[:, :, 2] * 0.74, 0, 255)
    ba_dil = np.array(Image.fromarray(ba[:, :, 3].astype(np.uint8)).filter(ImageFilter.MaxFilter(3)), dtype=np.float32)
    ba[:, :, 3] = np.clip(np.maximum(ba[:, :, 3], ba_dil * 0.70) * 1.25, 0, 255)

    return el_img, Image.fromarray(la.astype(np.uint8), mode="RGBA"), Image.fromarray(ba.astype(np.uint8), mode="RGBA")


def upgrade_eyewhite_and_iris(white_path, iris_path):
    ew = Image.open(white_path).convert("RGBA")
    w_arr = np.array(ew, dtype=np.float32)
    H, _ = w_arr.shape[:2]
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    top_sh = np.clip((0.45 - y) / 0.22, 0.0, 1.0) ** 1.35 * 0.36
    sh_col = np.array([156.0, 144.0, 178.0], dtype=np.float32)
    w_arr[:, :, :3] = w_arr[:, :, :3] * (1.0 - top_sh[:, :, None]) + sh_col[None, None, :] * top_sh[:, :, None]
    ew_out = Image.fromarray(np.clip(w_arr, 0, 255).astype(np.uint8), mode="RGBA")

    ir = Image.open(iris_path).convert("RGBA")
    i_arr = np.array(ir, dtype=np.float32)
    Hi, Wi = i_arr.shape[:2]
    yn = np.linspace(0.0, 1.0, Hi, dtype=np.float32)[:, None]
    rgb, a = i_arr[:, :, :3], i_arr[:, :, 3:4]
    upper_k = np.clip((0.53 - yn) / 0.26, 0.0, 1.0)
    lower_k = np.clip((yn - 0.48) / 0.28, 0.0, 1.0)
    rgb = rgb * (1.0 - 0.36 * upper_k[:, :, None]) + np.array([46.0, 52.0, 60.0], dtype=np.float32) * (0.36 * upper_k[:, :, None])
    sage = np.array([182.0, 214.0, 170.0], dtype=np.float32)
    lum = (rgb[:, :, 0] + rgb[:, :, 1] + rgb[:, :, 2]) / (3.0 * 255.0)
    mid_mask = np.clip((lum - 0.20) / 0.18, 0.0, 1.0) * np.clip((0.88 - lum) / 0.14, 0.0, 1.0)
    sage_amt = lower_k * mid_mask * 0.54
    rgb = rgb * (1.0 - sage_amt[:, :, None]) + sage[None, None, :] * sage_amt[:, :, None]
    ir_out = Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), a], axis=-1).astype(np.uint8), mode="RGBA")
    return ew_out, ir_out


def upgrade_cloth_purple(src_path, boost_folds=2.35, paint_cord_tips=False, add_ribbing=False):
    """Tela en ciruela oscuro apagado fiel a la referencia, con opción de puños/borde acanalados."""
    im = Image.open(src_path).convert("RGBA")
    arr = np.array(im, dtype=np.float32)
    rgb, a = arr[:, :, :3], arr[:, :, 3:4]
    H, W = rgb.shape[:2]

    blur = np.array(im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=14)), dtype=np.float32)
    lum_blur = (0.299 * blur[:, :, 0] + 0.587 * blur[:, :, 1] + 0.114 * blur[:, :, 2]) / 255.0
    lum_raw = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    fold_delta = (lum_raw - lum_blur) * boost_folds

    lit_lvl = np.clip(0.50 + (lum_blur - 0.20) * 1.25 + fold_delta * 2.0, 0.06, 1.12)
    c_dark = np.array([32.0, 21.0, 38.0], dtype=np.float32)
    c_mid = np.array([64.0, 43.0, 70.0], dtype=np.float32)
    c_hi = np.array([86.0, 60.0, 93.0], dtype=np.float32)

    low_k = np.clip(lit_lvl / 0.55, 0.0, 1.0)
    hi_k = np.clip((lit_lvl - 0.55) / 0.55, 0.0, 1.0)
    col_lit = c_dark[None, None, :] * (1.0 - low_k[:, :, None]) + c_mid[None, None, :] * low_k[:, :, None]
    col_lit = col_lit * (1.0 - hi_k[:, :, None]) + c_hi[None, None, :] * hi_k[:, :, None]

    if add_ribbing:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        yn, xn = yy / H, xx / W
        cuffs = ((xn < 0.31) | (xn > 0.69)) & (yn >= 0.39) & (yn <= 0.475)
        waist = (yn >= 0.91) & (yn <= 0.985)
        rib_mask = (cuffs | waist) & (a[:, :, 0] > 128)
        rib_wave = (1.0 + 0.11 * np.sin(xx * (2.0 * math.pi / 11.0)))[:, :, None]
        col_lit = np.where(rib_mask[:, :, None], col_lit * rib_wave, col_lit)

    if paint_cord_tips:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        yn, xn = yy / H, xx / W
        aglet_zone = (xn > 0.32) & (xn < 0.68) & (yn > 0.40) & (yn < 0.56) & (lum_raw > 0.35)
        col_lit[aglet_zone] = np.array([72.0, 48.0, 80.0], dtype=np.float32)

    col_shade = col_lit * np.array([0.64, 0.56, 0.70], dtype=np.float32)[None, None, :]
    lit_out = Image.fromarray(np.concatenate([np.clip(col_lit, 0, 255), a], axis=-1).astype(np.uint8), mode="RGBA")
    shade_out = Image.fromarray(np.concatenate([np.clip(col_shade, 0, 255), a], axis=-1).astype(np.uint8), mode="RGBA")
    return lit_out, shade_out


def upgrade_shoes_sneakers(src_path):
    """Zapatillas de lona ciruela oscuro apagado con suela completa, puntera y cordones claros."""
    im = Image.open(src_path).convert("RGBA")
    arr = np.array(im, dtype=np.float32)
    rgb, a = arr[:, :, :3], arr[:, :, 3:4]
    H, W = rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yn, xn = yy / H, xx / W

    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    dark_shoe = lum < 0.68
    c_canvas = np.stack([38.0 + lum * 54.0, 25.0 + lum * 40.0, 44.0 + lum * 60.0], axis=-1)

    alpha_mask = (a[:, :, 0] > 128).astype(np.uint8) * 255
    erode_img = Image.fromarray(alpha_mask)
    k_sz = max(9, int(round(19 * W / 1024.0)) | 1)
    for _ in range(3):
        erode_img = erode_img.filter(ImageFilter.MinFilter(k_sz))
    eroded = np.array(erode_img, dtype=np.float32) / 255.0
    d_sym = np.minimum(xn, 1.0 - xn)
    yn_seam = 0.388 + 1.859 * (d_sym - 0.103)
    sole_side = (a[:, :, 0] > 128) & (yn >= 0.385) & (yn > yn_seam)
    sole_toe = (a[:, :, 0] > 128) & (eroded < 0.5) & (yn > 0.84)
    rim_band = sole_side | sole_toe
    toe_cap = (((xn - 0.50) / 0.155) ** 2 + ((yn - 0.93) / 0.135) ** 2) < 1.0

    off_white = np.array([204.0, 194.0, 204.0], dtype=np.float32) * (0.88 + 0.14 * lum[:, :, None])
    out_rgb = rgb.copy()
    out_rgb[dark_shoe] = c_canvas[dark_shoe]
    white_zone = dark_shoe & (rim_band | toe_cap)
    out_rgb[white_zone] = off_white[white_zone]
    foxing = dark_shoe & (a[:, :, 0] > 128) & (yn >= 0.39) & (yn < 0.86) & (np.abs(yn - yn_seam) < 0.005)
    out_rgb[foxing] = np.array([36.0, 24.0, 42.0], dtype=np.float32)

    base_img = Image.fromarray(np.concatenate([np.clip(out_rgb, 0, 255), a], axis=-1).astype(np.uint8), mode="RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.arc([int(0.345 * W), int(0.795 * H), int(0.655 * W), int(1.065 * H)], start=195, end=345, fill=(40, 26, 46, 210), width=3)
    for ly in (0.62, 0.665, 0.71, 0.755):
        x0, x1 = int(0.442 * W), int(0.558 * W)
        y0, y1 = int((ly - 0.014) * H), int((ly + 0.014) * H)
        draw.line([(x0, y0), (x1, y1)], fill=(214, 206, 218, 245), width=6)
        draw.line([(x0, y1), (x1, y0)], fill=(198, 188, 204, 245), width=6)
        for ex in (x0, x1):
            draw.ellipse([ex - 4, int(ly * H) - 4, ex + 4, int(ly * H) + 4], fill=(32, 20, 38, 255))
    return alpha_composite_keep_mask(base_img, overlay)


def make_headphones_texture(size=512):
    """Textura 3 zonas para auriculares: u<0.36 carcasa grafito satinado, 0.36..0.72 almohadilla acolchada, u>=0.72 malla interior."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, 3] = 255
    u1, u2 = int(0.36 * size), int(0.72 * size)
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Zona 1: carcasa exterior grafito mate oscuro con sutil aro biselado
    shell_sh = (0.92 + 0.08 * np.sin(y * math.pi))[:, :, None]
    arr[:, :u1, :3] = np.clip(np.array([36.0, 33.0, 42.0]) * shell_sh, 0, 255).astype(np.uint8)
    rim_band = (np.abs(np.linspace(0.0, 1.0, u1, dtype=np.float32)[None, :] - 0.62) < 0.07)
    arr[:, :u1, :3] = np.where(rim_band[:, :, None], np.array([50, 46, 58], dtype=np.uint8), arr[:, :u1, :3])

    # Zona 2: almohadilla acolchada de cuero mate con pliegues radiales bien marcados
    pleats = (0.84 + 0.16 * np.sin(y * math.pi * 42.0))[:, :, None]
    pad = np.clip(np.array([26.0, 23.0, 31.0]) * pleats, 0, 255).astype(np.uint8)
    arr[:, u1:u2, :3] = np.broadcast_to(pad, (size, u2 - u1, 3))

    # Zona 3: malla acústica interior muy oscura con microtrama sutil
    yy, xx = np.mgrid[0:size, u2:size].astype(np.float32)
    mesh_pat = (0.88 + 0.12 * np.sin(xx * 0.9) * np.sin(yy * 0.9))[:, :, None]
    arr[:, u2:, :3] = np.clip(np.array([16.0, 14.0, 20.0]) * mesh_pat, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def generate_all(src_tex_dir, out_tex_dir):
    os.makedirs(out_tex_dir, exist_ok=True)
    h_out_lit, h_out_sh = make_hair_texture(1024, 2048, lime_start=0.74, inner_darken=0.0, seed=42)
    h_str_lit, h_str_sh = make_hair_sheen_texture(1024, 2048, seed=77)
    h_inn_lit, h_inn_sh = make_hair_texture(1024, 2048, lime_start=0.54, inner_darken=0.20, seed=99)
    h_top_lit, h_top_sh = make_hair_texture(1024, 2048, lime_start=1.45, inner_darken=0.0, seed=55)  # 100% lavanda para flequillo/coronilla/ahoge
    h_out_lit.save(os.path.join(out_tex_dir, "hair_outer_lit.png"))
    h_out_sh.save(os.path.join(out_tex_dir, "hair_outer_shade.png"))
    h_str_lit.save(os.path.join(out_tex_dir, "hair_streak_lit.png"))
    h_str_sh.save(os.path.join(out_tex_dir, "hair_streak_shade.png"))
    h_inn_lit.save(os.path.join(out_tex_dir, "hair_inner_lit.png"))
    h_inn_sh.save(os.path.join(out_tex_dir, "hair_inner_shade.png"))
    h_top_lit.save(os.path.join(out_tex_dir, "hair_crown_lit.png"))
    h_top_sh.save(os.path.join(out_tex_dir, "hair_crown_shade.png"))

    upgrade_hairback_texture(os.path.join(src_tex_dir, "_13.png")).save(os.path.join(out_tex_dir, "hair_back.png"))
    upgrade_face_skin(os.path.join(src_tex_dir, "_04.png")).save(os.path.join(out_tex_dir, "face_skin.png"))
    upgrade_body_skin(os.path.join(src_tex_dir, "_10.png")).save(os.path.join(out_tex_dir, "body_skin.png"))

    el, lash, brow = upgrade_eyeline_and_lash(
        os.path.join(src_tex_dir, "_09.png"),
        os.path.join(src_tex_dir, "_08.png"),
        os.path.join(src_tex_dir, "_07.png"),
    )
    el.save(os.path.join(out_tex_dir, "face_eyeline.png"))
    lash.save(os.path.join(out_tex_dir, "face_eyelash.png"))
    brow.save(os.path.join(out_tex_dir, "face_brow.png"))

    ew, ir = upgrade_eyewhite_and_iris(os.path.join(src_tex_dir, "_06.png"), os.path.join(src_tex_dir, "_02.png"))
    ew.save(os.path.join(out_tex_dir, "eye_white.png"))
    ir.save(os.path.join(out_tex_dir, "eye_iris.png"))

    tops_lit, tops_sh = upgrade_cloth_purple(os.path.join(src_tex_dir, "_12.png"), boost_folds=2.35, paint_cord_tips=True, add_ribbing=True)
    tops_lit.save(os.path.join(out_tex_dir, "tops_lit.png"))
    tops_sh.save(os.path.join(out_tex_dir, "tops_shade.png"))

    bot_lit, bot_sh = upgrade_cloth_purple(os.path.join(src_tex_dir, "_14.png"), boost_folds=2.45, paint_cord_tips=False, add_ribbing=False)
    bot_lit.save(os.path.join(out_tex_dir, "bottoms_lit.png"))
    bot_sh.save(os.path.join(out_tex_dir, "bottoms_shade.png"))

    upgrade_shoes_sneakers(os.path.join(src_tex_dir, "_15.png")).save(os.path.join(out_tex_dir, "shoes_lit.png"))
    make_headphones_texture(512).save(os.path.join(out_tex_dir, "headphones_lit.png"))
    print("TEXTURES_V2_OK:", out_tex_dir)


if __name__ == "__main__":
    generate_all(sys.argv[1], sys.argv[2])
