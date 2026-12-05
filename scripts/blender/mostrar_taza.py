"""Animación "mostrar_taza" para NYRA en Blender -> mostrar_taza.vrma.

Referencias estudiadas:
  - Tenor Woodz coffee mug (seungyoun-woodz-coffee-mug-gif-22841656): acerca la taza con ambas
    manos hacia la cámara a la altura del pecho, inclinándose apenas con sonrisa orgullosa.
  - Tenor Amelia Shepherd (greys-anatomy-amelia-shepherd-sipping-tea-gif-21586708): agarre natural
    a dos manos: mano derecha en el asa/costado derecho, mano izquierda envolviendo el costado
    izquierdo-inferior del cuerpo de la taza.

Duración: 75 cuadros @ 30fps = 2.50s (entrada limpia, 1.00s de sostén orgulloso f=24..54, regreso a reposo).
Usa exactamente la misma geometría de taza.glb (escala 0.8) y cuenta de anclaje que vrm.js / tomar_te.py.

Uso:
  blender --background --python scripts/blender/mostrar_taza.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/mostrar_taza.vrma [carpeta_renders]
"""
import math
import os
import sys

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloth_collision import (
    ClothCollider,
    audit_clip_detailed,
    fix_interpolated_frames,
    measure_continuity,
    resolve_both_arms,
)


FPS = 30
FRAME_END = 75  # 2.50s @ 30fps

# Medidas exactas de taza.glb escalada x0.8 (igual que vrm.js y tomar_te.py)
CUP_SCALE = 0.8
HANDLE_UP = 0.048 * CUP_SCALE   # 0.0384 m
HANDLE_OUT = 0.066 * CUP_SCALE  # 0.0528 m
RIM_H = 0.056 * CUP_SCALE       # 0.0448 m
CUP_R = 0.043 * CUP_SCALE       # ~0.0344 m

REST_EULER = {
    "J_Bip_L_UpperArm": (0.0, 0.0, -1.25),
    "J_Bip_R_UpperArm": (0.0, 0.0, 1.25),
    "J_Bip_L_LowerArm": (0.0, 0.0, -0.15),
    "J_Bip_R_LowerArm": (0.0, 0.0, 0.15),
}

FWD = Vector((0.0, -1.0, 0.0))
UP = Vector((0.0, 0.0, 1.0))
LEFT = Vector((1.0, 0.0, 0.0))


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.actions):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def refresh():
    bpy.context.view_layer.update()


def world_pos(arm, pb, tail=False):
    return arm.matrix_world @ (pb.tail if tail else pb.head)


def rotate_about(arm, pb, q, pivot_arm):
    pb.matrix = Matrix.Translation(pivot_arm) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pivot_arm) @ pb.matrix
    pb.scale = Vector((1.0, 1.0, 1.0))
    pb.location = Vector((0.0, 0.0, 0.0))
    pb.rotation_quaternion.normalize()
    refresh()


def aim_bone(arm, pb, target_world):
    a, b = pb.head.copy(), pb.tail.copy()
    inv = arm.matrix_world.inverted()
    d_cur = (b - a).normalized()
    d_want = (inv @ Vector(target_world) - a).normalized()
    if d_cur.length < 1e-6 or d_want.length < 1e-6:
        return
    rotate_about(arm, pb, d_cur.rotation_difference(d_want), a)


def bend_signed(arm, pb, angle, direction_world, probe=None):
    if abs(angle) < 1e-6:
        return
    probe = probe or pb
    inv3 = arm.matrix_world.inverted().to_3x3()
    d = (probe.tail - pb.head).normalized()
    want = direction_world if angle > 0 else -direction_world
    axis = d.cross(inv3 @ want)
    if axis.length < 1e-6:
        return
    mag = abs(angle)
    before = world_pos(arm, probe, tail=True)
    rotate_about(arm, pb, Quaternion(axis.normalized(), mag), pb.head.copy())
    if (world_pos(arm, probe, tail=True) - before).dot(want) < 0:
        rotate_about(arm, pb, Quaternion(axis.normalized(), -2.0 * mag), pb.head.copy())


def palm_normal(arm, side):
    P = arm.pose.bones
    h = world_pos(arm, P[f"J_Bip_{side}_Hand"])
    idx = world_pos(arm, P[f"J_Bip_{side}_Index1"])
    lit = world_pos(arm, P[f"J_Bip_{side}_Little1"])
    if side == "R":
        return (idx - h).cross(lit - h).normalized()
    return (lit - h).cross(idx - h).normalized()


def palm_toward(arm, side, want_world):
    P = arm.pose.bones
    low = P[f"J_Bip_{side}_LowerArm"]
    axis_w = (arm.matrix_world.to_3x3() @ (low.tail - low.head)).normalized()
    axis_l = (low.tail - low.head).normalized()
    cur = palm_normal(arm, side)
    want = Vector(want_world).normalized()
    a = cur - axis_w * cur.dot(axis_w)
    b = want - axis_w * want.dot(axis_w)
    if a.length < 1e-5 or b.length < 1e-5:
        return
    a.normalize()
    b.normalize()
    ang = math.atan2(a.cross(b).dot(axis_w), max(-1.0, min(1.0, a.dot(b))))
    rotate_about(arm, low, Quaternion(axis_l, ang), low.head.copy())
    if palm_normal(arm, side).dot(want) < cur.dot(want) - 1e-5:
        rotate_about(arm, low, Quaternion(axis_l, -2.0 * ang), low.head.copy())


def pose_fingers(arm, side, curl, thumb_curl=0.18, thumb_open=-0.04, splay=0.0, cup_grip=False):
    """Una bisagra por dedo comprobando el signo una sola vez en b1."""
    P = arm.pose.bones
    n_world = palm_normal(arm, side)
    n_arm = (arm.matrix_world.inverted().to_3x3() @ n_world).normalized()
    if cup_grip:
        # Agarre de asa igual a tomar_te.py: índice engancha asa, pulgar encima, resto cerrado contra palma
        per_f = {
            "Index": (0.95, 1.45, 0.85),
            "Middle": (1.35, 1.55, 0.90),
            "Ring": (1.42, 1.55, 0.90),
            "Little": (1.48, 1.55, 0.92),
        }
        for fname, angs in per_f.items():
            b1, b2, b3 = (P[f"J_Bip_{side}_{fname}{j}"] for j in (1, 2, 3))
            d1 = (b1.tail - b1.head).normalized()
            hinge = d1.cross(n_arm).normalized()
            before = world_pos(arm, b1, tail=True)
            rotate_about(arm, b1, Quaternion(hinge, angs[0]), b1.head.copy())
            sign = 1.0
            if (world_pos(arm, b1, tail=True) - before).dot(n_world) < 0:
                rotate_about(arm, b1, Quaternion(hinge, -2.0 * angs[0]), b1.head.copy())
                sign = -1.0
            for pb, a in ((b2, angs[1]), (b3, angs[2])):
                rotate_about(arm, pb, Quaternion(hinge, sign * a), pb.head.copy())
        th1, th2, th3 = (P[f"J_Bip_{side}_Thumb{j}"] for j in (1, 2, 3))
        idx2_pos = world_pos(arm, P[f"J_Bip_{side}_Index2"])
        inv3 = arm.matrix_world.inverted().to_3x3()
        toward = (inv3 @ (idx2_pos - world_pos(arm, th1))).normalized()
        d = (th1.tail - th1.head).normalized()
        rotate_about(arm, th1, d.rotation_difference(d.lerp(toward, 0.72).normalized()), th1.head.copy())
        for pb, ck in ((th2, 0.45), (th3, 0.42)):
            bend_signed(arm, pb, ck, n_world)
        return

    cascade = {"Index": 0.82, "Middle": 0.95, "Ring": 1.05, "Little": 1.15}
    splay_mul = {"Index": 1.0, "Middle": 0.25, "Ring": -0.45, "Little": -1.10}
    for fname, k in cascade.items():
        b1, b2, b3 = (P[f"J_Bip_{side}_{fname}{j}"] for j in (1, 2, 3))
        d1 = (b1.tail - b1.head).normalized()
        hinge = d1.cross(n_arm).normalized()
        sp = splay * splay_mul[fname]
        if abs(sp) > 1e-5:
            before_sp = world_pos(arm, b3, tail=True)
            rotate_about(arm, b1, Quaternion(n_arm, sp), b1.head.copy())
            thumb_dir = (world_pos(arm, P[f"J_Bip_{side}_Thumb1"]) - world_pos(arm, P[f"J_Bip_{side}_Little1"])).normalized()
            want_sp = thumb_dir if splay_mul[fname] * sp > 0 else -thumb_dir
            if (world_pos(arm, b3, tail=True) - before_sp).dot(want_sp) < 0:
                rotate_about(arm, b1, Quaternion(n_arm, -2.0 * sp), b1.head.copy())

        c = curl * k
        if abs(c) > 1e-5:
            before = world_pos(arm, b1, tail=True)
            rotate_about(arm, b1, Quaternion(hinge, c), b1.head.copy())
            sign = 1.0
            if (world_pos(arm, b1, tail=True) - before).dot(n_world) < 0:
                rotate_about(arm, b1, Quaternion(hinge, -2.0 * c), b1.head.copy())
                sign = -1.0
            for pb, ck in ((b2, c * 0.85), (b3, c * 0.65)):
                if abs(ck) > 1e-5:
                    rotate_about(arm, pb, Quaternion(hinge, sign * ck), pb.head.copy())

    th1, th2, th3 = (P[f"J_Bip_{side}_Thumb{j}"] for j in (1, 2, 3))
    idx2_pos = world_pos(arm, P[f"J_Bip_{side}_Index2"])
    inv3 = arm.matrix_world.inverted().to_3x3()
    toward = (inv3 @ (idx2_pos - world_pos(arm, th1))).normalized()
    d = (th1.tail - th1.head).normalized()
    blend_t = max(0.0, min(0.75, 0.48 - thumb_open))
    rotate_about(arm, th1, d.rotation_difference(d.lerp(toward, blend_t).normalized()), th1.head.copy())
    bend_signed(arm, th1, thumb_curl * 0.25, n_world, probe=th3)
    for pb, ck in ((th2, thumb_curl * 0.40), (th3, thumb_curl * 0.35)):
        bend_signed(arm, pb, ck, n_world)


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))
    refresh()


def apply_rest(arm):
    reset_pose(arm)
    P = arm.pose.bones
    for name, xyz in REST_EULER.items():
        P[name].rotation_quaternion = Euler(xyz, "XYZ").to_quaternion()
    refresh()
    for side in ("R", "L"):
        pose_fingers(arm, side, curl=0.25, thumb_curl=0.16, thumb_open=-0.05, splay=0.0)
    refresh()


def pose_body(arm, lean_left=0.0, pitch_fwd=0.0, yaw_left=0.0,
              head_tilt_left=0.0, head_pitch_fwd=0.0, head_yaw_left=0.0):
    P = arm.pose.bones
    spine, chest, uchest = P["J_Bip_C_Spine"], P["J_Bip_C_Chest"], P["J_Bip_C_UpperChest"]
    neck, head = P["J_Bip_C_Neck"], P["J_Bip_C_Head"]

    for pb, w in ((spine, 0.30), (chest, 0.36), (uchest, 0.34)):
        bend_signed(arm, pb, lean_left * w, LEFT, probe=neck)
        bend_signed(arm, pb, pitch_fwd * w, FWD, probe=neck)
        if abs(yaw_left) > 1e-5:
            before = world_pos(arm, P["J_Bip_R_UpperArm"])
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), yaw_left * w), pb.head.copy())
            want = FWD if yaw_left > 0 else -FWD
            if (world_pos(arm, P["J_Bip_R_UpperArm"]) - before).dot(want) < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * yaw_left * w), pb.head.copy())

    net_tilt = head_tilt_left - lean_left * 0.45
    for pb, w in ((neck, 0.38), (head, 0.62)):
        bend_signed(arm, pb, net_tilt * w, LEFT)
        bend_signed(arm, pb, head_pitch_fwd * w, FWD)
        if abs(head_yaw_left) > 1e-5:
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), head_yaw_left * w), pb.head.copy())
            eye_dir = (arm.matrix_world.to_3x3() @ head.matrix.to_3x3() @ Vector((0.0, 0.0, 1.0)))
            if eye_dir.dot(LEFT) * head_yaw_left < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * head_yaw_left * w), pb.head.copy())


def cup_transform_blender(arm):
    """Misma cuenta exacta que vrm.js (líneas 684-691) para ubicar taza.glb desde la mano derecha.
    Devuelve (origin_world, cup_up, cup_z_palm, cup_x, cup_mid_world)."""
    P = arm.pose.bones
    h = world_pos(arm, P["J_Bip_R_Hand"])
    i1 = world_pos(arm, P["J_Bip_R_Index1"])
    l1 = world_pos(arm, P["J_Bip_R_Little1"])
    cz = (i1 - h).cross(l1 - h).normalized()  # palma; en taza.glb el asa queda en -Z local
    cy = (i1 - l1)
    cy = (cy - cz * cy.dot(cz)).normalized()  # eje vertical de la taza (meñique -> índice)
    cx = cy.cross(cz).normalized()
    pinch = 0.5 * (world_pos(arm, P["J_Bip_R_Index2"]) + world_pos(arm, P["J_Bip_R_Index3"]))
    # HANDLE en espacio taza: (0, HANDLE_UP, -HANDLE_OUT) -> origin = pinch - cy*HANDLE_UP + cz*HANDLE_OUT
    origin = pinch - cy * HANDLE_UP + cz * HANDLE_OUT
    mid = origin + cy * (RIM_H * 0.52)
    return origin, cy, cz, cx, mid


def pose_arm(arm, side, delta, spec):
    P = arm.pose.bones
    sh = P[f"J_Bip_{side}_Shoulder"]
    up = P[f"J_Bip_{side}_UpperArm"]
    low = P[f"J_Bip_{side}_LowerArm"]
    hand = P[f"J_Bip_{side}_Hand"]

    bend_signed(arm, sh, spec.get("clav_lift", 0.0), UP, probe=up)
    bend_signed(arm, sh, spec.get("clav_fwd", 0.0), FWD, probe=up)

    follow = spec.get("follow", 0.45)
    elb_v = Vector(spec["elbow"])
    elb_t = elb_v.lerp(delta @ elb_v, follow)
    aim_bone(arm, up, elb_t)

    if "wrist_world" in spec:
        wri_t = Vector(spec["wrist_world"])
    else:
        wri_v = Vector(spec["wrist"])
        wri_t = wri_v.lerp(delta @ wri_v, follow)
    l_head = world_pos(arm, low)
    d_wri = wri_t - l_head
    if d_wri.length < 0.215:
        d_wri = d_wri.normalized() * 0.215
    aim_bone(arm, low, l_head + d_wri)

    p_dir = Vector(spec["palm_dir"]).normalized()
    if not spec.get("world_palm"):
        p_rot = (delta.to_3x3() @ p_dir).normalized()
        p_dir = p_dir.lerp(p_rot, follow * 0.4).normalized()
    palm_toward(arm, side, p_dir)

    if "hand_dir" in spec:
        hd_v = Vector(spec["hand_dir"]).normalized()
        aim_bone(arm, hand, world_pos(arm, hand) + hd_v * 0.13)
    else:
        aim_bone(arm, hand, world_pos(arm, hand) + d_wri.normalized() * 0.13)

    # Alinear fila de nudillos vertical (cy -> +Z) cuando sostiene la taza con la mano derecha para que no vuelque
    if spec.get("level_cup"):
        for _ in range(3):
            _, cy, cz, _, _ = cup_transform_blender(arm)
            # 1) corregir vuelco lateral (cy.x -> 0) girando el antebrazo alrededor de su eje
            axis_w = (arm.matrix_world.to_3x3() @ (low.tail - low.head)).normalized()
            axis_l = (low.tail - low.head).normalized()
            # proyectar cy y UP en plano perpendicular a low
            a = (cy - axis_w * cy.dot(axis_w))
            b = (UP - axis_w * UP.dot(axis_w))
            if a.length > 1e-5 and b.length > 1e-5:
                a.normalize(); b.normalize()
                ang = math.atan2(a.cross(b).dot(axis_w), max(-1.0, min(1.0, a.dot(b))))
                rotate_about(arm, low, Quaternion(axis_l, ang * 0.7), low.head.copy())
                _, cy2, _, _, _ = cup_transform_blender(arm)
                if cy2.z < cy.z - 1e-5:
                    rotate_about(arm, low, Quaternion(axis_l, -1.4 * ang), low.head.copy())
            # 2) corregir cabeceo adelante/atrás con leve flexión de muñeca (<= 20 deg)
            _, cy, cz, _, _ = cup_transform_blender(arm)
            pitch_err = math.atan2(cy.y, max(1e-4, cy.z))
            pitch_corr = max(-0.30, min(0.30, pitch_err))
            if abs(pitch_corr) > 0.008:
                n_arm = (arm.matrix_world.inverted().to_3x3() @ cz).normalized()
                before_z = cy.z
                rotate_about(arm, hand, Quaternion(n_arm, pitch_corr), hand.head.copy())
                _, cy3, _, _, _ = cup_transform_blender(arm)
                if cy3.z < before_z - 1e-5:
                    rotate_about(arm, hand, Quaternion(n_arm, -2.0 * pitch_corr), hand.head.copy())

    wrist_cup = spec.get("wrist_cup", 0.0)
    if abs(wrist_cup) > 1e-5:
        bend_signed(arm, hand, wrist_cup, palm_normal(arm, side))

    pose_fingers(
        arm, side,
        curl=spec.get("finger_curl", 0.25),
        thumb_curl=spec.get("thumb_curl", 0.18),
        thumb_open=spec.get("thumb_open", -0.04),
        splay=spec.get("finger_splay", 0.0),
        cup_grip=spec.get("cup_grip", False),
    )


def build_specs():
    """75 cuadros (2.50s @ 30fps): levanta la taza con ambas manos a pecho, la acerca orgullosa 1.0s y vuelve."""
    return [
        (0, dict(exact_rest=True)),
        # 8: subida suave por delante de la cintura (reduce salto inicial)
        (8, dict(
            lean_left=0.0, pitch_fwd=0.018, yaw_left=0.0,
            head_tilt_left=-0.02, head_pitch_fwd=0.006, head_yaw_left=0.0,
            R=dict(
                follow=0.35, clav_lift=0.0, clav_fwd=0.0,
                elbow=(-0.200, -0.035, 1.030), wrist=(-0.135, -0.175, 0.975),
                palm_dir=(0.95, 0.25, 0.0), cup_grip=True, level_cup=True,
            ),
            L=dict(
                follow=0.35, clav_lift=0.0, clav_fwd=0.0,
                elbow=(0.200, -0.035, 1.030), wrist=(0.145, -0.170, 0.970),
                palm_dir=(-0.92, 0.30, 0.20), finger_curl=0.35,
            ),
        )),
        # 16: ambas manos reúnen la taza al centro del pecho (etapa 1: levantar)
        (16, dict(
            lean_left=0.012, pitch_fwd=0.048, yaw_left=-0.010,
            head_tilt_left=-0.065, head_pitch_fwd=-0.012, head_yaw_left=0.012,
            R=dict(
                follow=0.45, clav_lift=0.022, clav_fwd=0.0,
                elbow=(-0.165, -0.115, 1.090), wrist=(-0.092, -0.268, 1.158),
                hand_dir=(0.08, -0.99, 0.02),
                palm_dir=(0.98, 0.14, 0.0), world_palm=True, cup_grip=True, level_cup=True,
            ),
            L_cup_hug=dict(elbow=(0.158, -0.118, 1.086), dx=0.069, dy=0.024, dz=-0.023),
        )),
        # 24: PICO DE PRESENTACIÓN ORGULLOSA (t=0.80s) — taza acercada a cámara a altura del pecho
        (24, dict(
            lean_left=0.020, pitch_fwd=0.082, yaw_left=-0.016,
            head_tilt_left=-0.130, head_pitch_fwd=-0.038, head_yaw_left=0.024,
            R=dict(
                follow=0.45, clav_lift=0.040, clav_fwd=0.0,
                elbow=(-0.148, -0.205, 1.125), wrist=(-0.085, -0.376, 1.206),
                hand_dir=(0.10, -0.99, 0.02),
                palm_dir=(0.98, 0.14, 0.0), world_palm=True, cup_grip=True, level_cup=True,
            ),
            L_cup_hug=dict(elbow=(0.142, -0.208, 1.120), dx=0.070, dy=0.024, dz=-0.023),
        )),
        # 39: micro-énfasis orgulloso en mitad del sostén (t=1.30s)
        (39, dict(
            lean_left=0.024, pitch_fwd=0.088, yaw_left=-0.020,
            head_tilt_left=-0.148, head_pitch_fwd=-0.044, head_yaw_left=0.028,
            R=dict(
                follow=0.45, clav_lift=0.046, clav_fwd=0.0,
                elbow=(-0.146, -0.216, 1.134), wrist=(-0.083, -0.392, 1.216),
                hand_dir=(0.10, -0.99, 0.02),
                palm_dir=(0.98, 0.14, 0.0), world_palm=True, cup_grip=True, level_cup=True,
            ),
            L_cup_hug=dict(elbow=(0.140, -0.218, 1.129), dx=0.070, dy=0.024, dz=-0.023),
        )),
        # 54: fin de sostén de 1.00s (t=1.80s)
        (54, dict(
            lean_left=0.018, pitch_fwd=0.078, yaw_left=-0.015,
            head_tilt_left=-0.120, head_pitch_fwd=-0.034, head_yaw_left=0.020,
            R=dict(
                follow=0.45, clav_lift=0.036, clav_fwd=0.0,
                elbow=(-0.150, -0.202, 1.122), wrist=(-0.087, -0.372, 1.202),
                hand_dir=(0.10, -0.99, 0.02),
                palm_dir=(0.98, 0.14, 0.0), world_palm=True, cup_grip=True, level_cup=True,
            ),
            L_cup_hug=dict(elbow=(0.144, -0.205, 1.117), dx=0.070, dy=0.024, dz=-0.023),
        )),
        # 62: recoge la taza suavemente hacia el pecho con ambas manos
        (62, dict(
            lean_left=0.010, pitch_fwd=0.042, yaw_left=-0.008,
            head_tilt_left=-0.055, head_pitch_fwd=-0.010, head_yaw_left=0.010,
            R=dict(
                follow=0.45, clav_lift=0.018, clav_fwd=0.0,
                elbow=(-0.168, -0.108, 1.082), wrist=(-0.096, -0.258, 1.142),
                hand_dir=(0.08, -0.99, 0.02),
                palm_dir=(0.98, 0.14, 0.0), world_palm=True, cup_grip=True, level_cup=True,
            ),
            L_cup_hug=dict(elbow=(0.162, -0.112, 1.078), dx=0.070, dy=0.024, dz=-0.023),
        )),
        # 69: bajada limpia hacia los costados
        (69, dict(
            lean_left=0.0, pitch_fwd=0.014, yaw_left=0.0,
            head_tilt_left=-0.015, head_pitch_fwd=0.004, head_yaw_left=0.0,
            R=dict(
                follow=0.35, clav_lift=0.0, clav_fwd=0.0,
                elbow=(-0.202, -0.032, 1.022), wrist=(-0.145, -0.160, 0.962),
                palm_dir=(0.95, 0.25, 0.0), cup_grip=True, level_cup=True,
            ),
            L=dict(
                follow=0.35, clav_lift=0.0, clav_fwd=0.0,
                elbow=(0.202, -0.032, 1.022), wrist=(0.155, -0.155, 0.958),
                palm_dir=(-0.92, 0.30, 0.20), finger_curl=0.30,
            ),
        )),
        (FRAME_END, dict(exact_rest=True)),
    ]


BODY_CHEST = ("J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest")
BODY_HEAD = ("J_Bip_C_Neck", "J_Bip_C_Head")
ARMS_LEAD = (
    "J_Bip_R_Shoulder", "J_Bip_R_UpperArm", "J_Bip_R_LowerArm",
    "J_Bip_L_Shoulder", "J_Bip_L_UpperArm", "J_Bip_L_LowerArm",
)
WRISTS = ("J_Bip_R_Hand", "J_Bip_L_Hand")
FINGERS_BASE = tuple(
    f"J_Bip_{s}_{f}1" for s in ("R", "L") for f in ("Index", "Middle", "Ring", "Little", "Thumb")
)
FINGERS_TIPS = tuple(
    f"J_Bip_{s}_{f}{j}" for s in ("R", "L") for f in ("Index", "Middle", "Ring", "Little", "Thumb") for j in (2, 3)
)
ALL_ANIMATED = BODY_CHEST + BODY_HEAD + ARMS_LEAD + WRISTS + FINGERS_BASE + FINGERS_TIPS


def lag_for_bone(bone_name, frame):
    if frame in (0, FRAME_END):
        return frame
    if bone_name in BODY_HEAD:
        return min(FRAME_END - 1, frame + 1)
    return frame


def insert_all_keys(arm, collider):
    apply_rest(arm)
    rest_uchest_mat = arm.pose.bones["J_Bip_C_UpperChest"].matrix.copy()
    specs = build_specs()
    per_bone_keys = {b: [] for b in ALL_ANIMATED}

    for frame, spec in specs:
        apply_rest(arm)
        if not spec.get("exact_rest"):
            pose_body(
                arm,
                lean_left=spec.get("lean_left", 0.0),
                pitch_fwd=spec.get("pitch_fwd", 0.0),
                yaw_left=spec.get("yaw_left", 0.0),
                head_tilt_left=spec.get("head_tilt_left", 0.0),
                head_pitch_fwd=spec.get("head_pitch_fwd", 0.0),
                head_yaw_left=spec.get("head_yaw_left", 0.0),
            )
            chest_delta = arm.pose.bones["J_Bip_C_UpperChest"].matrix.copy() @ rest_uchest_mat.inverted()
            clean_rest = collider.capture_arm_quats(("R", "L"))

            # 1) Posar primero la mano derecha (dueña del agarre del asa de taza.glb)
            r_job = dict(
                side="R", delta=chest_delta, spec=spec["R"],
                margin=0.0025, allow_uncurl=False, init_quats=clean_rest["R"], solver_stride=2,
            )
            resolve_both_arms(collider, arm, pose_arm, [r_job], passes=2)

            # 2) Calcular centro real de la taza y envolver el costado izquierdo con la mano izquierda
            if "L_cup_hug" in spec:
                origin, cy, cz, cx, cup_mid = cup_transform_blender(arm)
                hug = spec["L_cup_hug"]
                # Mano izquierda abraza el lado +X / ligeramente adelante-abajo del cilindro de la taza
                l_wri = cup_mid + Vector((hug["dx"], hug["dy"], hug["dz"]))
                l_spec = dict(
                    follow=0.45,
                    clav_lift=spec["R"].get("clav_lift", 0.02) * 0.9,
                    clav_fwd=0.0,
                    elbow=hug["elbow"],
                    wrist_world=l_wri,
                    hand_dir=(-0.48, -0.87, 0.03),   # horizontal abrazando el cuerpo de la taza (sin asomar detrás del borde)
                    palm_dir=(-0.82, 0.36, 0.44),    # palma acunando el costado izquierdo-inferior de la taza
                    world_palm=True,
                    wrist_cup=0.10,
                    finger_curl=0.46,
                    thumb_curl=0.52,
                    thumb_open=-0.12,                # pulgar recogido junto al índice sin sobresalir arriba del borde
                    finger_splay=0.0,
                )
            else:
                l_spec = spec["L"]

            l_job = dict(
                side="L", delta=chest_delta, spec=l_spec,
                margin=0.0025, allow_uncurl=False, init_quats=clean_rest["L"], solver_stride=2,
            )
            resolve_both_arms(collider, arm, pose_arm, [l_job], passes=2)

        for bname in ALL_ANIMATED:
            q = arm.pose.bones[bname].rotation_quaternion.copy()
            per_bone_keys[bname].append((lag_for_bone(bname, frame), q))

        P = arm.pose.bones
        rw = world_pos(arm, P["J_Bip_R_Hand"])
        lw = world_pos(arm, P["J_Bip_L_Hand"])
        ltip = world_pos(arm, P["J_Bip_L_Middle3"], tail=True)
        lth = world_pos(arm, P["J_Bip_L_Thumb3"], tail=True)
        origin, cy, _, _, cup_mid = cup_transform_blender(arm)
        tilt_deg = math.degrees(math.atan2(math.hypot(cy.x, cy.y), max(1e-4, cy.z)))
        r_mid = math.hypot(ltip.x - cup_mid.x, ltip.y - cup_mid.y)
        r_th = math.hypot(lth.x - cup_mid.x, lth.y - cup_mid.y)
        print(
            f"[POSE f={frame:2d}] CupMid=({cup_mid.x:+.3f},{cup_mid.y:+.3f},{cup_mid.z:+.3f}) CupTilt={tilt_deg:4.1f}deg | "
            f"R_Wri=({rw.x:+.3f},{rw.y:+.3f},{rw.z:+.3f}) | "
            f"L_Wri=({lw.x:+.3f},{lw.y:+.3f},{lw.z:+.3f}) rMid={r_mid:.3f} rTh={r_th:.3f} thZ={lth.z:.3f} rimZ={origin.z+RIM_H:.3f}"
        )

    for bname, items in per_bone_keys.items():
        pb = arm.pose.bones[bname]
        prev_q = None
        for f, q in sorted(items, key=lambda x: x[0]):
            if prev_q is not None and q.dot(prev_q) < 0.0:
                q = -q
            prev_q = q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)


def import_cup_prop(cup_path):
    if not os.path.exists(cup_path):
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=cup_path)
    added = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new("CupPropRoot", None)
    bpy.context.scene.collection.objects.link(root)
    for o in added:
        if o.parent is None:
            o.parent = root
    root.scale = Vector((CUP_SCALE, CUP_SCALE, CUP_SCALE))
    return root


def update_cup_prop(cup_root, arm, visible):
    if cup_root is None:
        return
    for o in [cup_root] + list(cup_root.children_recursive):
        o.hide_render = not visible
        o.hide_viewport = not visible
    if not visible:
        return
    origin, cy, cz, cx, _ = cup_transform_blender(arm)
    # glTF importer rota Y-up -> Z-up en los hijos; en espacio local de CupPropRoot (Blender Z-up):
    # eje vertical de la taza es +Z local, asa está en +Y local (correspondiente a -Z de Three.js -> +Y en Blender)
    # Base ortonormal en Blender: X_b = cx, Y_b = -cz (asa), Z_b = cy (arriba)
    rot_m = Matrix((
        (cx.x, -cz.x, cy.x, 0.0),
        (cx.y, -cz.y, cy.y, 0.0),
        (cx.z, -cz.z, cy.z, 0.0),
        (0.0,   0.0,  0.0,  1.0),
    ))
    cup_root.matrix_world = Matrix.Translation(origin) @ rot_m @ Matrix.Diagonal((CUP_SCALE, CUP_SCALE, CUP_SCALE, 1.0))


def setup_render(scene):
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 420
    scene.render.resolution_y = 420
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background") if world.node_tree else None
    if bg:
        bg.inputs[0].default_value = (0.78, 0.80, 0.84, 1.0)
        bg.inputs[1].default_value = 0.7

    def add_sun(name, rot_deg, energy):
        ld = bpy.data.lights.new(name=name, type="SUN")
        ld.energy = energy
        lo = bpy.data.objects.new(name, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)

    add_sun("KeySun", (55, 0, -25), 2.5)
    add_sun("FillSun", (75, 0, 145), 1.0)

    def make_cam(name, loc, target, ortho_scale, top=False):
        cd = bpy.data.cameras.new(name)
        cd.type = "ORTHO"
        cd.ortho_scale = ortho_scale
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(loc)
        if top:
            co.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        else:
            direction = (Vector(target) - Vector(loc)).normalized()
            co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(co)
        return co

    return {
        "frente": make_cam("CamFrente", (0.0, -2.5, 1.20), (0.0, 0.0, 1.20), 1.04),
        "perfil": make_cam("CamPerfil", (-2.5, -0.15, 1.20), (0.0, -0.15, 1.20), 1.08),
        "arriba": make_cam("CamArriba", (0.0, -0.18, 2.8), (0.0, -0.18, 1.20), 1.02, top=True),
        "manos": make_cam("CamManos", (0.0, -2.2, 1.22), (0.0, -0.25, 1.22), 0.62),
        "manos34": make_cam("CamManos34", (0.85, -1.95, 1.32), (0.0, -0.38, 1.20), 0.46),
    }


def render_grid_frames(scene, cams, arm, cup_root, render_dir, frames_to_render, closeup_frames):
    os.makedirs(render_dir, exist_ok=True)
    for f in frames_to_render:
        scene.frame_set(f)
        refresh()
        update_cup_prop(cup_root, arm, visible=(7 <= f <= 69))
        refresh()
        for vname in ("frente", "perfil", "arriba"):
            scene.camera = cams[vname]
            scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{vname}.png")
            bpy.ops.render.render(write_still=True)
        if f in closeup_frames:
            for cname in ("manos", "manos34"):
                scene.camera = cams[cname]
                scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{cname}.png")
                bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/mostrar_taza.vrma"
    render_dir = argv[2] if len(argv) > 2 else None

    clear_scene()
    bpy.ops.import_scene.vrm(filepath=vrm_in)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bpy.context.view_layer.objects.active = arm

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 0
    scene.frame_end = FRAME_END

    collider = ClothCollider(arm)
    bpy.ops.object.mode_set(mode="POSE")
    insert_all_keys(arm, collider)
    fix_interpolated_frames(collider, arm, range(1, FRAME_END), margin=0.0020)
    aud = audit_clip_detailed(collider, arm, range(0, FRAME_END + 1), margin=0.0, stride=1)
    cont = measure_continuity(arm, range(0, FRAME_END + 1))
    pen = aud["penetration_report"]
    top_cont = sorted(((round(v["max_mm"], 2), k) for k, v in cont.items()), reverse=True)[:4]
    max_mm = top_cont[0][0] if top_cont else 0.0
    print(f"[MOSTRAR_TAZA_AUDIT] pen_entries={len(pen)} max_step_mm={max_mm:.2f} top_cont={top_cont} sample={pen[:3]}")
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros @ {FPS} fps = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cup_path = os.path.join(os.path.dirname(os.path.abspath(vrm_in)), "taza.glb")
        cup_root = import_cup_prop(cup_path)
        cams = setup_render(scene)
        render_grid_frames(scene, cams, arm, cup_root, render_dir, [0, 8, 16, 24, 39, 54, 62, 75], closeup_frames=(24, 39))


if __name__ == "__main__":
    main()
