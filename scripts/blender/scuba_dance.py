"""Animación del baile "Scuba Dance" para NYRA en Blender -> scuba_dance.vrma.

Referencias estudiadas:
  - Sticker del usuario (gatito bailando Scuba Dance, 53 cuadros = 4.38s): ritmo de doble rebote
    y vaivén lateral de cadera/torso.
  - Referencia humana Tenor (scuba_human_tenor.gif, 77 cuadros = 5.14s): postura con inclinación
    adelante, mano izquierda cubriendo nariz/boca, brazo derecho doblado barriendo al frente.
  - Referencia humana Giphy ILLIT (scuba_illit_giphy.gif, 24 cuadros = 1.60s): mano izquierda
    fija frente a nariz/boca, mano derecha plana con dedos juntos barriendo en plano horizontal
    IN <-> OUT cada 200ms (6 cuadros @ 30fps = 12 cuadros por ciclo completo).

Duración: 114 cuadros @ 30fps = 3.80s (entrada limpia, 7 ciclos IN<->OUT al ritmo de la ref, salida a reposo).

Uso:
  blender --background --python scripts/blender/scuba_dance.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/scuba_dance.vrma [carpeta_renders]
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
FRAME_END = 112  # 3.73s @ 30fps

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


def pose_fingers(arm, side, curl, thumb_curl=0.16, thumb_open=-0.04, splay=0.0):
    P = arm.pose.bones
    n_world = palm_normal(arm, side)
    n_arm = (arm.matrix_world.inverted().to_3x3() @ n_world).normalized()
    cascade = {"Index": 0.78, "Middle": 0.92, "Ring": 1.05, "Little": 1.18}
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
            for pb, ck in ((b2, c * 0.85), (b3, c * 0.60)):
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

    for pb, w in ((spine, 0.08), (chest, 0.44), (uchest, 0.48)):
        bend_signed(arm, pb, lean_left * w, LEFT, probe=neck)
        bend_signed(arm, pb, pitch_fwd * w, FWD, probe=neck)
        if abs(yaw_left) > 1e-5:
            before = world_pos(arm, P["J_Bip_R_UpperArm"])
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), yaw_left * w), pb.head.copy())
            want = FWD if yaw_left > 0 else -FWD
            if (world_pos(arm, P["J_Bip_R_UpperArm"]) - before).dot(want) < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * yaw_left * w), pb.head.copy())

    net_tilt = head_tilt_left - lean_left * 0.70
    for pb, w in ((neck, 0.38), (head, 0.62)):
        bend_signed(arm, pb, net_tilt * w, LEFT)
        bend_signed(arm, pb, head_pitch_fwd * w, FWD)
        if abs(head_yaw_left) > 1e-5:
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), head_yaw_left * w), pb.head.copy())
            eye_dir = (arm.matrix_world.to_3x3() @ head.matrix.to_3x3() @ Vector((0.0, 0.0, 1.0)))
            if eye_dir.dot(LEFT) * head_yaw_left < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * head_yaw_left * w), pb.head.copy())


def pose_arm(arm, side, delta, spec):
    P = arm.pose.bones
    sh = P[f"J_Bip_{side}_Shoulder"]
    up = P[f"J_Bip_{side}_UpperArm"]
    low = P[f"J_Bip_{side}_LowerArm"]
    hand = P[f"J_Bip_{side}_Hand"]

    bend_signed(arm, sh, spec.get("clav_lift", 0.0), UP, probe=up)
    bend_signed(arm, sh, spec.get("clav_fwd", 0.0), FWD, probe=up)

    follow = spec.get("follow", 0.45)
    w_follow = spec.get("wrist_follow", follow)
    elb_v = Vector(spec["elbow"])
    elb_t = elb_v.lerp(delta @ elb_v, follow)
    aim_bone(arm, up, elb_t)

    wri_v = Vector(spec["wrist"])
    wri_t = wri_v.lerp(delta @ wri_v, w_follow)
    # Garantizar que el objetivo de muñeca no quede más corto que el antebrazo (~0.215m)
    l_head = world_pos(arm, low)
    d_wri = wri_t - l_head
    if d_wri.length < 0.215:
        d_wri = d_wri.normalized() * 0.215
    aim_bone(arm, low, l_head + d_wri)

    p_dir = Vector(spec["palm_dir"]).normalized()
    p_rot = (delta.to_3x3() @ p_dir).normalized()
    palm_toward(arm, side, p_dir.lerp(p_rot, w_follow * 0.6).normalized())

    if "hand_dir" in spec:
        hd_v = Vector(spec["hand_dir"]).normalized()
        hd_rot = (delta.to_3x3() @ hd_v).normalized()
        aim_bone(arm, hand, world_pos(arm, hand) + hd_v.lerp(hd_rot, w_follow * 0.5).normalized() * 0.13)
    elif "hand_aim" in spec:
        ha_v = Vector(spec["hand_aim"])
        ha_t = ha_v.lerp(delta @ ha_v, w_follow)
        aim_bone(arm, hand, ha_t)
    else:
        aim_bone(arm, hand, world_pos(arm, hand) + d_wri.normalized() * 0.13)

    wrist_cup = spec.get("wrist_cup", 0.0)
    if abs(wrist_cup) > 1e-5:
        bend_signed(arm, hand, wrist_cup, palm_normal(arm, side))

    pose_fingers(
        arm, side,
        curl=spec.get("finger_curl", 0.12),
        thumb_curl=spec.get("thumb_curl", 0.14),
        thumb_open=spec.get("thumb_open", -0.04),
        splay=spec.get("finger_splay", 0.0),
    )


def scuba_left_arm(pulse=0.0):
    """Mano izquierda cubriendo nariz/boca (gesto scuba), siguiendo la cabeza con holgura segura."""
    return dict(
        track_head=True,
        follow=0.30,
        wrist_follow=0.85,
        clav_lift=0.035,
        clav_fwd=0.0,
        elbow=(0.125, -0.155, 1.152 + 0.003 * pulse),
        wrist=(0.054, -0.172, 1.358 + 0.002 * pulse),
        hand_aim=(-0.032, -0.154, 1.426 + 0.002 * pulse),
        palm_dir=(-0.18, 0.96, -0.20),
        wrist_cup=0.08,
        finger_curl=0.14,
        thumb_curl=0.22,
        thumb_open=-0.04,
        finger_splay=-0.01,
    )


def scuba_right_arm(phase, sway=0.0):
    """Brazo derecho EXTENDIDO al frente (sin doblar codo en L) barriendo lado a lado de forma calmada y fluida."""
    if phase == "in":
        return dict(
            follow=0.35,
            clav_lift=0.015,
            clav_fwd=0.0,
            elbow=(-0.082 + 0.005 * sway, -0.246, 1.158),
            wrist=(0.008 + 0.006 * sway, -0.436, 1.092),
            hand_dir=(0.46, -0.87, -0.16),   # mano plana extendida barriendo hacia adentro-adelante
            palm_dir=(0.82, 0.54, 0.14),     # pulgar arriba, palma hacia el centro/pecho
            wrist_cup=0.04,
            finger_curl=0.07,
            thumb_curl=0.12,
            thumb_open=-0.05,
            finger_splay=0.0,
        )
    if phase == "mid":
        # paso central del brazo extendido hacia adelante
        return dict(
            follow=0.35,
            clav_lift=0.015,
            clav_fwd=0.0,
            elbow=(-0.118 + 0.005 * sway, -0.256, 1.158),
            wrist=(-0.098 + 0.005 * sway, -0.460, 1.096),
            hand_dir=(0.05, -0.98, -0.16),
            palm_dir=(0.97, 0.08, 0.14),     # pulgar arriba, filo vertical
            wrist_cup=0.0,
            finger_curl=0.07,
            thumb_curl=0.12,
            thumb_open=-0.05,
            finger_splay=0.0,
        )
    # phase == "out": brazo extendido barriendo hacia afuera-adelante, punta dentro de |x| <= 0.24 para OBS 1015x1275
    return dict(
        follow=0.35,
        clav_lift=0.02,
        clav_fwd=0.0,
        elbow=(-0.148 + 0.004 * sway, -0.250, 1.162),
        wrist=(-0.186 + 0.004 * sway, -0.454, 1.104),
        hand_dir=(-0.30, -0.94, -0.14),      # brazo recto extendido con barrido moderado hacia afuera
        palm_dir=(0.88, -0.44, 0.14),        # pulgar arriba, palma abierta suave a cámara/centro
        wrist_cup=-0.06,
        finger_curl=0.07,
        thumb_curl=0.12,
        thumb_open=-0.05,
        finger_splay=0.0,
    )


def build_specs():
    specs = [
        (0, dict(exact_rest=True)),
        # 7: vía intermedia limpia por delante del pecho
        (7, dict(
            lean_left=-0.010, pitch_fwd=0.022, yaw_left=0.006,
            head_tilt_left=0.012, head_pitch_fwd=0.010, head_yaw_left=-0.005,
            L=dict(
                follow=0.30, clav_lift=0.015, clav_fwd=0.0,
                elbow=(0.170, -0.095, 1.105), wrist=(0.115, -0.245, 1.215),
                hand_aim=(0.045, -0.255, 1.295), palm_dir=(-0.35, 0.90, -0.20),
                finger_curl=0.22,
            ),
            R=dict(
                follow=0.30, clav_lift=0.01, clav_fwd=0.0,
                elbow=(-0.180, -0.095, 1.070), wrist=(-0.115, -0.245, 1.045),
                hand_aim=(-0.035, -0.275, 1.105), palm_dir=(0.35, 0.88, -0.25),
                finger_curl=0.18,
            ),
        )),
        # 14: llegada en postura scuba calmada (cadera quieta, torso apenas inclinado de costado)
        (14, dict(
            lean_left=-0.028, pitch_fwd=0.045, yaw_left=0.016,
            head_tilt_left=0.030, head_pitch_fwd=0.015, head_yaw_left=-0.012,
            L=scuba_left_arm(pulse=-0.4),
            R=scuba_right_arm("in", sway=-1.0),
        )),
    ]

    # 6 ciclos IN <-> OUT: cuerpo quieto al centro, solo el pecho acompaña suavemente el barrido del brazo
    beat_frames = [21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98]
    prev_f = 14
    for i, f in enumerate(beat_frames):
        phase = "out" if (i % 2 == 0) else "in"
        # arm_dir: +1 cuando el brazo cruza hacia la izquierda (in), -1 cuando abre hacia la derecha (out)
        arm_dir = -1.0 if phase == "out" else 1.0
        mid_f = (prev_f + f) // 2
        if mid_f > prev_f and mid_f < f:
            specs.append((mid_f, dict(
                lean_left=0.0,
                pitch_fwd=0.032,
                yaw_left=0.0,
                head_tilt_left=0.0,
                head_pitch_fwd=0.012,
                head_yaw_left=0.0,
                L=scuba_left_arm(pulse=0.0),
                R=scuba_right_arm("mid", sway=0.0),
            )))
        specs.append((f, dict(
            lean_left=0.018 * arm_dir,        # mínimo desplazamiento lateral solo de pecho siguiendo al brazo
            pitch_fwd=0.032 + 0.005 * arm_dir,
            yaw_left=0.055 * arm_dir,         # giro suave de pecho izquierda <-> derecha siguiendo al brazo
            head_tilt_left=-0.015 * arm_dir,  # cabeza tranquila y estable mirando a cámara
            head_pitch_fwd=0.012,
            head_yaw_left=-0.035 * arm_dir,   # compensa el giro de pecho para mantener la vista fija al frente
            L=scuba_left_arm(pulse=0.25 * arm_dir),
            R=scuba_right_arm(phase, sway=0.4 * arm_dir),
        )))
        prev_f = f

    specs.extend([
        # 105: salida limpia por delante del pecho
        (105, dict(
            lean_left=0.008, pitch_fwd=0.018, yaw_left=-0.006,
            head_tilt_left=-0.010, head_pitch_fwd=0.008, head_yaw_left=0.005,
            L=dict(
                follow=0.30, clav_lift=0.01, clav_fwd=0.0,
                elbow=(0.175, -0.085, 1.090), wrist=(0.135, -0.235, 1.155),
                hand_aim=(0.085, -0.255, 1.210), palm_dir=(-0.55, 0.80, -0.15),
                finger_curl=0.24,
            ),
            R=dict(
                follow=0.30, clav_lift=0.0, clav_fwd=0.0,
                elbow=(-0.185, -0.075, 1.065), wrist=(-0.155, -0.215, 1.010),
                hand_aim=(-0.115, -0.245, 0.990), palm_dir=(0.65, 0.72, -0.15),
                finger_curl=0.24,
            ),
        )),
        (FRAME_END, dict(exact_rest=True)),
    ])
    return specs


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
    lag = 0
    if bone_name in WRISTS or bone_name in FINGERS_BASE:
        lag = 1
    elif bone_name in BODY_HEAD or bone_name in FINGERS_TIPS:
        lag = 1
    return min(FRAME_END - 1, frame + lag)


def insert_all_keys(arm, collider):
    apply_rest(arm)
    rest_uchest_mat = arm.pose.bones["J_Bip_C_UpperChest"].matrix.copy()
    rest_head_mat = arm.pose.bones["J_Bip_C_Head"].matrix.copy()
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
            head_delta = arm.pose.bones["J_Bip_C_Head"].matrix.copy() @ rest_head_mat.inverted()
            clean_rest = collider.capture_arm_quats(("R", "L"))
            jobs = []
            for side in ("L", "R"):
                if side in spec:
                    s_spec = spec[side]
                    d_mat = head_delta if s_spec.get("track_head") else chest_delta
                    jobs.append(dict(
                        side=side, delta=d_mat, spec=s_spec,
                        margin=0.0025, allow_uncurl=False, init_quats=clean_rest[side], solver_stride=2,
                    ))
            if jobs:
                resolve_both_arms(collider, arm, pose_arm, jobs, passes=2)

        for bname in ALL_ANIMATED:
            q = arm.pose.bones[bname].rotation_quaternion.copy()
            per_bone_keys[bname].append((lag_for_bone(bname, frame), q))

        if frame in (0, 7, 13, 18, 24, 30, 48, 90, 104, FRAME_END):
            P = arm.pose.bones
            rw = world_pos(arm, P["J_Bip_R_Hand"])
            rm = world_pos(arm, P["J_Bip_R_Middle3"], tail=True)
            lw = world_pos(arm, P["J_Bip_L_Hand"])
            lm = world_pos(arm, P["J_Bip_L_Middle3"], tail=True)
            rp = palm_normal(arm, "R")
            lp = palm_normal(arm, "L")
            print(
                f"[POSE f={frame:3d}] R_Wri=({rw.x:+.3f},{rw.y:+.3f},{rw.z:+.3f}) R_Tip=({rm.x:+.3f},{rm.y:+.3f},{rm.z:+.3f}) R_P=({rp.x:+.2f},{rp.y:+.2f},{rp.z:+.2f}) | "
                f"L_Wri=({lw.x:+.3f},{lw.y:+.3f},{lw.z:+.3f}) L_Tip=({lm.x:+.3f},{lm.y:+.3f},{lm.z:+.3f}) L_P=({lp.x:+.2f},{lp.y:+.2f},{lp.z:+.2f})"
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
        "frente": make_cam("CamFrente", (0.0, -2.5, 1.20), (0.0, 0.0, 1.20), 1.05),
        "perfil": make_cam("CamPerfil", (-2.5, -0.18, 1.20), (0.0, -0.18, 1.20), 1.15),
        "arriba": make_cam("CamArriba", (0.0, -0.22, 2.8), (0.0, -0.22, 1.20), 1.10, top=True),
        "manos": make_cam("CamManos", (0.0, -2.4, 1.24), (0.0, -0.20, 1.24), 0.78),
    }


def render_grid_frames(scene, cams, render_dir, frames_to_render, closeup_frames):
    os.makedirs(render_dir, exist_ok=True)
    for f in frames_to_render:
        scene.frame_set(f)
        refresh()
        for vname in ("frente", "perfil", "arriba"):
            scene.camera = cams[vname]
            scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{vname}.png")
            bpy.ops.render.render(write_still=True)
        if f in closeup_frames:
            scene.camera = cams["manos"]
            scene.render.filepath = os.path.join(render_dir, f"{f:03d}_manos.png")
            bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/scuba_dance.vrma"
    render_dir = argv[2] if len(argv) > 2 else None

    clear_scene()
    bpy.ops.import_scene.vrm(filepath=vrm_in)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bpy.context.view_layer.objects.active = arm

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 0
    scene.frame_end = FRAME_END

    collider = ClothCollider(arm, include_face=True)
    bpy.ops.object.mode_set(mode="POSE")
    insert_all_keys(arm, collider)
    fix_interpolated_frames(collider, arm, range(1, FRAME_END), margin=0.0020)
    aud = audit_clip_detailed(collider, arm, range(0, FRAME_END + 1), margin=0.0, stride=1)
    cont = measure_continuity(arm, range(0, FRAME_END + 1))
    pen = aud["penetration_report"]
    top_cont = sorted(((round(v["max_mm"], 2), k) for k, v in cont.items()), reverse=True)[:4]
    max_mm = top_cont[0][0] if top_cont else 0.0
    print(f"[SCUBA_AUDIT] pen_entries={len(pen)} max_step_mm={max_mm:.2f} top_cont={top_cont} sample={pen[:3]}")
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros @ {FPS} fps = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cams = setup_render(scene)
        render_grid_frames(scene, cams, render_dir, [0, 7, 21, 28, 35, 56, 91, 105, 112], closeup_frames=(21, 28))


if __name__ == "__main__":
    main()
