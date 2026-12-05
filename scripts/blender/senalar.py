"""Animación "senalar" para NYRA en Blender -> senalar.vrma.

Referencias estudiadas:
  - Tenor Rev finger point (rev-finger-points-gif-20423669): brazo derecho extendido con firmeza
    hacia cámara, mano semi-pronada, índice recto y resto de dedos firmemente cerrados en palma.
  - Tenor firm pointing at camera (pointing-at-you-you-yes-you-you-are-gif-10742833327590854040):
    empuje decidido al frente con torso ligeramente girado (hombro derecho adelante) y mirada fija.
  - Tenor Judge Judy stare (finger-judge-judy-stare-serious-gif-14490949): inclinación firme de
    cabeza y mentón ligeramente bajo, aire de veredicto serio/smug.

Duración: 60 cuadros @ 30fps = 2.00s (subida decidida, sostén firme de 0.80s f=17..41, vuelta a reposo).

Uso:
  blender --background --python scripts/blender/senalar.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/senalar.vrma [carpeta_renders]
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
FRAME_END = 60  # 2.00s @ 30fps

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


def pose_fingers(arm, side, curl=0.25, thumb_curl=0.18, thumb_open=-0.04, splay=0.0, point_strength=0.0):
    """Posa dedos con bisagra comprobada una sola vez en b1.
    point_strength in [0..1]: 1.0 = índice completamente recto (3 falanges colineales), resto cerrado en palma, pulgar recogido.
    """
    P = arm.pose.bones
    # Limpiar la curvatura previa (ej. curl=0.25 de apply_rest) antes de aplicar la nueva pose de dedos
    for fname in ("Index", "Middle", "Ring", "Little", "Thumb"):
        for j in (1, 2, 3):
            pb = P[f"J_Bip_{side}_{fname}{j}"]
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
    refresh()
    n_world = palm_normal(arm, side)
    n_arm = (arm.matrix_world.inverted().to_3x3() @ n_world).normalized()

    if point_strength > 1e-4:
        k = max(0.0, min(1.0, point_strength))
        # Interpolar desde reposo suave hacia puño señalador firme
        base_rest = {
            "Index": (0.20, 0.17, 0.13),
            "Middle": (0.24, 0.20, 0.15),
            "Ring": (0.26, 0.22, 0.17),
            "Little": (0.29, 0.24, 0.19),
        }
        point_tgt = {
            "Index": (0.0, 0.0, 0.0),          # índice completamente recto
            "Middle": (1.42, 1.54, 0.92),      # medio doblado firme en palma
            "Ring": (1.48, 1.56, 0.94),        # anular doblado firme
            "Little": (1.54, 1.58, 0.96),      # meñique doblado firme
        }
        for fname in ("Index", "Middle", "Ring", "Little"):
            angs = tuple(base_rest[fname][i] * (1.0 - k) + point_tgt[fname][i] * k for i in range(3))
            b1, b2, b3 = (P[f"J_Bip_{side}_{fname}{j}"] for j in (1, 2, 3))
            d1 = (b1.tail - b1.head).normalized()
            hinge = d1.cross(n_arm).normalized()
            if angs[0] > 1e-4:
                before = world_pos(arm, b1, tail=True)
                rotate_about(arm, b1, Quaternion(hinge, angs[0]), b1.head.copy())
                sign = 1.0
                if (world_pos(arm, b1, tail=True) - before).dot(n_world) < 0:
                    rotate_about(arm, b1, Quaternion(hinge, -2.0 * angs[0]), b1.head.copy())
                    sign = -1.0
                for pb, a in ((b2, angs[1]), (b3, angs[2])):
                    if a > 1e-4:
                        rotate_about(arm, pb, Quaternion(hinge, sign * a), pb.head.copy())

        # Enderezar explícitamente Index2 e Index3 sobre la línea exacta de Index1 (corrige la leve curva nativa de la malla VRoid)
        i1, i2, i3 = (P[f"J_Bip_{side}_Index{j}"] for j in (1, 2, 3))
        i1_dir = (world_pos(arm, i1, tail=True) - world_pos(arm, i1)).normalized()
        for pb in (i2, i3):
            q0 = pb.rotation_quaternion.copy()
            aim_bone(arm, pb, world_pos(arm, pb) + i1_dir * 0.05)
            q1 = pb.rotation_quaternion.copy()
            if q0.dot(q1) < 0.0:
                q1 = -q1
            pb.rotation_quaternion = q0.slerp(q1, k).normalized()
            refresh()

        # Pulgar firmemente recogido encima del dedo medio doblado (usando aim_bone para evitar inversión de signo)
        th1, th2, th3 = (P[f"J_Bip_{side}_Thumb{j}"] for j in (1, 2, 3))
        mid1 = world_pos(arm, P[f"J_Bip_{side}_Middle1"])
        mid2 = world_pos(arm, P[f"J_Bip_{side}_Middle2"])
        mid3 = world_pos(arm, P[f"J_Bip_{side}_Middle3"])
        ring2 = world_pos(arm, P[f"J_Bip_{side}_Ring2"])
        hand_p = world_pos(arm, P[f"J_Bip_{side}_Hand"])
        # Meta 1: base del pulgar apunta hacia el nudillo/falange media del medio (apoyado sobre el puño cerrado)
        t1_tgt = mid1.lerp(mid2, 0.65) + n_world * 0.012
        # Meta 2 y 3: punta del pulgar se dobla hacia adentro sobre la cara externa del medio/anular (nunca hacia adelante)
        t2_tgt = mid2.lerp(ring2, 0.45) + n_world * 0.010
        t3_tgt = mid3.lerp(ring2, 0.55) + (hand_p - mid1).normalized() * 0.012 + n_world * 0.008
        for pb, tgt in ((th1, t1_tgt), (th2, t2_tgt), (th3, t3_tgt)):
            q0 = pb.rotation_quaternion.copy()
            aim_bone(arm, pb, tgt)
            q1 = pb.rotation_quaternion.copy()
            if q0.dot(q1) < 0.0:
                q1 = -q1
            pb.rotation_quaternion = q0.slerp(q1, k).normalized()
            refresh()
        return

    cascade = {"Index": 0.82, "Middle": 0.95, "Ring": 1.05, "Little": 1.15}
    for fname, mul in cascade.items():
        b1, b2, b3 = (P[f"J_Bip_{side}_{fname}{j}"] for j in (1, 2, 3))
        d1 = (b1.tail - b1.head).normalized()
        hinge = d1.cross(n_arm).normalized()
        c = curl * mul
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
        pose_fingers(arm, side, curl=0.25, thumb_curl=0.16, thumb_open=-0.05)
    refresh()


def pose_body(arm, lean_left=0.0, pitch_fwd=0.0, yaw_left=0.0,
              head_tilt_left=0.0, head_pitch_fwd=0.0, head_yaw_left=0.0):
    P = arm.pose.bones
    spine, chest, uchest = P["J_Bip_C_Spine"], P["J_Bip_C_Chest"], P["J_Bip_C_UpperChest"]
    neck, head = P["J_Bip_C_Neck"], P["J_Bip_C_Head"]

    for pb, w in ((spine, 0.28), (chest, 0.36), (uchest, 0.36)):
        bend_signed(arm, pb, lean_left * w, LEFT, probe=neck)
        bend_signed(arm, pb, pitch_fwd * w, FWD, probe=neck)
        if abs(yaw_left) > 1e-5:
            before = world_pos(arm, P["J_Bip_R_UpperArm"])
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), yaw_left * w), pb.head.copy())
            want = FWD if yaw_left > 0 else -FWD
            if (world_pos(arm, P["J_Bip_R_UpperArm"]) - before).dot(want) < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * yaw_left * w), pb.head.copy())

    net_tilt = head_tilt_left - lean_left * 0.45
    for pb, w in ((neck, 0.36), (head, 0.64)):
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
    elb_v = Vector(spec["elbow"])
    elb_t = elb_v.lerp(delta @ elb_v, follow)
    aim_bone(arm, up, elb_t)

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

    wrist_cup = spec.get("wrist_cup", 0.0)
    if abs(wrist_cup) > 1e-5:
        bend_signed(arm, hand, wrist_cup, palm_normal(arm, side))

    pose_fingers(
        arm, side,
        curl=spec.get("finger_curl", 0.25),
        thumb_curl=spec.get("thumb_curl", 0.18),
        thumb_open=spec.get("thumb_open", -0.04),
        splay=spec.get("finger_splay", 0.0),
        point_strength=spec.get("point_strength", 0.0),
    )

    # Afinar puntería real del dedo índice hacia el lente de cámara (compensa inclinación natural del rig VRoid)
    if "index_aim" in spec:
        want_dir = Vector(spec["index_aim"]).normalized()
        inv3 = arm.matrix_world.inverted().to_3x3()
        for _ in range(2):
            i1 = world_pos(arm, P[f"J_Bip_{side}_Index1"])
            i3 = world_pos(arm, P[f"J_Bip_{side}_Index3"], tail=True)
            cur_dir = (i3 - i1).normalized()
            q_w = cur_dir.rotation_difference(want_dir)
            if q_w.angle < 0.005:
                break
            ang = min(0.32, q_w.angle)
            axis_l = (inv3 @ q_w.axis).normalized()
            rotate_about(arm, hand, Quaternion(axis_l, ang), hand.head.copy())


def build_specs():
    """60 cuadros (2.00s @ 30fps): señala a cámara con el índice derecho con firmeza de juez, sostén 0.80s, vuelve."""
    # Brazo izquierdo equilibrado y relajado al costado con leve acompañamiento de torso
    L_IDLE = dict(
        follow=0.40, clav_lift=0.0, clav_fwd=0.0,
        elbow=(0.220, 0.018, 1.078), wrist=(0.210, -0.025, 0.870),
        palm_dir=(-0.94, 0.24, 0.0), finger_curl=0.28,
    )
    L_POISED = dict(
        follow=0.40, clav_lift=-0.01, clav_fwd=0.0,
        elbow=(0.228, 0.032, 1.074), wrist=(0.212, -0.015, 0.872),
        palm_dir=(-0.92, 0.28, 0.0), finger_curl=0.34,
    )
    return [
        (0, dict(exact_rest=True)),
        # 8: preparación firme — brazo derecho sube fluido (baja el salto inicial) formando el índice
        (8, dict(
            lean_left=-0.010, pitch_fwd=0.020, yaw_left=0.048,
            head_tilt_left=-0.055, head_pitch_fwd=0.018, head_yaw_left=-0.040,
            R=dict(
                follow=0.42, clav_lift=0.012, clav_fwd=0.0,
                elbow=(-0.215, -0.048, 1.075), wrist=(-0.175, -0.195, 1.065),
                hand_dir=(0.06, -0.96, 0.24),
                palm_dir=(0.86, 0.16, -0.48), world_palm=True,
                point_strength=0.60,
            ),
            L=L_IDLE,
        )),
        # 17: IMPACTO DE VEREDICTO (t=0.57s) — brazo extendido firme hacia cámara, índice recto al lente
        (17, dict(
            lean_left=-0.024, pitch_fwd=0.062, yaw_left=0.115,
            head_tilt_left=-0.160, head_pitch_fwd=0.052, head_yaw_left=-0.105,
            R=dict(
                follow=0.45, clav_lift=0.046, clav_fwd=0.0,
                elbow=(-0.185, -0.240, 1.204), wrist=(-0.140, -0.455, 1.262),
                hand_dir=(0.06, -0.985, 0.16),
                palm_dir=(0.86, 0.16, -0.48), world_palm=True,
                point_strength=1.0,
                index_aim=(0.08, -0.992, 0.07),
            ),
            L=L_POISED,
        )),
        # 22: asentamiento firme (sutil freno autoritario tras el empuje)
        (22, dict(
            lean_left=-0.022, pitch_fwd=0.058, yaw_left=0.108,
            head_tilt_left=-0.168, head_pitch_fwd=0.056, head_yaw_left=-0.098,
            R=dict(
                follow=0.45, clav_lift=0.042, clav_fwd=0.0,
                elbow=(-0.187, -0.232, 1.198), wrist=(-0.143, -0.445, 1.255),
                hand_dir=(0.06, -0.985, 0.15),
                palm_dir=(0.86, 0.16, -0.48), world_palm=True,
                point_strength=1.0,
                index_aim=(0.08, -0.993, 0.06),
            ),
            L=L_POISED,
        )),
        # 41: fin de sostén firme de 0.80s (f=17..41 = 24 cuadros = 0.80s)
        (41, dict(
            lean_left=-0.020, pitch_fwd=0.054, yaw_left=0.102,
            head_tilt_left=-0.156, head_pitch_fwd=0.050, head_yaw_left=-0.092,
            R=dict(
                follow=0.45, clav_lift=0.040, clav_fwd=0.0,
                elbow=(-0.189, -0.228, 1.194), wrist=(-0.145, -0.439, 1.251),
                hand_dir=(0.06, -0.985, 0.15),
                palm_dir=(0.86, 0.16, -0.48), world_palm=True,
                point_strength=1.0,
                index_aim=(0.08, -0.993, 0.06),
            ),
            L=L_POISED,
        )),
        # 50: bajada limpia por el frente derecho relajando dedos
        (50, dict(
            lean_left=-0.008, pitch_fwd=0.018, yaw_left=0.035,
            head_tilt_left=-0.045, head_pitch_fwd=0.015, head_yaw_left=-0.030,
            R=dict(
                follow=0.40, clav_lift=0.010, clav_fwd=0.0,
                elbow=(-0.214, -0.052, 1.072), wrist=(-0.180, -0.195, 1.032),
                hand_dir=(0.04, -0.72, -0.68),
                palm_dir=(0.90, 0.22, -0.36), world_palm=True,
                point_strength=0.28,
            ),
            L=L_IDLE,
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

            jobs = [
                dict(side="R", delta=chest_delta, spec=spec["R"], margin=0.0025,
                     allow_uncurl=False, init_quats=clean_rest["R"], solver_stride=2),
                dict(side="L", delta=chest_delta, spec=spec["L"], margin=0.0025,
                     allow_uncurl=False, init_quats=clean_rest["L"], solver_stride=2),
            ]
            resolve_both_arms(collider, arm, pose_arm, jobs, passes=2)

        for bname in ALL_ANIMATED:
            q = arm.pose.bones[bname].rotation_quaternion.copy()
            per_bone_keys[bname].append((lag_for_bone(bname, frame), q))

        P = arm.pose.bones
        rw = world_pos(arm, P["J_Bip_R_Hand"])
        itip = world_pos(arm, P["J_Bip_R_Index3"], tail=True)
        ibase = world_pos(arm, P["J_Bip_R_Index1"])
        idir = (itip - ibase).normalized()
        d1 = (world_pos(arm, P["J_Bip_R_Index1"], tail=True) - ibase).normalized()
        d2 = (world_pos(arm, P["J_Bip_R_Index2"], tail=True) - world_pos(arm, P["J_Bip_R_Index2"])).normalized()
        d3 = (itip - world_pos(arm, P["J_Bip_R_Index3"])).normalized()
        deg12 = math.degrees(d1.angle(d2))
        deg23 = math.degrees(d2.angle(d3))
        head_p = world_pos(arm, P["J_Bip_C_Head"])
        print(
            f"[POSE f={frame:2d}] R_Wri=({rw.x:+.3f},{rw.y:+.3f},{rw.z:+.3f}) "
            f"IdxTip=({itip.x:+.3f},{itip.y:+.3f},{itip.z:+.3f}) IdxDir=({idir.x:+.2f},{idir.y:+.2f},{idir.z:+.2f}) "
            f"Bend12={deg12:4.1f}deg Bend23={deg23:4.1f}deg HeadZ={head_p.z:.3f}"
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
        "frente": make_cam("CamFrente", (0.0, -2.5, 1.22), (0.0, 0.0, 1.22), 1.04),
        "perfil": make_cam("CamPerfil", (-2.5, -0.20, 1.22), (0.0, -0.20, 1.22), 1.12),
        "arriba": make_cam("CamArriba", (0.0, -0.22, 2.8), (0.0, -0.22, 1.22), 1.06, top=True),
        "manos": make_cam("CamManos", (0.0, -2.2, 1.28), (-0.06, -0.35, 1.28), 0.62),
        "manos34": make_cam("CamManos34", (-1.15, -1.75, 1.32), (-0.12, -0.42, 1.26), 0.50),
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
            for cname in ("manos", "manos34"):
                scene.camera = cams[cname]
                scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{cname}.png")
                bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/senalar.vrma"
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
    print(f"[SENALAR_AUDIT] pen_entries={len(pen)} max_step_mm={max_mm:.2f} top_cont={top_cont} sample={pen[:3]}")
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros @ {FPS} fps = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cams = setup_render(scene)
        render_grid_frames(scene, cams, render_dir, [0, 8, 17, 22, 31, 41, 50, 60], closeup_frames=(17, 31))


if __name__ == "__main__":
    main()
