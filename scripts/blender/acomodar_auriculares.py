"""Animación "acomodar_auriculares" para NYRA en Blender -> acomodar_auriculares.vrma.

Referencias estudiadas:
  - Tenor Brooklyn Nine-Nine Rosa Diaz (brooklyn-nine-nine-rosa-diaz-putting-headphones-on-headphones-headset-gif-22768719,
    cuadros f=45..63): ambas manos ahuecadas sobre las copas con dedos curvados en cascada, leve inclinación de cabeza
    y actitud serena.
  - Tenor Sway's Universe headphones (reaction-meme-reaction-image-reaction-pic-meme-tiktok-meme-gif-10257301598531305793,
    cuadros f=0..5): agarre bilateral de las copas con codos cómodos abajo/adelante y acompañamiento natural del torso.

Adaptado a NYRA.vrm: sus auriculares (`Accessories`, N00_006_01_Headphones_01_ACC) descansan alrededor del cuello
(x ∈ [±0.030, ±0.103], y ∈ [-0.079, +0.009], z ∈ [1.294, 1.378] en Blender). Ambas manos suben con codos pegados al
torso (dentro del margen OBS |x| <= 0.24), las palmas miran hacia el cuello/copas con los pulgares recogidos hacia
adentro/abajo y los dedos envolviendo la cara frontal-exterior de cada copa; hace un ajuste suave (alza/acomoda y
asienta) con inclinación natural de cabeza y vuelve a reposo.

Duración: 90 cuadros @ 30fps = 3.00s (subida f=0..20, acomodo y sostén f=20..62, bajada f=62..90).

Uso:
  blender --background --python scripts/blender/acomodar_auriculares.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/acomodar_auriculares.vrma [carpeta_renders]
"""
import math
import os
import sys

import bpy
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloth_collision import (
    ClothCollider,
    audit_clip_detailed,
    fix_interpolated_frames,
    measure_continuity,
    resolve_both_arms,
)
import senalar as S
from senalar import ALL_ANIMATED, BODY_HEAD, apply_rest, pose_arm, pose_body, world_pos

FPS = 30
FRAME_END = 90  # 3.00s @ 30fps

# Cara frontal-exterior de cada copa en reposo (medido en NYRA.vrm, coords Blender: z arriba, -y adelante)
CUP_LOCAL = {
    "R": Vector((-0.077, -0.064, 1.335)),
    "L": Vector((0.077, -0.064, 1.330)),
}
FINGER_R = 0.0085
TARGET_CLEAR = 0.0014  # ~1.4 mm de holgura entre piel de dedos y copa (contacto visual limpio sin atravesar)


def ik_elbow(S0, W, a, b, pole):
    """Codo de un brazo de 2 huesos (largos a, b) del hombro S0 a la muñeca W, hacia `pole`."""
    d = W - S0
    L = max(1e-4, min(d.length, a + b - 1e-4))
    dn = d.normalized()
    x = (a * a - b * b + L * L) / (2 * L)
    h = math.sqrt(max(0.0, a * a - x * x))
    p = pole - dn * pole.dot(dn)
    if p.length < 1e-6:
        p = Vector((0.0, 0.0, -1.0))
    return S0 + dn * x + p.normalized() * h


def arm_lengths(arm, side):
    P = arm.pose.bones
    up, low = P[f"J_Bip_{side}_UpperArm"], P[f"J_Bip_{side}_LowerArm"]
    return (
        (world_pos(arm, up, True) - world_pos(arm, up)).length,
        (world_pos(arm, low, True) - world_pos(arm, low)).length,
    )


def build_acc_bvh(collider):
    acc = bpy.data.objects.get("Accessories")
    if acc is None:
        return None
    av = collider.eval_verts_world(acc)
    return BVHTree.FromPolygons(av, [tuple(p.vertices) for p in acc.data.polygons], all_triangles=False)


def acc_min_dist(collider, bvh, side):
    """Distancia mínima (m) de la mano `side` a `Accessories`, y cantidad de vértices dentro."""
    if bvh is None:
        return None, None, 0
    snap = collider.snapshot()
    best = None
    best_part = None
    inside = 0
    for vi, part in collider.hand_verts[side]:
        pt = snap["verts_w"][vi]
        loc, nor, _, dd = bvh.find_nearest(pt)
        if loc is None:
            continue
        sgn = (pt - loc).dot(nor)
        sd = dd if sgn >= 0 else -dd
        if sd < -0.0005:
            inside += 1
        if best is None or sd < best:
            best = sd
            best_part = part
    return best, best_part, inside


def torso_min_dist(collider, side):
    """Distancia firmada mínima (m) de la mano `side` al buzo (TORSO) y cara (FACE)."""
    snap = collider.snapshot()
    best = None
    best_lbl = None
    for vi, part in collider.hand_verts[side]:
        for zone in ("TORSO", "FACE"):
            sd, _ = collider._signed_zone_distance(snap["verts_w"][vi], snap, zone)
            if sd is not None and (best is None or sd < best):
                best = sd
                best_lbl = f"{zone}:{part}"
    return best, best_lbl


def pad_point(arm, side):
    """Punto medio de las yemas de índice y medio (zona que apoya en la cara frontal-exterior de la copa)."""
    P = arm.pose.bones
    i2 = world_pos(arm, P[f"J_Bip_{side}_Index2"]).lerp(world_pos(arm, P[f"J_Bip_{side}_Index3"], True), 0.55)
    m2 = world_pos(arm, P[f"J_Bip_{side}_Middle2"]).lerp(world_pos(arm, P[f"J_Bip_{side}_Middle3"], True), 0.55)
    return i2.lerp(m2, 0.5)


def tuck_thumb_to_cup(arm, side, strength=1.0):
    """Recoge el pulgar hacia el borde lateral-inferior de la copa/índice para que nunca sobresalga hacia afuera."""
    if strength <= 1e-4:
        return
    P = arm.pose.bones
    th1, th2, th3 = (P[f"J_Bip_{side}_Thumb{j}"] for j in (1, 2, 3))
    idx1 = world_pos(arm, P[f"J_Bip_{side}_Index1"])
    idx2 = world_pos(arm, P[f"J_Bip_{side}_Index2"])
    mid1 = world_pos(arm, P[f"J_Bip_{side}_Middle1"])
    n_w = S.palm_normal(arm, side)
    # Metas suaves: base del pulgar acompañada hacia Index1, puntas curvadas hacia el lado palmar de Index2
    t1_tgt = idx1.lerp(idx2, 0.35) + n_w * 0.018
    t2_tgt = idx2.lerp(mid1, 0.25) + n_w * 0.022
    t3_tgt = idx2 + n_w * 0.026
    for pb, tgt, w in ((th1, t1_tgt, 0.65), (th2, t2_tgt, 0.78), (th3, t3_tgt, 0.85)):
        q0 = pb.rotation_quaternion.copy()
        S.aim_bone(arm, pb, tgt)
        q1 = pb.rotation_quaternion.copy()
        if q0.dot(q1) < 0.0:
            q1 = -q1
        pb.rotation_quaternion = q0.slerp(q1, min(1.0, w * strength)).normalized()
        S.refresh()


def pose_hand_to_cup(arm, side, base_quats, uchest_delta, spec, collider, bvh):
    """Ubica la muñeca del lado `side` con IK de 2 huesos (codo cómodo abajo/adelante) para que las yemas
    de índice y medio apoyen en la cara frontal-exterior de la copa del auricular, evitando penetrar tanto
    los auriculares como el cuello del buzo y la cara."""
    P = arm.pose.bones
    a, b = arm_lengths(arm, side)
    sgn = -1.0 if side == "R" else 1.0
    # Normal de empuje hacia afuera/adelante desde la copa (mantiene dedos fuera del buzo y de la copa)
    out_dir = (uchest_delta.to_3x3() @ Vector((sgn * 0.42, -0.88, 0.22))).normalized()
    cup_pt = uchest_delta @ (CUP_LOCAL[side] + Vector(spec.get("cup_off", (0.0, 0.0, 0.0))))
    target = cup_pt + out_dir * (FINGER_R + spec.get("gap", 0.004))
    wrist = Vector(spec["wrist"])
    # Polo abajo y adelante-afuera suave -> mantiene codos en |x| <= 0.22 (sin "alas de pollo")
    pole = Vector(spec.get("pole", (sgn * 0.24, -0.42, -0.87)))

    sd = None
    tsd = None
    for _ in range(5):
        for _ in range(7):
            for n, q in base_quats.items():
                P[n].rotation_quaternion = q.copy()
            S.refresh()
            sh = world_pos(arm, P[f"J_Bip_{side}_UpperArm"])
            elbow = ik_elbow(sh, wrist, a, b, pole)
            sp = dict(spec, elbow=tuple(elbow), wrist=tuple(wrist), follow=0.0)
            pose_arm(arm, side, uchest_delta, sp)
            tuck_thumb_to_cup(arm, side, spec.get("thumb_tuck", 1.0))
            err = target - pad_point(arm, side)
            if err.length < 0.0008:
                break
            wrist = wrist + err
        sd, _, _ = acc_min_dist(collider, bvh, side)
        tsd, _ = torso_min_dist(collider, side)
        desired_acc = spec.get("contact_sd", TARGET_CLEAR)
        desired_torso = 0.0020
        push_acc = (desired_acc - sd) if sd is not None else 0.0
        push_torso = (desired_torso - tsd) if (tsd is not None and tsd < desired_torso) else 0.0
        # Si penetra buzo/cara o auriculares, empujar hacia afuera/adelante; si está lejos de ambos, acercar a la copa
        if push_torso > 0.0004 or push_acc > 0.0008:
            push = max(push_acc, push_torso)
        elif abs(push_acc) < 0.0010:
            break
        else:
            push = push_acc
        target = target + out_dir * max(-0.010, min(0.018, push))
    return wrist, (target - pad_point(arm, side)).length, sd, tsd


def cup_spec(side, **kw):
    sgn = -1.0 if side == "R" else 1.0
    # Palma mira atrás-adentro hacia la cara frontal-exterior de la copa, dedos curvados abrazando la curva
    s = dict(
        wrist=(sgn * 0.112, -0.150, 1.248),
        pole=(sgn * 0.24, -0.44, -0.86),
        palm_dir=(-sgn * 0.38, 0.87, -0.31),
        world_palm=True,
        hand_dir=(-sgn * 0.34, 0.42, 0.84),
        wrist_cup=0.14,
        finger_curl=0.52 if side == "R" else 0.48,
        thumb_curl=0.55,
        thumb_open=-0.20,
        thumb_tuck=1.0,
        clav_lift=0.016,
        clav_fwd=0.0,
        cup=True,
    )
    s.update(kw)
    return s


def build_specs():
    """90 cuadros (3.00s @ 30fps): subida suave, apoyo y ajuste natural de ambas copas al cuello, bajada relajada."""
    hold_body = dict(
        lean_left=0.015, pitch_fwd=0.016, yaw_left=0.032,
        head_tilt_left=-0.072, head_pitch_fwd=0.056, head_yaw_left=-0.024,
    )
    return [
        (0, dict(exact_rest=True)),
        # 5: amago suave
        (5, dict(
            lean_left=-0.004, pitch_fwd=-0.004, head_pitch_fwd=-0.012, head_tilt_left=0.010,
            R=dict(follow=0.4, clav_lift=-0.004, elbow=(-0.195, 0.004, 1.070), wrist=(-0.205, -0.055, 0.880),
                   palm_dir=(0.88, 0.36, 0.0), finger_curl=0.26),
            L=dict(follow=0.4, clav_lift=-0.004, elbow=(0.198, 0.008, 1.072), wrist=(0.208, -0.045, 0.876),
                   palm_dir=(-0.88, 0.36, 0.0), finger_curl=0.26),
        )),
        # 10: paso intermedio bajo — antebrazos suben por el frente con mano apuntando adelante (sin látigo en muñeca)
        (10, dict(
            lean_left=0.002, pitch_fwd=0.004, yaw_left=0.008,
            head_tilt_left=-0.015, head_pitch_fwd=0.008, head_yaw_left=-0.006,
            R=dict(follow=0.4, clav_lift=0.004, elbow=(-0.192, -0.042, 1.068), wrist=(-0.172, -0.178, 1.005),
                   hand_dir=(0.08, -0.94, 0.32), palm_dir=(0.68, 0.70, -0.22), world_palm=True,
                   finger_curl=0.34, thumb_curl=0.32, thumb_open=-0.10),
            L=dict(follow=0.4, clav_lift=0.002, elbow=(0.196, -0.034, 1.068), wrist=(0.180, -0.162, 0.975),
                   hand_dir=(-0.08, -0.96, 0.24), palm_dir=(-0.68, 0.70, -0.22), world_palm=True,
                   finger_curl=0.32, thumb_curl=0.30, thumb_open=-0.10),
        )),
        # 15: paso intermedio alto — manos frente al pecho girando palmas hacia las copas
        (15, dict(
            lean_left=0.008, pitch_fwd=0.010, yaw_left=0.020,
            head_tilt_left=-0.042, head_pitch_fwd=0.028, head_yaw_left=-0.015,
            R=dict(follow=0.4, clav_lift=0.010, elbow=(-0.198, -0.085, 1.075), wrist=(-0.130, -0.200, 1.175),
                   hand_dir=(0.24, 0.15, 0.96), palm_dir=(0.38, 0.88, -0.28), world_palm=True,
                   finger_curl=0.38, thumb_curl=0.36, thumb_open=-0.10),
            L=dict(follow=0.4, clav_lift=0.008, elbow=(0.202, -0.075, 1.072), wrist=(0.140, -0.195, 1.145),
                   hand_dir=(-0.24, 0.05, 0.97), palm_dir=(-0.38, 0.88, -0.28), world_palm=True,
                   finger_curl=0.36, thumb_curl=0.34, thumb_open=-0.10),
        )),
        # 20: llegada — dedos de ambas manos apoyados con suavidad en la cara frontal-exterior de las copas
        (20, dict(
            lean_left=0.012, pitch_fwd=0.014, yaw_left=0.028,
            head_tilt_left=-0.062, head_pitch_fwd=0.046, head_yaw_left=-0.020,
            R=cup_spec("R", cup_off=(0.0, 0.0, 0.002), clav_lift=0.016),
            L=cup_spec("L", cup_off=(0.0, -0.003, -0.003), clav_lift=0.014),
        )),
        # 29: ajuste 1 — leve tirón/acomodo hacia arriba y afuera (+1.6 cm) con cabeza ladeando y hombros acompañando
        (29, dict(
            lean_left=0.022, pitch_fwd=0.006, yaw_left=0.044,
            head_tilt_left=-0.098, head_pitch_fwd=0.018, head_yaw_left=-0.036,
            R=cup_spec("R", cup_off=(-0.008, -0.008, 0.016), clav_lift=0.032, finger_curl=0.50, wrist_cup=0.14),
            L=cup_spec("L", cup_off=(0.008, -0.007, 0.012), clav_lift=0.028, finger_curl=0.46, wrist_cup=0.12),
        )),
        # 40: asentamiento — baja y asienta las copas cómodas al cuello con leve asentimiento de mentón
        (40, dict(
            dict(hold_body, head_tilt_left=-0.078, head_pitch_fwd=0.072, pitch_fwd=0.020),
            R=cup_spec("R", cup_off=(0.002, -0.002, -0.004), clav_lift=0.012, finger_curl=0.44, wrist_cup=0.10),
            L=cup_spec("L", cup_off=(-0.002, -0.003, -0.006), clav_lift=0.010, finger_curl=0.41, wrist_cup=0.09),
        )),
        # 51: segundo micro-toque / respiración viva en sostén
        (51, dict(
            dict(hold_body, lean_left=0.010, yaw_left=0.024, head_tilt_left=-0.056, head_pitch_fwd=0.048),
            R=cup_spec("R", cup_off=(-0.003, -0.004, 0.005), clav_lift=0.018, finger_curl=0.46),
            L=cup_spec("L", cup_off=(0.003, -0.004, 0.001), clav_lift=0.015, finger_curl=0.42),
        )),
        # 61: fin del sostén — izquierda ya afloja apenas 4 mm antes de bajar
        (61, dict(
            hold_body,
            R=cup_spec("R", cup_off=(0.0, -0.003, -0.002), clav_lift=0.014, finger_curl=0.40),
            L=cup_spec("L", cup_off=(0.004, -0.008, -0.005), clav_lift=0.010, finger_curl=0.36, gap=0.008, contact_sd=0.006),
        )),
        # 68: despegue hacia adelante/abajo
        (68, dict(
            lean_left=0.006, pitch_fwd=0.008, yaw_left=0.015,
            head_tilt_left=-0.030, head_pitch_fwd=0.026, head_yaw_left=-0.010,
            R=dict(follow=0.4, clav_lift=0.008, elbow=(-0.198, -0.075, 1.074), wrist=(-0.135, -0.205, 1.165),
                   hand_dir=(0.20, 0.0, 0.98), palm_dir=(0.42, 0.86, -0.28), world_palm=True,
                   finger_curl=0.34, thumb_curl=0.30, thumb_open=-0.08),
            L=dict(follow=0.4, clav_lift=0.005, elbow=(0.202, -0.062, 1.072), wrist=(0.148, -0.195, 1.115),
                   hand_dir=(-0.18, -0.25, 0.95), palm_dir=(-0.45, 0.85, -0.26), world_palm=True,
                   finger_curl=0.32, thumb_curl=0.28, thumb_open=-0.08),
        )),
        # 75: bajada intermedia relajando dedos (apuntando adelante-abajo para evitar látigo)
        (75, dict(
            lean_left=0.002, pitch_fwd=0.003, head_tilt_left=-0.008, head_pitch_fwd=0.010,
            R=dict(follow=0.4, clav_lift=0.002, elbow=(-0.198, -0.030, 1.072), wrist=(-0.175, -0.155, 0.995),
                   hand_dir=(0.06, -0.92, -0.38), palm_dir=(0.75, 0.62, -0.20), world_palm=True, finger_curl=0.30),
            L=dict(follow=0.4, clav_lift=0.0, elbow=(0.202, -0.020, 1.074), wrist=(0.185, -0.135, 0.960),
                   hand_dir=(-0.06, -0.90, -0.43), palm_dir=(-0.75, 0.62, -0.20), world_palm=True, finger_curl=0.28),
        )),
        # 83: leve rebote suave antes de reposo
        (83, dict(
            lean_left=-0.003, head_tilt_left=0.006, head_pitch_fwd=-0.005,
            R=dict(follow=0.4, clav_lift=0.0, elbow=(-0.196, 0.006, 1.072), wrist=(-0.205, -0.045, 0.880),
                   palm_dir=(0.88, 0.36, 0.0), finger_curl=0.26),
            L=dict(follow=0.4, clav_lift=0.0, elbow=(0.200, 0.010, 1.074), wrist=(0.208, -0.038, 0.876),
                   palm_dir=(-0.88, 0.36, 0.0), finger_curl=0.26),
        )),
        (FRAME_END, dict(exact_rest=True)),
    ]


def report(arm, collider, frame, tag=""):
    P = arm.pose.bones
    bvh = build_acc_bvh(collider)
    parts = []
    for side in ("R", "L"):
        sd, part, inside = acc_min_dist(collider, bvh, side)
        tsd, tlbl = torso_min_dist(collider, side)
        w = world_pos(arm, P[f"J_Bip_{side}_Hand"])
        e = world_pos(arm, P[f"J_Bip_{side}_LowerArm"])
        pad = pad_point(arm, side)
        s_str = f"{sd*1000:+.1f}mm@{part}(in={inside})" if sd is not None else "-"
        t_str = f"{tsd*1000:+.1f}mm@{tlbl}" if tsd is not None else "-"
        parts.append(
            f"{side}:auris={s_str} body={t_str} pad=({pad.x:+.3f},{pad.y:+.3f},{pad.z:+.3f}) "
            f"elb=({e.x:+.3f},{e.y:+.3f},{e.z:+.3f}) wri=({w.x:+.3f},{w.y:+.3f},{w.z:+.3f})"
        )
    print(f"[AURIS f={frame:2d}{tag}] " + " | ".join(parts), flush=True)


def insert_all_keys(arm, collider):
    apply_rest(arm)
    P = arm.pose.bones
    rest_uchest = P["J_Bip_C_UpperChest"].matrix.copy()
    per_bone = {b: [] for b in ALL_ANIMATED}

    for frame, spec in build_specs():
        apply_rest(arm)
        if not spec.get("exact_rest"):
            pose_body(arm, **{
                k: spec.get(k, 0.0)
                for k in ("lean_left", "pitch_fwd", "yaw_left", "head_tilt_left", "head_pitch_fwd", "head_yaw_left")
            })
            chest_delta = P["J_Bip_C_UpperChest"].matrix.copy() @ rest_uchest.inverted()
            chest_world_delta = arm.matrix_world @ chest_delta @ arm.matrix_world.inverted()
            base = collider.capture_arm_quats(("R", "L"))
            bvh = build_acc_bvh(collider)

            jobs = []
            for side in ("R", "L"):
                sp = spec[side]
                if sp.get("cup"):
                    w, err, sd, tsd = pose_hand_to_cup(arm, side, base[side], chest_world_delta, sp, collider, bvh)
                    t_s = f"{tsd*1000:+.1f}mm" if tsd is not None else "-"
                    print(f"[SOLVE f={frame:2d} {side}] wrist=({w.x:+.3f},{w.y:+.3f},{w.z:+.3f}) err={err*1000:.1f}mm auris_sd={sd*1000:+.1f}mm body_sd={t_s}", flush=True)
                else:
                    jobs.append(dict(
                        side=side, delta=chest_delta, spec=sp,
                        margin=0.0025, allow_uncurl=False, init_quats=base[side], solver_stride=2,
                    ))
            if jobs:
                resolve_both_arms(collider, arm, pose_arm, jobs, passes=2)

        report(arm, collider, frame)
        for b in ALL_ANIMATED:
            if frame in (0, FRAME_END):
                f = frame
            elif b in BODY_HEAD:
                f = min(FRAME_END - 1, frame + 1)
            else:
                f = frame
            per_bone[b].append((f, P[b].rotation_quaternion.copy()))

    for b, items in per_bone.items():
        pb, prev = P[b], None
        for f, q in sorted(items, key=lambda x: x[0]):
            if prev is not None and q.dot(prev) < 0.0:
                q = -q
            prev = q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)


def setup_render(scene):
    cams = S.setup_render(scene)

    def cam(name, loc, target, scale):
        cd = bpy.data.cameras.new(name)
        cd.type = "ORTHO"
        cd.ortho_scale = scale
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(target) - Vector(loc)).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(co)
        return co

    cams["auris"] = cam("CamAuris", (0.0, -2.2, 1.32), (0.0, -0.02, 1.32), 0.36)
    cams["auris34"] = cam("CamAuris34", (-1.3, -1.8, 1.34), (0.0, -0.04, 1.32), 0.36)
    cams["auris34L"] = cam("CamAuris34L", (1.3, -1.8, 1.34), (0.0, -0.04, 1.32), 0.36)
    cd = bpy.data.cameras.new("CamDirecto")
    cd.type = "PERSP"
    cd.angle = math.radians(24.0)
    co = bpy.data.objects.new("CamDirecto", cd)
    co.location = Vector((0.0, -2.4, 1.236))
    co.rotation_euler = (Vector((0.0, 0.0, 1.206)) - co.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(co)
    cams["directo"] = co
    return cams


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/acomodar_auriculares.vrma"
    render_dir = argv[2] if len(argv) > 2 else None

    S.clear_scene()
    bpy.ops.import_scene.vrm(filepath=vrm_in)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bpy.context.view_layer.objects.active = arm
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 0, FRAME_END

    collider = ClothCollider(arm, include_face=True)
    bpy.ops.object.mode_set(mode="POSE")
    insert_all_keys(arm, collider)

    # Corregir colisiones interpoladas en toda la animación (buzo + cara)
    fixed = fix_interpolated_frames(
        collider, arm,
        list(range(1, FRAME_END)),
        margin=0.0018,
        uncurl_sides=(),
        lowerarm_sides=("R", "L"),
        hand_rot_sides=(),
    )
    print(f"[CLOTH_FIX] {fixed}", flush=True)

    aud = audit_clip_detailed(collider, arm, range(0, FRAME_END + 1), margin=0.0, stride=1, include_face=True)
    for fr, side, items in aud["penetration_report"]:
        print(f"[PEN f={fr:02d} {side}]", ", ".join(f"{k}={v*1000:.1f}mm" for v, k in items), flush=True)
    if not aud["penetration_report"]:
        print("[PEN] 0 penetraciones buzo/cara en todos los cuadros", flush=True)

    worst_acc = {"R": (999.0, -1, ""), "L": (999.0, -1, "")}
    for f in range(0, FRAME_END + 1):
        scene.frame_set(f)
        S.refresh()
        bvh = build_acc_bvh(collider)
        for side in ("R", "L"):
            sd, part, inside = acc_min_dist(collider, bvh, side)
            if sd is not None and sd < worst_acc[side][0]:
                worst_acc[side] = (sd, f, f"{part}(in={inside})")
    print("[AURIS_MIN]", {k: (round(v[0] * 1000, 2), f"f={v[1]}", v[2]) for k, v in worst_acc.items()}, flush=True)

    cont = measure_continuity(arm, range(0, FRAME_END + 1))
    print("[CONT]", sorted(((round(v["max_mm"], 1), k, v["at_frame"]) for k, v in cont.items()), reverse=True)[:5], flush=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cams = setup_render(scene)
        os.makedirs(render_dir, exist_ok=True)
        key_frames = (0, 10, 15, 20, 29, 40, 51, 61, 68, 75)
        for f in key_frames:
            scene.frame_set(f)
            S.refresh()
            views = ["frente", "perfil", "arriba"]
            if f in (20, 29, 40, 61):
                views += ["auris", "auris34", "auris34L", "directo"]
            for v in views:
                scene.camera = cams[v]
                scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{v}.png")
                bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
