"""Animación "shh" (silencio de Faker) para NYRA en Blender -> shh.vrma.

Referencia estudiada: Tenor "Faker T1 shhh" (faker-t1-t1faker-shhh-skt1-gif-27053658) y su primer plano.
  - Mano derecha, índice recto y vertical apoyado al centro de los labios (la yema llega bajo la nariz).
  - Resto de dedos cerrados en puño bajo el mentón, pulgar recogido sobre el medio.
  - Palma de canto hacia su izquierda/atrás (nudillos a cámara), antebrazo casi vertical, codo abajo pegado al cuerpo.
  - Cabeza derecha, mentón apenas bajo, mirada fija a cámara, cara seria y tranquila. Entra rápido, sostiene, baja.

Duración: 80 cuadros @ 30fps = 2.67s (llega en f=15, sostén f=17..54 = 1.25s, vuelve a reposo).

Uso:
  blender --background --python scripts/blender/shh.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/shh.vrma [carpeta_renders]
"""
import math
import os
import sys

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloth_collision import ClothCollider, audit_clip_detailed, fix_interpolated_frames, measure_continuity, resolve_both_arms
import senalar as S
from senalar import world_pos, rotate_about, apply_rest, pose_body, pose_arm, ALL_ANIMATED, BODY_HEAD

FPS = 30
FRAME_END = 80

# Labio (centro, superficie de Face_00_SKIN en reposo, medido): z 1.383, y -0.073. Base de nariz z ~1.40.
LIP = Vector((0.0, -0.0731, 1.383))
FINGER_R = 0.0085  # radio del índice: eje del hueso delante de la piel
CONTACT_SD = -0.0005  # el índice apoya (aplasta medio milímetro), no atraviesa


def ik_elbow(S0, W, a, b, pole):
    """Codo de un brazo de 2 huesos (largos a, b) del hombro S0 a la muñeca W, hacia `pole`."""
    d = W - S0
    L = max(1e-4, min(d.length, a + b - 1e-4))
    dn = d.normalized()
    x = (a * a - b * b + L * L) / (2 * L)
    h = math.sqrt(max(0.0, a * a - x * x))
    p = pole - dn * pole.dot(dn)
    return S0 + dn * x + p.normalized() * h


def arm_lengths(arm, side):
    P = arm.pose.bones
    up, low = P[f"J_Bip_{side}_UpperArm"], P[f"J_Bip_{side}_LowerArm"]
    return (world_pos(arm, up, True) - world_pos(arm, up)).length, (world_pos(arm, low, True) - world_pos(arm, low)).length


def index_face_sd(arm, collider):
    """Distancia firmada mínima (m) de la piel del índice a la cara (Face_00_SKIN); < 0 = adentro."""
    snap = collider.snapshot()
    best = None
    for vi, part in collider.finger_verts["R"]["Index"]:
        sd, _ = collider._signed_zone_distance(snap["verts_w"][vi], snap, "FACE")
        if sd is not None and (best is None or sd < best):
            best = sd
    return best


def contact_point(arm):
    P = arm.pose.bones
    return world_pos(arm, P["J_Bip_R_Index3"]).lerp(world_pos(arm, P["J_Bip_R_Index3"], True), 0.45)


def pose_r_to_lips(arm, base_quats, head_delta, spec, collider):
    """Coloca el brazo derecho para que la falange distal del índice apoye en el labio (busca la muñeca)
    y corrige hacia adelante/atrás hasta que la piel del índice quede apenas apoyada (CONTACT_SD)."""
    P = arm.pose.bones
    lip = head_delta @ LIP
    fwd = (head_delta.to_3x3() @ Vector((0.0, -1.0, 0.0))).normalized()
    target = lip + fwd * (FINGER_R + spec.get("gap", 0.0)) + Vector(spec.get("lip_off", (0, 0, 0)))
    for _ in range(4):
        wrist = _solve_wrist(arm, base_quats, head_delta, spec, target)
        sd = index_face_sd(arm, collider)
        if sd is None:
            sd = 0.02
        if abs(sd - CONTACT_SD) < 0.0004:
            break
        target = target + fwd * (CONTACT_SD - sd)
        spec = dict(spec, wrist=tuple(wrist))
    return wrist, (target - contact_point(arm)).length, sd


def _solve_wrist(arm, base_quats, head_delta, spec, target):
    P = arm.pose.bones
    a, b = arm_lengths(arm, "R")
    wrist = Vector(spec["wrist"])
    pole = Vector(spec.get("pole", (-0.6, 0.35, -0.7)))
    for _ in range(7):
        for n, q in base_quats.items():
            P[n].rotation_quaternion = q.copy()
        S.refresh()
        sh = world_pos(arm, P["J_Bip_R_UpperArm"])
        elbow = ik_elbow(sh, wrist, a, b, pole)
        sp = dict(spec, elbow=tuple(elbow), wrist=tuple(wrist), follow=0.0)
        pose_arm(arm, "R", head_delta, sp)
        err = target - contact_point(arm)
        if err.length < 0.0006:
            break
        wrist = wrist + err
    return wrist


def shh_spec(**kw):
    s = dict(
        wrist=(-0.045, -0.175, 1.225),
        pole=(-0.65, 0.3, -0.7),
        # índice inclinado hacia atrás (de frente se ve vertical): el puño queda delante del cuello y los auriculares
        palm_dir=(0.80, 0.45, -0.40), world_palm=True,
        hand_dir=(0.16, 0.36, 0.92),
        point_strength=1.0,
        index_aim=(0.16, 0.36, 0.92),
        clav_lift=0.02,
    )
    s.update(kw)
    return s


L_IDLE = dict(follow=0.40, clav_lift=0.0, clav_fwd=0.0, elbow=(0.220, 0.018, 1.078), wrist=(0.210, -0.025, 0.870),
              palm_dir=(-0.94, 0.24, 0.0), finger_curl=0.28)
L_EASY = dict(follow=0.40, clav_lift=0.0, clav_fwd=0.0, elbow=(0.222, 0.026, 1.076), wrist=(0.206, -0.040, 0.874),
              palm_dir=(-0.92, 0.30, 0.0), finger_curl=0.34)


def build_specs():
    """Cuerpo: mentón baja apenas al llegar, leve compensación del torso a la izquierda, cabeza firme a cámara."""
    hold = dict(lean_left=0.012, pitch_fwd=0.012, yaw_left=0.03, head_tilt_left=-0.035, head_pitch_fwd=0.075, head_yaw_left=-0.02)
    return [
        (0, dict(exact_rest=True)),
        # 4: amago, el hombro se carga apenas y la cabeza sube un toque
        (4, dict(lean_left=-0.004, head_pitch_fwd=-0.015,
                 R=dict(follow=0.4, clav_lift=0.0, elbow=(-0.200, 0.012, 1.075), wrist=(-0.205, -0.065, 0.885),
                        palm_dir=(0.9, 0.3, 0.0), point_strength=0.15), L=L_IDLE)),
        # 8: el antebrazo sube por delante de la panza, la mano apunta adelante (no da vuelta de golpe)
        (8, dict(lean_left=0.003, pitch_fwd=0.004, yaw_left=0.008, head_pitch_fwd=0.01,
                 R=dict(follow=0.4, clav_lift=0.008, elbow=(-0.190, -0.030, 1.070), wrist=(-0.150, -0.180, 1.010),
                        hand_dir=(0.10, -0.92, 0.38), palm_dir=(0.80, 0.30, 0.50), world_palm=True, point_strength=0.45),
                 L=L_IDLE)),
        # 11: la mano llega bajo el mentón con el índice ya armado
        (11, dict(lean_left=0.008, pitch_fwd=0.009, yaw_left=0.02, head_pitch_fwd=0.04,
                  R=dict(follow=0.4, clav_lift=0.016, elbow=(-0.160, -0.070, 1.080), wrist=(-0.070, -0.205, 1.170),
                         hand_dir=(0.15, 0.05, 0.99), palm_dir=(0.80, 0.50, -0.20), world_palm=True, point_strength=0.85),
                  L=L_EASY)),
        # 15: llega al labio con un pequeño pase (mentón baja de más)
        (15, dict(dict(hold, head_pitch_fwd=0.095, pitch_fwd=0.016), R=shh_spec(lips=True), L=L_EASY)),
        # 19: se asienta
        (19, dict(hold, R=shh_spec(lips=True), L=L_EASY)),
        # 36: respiración en el sostén (no queda congelada)
        (36, dict(dict(hold, head_pitch_fwd=0.068, head_tilt_left=-0.045, pitch_fwd=0.008), R=shh_spec(lips=True), L=L_EASY)),
        # 54: fin del sostén
        (54, dict(hold, R=shh_spec(lips=True), L=L_EASY)),
        # 60: despega el dedo de la boca hacia adelante y abajo
        (60, dict(lean_left=0.007, pitch_fwd=0.008, yaw_left=0.018, head_pitch_fwd=0.035, head_tilt_left=-0.02,
                  R=dict(follow=0.4, clav_lift=0.012, elbow=(-0.170, -0.060, 1.075), wrist=(-0.095, -0.205, 1.130),
                         hand_dir=(0.10, -0.40, 0.91), palm_dir=(0.80, 0.50, -0.20), world_palm=True, point_strength=0.55),
                  L=L_EASY)),
        # 66: baja con la mano colgando y los dedos soltándose
        (66, dict(lean_left=0.002, pitch_fwd=0.003, head_pitch_fwd=0.012,
                  R=dict(follow=0.4, clav_lift=0.004, elbow=(-0.200, -0.020, 1.070), wrist=(-0.165, -0.135, 0.975),
                         hand_dir=(0.05, -0.55, -0.83), palm_dir=(0.85, 0.40, 0.0), world_palm=True, finger_curl=0.32),
                  L=L_IDLE)),
        # 73: casi en reposo, pasa un poco del centro
        (73, dict(lean_left=-0.003, head_pitch_fwd=-0.006,
                  R=dict(follow=0.4, clav_lift=0.0, elbow=(-0.205, 0.010, 1.075), wrist=(-0.210, -0.050, 0.880),
                         palm_dir=(0.9, 0.3, 0.0), finger_curl=0.28), L=L_IDLE)),
        (FRAME_END, dict(exact_rest=True)),
    ]


def report(arm, collider, frame, tag=""):
    P = arm.pose.bones
    snap = collider.snapshot()
    face = []
    for vi, part in collider.hand_verts["R"]:
        sd, _ = collider._signed_zone_distance(snap["verts_w"][vi], snap, "FACE")
        if sd is not None:
            face.append((sd, part))
    face.sort()
    idx = [x for x in face if x[1].startswith("Index")]
    oth = [x for x in face if not x[1].startswith("Index")]
    acc = bpy.data.objects.get("Accessories")
    acc_d = None
    if acc is not None:
        from mathutils.bvhtree import BVHTree
        av = collider.eval_verts_world(acc)
        bvh = BVHTree.FromPolygons(av, [tuple(p.vertices) for p in acc.data.polygons], all_triangles=False)
        for vi, part in collider.hand_verts["R"][::2]:
            loc, _, _, dd = bvh.find_nearest(snap["verts_w"][vi])
            if loc is not None and (acc_d is None or dd < acc_d[0]):
                acc_d = (dd, part)
    i1, i3 = world_pos(arm, P["J_Bip_R_Index1"]), world_pos(arm, P["J_Bip_R_Index3"], True)
    d = (i3 - i1).normalized()
    fmt = lambda l: f"{l[0][0]*1000:+.1f}mm@{l[0][1]}" if l else "lejos"
    print(f"[SHH f={frame:2d}{tag}] idx_face={fmt(idx)} otros_face={fmt(oth)} auris={fmt([acc_d]) if acc_d else '-'} "
          f"idxTip=({i3.x:+.3f},{i3.y:+.3f},{i3.z:+.3f}) idxDir=({d.x:+.2f},{d.y:+.2f},{d.z:+.2f})", flush=True)


def insert_all_keys(arm, collider):
    apply_rest(arm)
    P = arm.pose.bones
    rest_uchest = P["J_Bip_C_UpperChest"].matrix.copy()
    rest_head = P["J_Bip_C_Head"].matrix.copy()
    per_bone = {b: [] for b in ALL_ANIMATED}
    for frame, spec in build_specs():
        apply_rest(arm)
        if not spec.get("exact_rest"):
            pose_body(arm, **{k: spec.get(k, 0.0) for k in ("lean_left", "pitch_fwd", "yaw_left", "head_tilt_left", "head_pitch_fwd", "head_yaw_left")})
            chest_delta = P["J_Bip_C_UpperChest"].matrix.copy() @ rest_uchest.inverted()
            head_delta = arm.matrix_world @ P["J_Bip_C_Head"].matrix @ rest_head.inverted() @ arm.matrix_world.inverted()
            base = collider.capture_arm_quats(("R", "L"))
            jobs = [dict(side="L", delta=chest_delta, spec=spec["L"], margin=0.0025, allow_uncurl=False,
                         init_quats=base["L"], solver_stride=2)]
            if spec["R"].get("lips"):
                wrist, err, sd = pose_r_to_lips(arm, base["R"], head_delta, spec["R"], collider)
                print(f"[SOLVE f={frame}] wrist=({wrist.x:+.3f},{wrist.y:+.3f},{wrist.z:+.3f}) err={err*1000:.1f}mm idx_sd={sd*1000:+.1f}mm", flush=True)
                resolve_both_arms(collider, arm, pose_arm, jobs, passes=1)
            else:
                jobs.append(dict(side="R", delta=chest_delta, spec=spec["R"], margin=0.0025, allow_uncurl=False,
                                 init_quats=base["R"], solver_stride=2))
                resolve_both_arms(collider, arm, pose_arm, jobs, passes=2)
        report(arm, collider, frame)
        for b in ALL_ANIMATED:
            f = frame if frame in (0, FRAME_END) or b not in BODY_HEAD else min(FRAME_END - 1, frame + 1)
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
    from mathutils import Euler

    def cam(name, loc, target, scale):
        cd = bpy.data.cameras.new(name)
        cd.type = "ORTHO"
        cd.ortho_scale = scale
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(target) - Vector(loc)).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(co)
        return co

    cams["manos"] = cam("CamCara", (0.0, -2.2, 1.36), (0.0, 0.0, 1.36), 0.30)
    cams["manos34"] = cam("CamCara34", (-1.3, -1.8, 1.38), (-0.02, -0.08, 1.36), 0.30)
    cams["perfilcara"] = cam("CamPerfilCara", (-2.2, -0.08, 1.37), (0.0, -0.08, 1.37), 0.28)
    return cams


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/shh.vrma"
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
    # Solo la entrada y la salida: en el sostén el índice tiene que tocar el labio (contacto buscado)
    fixed = fix_interpolated_frames(collider, arm, list(range(1, 15)) + list(range(55, FRAME_END)), margin=0.0020,
                                    uncurl_sides=(), lowerarm_sides=("L",), hand_rot_sides=("L",))
    print(f"[CLOTH_FIX] {fixed}", flush=True)
    for f in range(0, FRAME_END + 1, 3):
        scene.frame_set(f)
        report(arm, collider, f, " clip")
    aud = audit_clip_detailed(collider, arm, range(0, FRAME_END + 1), margin=0.0, stride=1, include_face=True)
    for fr, side, items in aud["penetration_report"]:
        print(f"[PEN f={fr:02d} {side}]", ", ".join(f"{k}={v*1000:.1f}mm" for v, k in items), flush=True)
    cont = measure_continuity(arm, range(0, FRAME_END + 1))
    print("[CONT]", sorted(((round(v["max_mm"], 1), k, v["at_frame"]) for k, v in cont.items()), reverse=True)[:4], flush=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cams = setup_render(scene)
        os.makedirs(render_dir, exist_ok=True)
        for f in (0, 4, 8, 11, 15, 19, 36, 54, 60, 66, 73):
            scene.frame_set(f)
            S.refresh()
            for v in ("frente", "perfil", "arriba") + (("manos", "manos34", "perfilcara") if f in (11, 15, 36, 60) else ()):
                scene.camera = cams[v]
                scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{v}.png")
                bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
