"""Animación "proyectarse" (meme del rayo de los ojos, "AMOOOR ES TAN CORTO EL CARIÑOOO") para NYRA -> proyectarse.vrma.

Referencia estudiada: Tenor "Proyectada" (proyectada-gif-8397609399832584876) y "Releasing Power"
(releasing-power-...-5596958111840034330): de rodillas, pecho afuera, brazos tirados hacia abajo y afuera (~40°) con los
codos apenas doblados y las manos crispadas, cabeza echada atrás y un rayo enorme de los ojos hacia arriba.
NYRA lo hace con su look; el rayo (genérico, sin visor) lo dibuja vrm.js.

Fases: se tira de rodillas mientras se carga (se encoge, puños, cabeza abajo) -> cae y explota (f=14) -> sostén de
rodillas temblando hasta f=127 -> se desinfla -> se levanta -> reposo.
Rodillas: muslo casi vertical, canilla apoyada atrás, empeine en el piso; la cadera baja ~47 cm (medido: muslo 35 cm,
canilla 41 cm, cadera a 91 cm). En los pasos intermedios el tobillo no baja del piso.
Duración: 162 cuadros @ 30fps = 5.40s (el rayo cubre "Amor, es tan corto el cariño": 38,4-42,5 s del tema).

Uso:
  blender --background --python scripts/blender/proyectarse.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/proyectarse.vrma [carpeta_renders]
"""
import os
import sys

import math

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloth_collision import ClothCollider, audit_clip_detailed, fix_interpolated_frames, measure_continuity, resolve_both_arms
import senalar as S
from senalar import apply_rest, pose_body, pose_arm, ALL_ANIMATED, BODY_HEAD

FPS = 30
FRAME_END = 162


def mirror(spec):
    """Mismo brazo del otro lado (x -> -x en posiciones y palma)."""
    out = dict(spec)
    for k in ("elbow", "wrist", "palm_dir", "hand_dir"):
        if k in out:
            x, y, z = out[k]
            out[k] = (-x, y, z)
    return out


# brazo derecho (x < 0); el izquierdo es el espejo
CHARGE = dict(follow=0.5, clav_lift=0.14, clav_fwd=0.0, elbow=(-0.175, -0.050, 1.085), wrist=(-0.120, -0.150, 0.985),
              palm_dir=(0.6, 0.6, 0.5), world_palm=True, finger_curl=1.15, thumb_curl=0.5, thumb_open=0.0)
BLAST = dict(follow=0.5, clav_lift=-0.02, clav_fwd=0.0, elbow=(-0.215, 0.000, 1.095), wrist=(-0.280, -0.060, 0.975),
             palm_dir=(0.35, 0.90, -0.25), world_palm=True, hand_dir=(-0.45, -0.25, -0.86),
             finger_curl=0.62, thumb_curl=0.35, thumb_open=0.1)  # manos crispadas, abiertas a medias


LEGS = ("J_Bip_L_UpperLeg", "J_Bip_R_UpperLeg", "J_Bip_L_LowerLeg", "J_Bip_R_LowerLeg", "J_Bip_L_Foot", "J_Bip_R_Foot",
        "J_Bip_L_ToeBase", "J_Bip_R_ToeBase")
HIPS = "J_Bip_C_Hips"
THIGH, SHIN, HIP_JOINT_Z, HIPS_Z = 0.353, 0.414, 0.868, 0.908


def kneel(A, th, ankle_z, foot=180.0):
    """A: canilla hacia atrás (0 parada, 90 apoyada, >90 pie en el aire); th: muslo adelante; ankle_z: altura del
    tobillo; foot: giro del pie en el mundo (0 apoyado de planta, 180 empeine al piso) o "tuck": punta apoyada
    (el pie se gira hasta que la base de los dedos toca el piso y los dedos quedan planos: triángulo rodilla-tobillo-punta)."""
    return dict(A=A, th=th, ankle_z=ankle_z, foot=foot)


TUCK_A = 98  # canilla apenas subiendo hacia atrás: tobillo a ~11 cm, el pie (13 cm a la base de los dedos) llega al piso
TUCK_ANKLE = 0.05 + SHIN * math.sin(math.radians(TUCK_A - 90))
KNEEL = kneel(TUCK_A, 10, TUCK_ANKLE, foot="tuck")


def rot_world_x(arm, pb, deg):
    """Gira el hueso `deg` grados alrededor del eje X del mundo, con centro en su cabeza (arrastra a los hijos)."""
    S.refresh()
    axis = (arm.matrix_world.inverted().to_3x3() @ Vector((1, 0, 0))).normalized()
    M = pb.matrix.copy()
    h = M.translation.copy()
    pb.matrix = Matrix.Translation(h) @ Matrix.Rotation(math.radians(deg), 4, axis) @ Matrix.Translation(-h) @ M
    S.refresh()


def pose_legs(arm, k):
    P = arm.pose.bones
    hip_joint = k["ankle_z"] + SHIN * math.cos(math.radians(k["A"])) + THIGH * math.cos(math.radians(k["th"]))
    S.refresh()
    M = P[HIPS].matrix.copy()
    M.translation += arm.matrix_world.inverted().to_3x3() @ Vector((0, 0, hip_joint - HIP_JOINT_Z))
    P[HIPS].matrix = M
    for side in ("L", "R"):
        rot_world_x(arm, P[f"J_Bip_{side}_UpperLeg"], -k["th"])           # rodilla adelante
        rot_world_x(arm, P[f"J_Bip_{side}_LowerLeg"], k["A"] + k["th"])   # canilla hacia atrás
        if k["foot"] == "tuck":
            tuck_foot(arm, side)
        else:
            rot_world_x(arm, P[f"J_Bip_{side}_Foot"], k["foot"] - k["A"])  # empeine al piso


def _wz(arm, pb, tail=False):
    S.refresh()
    return (arm.matrix_world @ (pb.tail if tail else pb.head)).z


def tuck_foot(arm, side, ball_z=0.038):  # 0.038 = altura de la base de los dedos parada (apoyada)
    """Gira el pie (punta abajo) hasta que la punta toque el piso, con los dedos doblados como mucho TOE_MAX."""
    P = arm.pose.bones
    foot, toe = P[f"J_Bip_{side}_Foot"], P[f"J_Bip_{side}_ToeBase"]
    q0 = foot.rotation_quaternion.copy()

    TOE_MAX = 30.0  # doblez máximo de los dedos: con zapatilla, más se ve quebrado (lo marcó el usuario)

    def contact_at(extra):
        """Pone el pie con `extra` grados y los dedos doblados hacia el piso (hasta TOE_MAX); devuelve el punto más bajo."""
        foot.rotation_quaternion = q0
        toe.rotation_quaternion = (1, 0, 0, 0)
        rot_world_x(arm, foot, extra)
        d = (arm.matrix_world @ toe.tail) - (arm.matrix_world @ toe.head)
        a = math.pi - math.atan2(d.z, d.y)  # lo que falta para que los dedos queden planos hacia adelante
        a = (a + math.pi) % (2 * math.pi) - math.pi
        rot_world_x(arm, toe, max(-TOE_MAX, min(TOE_MAX, math.degrees(a))))
        return min(_wz(arm, toe), _wz(arm, toe, tail=True))

    # barrido del giro extra (sobre el que trae de la canilla): entre los que apoyan (±5 mm), el de menor giro, así el
    # tobillo queda cerca de neutro
    best = min((max(0.0, abs(contact_at(a) - ball_z) - 0.005), abs(a), a) for a in range(-150, 151, 3))[2]
    lo, hi = best - 3.0, best + 3.0
    for _ in range(12):  # afina entre los vecinos
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if abs(contact_at(m1) - ball_z) < abs(contact_at(m2) - ball_z):
            hi = m2
        else:
            lo = m1
    if contact_at((lo + hi) / 2) > ball_z + 0.01:  # pies en el aire (cuadros de caída): dedos sin doblar
        toe.rotation_quaternion = (1, 0, 0, 0)
        S.refresh()


def blast_body(k=1.0, shake=0.0):
    """Pecho afuera, cabeza atrás. `shake` en [-1, 1] alterna un temblor chico de esfuerzo."""
    return dict(lean_left=0.012 * shake, pitch_fwd=-0.12 * k, yaw_left=0.015 * shake,
                head_tilt_left=0.03 * shake, head_pitch_fwd=-0.52 * k, head_yaw_left=0.02 * shake)


def build_specs():
    specs = [
        (0, dict(exact_rest=True)),
        # 7: carga: se encoge, puños, cabeza abajo y hombros arriba
        (4, dict(legs=kneel(25, 3, 0.10, foot=0), pitch_fwd=0.03, head_pitch_fwd=0.1, R=CHARGE, L=mirror(CHARGE))),
        (7, dict(legs=kneel(50, 6, 0.10, foot=15), lean_left=0.0, pitch_fwd=0.07, head_pitch_fwd=0.22, R=CHARGE, L=mirror(CHARGE))),
        # 11: aguanta la carga un toque más apretada
        (11, dict(legs=kneel(115, 9, 0.09 + SHIN * math.sin(math.radians(25)), foot="tuck"), pitch_fwd=0.085, head_pitch_fwd=0.26, R=dict(CHARGE, clav_lift=0.17), L=mirror(dict(CHARGE, clav_lift=0.17)))),
        # 15: ¡explota! se pasa un poco
        (15, dict(blast_body(1.12), legs=kneel(TUCK_A, 10, TUCK_ANKLE - 0.012, foot="tuck"), R=BLAST, L=mirror(BLAST))),
        (19, dict(blast_body(1.0), legs=KNEEL, R=BLAST, L=mirror(BLAST))),
    ]
    # sostén temblando (cada 6 cuadros alterna)
    for i, f in enumerate(range(25, 128, 6)):
        sh = 1.0 if i % 2 == 0 else -1.0
        specs.append((f, dict(blast_body(1.0, sh), legs=KNEEL, R=BLAST, L=mirror(BLAST))))
    specs += [
        # 106: se desinfla: cabeza cae, brazos sueltos
        (138, dict(legs=KNEEL, pitch_fwd=0.03, head_pitch_fwd=0.10,
                   R=dict(follow=0.5, elbow=(-0.205, 0.010, 1.075), wrist=(-0.215, -0.050, 0.885), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3),
                   L=mirror(dict(follow=0.5, elbow=(-0.205, 0.010, 1.075), wrist=(-0.215, -0.050, 0.885), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3)))),
        # 143-150: se levanta al revés de como cayó: levanta los pies atrás, apoya la planta y se para
        (143, dict(legs=kneel(115, 9, 0.09 + SHIN * math.sin(math.radians(25)), foot="tuck"), pitch_fwd=0.04, head_pitch_fwd=0.08,
                   R=dict(follow=0.5, elbow=(-0.205, 0.010, 1.075), wrist=(-0.215, -0.050, 0.885), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3),
                   L=mirror(dict(follow=0.5, elbow=(-0.205, 0.010, 1.075), wrist=(-0.215, -0.050, 0.885), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3)))),
        (147, dict(legs=kneel(62, 6, 0.10, foot=12), pitch_fwd=0.06, head_pitch_fwd=0.06,
                   R=dict(follow=0.5, elbow=(-0.200, 0.015, 1.070), wrist=(-0.205, -0.030, 0.870), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3),
                   L=mirror(dict(follow=0.5, elbow=(-0.200, 0.015, 1.070), wrist=(-0.205, -0.030, 0.870), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3)))),
        (151, dict(legs=kneel(40, 4, 0.10, foot=0), pitch_fwd=0.05, head_pitch_fwd=0.05,
                   R=dict(follow=0.5, elbow=(-0.200, 0.015, 1.070), wrist=(-0.205, -0.030, 0.870), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3),
                   L=mirror(dict(follow=0.5, elbow=(-0.200, 0.015, 1.070), wrist=(-0.205, -0.030, 0.870), palm_dir=(0.9, 0.3, 0.0), finger_curl=0.3)))),
        (FRAME_END, dict(exact_rest=True)),
    ]
    return specs


def insert_all_keys(arm, collider):
    apply_rest(arm)
    P = arm.pose.bones
    rest_uchest = P["J_Bip_C_UpperChest"].matrix.copy()
    rest_hips = P[HIPS].matrix.translation.copy()
    animated = ALL_ANIMATED + LEGS + (HIPS,)
    per_bone = {b: [] for b in animated}
    hips_loc = []
    for frame, spec in build_specs():
        apply_rest(arm)
        for b in LEGS + (HIPS,):
            P[b].rotation_quaternion = (1, 0, 0, 0)
            P[b].location = (0, 0, 0)
        if not spec.get("exact_rest"):
            if spec.get("legs"):
                pose_legs(arm, spec["legs"])
            pose_body(arm, **{k: spec.get(k, 0.0) for k in ("lean_left", "pitch_fwd", "yaw_left", "head_tilt_left", "head_pitch_fwd", "head_yaw_left")})
            delta = P["J_Bip_C_UpperChest"].matrix.copy() @ rest_uchest.inverted()
            # pose_arm sigue al pecho solo en parte (follow): la bajada de la cadera (arrodillarse) se aplica entera,
            # moviendo los objetivos con T y dejando que `follow` reparta solo el giro del pecho
            T = Matrix.Translation(P[HIPS].matrix.translation - rest_hips)
            delta = T @ (T.inverted() @ delta) @ T.inverted()
            shift = T.translation
            moved = {s: {k: (tuple(Vector(v) + shift) if k in ("elbow", "wrist") else v) for k, v in spec[s].items()} for s in ("R", "L")}
            base = collider.capture_arm_quats(("R", "L"))
            jobs = [dict(side=s, delta=delta, spec=moved[s], margin=0.0025, allow_uncurl=False, init_quats=base[s], solver_stride=2)
                    for s in ("R", "L")]
            resolve_both_arms(collider, arm, pose_arm, jobs, passes=2)
        rw, lw, hd = (S.world_pos(arm, P[n]) for n in ("J_Bip_R_Hand", "J_Bip_L_Hand", "J_Bip_C_Head"))
        kn = arm.matrix_world @ P["J_Bip_L_LowerLeg"].head
        an = arm.matrix_world @ P["J_Bip_L_Foot"].head
        toe = arm.matrix_world @ P["J_Bip_L_ToeBase"].tail
        ball = arm.matrix_world @ P["J_Bip_L_ToeBase"].head
        tq = P["J_Bip_L_ToeBase"].rotation_quaternion
        print(f"[PROY f={frame:3d}] dedos_doblez={math.degrees(2 * math.acos(min(1.0, abs(tq.w)))):.0f}° base_dedos_z={ball.z:.3f} R=({rw.x:+.3f},{rw.y:+.3f},{rw.z:+.3f}) head=({hd.x:+.3f},{hd.y:+.3f},{hd.z:+.3f}) rodilla_z={kn.z:.3f} tobillo_z={an.z:.3f} punta_z={toe.z:.3f}", flush=True)
        hips_loc.append((frame, P[HIPS].location.copy()))
        for b in animated:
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
    for f, loc in hips_loc:
        P[HIPS].location = loc
        P[HIPS].keyframe_insert("location", frame=f)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/proyectarse.vrma"
    render_dir = argv[2] if len(argv) > 2 else None

    S.clear_scene()
    bpy.ops.import_scene.vrm(filepath=vrm_in)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bpy.context.view_layer.objects.active = arm
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 0, FRAME_END

    collider = ClothCollider(arm)
    P_ = arm.pose.bones
    bpy.ops.object.mode_set(mode="POSE")
    insert_all_keys(arm, collider)
    fixed = fix_interpolated_frames(collider, arm, range(1, FRAME_END), margin=0.0020, uncurl_sides=())
    print(f"[CLOTH_FIX] {fixed}", flush=True)
    aud = audit_clip_detailed(collider, arm, range(0, FRAME_END + 1), margin=0.0, stride=1)
    for fr, side, items in aud["penetration_report"]:
        print(f"[PEN f={fr:03d} {side}]", ", ".join(f"{k}={v*1000:.1f}mm" for v, k in items), flush=True)
    floor = []
    for fr in range(0, FRAME_END + 1):
        scene.frame_set(fr)
        S.refresh()
        z = min((arm.matrix_world @ P_[n].tail).z for n in ("J_Bip_L_ToeBase", "J_Bip_R_ToeBase", "J_Bip_L_LowerLeg", "J_Bip_R_LowerLeg"))
        z = min(z, *((arm.matrix_world @ P_[n].head).z for n in ("J_Bip_L_LowerLeg", "J_Bip_R_LowerLeg", "J_Bip_L_Foot", "J_Bip_R_Foot")))
        if z < 0.0:
            floor.append((fr, round(z * 1000)))
    print("[PISO] debajo del piso (cuadro, mm):", floor or "nada", flush=True)
    cont = measure_continuity(arm, range(0, FRAME_END + 1))
    print("[CONT]", sorted(((round(v["max_mm"], 1), k, v["at_frame"]) for k, v in cont.items()), reverse=True)[:4], flush=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cams = S.setup_render(scene)
        os.makedirs(render_dir, exist_ok=True)
        for f in (0, 7, 11, 15, 37, 143, 147, 151):
            scene.frame_set(f)
            S.refresh()
            for v in ("frente", "perfil", "arriba"):
                scene.camera = cams[v]
                scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{v}.png")
                bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
