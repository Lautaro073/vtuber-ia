"""Animación de suspirar con actitud para NYRA en Blender -> suspirar.vrma.

Referencia de mecánica de suspiro anime (75 cuadros @ 30fps = 2.50s):
  - f=0: reposo exacto.
  - f=14 (inhalación / anticipación): pecho se yergue apenas, clavículas suben limpias
    (clav_fwd=0 para no pinzar los hombros del buzo), cabeza se levanta levemente.
  - f=32..52 (exhalación / caída pesada con sostén vivo): pecho/columna caen adelante-abajo,
    hombros bajan pesados, brazos y manos cuelgan relajados algo adelantados, cabeza baja y
    se ladea con ligero desvío (con seguimiento de 1-2 cuadros de retraso).
  - f=64: recuperación suave antes de volver a reposo exacto en f=75.

Uso:
  blender --background --python scripts/blender/suspirar.py -- \
    public/avatar3d/NYRA.vrm public/avatar3d/suspirar.vrma [carpeta_renders]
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
    """Limpia los objetos iniciales sin resetear addons habilitados."""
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


def pose_fingers(arm, side, curl, thumb_curl=0.18, thumb_open=-0.04, splay=0.0):
    """Una bisagra por dedo comprobando el signo una sola vez en b1."""
    P = arm.pose.bones
    n_world = palm_normal(arm, side)
    n_arm = (arm.matrix_world.inverted().to_3x3() @ n_world).normalized()
    cascade = {"Index": 0.72, "Middle": 0.90, "Ring": 1.08, "Little": 1.24}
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
            for pb, ck in ((b2, c * 0.90), (b3, c * 0.65)):
                if abs(ck) > 1e-5:
                    rotate_about(arm, pb, Quaternion(hinge, sign * ck), pb.head.copy())

    th1, th2, th3 = (P[f"J_Bip_{side}_Thumb{j}"] for j in (1, 2, 3))
    idx2_pos = world_pos(arm, P[f"J_Bip_{side}_Index2"])
    inv3 = arm.matrix_world.inverted().to_3x3()
    toward = (inv3 @ (idx2_pos - world_pos(arm, th1))).normalized()
    d = (th1.tail - th1.head).normalized()
    blend_t = max(0.0, min(0.75, 0.44 - thumb_open))
    rotate_about(arm, th1, d.rotation_difference(d.lerp(toward, blend_t).normalized()), th1.head.copy())
    bend_signed(arm, th1, thumb_curl * 0.25, n_world, probe=th3)
    for pb, ck in ((th2, thumb_curl * 0.45), (th3, thumb_curl * 0.40)):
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

    for pb, w in ((spine, 0.28), (chest, 0.36), (uchest, 0.36)):
        bend_signed(arm, pb, lean_left * w, LEFT, probe=neck)
        bend_signed(arm, pb, pitch_fwd * w, FWD, probe=neck)
        if abs(yaw_left) > 1e-5:
            before = world_pos(arm, P["J_Bip_R_UpperArm"])
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), yaw_left * w), pb.head.copy())
            want = FWD if yaw_left > 0 else -FWD
            if (world_pos(arm, P["J_Bip_R_UpperArm"]) - before).dot(want) < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * yaw_left * w), pb.head.copy())

    net_tilt = head_tilt_left - lean_left * 0.40
    for pb, w in ((neck, 0.38), (head, 0.62)):
        bend_signed(arm, pb, net_tilt * w, LEFT)
        bend_signed(arm, pb, head_pitch_fwd * w, FWD)
        if abs(head_yaw_left) > 1e-5:
            rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), head_yaw_left * w), pb.head.copy())
            eye_dir = (arm.matrix_world.to_3x3() @ head.matrix.to_3x3() @ Vector((0.0, 0.0, 1.0)))
            if eye_dir.dot(LEFT) * head_yaw_left < 0:
                rotate_about(arm, pb, Quaternion(Vector((0.0, 1.0, 0.0)), -2.0 * head_yaw_left * w), pb.head.copy())


def pose_arm(arm, side, chest_delta, spec):
    P = arm.pose.bones
    sh = P[f"J_Bip_{side}_Shoulder"]
    up = P[f"J_Bip_{side}_UpperArm"]
    low = P[f"J_Bip_{side}_LowerArm"]
    hand = P[f"J_Bip_{side}_Hand"]

    bend_signed(arm, sh, spec.get("clav_lift", 0.0), UP, probe=up)
    bend_signed(arm, sh, spec.get("clav_fwd", 0.0), FWD, probe=up)

    follow = spec.get("chest_follow", 0.35)
    elb_v = Vector(spec["elbow"])
    elb_t = elb_v.lerp(chest_delta @ elb_v, follow)
    aim_bone(arm, up, elb_t)

    low_dir = Vector(spec["forearm_dir"]).normalized()
    low_rot = (chest_delta.to_3x3() @ low_dir).normalized()
    fdir = low_dir.lerp(low_rot, follow * 0.6).normalized()
    aim_bone(arm, low, world_pos(arm, low) + fdir * 0.215)

    palm_toward(arm, side, Vector(spec["palm_dir"]).normalized())
    aim_bone(arm, hand, world_pos(arm, hand) + fdir * 0.13)
    wrist_cup = spec.get("wrist_cup", 0.0)
    if abs(wrist_cup) > 1e-5:
        bend_signed(arm, hand, wrist_cup, palm_normal(arm, side))

    pose_fingers(
        arm, side,
        curl=spec.get("finger_curl", 0.24),
        thumb_curl=spec.get("thumb_curl", 0.16),
        thumb_open=spec.get("thumb_open", -0.04),
        splay=spec.get("finger_splay", 0.0),
    )


def make_arm(side, phase):
    sx = -1.0 if side == "R" else 1.0
    if phase == "inhale":
        return dict(
            clav_lift=0.22, clav_fwd=0.0,
            elbow=(sx * 0.215, 0.015, 1.105),
            forearm_dir=(sx * 0.16, -0.14, -0.976),
            palm_dir=(-sx * 0.92, -0.35, 0.12),
            wrist_cup=-0.04, finger_curl=0.20, thumb_curl=0.14, thumb_open=-0.02, finger_splay=0.03,
        )
    if phase == "exhale":
        return dict(
            clav_lift=-0.16, clav_fwd=0.0,
            elbow=(sx * 0.188, -0.018, 1.028),
            forearm_dir=(sx * 0.06, -0.26, -0.964),
            palm_dir=(-sx * 0.88, -0.42, 0.20),
            wrist_cup=0.08, finger_curl=0.16, thumb_curl=0.13, thumb_open=-0.01, finger_splay=0.02,
        )
    if phase == "settle":
        return dict(
            clav_lift=-0.14, clav_fwd=0.0,
            elbow=(sx * 0.188, -0.014, 1.032),
            forearm_dir=(sx * 0.08, -0.22, -0.972),
            palm_dir=(-sx * 0.90, -0.38, 0.16),
            wrist_cup=0.06, finger_curl=0.18, thumb_curl=0.14, thumb_open=-0.02, finger_splay=0.01,
        )
    return dict(
        clav_lift=0.015, clav_fwd=0.0,
        elbow=(sx * 0.188, 0.010, 1.062),
        forearm_dir=(sx * 0.13, -0.10, -0.986),
        palm_dir=(-sx * 0.95, -0.26, 0.05),
        wrist_cup=0.0, finger_curl=0.25, thumb_curl=0.16, thumb_open=-0.05, finger_splay=0.0,
    )


def build_specs():
    return [
        (0, dict(exact_rest=True)),
        # 14: inhalación visible (pecho y hombros suben, cabeza levanta)
        (14, dict(
            lean_left=-0.022, pitch_fwd=-0.082, yaw_left=0.018,
            head_tilt_left=-0.045, head_pitch_fwd=-0.075, head_yaw_left=0.028,
            R=make_arm("R", "inhale"),
            L=make_arm("L", "inhale"),
        )),
        # 32: pico de exhalación / suspiro pesado
        (32, dict(
            lean_left=0.055, pitch_fwd=0.145, yaw_left=-0.042,
            head_tilt_left=0.165, head_pitch_fwd=0.185, head_yaw_left=-0.105,
            R=make_arm("R", "exhale"),
            L=make_arm("L", "exhale"),
        )),
        # 48: sostén vivo con leve asentamiento
        (48, dict(
            lean_left=0.048, pitch_fwd=0.130, yaw_left=-0.036,
            head_tilt_left=0.150, head_pitch_fwd=0.168, head_yaw_left=-0.095,
            R=make_arm("R", "settle"),
            L=make_arm("L", "settle"),
        )),
        # 64: recuperación con leve rebote
        (64, dict(
            lean_left=-0.012, pitch_fwd=-0.016, yaw_left=0.010,
            head_tilt_left=-0.018, head_pitch_fwd=-0.018, head_yaw_left=0.012,
            R=make_arm("R", "recover"),
            L=make_arm("L", "recover"),
        )),
        (75, dict(exact_rest=True)),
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
    lag = 0
    if bone_name in BODY_CHEST or bone_name in WRISTS or bone_name in FINGERS_BASE:
        lag = 1
    elif bone_name in BODY_HEAD or bone_name in FINGERS_TIPS:
        lag = 2
    return min(FRAME_END - 1, frame + lag)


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
            jobs = []
            for side in ("L", "R"):
                if side in spec:
                    jobs.append(dict(
                        side=side, delta=chest_delta, spec=spec[side],
                        margin=0.0025, allow_uncurl=True, init_quats=clean_rest[side], solver_stride=2,
                    ))
            if jobs:
                resolve_both_arms(collider, arm, pose_arm, jobs, passes=2)

        for bname in ALL_ANIMATED:
            q = arm.pose.bones[bname].rotation_quaternion.copy()
            per_bone_keys[bname].append((lag_for_bone(bname, frame), q))

        P = arm.pose.bones
        hd = world_pos(arm, P["J_Bip_C_Head"])
        rsh = world_pos(arm, P["J_Bip_R_UpperArm"])
        lsh = world_pos(arm, P["J_Bip_L_UpperArm"])
        rw = world_pos(arm, P["J_Bip_R_Hand"])
        lw = world_pos(arm, P["J_Bip_L_Hand"])
        print(
            f"[POSE f={frame:2d}] Head=({hd.x:+.3f},{hd.y:+.3f},{hd.z:+.3f}) "
            f"R_ShZ={rsh.z:.3f} L_ShZ={lsh.z:.3f} "
            f"R_Wri=({rw.x:+.3f},{rw.y:+.3f},{rw.z:+.3f}) L_Wri=({lw.x:+.3f},{lw.y:+.3f},{lw.z:+.3f})"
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
        "frente": make_cam("CamFrente", (0.0, -2.5, 1.22), (0.0, 0.0, 1.22), 1.02),
        "perfil": make_cam("CamPerfil", (-2.5, 0.0, 1.22), (0.0, 0.0, 1.22), 1.02),
        "arriba": make_cam("CamArriba", (0.0, -0.08, 2.8), (0.0, -0.08, 1.22), 0.96, top=True),
    }


def render_grid_frames(scene, cams, render_dir, frames_to_render):
    os.makedirs(render_dir, exist_ok=True)
    for f in frames_to_render:
        scene.frame_set(f)
        refresh()
        for vname in ("frente", "perfil", "arriba"):
            scene.camera = cams[vname]
            scene.render.filepath = os.path.join(render_dir, f"{f:03d}_{vname}.png")
            bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    vrm_in = argv[0] if len(argv) > 0 else "public/avatar3d/NYRA.vrm"
    vrma_out = argv[1] if len(argv) > 1 else "public/avatar3d/suspirar.vrma"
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
    max_mm = max((v["max_mm"] for v in cont.values()), default=0.0)
    print(f"[SUSPIRAR_AUDIT] pen_entries={len(pen)} max_step_mm={max_mm:.2f} sample={pen[:2]}")
    bpy.ops.object.mode_set(mode="OBJECT")

    os.makedirs(os.path.dirname(os.path.abspath(vrma_out)), exist_ok=True)
    bpy.ops.export_scene.vrma(filepath=vrma_out, armature_object_name=arm.name)
    print(f"Exportado VRMA: {vrma_out} ({FRAME_END} cuadros @ {FPS} fps = {FRAME_END / FPS:.2f}s)")

    if render_dir:
        cams = setup_render(scene)
        render_grid_frames(scene, cams, render_dir, [0, 14, 32, 48, 64, 75])


if __name__ == "__main__":
    main()
