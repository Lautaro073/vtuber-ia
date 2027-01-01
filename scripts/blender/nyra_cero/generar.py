"""Genera el .vrm de NYRA modelada desde cero (sin VRoid ni NYRA.vrm).

blender.exe --background --python scripts/blender/nyra_cero/generar.py -- salida.vrm [tamaño del atlas del pelo] [rapido | boceto] [sin_pelo] [sin_ropa]
"""
import json
import os
import struct
import sys
import time
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boca3d  # noqa: E402
import cara  # noqa: E402
import expresiones  # noqa: E402
import pintar  # noqa: E402

ARGS = sys.argv[sys.argv.index('--') + 1:]
SALIDA = os.path.abspath(ARGS[0])
T0 = time.time()

# Esqueleto humanoide: mismas posiciones de articulaciones que el rig actual, para que los .vrma calcen (solo medidas)
H = {
    'hips': (None, (0, -0.0036, 0.9081), (0, -0.0103, 0.9609)), 'spine': ('hips', (0, -0.0161, 0.9601), (0, -0.033, 1.071)),
    'chest': ('spine', (0, -0.0191, 1.0732), (0, -0.0059, 1.181)), 'upper_chest': ('chest', (0, -0.0045, 1.1808), (0, 0.0411, 1.3105)),
    'neck': ('upper_chest', (0, 0.0339, 1.3131), (0, 0.0251, 1.3863)), 'head': ('neck', (0, 0.0247, 1.3863), (0, 0.024, 1.4507)),
    'left_eye': ('head', (0.0166, 0.003, 1.4508), (0.0285, -0.0269, 1.4508)),
    'left_upper_leg': ('hips', (0.0772, 0.0001, 0.8683), (0.0772, 0.0075, 0.5154)), 'left_lower_leg': ('left_upper_leg', (0.0772, 0.0075, 0.5154), (0.0772, 0.0351, 0.1008)),
    'left_foot': ('left_lower_leg', (0.0772, 0.0324, 0.1007), (0.0772, -0.0786, 0.1)), 'left_toes': ('left_foot', (0.0772, -0.0783, 0.0376), (0.0772, -0.1338, 0.0371)),
    'left_shoulder': ('upper_chest', (0.0224, 0.0255, 1.2865), (0.1086, 0.0255, 1.2742)), 'left_upper_arm': ('left_shoulder', (0.1086, 0.0255, 1.2742), (0.3284, 0.0255, 1.2742)),
    'left_lower_arm': ('left_upper_arm', (0.3284, 0.0255, 1.2742), (0.5431, 0.0255, 1.2742)), 'left_hand': ('left_lower_arm', (0.5431, 0.0255, 1.2742), (0.5955, 0.0255, 1.2742)),
}
VROID = {'hips': 'C_Hips', 'spine': 'C_Spine', 'chest': 'C_Chest', 'upper_chest': 'C_UpperChest', 'neck': 'C_Neck', 'head': 'C_Head', 'eye': 'FaceEye', 'upper_leg': 'UpperLeg',
         'lower_leg': 'LowerLeg', 'foot': 'Foot', 'toes': 'ToeBase', 'shoulder': 'Shoulder', 'upper_arm': 'UpperArm', 'lower_arm': 'LowerArm', 'hand': 'Hand'}
# Dedos: las tres articulaciones y la punta
DEDOS = {'thumb': ((.5466, .0095, 1.2642), (.5820, -.0208, 1.2622), (.6046, -.0384, 1.2612), (.6151, -.0481, 1.2604)), 'index': ((.6086, .0058, 1.2816), (.6418, .0064, 1.2816), (.6623, .0072, 1.2810), (.6725, .0076, 1.2807)),
         'middle': ((.6095, .0234, 1.2816), (.6465, .0234, 1.2816), (.6694, .0234, 1.2816), (.6808, .0234, 1.2816)), 'ring': ((.6087, .0390, 1.2816), (.6431, .0390, 1.2816), (.6629, .0390, 1.2816), (.6728, .0393, 1.2815)),
         'little': ((.6042, .0546, 1.2816), (.6356, .0546, 1.2816), (.6538, .0546, 1.2816), (.6628, .0545, 1.2818))}
for d, j in DEDOS.items():
    for k, parte in enumerate(('metacarpal', 'proximal', 'distal') if d == 'thumb' else ('proximal', 'intermediate', 'distal')):
        H[f'left_{d}_{parte}'] = ('left_hand' if k == 0 else ant, j[k], j[k + 1])
        ant = f'left_{d}_{parte}'
        VROID[f'{d}_{parte}'] = f'{d.capitalize()}{k + 1}'


def nombre(h):
    """Nombre de hueso que ya usan el visor y los scripts de gestos (J_Bip_…)."""
    if h.endswith('_medio'):  # gira la mitad que el hueso que acompaña
        return nombre(h[:-6]).replace('J_Bip_', 'J_Med_')
    if h.endswith('_giro'):  # copia solo cuánto gira sobre su eje el hueso que acompaña
        return nombre(h[:-5]).replace('J_Bip_', 'J_Rol_')
    if h.endswith('_rumbo'):  # apunta como el hueso que acompaña, pero no gira sobre su eje
        return nombre(h[:-6]).replace('J_Bip_', 'J_Dir_')
    lado, resto = (h[0].upper(), h.split('_', 1)[1]) if h.startswith(('left_', 'right_')) else ('', h)
    return f'J_Adj_{lado}_FaceEye' if resto == 'eye' else f'J_Bip_{lado}_{VROID[resto]}' if lado else f'J_Bip_{VROID[resto]}'


MEDIOS = [f'left_{b}_medio' for b in ('upper_arm', 'lower_arm', 'hand', 'upper_leg', 'lower_leg')]
GIROS = ['left_hand_giro', 'right_hand_giro']
RUMBOS = ['left_upper_arm_rumbo', 'right_upper_arm_rumbo']
HUESOS = {*(q for k in [*H, *MEDIOS] for q in (k, k.replace('left_', 'right_'))), *GIROS, *RUMBOS}


def esqueleto():
    huesos = dict(H)
    for k, (p, a, b) in H.items():
        if k.startswith('left_'):
            huesos[k.replace('left_', 'right_')] = (p.replace('left_', 'right_'), (-a[0], *a[1:]), (-b[0], *b[1:]))
    arm = bpy.data.objects.new('NYRA', bpy.data.armatures.new('NYRA'))
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    raiz = arm.data.edit_bones.new('Root')
    raiz.head, raiz.tail = (0, 0, 0), (0, 0, 0.1)
    for k, (p, a, b) in huesos.items():
        e = arm.data.edit_bones.new(nombre(k))
        e.head, e.tail, e.parent = a, b, arm.data.edit_bones[nombre(p)] if p else raiz
    medios = [q for k in MEDIOS for q in (k, k.replace('left_', 'right_'))]
    for k in medios + GIROS + RUMBOS:
        o, e = arm.data.edit_bones[nombre(k.rsplit('_', 1)[0])], arm.data.edit_bones.new(nombre(k))
        e.head, e.tail, e.roll, e.parent = o.head, o.tail, o.roll, o.parent
    bpy.ops.object.mode_set(mode='OBJECT')
    for k in medios:
        c = arm.pose.bones[nombre(k)].constraints.new('COPY_ROTATION')
        c.target, c.subtarget, c.mix_mode, c.owner_space, c.target_space, c.influence = arm, nombre(k[:-6] + '_rumbo' * k.endswith('upper_arm_medio')), 'ADD', 'LOCAL', 'LOCAL', .5
    for k in GIROS:  # el hueso apunta a lo largo del brazo: su eje Y es el del giro
        c = arm.pose.bones[nombre(k)].constraints.new('COPY_ROTATION')
        c.target, c.subtarget, c.use_x, c.use_z, c.mix_mode, c.owner_space, c.target_space = arm, nombre(k[:-5]), False, False, 'ADD', 'LOCAL', 'LOCAL'
    for k in RUMBOS:
        c = arm.pose.bones[nombre(k)].constraints.new('DAMPED_TRACK')
        c.target, c.subtarget, c.track_axis = arm, nombre(k.replace('upper_arm_rumbo', 'lower_arm')), 'TRACK_Y'
    ext = arm.data.vrm_addon_extension
    ext.spec_version = '1.0'
    m = ext.vrm1.meta
    m.vrm_name, m.version = 'NYRA desde cero', '0.1'
    m.authors.add().value = 'NYRA'
    for k in huesos:
        getattr(ext.vrm1.humanoid.human_bones, k).node.bone_name = nombre(k)
    ext.vrm1.humanoid.pose = 'restPositionPose'  # si no, el complemento endereza piernas, muñecas y pulgares por su cuenta
    la = ext.vrm1.look_at
    la.type, la.offset_from_head_bone = 'bone', (0, 0.0627, 0)
    # a 14° ya llega al tope: con los 90° de siempre un vistazo de 6° movía la pupila medio milímetro; así son 4
    for r, esc in ((la.range_map_horizontal_inner, 7), (la.range_map_horizontal_outer, 7), (la.range_map_vertical_down, 6), (la.range_map_vertical_up, 6.5)):
        r.input_max_value, r.output_scale = 14, esc
    return arm


def _crear_huesos_sec(arm, cads, padre_=None):
    """Agrega al esqueleto los huesos de cadenas secundarias (pelo y ropa)."""
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    for c in cads.values():
        padre = arm.data.edit_bones[c.get('padre') or nombre(padre_)]
        J = c['juntas']
        for k, h in enumerate(c['nombre']):
            e = arm.data.edit_bones.new(h)
            e.head = J[k]
            e.tail = J[k + 1] if k + 1 < len(J) else J[k] + (J[k] - J[k - 1]) * .3
            e.parent, padre = padre, e
    bpy.ops.object.mode_set(mode='OBJECT')


def _hueso_real(h):
    return nombre(h) if h in HUESOS or h in H else h


def _clave_hueso(bn):
    if bn in HUESOS or bn in H:
        return bn
    return _REV_NOMBRE.get(bn)


def _seg_dist(pts, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    l2 = float(ab @ ab)
    if l2 < 1e-12:
        return np.linalg.norm(pts - a, axis=-1)
    t = np.clip(((pts - a) @ ab) / l2, 0.0, 1.0)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=-1)


def _a_reposo(pt, clave_hueso):
    import tela
    R, t = tela.BRAZOS.get(clave_hueso, (np.eye(3), np.zeros(3)))
    return np.asarray(pt, float) @ R.T + t


def _norm_forma(forma):
    """Normaliza una forma de colisión a ('sphere', h, c, r) | ('capsule', h, a, b, r) | ('capsule_inside', h, a, b, r)."""
    if len(forma) == 3:
        return ('sphere', forma[0], forma[1], float(forma[2]))
    return (*forma[:-1], float(forma[-1]))


def _grupo_colision(sb, arm, nom, formas):
    grupo = sb.add_collider_group()
    grupo.vrm_name = nom
    for raw in formas:
        f = _norm_forma(raw)
        tipo, h = f[0], f[1]
        bn = _hueso_real(h)
        inv = arm.data.bones[bn].matrix_local.inverted()
        col = sb.add_collider(bpy.context, arm)
        col.node.bone_name = bn
        if tipo == 'sphere':
            col.shape_type = 'Sphere'
            col.shape.sphere.radius = f[3]
            col.shape.sphere.offset = inv @ Vector(f[2])
        elif tipo == 'capsule':
            col.shape_type = 'Capsule'
            col.shape.capsule.radius = f[4]
            col.shape.capsule.offset = inv @ Vector(f[2])
            col.shape.capsule.tail = inv @ Vector(f[3])
        elif tipo == 'capsule_inside':
            col.shape_type = 'Sphere'
            col.shape.sphere.radius = 0.0
            col.shape.sphere.offset = (0.0, 0.0, 0.0)
            ec = col.extensions.vrmc_spring_bone_extended_collider
            ec.enabled = True
            ec.automatic_fallback_generation = False
            ec.shape_type = 'extendedCapsule'
            ec.shape.capsule.offset = inv @ Vector(f[2])
            ec.shape.capsule.tail = inv @ Vector(f[3])
            ec.shape.capsule.radius = f[4]
            ec.shape.capsule.inside = True
        else:
            raise ValueError(f'Tipo de colisionador desconocido: {tipo}')
        grupo.add_collider().collider_uuid = col.uuid
    return grupo.uuid


def _agregar_springs(sb, cads, radio, prefijo, mapa_grupos, uuids_grupos):
    for g, c in cads.items():
        s = sb.add_spring()
        s.vrm_name = prefijo + g
        for gnom in mapa_grupos(g, c):
            if gnom in uuids_grupos:
                s.add_collider_group().collider_group_uuid = uuids_grupos[gnom]
        hr = float(c.get('radio', radio))
        for k, h in enumerate(c['nombre']):
            j = s.add_joint()
            j.node.bone_name = h
            j.stiffness, j.drag_force = c['rigidez'][min(k, len(c['rigidez']) - 1)], c['freno']
            j.gravity_power, j.gravity_dir, j.hit_radius = c.get('gravedad', .02), (0, 0, -1), hr


def _validar_colisiones(nombre_grupos, entradas):
    """Valida todas las parejas (cadena, grupo) en pose T y pose REST. Recorta apenas si algún radio roza."""
    recortados = {}
    for gnom, formas in nombre_grupos.items():
        ajustadas = []
        for fi, raw in enumerate(formas):
            f = _norm_forma(raw)
            tipo, h = f[0], f[1]
            r = f[-1]
            h_key = _clave_hueso(h)
            for cnom, c, hit_r, padre_bn, g_list in entradas:
                if gnom not in g_list:
                    continue
                pk = _clave_hueso(padre_bn)
                jt = np.asarray(c['juntas'][1:], float)
                jr = np.array([_a_reposo(p, pk) for p in jt])
                if tipo == 'sphere':
                    c_t, c_r = np.asarray(f[2], float), _a_reposo(f[2], h_key)
                    d_min = min(float(np.linalg.norm(jt - c_t, axis=-1).min()), float(np.linalg.norm(jr - c_r, axis=-1).min()))
                    margen = d_min - r - hit_r
                    if margen <= 0.001:
                        r_nuevo = d_min - hit_r - 0.002
                        assert r_nuevo >= 0.010, f'{gnom}[{fi}] vs {cnom}: espacio insuficiente ({margen * 1000:.1f} mm, r->{r_nuevo * 1000:.1f} mm)'
                        recortados[f'{gnom}[{fi}]'] = (r, r_nuevo, cnom)
                        r = r_nuevo
                elif tipo == 'capsule':
                    a_t, b_t = f[2], f[3]
                    a_r, b_r = _a_reposo(a_t, h_key), _a_reposo(b_t, h_key)
                    d_min = min(float(_seg_dist(jt, a_t, b_t).min()), float(_seg_dist(jr, a_r, b_r).min()))
                    margen = d_min - r - hit_r
                    if margen <= 0.001:
                        r_nuevo = d_min - hit_r - 0.002
                        assert r_nuevo >= 0.010, f'{gnom}[{fi}] vs {cnom}: espacio insuficiente ({margen * 1000:.1f} mm, r->{r_nuevo * 1000:.1f} mm)'
                        recortados[f'{gnom}[{fi}]'] = (r, r_nuevo, cnom)
                        r = r_nuevo
                elif tipo == 'capsule_inside':
                    a_t, b_t = f[2], f[3]
                    a_r, b_r = _a_reposo(a_t, h_key), _a_reposo(b_t, h_key)
                    d_max = max(float(_seg_dist(jt, a_t, b_t).max()), float(_seg_dist(jr, a_r, b_r).max()))
                    assert d_max + hit_r < r - 0.002, f'{gnom}[{fi}] vs {cnom}: junta fuera de capsule_inside ({(d_max + hit_r) * 1000:.1f} >= {(r - 0.002) * 1000:.1f} mm)'
            ajustadas.append((*f[:-1], r))
        nombre_grupos[gnom] = ajustadas
    if recortados:
        print('[nyra] radios recortados:', {k: f'{a * 1000:.1f}->{b * 1000:.1f}mm ({c})' for k, (a, b, c) in recortados.items()})


_REV_NOMBRE = {nombre(k): k for k in HUESOS}


def imagen(nom, rgb):
    """rgb float sRGB (alto, ancho, 3 o 4 con opacidad), fila 0 abajo → imagen empaquetada."""
    h, w, c = rgb.shape
    im = bpy.data.images.new(nom, w, h, alpha=c == 4)
    im.alpha_mode = 'CHANNEL_PACKED'  # que no multiplique el color por la opacidad
    px = np.ones((h, w, 4), np.float32)
    px[..., :c] = np.clip(rgb, 0, 1)
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


def lin(c):
    c = np.array(c, float) / 255
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def material(nom, img=None, color=(255, 255, 255), sombra=(255, 255, 255), corr=0.0, toony=0.95, img_sombra=None, contorno=0.0, col_contorno=(48, 26, 44), mascara=None, dos_caras=False, trasluce=False):
    mat = bpy.data.materials.new(nom)
    mt = mat.vrm_addon_extension.mtoon1
    mt.enabled = True
    t = mt.extensions.vrmc_materials_mtoon
    mt.pbr_metallic_roughness.base_color_factor = (*lin(color), 1)
    t.shade_color_factor = lin(sombra)
    if img:
        mt.pbr_metallic_roughness.base_color_texture.index.source = img
        t.shade_multiply_texture.index.source = img_sombra or img
    t.shading_shift_factor, t.shading_toony_factor, t.gi_equalization_factor = corr, toony, 0.9
    mt.double_sided = dos_caras
    if trasluce:
        mt.alpha_mode, t.transparent_with_z_write = 'BLEND', True
    if contorno:
        t.outline_width_mode, t.outline_width_factor = 'worldCoordinates', contorno
        t.outline_color_factor, t.outline_lighting_mix_factor = lin(col_contorno), 0
        if mascara:
            t.outline_width_multiply_texture.index.source = mascara
    return mat


FORMAS = {}  # forma de cara → objetos que la tienen


def objeto(nom, V, F, uv, mat, arm, pesos, normales=None, formas=None):
    """pesos: nombre de hueso, o dict hueso → array por vértice. formas: nombre → los mismos vértices en otro lugar."""
    me = bpy.data.meshes.new(nom)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(dict.fromkeys(int(i) for i in f)) for f in F])  # los abanicos de las tapas repiten el centro
    if uv is not None:
        idx = np.empty(len(me.loops), int)
        me.loops.foreach_get('vertex_index', idx)
        me.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.asarray(uv, np.float32)[idx].ravel())
    me.materials.append(mat)
    me.shade_smooth()
    if normales is not None:
        me.normals_split_custom_set_from_vertices([tuple(map(float, n)) for n in normales])
    ob = bpy.data.objects.new(nom, me)
    bpy.context.scene.collection.objects.link(ob)
    if isinstance(pesos, str):
        pesos = {pesos: np.ones(len(V))}
    for h, w in pesos.items():
        g = ob.vertex_groups.new(name=h)
        for val in np.unique(np.round(w, 3)):
            if val > 0:
                g.add(np.nonzero(np.round(w, 3) == val)[0].tolist(), float(val), 'REPLACE')
    for k, P in {'Basis': V, **(formas or {})}.items() if formas else ():
        q = ob.shape_key_add(name=k, from_mix=False)
        q.data.foreach_set('co', np.asarray(P, np.float32).ravel())
        q.value = 0  # nacen en 1
        FORMAS.setdefault(k, []).append(ob.name)
    ob.parent = arm
    ob.modifiers.new('Armature', 'ARMATURE').object = arm
    return ob


def expresiones_vrm(arm):
    pre = arm.data.vrm_addon_extension.vrm1.expressions.preset
    for nom, formas in expresiones.PRESETS.items():
        for f, peso in formas.items():
            for ob in FORMAS['Fcl_' + f]:
                b = getattr(pre, nom).morph_target_binds.add()
                b.node.mesh_object_name, b.index, b.weight = ob, 'Fcl_' + f, peso


def choques_ropa(cads, radio):
    """Esferas en la capucha y los auriculares para que el pelo no los atraviese; tan grandes como deja el pelo en reposo."""
    J = np.concatenate([c['juntas'][1:] for c in cads.values()])
    out = []
    for x, y, z, r in ((.124, .050, 1.290, .045), (.106, .110, 1.275, .050), (.060, .132, 1.250, .055), (0, .138, 1.240, .060), (.080, .000, 1.262, .040), (.0435, -.056, 1.2930, .043), (.064, -.010, 1.333, .020), (.058, -.018, 1.312, .020)):
        for s in ((1, -1) if x else (1,)):
            c = (x * s, y, z)
            libre = np.linalg.norm(J - c, axis=1).min() - radio - .001
            if libre > min(.015, r / 2):
                out.append(('upper_chest', c, float(min(r, libre))))
    print('[nyra] choques de la ropa:', [round(q[2] * 1000) for q in out], 'mm')
    return out


def ropa_puesta(arm):
    import accesorios
    import buzo_tela
    import cargo
    import ropa
    chico = 'boceto' in ARGS  # texturas mínimas, para probar la forma en segundos
    tam = 256 if chico else 2048 if 'rapido' in ARGS else 3072
    cads = {**buzo_tela.cadenas(), **cargo.cadenas()}
    _crear_huesos_sec(arm, cads)
    for nom, prenda, t in (('Buzo', buzo_tela, tam), ('Cargo', cargo, 256 if chico else 2048)):
        ps = prenda.piezas()
        rgb = prenda.pintar(ps, t)
        V, F, uv, N, W, formas = prenda.juntar(ps)
        m = material(nom, imagen(nom.lower(), rgb), sombra=(220, 206, 226), corr=.35, toony=.92, contorno=.0013, col_contorno=ropa.TINTA, dos_caras=True)  # si un pliegue se da vuelta en un gesto, se ve tela y no el contorno
        objeto(nom, V, F, uv, m, arm, W, N, formas)  # vrm.js mezcla las formas según hacia dónde apunta cada brazo y cada pierna
    for nom, ps, t, sombra, linea in (('Zapatillas', accesorios.zapatillas(), 1536, (222, 206, 214), (40, 24, 38)), ('Auriculares', accesorios.auriculares(), 2048, (255, 255, 255), (34, 22, 36))):  # la luz y los reflejos del plástico ya van pintados
        rgb = accesorios.pintar(ps, t)
        V, F, uv, N, W = ropa.juntar(ps)
        m = material(nom, imagen(nom.lower(), rgb), sombra=sombra, corr=.35, toony=.92, contorno=.0012, col_contorno=linea)
        objeto(nom, V, F, uv, m, arm, {nombre(h): w for h, w in W.items()}, N)
    return cads


def manos_puestas(arm):
    import manos
    import ropa
    ps = manos.piezas()
    rgb, linea = manos.pintar(ps, 2048)
    V, F, uv, N, W = manos.espejo(*ropa.juntar(ps))
    m = material('Manos', imagen('manos', rgb), sombra=(242, 212, 213), corr=.35, toony=.92, contorno=.0010, col_contorno=(74, 36, 46), mascara=imagen('contorno_manos', linea[::2, ::2]))
    objeto('Manos', V, F, uv, m, arm, {nombre(h): w for h, w in W.items()}, N)


def cabeza(arm, sombra=None):
    cab = nombre('head')
    n = 2048
    mask = np.ones((512, 512, 3), np.float32)  # canal verde: grosor del contorno; sin línea alrededor de los ojos
    x, z = cara.mapa_uv(512)
    X, Y = cara.CX + x * cara.ESC, cara.CY - (z - cara.Z_OJO) * cara.ESC
    mask[(np.abs(np.abs(X - cara.CX) - 95) < 62) & (np.abs(Y - 470) < 40)] = 0
    mask[(np.abs(X - cara.CX) < 60) & (np.abs(Y - 606) < 34)] = 0  # ni alrededor de la boca
    m_cara = material('Cara', imagen('cara', pintar.cara_tex(n, sombra)), sombra=(236, 196, 200), corr=1.0, contorno=0.0011, mascara=imagen('contorno_cara', mask))
    m_piel = material('Piel', imagen('piel', pintar.piel_tex()), sombra=(236, 196, 200), corr=1.0, contorno=0.0011, dos_caras=True)
    m_ojo = material('Ojos', imagen('ojos', pintar.ojos_tex()), corr=1.0)
    plano = {k: material({'Cejas': 'Cejas_FaceBrow'}.get(k, k), color=c, sombra=c, corr=1.0, dos_caras=True) for k, c in (('Pestanas', (27, 18, 26)), ('Cejas', (104, 80, 110)), ('Boca', (104, 52, 60)), ('LabioAbajo', (146, 82, 90)), ('Pliegue', (103, 52, 63)), ('Dientes', (250, 243, 243)))}
    adentro = material('Adentro', imagen('adentro', boca3d.textura()), corr=1.0, dos_caras=True)
    objeto('Cara', *cara.malla(), m_cara, arm, cab, formas=expresiones.formas_cara())
    for s, lado in ((False, 'left'), (True, 'right')):
        V, F, uv = cara.oreja(s)
        objeto('Oreja_' + lado, V, F, uv, m_piel, arm, cab)
        V, F, uv = cara.esclera(s)
        objeto('Esclera_' + lado, V, F, uv, m_ojo, arm, cab)
        V, F, uv = cara.iris(s)
        objeto('Iris_' + lado, V, F, uv, m_ojo, arm, nombre(lado + '_eye'), formas=expresiones.formas_iris(lado))
        V, F = cara.pestanas(None, s)
        objeto('Pestanas_' + lado, V, F, None, plano['Pestanas'], arm, cab, formas=expresiones.formas_pestanas(lado))
        V, F = expresiones.ceja(lado)
        objeto('Ceja_' + lado, V, F, None, plano['Cejas'], arm, cab, formas=expresiones.formas_ceja(lado))
        V, F = expresiones.pliegue(lado)
        objeto('Pliegue_' + lado, V, F, None, plano['Pliegue'], arm, cab, formas=expresiones.formas_pliegue(lado))
    for k, (V, F, formas, m) in expresiones.piezas_boca().items():
        objeto(k, V, F, None, plano[m], arm, cab, formas=formas)
    V, F, uv, formas = boca3d.armar(expresiones.BOCAS)
    objeto('BocaAdentro', V, F, uv, adentro, arm, cab, formas=formas)
    V, F, uv = cara.cuello()
    k = np.clip((V[:, 2] - 1.300) / 0.07, 0, 1)
    objeto('Cuello', V, F, uv, m_piel, arm, {nombre('neck'): 1 - k * 0.8, cab: k * 0.8})


def terminar(ruta, telas):
    """Lo que le falta y lo que le sobra al archivo ya exportado. No dice hacia dónde mira la tela en cada shape key (el contorno
    y las sombras seguían como en la T y en los pliegues aparecían manchas negras) y trae 10 MB de datos que nadie usa."""
    with open(ruta, 'rb') as a:
        b = a.read()
    n = struct.unpack('<I', b[12:16])[0]
    j, d = json.loads(b[20:20 + n]), bytearray(b[28 + n:])

    def leer(k, tipo='<f4', c=3):
        a = j['accessors'][k]
        out = np.zeros((a['count'], c), tipo)
        if 'bufferView' in a:
            v = j['bufferViews'][a['bufferView']]
            out[:] = np.frombuffer(d, tipo, a['count'] * c, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, c)
        if 'sparse' in a:
            q = a['sparse']
            i, v = (j['bufferViews'][q[x]['bufferView']].get('byteOffset', 0) + q[x].get('byteOffset', 0) for x in ('indices', 'values'))
            out[np.frombuffer(d, {5123: '<u2', 5125: '<u4'}[q['indices']['componentType']], q['count'], i)] = np.frombuffer(d, tipo, q['count'] * c, v).reshape(-1, c)
        return out
    for p in [p for m in j['meshes'] if m['name'] in telas for p in m['primitives']]:
        V, F = leer(p['attributes']['POSITION']), leer(p['indices'], {5123: '<u2', 5125: '<u4'}[j['accessors'][p['indices']]['componentType']], 1).reshape(-1, 3).astype(int)
        _, w = np.unique(V.round(5), axis=0, return_inverse=True)
        w = w.ravel()

        def normales(X):
            c = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
            N = np.stack([np.bincount(w[F].ravel(), np.repeat(c[:, k], 3)) for k in range(3)], -1)
            return (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12))[w]
        reposo = normales(V)
        for t in p['targets']:
            c = (normales(V + leer(t['POSITION'])) - reposo).astype('<f4').tobytes()
            j['bufferViews'].append(dict(buffer=0, byteOffset=len(d), byteLength=len(c)))
            j['accessors'].append(dict(bufferView=len(j['bufferViews']) - 1, componentType=5126, count=len(V), type='VEC3'))
            t['NORMAL'] = len(j['accessors']) - 1
            d += c
    prims = [p for m in j['meshes'] for p in m['primitives']]
    for x, k in [(t, k) for p in prims for t in p.get('targets', []) for k in t]:  # una forma mueve una parte: se guardan solo esos puntos
        D = leer(x[k])
        i = np.nonzero(np.abs(D).max(1) > 1e-6)[0]
        if 0 < len(i) < .7 * len(D):
            a = {q: v for q, v in j['accessors'][x[k]].items() if q not in ('bufferView', 'byteOffset')}
            a['sparse'] = dict(count=len(i), indices=dict(bufferView=len(j['bufferViews']), componentType=5125), values=dict(bufferView=len(j['bufferViews']) + 1))
            for c in (i.astype('<u4').tobytes(), D[i].astype('<f4').tobytes()):
                j['bufferViews'].append(dict(buffer=0, byteOffset=len(d), byteLength=len(c)))
                d += c
            j['accessors'].append(a)
            x[k] = len(j['accessors']) - 1
    usos = [(x, k) for p in prims for x in (p['attributes'], *p.get('targets', [])) for k in x] + [(p, 'indices') for p in prims] + [(s, 'inverseBindMatrices') for s in j['skins']]
    datos = [(a, 'bufferView') for a in (j['accessors'][k] for k in sorted({x[k] for x, k in usos}))]
    datos = [q for a, k in datos for q in ([(a, k)] if k in a else []) + [(a['sparse'][x], k) for x in ('indices', 'values') if 'sparse' in a]] + [(i, 'bufferView') for i in j['images']]
    for lista, quienes in (('accessors', usos), ('bufferViews', datos)):
        sirve = sorted({x[k] for x, k in quienes})
        j[lista] = [j[lista][k] for k in sirve]
        nuevo = {k: n for n, k in enumerate(sirve)}
        for x, k in quienes:
            x[k] = nuevo[x[k]]
    todo, d = d, bytearray()
    for v in j['bufferViews']:
        c = todo[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        v['byteOffset'] = len(d)
        d += c + bytes(-len(c) % 4)
    j['buffers'][0]['byteLength'] = len(d)
    t = json.dumps(j, ensure_ascii=False).encode()
    t += b' ' * (-len(t) % 4)
    d += bytes(-len(d) % 4)
    with open(ruta, 'wb') as a:
        a.write(struct.pack('<4sII', b'glTF', 2, 28 + len(t) + len(d)) + struct.pack('<II', len(t), 0x4E4F534A) + t + struct.pack('<II', len(d), 0x004E4942) + d)


def _configurar_colisiones_y_resortes(arm, datos_pelo, cads_ropa):
    """Arma todos los ColliderGroups VRM 1.0 (Cabeza siempre índice 0) y los asigna a pelo y ropa."""
    import ropa
    sb = arm.data.vrm_addon_extension.spring_bone1
    grupos = {}
    if datos_pelo is not None:
        grupos['Cabeza'] = list(pelo.COLISIONES) + ([] if cads_ropa is None else choques_ropa(datos_pelo['cadenas'], pelo.RADIO_PUNTA))
        grupos['Cabeza pelo'] = [('head', q, r) for q, r in pelo.APOYO]
        grupos['CabezaPiel'] = list(pelo.COLISIONES)

    if cads_ropa is not None:
        grupos['Pecho'] = ropa.pecho()
        grupos['TorsoBack'] = [
            ('capsule', 'upper_chest', (0, 0.045, 1.295), (0, 0.055, 1.185), 0.066),
            ('capsule', 'chest', (0, 0.035, 1.175), (0, 0.030, 1.075), 0.070),
        ]
        grupos['TorsoCore'] = [
            ('capsule', 'spine', (0, 0.012, 1.060), (0, 0.012, 0.940), 0.074),
            ('capsule', 'hips', (0, 0.016, 0.930), (0, 0.018, 0.840), 0.086),
        ]
        for s_lbl, side, sg in (('L', 'left', 1.0), ('R', 'right', -1.0)):
            grupos[f'Brazo{s_lbl}'] = [
                ('capsule', f'{side}_upper_arm', (sg * 0.145, 0.0255, 1.274), (sg * 0.315, 0.0255, 1.274), 0.042),
                ('capsule', f'{side}_lower_arm', (sg * 0.335, 0.0255, 1.274), (sg * 0.530, 0.0255, 1.274), 0.032),
            ]
            grupos[f'Mano{s_lbl}'] = [
                ('capsule', f'{side}_hand', (sg * 0.550, 0.0255, 1.275), (sg * 0.650, 0.022, 1.278), 0.024),
            ]
            grupos[f'AntebrazoCore{s_lbl}'] = [
                ('capsule', f'{side}_lower_arm', (sg * 0.330, 0.0255, 1.274), (sg * 0.530, 0.0255, 1.274), 0.022),
            ]
            grupos[f'Pierna{s_lbl}'] = [
                ('capsule', f'{side}_upper_leg', (sg * 0.077, 0.002, 0.845), (sg * 0.077, 0.008, 0.540), 0.066),
            ]
            grupos[f'Canilla{s_lbl}'] = [
                ('capsule', f'{side}_lower_leg', (sg * 0.077, 0.010, 0.490), (sg * 0.077, 0.030, 0.130), 0.036),
            ]
            # J_Sec_Pata corre por el eje central de la pierna: capsule_inside limita el vaivén desde adentro sin explotar
            grupos[f'PataLim{s_lbl}'] = [
                ('capsule_inside', f'{side}_lower_leg', (sg * 0.077, 0.014, 0.420), (sg * 0.088, 0.040, 0.080), 0.052),
            ]
        if 'J_Sec_Busto_L' in cads_ropa and 'J_Sec_Busto_R' in cads_ropa:
            grupos['BustoCol'] = [
                ('sphere', 'J_Sec_Busto_L_2', (0.042, -0.056, 1.185), 0.036),
                ('sphere', 'J_Sec_Busto_L_2', (0.044, -0.076, 1.148), 0.042),
                ('sphere', 'J_Sec_Busto_R_2', (-0.042, -0.056, 1.185), 0.036),
                ('sphere', 'J_Sec_Busto_R_2', (-0.044, -0.076, 1.148), 0.042),
            ]
            grupos['BustoBack'] = [
                ('sphere', 'upper_chest', (0.048, 0.005, 1.158), 0.042),
                ('sphere', 'upper_chest', (-0.048, 0.005, 1.158), 0.042),
            ]
            for s_lbl, sg in (('L', 1.0), ('R', -1.0)):
                grupos[f'BustoLim{s_lbl}'] = [
                    ('capsule_inside', 'upper_chest', (sg * 0.056, -0.078, 1.156), (sg * 0.058, -0.114, 1.152), 0.052),
                ]
        # Cápsula dinámica ligada a J_Sec_Capucha_2 para que el pelo acompañe a la capucha cuando se mueve
        if datos_pelo is not None and 'J_Sec_Capucha' in cads_ropa:
            j_cap = np.asarray(cads_ropa['J_Sec_Capucha']['juntas'], float)
            a_cap, b_cap = j_cap[1], j_cap[2]
            J_pelo = np.concatenate([c['juntas'][1:] for c in datos_pelo['cadenas'].values()])
            libre_cap = float(_seg_dist(J_pelo, a_cap, b_cap).min()) - pelo.RADIO_PUNTA - 0.002
            if libre_cap >= 0.015:
                grupos['CapuchaDyn'] = [('capsule', 'J_Sec_Capucha_2', tuple(a_cap), tuple(b_cap), min(0.055, libre_cap))]
                print(f'[nyra] CapuchaDyn r={min(0.055, libre_cap) * 1000:.1f} mm')
            else:
                print(f'[nyra] CapuchaDyn omitida (libre={libre_cap * 1000:.1f} mm < 15 mm)')

    def grupos_pelo(_, c):
        g = ['Cabeza']
        if c.get('apoyo'):
            g.append('Cabeza pelo')
        if cads_ropa is not None:
            g += ['BrazoL', 'ManoL', 'BrazoR', 'ManoR']
            if 'CapuchaDyn' in grupos:
                g.append('CapuchaDyn')
        return g

    ASIGNAR_ROPA = {
        'J_Sec_Cordon_L': ['Pecho', 'BustoCol', 'CabezaPiel', 'BrazoL', 'ManoL', 'BrazoR', 'ManoR'],
        'J_Sec_Cordon_R': ['Pecho', 'BustoCol', 'CabezaPiel', 'BrazoL', 'ManoL', 'BrazoR', 'ManoR'],
        'J_Sec_Busto_L': ['TorsoBack', 'TorsoCore', 'BustoBack', 'BrazoL', 'ManoL', 'BrazoR', 'ManoR', 'BustoLimL'],
        'J_Sec_Busto_R': ['TorsoBack', 'TorsoCore', 'BustoBack', 'BrazoL', 'ManoL', 'BrazoR', 'ManoR', 'BustoLimR'],
        'J_Sec_Capucha': ['TorsoBack', 'CabezaPiel'],
        'J_Sec_Ruedo_FL': ['TorsoCore', 'PiernaL', 'PiernaR', 'BrazoL', 'ManoL', 'BrazoR', 'ManoR'],
        'J_Sec_Ruedo_FR': ['TorsoCore', 'PiernaL', 'PiernaR', 'BrazoL', 'ManoL', 'BrazoR', 'ManoR'],
        'J_Sec_Ruedo_SL': ['TorsoCore', 'PiernaL', 'BrazoL', 'ManoL'],
        'J_Sec_Ruedo_SR': ['TorsoCore', 'PiernaR', 'BrazoR', 'ManoR'],
        'J_Sec_Ruedo_BL': ['TorsoCore', 'PiernaL', 'PiernaR'],
        'J_Sec_Ruedo_BR': ['TorsoCore', 'PiernaL', 'PiernaR'],
        'J_Sec_Manga_L': ['AntebrazoCoreL', 'TorsoCore', 'TorsoBack', 'BrazoR', 'ManoR'],
        'J_Sec_Manga_R': ['AntebrazoCoreR', 'TorsoCore', 'TorsoBack', 'BrazoL', 'ManoL'],
        'J_Sec_Pata_L': ['PataLimL', 'CanillaR', 'PiernaR'],
        'J_Sec_Pata_R': ['PataLimR', 'CanillaL', 'PiernaL'],
        'J_Sec_Bolsillo_L': ['PiernaL', 'BrazoL', 'ManoL'],
        'J_Sec_Bolsillo_R': ['PiernaR', 'BrazoR', 'ManoR'],
        'J_Sec_Nalga_L': ['TorsoCore', 'PiernaL', 'PiernaR'],
        'J_Sec_Nalga_R': ['TorsoCore', 'PiernaL', 'PiernaR'],
        'J_Sec_Muslo_L': ['PiernaL', 'PiernaR', 'BrazoL', 'ManoL'],
        'J_Sec_Muslo_R': ['PiernaR', 'PiernaL', 'BrazoR', 'ManoR'],
    }

    entradas = []
    if datos_pelo is not None:
        for g, c in datos_pelo['cadenas'].items():
            entradas.append(('Hair_' + g, c, float(pelo.RADIO_PUNTA), 'head', grupos_pelo(g, c)))
    if cads_ropa is not None:
        for g, c in cads_ropa.items():
            gl = ASIGNAR_ROPA[g]
            assert gl, f'Cadena de ropa sin grupos de colisión: {g}'
            entradas.append((g, c, float(c.get('radio', 0.01)), c['padre'], gl))

    _validar_colisiones(grupos, entradas)

    uuids = {}
    for gnom, formas in grupos.items():
        uuids[gnom] = _grupo_colision(sb, arm, gnom, formas)

    if datos_pelo is not None:
        _agregar_springs(sb, datos_pelo['cadenas'], pelo.RADIO_PUNTA, 'Hair_', grupos_pelo, uuids)
    if cads_ropa is not None:
        _agregar_springs(sb, cads_ropa, 0.01, '', lambda g, _c: ASIGNAR_ROPA[g], uuids)

    huerfanas = sum(1 for s in sb.springs if len(s.collider_groups) == 0)
    total_formas = sum(len(f) for f in grupos.values())
    assert huerfanas == 0, f'Quedaron {huerfanas} cadenas SpringBone sin colisionadores'
    print(f'[nyra] colisionadores: {len(grupos)} grupos, {total_formas} formas, {len(sb.springs)} resortes, {huerfanas} cadenas huerfanas')


for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
arm = esqueleto()
datos_pelo = None
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pelo.py')) and 'sin_pelo' not in ARGS:
    import pelo
    tam = next((int(a) for a in ARGS[1:] if a.isdigit()), 4096)
    datos_pelo = pelo.construir(tam)
    _crear_huesos_sec(arm, datos_pelo['cadenas'], 'head')
    cabeza(arm, pelo.sombra_en_cara(datos_pelo, 1024))
    pesos = {nombre(h) if h == 'head' else h: w for h, w in datos_pelo['pesos'].items()}
    tex, sombra = imagen('pelo', datos_pelo['tex']), imagen('pelo_sombra', datos_pelo['sombra'])
    objeto('Pelo', datos_pelo['V'], datos_pelo['F'], datos_pelo['uv'], material('Pelo_HAIR', tex, corr=0.3, toony=0.85, img_sombra=sombra), arm, pesos, datos_pelo['N'])
    u, F = np.unique(datos_pelo['FT'], return_inverse=True)  # solo los vértices que usa
    objeto('PeloOjos', datos_pelo['V'][u], F.reshape(-1, 4), datos_pelo['uv'][u], material('PeloOjos_HAIR', tex, corr=0.3, toony=0.85, img_sombra=sombra, trasluce=True), arm, {h: w[u] for h, w in pesos.items() if w[u].any()}, datos_pelo['N'][u])
    # el contorno va aparte para poder afinarlo en las puntas y no arruinarlo con las normales suavizadas del pelo
    objeto('PeloLinea', datos_pelo['LV'], datos_pelo['LF'], None, material('PeloLinea_HAIR', color=(66, 40, 74), sombra=(66, 40, 74), corr=1.0), arm, pesos)
else:
    cabeza(arm)
manos_puestas(arm)
cads_ropa = None if 'sin_ropa' in ARGS else ropa_puesta(arm)
_configurar_colisiones_y_resortes(arm, datos_pelo, cads_ropa)
expresiones_vrm(arm)
print(f'[nyra] armado en {time.time() - T0:.1f} s')
r = bpy.ops.export_scene.vrm(filepath=SALIDA, armature_object_name=arm.name, ignore_warning=True)
if 'sin_ropa' not in ARGS:
    terminar(SALIDA, ('Buzo', 'Cargo'))
print(f'[nyra] {r} {SALIDA} {os.path.getsize(SALIDA) / 1e6:.1f} MB en {time.time() - T0:.1f} s')
