"""Ropa de NYRA: misma prenda y mismos huesos, con la malla suavizada, volumen en los pliegues y las texturas nuevas."""
import bmesh
import bpy
import numpy as np


def suave(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def loma(x, a, m, b):
    """0 en a y b, 1 en m."""
    return suave(x, a, m) * (1 - suave(x, m, b))


def muestrear(img, u, v):
    n = img.shape[0]; x = np.clip(u * n - .5, 0, n - 1.001); y = np.clip(v * n - .5, 0, n - 1.001)
    i, j = y.astype(int), x.astype(int); a, b = y - i, x - j
    return (img[i, j] * (1 - a) * (1 - b) + img[i, j + 1] * (1 - a) * b + img[i + 1, j] * a * (1 - b) + img[i + 1, j + 1] * a * b)


def rehacer_ropa(body, tex, nivel=2):
    ctx = bpy.context
    for o in ctx.selected_objects: o.select_set(False)
    body.select_set(True); ctx.view_layer.objects.active = body
    idx = {k: next(i for i, m in enumerate(body.data.materials) if k in m.name) for k in ('Tops_01', 'Bottoms_01')}
    antes = set(bpy.data.objects)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    mi = np.empty(len(body.data.polygons), np.int32); body.data.polygons.foreach_get('material_index', mi)
    body.data.polygons.foreach_set('select', np.isin(mi, list(idx.values())))
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.separate(type='SELECTED'); bpy.ops.object.mode_set(mode='OBJECT')
    ropa = next(o for o in bpy.data.objects if o not in antes)
    body.select_set(False); ropa.select_set(True); ctx.view_layer.objects.active = ropa
    for m in list(ropa.modifiers): ropa.modifiers.remove(m)
    # las costuras de UV y normales vienen con vértices repetidos: se sueldan para que el suavizado no abra la tela
    bm = bmesh.new(); bm.from_mesh(ropa.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.join_triangles(bm, faces=bm.faces, cmp_seam=False, cmp_uvs=True, cmp_materials=True, angle_face_threshold=.9, angle_shape_threshold=1.2)
    bm.to_mesh(ropa.data); bm.free()
    if ropa.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    s = ropa.modifiers.new('suave', 'SUBSURF'); s.levels = nivel; s.uv_smooth = 'PRESERVE_BOUNDARIES'; s.boundary_smooth = 'PRESERVE_CORNERS'; s.use_limit_surface = False
    bpy.ops.object.modifier_apply(modifier=s.name)
    me = ropa.data; nv = len(me.vertices)
    co = np.empty(nv * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    no = np.empty(nv * 3); me.vertices.foreach_get('normal', no); no = no.reshape(-1, 3)
    nl = len(me.loops); lv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', lv)
    uv = np.empty(nl * 2); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt); lm = np.repeat(mi, lt)
    # altura de los pliegues (promedio de las esquinas que comparten vértice, así no se abren las costuras)
    h = np.zeros(nl); V = 1 - uv[:, 1]
    for k, n in (('Tops_01', 'tops'), ('Bottoms_01', 'bottoms')):
        q = lm == idx[k]; h[q] = muestrear(np.load(f'{tex}/{n}_altura.npy'), uv[q, 0], V[q])
    cnt = np.bincount(lv, minlength=nv); H = np.bincount(lv, h, nv) / cnt
    vv, uu = np.bincount(lv, V, nv) / cnt, np.bincount(lv, uv[:, 0], nv) / cnt
    arriba = np.bincount(lv, lm == idx['Tops_01'], nv) / cnt > .5
    manga = arriba & (np.abs(co[:, 0]) > .19) & (vv > .10) & (vv < .50); torso = arriba & ~manga & (vv > .46)
    capu = arriba & ~manga & ~torso
    d = np.zeros((nv, 3))
    amp = np.where(manga, .0085, np.where(torso, .0048, np.where(capu, .0040, .0130)))
    d += no * ((H - .35) * amp)[:, None]
    # manga abombada sobre el puño, puño más ajustado; dobladillo del buzo igual
    r = co - np.c_[co[:, 0], np.full(nv, .0255), np.full(nv, 1.2742)]; rn = r / (np.linalg.norm(r, axis=1)[:, None] + 1e-9)
    d += rn * (manga * (.0075 * loma(vv, .325, .372, .392) + .003 * loma(vv, .24, .29, .33) - .0045 * suave(vv, .392, .397)))[:, None]
    hz = np.c_[co[:, 0], co[:, 1] - .005, np.zeros(nv)]; hz /= np.linalg.norm(hz, axis=1)[:, None] + 1e-9
    d += hz * (torso * (.0048 * loma(vv, .82, .885, .909) - .0040 * suave(vv, .909, .914)))[:, None]
    # pantalón: piernas más juntas por adentro y con caída sobre la zapatilla
    pant = ~arriba; z = co[:, 2]; sx = np.sign(co[:, 0]); eje = np.c_[sx * .0772, np.full(nv, .02), z]
    pr = co - eje; pr[:, 2] = 0; pn = pr / (np.linalg.norm(pr, axis=1)[:, None] + 1e-9)
    adentro = np.clip(-pn[:, 0] * sx, 0, 1)
    d += pn * (pant * (.0055 * adentro * (1 - suave(z, .80, .86)) + .010 * loma(vv, .60, .80, .884) + .0045 * suave(vv, .884, .888) - .004 * loma(vv, .40, .56, .70)))[:, None]
    # bolsillos cargo con volumen
    ub = np.where(uu > .5, 1 - uu, uu); k = suave(ub, .174, .184) * (1 - suave(ub, .306, .316)) * suave(vv, .328, .336) * (1 - suave(vv, .544, .552))
    d += pn * (pant * k * (.0085 + .0035 * (vv < .392)))[:, None]
    co = co + d
    co[pant, 0] = np.where(np.abs(co[pant, 0]) < .0016, sx[pant] * .0016, co[pant, 0]) * 1.0
    me.vertices.foreach_set('co', co.ravel()); me.update()
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    n = len(me.polygons)
    for o in ctx.selected_objects: o.select_set(False)
    ropa.select_set(True); body.select_set(True); ctx.view_layer.objects.active = body
    bpy.ops.object.join()
    print('ROPA caras', n, 'vértices del cuerpo', len(body.data.vertices))


PERFIL = np.array([(.008, .02), (.009, .60), (.016, .66), (.026, .88), (.022, 1.04), (.008, 1.05), (.002, .98), (0, .995), (-.013, .965), (-.018, .87), (-.023, .77), (-.027, .57), (-.029, .04)])
UPERF = (0, .160, .175, .230, .300, .380, .395, .410, .475, .500, .535, .575, .62)


def _vincha():
    P = np.array([(.072, -.028, 1.338), (.094, .004, 1.348), (.098, .046, 1.356), (.062, .090, 1.362), (0, .108, 1.366), (-.062, .090, 1.362), (-.098, .046, 1.356), (-.094, .004, 1.348), (-.072, -.028, 1.338)])
    E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); q = np.linspace(0, len(P) - 1 - 1e-9, 400); i = q.astype(int); t = (q - i)[:, None]
    a, b, c, d = E[i], E[i + 1], E[i + 2], E[i + 3]; C = .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
    R = np.c_[C[:, 0], C[:, 1] - .02, np.zeros(len(C))]; return C, R / np.linalg.norm(R, axis=1)[:, None]


VINCHA, RAD = _vincha()


def uv_auriculares(acc, HP=.78):
    """Los auriculares tenían las UV aplastadas en líneas: acá se despliegan (de adentro afuera y la vuelta) para dibujarles brillos."""
    me = acc.data; uvl = me.uv_layers.active.data
    co = np.array([v.co for v in me.vertices]); prof = PERFIL * (HP, HP * .0475)
    for p in me.polygons:
        P = co[list(p.vertices)]; c = P.mean(0); s = 1.0 if c[0] > 0 else -1.0
        cen = np.array([s * .056, -.044, 1.334]); ent = np.array([-s * .86, .44, .24]); ent /= np.linalg.norm(ent)
        up = np.array([-s * .14, -.18, .97]); up /= np.linalg.norm(up); up = up - ent * (up @ ent); up /= np.linalg.norm(up); fw = np.cross(ent, up)
        q = P - cen; ax, a, b = q @ ent, q @ fw, q @ up; rho = np.hypot(a / .044, b / .051) * .0475
        d = np.array([np.linalg.norm(prof - (x, r), axis=1).min() for x, r in zip(ax, rho)])
        if d.max() < .0016:
            i = np.array([np.argmin(np.linalg.norm(prof - (x, r), axis=1)) for x, r in zip(ax, rho)]); u = np.array(UPERF)[i]
            t = np.degrees(np.arctan2(b, a * s)) % 360; m = t[np.argmax(rho)]; t = np.where(t - m > 180, t - 360, np.where(t - m < -180, t + 360, t)); v = t / 360
        else:  # vincha y horquilla: x alrededor de la sección, y a lo largo
            i = np.argmin(np.linalg.norm(VINCHA[None] - P[:, None], axis=2), 1); q = P - VINCHA[i]; r = (q * RAD[i]).sum(1); z = q[:, 2] / (.0150 * HP)
            u = np.where(((c - VINCHA[i].mean(0)) @ RAD[i[0]]) > .0005, .78 - .10 * np.clip(z, -1, 1), .95); v = np.full(len(P), .5)
        for li, x, y in zip(p.loop_indices, u, v): uvl[li].uv = (x, y)
