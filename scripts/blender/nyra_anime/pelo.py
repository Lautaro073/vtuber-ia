"""Pelo de NYRA: la forma queda igual; cambia el dibujo. Reparte cada mechón en el atlas nuevo según su ancho real, pone la
sombra del lado contrario a la luz y alinea el brillo a la misma altura de la cabeza en todos."""
import json

import bpy
import numpy as np
from mathutils import Vector

CENTRO = np.array([0, .02, 1.47]); ANILLO = np.radians(40)  # altura del brillo, vista desde el centro de la cabeza
LUZ = np.array([1, -1, 1]) / 3 ** .5  # la del visor (1,1,1) en ejes de Blender


def componentes(n, tri):
    p = np.arange(n)
    e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]]]
    while True:  # etiqueta mínima por vecindad: suficiente para mallas chicas
        q = p.copy(); np.minimum.at(q, e[:, 0], p[e[:, 1]]); np.minimum.at(q, e[:, 1], p[e[:, 0]]); q = q[q]
        if (q == p).all():
            return p
        p = q


def repartir(hair, tex):
    cfg = json.load(open(f'{tex}/pelo_cols.json')); cols, pad, W = cfg['cols'], cfg['pad'], cfg['w']
    x0 = np.cumsum([0] + [c[1] for c in cols])
    me = hair.data
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    me.calc_loop_triangles(); nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('vertices', tri); tri = tri.reshape(-1, 3)
    lo = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', lo); lo = lo.reshape(-1, 3)
    uvl = me.uv_layers.active.data
    uv = np.empty(len(me.loops) * 2); uvl.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    comp = componentes(len(co), tri)[tri[:, 0]]
    rng = np.random.default_rng(3); cuenta = {}
    # cada mechón son dos hojas (frente y reverso) que comparten el borde: el reverso es la más cercana al centro de la cabeza
    clave = [tuple(q) for q in np.round(co, 5)]; hojas = {}
    for c in np.unique(comp):
        vs = np.unique(tri[comp == c]); hojas[c] = ({clave[v] for v in vs}, co[vs].mean(0))
    donde = {}
    for c, (ks, _) in hojas.items():
        for k in ks: donde.setdefault(k, []).append(c)
    reverso = set()
    for c, (ks, m) in hojas.items():
        vec = {}
        for k in ks:
            for o in donde[k]:
                if o != c: vec[o] = vec.get(o, 0) + 1
        if vec:
            o, n = max(vec.items(), key=lambda q: q[1])
            if n > 6 and np.linalg.norm(m - CENTRO) < np.linalg.norm(hojas[o][1] - CENTRO): reverso.add(c)
    for c in np.unique(comp):
        f = comp == c; ls = lo[f].ravel(); P = co[tri[f].ravel()]; u = uv[ls]
        u0, u1 = u[:, 0].min(), u[:, 0].max(); v = np.clip(1 - u[:, 1], 0, 1)
        plana = np.ptp(u[:, 1]) < .02
        x = np.full(len(u), .5) if u1 - u0 < 1e-4 else (u[:, 0] - u0) / (u1 - u0)
        anchos, filas = [], np.unique(np.round(v, 2))
        eje = []
        for k in filas:
            s = np.abs(v - k) < .012
            a, b = np.argmin(x[s]), np.argmax(x[s]); anchos.append(np.linalg.norm(P[s][a] - P[s][b])); eje.append((k, *P[s].mean(0)))
        an = 0 if plana else float(np.percentile(anchos, 80)); eje = np.array(eje)
        tipo = 'reverso' if plana or c in reverso else 'ancho' if an > .026 else 'medio' if an > .011 else 'fino'
        # altura del brillo: donde el mechón cruza el anillo de luz
        r = eje[:, 1:] - CENTRO; ang = np.arctan2(r[:, 2], np.hypot(r[:, 0], r[:, 1]))
        baja = np.nonzero((ang[:-1] >= ANILLO) & (ang[1:] < ANILLO))[0]
        yb = None
        if len(baja) and tipo in ('ancho', 'medio'):
            i = baja[0]; t = (ang[i] - ANILLO) / (ang[i] - ang[i + 1]); yb = float(eje[i, 0] + t * (eje[i + 1, 0] - eje[i, 0]))
            yb = yb if .06 < yb < .62 else None
        if yb:
            v = np.where(v < yb, v / yb * .25, .25 + (v - yb) / (1 - yb) * .75)
        op = [i for i, q in enumerate(cols) if q[0] == tipo and (q[2] == bool(yb) or tipo in ('fino', 'reverso'))]
        col = int(rng.choice(op))
        # sombra (x = 1) hacia el lado que mira menos a la luz
        if not plana:
            m = (v > .2) & (v < .8); A, B = P[m & (x < .25)], P[m & (x > .75)]
            if len(A) and len(B) and (B.mean(0) - A.mean(0)) @ LUZ > 0:
                x = 1 - x
        uv[ls, 0] = (x0[col] + pad + x * (cols[col][1] - 2 * pad)) / W
        uv[ls, 1] = 1 - np.clip(v, .001, .999)
        k = (tipo, bool(yb)); cuenta[k] = cuenta.get(k, 0) + 1
    uvl.foreach_set('uv', uv.ravel())
    print('PELO mechones', cuenta)


def agrandar_cabeza(arm, objs, k):
    """Cabeza, pelo y sus huesos k veces más grandes desde la base del cráneo (la boca casi no se mueve: los gestos que la tocan siguen calzando)."""
    piv = np.array(arm.data.bones['J_Bip_C_Head'].head_local); cab = arm.data.bones['J_Bip_C_Head']; nombres = {cab.name} | {b.name for b in cab.children_recursive}
    for o in objs:
        gi = {g.index for g in o.vertex_groups if g.name in nombres}; me = o.data
        w = np.array([sum(g.weight for g in v.groups if g.group in gi) / max(1e-6, sum(g.weight for g in v.groups)) for v in me.vertices])[:, None] * (k - 1)
        for b in ([q.data for q in me.shape_keys.key_blocks] if me.shape_keys else []) + [me.vertices]:
            c = np.empty(len(me.vertices) * 3); b.foreach_get('co', c); c = c.reshape(-1, 3); b.foreach_set('co', (c + w * (c - piv)).ravel())
        me.update()
    ext = arm.data.vrm_addon_extension
    for c in ext.spring_bone1.colliders:
        if c.node.bone_name in nombres:
            f = c.shape.sphere if c.shape_type == 'Sphere' else c.shape.capsule
            f.offset = [x * k for x in f.offset]; f.radius *= k
            if c.shape_type != 'Sphere': f.tail = [x * k for x in f.tail]
    ext.vrm1.look_at.offset_from_head_bone = [x * k for x in ext.vrm1.look_at.offset_from_head_bone]
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT')
    p = Vector(piv); eb = arm.data.edit_bones; nuevo = {n: (p + (eb[n].head - p) * k, p + (eb[n].tail - p) * k) for n in nombres}
    for n in nombres: eb[n].use_connect = False
    for n, (h, t) in nuevo.items(): eb[n].head = h; eb[n].tail = t
    bpy.ops.object.mode_set(mode='OBJECT')
    print('CABEZA x', k, len(nombres), 'huesos')


def acomodar(hair, auris):
    """Dos arreglos de lugar, no de forma: mechoncitos finos que cruzaban la mandíbula en horizontal ahora caen, y las puntas
    que atravesaban la vincha de los auriculares pasan por adentro o por afuera."""
    me = hair.data
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    me.calc_loop_triangles(); nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('vertices', tri); tri = tri.reshape(-1, 3)
    comp = componentes(len(co), tri); n1 = n2 = 0
    for c in np.unique(comp):
        vs = np.nonzero(comp == c)[0]; P = co[vs]; b = vs[P[:, 2] < 1.401]
        if len(vs) < 40 or len(b) < 6 or P[:, 1].mean() > 0:
            continue
        o = b[np.argsort(-co[b, 2])]; ini, fin = co[o[:4]].mean(0), co[o[-4:]].mean(0)
        if abs(ini[0]) - abs(fin[0]) > 2.2 * (ini[2] - fin[2]) and abs(ini[0]) > .09:
            d = co[b] - ini; plano = np.hypot(d[:, 0], d[:, 1])
            co[b, 0] = ini[0] + d[:, 0] * .28; co[b, 1] = ini[1] + d[:, 1] * .28; co[b, 2] -= plano * .62; n1 += 1
    # capa de abajo, al costado: mechones enteros un poco más cortos, para que las puntas no asomen entre la copa y la vincha
    cap = next(i for i, m in enumerate(me.materials) if 'HAIR_04' in m.name); mi = np.array([t.material_index for t in me.loop_triangles])
    abajo = np.zeros(len(co), bool); abajo[np.unique(tri[mi == cap])] = True
    for c in np.unique(comp[abajo]):
        vs = np.nonzero(comp == c)[0]; P = co[vs]; b = (P[:, 2] < 1.392) & (P[:, 1] < .012) & (np.abs(P[:, 0]) > .05)
        if b.any():
            z = P[:, 2]; f = (1.48 - 1.394) / (1.48 - z.min()); co[vs, 2] = np.where(z < 1.48, 1.48 - (1.48 - z) * f, z)
    # vincha: radio de adentro y de afuera según el ángulo alrededor del cuello; cada mechón pasa entero por un lado
    A = np.array([auris.matrix_world @ v.co for v in auris.data.vertices]); A = A[A[:, 1] > -.014]
    ra, ta = np.hypot(A[:, 0], A[:, 1] - .03), np.arctan2(A[:, 0], A[:, 1] - .03)
    q = np.radians(np.arange(-123, 124, 6)); cerca = [np.abs(ta - w) < .10 for w in q]
    rin = np.array([ra[m].min() if m.any() else .09 for m in cerca]); rout = np.array([ra[m].max() if m.any() else .105 for m in cerca])
    for c in np.unique(comp):
        vs = np.nonzero(comp == c)[0]; b = vs[(co[vs, 2] < 1.410) & (co[vs, 1] > -.020)]
        if len(b) < 4:
            continue
        x, y = co[b, 0], co[b, 1] - .03; r, t = np.hypot(x, y), np.arctan2(x, y); bajo = co[b, 2] < 1.390
        if not bajo.any():
            continue
        ri, ro = np.interp(t, q, rin), np.interp(t, q, rout)
        afuera = np.median((r - (ri + ro) / 2)[bajo]) > .004
        meta = np.maximum(r, ro + .004) if afuera else np.minimum(r, ri - .007)
        k = np.clip((1.410 - co[b, 2]) / .024, 0, 1); k = k * k * (3 - 2 * k)
        r2 = r + (meta - r) * k; co[b, 0] = x * r2 / r; co[b, 1] = y * r2 / r + .03; n2 += 1
    me.vertices.foreach_set('co', co.ravel()); me.update()
    print('PELO acomodado', n1, 'hojas finas,', n2, 'hojas alrededor de la vincha')
